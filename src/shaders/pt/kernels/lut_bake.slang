// One-shot LUT bake (BIGPLAN §3.7): directional albedos powering the layer
// energy factors and lobe selection weights.
//
//   z == 0      -> LUT_E_ggx texel (mu, r):  rg = (E with F==1, edge-term E)
//   z in 1..32  -> LUT_dielec slice z-1 (mu, r, eta): rg = (R, T) POWER
//                  fractions E[F * G2/G1] / E[(1-F) * G2/G1]. The radiance
//                  eta^2 factor of the transmission lobe is deliberately
//                  excluded — these tables feed energy accounting, not
//                  radiance transport.
//
// Dispatch (LUT_SIZE/8, LUT_SIZE/8, 33) once at startup / hot reload.
// Host touchpoint: images at set 1 bindings 17/18 with STORAGE|SAMPLED usage,
// also bound as samplers at bindings 14/15; transition to sampled after.
import sampling;
import rng;
import fresnel;
import ggx;
import albedo_luts;

[[vk::binding(17, 1)]] [format("rg16f")] RWTexture2D<float2> bake_e_ggx;
[[vk::binding(18, 1)]] [format("rg16f")] RWTexture3D<float2> bake_dielec;

static const uint BAKE_SAMPLES = 1024;
static const uint SIZE = uint(LUT_SIZE);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= SIZE || tid.y >= SIZE)
        return;

    float mu = (tid.x + 0.5) / LUT_SIZE;
    float r = (tid.y + 0.5) / LUT_SIZE;
    float2 alpha = roughness_to_alpha(r, 0.0); // LUTs are isotropic (mean alpha)
    float3 wo = float3(sqrt(saturate(1.0 - mu * mu)), 0.0, mu);

    uint rng_state = seed_rng(tid.z * SIZE * SIZE + tid.y * SIZE + tid.x, 0);

    if (tid.z == 0) {
        // GGX reflection albedo, split-sum channels (Karis): with VNDF
        // sampling f*cos/pdf = F * G2/G1; factor F out per channel.
        float sum_white = 0.0;
        float sum_edge = 0.0;
        for (uint i = 0; i < BAKE_SAMPLES; i++) {
            float2 xi = float2(rand(rng_state), rand(rng_state));
            float3 m = ggx_sample_vndf(wo, alpha, xi);
            float3 wi = reflect(-wo, m);
            if (wi.z <= 0.0)
                continue;
            float ratio = ggx_g2(wo, wi, alpha) / ggx_g1(wo, alpha);
            sum_white += ratio;
            sum_edge += ratio * pow(1.0 - saturate(dot(wo, m)), 5.0);
        }
        bake_e_ggx[tid.xy] = float2(sum_white, sum_edge) / float(BAKE_SAMPLES);
        return;
    }

    // dielectric interface albedo: slices 0..15 entering (eta < 1),
    // 16..31 exiting (eta > 1); ior log-spaced [LUT_IOR_MIN, LUT_IOR_MAX]
    uint slice = tid.z - 1;
    bool exiting = slice >= SIZE / 2;
    float t_ior = (slice % (SIZE / 2)) / (LUT_SIZE / 2.0 - 1.0);
    float ior = LUT_IOR_MIN * pow(LUT_IOR_MAX / LUT_IOR_MIN, t_ior);
    float eta = exiting ? ior : 1.0 / ior;

    float sum_r = 0.0;
    float sum_t = 0.0;
    for (uint i = 0; i < BAKE_SAMPLES; i++) {
        float2 xi = float2(rand(rng_state), rand(rng_state));
        float3 m = ggx_sample_vndf(wo, alpha, xi);
        float f = fresnel_dielectric(saturate(dot(wo, m)), eta);

        float3 wi_r = reflect(-wo, m);
        if (wi_r.z > 0.0)
            sum_r += f * ggx_g2(wo, wi_r, alpha) / ggx_g1(wo, alpha);

        float3 wi_t = refract(-wo, m, eta);
        if (f < 1.0 && wi_t.z < 0.0)
            sum_t += (1.0 - f) * ggx_g2(wo, wi_t, alpha) / ggx_g1(wo, alpha);
    }
    bake_dielec[uint3(tid.xy, slice)] = float2(sum_r, sum_t) / float(BAKE_SAMPLES);
}
