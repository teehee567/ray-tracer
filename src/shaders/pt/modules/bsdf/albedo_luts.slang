// Directional-albedo sources for layering energy and lobe selection
// (BIGPLAN §3.7). Two backends share one interface:
//
//   PT_LUTS defined   — sample the baked LUTs (set 1, bindings 14/15; written
//                       by kernels/lut_bake.slang). Wavefront kernels use this;
//                       it is the authoritative path for the furnace gates.
//   PT_LUTS undefined — analytic fits (Karis/Lazarov split-sum env-BRDF fit
//                       plus a TIR-aware dielectric approximation). Used by
//                       the megakernel, which must stay descriptor-set-0-only
//                       (the current host reflects set 0 exclusively).
//
// Parameterization (matches lut_bake.slang exactly):
//   x: mu    = cos(theta_o) in (0, 1]
//   y: r     = perceptual roughness (alpha = r^2), in [0, 1]
//   z: eta   = relative IOR n_incident/n_transmitted of the interface;
//              slices 0..15 entering (eta<1, ior 1.01->3 log-spaced),
//              slices 16..31 exiting (eta>1, same ior grid).
import sampling;
import fresnel;

static const float LUT_SIZE = 32.0;
static const float LUT_IOR_MIN = 1.01;
static const float LUT_IOR_MAX = 3.0;

#ifdef PT_LUTS
[[vk::binding(14, 1)]] Sampler2D lut_e_ggx;   // rg16f: (E with F==1, edge-term E)
[[vk::binding(15, 1)]] Sampler3D lut_dielec;  // rg16f: (R albedo, T albedo)
#endif

float lut_coord(float v) {
    // texel centers of a LUT_SIZE-wide axis
    return v * ((LUT_SIZE - 1.0) / LUT_SIZE) + 0.5 / LUT_SIZE;
}

// ior in [LUT_IOR_MIN, LUT_IOR_MAX] -> t in [0, 1] (log-spaced grid)
float lut_ior_to_t(float ior) {
    float t = log(ior / LUT_IOR_MIN) / log(LUT_IOR_MAX / LUT_IOR_MIN);
    return saturate(t);
}

// Karis/Lazarov analytic fit of the split-sum GGX env BRDF:
// E(f0) ~= f0 * A + B. Used only by the no-LUT fallback path.
float2 env_brdf_fit(float mu, float r) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4(1.0, 0.0425, 1.04, -0.04);
    float4 rr = r * c0 + c1;
    float a004 = min(rr.x * rr.x, exp2(-9.28 * mu)) * rr.x + rr.y;
    return float2(-1.04, 1.04) * a004 + rr.zw; // (A, B)
}

// (E with F==1, E of the Schlick edge term); E(f0) = f0*(x - y) + y.
float2 e_ggx_channels(float mu, float r) {
#ifdef PT_LUTS
    return lut_e_ggx.SampleLevel(float2(lut_coord(saturate(mu)), lut_coord(saturate(r))), 0).xy;
#else
    float2 ab = env_brdf_fit(saturate(mu), saturate(r));
    return float2(saturate(ab.x + ab.y), saturate(ab.y));
#endif
}

// Directional albedo of the GGX reflection lobe with Schlick Fresnel(f0).
float3 e_ggx(float mu, float r, float3 f0) {
    float2 c = e_ggx_channels(mu, r);
    return saturate(f0 * (c.x - c.y) + c.y);
}

// F==1 albedo — the multiple-scattering compensation input (Turquin 2019).
float e_ggx_white(float mu, float r) {
    return e_ggx_channels(mu, r).x;
}

// Turquin 2019 multiple-scatter compensation factor:
// f_ms = f_ss * (1 + F_avg * (1 - E(mu_o)) / E(mu_o)).
float3 ms_compensation(float mu_o, float r, float3 f_avg) {
    float e = max(e_ggx_white(mu_o, r), 1e-3);
    return 1.0 + f_avg * (1.0 - e) / e;
}

// (R, T) directional albedos of the full dielectric microfacet interface
// (reflection + refraction, exact Fresnel). eta = n_incident/n_transmitted.
float2 e_dielectric(float mu, float r, float eta) {
    if (abs(eta - 1.0) < 1e-4)
        return float2(0.0, 1.0);

    bool exiting = eta > 1.0;
    float ior = clamp(exiting ? eta : 1.0 / eta, LUT_IOR_MIN, LUT_IOR_MAX);

#ifdef PT_LUTS
    float t = lut_ior_to_t(ior);
    // half-resolution z axis: 16 entering slices then 16 exiting slices
    float slice = (exiting ? 16.0 : 0.0) + t * 15.0 + 0.5;
    float3 uvw = float3(lut_coord(saturate(mu)), lut_coord(saturate(r)), slice / LUT_SIZE);
    float2 rt = lut_dielec.SampleLevel(uvw, 0).xy;
    return saturate(rt);
#else
    // Fallback: split-sum fit with Schlick f0(ior), blended to full
    // reflection below the critical angle on the internal side.
    float2 ab = env_brdf_fit(saturate(mu), saturate(r));
    float f0_sqrt = (1.0 - ior) / (1.0 + ior);
    float f0 = f0_sqrt * f0_sqrt;
    float e_r = saturate(f0 * ab.x + ab.y);
    if (exiting) {
        float mu_c = sqrt(max(0.0, 1.0 - 1.0 / (ior * ior))); // critical angle
        float w = lerp(0.05, 0.5, saturate(r));               // roughness softening
        float tir = 1.0 - smoothstep(mu_c, min(mu_c + w, 1.0), saturate(mu));
        e_r = lerp(e_r, 1.0, tir);
    }
    return float2(e_r, 1.0 - e_r);
#endif
}
