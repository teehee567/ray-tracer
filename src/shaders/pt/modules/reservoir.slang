// ReSTIR DI reservoirs (BIGPLAN Phase 4): set-2 resources, RIS reservoir
// operations (Bitterli 2020 Alg. 2/4), reusable light-sample references and
// the simplified target function p-hat.
//
// Measure convention: everything is in AREA measure so reuse across pixels
// needs no Jacobian — a stored sample re-evaluates at any pixel as
//   contribution(y at x) = f(x, wi) * Le * cos(theta_light) / d^2   (tri)
//   contribution(y at x) = f(x, wi) * Le / d^2                      (point)
//   contribution(y at x) = f(x, wi) * Le(wi)                        (env)
// Source pdfs: select_prob / area (tri), select_prob (point),
// select_prob * solid-angle pdf (env — the sample is a direction at
// infinity, identical from every pixel, so reuse needs no Jacobian either).
//
// Deviation from the plan: the previous-camera pose lives in a small set-2
// UBO instead of a CameraData tail — extending the shared camera UBO would
// have grown every kernel's declared block and broken the running mega path.
import layouts;
import bindings;
import sampling;
import rng;
import lights;
import light_tree;
import env;
import gbuffer; // oct_encode/decode for LIGHT_REF_ENV directions

static const uint LIGHT_REF_NONE = 0;
static const uint LIGHT_REF_POINT = 1;
static const uint LIGHT_REF_TRI = 2;
static const uint LIGHT_REF_ENV = 3; // bary holds the octahedral direction

// Candidate counts / clamps (§ Phase 4)
// 8 initial candidates: with temporal reuse (M-clamp below) and the spatial
// pass, RIS candidate count beyond ~8 buys almost no variance reduction but
// costs a 21k-entry CDF binary search each — at 32 the candidate loop alone
// was ~35% of the bistro frame (see PT_STAGE_LOG breakdown).
static const uint RESTIR_CANDIDATES = 8;
static const float RESTIR_M_CLAMP = 20.0 * 8.0;
static const uint RESTIR_SPATIAL_TAPS = 5;
static const float RESTIR_SPATIAL_RADIUS = 30.0;

struct LightSampleRef {       // 16 B
    uint packed;              // kind:2 | index:30
    float2 bary;              // sample point on the tri (unused for points)
    float _pad;
};

struct Reservoir {            // 32 B
    LightSampleRef y;
    float w_sum;
    float m;                  // candidate count (float: M-clamp scales it)
    float w;                  // unbiased contribution weight W
    float p_hat_y;            // target value of y at THIS pixel
};

struct RestirCamera {
    float4 prev_origin;
    float4x4 prev_rotation;
};

[[vk::binding(0, 2)]] RWStructuredBuffer<Reservoir> r_prev; // last frame's final reservoirs (spatial output)
[[vk::binding(1, 2)]] RWStructuredBuffer<Reservoir> r_tmp;  // temporal output, spatial input
[[vk::binding(2, 2)]] ConstantBuffer<RestirCamera> restir_cam;

uint light_ref_pack(uint kind, uint index) {
    return (kind & 3u) | (index << 2);
}

uint light_ref_kind(LightSampleRef r) { return r.packed & 3u; }
uint light_ref_index(LightSampleRef r) { return r.packed >> 2; }

Reservoir reservoir_empty() {
    Reservoir r;
    r.y.packed = light_ref_pack(LIGHT_REF_NONE, 0);
    r.y.bary = float2(0, 0);
    r.y._pad = 0.0;
    r.w_sum = 0.0;
    r.m = 0.0;
    r.w = 0.0;
    r.p_hat_y = 0.0;
    return r;
}

// Stream one candidate with RIS weight w = p_hat / p_source.
void reservoir_update(inout Reservoir r, LightSampleRef y, float w, float p_hat,
                      inout uint rng_state) {
    r.w_sum += w;
    r.m += 1.0;
    if (w > 0.0 && rand(rng_state) * r.w_sum <= w) {
        r.y = y;
        r.p_hat_y = p_hat;
    }
}

// Merge a finalized reservoir; p_hat_here is other.y's target value at THIS
// pixel. Clamp other.m before calling for the temporal M-clamp.
bool reservoir_merge(inout Reservoir r, Reservoir other, float p_hat_here,
                     inout uint rng_state) {
    if (other.m <= 0.0 || other.w_sum <= 0.0
        || other.p_hat_y <= 0.0 || p_hat_here <= 0.0)
        return false;

    // Preserve the source reservoir's exact accumulated mass. W*M only
    // reconstructs that mass for a 1/M-finalized reservoir; it is wrong after
    // an unbiased 1/Z pass.
    float w = p_hat_here * other.w_sum / other.p_hat_y;
    r.w_sum += w;
    r.m += other.m;
    if (w > 0.0 && rand(rng_state) * r.w_sum <= w) {
        r.y = other.y;
        r.p_hat_y = p_hat_here;
    }
    return true;
}

// Finalize with an explicit MIS denominator. Biased reuse (Alg. 4) passes r.m,
// the total candidate count. Unbiased reuse (Bitterli 2020 Alg. 6 /
// generalized balance heuristic) passes Z, the summed confidence of only the
// reservoirs whose own domain could have produced r.y — reservoirs that could
// never have generated the chosen sample no longer dilute the normalization,
// which is exactly what removes the biased estimator's edge darkening.
void reservoir_finalize_z(inout Reservoir r, float denom) {
    r.w = (r.p_hat_y > 0.0 && denom > 0.0) ? r.w_sum / (denom * r.p_hat_y) : 0.0;
}

void reservoir_finalize(inout Reservoir r) {
    reservoir_finalize_z(r, r.m);
}

// Unshadowed contribution basis of a stored light sample at shading point
// pos (area measure, see header). Returns false when the sample is invalid
// from here (behind the emitter, degenerate).
bool light_ref_contribution(LightSampleRef ref, float3 pos,
                            out float3 wi, out float dist, out float3 contribution) {
    wi = float3(0, 0, 1);
    dist = 0.0;
    contribution = float3(0, 0, 0);

    uint kind = light_ref_kind(ref);
    if (kind == LIGHT_REF_POINT) {
        Light light = point_lights[light_ref_index(ref)];
        float3 to_light = light.position.xyz - pos;
        float d_sq = dot(to_light, to_light);
        if (d_sq <= 1e-8)
            return false;
        dist = sqrt(d_sq);
        wi = to_light / dist;
        contribution = light.emission.xyz / d_sq;
        return true;
    }
    if (kind == LIGHT_REF_TRI) {
        EmissiveTri et = emissive_tris[light_ref_index(ref)];
        Triangle tri = triangles[et.tri_index];
        float3 w = float3(1.0 - ref.bary.x - ref.bary.y, ref.bary.x, ref.bary.y);
        float3 light_pos = tri.vertices[0].xyz * w.x
                         + tri.vertices[1].xyz * w.y
                         + tri.vertices[2].xyz * w.z;
        float3 to_light = light_pos - pos;
        float d_sq = dot(to_light, to_light);
        if (d_sq <= 1e-8)
            return false;
        dist = sqrt(d_sq);
        wi = to_light / dist;

        float3 ln = normalize(cross(tri.vertices[1].xyz - tri.vertices[0].xyz,
                                    tri.vertices[2].xyz - tri.vertices[0].xyz));
        float cos_l = abs(dot(-wi, ln));
        if (cos_l <= 0.0)
            return false;
        float3 emission = triangle_emission(tri, w);
        if (all(emission <= 0.0))
            return false;
        contribution = emission * cos_l / d_sq;
        return true;
    }
    if (kind == LIGHT_REF_ENV) {
        wi = oct_decode(ref.bary);
        dist = INF;
        contribution = skybox.SampleLevel(wi, 0).rgb;
        return any(contribution > 0.0);
    }
    return false;
}

// Simplified target BSDF (§3.13): diffuse + a cheap single-GGX proxy — the
// target function is arbitrary, so this stays bias-free while being much
// cheaper per candidate than the full OpenPBR eval.
float restir_p_hat(float3 n, float3 wo, float3 albedo, float roughness, float metalness,
                   float3 wi, float3 contribution) {
    float cos_i = dot(n, wi);
    if (cos_i <= 0.0)
        return 0.0;
    float3 f_d = albedo * INV_PI * (1.0 - metalness);

    float3 h = normalize(wo + wi);
    float a = max(roughness * roughness, 1e-3);
    float nh = saturate(dot(n, h));
    float d_denom = nh * nh * (a * a - 1.0) + 1.0;
    float d = a * a / (PI * d_denom * d_denom);
    float3 f0 = lerp(float3(0.04, 0.04, 0.04), albedo, metalness);
    float3 f_s = d * f0 / (4.0 * max(dot(n, wo), 0.1));

    return luminance((f_d + f_s) * cos_i * contribution);
}

// Binary support of a stored sample at a surface (pos, shading normal n).
// Visibility and the target's smooth material factor are deliberately omitted
// from this support proxy; the geometric domain gate is stable under reuse.
bool light_ref_support(LightSampleRef ref, float3 pos, float3 n) {
    float3 wi, contribution;
    float dist;
    if (!light_ref_contribution(ref, pos, wi, dist, contribution))
        return false;
    return dot(n, wi) > 0.0 && any(contribution > 0.0);
}

// One RIS candidate from the exact NEE selection distribution
// (power-proportional bucket over points / light tree / environment,
// mirroring sample_lights), in area measure. Returns false when there is
// nothing to sample. The tree pmf is position-dependent, which is fine for
// reuse: the selection pdf only enters at candidate-generation time.
bool restir_sample_candidate(float3 pos, inout uint rng_state,
                             out LightSampleRef ref, out float pdf_area,
                             out float3 wi, out float dist, out float3 contribution) {
    ref.packed = light_ref_pack(LIGHT_REF_NONE, 0);
    ref.bary = float2(0, 0);
    ref._pad = 0.0;
    pdf_area = 0.0;
    wi = float3(0, 0, 1);
    dist = 0.0;
    contribution = float3(0, 0, 0);

    float3 probs = light_bucket_probs();
    if (probs.x + probs.y + probs.z <= 0.0)
        return false;

    float pick = rand(rng_state);
    if (pick < probs.x) {
        uint n_point = num_point_lights();
        uint i = min(uint(rand(rng_state) * float(n_point)), n_point - 1);
        ref.packed = light_ref_pack(LIGHT_REF_POINT, i);
        pdf_area = probs.x / float(n_point); // discrete pick; delta position
    } else if (pick >= probs.x + probs.y) {
        // environment: solid-angle measure (see header)
        EnvSample es;
        if (!env_sample(rng_state, es))
            return false;
        ref.packed = light_ref_pack(LIGHT_REF_ENV, 0);
        ref.bary = oct_encode(es.dir);
        pdf_area = es.pdf * probs.z;
    } else {
        uint idx;
        float pmf;
        if (!light_tree_sample(pos, rng_state, idx, pmf) || pmf <= 0.0)
            return false;
        EmissiveTri et = emissive_tris[idx];
        float3 w = sample_triangle_bary(rand(rng_state), rand(rng_state));
        ref.packed = light_ref_pack(LIGHT_REF_TRI, idx);
        ref.bary = float2(w.y, w.z);
        pdf_area = probs.y * pmf / max(et.area, 1e-8);
    }

    return light_ref_contribution(ref, pos, wi, dist, contribution) && pdf_area > 0.0;
}
