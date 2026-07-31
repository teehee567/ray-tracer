// ReSTIR GI reservoirs (BIGPLAN Phase 5 / M-H): set-2 resources and RIS ops
// over indirect sample points (Ouyang 2021 "ReSTIR GI", GRIS-composed).
//
// Measure convention — unlike DI's area-measure trick, GI samples live in the
// solid-angle domain of each pixel's visible point, so shifting a sample
// between pixels (reconnection) carries the Jacobian
//   |J src->dst| = (cos phi_dst / cos phi_src) * (d_src^2 / d_dst^2)
// with angles measured at x_s against n_s. The target function is the
// pixel-independent p_hat = luminance(L_o): merges scale it by J
// (gi_shift_target), but finalize always divides by the unscaled target of the
// winner.
//
// x_v is a per-reservoir domain anchor: each pass re-anchors it to its own
// pixel's visible point after finalize, so the next shift is always
// source-anchor -> destination-anchor.
//
// Pass chaining persists the exact raw w_sum. Re-streaming transforms that
// mass by the destination/source target ratio (and Jacobian); W*M cannot
// reconstruct it after a pass finalized with the unbiased 1/Z denominator.
import layouts;
import bindings;
import rng;
import sampling;
import restir_gi_common;

// History confidence cap: canonical M is 1/frame (one path sample), so this
// caps temporal lag at ~20 frames of influence (Ouyang uses 20-30).
static const float RESTIR_GI_M_CLAMP = 20.0;
static const uint RESTIR_GI_SPATIAL_TAPS = 5;
static const float RESTIR_GI_SPATIAL_RADIUS = 30.0;
// Reject shifts with extreme measure change (firefly guard). The window is
// reciprocal-symmetric, so forward and reverse (Z-test) shifts share it.
static const float RESTIR_GI_J_MIN = 0.1;
static const float RESTIR_GI_J_MAX = 10.0;

struct GiReservoirPacked {    // 64 B — host mirrors the stride (wavefront.rs)
    float4 v0;                // x_v.xyz (domain anchor), m
    float4 v1;                // x_s.xyz, asfloat(oct16(n_s))
    float4 v2;                // L_o.xyz, W
    float4 v3;                // raw w_sum, padding
};

[[vk::binding(3, 2)]] RWStructuredBuffer<GiReservoirPacked> gi_prev; // spatial output = final + next frame's history
[[vk::binding(4, 2)]] RWStructuredBuffer<GiReservoirPacked> gi_tmp;  // temporal -> spatial handoff

struct GiReservoir {
    float3 x_v;               // domain anchor (visible point of the owning pixel)
    float3 x_s;               // sample point (the b1 hit)
    float3 n_s;               // face-forward sample-point geometric normal
    float3 L_o;               // outgoing radiance x_s -> x_v (excludes x_s emission)
    float w_sum;
    float m;                  // confidence (candidate count; canonical = 1/frame)
    float W;                  // unbiased contribution weight
};

GiReservoir gi_empty() {
    GiReservoir r;
    r.x_v = float3(0, 0, 0);
    r.x_s = float3(0, 0, 0);
    r.n_s = float3(0, 0, 1);
    r.L_o = float3(0, 0, 0);
    r.w_sum = 0.0;
    r.m = 0.0;
    r.W = 0.0;
    return r;
}

GiReservoir gi_unpack(GiReservoirPacked p) {
    GiReservoir r;
    r.x_v = p.v0.xyz;
    r.m = p.v0.w;
    r.x_s = p.v1.xyz;
    r.n_s = oct16_unpack(asuint(p.v1.w));
    r.L_o = p.v2.xyz;
    r.W = p.v2.w;
    r.w_sum = p.v3.x;
    return r;
}

GiReservoirPacked gi_pack(GiReservoir r) {
    GiReservoirPacked p;
    p.v0 = float4(r.x_v, r.m);
    p.v1 = float4(r.x_s, asfloat(oct16_pack(r.n_s)));
    p.v2 = float4(r.L_o, r.W);
    p.v3 = float4(r.w_sum, 0.0, 0.0, 0.0);
    return p;
}

float gi_p_hat(float3 L_o) {
    return luminance(L_o);
}

// |J| for shifting a sample at (x_s, n_s) from a source anchor xv_src to a
// destination anchor xv_dst (solid-angle measure ratio d_omega_dst /
// d_omega_src). 0 on degenerate geometry or outside the clamp window.
float gi_jacobian(float3 x_s, float3 n_s, float3 xv_dst, float3 xv_src) {
    float3 to_dst = xv_dst - x_s;
    float3 to_src = xv_src - x_s;
    float d2_dst = dot(to_dst, to_dst);
    float d2_src = dot(to_src, to_src);
    if (d2_dst <= 1e-8 || d2_src <= 1e-8)
        return 0.0;
    // n_s is the face-forward geometric normal recorded at the secondary
    // hit. Reconnection through its back side is not a valid shift.
    float cos_dst = dot(n_s, to_dst) / sqrt(d2_dst);
    float cos_src = dot(n_s, to_src) / sqrt(d2_src);
    if (cos_dst <= 1e-4)
        return 0.0;
    if (cos_src <= 1e-4)
        return 0.0;
    float j = (cos_dst / cos_src) * (d2_src / d2_dst);
    return (j >= RESTIR_GI_J_MIN && j <= RESTIR_GI_J_MAX) ? j : 0.0;
}

// Shifted merge target of src's sample at a destination surface: 0 when the
// sample sits below the destination horizon or the Jacobian is rejected
// (merge-rejection gates only — never part of the target itself, which would
// lose energy). Visibility is deliberately not part of the reuse target.
float gi_shift_target(GiReservoir src, float3 xv_dst, float3 n_v_dst) {
    if (dot(n_v_dst, src.x_s - xv_dst) <= 0.0)
        return 0.0;
    return gi_p_hat(src.L_o) * gi_jacobian(src.x_s, src.n_s, xv_dst, src.x_v);
}

// Support predicate for the Alg. 6 / GRIS Z denominator: could the domain of
// a surface (xv_dom, n_v_dom) have produced a winner currently anchored at
// xv_anchor? (The reverse shift's target > 0.)
bool gi_supports(float3 x_s, float3 n_s, float3 L_o,
                 float3 xv_anchor, float3 xv_dom, float3 n_v_dom) {
    if (gi_p_hat(L_o) <= 0.0)
        return false;
    if (dot(n_v_dom, x_s - xv_dom) <= 0.0)
        return false;
    return gi_jacobian(x_s, n_s, xv_dom, xv_anchor) > 0.0;
}

// Stream one initial candidate with RIS weight w = p_hat / p_source (both in
// this pixel's solid-angle domain — no Jacobian). w == 0 still counts M.
void gi_update(inout GiReservoir r, float3 x_s, float3 n_s, float3 L_o,
               float w, inout uint rng_state) {
    r.w_sum += w;
    r.m += 1.0;
    if (w > 0.0 && rand(rng_state) * r.w_sum <= w) {
        r.x_s = x_s;
        r.n_s = n_s;
        r.L_o = L_o;
    }
}

// Merge a finalized reservoir; p_hat_shifted is gi_shift_target of other's
// sample at THIS pixel. Clamp other.m before calling for the temporal M-clamp.
//
// A source reservoir with zero accumulated weight is still a valid stream of
// `other.m` null candidates. Its confidence must enter the normalization even
// though it cannot replace the selected sample; otherwise reuse is
// conditioned on the source path finding light and the GI estimate brightens.
// The return value says that the source domain/confidence was folded in, not
// that its selected sample had non-zero shifted weight.
bool gi_merge(inout GiReservoir r, GiReservoir other, float p_hat_shifted,
              inout uint rng_state) {
    if (other.m <= 0.0)
        return false;

    r.m += other.m;

    float p_hat_source = gi_p_hat(other.L_o);
    if (other.w_sum <= 0.0 || p_hat_source <= 0.0
        || p_hat_shifted <= 0.0)
        return true;

    // Re-stream the source's exact accumulated mass in the destination
    // domain. This remains correct when its previous pass used a Z
    // denominator: W*M cannot reconstruct w_sum in that case.
    float w = p_hat_shifted * other.w_sum / p_hat_source;
    r.w_sum += w;
    if (w > 0.0 && rand(rng_state) * r.w_sum <= w) {
        r.x_s = other.x_s;
        r.n_s = other.n_s;
        r.L_o = other.L_o;
    }
    return true;
}

// W = w_sum / (denom * p_hat(winner)), with the *unscaled* target evaluated
// in the destination pixel's domain. Biased reuse passes r.m; unbiased passes
// Z. The caller re-evaluates the selected sample after streaming.
void gi_finalize(inout GiReservoir r, float denom) {
    float p = gi_p_hat(r.L_o);
    r.W = (p > 0.0 && denom > 0.0) ? r.w_sum / (denom * p) : 0.0;
}
