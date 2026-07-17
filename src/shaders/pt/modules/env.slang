// Environment importance sampling: NEE samples for the skybox cubemap and
// the solid-angle pdf that MIS-weights BSDF rays escaping to it.
//
// The host (Scene::build_env_sampler) downsamples the cubemap to a fixed
// 6 x S x S luminance grid, weights each coarse texel by its solid angle and
// uploads the flat unnormalized CDF (last entry == total power, 0 => env
// sampling disabled). Sampling picks a coarse texel from the CDF and jitters
// uniformly in the texel's (u, v); radiance always comes from the full-res
// skybox sample, so the grid resolution only shapes the pdf — the estimate
// stays unbiased as long as the box-filtered grid keeps every lit region
// nonzero (BSDF sampling covers anything it loses to underflow).
//
// The pdf of a uniform-(u, v) jitter is analytic — no per-texel solid angle
// table: with face coords s, t in [-1, 1],
//   pdf(w) = P(texel) * S^2 * (1 + s^2 + t^2)^(3/2) / 4    [per steradian]
// env_sample and env_pdf both use it, so the reported pdf is exactly the
// sampled density. Face selection/orientation matches the Vulkan cube-map
// convention so the host-built grid lines up with skybox.Sample(dir).
import bindings;
import rng;

// Must match ENV_CDF_FACE_SIZE in scene/mod.rs.
static const uint ENV_CDF_FACE_SIZE = 64;
static const uint ENV_CDF_ENTRIES = 6 * ENV_CDF_FACE_SIZE * ENV_CDF_FACE_SIZE;

// The dimension check guards scenes uploaded without an env region; the
// 16-B descriptor alignment over-reports by at most 3 floats, which can
// never turn a missing region into a valid one (see the light_cdf note in
// lights.slang).
bool env_enabled() {
    uint n, stride;
    env_cdf.GetDimensions(n, stride);
    return n >= ENV_CDF_ENTRIES && env_cdf[ENV_CDF_ENTRIES - 1] > 0.0;
}

// (face, s, t) -> direction, Vulkan cube face order +X -X +Y -Y +Z -Z.
float3 env_face_dir(uint face, float s, float t) {
    switch (face) {
    case 0:  return float3( 1.0,   -t,   -s);
    case 1:  return float3(-1.0,   -t,    s);
    case 2:  return float3(   s,  1.0,    t);
    case 3:  return float3(   s, -1.0,   -t);
    case 4:  return float3(   s,   -t,  1.0);
    default: return float3(  -s,   -t, -1.0);
    }
}

// direction -> (face, s, t); inverse of env_face_dir on the face interiors.
uint env_dir_face(float3 d, out float2 st) {
    float3 a = abs(d);
    uint face;
    float sc, tc, ma;
    if (a.x >= a.y && a.x >= a.z) {
        face = d.x >= 0.0 ? 0 : 1;
        ma = a.x;
        sc = d.x >= 0.0 ? -d.z : d.z;
        tc = -d.y;
    } else if (a.y >= a.z) {
        face = d.y >= 0.0 ? 2 : 3;
        ma = a.y;
        sc = d.x;
        tc = d.y >= 0.0 ? d.z : -d.z;
    } else {
        face = d.z >= 0.0 ? 4 : 5;
        ma = a.z;
        sc = d.z >= 0.0 ? d.x : -d.x;
        tc = -d.y;
    }
    st = float2(sc, tc) / max(ma, 1e-20);
    return face;
}

struct EnvSample {
    float3 dir;      // world space, normalized
    float3 radiance;
    float pdf;       // solid-angle, before light-selection probability
};

// Pure form: u_sel picks the coarse texel from the CDF, uv jitters inside it.
// Callers supply the randoms (rescaled low-discrepancy picks in lights.slang,
// plain PCG draws via the inout-uint wrapper below).
bool env_sample(float u_sel, float2 uv, out EnvSample es) {
    es.dir = float3(0, 0, 1);
    es.radiance = float3(0, 0, 0);
    es.pdf = 0.0;

    float total = env_cdf[ENV_CDF_ENTRIES - 1];
    if (total <= 0.0)
        return false;

    float target = u_sel * total;
    uint lo = 0;
    uint hi = ENV_CDF_ENTRIES - 1;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (env_cdf[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    float prev = lo > 0 ? env_cdf[lo - 1] : 0.0;
    float p_texel = (env_cdf[lo] - prev) / total;
    if (p_texel <= 0.0)
        return false;

    const uint S = ENV_CDF_FACE_SIZE;
    uint face = lo / (S * S);
    uint rem = lo - face * S * S;
    float u = (float(rem % S) + uv.x) / float(S);
    float v = (float(rem / S) + uv.y) / float(S);
    float s = 2.0 * u - 1.0;
    float t = 2.0 * v - 1.0;

    float k = 1.0 + s * s + t * t;
    es.dir = normalize(env_face_dir(face, s, t));
    es.pdf = p_texel * float(S * S) * k * sqrt(k) * 0.25;
    es.radiance = skybox.SampleLevel(es.dir, 0).rgb;
    return es.pdf > 0.0;
}

// Legacy PCG signature (ReSTIR candidate generation): draws the three
// randoms in the original order, so existing streams are unchanged.
bool env_sample(inout uint rng_state, out EnvSample es) {
    float u_sel = rand(rng_state);
    float2 uv = float2(rand(rng_state), rand(rng_state));
    return env_sample(u_sel, uv, es);
}

// Solid-angle pdf env_sample would have used for an arbitrary direction —
// the competing-estimator term for MIS at env hits. 0 when env sampling is
// off or the texel has no power (BSDF hits there keep full weight).
float env_pdf(float3 dir) {
    float total = env_cdf[ENV_CDF_ENTRIES - 1];
    if (total <= 0.0)
        return 0.0;

    const uint S = ENV_CDF_FACE_SIZE;
    float2 st;
    uint face = env_dir_face(dir, st);
    uint tx = min(uint((st.x * 0.5 + 0.5) * float(S)), S - 1);
    uint ty = min(uint((st.y * 0.5 + 0.5) * float(S)), S - 1);
    uint idx = (face * S + ty) * S + tx;

    float prev = idx > 0 ? env_cdf[idx - 1] : 0.0;
    float p_texel = (env_cdf[idx] - prev) / total;
    if (p_texel <= 0.0)
        return 0.0;

    float k = 1.0 + st.x * st.x + st.y * st.y;
    return p_texel * float(S * S) * k * sqrt(k) * 0.25;
}
