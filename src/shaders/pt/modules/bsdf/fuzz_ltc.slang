// Fuzz/sheen via linearly transformed cosines (BIGPLAN §3.9): Zeltner,
// Burley & Chiang, "Practical Multiple-Scattering Sheen Using Linearly
// Transformed Cosines" (SIGGRAPH 2022 talk).
//
// Provenance: instead of vendoring the paper's 32x32 binary table, this
// ports MaterialX's rational fits of the LTC coefficients and directional
// albedo (libraries/pbrlib/genglsl/lib/mx_microfacet_sheen.glsl, Apache-2.0
// — mx_zeltner_sheen_ltc_aInv/bInv/dir_albedo), which the plan lists as an
// approved data source. Deviation from the plan: no LUT slot 16 needed.
//
// The LTC density is both the normalized lobe (f * cos = color * R * D) and
// its own sampling pdf, so sample/eval consistency is exact by construction.
// Frame: shading-local, z = normal, wo.z > 0; the LTC x-axis is aligned to
// wo's azimuth.
import sampling;

static const float FUZZ_R_MIN = 0.01; // fits are ill-conditioned below (MaterialX clamp)

// Gaussian fit to the directional albedo table R(mu_o, roughness).
float fuzz_dir_albedo(float x, float y) {
    y = clamp(y, FUZZ_R_MIN, 1.0);
    float s = y * (0.0206607 + 1.58491 * y) / (0.0379424 + y * (1.32227 + y));
    float m = y * (-0.193854 + y * (-1.14885 + y * (1.7932 - 0.95943 * y * y))) / (0.046391 + y);
    float o = y * (0.000654023 + (-0.0207818 + 0.119681 * y) * y) / (1.26264 + y * (-1.92021 + y));
    float d = (x - m) / s;
    return saturate(exp(-0.5 * d * d) / (s * sqrt(TWO_PI)) + o);
}

// Rational fits to the LTC matrix coefficients (aInv = 1/a, bInv = -b/a).
float fuzz_ltc_a_inv(float x, float y) {
    return (2.58126 * x + 0.813703 * y) * y / (1.0 + 0.310327 * x * x + 2.60994 * x * y);
}

float fuzz_ltc_b_inv(float x, float y) {
    return sqrt(1.0 - x) * (y - 1.0) * y * y * y
         / (0.0000254053 + 1.71228 * x - 1.71506 * x * y + 1.34174 * y * y);
}

// LTC frame: rotate the tangent plane so +x points along wo's azimuth.
void fuzz_frame(float3 wo, out float3 fx, out float3 fy) {
    float len_sq = dot(wo.xy, wo.xy);
    if (len_sq > 1e-12) {
        float inv = 1.0 / sqrt(len_sq);
        fx = float3(wo.x * inv, wo.y * inv, 0);
    } else {
        fx = float3(1, 0, 0); // normal incidence: any azimuth
    }
    fy = float3(-fx.y, fx.x, 0); // z cross fx
}

// Normalized LTC density D(wi): the fuzz lobe is color * R * D and D is the
// exact sampling pdf. D = wi_ltc.z * aInv^2 / (pi * |Minv wi|^4).
float fuzz_ltc_density(float3 wo, float3 wi, float roughness) {
    if (wo.z <= 0.0 || wi.z <= 0.0)
        return 0.0;
    float mu = saturate(wo.z);
    float r = clamp(roughness, FUZZ_R_MIN, 1.0);

    float3 fx, fy;
    fuzz_frame(wo, fx, fy);
    float3 w = float3(dot(wi, fx), dot(wi, fy), wi.z);

    float a_inv = fuzz_ltc_a_inv(mu, r);
    float b_inv = fuzz_ltc_b_inv(mu, r);
    float3 wt = float3(a_inv * w.x + b_inv * w.z, a_inv * w.y, w.z);
    float len_sq = dot(wt, wt);
    return w.z * a_inv * a_inv / (PI * max(len_sq * len_sq, 1e-12));
}

// Sample the LTC lobe; pdf == fuzz_ltc_density(wo, wi, roughness).
float3 fuzz_sample(float3 wo, float roughness, float2 xi, out float pdf) {
    pdf = 0.0;
    float mu = saturate(wo.z);
    float r = clamp(roughness, FUZZ_R_MIN, 1.0);

    float3 wc = sample_cosine_hemisphere(xi.x, xi.y);
    float a_inv = fuzz_ltc_a_inv(mu, r);
    float b_inv = fuzz_ltc_b_inv(mu, r);

    // w = M * wc with M = [[1/aInv, 0, -bInv/aInv], [0, 1/aInv, 0], [0, 0, 1]]
    float3 w = float3(wc.x / a_inv - wc.z * b_inv / a_inv, wc.y / a_inv, wc.z);
    float len_sq = dot(w, w);
    if (len_sq <= 1e-12)
        return float3(0, 0, 1);
    w /= sqrt(len_sq);

    // cosPDF(w.z) * (aInv * lenSq)^2, lenSq from the unnormalized w
    pdf = w.z <= 0.0 ? 0.0 : (w.z / PI) * a_inv * a_inv * len_sq * len_sq;

    float3 fx, fy;
    fuzz_frame(wo, fx, fy);
    return w.x * fx + w.y * fy + float3(0, 0, w.z);
}
