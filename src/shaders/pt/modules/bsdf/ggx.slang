// Anisotropic GGX microfacet core (BIGPLAN §3.4): NDF, height-correlated
// Smith masking, VNDF sampling via spherical caps (Dupuy & Benyoub 2023),
// and the reflection/refraction eval + pdf pairs (Walter 2007).
//
// Everything works in the shading-local frame with z = shading normal and
// requires wo.z > 0 (the caller flips the frame to the incident side).
// Returned f values EXCLUDE the Fresnel factor (the caller applies exact
// dielectric F, F82 conductor tint, or thin-film Fresnel at mu_h) and
// INCLUDE the |cos(theta_i)| factor. pdfs are in solid angle.
import sampling;

static const float ALPHA_MIN = 1e-4;

// Spec roughness mapping: isotropic alpha = r^2; anisotropy stretches the
// tangent axis: at = r^2 * sqrt(2 / (1 + (1-a)^2)), ab = (1-a) * at.
// A floor keeps D/pdf finite; r = 0 behaves as a near-delta lobe whose MIS
// weight is ~1 automatically (deviation from the plan's delta sentinel,
// chosen for robustness — no special-cased delta bookkeeping anywhere).
float2 roughness_to_alpha(float roughness, float anisotropy) {
    float r2 = roughness * roughness;
    float one_minus_a = 1.0 - anisotropy;
    float at = r2 * sqrt(2.0 / (1.0 + one_minus_a * one_minus_a));
    float ab = one_minus_a * at;
    return max(float2(at, ab), float2(ALPHA_MIN, ALPHA_MIN));
}

float ggx_ndf(float3 m, float2 alpha) {
    float x = m.x / alpha.x;
    float y = m.y / alpha.y;
    float d = x * x + y * y + m.z * m.z;
    return 1.0 / (PI * alpha.x * alpha.y * d * d);
}

float ggx_lambda(float3 w, float2 alpha) {
    float a2 = alpha.x * alpha.x * w.x * w.x + alpha.y * alpha.y * w.y * w.y;
    float z2 = w.z * w.z;
    if (z2 <= 0.0)
        return 0.0;
    return 0.5 * (-1.0 + sqrt(1.0 + a2 / z2));
}

float ggx_g1(float3 w, float2 alpha) {
    return 1.0 / (1.0 + ggx_lambda(w, alpha));
}

float ggx_g2(float3 wo, float3 wi, float2 alpha) {
    return 1.0 / (1.0 + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
}

// Visible-normal sampling, spherical-cap formulation. wo.z must be > 0.
float3 ggx_sample_vndf(float3 wo, float2 alpha, float2 xi) {
    // stretch to the hemisphere configuration
    float3 v = normalize(float3(alpha.x * wo.x, alpha.y * wo.y, wo.z));
    // sample the spherical cap that the visible normals subtend
    float phi = TWO_PI * xi.x;
    float z = (1.0 - xi.y) * (1.0 + v.z) - v.z;
    float s = sqrt(saturate(1.0 - z * z));
    float3 c = float3(s * cos(phi), s * sin(phi), z);
    float3 h = c + v;
    // unstretch
    return normalize(float3(alpha.x * h.x, alpha.y * h.y, max(h.z, 0.0)));
}

// pdf of ggx_sample_vndf producing microfacet normal m.
float ggx_vndf_pdf(float3 wo, float3 m, float2 alpha) {
    float g1 = ggx_g1(wo, alpha);
    float d = ggx_ndf(m, alpha);
    return g1 * d * abs(dot(wo, m)) / max(abs(wo.z), 1e-8);
}

// --- Reflection -----------------------------------------------------------
// f_r * |cos| = F * D * G2 / (4 |wo.z|); this returns the F-less part.
// mu_h receives |wo . h| for the caller's Fresnel evaluation.

float ggx_reflect_eval(float3 wo, float3 wi, float2 alpha, out float pdf, out float mu_h) {
    pdf = 0.0;
    mu_h = 1.0;
    if (wo.z <= 0.0 || wi.z <= 0.0)
        return 0.0;
    float3 h = normalize(wo + wi);
    mu_h = saturate(dot(wo, h));
    if (mu_h <= 0.0)
        return 0.0;
    float d = ggx_ndf(h, alpha);
    // pdf(wi) = pdf(m) / (4 |wo.m|) = G1 * D / (4 |wo.z|)
    pdf = ggx_g1(wo, alpha) * d / (4.0 * max(wo.z, 1e-8));
    return d * ggx_g2(wo, wi, alpha) / (4.0 * max(wo.z, 1e-8));
}

// --- Refraction (Walter 2007) ---------------------------------------------
// eta = n(wo side) / n(wi side). h is oriented to wo's hemisphere; with
// c_o = dot(wo,h) > 0 and c_i = dot(wi,h) < 0:
//   denom     = c_i + eta * c_o
//   jacobian  = |c_i| / denom^2                       (dw_m / dw_i)
//   f_t * |cos| = |c_i| |c_o| / |wo.z| * eta^2 * (1 - F) * G2 * D / denom^2
// The eta^2 is the radiance-compression factor (Walter eq. 21); it cancels
// over enter+exit pairs so closed shells stay white in the furnace. The
// (1 - F) factor is excluded here — the caller applies it.

float ggx_refract_jacobian(float c_i, float c_o, float eta) {
    float denom = c_i + eta * c_o;
    return abs(c_i) / max(denom * denom, 1e-12);
}

float ggx_transmit_eval(float3 wo, float3 wi, float2 alpha, float eta, out float pdf, out float mu_h) {
    pdf = 0.0;
    mu_h = 1.0;
    if (wo.z <= 0.0 || wi.z >= 0.0)
        return 0.0;

    // half vector of the refraction pair, oriented to wo's side
    float3 h = -(wi + eta * wo);
    float len = length(h);
    if (len <= 1e-9)
        return 0.0;
    h /= len;
    if (h.z < 0.0)
        h = -h;

    float c_o = dot(wo, h);
    float c_i = dot(wi, h);
    if (c_o <= 0.0 || c_i >= 0.0)
        return 0.0; // not a valid refraction configuration
    mu_h = c_o;

    float d = ggx_ndf(h, alpha);
    float g2 = ggx_g2(wo, wi, alpha);
    float jac = ggx_refract_jacobian(c_i, c_o, eta);

    pdf = ggx_vndf_pdf(wo, h, alpha) * jac;
    // = |c_i| |c_o| eta^2 G2 D / (|wo.z| denom^2), via jac = |c_i| / denom^2
    return c_o / max(wo.z, 1e-8) * eta * eta * g2 * d * jac;
}
