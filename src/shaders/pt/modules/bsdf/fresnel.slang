// Fresnel terms for the OpenPBR BSDF (BIGPLAN §3.5).
//
// Conventions used across the BSDF modules:
//   eta       = n_incident / n_transmitted along the direction of travel
//               (entering glass from air: eta = 1/1.5).
//   mu        = |cos| of the angle against the (micro)normal, always >= 0.
// All formulas are exact except where marked as fits.

// Exact unpolarized dielectric Fresnel reflectance. Returns 1 on TIR.
float fresnel_dielectric(float mu_i, float eta) {
    float mu_t_sq = 1.0 - eta * eta * (1.0 - mu_i * mu_i);
    if (mu_t_sq <= 0.0)
        return 1.0; // total internal reflection
    float mu_t = sqrt(mu_t_sq);
    float r_perp = (eta * mu_i - mu_t) / (eta * mu_i + mu_t);
    float r_par = (mu_i - eta * mu_t) / (mu_i + eta * mu_t);
    return 0.5 * (r_perp * r_perp + r_par * r_par);
}

// specular_weight remap (OpenPBR spec, verbatim): scales the *effective IOR*
// instead of the reflectance so the lobe stays physical. ior here is the
// absolute specular_ior; returns the remapped absolute IOR to build eta from.
float remap_specular_ior(float ior, float specular_weight) {
    float f0_sqrt = (1.0 - ior) / (1.0 + ior);
    float f0 = f0_sqrt * f0_sqrt;
    float epsilon = sign(ior - 1.0) * sqrt(specular_weight * f0);
    return (1.0 + epsilon) / (1.0 - epsilon);
}

// Conductor F82-tint model (OpenPBR spec, verbatim; mu_bar = 1/7).
// f0 = base_weight * base_color, tint = specular_color.
float3 fresnel_f82(float mu, float3 f0, float3 tint) {
    const float mu_bar = 1.0 / 7.0;
    const float denom = mu_bar * pow(1.0 - mu_bar, 6.0); // mu_bar (1-mu_bar)^6

    float3 f_schlick_mu = f0 + (1.0 - f0) * pow(1.0 - mu, 5.0);
    float3 f_schlick_bar = f0 + (1.0 - f0) * pow(1.0 - mu_bar, 5.0);
    float3 f_bar = tint * f_schlick_bar;

    float factor = mu * pow(1.0 - mu, 6.0) / denom;
    return saturate(f_schlick_mu - factor * (f_schlick_bar - f_bar));
}

// -- Average (hemispherical) Fresnel fits, for energy compensation and lobe
//    selection weights ---------------------------------------------------

// Kulla–Conty fit of the average dielectric Fresnel for eta in (1, 3].
// Pass the "dense side" ratio n_t/n_i > 1; use fresnel_avg_internal for the
// reciprocal case.
float fresnel_avg_dielectric(float eta) {
    if (eta <= 1.0)
        return 0.0; // eta == 1 reflects nothing; below 1 use the internal form
    return (eta - 1.0) / (4.08567 + 1.00071 * eta);
}

// Average Fresnel seen from inside the dense medium (hemispherical
// reciprocity relation).
float fresnel_avg_internal(float eta) {
    float f_avg = fresnel_avg_dielectric(eta);
    return 1.0 - (1.0 - f_avg) / (eta * eta);
}

// Analytic average of Schlick over the cosine-weighted hemisphere:
// integral of 2 mu (f0 + (1-f0)(1-mu)^5) dmu = f0 + (1-f0)/21.
float3 fresnel_avg_conductor(float3 f0) {
    return f0 + (1.0 - f0) / 21.0;
}
