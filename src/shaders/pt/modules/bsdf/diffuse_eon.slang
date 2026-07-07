// Energy-preserving Oren–Nayar diffuse: Fujii form + EON multiple-scattering
// compensation (d'Eon & Weidlich, JCGT 2024; BIGPLAN §3.6). Closed-form
// directional albedo verified against numeric integration.
//
// Local frame, z = shading normal; f returns BSDF * |cos(theta_i)|.
// sigma = base_diffuse_roughness in [0, 1]; rho = base_weight * base_color.
// Sampling is cosine-weighted (pdf = mu_i / PI) — close enough to the lobe
// shape; exact CLTC sampling is a documented later upgrade.
import sampling;

static const float CONST1_FON = 0.5 - 2.0 / (3.0 * PI);
static const float CONST2_FON = 2.0 / 3.0 - 28.0 / (15.0 * PI);

// Directional albedo of the rho=1 Fujii Oren–Nayar lobe (exact closed form).
float eon_albedo(float mu, float sigma) {
    float af = 1.0 / (1.0 + CONST1_FON * sigma);
    float bf = sigma * af;
    float si = sqrt(saturate(1.0 - mu * mu));
    float g = si * (acos(clamp(mu, -1.0, 1.0)) - si * mu)
            + (2.0 / 3.0) * ((si / max(mu, 1e-7)) * (1.0 - si * si * si) - si);
    return af + (bf * INV_PI) * g;
}

// Average (cosine-weighted hemispherical) albedo of the rho=1 lobe.
float eon_albedo_avg(float sigma) {
    float af = 1.0 / (1.0 + CONST1_FON * sigma);
    return af * (1.0 + CONST2_FON * sigma);
}

// Full EON eval: single-scatter Fujii ON + multiple-scatter compensation.
// wo.z and wi.z must both be > 0 (caller guards); returns f * |cos|.
float3 eon_eval(float3 rho, float sigma, float3 wo, float3 wi, out float pdf) {
    float mu_i = wi.z;
    float mu_o = wo.z;
    pdf = max(mu_i, 0.0) * INV_PI;
    if (mu_i <= 0.0 || mu_o <= 0.0)
        return float3(0, 0, 0);

    float af = 1.0 / (1.0 + CONST1_FON * sigma);
    float bf = sigma * af;

    // Fujii Oren–Nayar single scattering
    float s = dot(wo, wi) - mu_i * mu_o;
    float t = s > 0.0 ? max(mu_i, mu_o) : 1.0;
    float3 f_ss = (rho * INV_PI) * (af + bf * s / t);

    // EON energy compensation. At sigma = 0 the lobe is Lambertian and the
    // albedos are exactly 1, so comp = 0; the clamp only guards the 1/(1-e)
    // factors against inf * 0 = NaN there.
    float e_avg = eon_albedo_avg(sigma);
    float one_minus_e_avg = max(1.0 - e_avg, 1e-6);
    float3 rho_ms = (rho * rho) * e_avg
                  / ((1.0 - rho * one_minus_e_avg) * one_minus_e_avg);
    float comp = (1.0 - eon_albedo(mu_i, sigma)) * (1.0 - eon_albedo(mu_o, sigma));
    float3 f_ms = rho_ms * INV_PI * comp;

    return (f_ss + f_ms) * mu_i;
}
