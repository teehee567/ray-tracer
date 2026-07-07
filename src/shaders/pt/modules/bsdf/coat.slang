// Coat slab effects on the base below it (BIGPLAN §3.8). The coat's own GGX
// reflection lobe lives in openpbr.slang; this module provides the three
// modifiers: attenuation/absorption, darkening, and base roughening.
import fresnel;
import albedo_luts;

// Darkening factor Delta = (1 - K) / (1 - Eb * K), K = internal hemispherical
// reflectance of the coat interface, Eb = luminance of the base albedo
// estimate (the AOV albedo, (1-M)*rho + M*F0). Models the brightening loss
// from light multiply-reflected between coat underside and base.
// Shape per spec §"Coat darkening" (standard form; flagged for verification
// against the spec text — BIGPLAN risk #5).
float coat_darkening_delta(float coat_ior, float base_albedo_lum) {
    float k = fresnel_avg_internal(max(coat_ior, 1.0 + 1e-4));
    return (1.0 - k) / max(1.0 - saturate(base_albedo_lum) * k, 1e-4);
}

// Attenuation of everything under the coat:
// A = lerp(1, coat_color * (1 - E_coat(wo)) * D_darken, coat_weight),
// D_darken = lerp(1, Delta, coat_weight * coat_darkening).
// coat_color absorption is applied once, view-independently (v1; the
// Beer-through-slab average is the documented stretch goal).
float3 coat_attenuation(float mu_o, float coat_weight, float3 coat_color,
                        float coat_roughness, float coat_eta,
                        float coat_darkening, float base_albedo_lum, float coat_ior_abs) {
    float e_coat = e_dielectric(mu_o, coat_roughness, coat_eta).x;
    float delta = coat_darkening_delta(coat_ior_abs, base_albedo_lum);
    float d_darken = lerp(1.0, delta, coat_weight * coat_darkening);
    return lerp(float3(1, 1, 1), coat_color * (1.0 - e_coat) * d_darken, coat_weight);
}

// The coat blurs the specular/metal lobes under it:
// r' = lerp(r, min(1, (r^4 + 2 rc^4)^(1/4)), coat_weight).
// Constant per spec §coat (flagged for verification — BIGPLAN risk #5).
float coat_roughen_base(float r_base, float r_coat, float coat_weight) {
    float r4 = r_base * r_base * r_base * r_base;
    float rc4 = r_coat * r_coat * r_coat * r_coat;
    float roughened = min(1.0, pow(r4 + 2.0 * rc4, 0.25));
    return lerp(r_base, roughened, coat_weight);
}
