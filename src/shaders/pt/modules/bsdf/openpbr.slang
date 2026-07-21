// OpenPBR Surface assembly (BIGPLAN §3.1–§3.3, §3.13): parameter struct,
// legacy Disney-buffer adapter, lobe attenuation chain, selection weights,
// and the sample / eval / pdf triple.
//
// Runtime lobes (flat sum, §3.2):
//   f = C*f_coat
//     + Acoat * ( M*f_metal
//               + (1-M) * ( f_dielec_R + T*f_dielec_T
//                         + (1-T) * Aspec * f_diffuse ) )
// with Acoat/Aspec computable from wo alone, so the same factors drive lobe
// selection. Deviation from the §3.2 formula as written: Aspec multiplies
// only the diffuse/SSS below the interface, NOT f_dielec_T — the Walter
// transmission lobe already carries its own (1-F) factor, and attenuating it
// again would double-count interface Fresnel (glass would darken).
//
// Sample/eval/pdf consistency is by construction: sampling picks a lobe from
// the selection CDF, then f and pdf are always evaluated with the FULL
// mixture (one-sample MIS over lobes).
//
// SSS (§3.12, B4): thin-walled surfaces get a diffuse EON transmission lobe
// with subsurface_color (two-sided leaf). Thick surfaces enter the random
// walk through the dielectric interface (EVENT_TRANSMIT_SSS) when the
// integrator tracks media — compiled with -DPT_SSS_WALK, wavefront shade
// only. Without the define (megakernel: no path_media state) thick SSS keeps
// the documented v1 fallback: subsurface_weight lerps the diffuse color
// toward subsurface_color.
import layouts;
import sampling;
import rng;
import sampler;
import fresnel;
import ggx;
import diffuse_eon;
import albedo_luts;
import coat;
import fuzz_ltc;
import thin_film;

// --- Events ----------------------------------------------------------------

static const uint EVENT_REFLECT = 0;
static const uint EVENT_TRANSMIT_MEDIUM = 1;
static const uint EVENT_TRANSMIT_SSS = 2;
static const uint EVENT_PASSTHROUGH = 3;

// --- Geometry handoff (built by surface.slang in the shade prologue) --------

struct SurfaceGeom {
    float3 p;        // hit position
    float3 ng;       // geometric normal (triangle plane, front side)
    float3 t;        // shading tangent (frame after normal mapping)
    float3 b;        // shading bitangent
    float3 n;        // shading normal
    float2 uv;
    bool backface;   // dot(face_normal, ray.dir) > 0 at arrival
};

float3 geom_to_local(SurfaceGeom g, float3 w) {
    return float3(dot(w, g.t), dot(w, g.b), dot(w, g.n));
}

float3 geom_to_world(SurfaceGeom g, float3 v) {
    return v.x * g.t + v.y * g.b + v.z * g.n;
}

struct BsdfSample {
    float3 wi;       // world space
    float3 f;        // BSDF * |cos(theta_i)|
    float pdf;       // solid-angle pdf of the full sampling mixture
    uint event;      // EVENT_*
    bool is_delta;   // passthrough / thin-walled transmit: exclude from MIS
    // LOBE_* the selection CDF picked, or LOBE_NONE if the sample failed
    // before the pick. Diagnostic only — nothing in the integrator reads it;
    // it feeds the debug probe and the lobe-index AOV.
    uint lobe;
};

// --- Full OpenPBR parameter set (post-texturing), spec defaults -------------

struct OpenPBRSurface {
    // base
    float3 base_color;       // base_weight folded in (rho = weight * color)
    float base_metalness;
    float base_diffuse_roughness;
    // specular
    float3 specular_color;
    float specular_weight;
    float specular_roughness;
    float specular_anisotropy;
    float specular_ior;
    // transmission
    float transmission_weight;
    float3 transmission_color;
    float transmission_depth;
    float3 transmission_scatter;
    float transmission_scatter_anisotropy;
    float transmission_dispersion_scale;
    float transmission_dispersion_abbe;
    // subsurface
    float subsurface_weight;
    float3 subsurface_color;
    float subsurface_radius;
    float3 subsurface_radius_scale;
    float subsurface_scatter_anisotropy;
    // coat
    float coat_weight;
    float3 coat_color;
    float coat_roughness;
    float coat_roughness_anisotropy;
    float coat_ior;
    float coat_darkening;
    // fuzz
    float fuzz_weight;
    float3 fuzz_color;
    float fuzz_roughness;
    // thin film
    float thin_film_weight;
    float thin_film_thickness_um;
    float thin_film_ior;
    // emission (radiance units)
    float3 emission;
    // geometry
    float geometry_opacity;
    bool thin_walled;
};

OpenPBRSurface openpbr_default() {
    OpenPBRSurface s;
    s.base_color = float3(0.8, 0.8, 0.8);
    s.base_metalness = 0.0;
    s.base_diffuse_roughness = 0.0;
    s.specular_color = float3(1, 1, 1);
    s.specular_weight = 1.0;
    s.specular_roughness = 0.3;
    s.specular_anisotropy = 0.0;
    s.specular_ior = 1.5;
    s.transmission_weight = 0.0;
    s.transmission_color = float3(1, 1, 1);
    s.transmission_depth = 0.0;
    s.transmission_scatter = float3(0, 0, 0);
    s.transmission_scatter_anisotropy = 0.0;
    s.transmission_dispersion_scale = 0.0;
    s.transmission_dispersion_abbe = 20.0;
    s.subsurface_weight = 0.0;
    s.subsurface_color = float3(0.8, 0.8, 0.8);
    s.subsurface_radius = 1.0;
    s.subsurface_radius_scale = float3(1.0, 0.5, 0.25);
    s.subsurface_scatter_anisotropy = 0.0;
    s.coat_weight = 0.0;
    s.coat_color = float3(1, 1, 1);
    s.coat_roughness = 0.03;
    s.coat_roughness_anisotropy = 0.0;
    s.coat_ior = 1.6;
    s.coat_darkening = 1.0;
    s.fuzz_weight = 0.0;
    s.fuzz_color = float3(1, 1, 1);
    s.fuzz_roughness = 0.5;
    s.thin_film_weight = 0.0;
    s.thin_film_thickness_um = 0.5;
    s.thin_film_ior = 1.4;
    s.emission = float3(0, 0, 0);
    s.geometry_opacity = 1.0;
    s.thin_walled = false;
    return s;
}

// Disney-hue tint helper: base color normalized to unit luminance.
float3 hue_tint(float3 base_color) {
    float lum = luminance(base_color);
    return lum > 0.0 ? base_color / lum : float3(1, 1, 1);
}

// Legacy adapter (§3.1): existing scenes render through OpenPBR from day one.
// Inputs are the legacy Material's values AFTER texture staging.
OpenPBRSurface openpbr_from_legacy(Material m, float3 base_color, float metallic,
                                   float roughness, float3 emission) {
    OpenPBRSurface s = openpbr_default();
    s.base_color = base_color;
    s.base_metalness = metallic;
    s.specular_roughness = roughness;
    s.specular_anisotropy = m.anisotropic;
    s.specular_color = lerp(float3(1, 1, 1), hue_tint(base_color), m.specular_tint);
    s.fuzz_weight = m.sheen;
    s.fuzz_color = lerp(float3(1, 1, 1), hue_tint(base_color), m.sheen_tint);
    s.fuzz_roughness = 0.5;
    s.coat_weight = m.clearcoat;
    s.coat_roughness = m.clearcoat_roughness;
    s.coat_ior = 1.5;
    s.coat_darkening = 1.0;
    s.transmission_weight = m.spec_trans;
    s.transmission_color = base_color; // depth 0 => interface tint (Beer hack retired)
    s.subsurface_weight = m.subsurface;
    s.subsurface_color = base_color;
    s.specular_ior = m.ior;
    s.emission = emission;
    return s;
}

// --- Lobe context: everything derivable from (surface, wo) ------------------

static const uint LOBE_COAT = 0;
static const uint LOBE_METAL = 1;
static const uint LOBE_DIELEC = 2; // specular reflection + transmission
static const uint LOBE_DIFF = 3;
static const uint LOBE_FUZZ = 4;
static const uint LOBE_SSS = 5;    // walk entry (thick) / EON transmission (thin-walled)
static const uint N_LOBES = 6;
// Diagnostic-only BsdfSample.lobe values outside the selection CDF.
static const uint LOBE_NONE = 6;        // sample failed before the lobe pick
static const uint LOBE_PASSTHROUGH = 7; // geometry_opacity stochastic miss

struct BsdfCtx {
    float3 wo;            // local, wo.z > 0
    float2 alpha_spec;    // post coat-roughening
    float2 alpha_coat;
    float r_spec;         // perceptual roughness post-roughening (LUT axis)
    float eta;            // n(wo side)/n(wi side) of the base dielectric
    float ior;            // absolute remapped specular IOR (>= 1 form)
    float coat_eta;
    float3 f0_metal;
    float f_avg_dielec;   // average Fresnel for ms compensation
    float afz;            // 1 - fuzz_weight * R_fuzz(wo): under the fuzz (§3.9)
    float r_fuzz_albedo;  // R_fuzz(mu_o) — reused by the fuzz lobe itself
    float3 acoat;         // coat attenuation on everything below (§3.8)
    float aspec;          // 1 - E_dielec.R(wo): reaches the diffuse base
    float s_sss;          // active subsurface mix weight S (0 => v1 fallback)
    float3 rho_diff;      // diffuse color (incl. SSS v1 fallback when s_sss == 0)
    float3 trans_tint;    // interface tint (transmission_color when depth==0)
    float w[N_LOBES];     // normalized lobe selection weights
    bool valid;
};

BsdfCtx make_ctx(OpenPBRSurface s, float3 wo_local, bool entering) {
    BsdfCtx c;
    c.wo = wo_local;
    c.valid = wo_local.z > 1e-6;
    float mu_o = max(wo_local.z, 1e-6);

    // coat roughening of the base (§3.8)
    c.r_spec = coat_roughen_base(s.specular_roughness, s.coat_roughness, s.coat_weight);
    c.alpha_spec = roughness_to_alpha(c.r_spec, s.specular_anisotropy);
    c.alpha_coat = roughness_to_alpha(s.coat_roughness, s.coat_roughness_anisotropy);

    // specular_weight remap (§3.5), then facing-dependent relative IOR.
    // Clamp away eta == 1: the refraction Jacobian is singular there, and
    // eta ~ 1 already behaves as a perfect passthrough.
    float ior = remap_specular_ior(max(s.specular_ior, 1.0 + 1e-4), s.specular_weight);
    c.ior = ior;
    c.eta = entering ? 1.0 / ior : ior;
    if (abs(c.eta - 1.0) < 1e-3)
        c.eta = c.eta < 1.0 ? 1.0 - 1e-3 : 1.0 + 1e-3;
    c.coat_eta = entering ? 1.0 / s.coat_ior : s.coat_ior;
    c.f_avg_dielec = entering ? fresnel_avg_dielectric(ior) : fresnel_avg_internal(ior);

    c.f0_metal = s.base_color; // base_weight already folded into base_color

    // SSS mode (§3.12): thin-walled always gets the diffuse transmission
    // lobe; thick surfaces enter the walk only when the integrator tracks
    // media (PT_SSS_WALK) and the interface is hit from the front — backface
    // hits without walk state (open seams) keep the v1 fallback.
#ifdef PT_SSS_WALK
    bool sss_lobe = s.subsurface_weight > 0.0 && (s.thin_walled || entering);
#else
    bool sss_lobe = s.subsurface_weight > 0.0 && s.thin_walled;
#endif
    c.s_sss = sss_lobe ? s.subsurface_weight : 0.0;
    c.rho_diff = sss_lobe ? s.base_color
                          : lerp(s.base_color, s.subsurface_color, s.subsurface_weight);
    c.trans_tint = s.transmission_depth == 0.0 ? s.transmission_color : float3(1, 1, 1);

    float m = s.base_metalness;
    float t = s.transmission_weight;

    // attenuation chain factors (§3.2)
    c.r_fuzz_albedo = fuzz_dir_albedo(mu_o, s.fuzz_roughness);
    c.afz = saturate(1.0 - s.fuzz_weight * c.r_fuzz_albedo);
    float base_albedo_lum = luminance(lerp(c.rho_diff, c.f0_metal, m));
    c.acoat = coat_attenuation(mu_o, s.coat_weight, s.coat_color, s.coat_roughness,
                               c.coat_eta, s.coat_darkening, base_albedo_lum, s.coat_ior);
    float2 e_diel = e_dielectric(mu_o, c.r_spec, c.eta);
    c.aspec = saturate(1.0 - e_diel.x);

    // lobe selection weights (§3.13): luminance of attenuation * albedo estimate
    float below_lum = c.afz * luminance(c.acoat);
    float f0_coat_sqrt = (1.0 - c.coat_eta) / (1.0 + c.coat_eta);
    float f0_coat = f0_coat_sqrt * f0_coat_sqrt;
    float3 spec_f82_est = c.f0_metal * s.specular_color; // rough F82 magnitude proxy

    c.w[LOBE_FUZZ] = s.fuzz_weight * c.r_fuzz_albedo * luminance(s.fuzz_color);
    c.w[LOBE_COAT] = c.afz * s.coat_weight
                   * e_ggx(mu_o, s.coat_roughness, float3(f0_coat, f0_coat, f0_coat)).x;
    c.w[LOBE_METAL] = below_lum * m * s.specular_weight
                    * luminance(e_ggx(mu_o, c.r_spec, spec_f82_est));
    c.w[LOBE_DIELEC] = below_lum * (1.0 - m)
                     * (e_diel.x * luminance(s.specular_color)
                      + t * e_diel.y * luminance(c.trans_tint));
    c.w[LOBE_DIFF] = below_lum * (1.0 - m) * (1.0 - t) * c.aspec
                   * (1.0 - c.s_sss) * luminance(c.rho_diff);
    // aspec here is the mean-(1-F) importance estimate of the interface
    // entry; the sampled lobe carries the exact per-sample (1-F(h)) instead
    // (same reasoning as the header's f_dielec_T deviation).
    c.w[LOBE_SSS] = below_lum * (1.0 - m) * (1.0 - t) * c.aspec * c.s_sss
                  * (s.thin_walled ? luminance(saturate(s.subsurface_color)) : 1.0);

    float w_sum = 0.0;
    for (uint i = 0; i < N_LOBES; i++) {
        c.w[i] = max(c.w[i], 0.0);
        w_sum += c.w[i];
    }
    if (w_sum <= 0.0) {
        c.valid = false;
    } else {
        for (uint i = 0; i < N_LOBES; i++)
            c.w[i] /= w_sum;
    }
    return c;
}

// Probability of picking the reflection branch inside the dielectric lobe,
// given the sampled microfacet's Fresnel. transmission_weight == 0 always
// reflects, so opaque materials never waste samples on dead transmissions.
float dielec_reflect_prob(float f, float t_weight) {
    float denom = f + (1.0 - f) * t_weight;
    return denom > 1e-6 ? f / denom : 1.0;
}

// Effective reflection Fresnel of the base dielectric interface at the half
// vector: exact dielectric F, replaced by the Airy iridescent F when thin
// film is active (§3.10). Shared by eval and sample so the internal
// reflect/transmit probabilities stay consistent with the scored f.
float3 dielec_fresnel_eff(BsdfCtx c, OpenPBRSurface s, float mu_h) {
    float fr = fresnel_dielectric(mu_h, c.eta);
    if (s.thin_film_weight <= 0.0)
        return float3(fr, fr, fr);
    bool entering = c.eta < 1.0;
    float outside_ior = entering ? 1.0 : c.ior;
    float f0_sqrt = (c.ior - 1.0) / (c.ior + 1.0);
    float f0 = f0_sqrt * f0_sqrt;
    float3 airy = tf_eval_iridescence(outside_ior, s.thin_film_ior, mu_h,
                                      s.thin_film_thickness_um * 1000.0,
                                      float3(f0, f0, f0));
    return lerp(float3(fr, fr, fr), saturate(airy), s.thin_film_weight);
}

// Metal Fresnel with the same thin-film substitution over the F82 term.
float3 metal_fresnel_eff(BsdfCtx c, OpenPBRSurface s, float mu_h) {
    float3 f82 = fresnel_f82(mu_h, c.f0_metal, s.specular_color);
    if (s.thin_film_weight > 0.0) {
        float3 airy = tf_eval_iridescence(1.0, s.thin_film_ior, mu_h,
                                          s.thin_film_thickness_um * 1000.0,
                                          clamp(c.f0_metal, 0.0, 0.9999));
        f82 = lerp(f82, saturate(airy), s.thin_film_weight);
    }
    return f82 * s.specular_weight;
}

// --- Full-mixture eval (shared by bsdf_eval and bsdf_sample) ----------------

float3 eval_lobes(BsdfCtx c, OpenPBRSurface s, float3 wi, out float pdf) {
    pdf = 0.0;
    float3 f = float3(0, 0, 0);
    if (!c.valid)
        return f;

    float mu_o = c.wo.z;
    float m = s.base_metalness;
    float t = s.transmission_weight;

    if (wi.z > 0.0) {
        // fuzz on top of everything (§3.9); the LTC density is its own pdf
        if (c.w[LOBE_FUZZ] > 0.0) {
            float d_fuzz = fuzz_ltc_density(c.wo, wi, s.fuzz_roughness);
            f += s.fuzz_weight * s.fuzz_color * c.r_fuzz_albedo * d_fuzz;
            pdf += c.w[LOBE_FUZZ] * d_fuzz;
        }

        // diffuse (EON), attenuated by fuzz + coat + specular interface
        if (c.w[LOBE_DIFF] > 0.0) {
            float pdf_d;
            float3 f_d = eon_eval(c.rho_diff, s.base_diffuse_roughness, c.wo, wi, pdf_d);
            f += c.afz * c.acoat * (1.0 - m) * (1.0 - t) * c.aspec * (1.0 - c.s_sss) * f_d;
            pdf += c.w[LOBE_DIFF] * pdf_d;
        }

        // shared microfacet geometry for metal + dielectric reflection
        float pdf_r, mu_h;
        float spec_core = ggx_reflect_eval(c.wo, wi, c.alpha_spec, pdf_r, mu_h);
        if (spec_core > 0.0) {
            if (c.w[LOBE_METAL] > 0.0) {
                float3 f_metal = metal_fresnel_eff(c, s, mu_h);
                float3 comp = ms_compensation(mu_o, c.r_spec, fresnel_avg_conductor(c.f0_metal));
                f += c.afz * c.acoat * m * spec_core * f_metal * comp;
                pdf += c.w[LOBE_METAL] * pdf_r;
            }
            if (c.w[LOBE_DIELEC] > 0.0) {
                float3 fr = dielec_fresnel_eff(c, s, mu_h);
                float3 comp = ms_compensation(mu_o, c.r_spec, float3(c.f_avg_dielec, c.f_avg_dielec, c.f_avg_dielec));
                f += c.afz * c.acoat * (1.0 - m) * spec_core * fr * s.specular_color * comp;
                pdf += c.w[LOBE_DIELEC] * dielec_reflect_prob(luminance(fr), t) * pdf_r;
            }
        }

        // coat reflection lobe (single scatter; its (1 - E_coat) attenuation
        // below uses the same single-scatter albedo, so no ms comp here)
        if (c.w[LOBE_COAT] > 0.0) {
            float pdf_c, mu_hc;
            float coat_core = ggx_reflect_eval(c.wo, wi, c.alpha_coat, pdf_c, mu_hc);
            if (coat_core > 0.0) {
                float fc = fresnel_dielectric(mu_hc, c.coat_eta);
                f += c.afz * s.coat_weight * fc * coat_core;
                pdf += c.w[LOBE_COAT] * pdf_c;
            }
        }
    } else {
        if (c.w[LOBE_DIELEC] > 0.0 && t > 0.0 && !s.thin_walled) {
            // dielectric transmission (Walter); (1 - F) applied here
            float pdf_t, mu_h;
            float trans_core = ggx_transmit_eval(c.wo, wi, c.alpha_spec, c.eta, pdf_t, mu_h);
            if (trans_core > 0.0) {
                float3 fr = dielec_fresnel_eff(c, s, mu_h);
                f += c.afz * c.acoat * (1.0 - m) * t * c.trans_tint * (1.0 - fr) * trans_core;
                pdf += c.w[LOBE_DIELEC] * (1.0 - dielec_reflect_prob(luminance(fr), t)) * pdf_t;
            }
        }
        // thin-walled SSS (§3.12): diffuse EON transmission with
        // subsurface_color, evaluated at the mirrored direction — the frame
        // flip in the callers makes it two-sided
        if (c.w[LOBE_SSS] > 0.0 && s.thin_walled) {
            float pdf_s;
            float3 wi_m = float3(wi.x, wi.y, -wi.z);
            float3 f_s = eon_eval(saturate(s.subsurface_color), s.base_diffuse_roughness,
                                  c.wo, wi_m, pdf_s);
            f += c.afz * c.acoat * (1.0 - m) * (1.0 - t) * c.aspec * c.s_sss * f_s;
            pdf += c.w[LOBE_SSS] * pdf_s;
        }
    }

    return f;
}

// --- Public API (§3.3) -------------------------------------------------------

// Emission leaves through coat and fuzz (§3.13-E): attenuated radiance.
float3 emitted_radiance(OpenPBRSurface s, SurfaceGeom g, float3 wo_world) {
    if (all(s.emission <= 0.0))
        return float3(0, 0, 0);
    float mu_o = abs(dot(wo_world, g.n));
    float afz = saturate(1.0 - s.fuzz_weight * fuzz_dir_albedo(mu_o, s.fuzz_roughness));
    float base_albedo_lum = luminance(s.base_color);
    float coat_eta = 1.0 / s.coat_ior;
    float3 acoat = coat_attenuation(mu_o, s.coat_weight, s.coat_color, s.coat_roughness,
                                    coat_eta, s.coat_darkening, base_albedo_lum, s.coat_ior);
    return s.emission * acoat * afz;
}

float3 bsdf_eval(OpenPBRSurface s, SurfaceGeom g, float3 wo_world, float3 wi_world, out float pdf) {
    pdf = 0.0;
    // flip the frame so wo.z > 0 (flip b as well to stay right-handed)
    SurfaceGeom gf = g;
    bool flipped = dot(wo_world, g.n) < 0.0;
    if (flipped) {
        gf.b = -g.b;
        gf.n = -g.n;
    }
    bool entering = !g.backface;

    float3 wo = geom_to_local(gf, wo_world);
    float3 wi = geom_to_local(gf, wi_world);
    if (wo.z <= 1e-6)
        return float3(0, 0, 0);

    BsdfCtx c = make_ctx(s, wo, entering);
    return eval_lobes(c, s, wi, pdf);
}

float bsdf_pdf(OpenPBRSurface s, SurfaceGeom g, float3 wo_world, float3 wi_world) {
    float pdf;
    bsdf_eval(s, g, wo_world, wi_world, pdf);
    return pdf;
}

BsdfSample bsdf_sample(OpenPBRSurface s, SurfaceGeom g, float3 wo_world, inout PathSampler sp) {
    BsdfSample bs;
    bs.wi = float3(0, 0, 1);
    bs.f = float3(0, 0, 0);
    bs.pdf = 0.0;
    bs.event = EVENT_REFLECT;
    bs.is_delta = false;
    bs.lobe = LOBE_NONE;

    // geometry_opacity: stochastic passthrough, excluded from MIS (§3.13)
    if (s.geometry_opacity < 1.0 && sample_1d(sp, SLOT_BSDF_OPACITY) >= s.geometry_opacity) {
        bs.wi = -wo_world;
        bs.f = float3(1, 1, 1);
        bs.pdf = 1.0;
        bs.event = EVENT_PASSTHROUGH;
        bs.is_delta = true;
        bs.lobe = LOBE_PASSTHROUGH;
        return bs;
    }

    SurfaceGeom gf = g;
    if (dot(wo_world, g.n) < 0.0) {
        gf.b = -g.b;
        gf.n = -g.n;
    }
    bool entering = !g.backface;

    float3 wo = geom_to_local(gf, wo_world);
    if (wo.z <= 1e-6)
        return bs;

    BsdfCtx c = make_ctx(s, wo, entering);
    if (!c.valid)
        return bs;

    // pick a lobe from the selection CDF
    float pick = sample_1d(sp, SLOT_BSDF_LOBE);
    uint lobe = N_LOBES - 1;
    float cdf = 0.0;
    for (uint i = 0; i < N_LOBES; i++) {
        cdf += c.w[i];
        if (pick <= cdf) {
            lobe = i;
            break;
        }
    }
    // set once here so every return below carries the pick without needing a
    // per-return assignment (the early returns above keep LOBE_NONE)
    bs.lobe = lobe;

    float3 wi;
    if (lobe == LOBE_FUZZ) {
        float pdf_ltc;
        wi = fuzz_sample(wo, s.fuzz_roughness, sample_2d(sp, SLOT_BSDF_UV), pdf_ltc);
        if (pdf_ltc <= 0.0)
            return bs;
    } else if (lobe == LOBE_DIFF) {
        float2 xi = sample_2d(sp, SLOT_BSDF_UV);
        wi = sample_cosine_hemisphere(xi.x, xi.y);
    } else if (lobe == LOBE_SSS) {
        if (s.thin_walled) {
            // diffuse transmission: cosine sample mirrored to the far side;
            // continuous, so the full-mixture eval below scores it
            float2 xi = sample_2d(sp, SLOT_BSDF_UV);
            float3 wi_up = sample_cosine_hemisphere(xi.x, xi.y);
            wi = float3(wi_up.x, wi_up.y, -wi_up.z);
        } else {
            // §3.12 walk entry: refract through the dielectric interface and
            // hand transport to the medium walk. Bypasses the mixture (the
            // walk is not a BSDF the eval could score): beta gains
            // (chain * S * (1-F(h)) * eta^2 * G2/G1) / w[LOBE_SSS] — the
            // eta^2 cancels against the exit refraction's, so closed shells
            // conserve energy.
            float3 h = ggx_sample_vndf(wo, c.alpha_spec, sample_2d(sp, SLOT_BSDF_UV));
            float3 fr = dielec_fresnel_eff(c, s, saturate(dot(wo, h)));
            float3 wi_t = refract(-wo, h, c.eta);
            if (all(wi_t == 0.0))
                return bs; // TIR: only possible arriving from the denser side
            float pdf_t, mu_h;
            float core = ggx_transmit_eval(wo, wi_t, c.alpha_spec, c.eta, pdf_t, mu_h);
            if (core <= 0.0 || pdf_t <= 0.0)
                return bs;
            bs.wi = geom_to_world(gf, wi_t);
            bs.f = c.afz * c.acoat * (1.0 - s.base_metalness) * (1.0 - s.transmission_weight)
                 * c.s_sss * (1.0 - fr) * core;
            bs.pdf = c.w[LOBE_SSS] * pdf_t;
            bs.event = EVENT_TRANSMIT_SSS;
            bs.is_delta = true; // walk vertices do no NEE: no MIS partner
            return bs;
        }
    } else if (lobe == LOBE_COAT) {
        float3 h = ggx_sample_vndf(wo, c.alpha_coat, sample_2d(sp, SLOT_BSDF_UV));
        wi = reflect(-wo, h);
    } else {
        float3 h = ggx_sample_vndf(wo, c.alpha_spec, sample_2d(sp, SLOT_BSDF_UV));
        if (lobe == LOBE_METAL) {
            wi = reflect(-wo, h);
        } else {
            // dielectric: reflect or refract by Fresnel (TIR => F = 1 => reflect)
            float3 fr = dielec_fresnel_eff(c, s, saturate(dot(wo, h)));
            float q_r = dielec_reflect_prob(luminance(fr), s.transmission_weight);
            if (sample_1d(sp, SLOT_BSDF_AUX) < q_r) {
                wi = reflect(-wo, h);
            } else if (s.thin_walled) {
                // thin-walled: straight through, no bend, no medium — a delta
                // event the mixture eval can't score, so return directly.
                bs.wi = -wo_world;
                bs.f = c.afz * c.acoat * (1.0 - s.base_metalness) * s.transmission_weight
                     * c.trans_tint * (1.0 - fr);
                bs.pdf = c.w[LOBE_DIELEC] * (1.0 - q_r);
                bs.event = EVENT_TRANSMIT_MEDIUM;
                bs.is_delta = true;
                return bs;
            } else {
                wi = refract(-wo, h, c.eta);
                if (all(wi == 0.0))
                    return bs; // numeric TIR edge; F should already be 1 here
            }
        }
    }

    float pdf;
    float3 f = eval_lobes(c, s, wi, pdf);
    if (pdf <= 0.0 || all(f <= 0.0))
        return bs;

    bs.wi = geom_to_world(gf, wi);
    bs.f = f;
    bs.pdf = pdf;
    bs.event = wi.z < 0.0 ? EVENT_TRANSMIT_MEDIUM : EVENT_REFLECT;
    return bs;
}
