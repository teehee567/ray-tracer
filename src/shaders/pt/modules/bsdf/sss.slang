// Subsurface scattering support (BIGPLAN §3.12): van de Hulst single-scatter
// albedo inversion from the artist parameters, plus the boundary interaction
// for walks arriving from inside. The random walk itself is the wavefront
// shade kernel's medium loop — SSS reuses the §3.11 machinery with these
// coefficients, entered via TRANSMIT_SSS (openpbr.slang, -DPT_SSS_WALK) and
// tracked in path_media's walk-depth bits.
import sampling;
import rng;
import sampler;
import fresnel;
import ggx;
import coat;
import openpbr;
import medium;

static const uint SSS_MAX_WALK_DEPTH = 63; // path_media walk field is 6 bits

// Chiang / van de Hulst inversion (spec + fit, per channel):
//   mu_t = 1 / max(r, eps)
//   s    = 4.09712 + 4.20863 C - sqrt(9.59217 + 41.6808 C + 17.7126 C^2)
//   alpha = (1 - s^2) / (1 - g s^2)
//   mu_s  = alpha * mu_t
MediumParams sss_medium_from_surface(OpenPBRSurface s) {
    MediumParams m;
    m.g = s.subsurface_scatter_anisotropy;
    m.valid = s.subsurface_weight > 0.0 && !s.thin_walled;

    float3 c = saturate(s.subsurface_color);
    float3 radius = max(s.subsurface_radius * s.subsurface_radius_scale, 1e-5);
    m.mu_t = 1.0 / radius;

    float3 fit = 4.09712 + 4.20863 * c
               - sqrt(9.59217 + 41.6808 * c + 17.7126 * c * c);
    float3 alpha = (1.0 - fit * fit) / max(1.0 - m.g * fit * fit, 1e-4);
    m.mu_s = saturate(alpha) * m.mu_t;
    return m;
}

// Boundary interaction for a walk reaching the surface from inside (§3.12):
// sample the same coat-roughened dielectric interface the walk entered
// through; Fresnel picks refract-out (returns true — the path leaves the
// medium) vs reflect back in (TIR and glancing bounces — keep walking).
// weight is the VNDF importance-sampling throughput, G2/G1 on reflection and
// eta^2 * G2/G1 on exit — the eta^2 cancels the entry refraction's 1/eta^2
// so closed shells conserve energy. The per-branch Fresnel factor cancels
// against the branch selection probability. Thin film is ignored from the
// inside (documented approximation).
bool sss_boundary_sample(OpenPBRSurface s, SurfaceGeom g, float3 wo_world,
                         inout PathSampler sp, out float3 wi_world, out float weight) {
    wi_world = wo_world;
    weight = 0.0;

    // frame flipped to the incident (interior) side, as in bsdf_sample
    SurfaceGeom gf = g;
    if (dot(wo_world, g.n) < 0.0) {
        gf.b = -g.b;
        gf.n = -g.n;
    }
    float3 wo = geom_to_local(gf, wo_world);
    if (wo.z <= 1e-6)
        return false; // degenerate grazing arrival: absorb

    // same interface as entry: coat-roughened alpha, remapped IOR
    float r_spec = coat_roughen_base(s.specular_roughness, s.coat_roughness, s.coat_weight);
    float2 alpha = roughness_to_alpha(r_spec, s.specular_anisotropy);
    float ior = remap_specular_ior(max(s.specular_ior, 1.0 + 1e-4), s.specular_weight);
    float eta = ior; // exiting: n(interior) / n(outside)

    float3 h = ggx_sample_vndf(wo, alpha, sample_2d(sp, SLOT_BSDF_UV));
    float f = fresnel_dielectric(saturate(dot(wo, h)), eta);

    bool exits = sample_1d(sp, SLOT_BSDF_AUX) >= f;
    float3 wi;
    if (exits) {
        wi = refract(-wo, h, eta);
        if (all(wi == 0.0)) { // numeric TIR edge; F should already be 1 here
            exits = false;
            wi = reflect(-wo, h);
        }
    } else {
        wi = reflect(-wo, h);
    }

    float pdf, mu_h;
    float core = exits ? ggx_transmit_eval(wo, wi, alpha, eta, pdf, mu_h)
                       : ggx_reflect_eval(wo, wi, alpha, pdf, mu_h);
    if (core <= 0.0 || pdf <= 0.0)
        return false; // sampled under the horizon: absorb

    weight = core / pdf;
    wi_world = geom_to_world(gf, wi);
    return exits;
}
