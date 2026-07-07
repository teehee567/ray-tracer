// Subsurface scattering support (BIGPLAN §3.12): van de Hulst single-scatter
// albedo inversion from the artist parameters. The random walk itself is the
// wavefront shade kernel's medium loop — SSS reuses the §3.11 machinery with
// these coefficients, entered via TRANSMIT_SSS and tracked in path_media's
// walk-depth bits.
//
// Status: coefficients ready; openpbr.slang currently uses the documented v1
// fallback (subsurface_weight lerps the diffuse color toward
// subsurface_color). Flipping to the walk = emit TRANSMIT_SSS from the
// dielectric interface lobe with these coefficients (B4).
import sampling;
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
