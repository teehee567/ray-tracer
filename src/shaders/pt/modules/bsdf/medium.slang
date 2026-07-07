// Interior media (BIGPLAN §3.11): Beer–Lambert extinction, Henyey–Greenstein
// phase, single-sample chromatic MIS over RGB channel strategies, and Cauchy
// dispersion. Plus the path_media bit-packing shared with the shade kernel.
//
// Media are entered via TRANSMIT events when transmission_depth > 0 (the
// legacy adapter always produces depth == 0 => interface-tint mode, so these
// paths light up once the OpenPBR material buffer migration lands).
import sampling;
import openpbr;

// --- path_media packing: mat:20 | inside:1 | hero:2 | walk:6 | _:3 ----------
// media == 0 <=> in vacuum. hero: 0 = none, 1/2/3 = R/G/B locked channel.

uint media_pack(uint mat_idx, bool inside, uint hero, uint walk_depth) {
    return (mat_idx & 0xFFFFFu)
         | ((inside ? 1u : 0u) << 20)
         | ((hero & 3u) << 21)
         | ((walk_depth & 63u) << 23);
}

uint media_mat(uint m) { return m & 0xFFFFFu; }
bool media_inside(uint m) { return ((m >> 20) & 1u) != 0u; }
uint media_hero(uint m) { return (m >> 21) & 3u; }
uint media_walk(uint m) { return (m >> 23) & 63u; }

// --- Medium coefficients (§3.11, spec verbatim) ------------------------------

struct MediumParams {
    float3 mu_t;   // extinction per channel
    float3 mu_s;   // scattering per channel
    float g;       // HG anisotropy
    bool valid;    // false => no interior medium (depth == 0)
};

MediumParams medium_from_surface(OpenPBRSurface s) {
    MediumParams m;
    m.mu_t = float3(0, 0, 0);
    m.mu_s = float3(0, 0, 0);
    m.g = s.transmission_scatter_anisotropy;
    m.valid = s.transmission_depth > 0.0;
    if (!m.valid)
        return m;

    float3 t = clamp(s.transmission_color, 1e-5, 1.0);
    m.mu_t = -log(t) / s.transmission_depth;
    m.mu_s = s.transmission_scatter / s.transmission_depth;

    // shift extinction so absorption stays non-negative in every channel
    float3 mu_a = m.mu_t - m.mu_s;
    float min_a = min(mu_a.x, min(mu_a.y, mu_a.z));
    if (min_a < 0.0)
        m.mu_t -= min_a;
    return m;
}

// --- Henyey–Greenstein phase --------------------------------------------------

float hg_phase(float cos_theta, float g) {
    float denom = 1.0 + g * g - 2.0 * g * cos_theta;
    return (1.0 - g * g) / (4.0 * PI * pow(max(denom, 1e-6), 1.5));
}

// Sample cos(theta) around the current direction; pdf == hg_phase.
float hg_sample_cos(float g, float xi) {
    if (abs(g) < 1e-3)
        return 1.0 - 2.0 * xi;
    float sq = (1.0 - g * g) / (1.0 + g - 2.0 * g * xi);
    return (1.0 + g * g - sq * sq) / (2.0 * g);
}

float3 hg_sample_dir(float3 dir, float g, float xi1, float xi2, out float pdf) {
    float cos_theta = hg_sample_cos(g, xi1);
    pdf = hg_phase(cos_theta, g);
    float sin_theta = sqrt(saturate(1.0 - cos_theta * cos_theta));
    float phi = TWO_PI * xi2;
    float3 t, b;
    onb(dir, t, b);
    return normalize(sin_theta * cos(phi) * t + sin_theta * sin(phi) * b + cos_theta * dir);
}

// --- Free flight + single-sample chromatic MIS (§3.11) ------------------------
// Distance is sampled from channel c's exponential; the weights below are the
// balance heuristic over the three per-channel strategies — this is spectral
// MIS and kills the color fireflies of naive single-channel tracking.

float medium_sample_distance(float3 mu_t, uint channel, float xi) {
    float mu = max(mu_t[channel], 1e-8);
    return -log(max(1.0 - xi, 1e-7)) / mu;
}

// Volume event at distance t (t < t_hit): throughput multiplier.
float3 medium_weight_volume(float3 mu_t, float3 mu_s, float t) {
    float3 tr = exp(-mu_t * t);
    float pdf_avg = dot(mu_t * tr, float3(1, 1, 1)) / 3.0;
    return mu_s * tr / max(pdf_avg, 1e-20);
}

// Surface event (flight reached the hit): throughput multiplier.
float3 medium_weight_surface(float3 mu_t, float t_hit) {
    float3 tr = exp(-mu_t * t_hit);
    float p_surface = dot(tr, float3(1, 1, 1)) / 3.0;
    return tr / max(p_surface, 1e-20);
}

// --- Dispersion (§3.11, Cauchy n(lambda) = A + B / lambda^2) -------------------
// Wavelengths in micrometers; hero RGB wavelengths 630/532/465 nm.

static const float LAMBDA_D = 0.5876; // n_d reference line
static const float LAMBDA_F = 0.4861;
static const float LAMBDA_C = 0.6563;

// hero: 1/2/3 = R/G/B (media packing above). Returns the channel's IOR.
float dispersive_ior(float n_d, float abbe_number, float dispersion_scale, uint hero) {
    if (dispersion_scale <= 0.0 || hero == 0u)
        return n_d;
    float v_d = abbe_number / dispersion_scale;
    float b = (n_d - 1.0) / (v_d * (1.0 / (LAMBDA_F * LAMBDA_F) - 1.0 / (LAMBDA_C * LAMBDA_C)));
    float a = n_d - b / (LAMBDA_D * LAMBDA_D);
    const float3 lambda_rgb = float3(0.630, 0.532, 0.465);
    float lambda = lambda_rgb[hero - 1u];
    return a + b / (lambda * lambda);
}

// Channel mask for hero-channel transport: throughput = throughput * mask * 3.
float3 hero_mask(uint hero) {
    if (hero == 1u) return float3(1, 0, 0);
    if (hero == 2u) return float3(0, 1, 0);
    if (hero == 3u) return float3(0, 0, 1);
    return float3(1, 1, 1);
}
