// Path-sampling front end: hashed-PCG (legacy), stateless Sobol–Burley
// (Burley 2020 JCGT, "Practical Hash-based Owen Scrambling"), or
// Sobol–Burley with blue-noise pixel ordering (Ahmed & Wonka 2020, the
// Cycles 4.x pattern). Zero descriptor bindings — everything derives from
// (pixel, frame, bounce, dimension slot), so the megakernel (set 0 only)
// runs the exact same sampler.
//
// Dimensions are hash-padded GROUPS: each 1D/2D draw owns a group id
// (BOUNCE_DIM_BASE + bounce * BOUNCE_DIM_STRIDE + slot), the sample index is
// Owen-shuffled per group, and only Sobol dims 0/1 exist. Data-dependent
// draws past the slot table fall back to the PCG stream, which is still
// threaded through path_rng[slot] between bounces.
//
// Mode SAMPLER_PCG routes every draw through rand(s.pcg) in call order, so
// mode 0 must stay BIT-EXACT with the pre-sampler renderer — never reorder
// or precompute draws for it (the LD-only discrete-pick rescaling in
// lights.slang exists for exactly this reason).
import rng;

static const uint SAMPLER_PCG = 0u;
static const uint SAMPLER_SOBOL = 1u;    // per-pixel white decorrelation
static const uint SAMPLER_SOBOL_BN = 2u; // + blue-noise pixel ordering

// largest float < 1.0; rescaled discrete picks clamp here so downstream
// [0,1) contracts survive the division
static const float ONE_MINUS_EPS = 0x1.fffffep-1;

// camera groups are absolute (bounce-independent); bounce slots start at 2
static const uint DIM_CAMERA_AA = 0u;
static const uint DIM_CAMERA_LENS = 1u;
static const uint BOUNCE_DIM_BASE = 2u;
static const uint BOUNCE_DIM_STRIDE = 12u;

// per-bounce slot table — branches listed together are mutually exclusive
// within one bounce, so sharing a slot never reuses a point
static const uint SLOT_MEDIUM_CHANNEL = 0u;
static const uint SLOT_MEDIUM_DIST = 1u;
static const uint SLOT_MEDIUM_PHASE = 2u;  // 2D
static const uint SLOT_HERO = 3u;
static const uint SLOT_NEE_SELECT = 4u;    // bucket pick, rescaled into sub-picks
static const uint SLOT_NEE_POS = 5u;       // 2D: tri bary / env texel jitter
static const uint SLOT_BSDF_OPACITY = 6u;
static const uint SLOT_BSDF_LOBE = 7u;
static const uint SLOT_BSDF_UV = 8u;       // 2D: VNDF / cosine / LTC / SSS-boundary VNDF
static const uint SLOT_BSDF_AUX = 9u;      // reflect-refract pick / SSS exit pick
static const uint SLOT_RR = 10u;

struct PathSampler {
    uint base;  // BOUNCE_DIM_BASE + bounce * BOUNCE_DIM_STRIDE
    uint index; // sample index; mode 2: (frame & 0xffff) << 16 | blue-noise rank
    uint key;   // per-(pixel-or-supertile, epoch) scramble key
    uint pcg;   // PCG stream: all mode-0 draws + data-dependent fallback
    uint mode;
};

// Laine–Karras hash: a random one-way permutation whose output bit i depends
// only on input bits <= i, i.e. an Owen scramble of the LSB-rooted bit tree.
uint laine_karras_permutation(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

// Owen scramble of the MSB-rooted tree: equal top-j-bit inputs map to equal
// top-j-bit outputs — the property both the index shuffle and the value
// scramble rely on.
uint nested_uniform_scramble(uint x, uint seed) {
    return reversebits(laine_karras_permutation(reversebits(x), seed));
}

// Sobol dimension 1 direction numbers: v_1 = 0x80000000,
// v_k = v_{k-1} ^ (v_{k-1} >> 1) (primitive polynomial x + 1, m_1 = 1) —
// matches pbrt-v4's SobolMatrices32 second dimension.
static const uint SOBOL_DIM1[32] = {
    0x80000000u, 0xc0000000u, 0xa0000000u, 0xf0000000u,
    0x88000000u, 0xcc000000u, 0xaa000000u, 0xff000000u,
    0x80800000u, 0xc0c00000u, 0xa0a00000u, 0xf0f00000u,
    0x88880000u, 0xcccc0000u, 0xaaaa0000u, 0xffff0000u,
    0x80008000u, 0xc000c000u, 0xa000a000u, 0xf000f000u,
    0x88008800u, 0xcc00cc00u, 0xaa00aa00u, 0xff00ff00u,
    0x80808080u, 0xc0c0c0c0u, 0xa0a0a0a0u, 0xf0f0f0f0u,
    0x88888888u, 0xccccccccu, 0xaaaaaaaau, 0xffffffffu,
};

// dim 0 is the van der Corput radical inverse == reversebits
uint sobol_u32(uint index, uint dim) {
    if (dim == 0u)
        return reversebits(index);
    uint x = 0u;
    [loop]
    for (uint b = 0u; index != 0u; index >>= 1u, b++) {
        if ((index & 1u) != 0u)
            x ^= SOBOL_DIM1[b];
    }
    return x;
}

// 8-bit x/y -> 16-bit Morton (Z-order) code
uint part1by1_8(uint x) {
    x &= 0xffu;
    x = (x | (x << 4u)) & 0x0f0fu;
    x = (x | (x << 2u)) & 0x3333u;
    x = (x | (x << 1u)) & 0x5555u;
    return x;
}
uint morton_interleave8(uint x, uint y) {
    return part1by1_8(x) | (part1by1_8(y) << 1u);
}

// >> 8 keeps 24 mantissa-exact bits and guarantees [0, 1) — same contract
// as rand()
float sobol_owen_float(uint sobol_bits, uint seed) {
    return float(nested_uniform_scramble(sobol_bits, seed) >> 8u) * 0x1p-24;
}

PathSampler make_path_sampler(uint2 pixel, uint frame, uint bounce, uint pcg_state, uint mode) {
    PathSampler s;
    s.mode = mode;
    s.pcg = pcg_state;
    s.base = BOUNCE_DIM_BASE + bounce * BOUNCE_DIM_STRIDE;
    s.index = 0u;
    s.key = 0u;
    if (mode == SAMPLER_PCG)
        return s;

    uint epoch = frame >> 16u; // fresh scrambles past 65536 spp
    if (mode == SAMPLER_SOBOL_BN) {
        // Ahmed–Wonka: within a 256x256 supertile all pixels share one
        // Owen–Sobol sequence at one scramble key; at frame f the tile
        // consumes the aligned 2^16 index block picked by the Owen shuffle
        // of f (index high bits), assigned to pixels by an Owen-scrambled
        // Morton rank (index low bits) — enumeration-distant, complementary
        // net members land on neighboring pixels => blue-noise error.
        uint tile = pcg_hash(((pixel.x >> 8u) * 0x9e3779b9u)
                           ^ ((pixel.y >> 8u) * 0x85ebca6bu));
        uint mort = morton_interleave8(pixel.x, pixel.y);
        uint rank = nested_uniform_scramble(mort << 16u, tile) >> 16u;
        s.index = ((frame & 0xffffu) << 16u) | rank;
        s.key = pcg_hash(tile ^ pcg_hash(epoch));
    } else {
        // plain Sobol–Burley: every pixel owns an independently scrambled
        // sequence; full 32-bit frame as the sample index
        s.index = frame;
        s.key = pcg_hash((pixel.x * 0x9e3779b9u) ^ (pixel.y * 0x85ebca6bu)
                         ^ pcg_hash(epoch));
    }
    return s;
}

// megakernel: one sampler for the whole path, rebased at each loop head
void sampler_set_bounce(inout PathSampler s, uint bounce) {
    s.base = BOUNCE_DIM_BASE + bounce * BOUNCE_DIM_STRIDE;
}

// PCG-only sampler for the old inout-uint call sites (ReSTIR wrappers)
PathSampler sampler_from_pcg(uint state) {
    PathSampler s;
    s.mode = SAMPLER_PCG;
    s.pcg = state;
    s.base = 0u;
    s.index = 0u;
    s.key = 0u;
    return s;
}

float2 sample_2d_group(inout PathSampler s, uint group) {
    if (s.mode == SAMPLER_PCG)
        return float2(rand(s.pcg), rand(s.pcg));
    uint seed = pcg_hash(s.key ^ (group * 0x9e3779b9u));
    uint idx = nested_uniform_scramble(s.index, seed); // one shuffle, shared by the pair
    return float2(sobol_owen_float(sobol_u32(idx, 0u), pcg_hash(seed ^ 0x55555555u)),
                  sobol_owen_float(sobol_u32(idx, 1u), pcg_hash(seed ^ 0xaaaaaaaau)));
}

float sample_1d(inout PathSampler s, uint slot) {
    if (s.mode == SAMPLER_PCG)
        return rand(s.pcg);
    uint group = s.base + slot;
    uint seed = pcg_hash(s.key ^ (group * 0x9e3779b9u));
    uint idx = nested_uniform_scramble(s.index, seed);
    return sobol_owen_float(sobol_u32(idx, 0u), pcg_hash(seed ^ 0x55555555u));
}

float2 sample_2d(inout PathSampler s, uint slot) {
    return sample_2d_group(s, s.base + slot);
}

// camera draws use absolute groups (0/1), shared by every bounce-0 make
float2 sample_camera_2d(inout PathSampler s, uint cam_group) {
    return sample_2d_group(s, cam_group);
}

// deep data-dependent tails (light-tree descent refresh, anything past the
// slot table): plain PCG, never stratified
float sample_fallback_1d(inout PathSampler s) {
    return rand(s.pcg);
}
