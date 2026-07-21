// Per-pixel debug probe — byte-exact mirror of src/types/debug_probe.rs.
// Do not reorder fields. The host guards this with size_of asserts plus the
// magic/sentinel pair bracketing the struct; there is no other link.
//
// Written only when (cam.debug_flags & DBG_PROBE) && slot == cam.debug_pixel,
// so at most one thread per dispatch touches the record — no atomics, no
// ordering hazard. Everything here is diagnostic: nothing the integrator reads
// back, so a probe write can never change the image.
//
// Bounce indexing: the megakernel writes bounces[b] from its loop counter, the
// wavefront kernels write bounces[pt_push.bounce]. Both produce structurally
// identical records, which is what makes an A/B diff a field comparison.
//
// The binding lives HERE rather than in bindings.slang because the helpers
// below need `cam`, and bindings.slang importing debug would be circular.
// gbuffer.slang owns its set-1 bindings the same way.
//
// Set 0, not set 1: the megakernel's pipeline layout is set-0-only
// (path_tracer/mod.rs), and both backends must write the same record. Keep the
// write reachable in every kernel that imports this — if Slang dead-strips
// `debug_trace` out of mega, the set-0 layout the wavefront pipelines are
// built from loses binding 13 and validation fails.
import layouts;
import bindings;

static const uint DEBUG_MAX_BOUNCES = 32; // == vulkan::MAX_BOUNCES
static const uint DEBUG_MAGIC = 0x0DEB0001u;
static const uint DEBUG_SENTINEL = 0xB0FF1E5Eu;

static const uint DEBUG_BACKEND_WAVEFRONT = 0u;
static const uint DEBUG_BACKEND_MEGA = 1u;

// Mirrors openpbr.slang's LOBE_NONE. Duplicated rather than imported: this
// module must stay importable by kernels that never pull in the BSDF.
static const uint DBG_LOBE_NONE = 6u;

// cam.debug_flags
static const uint DBG_PROBE = 1u << 0;
static const uint DBG_FURNACE = 1u << 1;
static const uint DBG_FREEZE_FRAME = 1u << 2;

// header.config
static const uint DBG_CFG_RESTIR_DI = 1u << 0;
static const uint DBG_CFG_RESTIR_GI = 1u << 1;
static const uint DBG_CFG_UNBIASED = 1u << 2;
static const uint DBG_CFG_HW_RQ = 1u << 3;
static const uint DBG_CFG_LUTS = 1u << 4;
static const uint DBG_CFG_SSS_WALK = 1u << 5;

// DebugBounce.stage_mask — which kernel/branch actually ran. This is how the
// megakernel silently skipping media/SSS shows up as a structural difference
// rather than just a brightness one.
static const uint DBG_STAGE_INTERSECT = 1u << 0;
static const uint DBG_STAGE_SHADE_SURFACE = 1u << 1;
static const uint DBG_STAGE_SHADE_MISS = 1u << 2;
static const uint DBG_STAGE_NEE = 1u << 3;
static const uint DBG_STAGE_RESTIR_DI = 1u << 4;
static const uint DBG_STAGE_SHADOW = 1u << 5;
static const uint DBG_STAGE_BSDF = 1u << 6;
static const uint DBG_STAGE_MEDIUM = 1u << 7;
static const uint DBG_STAGE_SSS_WALK = 1u << 8;
static const uint DBG_STAGE_RR_KILL = 1u << 9;
static const uint DBG_STAGE_ABSORBED = 1u << 10;

// cam.debug_view selector
static const uint DBG_VIEW_OFF = 0u;
static const uint DBG_VIEW_ALBEDO = 1u;
static const uint DBG_VIEW_NORMAL = 2u;
static const uint DBG_VIEW_DEPTH = 3u;
static const uint DBG_VIEW_ROUGHNESS = 4u;
static const uint DBG_VIEW_MATID = 5u;
static const uint DBG_VIEW_LOBE = 6u;
static const uint DBG_VIEW_PDF = 7u;
static const uint DBG_VIEW_THROUGHPUT = 8u;
static const uint DBG_VIEW_BOUNCES = 9u;
static const uint DBG_VIEW_QUEUE = 10u;
static const uint DBG_VIEW_FURNACE = 11u;

struct DebugBounce {                // 352 B
    // ray + intersect
    float3 ray_origin;   float hit_t;
    float3 ray_dir;      uint tri_index;   // INVALID_INDEX = miss
    float2 bary;         uint media;  uint stage_mask;
    // surface
    float3 hit_pos;      uint mat_id;
    float3 normal_shade; float _p0;
    float3 normal_ff;    uint backface;
    // resolved OpenPBR params (post-adapter, post-texture)
    float3 base_color;   float base_metalness;
    float3 spec_color;   float spec_roughness;
    float spec_ior;      float transmission_weight;
    float subsurface_weight; float coat_weight;
    float fuzz_weight;   float geometry_opacity;
    uint thin_walled;    uint _p1;
    // emitter hit + MIS
    float3 emitted;      float emit_mis_w;
    float emit_light_pdf; float prev_pdf; uint2 _p2;
    // direct lighting
    float3 nee_dir;          float nee_dist;
    float3 nee_radiance;     float nee_pdf;
    float3 nee_f;            float nee_bsdf_pdf;
    float3 nee_contribution; float nee_mis_w;
    uint nee_light_ref; uint nee_kind; uint nee_visible; uint nee_is_delta;
    // BSDF continuation
    float3 bsdf_wi; float bsdf_pdf;
    float3 bsdf_f;  float rr_p;
    uint lobe; uint event; uint is_delta; uint _p3;
    // path state
    float3 beta_in;  float _p4;
    float3 beta_out; uint sentinel;
};

struct DebugHeader {                // 112 + 4*DEBUG_MAX_BOUNCES B
    uint magic; uint frame; uint pixel_x; uint pixel_y;
    uint backend; uint config; uint max_bounces; uint bounces_reached;
    float3 radiance;     uint clamped;    // radiance is PRE firefly clamp
    float3 accum_rgb;    float _p0;
    float3 framebuf_rgb; float _p1;
    float restir_t_m; float restir_t_w; float restir_t_phat; uint restir_t_ref;
    float restir_s_m; float restir_s_w; float restir_s_phat; uint restir_s_ref;
    uint queue_count[DEBUG_MAX_BOUNCES]; // wavefront only; mega leaves zeroed
};

struct DebugTrace {
    DebugHeader header;
    DebugBounce bounces[DEBUG_MAX_BOUNCES];
};

[[vk::binding(13, 0)]] RWStructuredBuffer<DebugTrace> debug_trace;

// --- helpers ---------------------------------------------------------------
// `slot` is the pixel index: slot == pixel == y*W + x is a design invariant
// (queues.slang), so the same guard works in every kernel and in mega.

bool dbg_on(uint slot) {
    return (cam.debug_flags & DBG_PROBE) != 0u && slot == cam.debug_pixel;
}

bool dbg_furnace() {
    return (cam.debug_flags & DBG_FURNACE) != 0u || cam.debug_view == DBG_VIEW_FURNACE;
}

// Clear the record and stamp the header. Called by whichever kernel starts the
// path (raygen / mega), so a path that terminates early can't leave stale
// bounces from a previous frame visible in the panel. Never cleared host-side:
// the host only ever reads.
//
// Fields are written straight through the buffer rather than staged in a local
// DebugTrace — an 11.5 KB local would force scratch allocation on every
// invocation, including the overwhelming majority that never take this branch.
void dbg_begin(uint slot, uint backend, uint config) {
    debug_trace[0].header.magic = DEBUG_MAGIC;
    debug_trace[0].header.frame = cam.frame;
    debug_trace[0].header.pixel_x = slot % cam.resolution.x;
    debug_trace[0].header.pixel_y = slot / cam.resolution.x;
    debug_trace[0].header.backend = backend;
    debug_trace[0].header.config = config;
    debug_trace[0].header.max_bounces = cam.max_bounces;
    debug_trace[0].header.bounces_reached = 0u;
    debug_trace[0].header.radiance = float3(0, 0, 0);
    debug_trace[0].header.clamped = 0u;
    debug_trace[0].header.accum_rgb = float3(0, 0, 0);
    debug_trace[0].header._p0 = 0.0;
    debug_trace[0].header.framebuf_rgb = float3(0, 0, 0);
    debug_trace[0].header._p1 = 0.0;
    debug_trace[0].header.restir_t_m = 0.0;
    debug_trace[0].header.restir_t_w = 0.0;
    debug_trace[0].header.restir_t_phat = 0.0;
    debug_trace[0].header.restir_t_ref = INVALID_INDEX;
    debug_trace[0].header.restir_s_m = 0.0;
    debug_trace[0].header.restir_s_w = 0.0;
    debug_trace[0].header.restir_s_phat = 0.0;
    debug_trace[0].header.restir_s_ref = INVALID_INDEX;

    for (uint i = 0; i < DEBUG_MAX_BOUNCES; i++) {
        debug_trace[0].header.queue_count[i] = 0u;

        debug_trace[0].bounces[i].ray_origin = float3(0, 0, 0);
        debug_trace[0].bounces[i].hit_t = 0.0;
        debug_trace[0].bounces[i].ray_dir = float3(0, 0, 0);
        debug_trace[0].bounces[i].tri_index = INVALID_INDEX;
        debug_trace[0].bounces[i].bary = float2(0, 0);
        debug_trace[0].bounces[i].media = 0u;
        debug_trace[0].bounces[i].stage_mask = 0u;

        debug_trace[0].bounces[i].hit_pos = float3(0, 0, 0);
        debug_trace[0].bounces[i].mat_id = INVALID_INDEX;
        debug_trace[0].bounces[i].normal_shade = float3(0, 0, 0);
        debug_trace[0].bounces[i]._p0 = 0.0;
        debug_trace[0].bounces[i].normal_ff = float3(0, 0, 0);
        debug_trace[0].bounces[i].backface = 0u;

        debug_trace[0].bounces[i].base_color = float3(0, 0, 0);
        debug_trace[0].bounces[i].base_metalness = 0.0;
        debug_trace[0].bounces[i].spec_color = float3(0, 0, 0);
        debug_trace[0].bounces[i].spec_roughness = 0.0;
        debug_trace[0].bounces[i].spec_ior = 0.0;
        debug_trace[0].bounces[i].transmission_weight = 0.0;
        debug_trace[0].bounces[i].subsurface_weight = 0.0;
        debug_trace[0].bounces[i].coat_weight = 0.0;
        debug_trace[0].bounces[i].fuzz_weight = 0.0;
        debug_trace[0].bounces[i].geometry_opacity = 0.0;
        debug_trace[0].bounces[i].thin_walled = 0u;
        debug_trace[0].bounces[i]._p1 = 0u;

        debug_trace[0].bounces[i].emitted = float3(0, 0, 0);
        debug_trace[0].bounces[i].emit_mis_w = 0.0;
        debug_trace[0].bounces[i].emit_light_pdf = 0.0;
        debug_trace[0].bounces[i].prev_pdf = 0.0;
        debug_trace[0].bounces[i]._p2 = uint2(0, 0);

        debug_trace[0].bounces[i].nee_dir = float3(0, 0, 0);
        debug_trace[0].bounces[i].nee_dist = 0.0;
        debug_trace[0].bounces[i].nee_radiance = float3(0, 0, 0);
        debug_trace[0].bounces[i].nee_pdf = 0.0;
        debug_trace[0].bounces[i].nee_f = float3(0, 0, 0);
        debug_trace[0].bounces[i].nee_bsdf_pdf = 0.0;
        debug_trace[0].bounces[i].nee_contribution = float3(0, 0, 0);
        debug_trace[0].bounces[i].nee_mis_w = 0.0;
        debug_trace[0].bounces[i].nee_light_ref = INVALID_INDEX;
        debug_trace[0].bounces[i].nee_kind = 0u;
        debug_trace[0].bounces[i].nee_visible = 0u;
        debug_trace[0].bounces[i].nee_is_delta = 0u;

        debug_trace[0].bounces[i].bsdf_wi = float3(0, 0, 0);
        debug_trace[0].bounces[i].bsdf_pdf = 0.0;
        debug_trace[0].bounces[i].bsdf_f = float3(0, 0, 0);
        debug_trace[0].bounces[i].rr_p = 0.0;
        debug_trace[0].bounces[i].lobe = DBG_LOBE_NONE;
        debug_trace[0].bounces[i].event = 0u;
        debug_trace[0].bounces[i].is_delta = 0u;
        debug_trace[0].bounces[i]._p3 = 0u;

        debug_trace[0].bounces[i].beta_in = float3(0, 0, 0);
        debug_trace[0].bounces[i]._p4 = 0.0;
        debug_trace[0].bounces[i].beta_out = float3(0, 0, 0);
        debug_trace[0].bounces[i].sentinel = 0u;
    }
    // stride self-check: the host rejects the record unless this lands in the
    // last field of the last bounce, which catches a layout drift that `magic`
    // at offset 0 would sail straight past
    debug_trace[0].bounces[DEBUG_MAX_BOUNCES - 1].sentinel = DEBUG_SENTINEL;
}

void dbg_mark(uint b, uint bit) {
    if (b < DEBUG_MAX_BOUNCES)
        debug_trace[0].bounces[b].stage_mask |= bit;
}

// Highest bounce index reached; the host uses it to trim the panel.
void dbg_reached(uint b) {
    if (b < DEBUG_MAX_BOUNCES)
        debug_trace[0].header.bounces_reached = max(debug_trace[0].header.bounces_reached, b + 1u);
}

// --- debug-view helpers ----------------------------------------------------

// False-colour ramp, same constants as compositor.frag (the BVH heatmap).
// Copied rather than shared: that one is GLSL in a different pipeline.
float3 dbg_ramp(float t) {
    t = saturate(t);
    const float3 COLD = float3(0.0, 0.0, 0.0);
    const float3 MID = float3(0.1, 0.35, 1.0);
    const float3 HOT = float3(1.0, 1.0, 1.0);
    return t < 0.5 ? lerp(COLD, MID, t * 2.0) : lerp(MID, HOT, (t - 0.5) * 2.0);
}

// Stable pseudo-colour for an integer id (material / lobe / light ref).
float3 dbg_id_color(uint id) {
    if (id == INVALID_INDEX)
        return float3(0, 0, 0);
    uint h = id * 2654435761u;
    return float3(float(h & 255u), float((h >> 8) & 255u), float((h >> 16) & 255u))
         / 255.0 * 0.85 + 0.15;
}
