// Wavefront working set: descriptor set 1 declarations + queue mechanics
// (BIGPLAN §2.2, §2.3). Only the wavefront kernels need queues.
//
// Path state is SoA, indexed by slot == pixel == y*W + x, forever (design
// invariant #1). Queues carry uint path indices; at most one continuation
// and one shadow ray per path per bounce, so every queue's capacity is
// exactly pixel_count and there is no overflow handling anywhere.
//
// Host touchpoints (§2.9): buffers/images for bindings 0–9 and 13 (all
// resolution-sized, reallocated on resize), headers buffer with usage
// STORAGE | INDIRECT | TRANSFER_DST, per-bounce 8-byte vkCmdFillBuffer resets
// of count+groups_x, vkCmdDispatchIndirect fed from header offset +4, and a
// push-constant range for the per-bounce index.

static const uint GROUP = 128; // 64 would exceed 65535 groups at 4K (§2.3)

static const uint QUEUE_A = 0;
static const uint QUEUE_B = 1;
static const uint QUEUE_SHADOW = 2;

struct QueueHeader {          // 16 B — bytes 4..16 are a valid VkDispatchIndirectCommand.
    uint count;               // number of valid entries; the source of truth.
                              // count first so the host resets count+groups_x
                              // with a single 8-byte vkCmdFillBuffer.
    uint groups_x;            // ceil(count / GROUP); consumed by vkCmdDispatchIndirect
    uint groups_y;            // always 1
    uint groups_z;            // always 1
};

struct ShadowRay {            // 48 B
    float3 origin;
    float t_max;
    float3 dir;
    uint pixel;               // pixel to credit on visibility
    float3 contribution;      // FULLY premultiplied: beta * f * Le * mis_w / pdf_light
    float gi_route;           // 0 => path_radiance; nonzero => path_gi_radiance (ReSTIR GI)
};

// path SoA (§2.2)
[[vk::binding(0, 1)]] RWStructuredBuffer<float4> path_origin;     // .xyz origin
[[vk::binding(1, 1)]] RWStructuredBuffer<float4> path_dir;        // .xyz direction
[[vk::binding(2, 1)]] RWStructuredBuffer<float4> path_throughput; // .xyz beta, .w prev BSDF pdf (MIS carrier; 0 = camera/delta sentinel)
[[vk::binding(3, 1)]] RWStructuredBuffer<float4> path_radiance;   // .xyz L for this pixel this frame
[[vk::binding(4, 1)]] RWStructuredBuffer<uint> path_rng;          // PCG state (§2.7)
[[vk::binding(5, 1)]] RWStructuredBuffer<float4> path_hit;        // (t, bary_u, bary_v, asfloat(tri)); tri == 0xFFFFFFFF => miss
[[vk::binding(6, 1)]] RWStructuredBuffer<uint> ray_queue_a;
[[vk::binding(7, 1)]] RWStructuredBuffer<uint> ray_queue_b;
[[vk::binding(8, 1)]] RWStructuredBuffer<ShadowRay> shadow_queue;
[[vk::binding(9, 1)]] RWStructuredBuffer<QueueHeader> queue_headers; // [3]: A, B, shadow
[[vk::binding(13, 1)]] RWStructuredBuffer<uint> path_media;       // mat:20 | inside:1 | hero:2 | walk:6 | _:3

// Per-bounce index + feature flags, pushed by the host on every wavefront
// dispatch (§2.6 "b source"). One shared pipeline layout across all pt
// kernels — 8 bytes, stable so later features (ReSTIR gate) don't change it.
[[vk::push_constant]] ConstantBuffer<PtPush> pt_push;
struct PtPush {
    uint bounce;
    uint flags;      // PT_FLAG_* below
};

static const uint PT_FLAG_RESTIR_DI = 1;       // ReSTIR DI replaces NEE at b == 0
static const uint PT_FLAG_HISTORY_VALID = 2;   // prev reservoirs/G-buffer usable
static const uint PT_FLAG_RESTIR_UNBIASED = 4; // Alg. 6 / GRIS 1/Z reuse (off = biased 1/M)
static const uint PT_FLAG_RESTIR_GI = 8;       // ReSTIR GI records indirect samples at b == 0
static const uint PT_FLAG_RESTIR_PARITY = 16;  // current G-buffer ping-pong index
static const uint PT_FLAG_HW_RQ = 32;          // selected traversal backend for the probe

// Append `payload` to queue `qid`, keeping groups_x == ceil(count/GROUP) so
// the header doubles as the indirect dispatch args. idx % GROUP == 0 fires
// at 0, 128, 256, … — exactly ceil times, no finalize pass needed.
uint queue_push(uint qid, RWStructuredBuffer<uint> queue, uint payload) {
    uint idx;
    InterlockedAdd(queue_headers[qid].count, 1u, idx);
    queue[idx] = payload;
    if ((idx % GROUP) == 0u)
        InterlockedAdd(queue_headers[qid].groups_x, 1u);
    return idx;
}

void shadow_push(ShadowRay r) {
    uint idx;
    InterlockedAdd(queue_headers[QUEUE_SHADOW].count, 1u, idx);
    shadow_queue[idx] = r;
    if ((idx % GROUP) == 0u)
        InterlockedAdd(queue_headers[QUEUE_SHADOW].groups_x, 1u);
}

// Read entry `idx` of the bounce's consumer queue (A on even bounces).
uint queue_read(uint parity, uint idx) {
    return parity == 0u ? ray_queue_a[idx] : ray_queue_b[idx];
}

// Push to the producer queue of the given parity. Branches so each call
// site resolves its buffer statically — a `parity ? a : b` resource select
// would force the VariablePointers capability, which the host doesn't enable.
void queue_push_parity(uint parity, uint payload) {
    if (parity == 0u)
        queue_push(QUEUE_A, ray_queue_a, payload);
    else
        queue_push(QUEUE_B, ray_queue_b, payload);
}
