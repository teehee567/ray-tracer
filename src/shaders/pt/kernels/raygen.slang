// Wavefront raygen (BIGPLAN §2.8): full-grid thin-lens ray generation into
// the path SoA, identity-filled queue A (slot == pixel, no atomics — bounce 0
// has no dead paths to compact).
//
// Thread (0,0) also writes all three queue headers (A full, B/shadow empty),
// so the host needs no setup fills before the bounce loop — the
// raygen -> intersect barrier must cover SHADER_WRITE -> INDIRECT_READ.
import layouts;
import bindings;
import rng;
import sampling;
import sampler;
import camera;
import queues;
import restir_gi_common;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    uint w = cam.resolution.x;
    uint h = cam.resolution.y;
    if (tid.x >= w || tid.y >= h)
        return;

    uint slot = tid.y * w + tid.x;
    uint n = w * h;

    if (slot == 0) {
        QueueHeader full;
        full.groups_x = (n + GROUP - 1) / GROUP;
        full.groups_y = 1;
        full.groups_z = 1;
        full.count = n;
        queue_headers[QUEUE_A] = full;

        QueueHeader empty;
        empty.groups_x = 0;
        empty.groups_y = 1;
        empty.groups_z = 1;
        empty.count = 0;
        queue_headers[QUEUE_B] = empty;
        queue_headers[QUEUE_SHADOW] = empty;
    }

    uint rng_state = seed_rng(slot, cam.frame);
    // generate_ray takes the full sampler so camera AA/lens draws use the
    // selected sequence (PCG mode returns rand()-equivalent draws).
    PathSampler sp = make_path_sampler(tid.xy, cam.frame, 0u, rng_state, cam.sampler_mode);
    Ray ray = generate_ray(tid.xy, sp);
    rng_state = sp.pcg;

    path_origin[slot] = float4(ray.origin, 0);
    path_dir[slot] = float4(ray.direction, 0);
    path_throughput[slot] = float4(1, 1, 1, 0); // beta = 1, prev_pdf = 0 (camera-ray MIS sentinel)
    path_radiance[slot] = float4(0, 0, 0, 0);
    path_media[slot] = 0;                       // vacuum
    path_rng[slot] = rng_state;
    ray_queue_a[slot] = slot;

    // ReSTIR GI: clear the per-frame sample channels. b0-miss pixels never
    // reach the rebase, so a stale beta1 must not leak into the reservoir.
    if ((pt_push.flags & PT_FLAG_RESTIR_GI) != 0u) {
        path_gi_beta1[slot] = float4(0, 0, 0, 0);
        path_gi_radiance[slot] = float4(0, 0, 0, 0);
    }
}
