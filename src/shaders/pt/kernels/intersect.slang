// Wavefront intersect (BIGPLAN §2.5): closest-hit over the consumer queue,
// writing only the compact (t, bary, tri) handoff. All surface attribute
// work lives in shade — this kernel touches BVH + vertex data only, so it
// stays swappable for HW ray query later.
import layouts;
import bindings;
import bvh;
import queues;
#ifdef PT_HW_RQ
import trace_hw;
#endif

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    uint parity = pt_push.bounce & 1u;
    if (tid.x >= queue_headers[QUEUE_A + parity].count)
        return;
    uint slot = queue_read(parity, tid.x);

#ifdef PT_HW_RQ
    Hit h = trace_closest_hw(path_origin[slot].xyz, path_dir[slot].xyz);
#else
    Hit h = trace_closest(path_origin[slot].xyz, path_dir[slot].xyz);
#endif
    path_hit[slot] = float4(h.t, h.bary, asfloat(h.tri));
}
