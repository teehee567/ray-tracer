// Wavefront shadow kernel (BIGPLAN §2.8): pure occlusion over the shadow
// queue. Contributions were fully premultiplied at push time, and NEE emits
// at most one shadow ray per path per bounce with unique slots, so
// path_radiance[pixel] has exactly one writer here — plain add, no atomics.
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
    if (tid.x >= queue_headers[QUEUE_SHADOW].count)
        return;

    ShadowRay r = shadow_queue[tid.x];
#ifdef PT_HW_RQ
    bool occluded = trace_occluded_hw(r.origin, r.dir, r.t_max);
#else
    bool occluded = trace_occluded(r.origin, r.dir, r.t_max);
#endif
    if (!occluded) {
        float4 acc = path_radiance[r.pixel];
        path_radiance[r.pixel] = float4(acc.xyz + r.contribution, acc.w);
    }
}
