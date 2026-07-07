// Wavefront shadow kernel (BIGPLAN §2.8): pure occlusion over the shadow
// queue. Contributions were fully premultiplied at push time, and NEE emits
// at most one shadow ray per path per bounce with unique slots, so
// path_radiance[pixel] has exactly one writer here — plain add, no atomics.
import layouts;
import bindings;
import bvh;
import queues;

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= queue_headers[QUEUE_SHADOW].count)
        return;

    ShadowRay r = shadow_queue[tid.x];
    if (!trace_occluded(r.origin, r.dir, r.t_max)) {
        float4 acc = path_radiance[r.pixel];
        path_radiance[r.pixel] = float4(acc.xyz + r.contribution, acc.w);
    }
}
