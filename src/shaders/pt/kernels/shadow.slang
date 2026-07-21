// Wavefront shadow kernel (BIGPLAN §2.8): pure occlusion over the shadow
// queue. Contributions were fully premultiplied at push time, and NEE emits
// at most one shadow ray per path per bounce with unique slots, so
// path_radiance[pixel] has exactly one writer here — plain add, no atomics.
import layouts;
import bindings;
import bvh;
import queues;
import restir_gi_common; // path_gi_radiance for ReSTIR GI routing
import debug;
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
    // Probe: visibility of the one NEE ray this pixel cast this bounce.
    // pt_push.bounce is correct here — the shadow dispatch is inside the same
    // per-bounce loop iteration that pushed the ray (wavefront.rs). This is
    // where SW vs HW traversal disagreeing on fake-glass passthrough surfaces.
    if (dbg_on(r.pixel)) {
        debug_trace[0].bounces[pt_push.bounce].nee_visible = occluded ? 0u : 1u;
        dbg_mark(pt_push.bounce, DBG_STAGE_SHADOW);
    }
    if (!occluded) {
        // GI-routed NEE (b >= 1 on a GI-active path) is part of L_o(x_s->x_v);
        // everything else is this pixel's own radiance. One writer per buffer.
        if (r.gi_route != 0.0) {
            float4 acc = path_gi_radiance[r.pixel];
            path_gi_radiance[r.pixel] = float4(acc.xyz + r.contribution, acc.w);
        } else {
            float4 acc = path_radiance[r.pixel];
            path_radiance[r.pixel] = float4(acc.xyz + r.contribution, acc.w);
        }
    }
}
