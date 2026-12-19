// Hardware ray-query traversal (VK_KHR_ray_query) — drop-in replacements for
// bvh.slang's trace_closest / trace_occluded. Only compiled into the *_hw
// kernel variants (-DPT_HW_RQ). Instance masks match path_tracer/accel.rs.
import layouts;
import bindings;
import bvh; // Hit + T_MIN (traversal functions unused here)

[[vk::binding(19, 1)]] RaytracingAccelerationStructure scene_tlas;
static const uint CLOSEST_MASK = 1u;
static const uint SHADOW_MASK = 2u;

Hit trace_closest_hw(float3 ro, float3 rd) {
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = T_MIN;
    ray.TMax = INF;

    // Only the full scene instance preserves the original triangle indices.
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_NONE, CLOSEST_MASK, ray);
    q.Proceed();

    Hit h;
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        h.t = q.CommittedRayT();
        h.bary = q.CommittedTriangleBarycentrics();
        h.tri = q.CommittedPrimitiveIndex();
    } else {
        h.t = INF;
        h.bary = float2(0, 0);
        h.tri = INVALID_INDEX;
    }
    return h;
}

// The shadow instance contains exactly the triangles that block light.
bool trace_occluded_hw(float3 ro, float3 rd, float t_max) {
    if (t_max < T_MIN)
        return false;
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = T_MIN;
    ray.TMax = t_max;

    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_NONE, SHADOW_MASK, ray);
    q.Proceed();
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
