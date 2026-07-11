// Hardware ray-query traversal (VK_KHR_ray_query) — drop-in replacements for
// bvh.slang's trace_closest / trace_occluded. Only compiled into the *_hw
// kernel variants (-DPT_HW_RQ); the TLAS holds one identity instance over the
// whole scene triangle list, so CommittedPrimitiveIndex() == the scene-buffer
// triangle index and barycentrics match Möller–Trumbore's (weights of
// vertices 1 and 2).
import layouts;
import bindings;
import bvh; // Hit + T_MIN (traversal functions unused here)

[[vk::binding(19, 1)]] RaytracingAccelerationStructure scene_tlas;

Hit trace_closest_hw(float3 ro, float3 rd) {
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = T_MIN;
    ray.TMax = INF;

    // geometry is non-opaque (for the shadow passthrough); closest-hit wants
    // every triangle, so force opaque and skip the candidate loop entirely
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_NONE, 0xff, ray);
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

// Parity with bvh.slang trace_occluded: triangles with spec_trans > 0.5 do
// not occlude (fake-glass shadow passthrough).
bool trace_occluded_hw(float3 ro, float3 rd, float t_max) {
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = T_MIN;
    ray.TMax = t_max;

    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene_tlas, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {
        uint tri_idx = q.CandidatePrimitiveIndex();
        if (materials[triangles[tri_idx].material_idx].spec_trans <= 0.5)
            q.CommitNonOpaqueTriangleHit(); // ACCEPT_FIRST_HIT ends the search
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}
