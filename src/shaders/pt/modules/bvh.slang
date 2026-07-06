// BVH2 traversal — port of imports/intersects.comp, returning the compact hit
// (t + barycentrics + triangle index) instead of the old fat HitRecord. All
// surface reconstruction happens at the shading site (BIGPLAN §2.5).
import layouts;
import bindings;

static const float INF = 1e30;
static const uint INVALID_INDEX = 0xFFFFFFFFu;
static const uint MAX_BVH_DEPTH = 64;
static const float T_MIN = 1e-4; // = old main.comp EPSILON

struct Hit {
    float t;
    float2 bary;    // weights of vertices 1 and 2; vertex 0 gets 1 - x - y
    uint tri;       // INVALID_INDEX => miss
};

// Möller–Trumbore, returning only t + barycentrics.
bool intersect_tri(Triangle tri, float3 ro, float3 rd, out float t, out float2 bary) {
    t = 0.0;
    bary = float2(0, 0);

    float3 v0 = tri.vertices[0].xyz;
    float3 ab = tri.vertices[1].xyz - v0;
    float3 ac = tri.vertices[2].xyz - v0;

    float3 p = cross(rd, ac);
    float det = dot(p, ab);
    if (abs(det) < 1e-8)
        return false; // parallel to the triangle plane

    float inv_det = 1.0 / det;
    float3 o = ro - v0;
    float3 q = cross(o, ab);

    t = dot(q, ac) * inv_det;
    if (t < T_MIN)
        return false;

    float u = dot(p, o) * inv_det;
    float v = dot(q, rd) * inv_det;
    if (u < 0.0 || v < 0.0 || u + v > 1.0)
        return false;

    bary = float2(u, v);
    return true;
}

// Slab test; returns entry distance or INF on miss.
float dist_aabb(float3 ro, float3 inv_rd, BvhNode node) {
    float3 t1 = (node.bmin - ro) * inv_rd;
    float3 t2 = (node.bmax - ro) * inv_rd;

    float3 d_min = min(t1, t2);
    float3 d_max = max(t1, t2);

    float t_min = max(max(d_min.x, d_min.y), d_min.z);
    float t_max = min(min(d_max.x, d_max.y), d_max.z);

    return (t_min <= t_max && t_max > 0.0) ? t_min : INF;
}

// Closest hit: explicit stack, front-to-back child ordering, nodes culled
// against the current best hit.
Hit trace_closest(float3 ro, float3 rd) {
    Hit best;
    best.t = INF;
    best.bary = float2(0, 0);
    best.tri = INVALID_INDEX;

    float3 inv_rd = 1.0 / rd;
    uint stack[MAX_BVH_DEPTH + 1];
    uint sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        BvhNode node = bvh_nodes[stack[--sp]];

        if (node.amt != 0) { // leaf
            for (uint i = 0; i < node.amt; i++) {
                float t;
                float2 bary;
                if (intersect_tri(triangles[node.idx + i], ro, rd, t, bary) && t < best.t) {
                    best.t = t;
                    best.bary = bary;
                    best.tri = node.idx + i;
                }
            }
        } else { // interior: push children near-to-far, cull by best.t
            uint l = node.idx;
            uint r = node.idx + 1;
            float dl = dist_aabb(ro, inv_rd, bvh_nodes[l]);
            float dr = dist_aabb(ro, inv_rd, bvh_nodes[r]);
            if (dl < dr) {
                if (dr < best.t) stack[sp++] = r;
                if (dl < best.t) stack[sp++] = l;
            } else {
                if (dl < best.t) stack[sp++] = l;
                if (dr < best.t) stack[sp++] = r;
            }
        }
    }

    return best;
}

// Occlusion: same walk, early-out on any hit closer than t_max. Triangles with
// spec_trans > 0.5 don't occlude (parity with the old fake-glass shadow
// passthrough); retires when real transmission lands.
bool trace_occluded(float3 ro, float3 rd, float t_max) {
    float3 inv_rd = 1.0 / rd;
    uint stack[MAX_BVH_DEPTH + 1];
    uint sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        BvhNode node = bvh_nodes[stack[--sp]];

        if (node.amt != 0) {
            for (uint i = 0; i < node.amt; i++) {
                uint tri_idx = node.idx + i;
                if (materials[triangles[tri_idx].material_idx].spec_trans > 0.5)
                    continue;
                float t;
                float2 bary;
                if (intersect_tri(triangles[tri_idx], ro, rd, t, bary) && t < t_max)
                    return true;
            }
        } else {
            if (dist_aabb(ro, inv_rd, bvh_nodes[node.idx]) < t_max)
                stack[sp++] = node.idx;
            if (dist_aabb(ro, inv_rd, bvh_nodes[node.idx + 1]) < t_max)
                stack[sp++] = node.idx + 1;
        }
    }

    return false;
}
