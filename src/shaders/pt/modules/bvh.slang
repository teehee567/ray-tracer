// BVH2 traversal — port of imports/intersects.comp, returning the compact hit
// (t + barycentrics + triangle index) instead of the old fat HitRecord. All
// surface reconstruction happens at the shading site (BIGPLAN §2.5).
import layouts;
import bindings;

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

// Descend directly and push only a postponed sibling. A path can postpone
// at most one sibling per level, plus the sentinel that ends the walk.
Hit trace_bvh(float3 ro, float3 rd, float limit, bool shadow) {
    Hit best;
    best.t = limit;
    best.bary = float2(0, 0);
    best.tri = INVALID_INDEX;

    BvhNode root = bvh_nodes[0];
    if (root.amt == 0 && root.idx == 0)
        return best; // inverted empty-scene root

    float3 inv_rd = 1.0 / rd;
    uint stack[MAX_BVH_DEPTH + 1];
    uint sp = 0;
    stack[sp++] = INVALID_INDEX;
    uint current = 0;
    while (current != INVALID_INDEX) {
        BvhNode node = bvh_nodes[current];
        if (node.amt == 0) {
            uint a = node.idx;
            uint b = a + 1;
            float dl = dist_aabb(ro, inv_rd, bvh_nodes[a]);
            float dr = dist_aabb(ro, inv_rd, bvh_nodes[b]);
            // Closest-hit visits the nearer child, breaking ties to the right.
            // Shadows keep the previous right-first order whenever possible.
            bool left_first = shadow ? dr >= best.t : dl < dr;
            if (max(dl, dr) < best.t)
                stack[sp++] = left_first ? b : a;
            if (min(dl, dr) < best.t) {
                current = left_first ? a : b;
                continue;
            }
        } else {
            for (uint i = 0; i < node.amt; i++) {
                uint id = node.idx + i;
                float t;
                float2 bary;
                if (intersect_tri(triangles[id], ro, rd, t, bary) && t < best.t) {
                    // Only actual shadow hits need a glass passthrough check.
                    if (shadow && materials[triangles[id].material_idx].spec_trans > 0.5)
                        continue;
                    best.t = t;
                    best.bary = bary;
                    best.tri = id;
                    if (shadow)
                        return best;
                }
            }
        }

        current = stack[--sp];
    }
    return best;
}

Hit trace_closest(float3 ro, float3 rd) {
    return trace_bvh(ro, rd, INF, false);
}

bool trace_occluded(float3 ro, float3 rd, float t_max) {
    return trace_bvh(ro, rd, t_max, true).tri != INVALID_INDEX;
}
