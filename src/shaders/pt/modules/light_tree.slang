// Many-light sampling over the host-built SAOH light BVH (Conty & Kulla,
// scene/light_tree.rs): one stochastic root-to-leaf descent per NEE replaces
// the distance-blind power CDF, and a bottom-up parent walk recovers the
// exact pick probability for MIS when a BSDF ray hits an emitter.
//
// Every mesh emitter is two-sided (triangle_emission takes |cos|), so the
// orientation term uses |axis . w| and the emission falloff theta_e is pi/2
// everywhere — pbrt-v4's importance with its twoSided flag always on.
import layouts;
import bindings;
import sampling;
import rng;
import sampler;

// Importance of a cluster as seen from p: power * cos(theta') / d^2 with the
// conservative angle subtraction theta' = max(theta_w - theta_o - theta_u, 0);
// d^2 clamps to the cluster's squared half-diagonal so contained/nearby
// points don't explode. No receiver-normal term: light_pdf_for_hit has to
// reproduce this density at emitter hits, where only the previous ray origin
// survives — and |.| terms would break transmissive NEE anyway.
float light_node_importance(LightTreeNode nd, float3 p) {
    float3 c = 0.5 * (nd.aabb_min + nd.aabb_max);
    float3 half_ext = 0.5 * (nd.aabb_max - nd.aabb_min);
    float r2 = dot(half_ext, half_ext);
    float3 to_p = p - c;
    float dist2 = dot(to_p, to_p);
    float d2 = max(dist2, r2);
    if (d2 <= 0.0)
        return 0.0; // degenerate point cluster exactly at p

    float dist = sqrt(dist2);
    // inside the bounding sphere: theta_u = pi/2 wipes the angle term, which
    // both branches below produce naturally from sin_u = 1 / cos_w = 0
    float cos_w = dist > 0.0 ? abs(dot(nd.axis, to_p)) / dist : 0.0;
    float theta_w = acos(clamp(cos_w, 0.0, 1.0));
    float theta_o = acos(clamp(nd.cos_theta_o, -1.0, 1.0));
    float sin_u = dist > 0.0 ? min(sqrt(r2) / dist, 1.0) : 1.0;
    float theta_u = asin(sin_u);

    float theta_p = max(theta_w - theta_o - theta_u, 0.0);
    if (theta_p >= 0.5 * PI) // past theta_e: nothing in the cluster reaches p
        return 0.0;
    return nd.power * cos(theta_p) / d2;
}

// Picks an emissive triangle with probability = product of the per-level
// importance ratios; false when the set is empty or importance dies (which
// only happens when no cluster can contribute at p).
//
// Low-discrepancy modes rescale ONE stratified float down the descent (pbrt
// SampleDiscrete style) so the pick stays a single dimension; PCG mode draws
// a fresh rand per level, bit-identical to the pre-sampler renderer.
bool light_tree_sample(float3 p, float u, inout PathSampler sp, out uint e_idx, out float pmf) {
    e_idx = 0;
    pmf = 0.0;
    uint n, stride;
    emissive_tris.GetDimensions(n, stride);
    if (n == 0)
        return false;

    float acc = 1.0;
    uint node = 0;
    // the bound only guards malformed trees; real depth is O(log n) with the
    // builder's equal-count fallback capping it well below this
    for (uint depth = 0; depth < 256; depth++) {
        LightTreeNode nd = light_tree[node];
        if (nd.left == INVALID_INDEX) {
            e_idx = nd.right;
            pmf = acc;
            return true;
        }
        float wl = light_node_importance(light_tree[nd.left], p);
        float wr = light_node_importance(light_tree[nd.right], p);
        float wsum = wl + wr;
        if (wsum <= 0.0)
            return false;
        float pl = wl / wsum;
        float ul;
        if (sp.mode == SAMPLER_PCG)
            ul = rand(sp.pcg);
        else
            ul = u;
        if (ul < pl) {
            node = nd.left;
            acc *= pl;
            u = min(ul / pl, ONE_MINUS_EPS);
        } else {
            node = nd.right;
            acc *= 1.0 - pl;
            u = min((ul - pl) / (1.0 - pl), ONE_MINUS_EPS);
        }
        // the rescaled float loses ~1 mantissa bit per level: refresh from
        // the PCG fallback before precision dies on pathologically deep trees
        if (sp.mode != SAMPLER_PCG && (depth & 15u) == 15u)
            u = sample_fallback_1d(sp);
    }
    return false;
}

// Legacy PCG signature (ReSTIR candidate generation): one rand per level,
// exactly the original stream.
bool light_tree_sample(float3 p, inout uint rng_state, out uint e_idx, out float pmf) {
    PathSampler sp = sampler_from_pcg(rng_state);
    bool ok = light_tree_sample(p, 0.0, sp, e_idx, pmf);
    rng_state = sp.pcg;
    return ok;
}

// Probability that light_tree_sample(p) picks emissive tri e_idx: the same
// ratio product, accumulated bottom-up from the tri's leaf via parent links.
float light_tree_pmf(uint e_idx, float3 p) {
    uint n, stride;
    emissive_tris.GetDimensions(n, stride);
    if (e_idx >= n)
        return 0.0;

    uint node = emissive_tris[e_idx].leaf_node;
    float pmf = 1.0;
    for (uint depth = 0; depth < 256; depth++) {
        LightTreeNode nd = light_tree[node];
        if (nd.parent == INVALID_INDEX)
            return pmf;
        LightTreeNode par = light_tree[nd.parent];
        float wl = light_node_importance(light_tree[par.left], p);
        float wr = light_node_importance(light_tree[par.right], p);
        float wsum = wl + wr;
        if (wsum <= 0.0)
            return 0.0;
        pmf *= (node == par.left ? wl : wr) / wsum;
        node = nd.parent;
    }
    return 0.0;
}

// emissive_tris is built in ascending tri_index order (build_lights iterates
// the triangle array once) — binary search maps a scene triangle hit back to
// its emissive-set entry. INVALID_INDEX when the tri is not NEE-sampleable.
uint emissive_index_for_tri(uint tri_idx) {
    uint n, stride;
    emissive_tris.GetDimensions(n, stride);
    if (n == 0)
        return INVALID_INDEX;
    uint lo = 0;
    uint hi = n - 1;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (emissive_tris[mid].tri_index < tri_idx)
            lo = mid + 1;
        else
            hi = mid;
    }
    return emissive_tris[lo].tri_index == tri_idx ? lo : INVALID_INDEX;
}
