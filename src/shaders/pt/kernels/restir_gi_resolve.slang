// ReSTIR GI resolve pass (BIGPLAN Phase 5 / M-H): the final gather. Runs on
// the full pixel grid after the spatial pass and before accumulate.
//   L_gi(x_v) = f(x_v, wo, wi_s) * L_o * W * visibility(x_v -> x_s)
// added into path_radiance (single writer per pixel, after the loop's final
// barrier — no atomics).
//
// The visible surface is re-derived from the stashed primary hit: path_hit /
// path_origin / path_dir were overwritten after bounce 0, so this pass reads
// gi_prim_hit + gi_prim_dir and recovers the origin from the G-buffer world
// position (ro = x_v - t * rd cancels exactly in reconstruct_surface's
// g.p = ro + t * rd). Compiled WITH -DPT_LUTS so bsdf_eval matches shade's
// energy-compensated evaluation; the -DPT_HW_RQ variant traces the visibility
// ray with ray query.
import layouts;
import bindings;
import queues;
import surface;
import openpbr;
import bvh;
import gbuffer;
import restir_gi_common;
import gi_reservoir;
#ifdef PT_HW_RQ
import trace_hw;
#endif

static const float EPS = 0.001;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;
    uint slot = tid.y * cam.resolution.x + tid.x;

    float4 hit = gi_prim_hit[slot];
    uint tri = asuint(hit.w);
    if (tri == INVALID_INDEX)
        return; // primary miss

    // Only pixels whose b0 rebased excluded their indirect light from
    // path_radiance; adding a reused GI estimate elsewhere would double-count.
    float4 dir4 = gi_prim_dir[slot];
    if (dir4.w == 0.0)
        return;

    GiReservoir r = gi_unpack(gi_prev[slot]);
    if (r.W <= 0.0 || gi_p_hat(r.L_o) <= 0.0)
        return;

    float3 x_v = gbuf_pos[tid.xy].xyz;
    float3 rd = dir4.xyz;
    float3 ro = x_v - hit.x * rd; // exact: g.p = ro + t*rd == x_v

    SurfaceGeom g;
    OpenPBRSurface s;
    reconstruct_surface(tri, hit.yz, ro, rd, hit.x, g, s);

    float3 to_s = r.x_s - x_v;
    float dist = length(to_s);
    if (dist <= 2.0 * EPS)
        return;
    if (dot(r.n_s, x_v - r.x_s) <= 0.0)
        return; // never reconnect through the secondary surface's back side
    float3 wi = to_s / dist;

    float pdf;
    float3 f = bsdf_eval(s, g, -rd, wi, pdf); // f includes |cos|
    if (all(f <= 0.0))
        return;

    float3 ffnormal = dot(g.n, rd) <= 0.0 ? g.n : -g.n;
    float side = dot(ffnormal, wi) >= 0.0 ? 1.0 : -1.0;
    float3 origin = x_v + side * ffnormal * EPS;
#ifdef PT_HW_RQ
    bool occluded = trace_occluded_hw(origin, wi, dist - 2.0 * EPS);
#else
    bool occluded = trace_occluded(origin, wi, dist - 2.0 * EPS);
#endif
    if (occluded)
        return;

    float4 acc = path_radiance[slot];
    path_radiance[slot] = float4(acc.xyz + f * r.L_o * r.W, acc.w);
}
