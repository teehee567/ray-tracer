// ReSTIR GI temporal pass (BIGPLAN Phase 5 / M-H). Runs on the full pixel
// grid after the bounce loop (the initial sample is the frame's own path,
// complete only once every bounce has shaded):
//   1. streams the recorded sample {x_s, n_s, L_o} with source pdf = the b0
//      solid-angle bsdf pdf (same domain as the target -> no Jacobian),
//   2. reprojects the visible point into the previous frame, similarity-tests
//      against the prev G-buffer, M-clamps and merges the history reservoir
//      through the reconnection shift (gi_shift_target),
//   -> writes gi_tmp (the spatial pass consumes it and writes gi_prev).
//
// PT_FLAG_RESTIR_UNBIASED selects the Alg. 6 / GRIS 1/Z denominator with the
// reverse-shift support test against the history anchor; off = biased 1/M.
import layouts;
import bindings;
import rng;
import sampling;
import queues;
import camera;
import gbuffer;
import reservoir; // restir_cam (prev-camera pose, set 2 binding 2)
import restir_gi_common;
import gi_reservoir;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;
    uint slot = tid.y * cam.resolution.x + tid.x;
    uint frame_parity = (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u;

    float4 pos4 = gbuf_pos[tid.xy];
    if (pos4.w <= 0.0) { // primary miss: no visible surface, nothing to reuse
        gi_tmp[slot] = gi_pack(gi_empty());
        return;
    }
    float3 x_v = pos4.xyz;
    float4 cur_geom_raw = gbuf_geom_read(frame_parity, tid.xy);
    float3 n_v = oct_decode(cur_geom_raw.xy);

    // decorrelated from the path stream ("GIRT" salt)
    uint rng_state = seed_rng(slot, cam.sample_index ^ 0x47495254u);

    bool unbiased = (pt_push.flags & PT_FLAG_RESTIR_UNBIASED) != 0u;

    // --- initial sample: this frame's recorded path -------------------------
    GiReservoir r = gi_empty();
    float4 b1 = path_gi_beta1[slot];
    if (b1.w > 0.0) {
        float4 v = path_gi_vertex[slot];
        float3 L_o = path_gi_radiance[slot].xyz;
        gi_update(r, v.xyz, oct16_unpack(asuint(v.w)), L_o,
                  gi_p_hat(L_o) / b1.w, rng_state); // L_o == 0 still counts M
    } else {
        // A visible point always generated one bounce-0 BSDF sample. Delta,
        // transmission, absorption, and other non-reconnectable outcomes are
        // null candidates for the resampled reflection integral, not missing
        // candidates. Counting only reconnectable hits conditions the
        // reservoir on a successful GI path and biases the result bright.
        r.m = 1.0;
    }

    // --- temporal reuse -----------------------------------------------------
    float canonical_m = r.m;
    bool history_merged = false;
    float history_m = 0.0;
    float3 history_xv = float3(0, 0, 0); // history domain anchor (Alg. 6 Z test)
    float3 history_n = float3(0, 0, 1);
    if ((pt_push.flags & PT_FLAG_HISTORY_VALID) != 0u) {
        float2 prev_px;
        if (reproject_pixel(x_v, restir_cam.prev_origin.xyz, restir_cam.prev_rotation, prev_px)) {
            int2 pp_i = int2(floor(prev_px + 0.5));
            pp_i = clamp(pp_i, int2(0, 0),
                         int2(int(cam.resolution.x), int(cam.resolution.y))
                             - int2(1, 1));
            uint2 pp = uint2(pp_i);
            // prev depth was measured along the previous camera ray — compare
            // the current point's distance from that camera (DI pattern)
            float prev_t = length(x_v - restir_cam.prev_origin.xyz);
            float4 cur_geom = float4(cur_geom_raw.xy, prev_t, cur_geom_raw.w);
            float4 prev_geom = gbuf_geom_read(1 - frame_parity, pp);
            if (gbuffer_similar(cur_geom, prev_geom)) {
                GiReservoir prev_r = gi_unpack(gi_prev[pp.y * cam.resolution.x + pp.x]);
                if (prev_r.m > RESTIR_GI_M_CLAMP) { // bound temporal lag
                    prev_r.w_sum *= RESTIR_GI_M_CLAMP / prev_r.m;
                    prev_r.m = RESTIR_GI_M_CLAMP;
                }

                // gi_shift_target is zero for a null history reservoir. Its M
                // still has to be merged; gi_merge deliberately separates
                // confidence accounting from positive-weight sample selection.
                float p_shift = gi_shift_target(prev_r, x_v, n_v);
                bool merged = gi_merge(r, prev_r, p_shift, rng_state);

                if (merged) {
                    history_merged = true;
                    history_m = prev_r.m;
                    history_xv = prev_r.x_v;
                    history_n = oct_decode(prev_geom.xy);
                }
            }
        }
    }

    if (unbiased) {
        // Z = canonical confidence + history confidence iff the history
        // domain (its stored anchor + prev G-buffer normal) supports the
        // winner via the reverse shift.
        float z = canonical_m;
        if (history_merged
            && gi_supports(r.x_s, r.n_s, r.L_o,
                           x_v, history_xv, history_n))
            z += history_m;
        gi_finalize(r, z);
    } else {
        gi_finalize(r, r.m);
    }

    r.x_v = x_v; // re-anchor: W is now normalized in this pixel's domain
    gi_tmp[slot] = gi_pack(r);
}
