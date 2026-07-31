// ReSTIR GI spatial pass (BIGPLAN Phase 5 / M-H): one pass, 5 taps in a 30 px
// radius, mirroring restir_di_spatial.slang. Consumes gi_tmp (temporal
// output), similarity-tests neighbors against the current G-buffer,
// reconnection-shifts their samples onto the center pixel and merges. Writes
// gi_prev, which resolve consumes this frame and next frame's temporal pass
// treats as history.
//
// PT_FLAG_RESTIR_UNBIASED replaces the 1/M normalization with the Alg. 6 /
// GRIS 1/Z denominator: a second pass retests each merged tap's support of
// the finally chosen sample (using its current-frame gbuf_pos/gbuf_geom
// surface). Flag off = the biased 1/M merge.
import layouts;
import bindings;
import rng;
import sampling;
import queues;
import gbuffer;
import restir_gi_common;
import gi_reservoir;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;
    uint slot = tid.y * cam.resolution.x + tid.x;
    uint frame_parity = (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u;

    GiReservoir r = gi_unpack(gi_tmp[slot]);

    float4 pos4 = gbuf_pos[tid.xy];
    if (pos4.w <= 0.0) {
        gi_prev[slot] = gi_pack(r); // empty from temporal
        return;
    }
    float3 x_v = pos4.xyz;
    float4 cur_geom = gbuf_geom_read(frame_parity, tid.xy);
    float3 n_v = oct_decode(cur_geom.xy);

    // decorrelated stream ("GISP" salt)
    uint rng_state = seed_rng(slot, cam.sample_index ^ 0x47495350u);

    bool unbiased = (pt_push.flags & PT_FLAG_RESTIR_UNBIASED) != 0u;
    float center_m = r.m; // this pixel's own confidence, before tap merges

    // Taps that folded their M into r.m: recorded so the bias-correction pass
    // can retest each one's support of the finally chosen sample using only
    // its current-frame gbuf_pos/gbuf_geom surface.
    int2 tap_px[RESTIR_GI_SPATIAL_TAPS];
    float tap_m[RESTIR_GI_SPATIAL_TAPS];
    uint tap_count = 0;

    for (uint tap = 0; tap < RESTIR_GI_SPATIAL_TAPS; tap++) {
        float2 offset = (float2(rand(rng_state), rand(rng_state)) * 2.0 - 1.0)
                      * RESTIR_GI_SPATIAL_RADIUS;
        int2 np = int2(tid.xy) + int2(offset);
        if (np.x < 0 || np.y < 0
            || np.x >= int(cam.resolution.x) || np.y >= int(cam.resolution.y)
            || all(np == int2(tid.xy)))
            continue;

        float4 nb_geom = gbuf_geom_read(frame_parity, uint2(np));
        if (!gbuffer_similar(cur_geom, nb_geom))
            continue;

        GiReservoir nb = gi_unpack(gi_tmp[uint(np.y) * cam.resolution.x + uint(np.x)]);
        if (nb.m <= 0.0)
            continue;

        // A zero-weight neighbor still represents nb.m candidates. gi_merge
        // folds that confidence into the normalization without allowing the
        // null sample to replace the current winner.
        float p_shift = gi_shift_target(nb, x_v, n_v);
        bool merged = gi_merge(r, nb, p_shift, rng_state);

        if (unbiased && merged) {
            tap_px[tap_count] = np;
            tap_m[tap_count] = nb.m;
            tap_count++;
        }
    }

    if (unbiased) {
        // Z = summed confidence of the reservoirs whose surface could have
        // produced r's winner. The center always can; each tap is retested
        // against the chosen sample using its current-frame position + normal.
        float z = center_m;
        for (uint i = 0; i < tap_count; i++) {
            uint2 p = uint2(tap_px[i]);
            float3 t_pos = gbuf_pos[p].xyz;
            float3 tap_n = oct_decode(gbuf_geom_read(frame_parity, p).xy);
            if (gi_supports(r.x_s, r.n_s, r.L_o,
                            x_v, t_pos, tap_n))
                z += tap_m[i];
        }
        gi_finalize(r, z);
    } else {
        gi_finalize(r, r.m);
    }

    r.x_v = x_v; // re-anchor: W is now normalized in this pixel's domain
    gi_prev[slot] = gi_pack(r);
}
