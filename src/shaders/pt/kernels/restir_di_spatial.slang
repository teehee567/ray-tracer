// ReSTIR DI spatial pass (BIGPLAN Phase 4, milestone M-G): one pass, 5 taps
// in a 30 px radius. Consumes r_tmp (temporal output), similarity-tests
// neighbors against the current G-buffer, re-evaluates their samples at the
// center pixel (area-measure target, no Jacobian) and merges. Writes r_prev,
// which shade0 consumes this frame and next frame's temporal pass treats as
// history.
//
// PT_FLAG_RESTIR_UNBIASED replaces the 1/M normalization with the Alg. 6 /
// GRIS 1/Z denominator: a second pass retests each merged reservoir's support
// of the finally chosen sample (using its current-frame gbuf_pos/gbuf_geom
// surface) and counts only those that could have produced it, removing the
// biased merge's edge darkening. Flag off = the original biased 1/M merge.
import layouts;
import bindings;
import rng;
import sampling;
import queues;
import gbuffer;
import reservoir;
import restir_surface;
import debug;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;
    uint slot = tid.y * cam.resolution.x + tid.x;
    uint frame_parity = cam.frame & 1;

    Reservoir r = r_tmp[slot];
    PrimarySurface ps = load_primary_surface(slot);
    if (!ps.valid) {
        r_prev[slot] = r; // empty from temporal
        return;
    }

    // decorrelated stream ("SPAT" salt)
    uint rng_state = seed_rng(slot, cam.frame ^ 0x53504154u);
    float4 cur_geom = float4(oct_encode(ps.n), ps.t, ps.rough);

    bool unbiased = (pt_push.flags & PT_FLAG_RESTIR_UNBIASED) != 0u;
    float center_m = r.m; // this pixel's own confidence, before tap merges

    // Taps that contributed their M to r.m (i.e. reservoir_merge did not
    // early-out): recorded so the bias-correction pass can retest each one's
    // support of the finally chosen sample. Only their current-frame
    // gbuf_pos/gbuf_geom surface is needed, so store the pixel + M.
    int2 tap_px[RESTIR_SPATIAL_TAPS];
    float tap_m[RESTIR_SPATIAL_TAPS];
    uint tap_count = 0;

    for (uint tap = 0; tap < RESTIR_SPATIAL_TAPS; tap++) {
        float2 offset = (float2(rand(rng_state), rand(rng_state)) * 2.0 - 1.0)
                      * RESTIR_SPATIAL_RADIUS;
        int2 np = int2(tid.xy) + int2(offset);
        if (np.x < 0 || np.y < 0
            || np.x >= int(cam.resolution.x) || np.y >= int(cam.resolution.y)
            || all(np == int2(tid.xy)))
            continue;

        float4 nb_geom = gbuf_geom_read(frame_parity, uint2(np));
        if (!gbuffer_similar(cur_geom, nb_geom))
            continue;

        Reservoir nb = r_tmp[uint(np.y) * cam.resolution.x + uint(np.x)];
        if (nb.m <= 0.0 || nb.w <= 0.0)
            continue;

        float p_hat_here = 0.0;
        float3 wi, contribution;
        float dist;
        if (light_ref_contribution(nb.y, ps.pos, wi, dist, contribution))
            p_hat_here = restir_p_hat(ps.n, ps.wo, ps.albedo, ps.rough, ps.metal,
                                      wi, contribution);
        reservoir_merge(r, nb, p_hat_here, rng_state);

        // p_hat_here > 0 is exactly when reservoir_merge folded nb.m into r.m.
        if (unbiased && p_hat_here > 0.0) {
            tap_px[tap_count] = np;
            tap_m[tap_count] = nb.m;
            tap_count++;
        }
    }

    if (unbiased) {
        // Z = summed confidence of the reservoirs whose surface could have
        // produced r.y. The center always can (r.p_hat_y > 0 for a valid
        // winner); each tap is retested against the chosen sample using its
        // current-frame position + normal from the G-buffer.
        float z = center_m;
        for (uint i = 0; i < tap_count; i++) {
            uint2 p = uint2(tap_px[i]);
            float3 t_pos = gbuf_pos[p].xyz;
            float3 t_n = oct_decode(gbuf_geom_read(frame_parity, p).xy);
            if (light_ref_support(r.y, t_pos, t_n))
                z += tap_m[i];
        }
        reservoir_finalize_z(r, z);
    } else {
        reservoir_finalize(r);
    }

    r_prev[slot] = r;

    // Probe: the final (post-spatial) reservoir this pixel hands to shade.
    // Comparing restir_s_phat against shade's own bsdf_eval at the same wi
    // localizes the restir_p_hat proxy vs full-BSDF divergence (cause E).
    if (dbg_on(slot)) {
        debug_trace[0].header.restir_s_m = r.m;
        debug_trace[0].header.restir_s_w = r.w;
        debug_trace[0].header.restir_s_phat = r.p_hat_y;
        debug_trace[0].header.restir_s_ref = r.y.packed;
    }
}
