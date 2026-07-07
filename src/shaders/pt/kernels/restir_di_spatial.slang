// ReSTIR DI spatial pass (BIGPLAN Phase 4, milestone M-G): one pass, 5 taps
// in a 30 px radius. Consumes r_tmp (temporal output), similarity-tests
// neighbors against the current G-buffer, re-evaluates their samples at the
// center pixel (area-measure target, no Jacobian) and merges. Writes r_prev,
// which shade0 consumes this frame and next frame's temporal pass treats as
// history.
import layouts;
import bindings;
import rng;
import sampling;
import queues;
import gbuffer;
import reservoir;
import restir_surface;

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
    }

    reservoir_finalize(r);
    r_prev[slot] = r;
}
