// ReSTIR DI temporal pass (BIGPLAN Phase 4, milestones M-E/M-F). Runs on the
// full pixel grid between intersect0 and shade0:
//   1. writes the current G-buffer from the primary hit,
//   2. RIS over M=32 candidates from the exact NEE selection distribution,
//   3. one shadow ray on the selected candidate (kill if occluded),
//   4. reprojects into the previous frame, similarity-tests against the prev
//      G-buffer, M-clamps and merges the history reservoir,
//   -> writes r_tmp (the spatial pass consumes it and writes r_prev).
//
// Bias stance (documented): naive merge — mild edge darkening bounded by the
// similarity tests and candidate visibility; PT_FLAG_RESTIR_DI off gives
// ground-truth NEE. Unbiased upgrade path: Bitterli 2020 Alg. 6 / GRIS.
import layouts;
import bindings;
import rng;
import sampling;
import queues;
import bvh;
import camera;
import gbuffer;
import reservoir;
import restir_surface;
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
    uint frame_parity = cam.frame & 1;

    PrimarySurface ps = load_primary_surface(slot);
    if (!ps.valid) {
        gbuffer_write_miss(tid.xy, cam.frame);
        r_tmp[slot] = reservoir_empty();
        return;
    }
    gbuffer_write(tid.xy, cam.frame, ps.pos, ps.t, ps.n, ps.rough, ps.albedo, ps.mat_id);

    // decorrelated from the path stream ("RSTR" salt)
    uint rng_state = seed_rng(slot, cam.frame ^ 0x52535452u);

    // --- initial candidates (RIS) -------------------------------------------
    Reservoir r = reservoir_empty();
    for (uint i = 0; i < RESTIR_CANDIDATES; i++) {
        LightSampleRef ref;
        float pdf_area, dist;
        float3 wi, contribution;
        float w = 0.0;
        float p_hat = 0.0;
        if (restir_sample_candidate(ps.pos, rng_state, ref, pdf_area, wi, dist, contribution)) {
            p_hat = restir_p_hat(ps.n, ps.wo, ps.albedo, ps.rough, ps.metal, wi, contribution);
            w = p_hat / pdf_area;
        }
        reservoir_update(r, ref, w, p_hat, rng_state); // w == 0 still counts toward M
    }

    // --- candidate visibility (kill if occluded) ------------------------------
    if (r.w_sum > 0.0) {
        float3 wi, contribution;
        float dist;
        bool lit = light_ref_contribution(r.y, ps.pos, wi, dist, contribution);
#ifdef PT_HW_RQ
        bool occluded = lit && trace_occluded_hw(ps.pos + ps.n * EPS, wi, dist - 2.0 * EPS);
#else
        bool occluded = lit && trace_occluded(ps.pos + ps.n * EPS, wi, dist - 2.0 * EPS);
#endif
        if (!lit || occluded) {
            r.w_sum = 0.0;
            r.p_hat_y = 0.0;
        }
    }

    // --- temporal reuse ---------------------------------------------------------
    if ((pt_push.flags & PT_FLAG_HISTORY_VALID) != 0u) {
        float2 prev_px;
        if (reproject_pixel(ps.pos, restir_cam.prev_origin.xyz, restir_cam.prev_rotation, prev_px)) {
            uint2 pp = uint2(prev_px);
            // The previous G-buffer depth is measured along the previous
            // camera ray, so compare against the current point's distance
            // from that previous camera instead of the current-frame hit t.
            float prev_t = length(ps.pos - restir_cam.prev_origin.xyz);
            float4 cur_geom = float4(oct_encode(ps.n), prev_t, ps.rough);
            float4 prev_geom = gbuf_geom_read(1 - frame_parity, pp);
            if (gbuffer_similar(cur_geom, prev_geom)) {
                Reservoir prev_r = r_prev[pp.y * cam.resolution.x + pp.x];
                if (prev_r.m > RESTIR_M_CLAMP) // bound history influence
                    prev_r.m = RESTIR_M_CLAMP;

                float p_hat_here = 0.0;
                float3 wi, contribution;
                float dist;
                if (light_ref_contribution(prev_r.y, ps.pos, wi, dist, contribution))
                    p_hat_here = restir_p_hat(ps.n, ps.wo, ps.albedo, ps.rough, ps.metal,
                                              wi, contribution);
                reservoir_merge(r, prev_r, p_hat_here, rng_state);
            }
        }
    }

    reservoir_finalize(r);
    r_tmp[slot] = r;
}
