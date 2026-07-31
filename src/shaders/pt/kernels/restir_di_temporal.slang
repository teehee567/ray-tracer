// ReSTIR DI temporal pass (BIGPLAN Phase 4, milestones M-E/M-F). Runs on the
// full pixel grid between intersect0 and shade0:
//   1. writes the current G-buffer from the primary hit,
//   2. RIS over RESTIR_CANDIDATES candidates from the exact NEE selection
//      distribution,
//   3. one shadow ray on the selected candidate (kill if occluded),
//   4. reprojects into the previous frame, similarity-tests against the prev
//      G-buffer, M-clamps and merges the history reservoir,
//   -> writes r_tmp (the spatial pass consumes it and writes r_prev).
//
// Reuse normalization: PT_FLAG_RESTIR_UNBIASED selects the Alg. 6 / GRIS 1/Z
// denominator (canonical + history, each counted only when its own surface
// could have produced the chosen sample); off = the biased 1/M merge, whose
// residual edge darkening is bounded by the similarity gate + candidate
// visibility. PT_FLAG_RESTIR_DI off gives ground-truth NEE for A/B validation.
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
import debug;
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
    uint frame_parity = (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u;

    PrimarySurface ps = load_primary_surface(slot);
    if (!ps.valid) {
        gbuffer_write_miss(tid.xy, frame_parity);
        r_tmp[slot] = reservoir_empty();
        return;
    }
    gbuffer_write(tid.xy, frame_parity, ps.pos, ps.t, ps.n, ps.rough, ps.albedo, ps.mat_id);

    // decorrelated from the path stream ("RSTR" salt)
    uint rng_state = seed_rng(slot, cam.sample_index ^ 0x52535452u);

    bool unbiased = (pt_push.flags & PT_FLAG_RESTIR_UNBIASED) != 0u;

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
    float canonical_m = r.m; // this frame's own candidate confidence
    bool history_merged = false;
    float history_m = 0.0;
    float3 history_n = float3(0, 0, 1); // previous surface normal (Alg. 6 Z test)
    if ((pt_push.flags & PT_FLAG_HISTORY_VALID) != 0u) {
        float2 prev_px;
        if (reproject_pixel(ps.pos, restir_cam.prev_origin.xyz, restir_cam.prev_rotation, prev_px)) {
            // reproject_pixel returns the continuous raster coordinate. The
            // camera ray used +/-0.5 px jitter, so truncation systematically
            // picked the upper/left neighbor for negative jitter.
            int2 pp_i = int2(floor(prev_px + 0.5));
            pp_i = clamp(pp_i, int2(0, 0),
                         int2(int(cam.resolution.x), int(cam.resolution.y))
                             - int2(1, 1));
            uint2 pp = uint2(pp_i);
            // The previous G-buffer depth is measured along the previous
            // camera ray, so compare against the current point's distance
            // from that previous camera instead of the current-frame hit t.
            float prev_t = length(ps.pos - restir_cam.prev_origin.xyz);
            float4 cur_geom = float4(oct_encode(ps.n), prev_t, ps.rough);
            float4 prev_geom = gbuf_geom_read(1 - frame_parity, pp);
            if (gbuffer_similar(cur_geom, prev_geom)) {
                Reservoir prev_r = r_prev[pp.y * cam.resolution.x + pp.x];
                if (prev_r.m > RESTIR_M_CLAMP) { // bound history influence
                    prev_r.w_sum *= RESTIR_M_CLAMP / prev_r.m;
                    prev_r.m = RESTIR_M_CLAMP;
                }

                float p_hat_here = 0.0;
                float3 wi, contribution;
                float dist;
                if (light_ref_contribution(prev_r.y, ps.pos, wi, dist, contribution))
                    p_hat_here = restir_p_hat(ps.n, ps.wo, ps.albedo, ps.rough, ps.metal,
                                              wi, contribution);
                bool merged = reservoir_merge(r, prev_r, p_hat_here, rng_state);

                if (merged) {
                    history_merged = true;
                    history_m = prev_r.m; // clamped value, as merged
                    history_n = oct_decode(prev_geom.xy);
                }
            }
        }
    }

    if (unbiased) {
        // Alg. 6 / GRIS denominator. The canonical reservoir always supports
        // r.y (r.p_hat_y > 0 for a valid winner). The history supports it only
        // if the previous surface saw the chosen light.
        float z = canonical_m;
        if (history_merged && light_ref_support(r.y, ps.pos, history_n))
            z += history_m;
        reservoir_finalize_z(r, z);
    } else {
        reservoir_finalize(r);
    }
    r_tmp[slot] = r;

    // Probe: reservoir after temporal reuse, before the spatial pass. Together
    // with restir_s_* it shows how much each reuse stage moved M/W/p̂.
    if (dbg_on(slot)) {
        debug_trace[0].header.restir_t_m = r.m;
        debug_trace[0].header.restir_t_w = r.w;
        debug_trace[0].header.restir_t_phat = r.p_hat_y;
        debug_trace[0].header.restir_t_ref = r.y.packed;
    }
}
