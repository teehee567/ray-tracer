// Megakernel path tracer on the shared BIGPLAN modules (milestone M-A).
// OpenPBR Surface BSDF via the legacy-material adapter, NEE + MIS, Russian
// roulette, progressive accumulation, filmic tonemap. The wavefront kernels
// (raygen/intersect/shade/shadow/accumulate) run the exact same modules —
// M-A exists so any wavefront diff is plumbing, not math (BIGPLAN §2.10).
//
// Compiled WITHOUT PT_LUTS: descriptor set 0 only (the host reflects a
// single set), so layer-energy terms use the analytic fallbacks in
// albedo_luts.slang instead of the baked tables the wavefront path uses.
import layouts;
import bindings;
import rng;
import sampling;
import sampler;
import camera;
import bvh;
import lights;
import tonemap;
import openpbr;
import surface;

static const float EPS = 0.001;

float3 path_trace(Ray primary, inout PathSampler sp) {
    float3 radiance = float3(0, 0, 0);
    float3 beta = float3(1, 1, 1); // path throughput
    // Solid-angle pdf of the BSDF sample that produced the current ray;
    // 0 = "camera/delta ray, no competing NEE estimator" MIS sentinel. The
    // wavefront tracer carries this in path_throughput.w (BIGPLAN §2.6).
    float prev_pdf = 0.0;

    float3 ro = primary.origin;
    float3 rd = primary.direction;

    // runtime bounce cap, shared with the wavefront host loop
    for (uint bounce = 0; bounce < cam.max_bounces; bounce++) {
        sampler_set_bounce(sp, bounce); // rebase the shared sampler per bounce
        Hit hit = trace_closest(ro, rd);

        if (hit.tri == INVALID_INDEX) {
            // MIS against env NEE, mirroring the emitter-hit weighting below;
            // prev_pdf == 0 (camera/delta ray) keeps full weight.
            float mis_w = 1.0;
            if (prev_pdf > 0.0) {
                float e_pdf = env_light_pdf(rd);
                if (e_pdf > 0.0)
                    mis_w = power_heuristic(prev_pdf, e_pdf);
            }
            radiance += mis_w * beta * skybox.SampleLevel(rd, 0).rgb;
            break;
        }

        SurfaceGeom g;
        OpenPBRSurface s;
        reconstruct_surface(hit.tri, hit.bary, ro, rd, hit.t, g, s);

        float3 wo = -rd;
        float3 ffnormal = dot(g.n, rd) <= 0.0 ? g.n : -g.n;

        // Emitter hit, MIS-weighted against the NEE strategy below.
        float3 emitted = emitted_radiance(s, g, wo);
        if (any(emitted > 0.0)) {
            float mis_w = 1.0;
            if (prev_pdf > 0.0) {
                // ro is the previous vertex (EPS-offset), where NEE competed
                float l_pdf = light_pdf_for_hit(hit.tri, hit.t, rd, ro);
                if (l_pdf > 0.0)
                    mis_w = power_heuristic(prev_pdf, l_pdf);
            }
            radiance += mis_w * beta * emitted;
        }

        // Next-event estimation (transmissive NEE included: bsdf_eval scores
        // light directions on either side of the surface).
        LightSample ls;
        if (sample_lights(g.p, sp, ls) && ls.pdf > 0.0) {
            float bsdf_pdf;
            float3 f = bsdf_eval(s, g, wo, ls.dir, bsdf_pdf);
            if (any(f > 0.0)) {
                float mis_w = ls.is_delta ? 1.0 : power_heuristic(ls.pdf, bsdf_pdf);
                float side = dot(ffnormal, ls.dir) >= 0.0 ? 1.0 : -1.0;
                if (!trace_occluded(g.p + side * ffnormal * EPS, ls.dir, ls.dist - 2.0 * EPS))
                    radiance += beta * f * ls.radiance * mis_w / ls.pdf;
            }
        }

        // BSDF continuation.
        BsdfSample bs = bsdf_sample(s, g, wo, sp);
        if (bs.pdf <= 0.0 || all(bs.f <= 0.0)) {
            break; // absorbed
        }
        beta *= bs.f / bs.pdf;
        prev_pdf = bs.is_delta ? 0.0 : bs.pdf;

        // Russian roulette after bounce 2.
        if (bounce > 2) {
            float p = clamp(max(beta.r, max(beta.g, beta.b)), 0.05, 0.95);
            if (sample_1d(sp, SLOT_RR) > p)
                break;
            beta /= p;
        }

        bool crosses = bs.event == EVENT_TRANSMIT_MEDIUM
                    || bs.event == EVENT_TRANSMIT_SSS
                    || bs.event == EVENT_PASSTHROUGH;
        float3 offset_dir = crosses ? -ffnormal : ffnormal;
        ro = g.p + offset_dir * EPS;
        rd = bs.wi;
    }

    return radiance;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;

    uint pixel_index = tid.y * cam.resolution.x + tid.x;
    uint rng_state = seed_rng(pixel_index, cam.frame);

    // one sampler for the whole path (rebased per bounce inside path_trace), so
    // the megakernel reference runs the exact same sampler as the wavefront.
    PathSampler sp = make_path_sampler(tid.xy, cam.frame, 0u, rng_state, cam.sampler_mode);
    Ray ray = generate_ray(tid.xy, sp);
    float3 color = suppress_fireflies(path_trace(ray, sp), 50.0);

    int2 coord = int2(tid.xy);
    float4 next;
    if (cam.frame == 0) {
        next = float4(color, 1.0);
    } else {
        float4 prev = accumulator[coord];
        if (!all_finite(prev.rgb))
            prev = float4(0, 0, 0, 1);
        float alpha = 1.0 / float(cam.frame + 1);
        next = lerp(prev, float4(color, 1.0), alpha);
    }

    accumulator[coord] = next;
    framebuffer[coord] = float4(filmic_tone_mapping(next.rgb), next.a);
}
