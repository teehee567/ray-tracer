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
import debug;

static const float EPS = 0.001;

// Primary-hit values for the debug views. The wavefront reads these back from
// the set-1 G-buffer, which mega cannot reach (its pipeline layout is set-0
// only), so it carries them out of the path loop instead.
struct PrimaryInfo {
    float3 albedo;
    float3 normal;
    float depth;
    float roughness;
    uint mat_id;
    uint lobe;
    float pdf;
    float3 throughput;
    uint bounces;
};

PrimaryInfo primary_info_default() {
    PrimaryInfo p;
    p.albedo = float3(0, 0, 0);
    p.normal = float3(0, 0, 0);
    p.depth = 0.0;
    p.roughness = 0.0;
    p.mat_id = INVALID_INDEX;
    p.lobe = DBG_LOBE_NONE;
    p.pdf = 0.0;
    p.throughput = float3(1, 1, 1);
    p.bounces = 0u;
    return p;
}

// `slot` drives the debug probe only (slot == pixel == y*W + x). When the
// probe is off, `dbg` is a uniform false and every guarded block below folds
// away to a wave-coherent not-taken branch.
float3 path_trace(Ray primary, inout PathSampler sp, uint slot, out PrimaryInfo prim) {
    bool dbg = dbg_on(slot);
    prim = primary_info_default();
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

        if (dbg) {
            dbg_reached(bounce);
            debug_trace[0].bounces[bounce].ray_origin = ro;
            debug_trace[0].bounces[bounce].ray_dir = rd;
            debug_trace[0].bounces[bounce].hit_t = hit.t;
            debug_trace[0].bounces[bounce].tri_index = hit.tri;
            debug_trace[0].bounces[bounce].bary = hit.bary;
            debug_trace[0].bounces[bounce].beta_in = beta;
            debug_trace[0].bounces[bounce].prev_pdf = prev_pdf;
            dbg_mark(bounce, DBG_STAGE_INTERSECT);
        }

        if (hit.tri == INVALID_INDEX) {
            // MIS against env NEE, mirroring the emitter-hit weighting below;
            // prev_pdf == 0 (camera/delta ray) keeps full weight.
            float mis_w = 1.0;
            float e_pdf = 0.0;
            if (prev_pdf > 0.0) {
                e_pdf = env_light_pdf(rd);
                if (e_pdf > 0.0)
                    mis_w = power_heuristic(prev_pdf, e_pdf);
            }
            // furnace: env forced to 1 so a correct BSDF integrates to exactly
            // 1.0 everywhere — turns an energy-compensation error into a flat
            // readable offset instead of a scene-dependent one
            float3 env = dbg_furnace() ? float3(1, 1, 1) : skybox.SampleLevel(rd, 0).rgb;
            radiance += mis_w * beta * env;
            if (dbg) {
                debug_trace[0].bounces[bounce].emitted = env;
                debug_trace[0].bounces[bounce].emit_mis_w = mis_w;
                debug_trace[0].bounces[bounce].emit_light_pdf = e_pdf;
                debug_trace[0].bounces[bounce].beta_out = beta;
                dbg_mark(bounce, DBG_STAGE_SHADE_MISS);
            }
            break;
        }

        SurfaceGeom g;
        OpenPBRSurface s;
        reconstruct_surface(hit.tri, hit.bary, ro, rd, hit.t, g, s);

        float3 wo = -rd;
        float3 ffnormal = dot(g.n, rd) <= 0.0 ? g.n : -g.n;

        if (dbg) {
            debug_trace[0].bounces[bounce].hit_pos = g.p;
            debug_trace[0].bounces[bounce].mat_id = triangles[hit.tri].material_idx;
            debug_trace[0].bounces[bounce].normal_shade = g.n;
            debug_trace[0].bounces[bounce].normal_ff = ffnormal;
            debug_trace[0].bounces[bounce].backface = g.backface ? 1u : 0u;
            // resolved OpenPBR params: the adapter output, not the raw
            // Disney-parameterised material buffer
            debug_trace[0].bounces[bounce].base_color = s.base_color;
            debug_trace[0].bounces[bounce].base_metalness = s.base_metalness;
            debug_trace[0].bounces[bounce].spec_color = s.specular_color;
            debug_trace[0].bounces[bounce].spec_roughness = s.specular_roughness;
            debug_trace[0].bounces[bounce].spec_ior = s.specular_ior;
            debug_trace[0].bounces[bounce].transmission_weight = s.transmission_weight;
            debug_trace[0].bounces[bounce].subsurface_weight = s.subsurface_weight;
            debug_trace[0].bounces[bounce].coat_weight = s.coat_weight;
            debug_trace[0].bounces[bounce].fuzz_weight = s.fuzz_weight;
            debug_trace[0].bounces[bounce].geometry_opacity = s.geometry_opacity;
            debug_trace[0].bounces[bounce].thin_walled = s.thin_walled ? 1u : 0u;
            dbg_mark(bounce, DBG_STAGE_SHADE_SURFACE);
        }

        if (bounce == 0) {
            // same albedo convention as gbuffer.slang: (1-M)*rho + M*F0
            prim.albedo = lerp(s.base_color, s.specular_color, s.base_metalness);
            prim.normal = ffnormal;
            prim.depth = hit.t;
            prim.roughness = s.specular_roughness;
            prim.mat_id = triangles[hit.tri].material_idx;
        }
        prim.bounces = bounce + 1u;

        // Emitter hit, MIS-weighted against the NEE strategy below. Furnace
        // mode drops emitters entirely so only the BSDF is under test.
        float3 emitted = dbg_furnace() ? float3(0, 0, 0) : emitted_radiance(s, g, wo);
        if (any(emitted > 0.0)) {
            float mis_w = 1.0;
            float l_pdf = 0.0;
            if (prev_pdf > 0.0) {
                // ro is the previous vertex (EPS-offset), where NEE competed
                l_pdf = light_pdf_for_hit(hit.tri, hit.t, rd, ro);
                if (l_pdf > 0.0)
                    mis_w = power_heuristic(prev_pdf, l_pdf);
            }
            radiance += mis_w * beta * emitted;
            if (dbg) {
                debug_trace[0].bounces[bounce].emitted = emitted;
                debug_trace[0].bounces[bounce].emit_mis_w = mis_w;
                // l_pdf > 0 on a triangle sample_lights would have rejected
                // (zero textured emission) is the MIS asymmetry
                debug_trace[0].bounces[bounce].emit_light_pdf = l_pdf;
            }
        }

        // Next-event estimation (transmissive NEE included: bsdf_eval scores
        // light directions on either side of the surface).
        LightSample ls;
        if (!dbg_furnace() && sample_lights(g.p, sp, ls) && ls.pdf > 0.0) {
            float bsdf_pdf;
            float3 f = bsdf_eval(s, g, wo, ls.dir, bsdf_pdf);
            if (dbg) {
                debug_trace[0].bounces[bounce].nee_dir = ls.dir;
                debug_trace[0].bounces[bounce].nee_dist = ls.dist;
                debug_trace[0].bounces[bounce].nee_radiance = ls.radiance;
                debug_trace[0].bounces[bounce].nee_pdf = ls.pdf;
                debug_trace[0].bounces[bounce].nee_f = f;
                debug_trace[0].bounces[bounce].nee_bsdf_pdf = bsdf_pdf;
                debug_trace[0].bounces[bounce].nee_is_delta = ls.is_delta ? 1u : 0u;
                dbg_mark(bounce, DBG_STAGE_NEE);
            }
            if (any(f > 0.0)) {
                float mis_w = ls.is_delta ? 1.0 : power_heuristic(ls.pdf, bsdf_pdf);
                float side = dot(ffnormal, ls.dir) >= 0.0 ? 1.0 : -1.0;
                bool occluded =
                    trace_occluded(g.p + side * ffnormal * EPS, ls.dir, ls.dist - 2.0 * EPS);
                float3 contrib = beta * f * ls.radiance * mis_w / ls.pdf;
                if (!occluded)
                    radiance += contrib;
                if (dbg) {
                    debug_trace[0].bounces[bounce].nee_mis_w = mis_w;
                    // visibility disagreeing between HW and SW traversal at
                    // identical geometry is the fake-glass passthrough split
                    debug_trace[0].bounces[bounce].nee_visible = occluded ? 0u : 1u;
                    debug_trace[0].bounces[bounce].nee_contribution = occluded ? float3(0, 0, 0)
                                                                               : contrib;
                    dbg_mark(bounce, DBG_STAGE_SHADOW);
                }
            }
        }

        // BSDF continuation.
        BsdfSample bs = bsdf_sample(s, g, wo, sp);
        if (dbg) {
            debug_trace[0].bounces[bounce].bsdf_wi = bs.wi;
            debug_trace[0].bounces[bounce].bsdf_f = bs.f;
            debug_trace[0].bounces[bounce].bsdf_pdf = bs.pdf;
            debug_trace[0].bounces[bounce].lobe = bs.lobe;
            debug_trace[0].bounces[bounce].event = bs.event;
            debug_trace[0].bounces[bounce].is_delta = bs.is_delta ? 1u : 0u;
            dbg_mark(bounce, DBG_STAGE_BSDF);
        }
        if (bounce == 0) {
            prim.lobe = bs.lobe;
            prim.pdf = bs.pdf;
        }
        if (bs.pdf <= 0.0 || all(bs.f <= 0.0)) {
            if (dbg) {
                debug_trace[0].bounces[bounce].beta_out = beta;
                dbg_mark(bounce, DBG_STAGE_ABSORBED);
            }
            break; // absorbed
        }
        beta *= bs.f / bs.pdf;
        prev_pdf = bs.is_delta ? 0.0 : bs.pdf;

        // Russian roulette after bounce 2.
        if (bounce > 2) {
            float p = clamp(max(beta.r, max(beta.g, beta.b)), 0.05, 0.95);
            if (dbg)
                debug_trace[0].bounces[bounce].rr_p = p;
            if (sample_1d(sp, SLOT_RR) > p) {
                if (dbg) {
                    debug_trace[0].bounces[bounce].beta_out = beta;
                    dbg_mark(bounce, DBG_STAGE_RR_KILL);
                }
                break;
            }
            beta /= p;
        }

        if (dbg)
            debug_trace[0].bounces[bounce].beta_out = beta;
        prim.throughput = beta;

        bool crosses = bs.event == EVENT_TRANSMIT_MEDIUM
                    || bs.event == EVENT_TRANSMIT_SSS
                    || bs.event == EVENT_PASSTHROUGH;
        float3 offset_dir = crosses ? -ffnormal : ffnormal;
        ro = g.p + offset_dir * EPS;
        rd = bs.wi;
    }

    return radiance;
}

// Debug AOV resolve. Mirrors the wavefront's accumulate.slang switch, but fed
// from PrimaryInfo instead of the set-1 G-buffer. DBG_VIEW_QUEUE has no mega
// analogue (there are no queues) and falls through to the beauty image.
float3 mega_debug_view(PrimaryInfo prim, float3 beauty) {
    switch (cam.debug_view) {
    case DBG_VIEW_ALBEDO:
        return prim.albedo;
    case DBG_VIEW_NORMAL:
        return prim.normal * 0.5 + 0.5;
    case DBG_VIEW_DEPTH:
        // reciprocal so the range is bounded without a scene-size knob
        return dbg_ramp(prim.depth <= 0.0 ? 0.0 : 1.0 / (1.0 + prim.depth * 0.1));
    case DBG_VIEW_ROUGHNESS:
        return float3(prim.roughness, prim.roughness, prim.roughness);
    case DBG_VIEW_MATID:
        return dbg_id_color(prim.mat_id);
    case DBG_VIEW_LOBE:
        return dbg_id_color(prim.lobe);
    case DBG_VIEW_PDF:
        return dbg_ramp(prim.pdf <= 0.0 ? 0.0 : 1.0 / (1.0 + prim.pdf));
    case DBG_VIEW_THROUGHPUT:
        return prim.throughput;
    case DBG_VIEW_BOUNCES:
        return dbg_ramp(float(prim.bounces) / float(max(cam.max_bounces, 1u)));
    default:
        return filmic_tone_mapping(beauty);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;

    uint pixel_index = tid.y * cam.resolution.x + tid.x;
    uint rng_state = seed_rng(pixel_index, cam.sample_index);

    bool dbg = dbg_on(pixel_index);
    // Mega is compiled without PT_LUTS / PT_RESTIR / PT_SSS_WALK and has no
    // ray-query variant, so its config word is a constant — recorded anyway so
    // an A/B diff against a wavefront capture states the difference outright
    // instead of leaving it to be remembered.
    if (dbg)
        dbg_begin(pixel_index, DEBUG_BACKEND_MEGA, 0u);

    // one sampler for the whole path (rebased per bounce inside path_trace), so
    // the megakernel reference runs the exact same sampler as the wavefront.
    PathSampler sp = make_path_sampler(tid.xy, cam.sample_index, 0u,
                                       rng_state, cam.sampler_mode);
    Ray ray = generate_ray(tid.xy, sp);
    PrimaryInfo prim;
    float3 raw = path_trace(ray, sp, pixel_index, prim);
    float3 color = suppress_fireflies(raw, 50.0);

    if (dbg) {
        debug_trace[0].header.radiance = raw;
        debug_trace[0].header.clamped = any(color != raw) ? 1u : 0u;
    }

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

    // The debug views replace the framebuffer only — the accumulator above is
    // already written, so toggling a view never disturbs convergence.
    float3 shown = mega_debug_view(prim, next.rgb);
    framebuffer[coord] = float4(shown, next.a);

    if (dbg) {
        debug_trace[0].header.accum_rgb = next.rgb;
        debug_trace[0].header.framebuf_rgb = shown;
    }
}
