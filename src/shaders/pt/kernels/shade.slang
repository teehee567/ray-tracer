// Wavefront shade kernel (BIGPLAN §2.6) — the megakernel loop body, unrolled
// across dispatches. Per popped path: interior-medium transport, miss/sky,
// surface reconstruction, emitter MIS, NEE (premultiplied shadow ray), BSDF
// continuation, Russian roulette, next-queue push.
//
// The MIS carrier: path_throughput.w holds the solid-angle pdf of the BSDF
// sample that generated THIS ray (0 = camera/delta/volume sentinel — no
// competing NEE estimator). Step 3 reads it, step 5 writes it.
//
// Compiled WITH -DPT_LUTS: layer-energy terms come from the baked LUTs
// (set 1 bindings 14/15, written by lut_bake).
//
// EVERY exit path must persist path_rng[slot], or the surviving path reuses
// stale numbers next bounce (§2.7).
import layouts;
import bindings;
import rng;
import sampler;
import sampling;
import lights;
import queues;
import surface;
import openpbr;
import medium;
import sss;
import gbuffer;
import debug;
#ifdef PT_RESTIR
import reservoir;
import restir_gi_common;
import coat; // coat_roughen_base for the GI-owned G-buffer write
#endif

static const float EPS = 0.001;

void store_radiance(uint slot, float3 add) {
    float4 acc = path_radiance[slot];
    path_radiance[slot] = float4(acc.xyz + add, acc.w);
}

#ifdef PT_RESTIR
// ReSTIR GI: L_o(x_s -> x_v) accumulator — b1 NEE and every bounce>=2
// contribution on a GI-active path (rebased measure, beta1 excluded).
void store_gi_radiance(uint slot, float3 add) {
    float4 acc = path_gi_radiance[slot];
    path_gi_radiance[slot] = float4(acc.xyz + add, acc.w);
}

// The compact GI sample stores already-shaded outgoing radiance at x_s. That
// quantity can only be reconnected when changing the direction back to x_v
// does not expose a sharp/directional secondary response. Reusing it across a
// glossy, transmissive, SSS, coat, fuzz, or cutout vertex would require
// storing the suffix directions and re-evaluating the full x_s BSDF.
//
// Keep a conservative roughness gate for the broad reflection case (the
// practical ReSTIR-GI shift) and route everything else through the ordinary
// path instead. This partitions path space: rejected paths remain vanilla;
// accepted paths alone are removed from path_radiance and resampled.
bool gi_secondary_reconnectable(OpenPBRSurface s) {
    static const float EPS_LOBE = 1e-4;
    static const float MIN_RECONNECT_ROUGHNESS = 0.5;

    if (s.geometry_opacity < 1.0 - EPS_LOBE
        || s.transmission_weight > EPS_LOBE
        || s.subsurface_weight > EPS_LOBE
        || s.fuzz_weight > EPS_LOBE
        || s.thin_film_weight > EPS_LOBE
        || abs(s.specular_anisotropy) > EPS_LOBE)
        return false;

    bool has_base_specular = s.specular_weight > EPS_LOBE
                          || s.base_metalness > EPS_LOBE;
    if (has_base_specular
        && s.specular_roughness < MIN_RECONNECT_ROUGHNESS)
        return false;
    if (s.coat_weight > EPS_LOBE
        && s.coat_roughness < MIN_RECONNECT_ROUGHNESS)
        return false;
    return true;
}
#endif

// Interior transport (§3.11). Returns true when the segment ended on a
// volume event (continuation already pushed / path finished this bounce).
bool medium_step(uint slot, uint nxt_parity, float3 ro, float3 rd,
                 inout float3 beta, inout uint media, float t_hit, inout PathSampler sp) {
    Material interior = materials[media_mat(media)];
    OpenPBRSurface s = openpbr_from_legacy(interior, interior.base_color.rgb,
                                           interior.metallic, interior.roughness,
                                           interior.emission.rgb);

    uint walk = media_walk(media);
    MediumParams mp = walk > 0u ? sss_medium_from_surface(s) : medium_from_surface(s);
    if (!mp.valid)
        return false;

    // channel strategy: locked hero channel if dispersion is active,
    // uniform pick otherwise (single-sample chromatic MIS weights below)
    uint hero = media_hero(media);
    uint channel;
    if (hero > 0u)
        channel = hero - 1u;
    else
        channel = min(uint(sample_1d(sp, SLOT_MEDIUM_CHANNEL) * 3.0), 2u);

    float t_free = medium_sample_distance(mp.mu_t, channel, sample_1d(sp, SLOT_MEDIUM_DIST));
    if (t_free >= t_hit)
        return false; // reached the surface; caller applies the surface weight

    // volume event: scatter, consume this bounce
    beta *= medium_weight_volume(mp.mu_t, mp.mu_s, t_free);

    if (walk > 0u) {
        if (walk >= SSS_MAX_WALK_DEPTH) {
            path_rng[slot] = sp.pcg;
            return true; // walk cap: kill (documented energy loss)
        }
        media = media_pack(media_mat(media), true, hero, walk + 1u);
    }

    float pdf_hg;
    float2 ph = sample_2d(sp, SLOT_MEDIUM_PHASE);
    float3 new_dir = hg_sample_dir(rd, mp.g, ph.x, ph.y, pdf_hg);

    path_origin[slot] = float4(ro + t_free * rd, 0);
    path_dir[slot] = float4(new_dir, 0);
    // volume vertices do no NEE (equiangular sampling is future work), so
    // the next emitter hit takes full weight: prev_pdf sentinel 0
    path_throughput[slot] = float4(beta, 0.0);
    path_media[slot] = media;
    path_rng[slot] = sp.pcg;
    queue_push_parity(nxt_parity, slot);
    return true;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    uint bounce = pt_push.bounce;
    uint parity = bounce & 1u;
    uint nxt_parity = 1u - parity;
    if (tid.x >= queue_headers[QUEUE_A + parity].count)
        return;
    uint slot = queue_read(parity, tid.x);

    float3 ro = path_origin[slot].xyz;
    float3 rd = path_dir[slot].xyz;
    float4 tp = path_throughput[slot];
    float3 beta = tp.xyz;
    float prev_pdf = tp.w;
    uint2 pixel = uint2(slot % cam.resolution.x, slot / cam.resolution.x);
    PathSampler sp = make_path_sampler(pixel, cam.sample_index, bounce, path_rng[slot],
                                       cam.sampler_mode);
    uint media = path_media[slot];

    float4 hit_raw = path_hit[slot];
    float t_hit = hit_raw.x;
    float2 bary = hit_raw.yz;
    uint tri_idx = asuint(hit_raw.w);
    bool missed = tri_idx == INVALID_INDEX;

    // Probe. shade sees the whole bounce — ray, hit, surface, lighting and
    // continuation — so it records the intersect fields too rather than making
    // intersect.slang carry a second copy of the guard.
    bool dbg = dbg_on(slot);
    if (dbg) {
        dbg_reached(bounce);
        debug_trace[0].bounces[bounce].ray_origin = ro;
        debug_trace[0].bounces[bounce].ray_dir = rd;
        debug_trace[0].bounces[bounce].hit_t = t_hit;
        debug_trace[0].bounces[bounce].tri_index = tri_idx;
        debug_trace[0].bounces[bounce].bary = bary;
        debug_trace[0].bounces[bounce].media = media;
        debug_trace[0].bounces[bounce].beta_in = beta;
        debug_trace[0].bounces[bounce].beta_out = beta;
        debug_trace[0].bounces[bounce].prev_pdf = prev_pdf;
        dbg_mark(bounce, DBG_STAGE_INTERSECT);
        debug_trace[0].header.queue_count[bounce] = queue_headers[QUEUE_A + parity].count;
    }

    // ReSTIR GI recording state (§Phase 5). gb.xyz = beta1 (the stashed b0
    // throughput), gb.w = b0 pdf; gi_active means this pixel's b0 chose a
    // reconnectable lobe, so bounce>=1 contributions split into direct (refold
    // beta1 -> path_radiance) vs L_o (-> path_gi_radiance).
    bool gi_active = false;
    float4 gb = float4(0, 0, 0, 0);
#ifdef PT_RESTIR
    bool gi_on = (pt_push.flags & PT_FLAG_RESTIR_GI) != 0u;
    // shade owns the primary-hit G-buffer only when ReSTIR DI (which normally
    // writes it between intersect0 and shade0) is not running.
    bool gi_writes_gbuffer = gi_on && (pt_push.flags & PT_FLAG_RESTIR_DI) == 0u;
    if (gi_on && bounce >= 1u) {
        gb = path_gi_beta1[slot];
        gi_active = gb.w > 0.0;
    }
    // Stash the primary hit + ray so the resolve pass can re-derive the full
    // OpenPBR surface (path_hit/origin/dir are overwritten after b0). Written
    // for misses too, so a now-miss pixel never resolves a stale hit.
    if (gi_on && bounce == 0u) {
        gi_prim_hit[slot] = hit_raw;
        gi_prim_dir[slot] = float4(rd, 0.0);
    }
#endif

    // --- 0. interior medium --------------------------------------------------
    if (media_inside(media)) {
        if (dbg)
            dbg_mark(bounce, DBG_STAGE_MEDIUM);
        if (medium_step(slot, nxt_parity, ro, rd, beta, media, missed ? INF : t_hit, sp)) {
            if (dbg)
                debug_trace[0].bounces[bounce].beta_out = beta;
            return; // volume event consumed the bounce
        }
        if (!missed) {
            Material interior = materials[media_mat(media)];
            OpenPBRSurface ms = openpbr_from_legacy(interior, interior.base_color.rgb,
                                                    interior.metallic, interior.roughness,
                                                    interior.emission.rgb);
            uint walk = media_walk(media);
            MediumParams mp = walk > 0u ? sss_medium_from_surface(ms) : medium_from_surface(ms);
            if (mp.valid)
                beta *= medium_weight_surface(mp.mu_t, t_hit);
        }
    }

    // --- 1. miss -> environment, path dies ------------------------------------
    if (missed) {
        if (bounce == 0u) {
            // denoiser AOVs for environment pixels: albedo 1, no normal
            aov_albedo[pixel] = float4(1, 1, 1, 0);
            aov_normal[pixel] = float4(0, 0, 0, 0);
#ifdef PT_RESTIR
            if (gi_writes_gbuffer) {
                uint restir_parity =
                    (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u;
                gbuffer_write_miss(pixel, restir_parity);
            }
#endif
        }
        // MIS against env NEE (sample_lights / bounce-0 ReSTIR candidates
        // compete for the same environment radiance) — mirrors step 3's
        // emitter-hit weighting. prev_pdf == 0 (camera/delta/volume
        // sentinel) keeps full weight.
        float mis_w = 1.0;
        float e_pdf = 0.0;
        if (prev_pdf > 0.0) {
            e_pdf = env_light_pdf(rd);
            if (e_pdf > 0.0)
                mis_w = power_heuristic(prev_pdf, e_pdf);
        }
        // furnace: env forced to 1 (see mega.slang) so a correct BSDF
        // integrates to exactly 1.0 and any energy error is a flat offset
        float3 env_r = dbg_furnace() ? float3(1, 1, 1) : skybox.SampleLevel(rd, 0).rgb;
        float3 env_c = mis_w * beta * env_r;
        if (dbg) {
            debug_trace[0].bounces[bounce].emitted = env_r;
            debug_trace[0].bounces[bounce].emit_mis_w = mis_w;
            debug_trace[0].bounces[bounce].emit_light_pdf = e_pdf;
            dbg_mark(bounce, DBG_STAGE_SHADE_MISS);
        }
#ifdef PT_RESTIR
        if (gi_active && bounce == 1u) {
            // env seen through the b0 BSDF = direct light at x_v (BSDF arm,
            // MIS-paired with b0 env-NEE / ReSTIR DI). Refold beta1, keep in
            // path_radiance. Keep beta1.w active so the GI stream counts this
            // escape as a zero-weight candidate; dropping it would condition
            // reuse on the b0 ray hitting a secondary surface and brighten GI.
            store_radiance(slot, gb.xyz * env_c);
        } else if (gi_active) {
            store_gi_radiance(slot, env_c); // b >= 2: part of L_o
        } else
#endif
            store_radiance(slot, env_c);
        path_rng[slot] = sp.pcg;
        return;
    }

    // --- 2. reconstruct the surface -------------------------------------------
    SurfaceGeom g;
    OpenPBRSurface s;
    reconstruct_surface(tri_idx, bary, ro, rd, t_hit, g, s);

    // dispersion (§3.11): lock a hero channel before the first dispersive
    // interaction so the refraction itself uses n(lambda_c); reflections off
    // the same material just carry the mask (unbiased, extra variance)
    uint hero = media_hero(media);
    if (s.transmission_dispersion_scale > 0.0 && s.transmission_weight > 0.0) {
        if (hero == 0u) {
            hero = 1u + min(uint(sample_1d(sp, SLOT_HERO) * 3.0), 2u);
            beta *= hero_mask(hero) * 3.0;
            media = media_pack(media_mat(media), media_inside(media), hero, media_walk(media));
        }
        s.specular_ior = dispersive_ior(s.specular_ior, s.transmission_dispersion_abbe,
                                        s.transmission_dispersion_scale, hero);
    }

    float3 wo = -rd;
    float3 ffnormal = dot(g.n, rd) <= 0.0 ? g.n : -g.n;

    if (dbg) {
        debug_trace[0].bounces[bounce].hit_pos = g.p;
        debug_trace[0].bounces[bounce].mat_id = triangles[tri_idx].material_idx;
        debug_trace[0].bounces[bounce].normal_shade = g.n;
        debug_trace[0].bounces[bounce].normal_ff = ffnormal;
        debug_trace[0].bounces[bounce].backface = g.backface ? 1u : 0u;
        // resolved OpenPBR params — the adapter output, not the raw legacy
        // Disney material buffer these were derived from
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

#ifdef PT_RESTIR
    // A primary surface can gather a safe GI sample even when this frame's
    // own b0 draw lands in the complementary (glossy/transmissive) domain.
    // Alpha passthrough and hero-dispersive surfaces are excluded because the
    // resolve pass cannot reconstruct their stochastic/spectral state.
    if (gi_on && bounce == 0u && hero == 0u
        && s.geometry_opacity >= 1.0 - 1e-4)
        gi_prim_dir[slot] = float4(rd, 1.0);

    // ReSTIR GI sample point: the b1 hit is x_s. Recorded before any absorb/RR
    // exit so an absorbed-at-b1 path still yields a valid zero-radiance sample.
    if (gi_active && bounce == 1u) {
        if (gi_secondary_reconnectable(s)) {
            // The reconnection Jacobian is geometric. A shading/normal-map
            // normal can point through the actual triangle and invalidate it.
            float3 gi_n = dot(g.ng, rd) <= 0.0 ? g.ng : -g.ng;
            path_gi_vertex[slot] = float4(g.p, asfloat(oct16_pack(gi_n)));
        } else {
            // This compact reservoir cannot shift the directional response at
            // x_s. Undo the b0 rebase before emitter/NEE/continuation work, so
            // the complete path contribution is byte-for-byte the vanilla
            // estimator. The GI pass sees one null candidate (beta1.w == 0)
            // and may still gather safe candidates from other pixels.
            beta *= gb.xyz;
            path_gi_beta1[slot] = float4(0, 0, 0, 0);
            gi_active = false;
        }
    }
#endif

    // --- 2.5 denoiser AOVs at b == 0 (M-D) — every primary hit lands here,
    // hit or ReSTIR, so OIDN aux inputs exist in all wavefront configurations
    if (bounce == 0u) {
        aov_albedo[pixel] = float4(s.base_color, float(triangles[tri_idx].material_idx));
        aov_normal[pixel] = float4(ffnormal, 0);
#ifdef PT_RESTIR
        // Own the primary-hit G-buffer when ReSTIR DI isn't running to write it
        // (the GI passes read gbuf_pos/gbuf_geom). Fields match restir_surface.
        if (gi_writes_gbuffer) {
            float rough = coat_roughen_base(s.specular_roughness, s.coat_roughness, s.coat_weight);
            uint restir_parity =
                (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u;
            gbuffer_write(pixel, restir_parity, g.p, t_hit, ffnormal, rough,
                          s.base_color, triangles[tri_idx].material_idx);
        }
#endif
    }

    // --- 2.7 SSS walk boundary (§3.12): a path inside the subsurface medium
    // sees only the dielectric interface — Fresnel exit vs TIR, bypassing the
    // surface mixture, emitter terms and NEE (walk vertices do no NEE, so the
    // continuation keeps the prev_pdf == 0 full-weight sentinel).
    if (media_inside(media) && media_walk(media) > 0u) {
        float3 wi_walk;
        float w_walk;
        bool exits = sss_boundary_sample(s, g, wo, sp, wi_walk, w_walk);
        beta *= w_walk;
        if (dbg) {
            dbg_mark(bounce, DBG_STAGE_SSS_WALK);
            debug_trace[0].bounces[bounce].beta_out = beta;
        }
        uint walk = media_walk(media);
        bool dead = all(beta <= 0.0)
                 || (!exits && walk >= SSS_MAX_WALK_DEPTH); // cap: kill (documented energy loss)
        if (!dead && bounce > 2u) {
            // same RR policy as surface continuations; bounds TIR ping-pong.
            // On a GI-active path beta is rebased, so weigh RR by the true
            // throughput (beta * beta1) to keep kill rates identical to vanilla.
            float3 rr_beta = beta;
#ifdef PT_RESTIR
            if (gi_active) rr_beta = beta * gb.xyz;
#endif
            float p = clamp(max(rr_beta.r, max(rr_beta.g, rr_beta.b)), 0.05, 0.95);
            if (sample_1d(sp, SLOT_RR) > p)
                dead = true;
            else
                beta /= p;
        }
        if (dead) {
            path_rng[slot] = sp.pcg;
            return;
        }
        media = exits ? media_pack(0u, false, hero, 0u)
                      : media_pack(media_mat(media), true, hero, walk + 1u);
        // ffnormal faces the interior here; exit crosses to the outside
        path_origin[slot] = float4(g.p + (exits ? -1.0 : 1.0) * ffnormal * EPS, 0);
        path_dir[slot] = float4(wi_walk, 0);
        path_throughput[slot] = float4(beta, 0.0);
        path_media[slot] = media;
        path_rng[slot] = sp.pcg;
        queue_push_parity(nxt_parity, slot);
        return;
    }

    // --- 3. emitter hit, MIS-weighted against NEE -----------------------------
    // furnace drops emitters so only the BSDF is under test (see mega.slang)
    float3 emitted = dbg_furnace() ? float3(0, 0, 0) : emitted_radiance(s, g, wo);
    if (any(emitted > 0.0)) {
        float mis_w = 1.0;
        float l_pdf = 0.0;
        if (prev_pdf > 0.0) {
            // ro is the previous vertex (EPS-offset), where NEE competed
            l_pdf = light_pdf_for_hit(tri_idx, t_hit, rd, ro);
            if (l_pdf > 0.0)
                mis_w = power_heuristic(prev_pdf, l_pdf);
        }
        float3 emit_c = mis_w * beta * emitted;
        if (dbg) {
            debug_trace[0].bounces[bounce].emitted = emitted;
            debug_trace[0].bounces[bounce].emit_mis_w = mis_w;
            // l_pdf > 0 on a triangle sample_lights would reject (zero textured
            // emission) is the MIS asymmetry between the sample and pdf sides
            debug_trace[0].bounces[bounce].emit_light_pdf = l_pdf;
        }
#ifdef PT_RESTIR
        if (gi_active && bounce == 1u)
            // emission at x_s is direct light at x_v (BSDF arm); refold beta1.
            // L_o excludes it, so the GI sample stays valid (the path scatters
            // onward). MIS unchanged: prev_pdf still carries the b0 pdf.
            store_radiance(slot, gb.xyz * emit_c);
        else if (gi_active)
            store_gi_radiance(slot, emit_c); // b >= 2: part of L_o
        else
#endif
            store_radiance(slot, emit_c);
    }

    // --- 4. direct lighting: ReSTIR reservoir at b == 0, NEE otherwise ---------
    bool restir_here = false;
#ifdef PT_RESTIR
    restir_here = bounce == 0u && (pt_push.flags & PT_FLAG_RESTIR_DI) != 0u;
    if (restir_here) {
        // final reservoir (post-spatial); full BSDF eval here, one final
        // shadow ray. Bounces >= 1 keep standard NEE below.
        Reservoir r = r_prev[slot];
        if (r.m <= 0.0) {
            restir_here = false; // no DI candidate domain: fall back to NEE below
        }
        float3 wi_r, contribution;
        float dist_r;
        if (restir_here && r.w > 0.0
            && light_ref_contribution(r.y, g.p, wi_r, dist_r, contribution)) {
            float bsdf_pdf;
            float3 f = bsdf_eval(s, g, wo, wi_r, bsdf_pdf);
            // The RIS weight corrects the reservoir-selected distribution, so
            // the original NEE PDF still defines a valid MIS partition of the
            // integrand against the bounce-1 BSDF arm.
            float mis_w = 1.0;
            uint kind = light_ref_kind(r.y);
            if (kind == LIGHT_REF_TRI) {
                EmissiveTri et = emissive_tris[light_ref_index(r.y)];
                float nee_pdf = light_pdf_for_hit(et.tri_index, dist_r, wi_r, g.p);
                mis_w = power_heuristic(nee_pdf, bsdf_pdf);
            } else if (kind == LIGHT_REF_ENV) {
                mis_w = power_heuristic(env_light_pdf(wi_r), bsdf_pdf);
            }
            float3 c = beta * f * contribution * r.w * mis_w;
            if (dbg) {
                debug_trace[0].bounces[bounce].nee_dir = wi_r;
                debug_trace[0].bounces[bounce].nee_dist = dist_r;
                debug_trace[0].bounces[bounce].nee_f = f;
                debug_trace[0].bounces[bounce].nee_bsdf_pdf = bsdf_pdf;
                debug_trace[0].bounces[bounce].nee_mis_w = mis_w;
                debug_trace[0].bounces[bounce].nee_light_ref = r.y.packed;
                debug_trace[0].bounces[bounce].nee_kind = kind;
                debug_trace[0].bounces[bounce].nee_contribution = c;
                dbg_mark(bounce, DBG_STAGE_NEE);
                dbg_mark(bounce, DBG_STAGE_RESTIR_DI);
            }
            if (any(c > 0.0)) {
                float side = dot(ffnormal, wi_r) >= 0.0 ? 1.0 : -1.0;
                ShadowRay sr;
                sr.origin = g.p + side * ffnormal * EPS;
                sr.t_max = dist_r - 2.0 * EPS;
                sr.dir = wi_r;
                sr.pixel = slot;
                sr.contribution = c;
                sr.gi_route = 0.0; // b0 direct lighting is never GI
                shadow_push(sr);
            }
        }
    }
#endif
    if (!restir_here && !dbg_furnace()) {
        LightSample ls;
        if (sample_lights(g.p, sp, ls) && ls.pdf > 0.0) {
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
                float3 contrib = beta * f * ls.radiance * mis_w / ls.pdf;
                ShadowRay sr;
                sr.origin = g.p + side * ffnormal * EPS;
                sr.t_max = ls.dist - 2.0 * EPS;
                sr.dir = ls.dir;
                sr.pixel = slot;
                sr.contribution = contrib;
                // GI-active b >= 1 NEE is direct light at x_s -> route to L_o.
                // (gi_active is only ever true for bounce >= 1.)
                sr.gi_route = gi_active ? 1.0 : 0.0;
                shadow_push(sr);
                if (dbg) {
                    debug_trace[0].bounces[bounce].nee_mis_w = mis_w;
                    debug_trace[0].bounces[bounce].nee_contribution = contrib;
                }
            }
        }
    }

    // --- 5. BSDF continuation ---------------------------------------------------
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
    if (bs.pdf <= 0.0 || all(bs.f <= 0.0)) {
        if (dbg)
            dbg_mark(bounce, DBG_STAGE_ABSORBED);
        path_rng[slot] = sp.pcg;
        return; // absorbed
    }
#ifdef PT_RESTIR
    if (gi_on && bounce == 0u) {
        // ReSTIR GI rebase: stash the full b0 throughput (beta may carry a
        // hero/dispersion mask) as beta1 and reset the carried throughput to 1,
        // so every bounce>=1 contribution accumulates in L_o's (x_s) measure.
        // Only a non-delta reflect lobe reconnects; a dispersive (hero-locked)
        // surface is excluded so resolve's non-dispersive eval can't mismatch.
        if (!bs.is_delta && bs.event == EVENT_REFLECT && hero == 0u) {
            path_gi_beta1[slot] = float4(beta * bs.f / bs.pdf, bs.pdf);
            beta = float3(1, 1, 1);
        } else {
            // not reconnectable: indirect stays in path_radiance (vanilla), so
            // resolve must skip this pixel even if reuse fills its reservoir.
            path_gi_beta1[slot] = float4(0, 0, 0, 0);
            beta *= bs.f / bs.pdf;
        }
    } else {
        beta *= bs.f / bs.pdf;
    }
#else
    beta *= bs.f / bs.pdf;
#endif

    // --- 6. Russian roulette after bounce 2 --------------------------------------
    if (bounce > 2u) {
        // Weigh RR by the true throughput (beta * beta1 when GI-rebased) so
        // kill rates match vanilla; still divide the rebased beta.
        float3 rr_beta = beta;
#ifdef PT_RESTIR
        if (gi_active) rr_beta = beta * gb.xyz;
#endif
        float p = clamp(max(rr_beta.r, max(rr_beta.g, rr_beta.b)), 0.05, 0.95);
        if (dbg)
            debug_trace[0].bounces[bounce].rr_p = p;
        if (sample_1d(sp, SLOT_RR) > p) {
            if (dbg)
                dbg_mark(bounce, DBG_STAGE_RR_KILL);
            path_rng[slot] = sp.pcg;
            return;
        }
        beta /= p;
    }

    if (dbg)
        debug_trace[0].bounces[bounce].beta_out = beta;

    // --- 7. continuation state + push to the next queue ---------------------------
    if (bs.event == EVENT_TRANSMIT_MEDIUM && !s.thin_walled) {
        if (g.backface) {
            // exiting: back to vacuum (keep the hero lock)
            media = media_pack(0, false, hero, 0);
        } else {
            Triangle tri = triangles[tri_idx];
            bool has_interior = s.transmission_depth > 0.0;
            media = has_interior ? media_pack(tri.material_idx, true, hero, 0)
                                 : media_pack(0, false, hero, 0);
        }
    } else if (bs.event == EVENT_TRANSMIT_SSS) {
        Triangle tri = triangles[tri_idx];
        media = media_pack(tri.material_idx, true, hero, 1); // walk starts
    }

    bool crosses = bs.event == EVENT_TRANSMIT_MEDIUM
                || bs.event == EVENT_TRANSMIT_SSS
                || bs.event == EVENT_PASSTHROUGH;
    float3 offset_dir = crosses ? -ffnormal : ffnormal;

    path_origin[slot] = float4(g.p + offset_dir * EPS, 0);
    path_dir[slot] = float4(bs.wi, 0);
    path_throughput[slot] = float4(beta, bs.is_delta ? 0.0 : bs.pdf);
    path_media[slot] = media;
    path_rng[slot] = sp.pcg;
    queue_push_parity(nxt_parity, slot);
}
