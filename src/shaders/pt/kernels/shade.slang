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
import sampling;
import lights;
import queues;
import surface;
import openpbr;
import medium;
import sss;

static const float EPS = 0.001;

void store_radiance(uint slot, float3 add) {
    float4 acc = path_radiance[slot];
    path_radiance[slot] = float4(acc.xyz + add, acc.w);
}

// Interior transport (§3.11). Returns true when the segment ended on a
// volume event (continuation already pushed / path finished this bounce).
bool medium_step(uint slot, uint nxt_parity, float3 ro, float3 rd,
                 inout float3 beta, inout uint media, float t_hit, inout uint rng_state) {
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
    uint channel = hero > 0u ? hero - 1u : min(uint(rand(rng_state) * 3.0), 2u);

    float t_free = medium_sample_distance(mp.mu_t, channel, rand(rng_state));
    if (t_free >= t_hit)
        return false; // reached the surface; caller applies the surface weight

    // volume event: scatter, consume this bounce
    beta *= medium_weight_volume(mp.mu_t, mp.mu_s, t_free);

    if (walk > 0u) {
        if (walk >= SSS_MAX_WALK_DEPTH) {
            path_rng[slot] = rng_state;
            return true; // walk cap: kill (documented energy loss)
        }
        media = media_pack(media_mat(media), true, hero, walk + 1u);
    }

    float pdf_hg;
    float3 new_dir = hg_sample_dir(rd, mp.g, rand(rng_state), rand(rng_state), pdf_hg);

    path_origin[slot] = float4(ro + t_free * rd, 0);
    path_dir[slot] = float4(new_dir, 0);
    // volume vertices do no NEE (equiangular sampling is future work), so
    // the next emitter hit takes full weight: prev_pdf sentinel 0
    path_throughput[slot] = float4(beta, 0.0);
    path_media[slot] = media;
    path_rng[slot] = rng_state;
    queue_push(QUEUE_A + nxt_parity,
               nxt_parity == 0u ? ray_queue_a : ray_queue_b, slot);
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
    uint rng_state = path_rng[slot];
    uint media = path_media[slot];

    float4 hit_raw = path_hit[slot];
    float t_hit = hit_raw.x;
    float2 bary = hit_raw.yz;
    uint tri_idx = asuint(hit_raw.w);
    bool missed = tri_idx == INVALID_INDEX;

    // --- 0. interior medium --------------------------------------------------
    if (media_inside(media)) {
        if (medium_step(slot, nxt_parity, ro, rd, beta, media, missed ? INF : t_hit, rng_state))
            return; // volume event consumed the bounce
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
        store_radiance(slot, beta * skybox.SampleLevel(rd, 0).rgb);
        path_rng[slot] = rng_state;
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
            hero = 1u + min(uint(rand(rng_state) * 3.0), 2u);
            beta *= hero_mask(hero) * 3.0;
            media = media_pack(media_mat(media), media_inside(media), hero, media_walk(media));
        }
        s.specular_ior = dispersive_ior(s.specular_ior, s.transmission_dispersion_abbe,
                                        s.transmission_dispersion_scale, hero);
    }

    float3 wo = -rd;
    float3 ffnormal = dot(g.n, rd) <= 0.0 ? g.n : -g.n;

    // --- 3. emitter hit, MIS-weighted against NEE -----------------------------
    float3 emitted = emitted_radiance(s, g, wo);
    if (any(emitted > 0.0)) {
        float mis_w = 1.0;
        if (prev_pdf > 0.0) {
            float l_pdf = light_pdf_for_hit(tri_idx, t_hit, rd);
            if (l_pdf > 0.0)
                mis_w = power_heuristic(prev_pdf, l_pdf);
        }
        store_radiance(slot, mis_w * beta * emitted);
    }

    // --- 4. NEE -> premultiplied shadow ray ------------------------------------
    LightSample ls;
    if (sample_lights(g.p, rng_state, ls) && ls.pdf > 0.0) {
        float bsdf_pdf;
        float3 f = bsdf_eval(s, g, wo, ls.dir, bsdf_pdf);
        if (any(f > 0.0)) {
            float mis_w = ls.is_delta ? 1.0 : power_heuristic(ls.pdf, bsdf_pdf);
            float side = dot(ffnormal, ls.dir) >= 0.0 ? 1.0 : -1.0;
            ShadowRay sr;
            sr.origin = g.p + side * ffnormal * EPS;
            sr.t_max = ls.dist - 2.0 * EPS;
            sr.dir = ls.dir;
            sr.pixel = slot;
            sr.contribution = beta * f * ls.radiance * mis_w / ls.pdf;
            sr._pad = 0.0;
            shadow_push(sr);
        }
    }

    // --- 5. BSDF continuation ---------------------------------------------------
    BsdfSample bs = bsdf_sample(s, g, wo, rng_state);
    if (bs.pdf <= 0.0 || all(bs.f <= 0.0)) {
        path_rng[slot] = rng_state;
        return; // absorbed
    }
    beta *= bs.f / bs.pdf;

    // --- 6. Russian roulette after bounce 2 --------------------------------------
    if (bounce > 2u) {
        float p = clamp(max(beta.r, max(beta.g, beta.b)), 0.05, 0.95);
        if (rand(rng_state) > p) {
            path_rng[slot] = rng_state;
            return;
        }
        beta /= p;
    }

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
    path_rng[slot] = rng_state;
    queue_push(QUEUE_A + nxt_parity,
               nxt_parity == 0u ? ray_queue_a : ray_queue_b, slot);

    // --- 8. AOVs at b == 0 (M-D) — G-buffer bindings 10–12 land with ReSTIR ----
}
