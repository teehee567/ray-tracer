# Wavefront Path Tracer Rewrite (Slang) → OpenPBR BSDF → ReSTIR DI

## Context

The current path tracer is a single GLSL compute megakernel ([main.comp](src/shaders/main.comp): one thread/pixel, 24-bounce loop, software BVH2, Disney BSDF port, NEE+MIS, rgba8 accumulator). The goal is a **complete shader-side rewrite** as a **wavefront path tracer**, with a from-scratch, **nearly feature-complete OpenPBR Surface** material implementation, then **ReSTIR DI**, with ReSTIR GI sketched for later.

**Decisions made with user:** rewrite in **Slang** (slangc → SPIR-V; only compile scripts change); **keep the software BVH2** and scene buffer layouts; **BSDF = own OpenPBR Surface implementation** (spec: https://academysoftwarefoundation.github.io/OpenPBR/, v1.1) — nearly feature complete, replacing the Disney port; ReSTIR **DI concrete, GI roadmap-level**. Rust host code is out of scope — it appears only as marked *Host touchpoints*.

**Parity references (verified in source):** tonemap constants and firefly clamp 5.0 in [main.comp:215-260](src/shaders/main.comp#L215-L260), MIS `bsdfPdf` carry [main.comp:132-197](src/shaders/main.comp#L132-L197), RR after bounce 2 clamp [0.05,0.95], light CDF/pdf math in [disney.comp](src/shaders/imports/disney.comp), BVH2 traversal + shadow-ray `spec_trans > 0.5` passthrough in [intersects.comp](src/shaders/imports/intersects.comp). `imports/common.glsl` and `imports/buffera.glsl` are dead code — ignore.

---

## Phase 0 — Toolchain (Milestone M0)

New shader tree at `src/shaders/pt/`; old GLSL keeps building and rendering until parity signoff (M-C).

- One `.slang` file per kernel entry point → one `.spv` each. Shared code via `import` modules.
- Add slangc lines to [compile_shaders.bat](src/shaders/compile_shaders.bat) / `.sh`:
  ```
  %VULKAN_SDK%\Bin\slangc.exe src\shaders\pt\kernels\<k>.slang -target spirv -profile spirv_1_5 -O2 \
      -matrix-layout-column-major -I src\shaders\pt -entry main -stage compute -o out\pt_<k>.spv
  ```
  - **`-matrix-layout-column-major` is mandatory** — glam is column-major; Slang defaults row-major; without it `camera.rotation` silently transposes. M0 validates visually.
  - Do **not** force scalar layout — struct strategy below makes layout rules moot.
  - Print `slangc -v`, allow `SLANGC` env override (SDK-bundled slangc needs SDK ≥ 1.3.296).
- **M0 deliverable:** trivial Slang kernel renders a gradient through the existing pipeline path; reflection-JSON offsets diffed against the layout tables below.

**Host touchpoints:** compile script lines; [shader_reload.rs](src/app/shader_reload.rs) watch `"slang"` + reload all `pt_*.spv`; **accumulator rgba8 → rgba32f** (binding 4) before M-A (rgba8 poisons every comparison; already a Feature_log TODO).

## Phase 1 — Module architecture

```
src/shaders/pt/
├── modules/
│   ├── layouts.slang       # byte-exact scene structs + offset tables (below)
│   ├── bindings.slang      # set 0 scene, set 1 wavefront+LUTs, set 2 ReSTIR
│   ├── rng.slang           # pcg_hash seeding + per-path pcg32 stream
│   ├── sampling.slang      # ONB, cosine hemisphere, concentric disc, uniform triangle, PowerHeuristic
│   ├── camera.slang        # thin-lens ray gen + inverse mapping (ReSTIR reprojection)
│   ├── bvh.slang           # trace_closest()/trace_occluded() over BvhNode[] (port of intersects.comp)
│   ├── surface.slang       # barycentric N/UV/TBN interpolation, texture staging, material fetch → SurfaceGeom
│   ├── lights.slang        # power-CDF binary search, point + emissive-tri sampling, light_pdf() for MIS
│   ├── queues.slang        # QueueHeader, ShadowRay, queue_push w/ indirect-arg maintenance
│   ├── gbuffer.slang       # octahedral normal encode/decode, G-buffer pack/unpack
│   ├── tonemap.slang       # filmic curve + firefly clamp (exact main.comp constants)
│   ├── reservoir.slang     # (ReSTIR) Reservoir, update(), merge(), target function p_hat
│   └── bsdf/               # OpenPBR — see Phase 3
│       ├── openpbr.slang       # parameter struct, legacy adapter, lobe weights, sample/eval/pdf assembly
│       ├── ggx.slang           # anisotropic GGX: D, Λ, G1/G2, VNDF sampling, reflect/refract Jacobians
│       ├── fresnel.slang       # exact dielectric F, specular_weight IOR remap, F82-tint conductor, F_avg fits
│       ├── diffuse_eon.slang   # Fujii Oren-Nayar + EON energy compensation
│       ├── fuzz_ltc.slang      # sheen via LTC (vendored fit table), E_fuzz albedo
│       ├── coat.slang          # coat attenuation, absorption, darkening, base roughening
│       ├── thin_film.slang     # Belcour–Barla iridescent Fresnel
│       ├── medium.slang        # Beer–Lambert, HG phase, chromatic channel selection, dispersion (Cauchy)
│       ├── sss.slang           # van de Hulst albedo inversion, random-walk helpers
│       └── albedo_luts.slang   # LUT sampling helpers (E_ggx, dielectric albedo, fuzz table)
└── kernels/
    ├── mega.slang            # M-A only: megakernel on the modules; kept as debug reference
    ├── raygen.slang          # [numthreads(8,8,1)]
    ├── intersect.slang       # [numthreads(128,1,1)]
    ├── shade.slang           # [numthreads(128,1,1)]
    ├── shadow.slang          # [numthreads(128,1,1)]
    ├── accumulate.slang      # [numthreads(8,8,1)]
    ├── lut_bake.slang        # one-shot: bake E_ggx / dielectric albedo LUTs
    ├── restir_di_temporal.slang
    └── restir_di_spatial.slang
```

Use modules/namespaces/member functions; **skip `interface`/generics for v1**. Keep the `SurfaceGeom`/`BsdfSample` API clean so intersect and BSDF stay independently swappable.

### Byte-layout contract (`layouts.slang`) — top correctness risk

Verified against [global.comp](src/shaders/imports/global.comp) std430 + Rust `AVec3` (16-B aligned, [aligned.rs](src/types/aligned.rs)). Strategy: declare structs **identical under std430/scalar/structured-buffer rules** — explicit padding, `float4` instead of 16-B-strided `vec3` arrays.

```slang
struct BvhNode {            // 32 B — amt!=0 ⇒ leaf(idx=first tri, amt=count); amt==0 ⇒ children idx, idx+1
    float3 bmin; uint idx;
    float3 bmax; uint amt; };

struct LegacyMaterial {     // 96 B — current buffer; consumed via the OpenPBR adapter until host ships v2
    float4 base_color;      // 0   (.w = AVec3 pad garbage — never read into logic)
    float4 emission;        // 16
    float metallic, roughness, subsurface, anisotropic, specular_tint,   // 32..
          sheen, sheen_tint, clearcoat, clearcoat_roughness, spec_trans, ior; // ..76
    uint shaded_smooth;     // 76  (GLSL bool = 4-B uint; compare != 0)
    uint base_color_tex, metallic_roughness_tex, normal_tex, emission_tex; }; // 80..96; 0xFFFFFFFF = none

struct Triangle {           // 144 B (vec3[3] has 16-B stride in std430)
    uint material_idx;      // 0
    uint is_sphere;         // 4  (vestigial — keep ignoring)
    uint2 _pad0;            // 8
    float4 vertices[3];     // 16..64   (.xyz)
    float4 normals[3];      // 64..112  (.xyz)
    float2 uvs[3];          // 112..136
    float2 _pad1; };        // 144 total

struct Light      { float4 position; float4 emission; int light_type; int3 _pad; }; // 48 B
struct EmissiveTri{ uint tri_index; uint mesh_index; float area; float power; };    // 16 B

struct CameraData {         // matches existing UBO (main.comp:41)
    uint2 resolution; float2 uv;
    float focal_len, focus_distance, aperture_radius; uint frame;
    float4 origin; float4x4 rotation;
    // ReSTIR appends (backward-compatible tail): float4 prev_origin; float4x4 prev_rotation;
    // uint flags; uint debug_view; uint2 _pad;
};
```

The new `OpenPBRMaterial` buffer layout is defined in §3.1 (host touchpoint, milestone-gated; the legacy adapter unblocks everything until then).

Note: Slang has no `.length()` on buffers — use `GetDimensions()` for `numOfLights`.

### Descriptor plan (`bindings.slang`)

**Set 0 — scene** (host changes: binding 4 format; binding 2 contents swap at B-track milestone):
0 `ConstantBuffer<CameraData>` · 1 `StructuredBuffer<BvhNode>` · 2 materials — `LegacyMaterial` now, `OpenPBRMaterial` after host migration · 3 `StructuredBuffer<Triangle>` · 4 `[format("rgba32f")] RWTexture2D` accumulator · 5 `[format("rgba8")] RWTexture2D` framebuffer (declare format explicitly; must match host VkFormat) · 6 `Sampler2D textures[]` (NonUniformResourceIndex) · 7 `SamplerCube skybox` · 8 `StructuredBuffer<Light>` · 9 `StructuredBuffer<EmissiveTri>` · 10 `StructuredBuffer<float>` power CDF.

**Set 1 — wavefront working set + engine-owned LUTs (all new; host creates, buffers realloc on resize):**

| binding | resource | B/px |
|---|---|---|
| 0–3 | path SoA: `float4` origin / dir / **throughput (.w = prev-bounce BSDF pdf — MIS carrier)** / radiance | 64 |
| 4 | `uint path_rng` | 4 |
| 5 | `float4 path_hit` = (t, bary_u, bary_v, asfloat(tri_idx)); 0xFFFFFFFF ⇒ miss | 16 |
| 6–7 | ray queues A/B: `uint` path indices (ping-pong) | 8 |
| 8 | `ShadowRay` queue | 48 |
| 9 | `QueueHeader headers[3]` (A, B, shadow) — **doubles as vkCmdDispatchIndirect args**: usage `INDIRECT | STORAGE | TRANSFER_DST` | — |
| 10–12 | (M-D) G-buffer/AOVs: `gbuf_pos` rgba32f, `gbuf_geom[2]` ping-pong (oct-normal.xy, depth, roughness), `aov_albedo` rgba16f (+mat id) | 56 |
| 13 | `uint path_media` — medium/walk state: interior material idx : 20 ‖ inside : 1 ‖ hero channel : 2 ‖ SSS-walk depth : 6 (B3/B4) | 4 |
| 14 | LUT `E_ggx` 32×32 rg16f (baked by `lut_bake`) | — |
| 15 | LUT dielectric albedo 32×32×16 rg16f 3D (baked) | — |
| 16 | LUT fuzz LTC 32×32 rgba16f (uploaded constant data, §3.9) | — |

**Set 2 — ReSTIR DI:** `RWStructuredBuffer<Reservoir>` ×2 (fixed roles, Phase 4).

Footprint: ~350 MB at 1080p / ~620 MB at 1440p (wavefront+G-buffer; LUTs negligible), ~1.0 GB with reservoirs at 1440p. Queue sizes are exact (≤1 continuation + ≤1 shadow ray per pixel per bounce) ⇒ **no overflow handling**.

# Phase 2 — Wavefront core: complete implementation guide (M-B, M-C)

This is the load-bearing rewrite. The current design is one megakernel dispatch ([main.comp](src/shaders/main.comp): `cmd_dispatch(groups_x, groups_y, 1)` at [mod.rs:353](src/vulkan/path_tracer/mod.rs#L353)) where every thread runs the entire 24-bounce loop in registers. The wavefront design splits that loop across bounces and across kernels, so at each stage the GPU runs a *coherent, compacted* set of threads. Everything below is the shader-side contract; host work is collected in §2.9.

## 2.1 Design invariants (read first — everything downstream depends on these)

1. **One path per pixel; slot index == pixel index, forever.** Path state buffers are sized to `pixel_count = W·H` and a path never moves slots. This is the single most important decision: it means the accumulate kernel reads `radiance[pixel]` directly, and no kernel ever needs a scatter/gather to reunite a path with its pixel. (Multi-sample-per-pixel is achieved by running more *frames*, exactly as today via progressive accumulation — not by more slots.)
2. **Queues carry `uint` path indices, not payloads.** A queue is just a compacted list of "which slots are still alive and need work this bounce." Dead paths (missed, absorbed, russian-rouletted) simply don't get pushed to the next queue, so the next dispatch is smaller. This *is* the compaction — there is no separate compaction pass.
3. **At most one continuation ray and one shadow ray per path per bounce.** This is an invariant, not a hope: it makes every queue's maximum size exactly `pixel_count`, so **queues can never overflow** and need no capacity checks. It also means each pixel's `radiance` accumulator has **at most one writer per stage**, so radiance accumulation needs **no atomics**.
4. **Host-driven bounce loop, fixed length, indirect dispatch.** The host records a fixed `MAX_BOUNCES` iterations into the command buffer once; each iteration's dispatch size comes from a GPU-written counter via `vkCmdDispatchIndirect`. Chosen over persistent-threads/megakernel-on-GPU because it is portable, trivially inspectable in RenderDoc (you can see each stage's dispatch and buffer contents), and keeps the intersect stage swappable (HW ray query later replaces one kernel, nothing else).

## 2.2 Path state — SoA buffers (set 1, bindings 0–5, 13)

Structure-of-arrays, not array-of-structs: each kernel touches only the fields it needs, so memory traffic stays coherent (the intersect kernel streams origin+dir; the accumulate kernel streams only radiance). All indexed by `slot == pixel == y*W + x`.

| binding | buffer | type | field semantics |
|---|---|---|---|
| 0 | `path_origin`   | `RWStructuredBuffer<float4>` | `.xyz` = current ray origin; `.w` unused (pad to 16 B / keeps vec4 alignment) |
| 1 | `path_dir`      | `RWStructuredBuffer<float4>` | `.xyz` = current ray direction (normalized); `.w` unused |
| 2 | `path_throughput` | `RWStructuredBuffer<float4>` | `.xyz` = path throughput (β); **`.w` = solid-angle pdf of the BSDF sample that generated THIS ray** — the MIS carrier (§2.6). `.w = 0` is the sentinel "primary/delta ray, no competing NEE estimator" |
| 3 | `path_radiance` | `RWStructuredBuffer<float4>` | `.xyz` = accumulated radiance L for this pixel this frame; `.w` unused |
| 4 | `path_rng`      | `RWStructuredBuffer<uint>`   | per-path PCG state (§2.7) |
| 5 | `path_hit`      | `RWStructuredBuffer<float4>` | intersect→shade handoff: `(t, bary_u, bary_v, asfloat(tri_index))`; `tri_index == 0xFFFFFFFF` ⇒ miss. See §2.5 |
| 13 | `path_media`   | `RWStructuredBuffer<uint>`   | interior-medium state, bit-packed: `mat_idx:20 ‖ inside:1 ‖ hero_channel:2 ‖ walk_depth:6 ‖ _:3`. `0` == in vacuum (Phase 3 media/SSS; zero-init at raygen, ignored until B3) |

Why `float4` and not `float3`: std430 pads `float3` to 16 B anyway, and packing the MIS pdf into `throughput.w` and the miss-flag into `path_hit.w` costs zero extra memory. Total per-path state: 64 B (origin/dir/throughput/radiance) + 4 (rng) + 16 (hit) + 4 (media) = **88 B/pixel** — 182 MB @ 1080p, 325 MB @ 1440p.

## 2.3 Queue mechanics (`queues.slang`)

```slang
struct QueueHeader {          // 16 B — first 12 B are a valid VkDispatchIndirectCommand
    uint groups_x;            // = ceil(count / GROUP); consumed directly by vkCmdDispatchIndirect
    uint groups_y;            // always 1
    uint groups_z;            // always 1
    uint count;               // number of valid entries; the real source of truth
};
static const uint GROUP = 128;

// Append one entry; keep groups_x = ceil(count/GROUP) so the header IS the indirect arg.
// Returns the slot the caller should write its payload into.
uint queue_push(uint qhdr, RWStructuredBuffer<uint> queue, uint payload) {
    uint idx;
    InterlockedAdd(headers[qhdr].count, 1u, idx);      // idx = old count
    queue[idx] = payload;
    if ((idx % GROUP) == 0u)                            // crossing a group boundary → one more workgroup
        InterlockedAdd(headers[qhdr].groups_x, 1u);
    return idx;
}
```

`idx % GROUP == 0` fires at idx = 0,128,256,… i.e. exactly `ceil(count/GROUP)` times, so `groups_x` tracks the ceiling with no separate "finalize" kernel. Every queue-consuming kernel begins:

```slang
[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= headers[QUEUE_ID].count) return;      // last workgroup is partially full
    uint slot = ray_queue[tid.x];                       // slot == pixel
    ...
}
```

**GROUP = 128, not 64:** Vulkan guarantees only 65 535 workgroups per dispatch dimension. At 4K (8.29 M pixels) a 64-wide group needs 129 600 groups (over the limit); 128-wide needs 64 800 (under). 128 also matches typical GPU wave×N occupancy.

**Ping-pong, not in-place compaction:** the shade kernel consumes queue `cur` and produces into queue `nxt` *in the same dispatch*, so in-place is impossible. Two `uint` queues (bindings 6,7) alternate by bounce parity; 8 B/pixel.

**Shadow queue** (binding 8):
```slang
struct ShadowRay {            // 48 B
    float3 origin;  float t_max;
    float3 dir;     uint pixel;          // pixel to credit on visibility
    float3 contribution;  float _pad;    // FULLY premultiplied: β · f · Le · misWeight / pdf_light
};
```
Contribution is premultiplied at push time so the shadow kernel does zero shading — it only tests occlusion and does `radiance[pixel] += contribution` on a clear path.

## 2.4 Per-frame dispatch graph

```
FRAME (host-recorded command buffer):
  ── setup ────────────────────────────────────────────────────────────────
  fill headers[A] = (ceil(N/128), 1, 1, N)      // queue A pre-seeded full: raygen writes identity, no atomics
  fill headers[B] = (0,1,1,0);  headers[S] = (0,1,1,0)
  dispatch  raygen        (ceil(W/8), ceil(H/8), 1)     // full grid, 8×8
  barrier   SHADER_WRITE → SHADER_READ                   // path state ready
  ── bounce loop, unrolled MAX_BOUNCES times in the cmd buffer ─────────────
  for b in 0 .. MAX_BOUNCES-1:
      cur = queue[b & 1]      nxt = queue[(b+1) & 1]
      fill headers[nxt] = (0,1,1,0)                      // reset producer queue
      fill headers[S]   = (0,1,1,0)                      // reset shadow queue
      barrier  TRANSFER_WRITE → INDIRECT_READ|SHADER_READ   // fills visible to indirect args + kernels

      dispatchIndirect  intersect   headers[cur]         // reads path_origin/dir[slot] → path_hit[slot]
      barrier  SHADER_WRITE → SHADER_READ                // hits visible to shade

      dispatchIndirect  shade       headers[cur]         // §2.6; pushes → nxt (continuations) + S (shadow rays)
      barrier  SHADER_WRITE → INDIRECT_READ|SHADER_READ  // nxt/S counts + payloads visible

      dispatchIndirect  shadow      headers[S]           // §2.8; radiance[pixel] += contribution
      barrier  SHADER_WRITE → SHADER_READ                // radiance visible to next bounce's shade / accumulate
  ── resolve ──────────────────────────────────────────────────────────────
  barrier
  dispatch  accumulate    (ceil(W/8), ceil(H/8), 1)     // §2.8; running average + tonemap
```

**Dispatch count:** `3·MAX_BOUNCES + 2` per frame. Late bounces where every path has died dispatch `(0,1,1)` = zero workgroups (legal, ~free). The whole thing is recorded once (bounce count is a compile-time host constant) and re-submitted each frame; only the indirect args differ frame-to-frame.

## 2.5 Intersect kernel (`kernels/intersect.slang`, `modules/bvh.slang`)

Direct port of `hit_meshes` ([intersects.comp:124](src/shaders/imports/intersects.comp#L124)) — same BVH2, same explicit stack, same front-to-back ordered traversal with `dist_aabb` culling against the current best hit. Two entry points share the traversal:

```slang
struct Hit { float t; float2 bary; uint tri; };        // compact; NOT the fat HitRecord of today

Hit trace_closest(float3 ro, float3 rd) {
    Hit best; best.t = INF; best.tri = 0xFFFFFFFF;
    uint stack[MAX_BVH_DEPTH+1]; uint sp = 0; stack[sp++] = 0;
    while (sp > 0) {
        BvhNode node = bvh[stack[--sp]];
        if (node.amt != 0) {                            // leaf
            for (uint i = 0; i < node.amt; i++) {
                uint tri = node.idx + i;
                // Möller–Trumbore (port hit_triangle math, but return only t + barycentrics)
                float t; float2 uv; if (intersect_tri(triangles[tri], ro, rd, t, uv) && t < best.t)
                    { best.t = t; best.bary = uv; best.tri = tri; }
            }
        } else {                                        // interior: push children near→far, cull by best.t
            uint l = node.idx, r = node.idx + 1;
            float dl = dist_aabb(ro, rd, bvh[l]);
            float dr = dist_aabb(ro, rd, bvh[r]);
            if (dl < dr) { if (dr < best.t) stack[sp++]=r; if (dl < best.t) stack[sp++]=l; }
            else         { if (dl < best.t) stack[sp++]=l; if (dr < best.t) stack[sp++]=r; }
        }
    }
    return best;
}
bool trace_occluded(float3 ro, float3 rd, float t_max);  // same walk, early-out on ANY hit with t < t_max
```

Kernel body: `slot = ray_queue[tid]; Hit h = trace_closest(path_origin[slot].xyz, path_dir[slot].xyz); path_hit[slot] = float4(h.t, h.bary, asfloat(h.tri));`

**Design notes vs the old traversal:**
- The old `hit_triangle` returned a fat `HitRecord` (normal, tangent, uv, material, triangle-by-value). The wavefront intersect writes **only `(t, bary, tri)`** — 16 B. All surface attributes (normal interpolation, TBN, material fetch, texturing) move to the *shade* kernel, computed from `tri` + `bary`. This is the whole point: intersect stays a tiny coherent kernel that only touches BVH + vertex data.
- Keep `MAX_BVH_DEPTH = 64` stack. Slang: declare `uint stack[65]` as a function-local array (lives in registers/local memory just like the GLSL version).
- The `shaded_smooth` normal-interpolation choice is deferred to shade (it needs the material anyway).
- **Shadow-ray `spec_trans > 0.5` passthrough** ([intersects.comp:152](src/shaders/imports/intersects.comp#L152)): fold into `trace_occluded` — skip a triangle as an occluder if its material's `spec_trans > 0.5` (parity for the current fake-glass shadows). Retires when Phase 3 opacity/media land (§3.13).

## 2.6 Shade kernel (`kernels/shade.slang`) — the core, in order

Per popped path `slot`, this reconstructs the surface, does emitter MIS + NEE + BSDF continuation, and threads the MIS pdf forward. This is the exact logic of the current `ray_color` loop body ([main.comp:134-210](src/shaders/main.comp#L134-L210)), unrolled across kernel invocations.

```
slot = ray_queue[tid];
ro = path_origin[slot].xyz;  rd = path_dir[slot].xyz;
β  = path_throughput[slot].xyz;  prev_pdf = path_throughput[slot].w;
rng = path_rng[slot];  hit = path_hit[slot];

# --- 0. interior medium (Phase 3 / B3+; no-op while path_media==0) -------------
if (path_media[slot] inside):  handle volume event vs hit.t  (§3.11)   # may terminate the segment here

# --- 1. miss → environment, path dies -----------------------------------------
if (hit.tri == 0xFFFFFFFF):
    radiance[slot].xyz += β * skybox(rd);        # background_color(), main.comp:82
    # do NOT push to nxt → path dies (compaction)
    path_rng[slot] = rng;  return;

# --- 2. reconstruct surface (was intersect's job in the megakernel) -----------
tri  = triangles[hit.tri];  mat = materials[tri.material_idx];
pos  = ro + hit.t * rd;
Ns   = mat.shaded_smooth ? bary_interp(tri.normals, hit.bary) : face_normal(tri);
uv   = bary_interp(tri.uvs, hit.bary);
build SurfaceGeom g (TBN from uvs/edges, backface = dot(face_normal, rd) > 0);
stage textures via SampleLevel(0)  →  OpenPBRSurface s   (§3.1, §3.3)
ffnormal = dot(Ns, rd) <= 0 ? Ns : -Ns;

# --- 3. emitter hit, MIS-weighted against NEE (main.comp:170-178) --------------
if (any(s.emission > 0)):
    w = (prev_pdf == 0) ? 1.0                    # primary/delta ray: no competing NEE estimator
                        : PowerHeuristic(prev_pdf, light_pdf_for_hit(tri, pos, rd));   # §lights
    radiance[slot].xyz += w * β * L_emit(s, wo);   # L_emit coat/fuzz-attenuated, §3.13-E

# --- 4. NEE → shadow ray (main.comp:186; DirectLight) --------------------------
(Lref, wi_L, dist_L, pdf_L, is_delta) = sample_one_light(pos, rng);   # bucket pick + CDF, §lights
f = bsdf_eval(s, g, wo, wi_L, out pdf_bsdf);
if (pdf_L > 0 && any(f > 0)):
    w = is_delta ? 1.0 : PowerHeuristic(pdf_L, pdf_bsdf);
    contribution = β * f * Lref * w / pdf_L;       # FULLY premultiplied
    push ShadowRay{ origin: pos + ffnormal*EPS, dir: wi_L, t_max: dist_L - 2*EPS,
                    pixel: slot, contribution } → shadow queue     # (ReSTIR replaces this at b==0)

# --- 5. BSDF continuation (main.comp:188-209) ---------------------------------
bs = bsdf_sample(s, g, wo, rng);                   # §3.13
if (bs.pdf <= 0 || all(bs.f == 0)):  path_rng[slot]=rng; return;   # dies
β *= bs.f / bs.pdf;

# --- 6. Russian roulette (main.comp:201-207), only after bounce 2 -------------
if (b > 2):
    p = clamp(max3(β), 0.05, 0.95);
    if (rand(rng) > p):  path_rng[slot]=rng; return;   # dies
    β /= p;

# --- 7. write continuation state + push to next queue -------------------------
offset_dir = (bs.event == TRANSMIT) ? -ffnormal : ffnormal;
path_origin[slot]     = float4(pos + offset_dir * EPS, 0);
path_dir[slot]        = float4(bs.wi, 0);
path_throughput[slot] = float4(β, bs.pdf);         # .w carries pdf → next bounce's step-3 MIS
update path_media[slot] on TRANSMIT events (§3.11);
path_rng[slot] = rng;
queue_push(nxt, ray_queue_nxt, slot);              # path survives → coherent next bounce

# --- 8. AOVs at b==0 (M-D) ----------------------------------------------------
if (b == 0): write albedo/normal/depth/roughness/matid to G-buffer (§3.15)
```

**The MIS bookkeeping, made explicit** — this is the one genuinely subtle part of splitting a megakernel. In the megakernel, `bsdfPdf` is a local carried across loop iterations ([main.comp:132,197](src/shaders/main.comp#L132)). In the wavefront tracer it must *survive across kernel dispatches*, so it lives in `path_throughput[slot].w`: shade step 5 writes `bs.pdf` there; the *next* bounce's shade step 3 reads it as `prev_pdf` to weight an emitter hit. `prev_pdf == 0` is the sentinel meaning "the ray that arrived here came from the camera or a delta/specular bounce, so there was no NEE estimator competing for this emitter" → weight 1. This exactly reproduces the megakernel's `bounce > 0` guard.

**`b` (bounce index) source:** it's a compile-time constant per unrolled iteration, so either specialize the shade kernel per bounce (Slang specialization constant / push constant) or — simpler — pass `b` via a small push constant on the shade dispatch. Needed for the RR gate (step 6), the ReSTIR-at-b==0 branch, and AOV writes.

## 2.7 RNG (`rng.slang`)

Per-path PCG state in `path_rng[slot]`, seeded decorrelated at raygen:
```slang
uint seed = pcg_hash( pcg_hash(slot) ^ pcg_hash(frame * 0x9E3779B9u) );
```
This kills the current weak seed `x + res.x*y + frame*x*y` ([main.comp:251](src/shaders/main.comp#L251)) whose frame term vanishes on row/column 0 and correlates along hyperbolas. The stream is threaded by value (`inout uint rng`) through sampling and written back once at kernel exit — **never** leave a `return` path without persisting `path_rng[slot] = rng`, or the surviving path reuses stale numbers next bounce. Draw helper `float rand(inout uint s)` = the existing `pgc_random` ([random.comp:6](src/shaders/imports/random.comp#L6)). Blue-noise/Sobol is deliberately future work.

## 2.8 Raygen, shadow, accumulate kernels

**`kernels/raygen.slang`** `[numthreads(8,8,1)]`, full grid. Port `generate_ray` ([generate_ray.comp](src/shaders/imports/generate_ray.comp)) into `camera.slang` verbatim — thin-lens: `focus_plane_uv = camera.uv * (focus_distance/focal_len)`, `pixel_delta = focus_plane_uv/resolution * (1,-1)` (Vulkan Y-down), viewport origin at top-left of focus plane, AA jitter, `aperture_offset = disc(rng) * aperture_radius`, `dir = mat3(rotation) * normalize(pixel - aperture_offset)`, `origin = mat3(rotation)*aperture_offset + camera.origin`. Then:
```
slot = y*W + x;
path_origin[slot]=float4(ro,0); path_dir[slot]=float4(rd,0);
path_throughput[slot]=float4(1,1,1, 0);     # β=1, prev_pdf=0 (camera-ray MIS sentinel)
path_radiance[slot]=float4(0,0,0,0); path_media[slot]=0;
path_rng[slot]=seed;
ray_queue_a[slot]=slot;                       # identity fill → NO atomics at raygen
```
Queue A's header is pre-set by the host to `(ceil(N/128),1,1,N)`, so bounce-0 intersect dispatches indirect over it with no push contention. (Alternative — atomic `queue_push` per pixel — works but wastes N atomics; identity fill is strictly better because bounce 0 has no dead paths to compact.)

**`kernels/shadow.slang`** `[numthreads(128,1,1)]`, over the shadow queue. Pure occlusion:
```
if (tid >= headers[S].count) return;
ShadowRay r = shadow_queue[tid];
if (!trace_occluded(r.origin, r.dir, r.t_max))
    radiance[r.pixel].xyz += r.contribution;    # single writer per pixel per bounce → no atomic
```
Because NEE emits at most one shadow ray per path per bounce and slots are unique, `radiance[r.pixel]` has exactly one writer in this dispatch — plain `+=`, no atomics. (If a future NEE samples multiple lights per bounce, this becomes the one place needing an atomic-add or a per-slot shadow accumulator.)

**`kernels/accumulate.slang`** `[numthreads(8,8,1)]`, full grid. Reproduces the megakernel tail ([main.comp:260-267](src/shaders/main.comp#L260-L267)) exactly:
```
c = suppress_fireflies(radiance[slot].xyz, 5.0);       # luminance clamp, main.comp:114
old = accumulator[coord];                               # rgba32f now (Phase 0)
α = 1.0 / (camera.frame + 1);
new = lerp(old, float4(c,1), α);
accumulator[coord] = new;
framebuffer[coord] = float4(filmic_tone_mapping(new.rgb), new.a);   # exact constants, main.comp:215
```
Firefly clamp, tonemap curve (pre-exposure 1.5, A..F constants, white 11.2, saturation 1.7, gamma 1/2.4) all ported byte-for-byte into `tonemap.slang` — these are the parity-critical constants.

## 2.9 Host touchpoints (out of scope to build now — enumerated so nothing is designed into a corner)

Grounded against the current single-dispatch setup ([mod.rs:337-353](src/vulkan/path_tracer/mod.rs#L337), descriptor layout [descriptors.rs:14-38](src/vulkan/path_tracer/descriptors.rs#L14)):

1. **6 compute pipelines** (raygen, intersect, shade, shadow, accumulate, + `lut_bake` for Phase 3) instead of one, all sharing one `VkPipelineLayout` that binds set 0 (existing scene) + set 1 (new working set). Hot reload ([shader_reload.rs](src/app/shader_reload.rs)) rebuilds all of them.
2. **Set-1 descriptor set + buffers/images**: path SoA (0–5,13), two ray queues (6,7), shadow queue (8), `headers[3]` (9), G-buffer/AOVs (10–12, M-D). All resolution-sized ⇒ (re)allocated on swapchain resize alongside the accumulator. Can be **single-instance** (not per-frame-in-flight like the current `descriptor_sets[frame_index]`) since they're per-frame scratch — but then the host must fence so frame N+1 doesn't clobber frame N's still-in-flight path state; simplest is to keep the existing per-frame-in-flight duplication (≈2× the §2.2 memory).
3. **`headers` buffer usage flags**: `STORAGE_BUFFER | INDIRECT_BUFFER | TRANSFER_DST` — it's both the atomic counter target and the `vkCmdDispatchIndirect` argument source, and is reset via `vkCmdFillBuffer`.
4. **Command-buffer recording** changes from one `cmd_dispatch` to the §2.4 graph: `MAX_BOUNCES`-unrolled loop of `vkCmdFillBuffer` (queue/shadow header resets) + `vkCmdDispatchIndirect(headers_buffer, offsetof(header[i]))` + `vkCmdPipelineBarrier`. Barriers are compute→compute `SHADER_WRITE→SHADER_READ` (already the pattern at [mod.rs:324-335](src/vulkan/path_tracer/mod.rs#L324)), plus `TRANSFER_WRITE→INDIRECT_READ` after each fill and `SHADER_WRITE→INDIRECT_READ` after shade (queue counts feed the next indirect dispatch).
5. **Accumulator rgba8→rgba32f** (binding 4) — Phase 0 prerequisite.
6. **`MAX_BOUNCES` + `GROUP`** become host constants (loop unroll count / workgroup size) shared with the shaders (specialization constants or a generated header).
7. Bounce index `b` delivered to shade via a small push constant (or per-bounce specialization).

## 2.10 Milestone breakdown & verification

- **M-B (skeleton):** raygen + intersect + shade(emission+sky only, no NEE/RR/continuation-past-1) + accumulate, forced to 1 bounce. Verifies the toolchain end-to-end: queue plumbing, indirect dispatch, barriers, SoA layout, the compact hit handoff. Gates: `headers[A].count == W·H` after raygen; primary-visibility image matches the M-A megakernel's first-hit albedo/emission debug view; RenderDoc shows sane `path_hit` (t and bary in range, tri indices valid). No light transport yet.
- **M-C (full):** add NEE+shadow queue, BSDF continuation, MIS via `throughput.w`, RR, firefly clamp, tonemap; run the full 24-bounce loop. Gates: converged image (≥1024 frames, fixed camera) matches the M-A Slang megakernel below the relMSE noise floor on 2–3 test scenes (the megakernel and wavefront share every module, so any diff is a wavefront-plumbing bug, not a math bug — that's why M-A exists first); queue `count`s strictly decrease bounce-over-bounce on an open scene (paths escaping to sky); perf ≥ M-A on a bounce-heavy scene (the whole point). **After signoff, the GLSL path tracer is retired** (delete `main.comp` + its `imports/*.comp`, drop them from the compile scripts and `shader_reload`).
- **Debug views to build alongside** (cheap, and needed later anyway): queue-occupancy heatmap (count per tile), per-pixel bounce count (how deep the path went before dying), and the b==0 AOVs (albedo/normal/depth) — these make M-B/M-C failures visible instead of guessing.

---

# Phase 3 — OpenPBR Surface: complete implementation guide

Target: OpenPBR Surface v1.1 (Academy Software Foundation), nearly feature complete. Everything below lives in `modules/bsdf/`. Convention: shading-local frame with z = shading normal, `μ = cosθ = ω.z`; `ωo` = toward viewer, `ωi` = sampled/light direction; all `f` returned **premultiplied by |cosθi|**; `pdf` in solid angle.

**Coverage matrix** — implemented: base (diffuse EON, metal F82), specular reflection+transmission (aniso GGX, exact Fresnel, IOR remap), coat (absorption, darkening, roughening), fuzz (LTC), thin film (Belcour–Barla), interior media (Beer, HG scattering, chromatic MIS), dispersion (Cauchy + hero channel), SSS (volumetric random walk + albedo inversion), emission (coat-aware), geometry_opacity, thin-walled. Not implemented (documented gaps): polarization, coat_ior≠specular ior-stack TIR beyond darkening approx, separate `geometry_coat_normal`/`geometry_coat_tangent` (use base normal), photometric emission calibration (engine stays in radiance units).

## 3.1 Parameter set, material buffer, legacy adapter

Full OpenPBR parameter set (spec defaults in parens):

| group | parameters |
|---|---|
| base | base_weight (1), base_color (0.8³), base_metalness (0), base_diffuse_roughness (0) |
| specular | specular_weight (1), specular_color (1³), specular_roughness (0.3), specular_roughness_anisotropy (0), specular_ior (1.5) |
| transmission | transmission_weight (0), transmission_color (1³), transmission_depth (0), transmission_scatter (0³), transmission_scatter_anisotropy (0), transmission_dispersion_scale (0), transmission_dispersion_abbe_number (20) |
| subsurface | subsurface_weight (0), subsurface_color (0.8³), subsurface_radius (1), subsurface_radius_scale (1, 0.5, 0.25), subsurface_scatter_anisotropy (0) |
| coat | coat_weight (0), coat_color (1³), coat_roughness (0.03), coat_roughness_anisotropy (0), coat_ior (1.6), coat_darkening (1) |
| fuzz | fuzz_weight (0), fuzz_color (1³), fuzz_roughness (0.5) |
| thin film | thin_film_weight (0), thin_film_thickness (0.5 μm), thin_film_ior (1.4) |
| emission | emission_luminance (0), emission_color (1³) |
| geometry | geometry_opacity (1), geometry_thin_walled (false), normal/tangent maps |

**New buffer struct** (240 B; colors packed with their weights in `.w`):

```slang
struct OpenPBRMaterial {                    // offsets      host touchpoint: new buffer at set 0 binding 2
    float4 base;          // rgb base_color,          w base_weight            0
    float4 specular;      // rgb specular_color,      w specular_weight        16
    float4 transmission;  // rgb transmission_color,  w transmission_weight    32
    float4 scatter;       // rgb transmission_scatter, w scatter_anisotropy    48
    float4 subsurface;    // rgb subsurface_color,    w subsurface_weight      64
    float4 sss_radius;    // rgb subsurface_radius_scale, w subsurface_radius  80
    float4 coat;          // rgb coat_color,          w coat_weight            96
    float4 fuzz;          // rgb fuzz_color,          w fuzz_weight            112
    float4 emission;      // rgb emission_color,      w emission_luminance     128
    float base_metalness, base_diffuse_roughness, specular_roughness, specular_roughness_anisotropy; // 144
    float specular_ior, transmission_depth, transmission_dispersion_scale, transmission_dispersion_abbe; // 160
    float coat_roughness, coat_roughness_anisotropy, coat_ior, coat_darkening; // 176
    float fuzz_roughness, thin_film_weight, thin_film_thickness_um, thin_film_ior; // 192
    float geometry_opacity; uint flags;     // flags: bit0 thin_walled, bit1 shaded_smooth      208
    uint base_color_tex, mr_tex;            //                                                  216
    uint normal_tex, emission_tex; uint2 _pad; };  // 224..240
```

**Legacy adapter** `openpbr_from_legacy(LegacyMaterial m)` in `openpbr.slang` — existing scenes render through OpenPBR from day one, and the host buffer migration can land whenever:

| legacy (Disney) | OpenPBR |
|---|---|
| base_color | base_color (base_weight = 1) |
| metallic | base_metalness |
| roughness | specular_roughness |
| anisotropic | specular_roughness_anisotropy |
| specular_tint | specular_color = lerp(1³, normalize-hue(base_color), specular_tint) |
| sheen, sheen_tint | fuzz_weight = sheen, fuzz_color = lerp(1³, hue, sheen_tint), fuzz_roughness = 0.5 |
| clearcoat, clearcoat_roughness | coat_weight, coat_roughness (coat_ior 1.5, coat_darkening 1) |
| spec_trans | transmission_weight (transmission_color = base_color, depth 0 → legacy Beer hack retired) |
| subsurface | subsurface_weight (subsurface_color = base_color, radius defaults) |
| ior | specular_ior |
| emission | emission_color × emission_luminance = emission.rgb (radiance units) |
| textures | same four slots: base_color_tex → base_color; mr_tex b/g → base_metalness/specular_roughness; normal_tex; emission_tex |

## 3.2 The mixing tree → runtime lobe list

OpenPBR's slab structure (verbatim from spec):

```
M_surface        = layer(M_coated-base, S_fuzz,  F=fuzz_weight)
M_coated-base    = layer(M_base-substrate, S_coat, C=coat_weight)
M_base-substrate = mix(M_dielectric-base, S_metal, M=base_metalness)
M_dielectric-base= mix(M_opaque-base, S_translucent-base, T=transmission_weight)
M_opaque-base    = mix(M_glossy-diffuse, S_subsurface, S=subsurface_weight)
M_glossy-diffuse = layer(S_diffuse, S_gloss)
M_PBR            = mix(S_ambient-medium, M_surface, geometry_opacity)
```

`layer()` is realized with the spec's recommended **non-reciprocal albedo-scaling approximation**:

```
f_layer(top, bottom) ≈ f_top(ωi,ωo) + (1 − E_top(ωo)) · f_bottom(ωi,ωo)
```

where `E_top(ω)` is the top slab's directional albedo (from LUTs, §3.7). Collapsed, the runtime BSDF is a flat sum of **6 lobes** with view-dependent attenuation factors:

```
f = f_fuzz
  + Afz·[ f_coat
  + Acoat·( M·f_metal
          + (1−M)·( f_spec_reflect
          + Aspec·( T·f_spec_transmit                        // → interior medium
                  + (1−T)·( S·f_sss_interface                // → SSS random walk
                          + (1−S)·f_diffuse_EON ))))]
where  Afz   = 1 − fuzz_weight·E_fuzz(ωo)                    // §3.9
       Acoat = lerp(1, coat_color·(1−E_coat(ωo))·D_darken, coat_weight)   // §3.8
       Aspec = 1 − E_spec_reflect(ωo)                        // §3.7
       M, T, S = base_metalness, transmission_weight, subsurface_weight
```

Every factor is computable from `ωo` alone ⇒ the same factors serve as **lobe selection probabilities** (§3.13). Base_weight multiplies base_color per spec (`ρ = base_weight × base_color`).

## 3.3 SurfaceGeom and API

```slang
struct SurfaceGeom {       // built once in shade prologue by surface.slang
    float3 p;              // hit position
    float3 ng;             // geometric normal (triangle plane)
    float3x3 tbn;          // shading frame after normal map; column z = ns
    float2 uv;
    bool backface;         // dot(ng, ray.dir) > 0 at arrival
};
struct BsdfSample {
    float3 wi;             // world space
    float3 f;              // BSDF × |cosθi|
    float pdf;             // solid-angle pdf of THIS sampling strategy mixture
    uint  event;           // REFLECT | TRANSMIT_MEDIUM | TRANSMIT_SSS | PASSTHROUGH (opacity)
};
BsdfSample bsdf_sample(OpenPBRSurface s, SurfaceGeom g, float3 wo, inout uint rng);
float3     bsdf_eval  (OpenPBRSurface s, SurfaceGeom g, float3 wo, float3 wi, out float pdf);
float      bsdf_pdf   (OpenPBRSurface s, SurfaceGeom g, float3 wo, float3 wi);
```

`OpenPBRSurface` = `OpenPBRMaterial` post-texturing + derived quantities cached once: αt/αb for specular and coat, η (IOR ratio with facing), F0, F82 tint, lobe attenuations Afz/Acoat/Aspec, selection CDF.

## 3.4 Microfacet core (`ggx.slang`) — exact math

**Roughness mapping** (spec): isotropic `α = r²`. Anisotropic (r = specular_roughness, a = anisotropy):

```
αt = r² · √(2 / (1 + (1−a)²))          αb = (1−a) · αt
```

(same mapping for coat with its own r, a). Floor both at 1e-4; treat α < ~1e-3 as **delta lobe** (skip NDF eval; Fresnel-only sample; pdf bookkeeping via discrete-event convention: f and pdf both carry the delta — represent by returning pdf = FLT_LARGE sentinel and excluding from MIS like the current point lights).

**NDF (anisotropic GGX)**, m in tangent frame:

```
D(m) = 1 / ( π·αt·αb · ( (m.x/αt)² + (m.y/αb)² + m.z² )² )
```

**Smith masking**, height-correlated:

```
Λ(ω)  = ( −1 + √(1 + (αt²·ω.x² + αb²·ω.y²) / ω.z²) ) / 2
G1(ω) = 1 / (1 + Λ(ω))          G2(ωo,ωi) = 1 / (1 + Λ(ωo) + Λ(ωi))
```

**VNDF sampling — spherical caps (Dupuy & Benyoub 2023)**, the current state of the art (simpler + faster than Heitz 2018):

```
1. ωo_std = normalize(float3(αt·ωo.x, αb·ωo.y, ωo.z))        // stretch to hemisphere config
2. φ = 2π·ξ1;   z = (1 − ξ2)·(1 + ωo_std.z) − ωo_std.z       // spherical cap
   s = √(1 − z²);   c = float3(s·cosφ, s·sinφ, z)
3. h = c + ωo_std;   m = normalize(float3(αt·h.x, αb·h.y, max(h.z, 0)))
```

**Visible-normal pdf**: `pdf(m) = G1(ωo) · D(m) · |ωo·m| / |ωo.z|`

**Reflection**: `ωi = 2(ωo·m)m − ωo`; Jacobian `dωm/dωi = 1/(4|ωo·m|)` ⇒

```
pdf_r(ωi) = G1(ωo)·D(m)·|ωo·m| / (4·|ωo·m|·|ωo.z|) = G1(ωo)·D(m) / (4·|ωo.z|)
f_r(ωi,ωo) · |cosθi| = F(ωo·m) · D(m) · G2(ωo,ωi) / (4·|ωo.z|)        // ×E_comp, §3.7
```

**Refraction** (Walter 2007), η = n_i/n_t across the microfacet:

```
ωi = refract(−ωo, sign(ωo·m)·m, η)      (TIR ⇒ fall back to reflection, same lobe)
J  = |ωi·m| / ( η·(ωo·m) + (ωi·m) )² · η²          // dωm/dωi for refraction
pdf_t(ωi) = pdf(m) · J
f_t·|cosθi| = (1 − F(ωo·m)) · D(m) · G2 · |ωo·m|·|ωi·m| / (|ωo.z|) · J / |ωi·m| · … 
            = (1 − F) · D · G2 · |ωo·m| · η² / ( |ωo.z| · (η(ωo·m) + (ωi·m))² ) · |ωi·m|
```

Implement `f_t` and `J` from Walter eq. (17)/(21) verbatim during coding — the two must share the denominator `(η(ωo·m)+(ωi·m))²` so f/pdf stays finite and the ratio simplifies to `(1−F)·G2/G1·(stuff that cancels)` for the sampled direction. Radiance-transport η² factor: **include** the η² (camera paths carry radiance; it cancels over enter+exit pairs so furnace tests stay white).

## 3.5 Fresnel module (`fresnel.slang`)

**Exact dielectric** (used for specular, coat, SSS interface, media entry):

```
μt = √(1 − η²(1 − μi²))     (imaginary ⇒ TIR ⇒ F = 1)
r⊥ = (η·μi − μt)/(η·μi + μt)        r∥ = (μi − η·μt)/(μi + η·μt)     // η = n_i/n_t
F  = ½ (r⊥² + r∥²)
```

**specular_weight remap** (spec, verbatim): modulates the effective IOR rather than scaling F (keeps physicality):

```
Fs = ((1 − ηs)/(1 + ηs))²                      // ηs = specular_ior ratio
ε  = sign(ηs − 1) · √(ξs · Fs)                 // ξs = specular_weight
η's = (1 + ε)/(1 − ε)                          // use η's in the exact Fresnel above
```

specular_color multiplies the **reflection lobe only** (not transmission), per spec intent of tinting dielectric specular.

**Conductor F82-tint** (spec, verbatim; μ̄ = 1/7):

```
F_Schlick(μ) = F0 + (1 − F0)(1 − μ)⁵                       F0 = base_weight·base_color
F(μ̄)        = specular_color · F_Schlick(μ̄)
F82(μ)      = F_Schlick(μ) − [ μ(1−μ)⁶ / (μ̄(1−μ̄)⁶) ] · ( F_Schlick(μ̄) − F(μ̄) )
F_metal(μ)  = specular_weight · F82(μ)
```

**Average Fresnel fits** (for energy compensation & selection weights):

```
dielectric: F̄(η) = (η − 1)/(4.08567 + 1.00071·η)           // Kulla–Conty fit, η ∈ (1, 3]
conductor:  F̄ ≈ F0 + (1 − F0)/21                            // analytic ∫2μ·Schlick dμ
internal:   F̄int(η) = 1 − (1 − F̄(η))/η²                     // hemispherical reciprocity relation
```

## 3.6 Diffuse lobe — EON (`diffuse_eon.slang`)

Spec mandates **energy-preserving Oren–Nayar** (Fujii form + EON compensation; σ = base_diffuse_roughness, ρ = base_weight·base_color):

```
A(σ) = 1 / (1 + (0.5 − 2/(3π))·σ)              B(σ) = σ·A(σ)
s = (ωi·ωo) − μi·μo                             t = (s > 0) ? max(μi, μo) : 1
f_ON·|cosθi| = (ρ/π)·( A + B·s/t )·μi

f_comp·|cosθi| = (ρms/π)·(1 − Ê(μi))·(1 − Ê(μo))·μi
ρms = ρ² · ⟨Ê⟩ / ( (1 − ⟨Ê⟩)·(1 − ρ(1 − ⟨Ê⟩)) )
```

`Ê(μ)` (directional albedo of f_ON) and `⟨Ê⟩` (average) have closed forms — **port `E_FON_analytic` / constants verbatim from the EON paper's reference GLSL** (d'Eon & Weidlich, JCGT 2024, arXiv:2410.18026, Listing 1) rather than re-deriving; alternatively fold Ê into a 32×1 LUT row in `lut_bake` (both are fine; port is recommended, LUT is the fallback if the listing drifts from the paper text).

Sampling: cosine-weighted hemisphere (`pdf = μi/π`) — EON is close enough to cosine that exact CLTC sampling (in the paper) is an optional later upgrade.

## 3.7 Layering energy & GGX compensation — LUTs (`albedo_luts.slang`, `lut_bake.slang`)

Two baked LUTs power all `E_top(ω)` attenuation factors and multiple-scatter compensation:

- **LUT_E_ggx** 32×32 rg16f over (μo, α): white-furnace directional albedo of the GGX reflection lobe, split-sum style: channel R = albedo with F≡1, channel G = albedo with F≡Schlick(F0=0) edge term, so any F0 reconstructs `E ≈ F0·R + (1−F0)·G` (Karis split-sum trick). Bake: per texel, N=1024 VNDF samples, accumulate `G2/G1` (Fresnel factored out per channel).
- **LUT_dielec** 32×32×16 rg16f over (μo, α, η-slice): total reflectance R and transmittance T albedos of the full dielectric microfacet interface (reflection+refraction, exact Fresnel). η slices: 16 log-spaced over [1.01, 3.0]; sample the reciprocal case (exit, η<1) by symmetry `E(μ, α, 1/η)` stored in the same table's lower half or a second array layer. Used for `E_spec(ωo)`, `E_coat(ωo)`, SSS interface albedos.

**Multiple-scatter energy compensation** (Turquin 2019, applied to metal + dielectric reflection):

```
f_ms-comp = f_ss · ( 1 + F̄ · (1 − E(μo, α)) / E(μo, α) )
```

with E from LUT_E_ggx (F≡1 channel) and F̄ from §3.5. This restores the white-furnace at high roughness for conductors and bright dielectrics. (Full Kulla–Conty reciprocal f_ms is the documented upgrade; Turquin is cheaper and sufficient.)

**Bake kernel** `lut_bake.slang`: one dispatch per LUT at startup / hot-reload; writes storage images bound at set 1 bindings 14–15. Host touchpoint: allocate images, run once, layout-transition to sampled.

## 3.8 Coat (`coat.slang`)

Coat = dielectric GGX lobe (own αt/αb from coat_roughness/anisotropy, exact Fresnel at η = coat_ior ratio) + three effects on everything below it:

1. **Attenuation & absorption**: per the weighted-layer formula (spec):
   ```
   f = C·f_coat + lerp(1, T_coat·(1 − E_coat(ωo)), C) · f_below        C = coat_weight
   ```
   `E_coat(ωo)` from LUT_dielec at coat parameters. `T_coat` = absorption tint: v1 = `coat_color` applied once (view-independent); stretch goal = Beer through the slab, `coat_color^( (1/μo + 1/μi)/2 )` averaged over the in/out path (document the choice in code).
2. **Darkening** (multiplies the *base* contribution; models multiple internal reflections brightening loss):
   ```
   K  = F̄int(coat_ior)                       // internal hemispherical reflectance, §3.5 (≈0.6 @ 1.6)
   Δ  = (1 − K) / (1 − Eb·K)                 // Eb = luminance of base albedo estimate (AOV albedo)
   D_darken = lerp(1, Δ, coat_weight · coat_darkening)
   ```
   Verify the exact form against spec §"Coat darkening" at implementation time (the spec text has the authoritative derivation; this is its standard shape).
3. **Base roughening** (coat blurs what's under it):
   ```
   r_base' = lerp( r_base, min(1, (r_base⁴ + 2·r_coat⁴)^¼ ), coat_weight )
   ```
   applied when building the specular/metal α's. Verify constant against spec §coat at implementation time.

Coat uses the **base normal** (geometry_coat_normal unsupported — documented gap).

## 3.9 Fuzz (`fuzz_ltc.slang`)

Spec model is microflake-derived sheen; the standard real-time-quality implementation is **Zeltner, Burley & Chiang, "Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines" (SIGGRAPH 2022 talk)**. Implementation:

- **Vendor the fitted 32×32 table** from the paper's reference code (available in the authors' supplemental; also shipped inside MaterialX — `mx_microfacet_sheen` — use either as the data source) into LUT slot 16: per (μo, fuzz_roughness): LTC coefficients (a, b) + directional albedo R.
- **Eval**: build M⁻¹ = [[1/a, 0, −b/a],[0, 1/a, 0],[0,0,1]] in the ωo-aligned frame; `ω̃ = M⁻¹ωi`; `f·|cosθi| = fuzz_color · R(μo,r) · (ω̃.z>0) · |det M⁻¹| / ‖ω̃‖³ · (1/π)` — i.e. cosine density pushed through the transform (standard LTC form).
- **Sample**: cosine-sample ω̃, `ωi = normalize(M·ω̃)`; pdf = same expression /R… (LTC density is its own pdf — sample and pdf are exactly consistent).
- **Layering**: `E_fuzz(ωo) = fuzz_weight · R(μo, r)`; attenuation `Afz = 1 − E_fuzz(ωo)` multiplies everything below (fuzz_color deliberately excluded from attenuation — absorption tint shows in the fuzz lobe itself).

## 3.10 Thin film (`thin_film.slang`)

Spec-recommended model: **Belcour & Barla 2017, "A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence"**. It replaces the Fresnel term of the specular/metal lobes:

- Physics: film of IOR n_f, thickness d (thin_film_thickness_um, μm). Optical path difference `Δ = 2·n_f·d·cosθ_f` (θ_f from Snell into the film); phase `φ = 2πΔ/λ` per wavelength; Airy summation of the two-interface multiple reflections gives spectral reflectance R(λ); Belcour–Barla evaluate the resulting spectral integral against CIE sensitivity approximated by Gaussians ⇒ closed-form RGB, no spectral rendering needed.
- **Port the authors' reference GLSL** (`fresnel_airy` from the paper supplemental — the function is ~80 lines and self-contained) rather than re-deriving the sensitivity-function math. Substrate below the film: dielectric (specular_ior) or the F82 conductor (spec: use a best-matching effective complex IOR for metals — the supplemental includes the Schlick→complex-IOR inversion `n = (1+√F0)/(1−√F0)`, k inferred; use that).
- Blend: `F_effective = lerp(F_normal, F_airy, thin_film_weight)`. Applies to specular reflection, transmission (1−F side), and metal. Film is smooth — enters only through the Fresnel factor of the microfacet lobes.

## 3.11 Transmission & interior media (`medium.slang`)

**Interface**: the specular GGX transmission lobe (§3.4 refraction) with exact Fresnel at η's (§3.5). On a `TRANSMIT_MEDIUM` event the path enters the interior volume; `path_media` records the material idx + inside flag.

**Medium coefficients** (spec, verbatim; T = transmission_color, λd = transmission_depth, S = transmission_scatter):

```
if λd == 0:  no interior medium; multiply the transmission lobe by T directly (legacy-style tint)
else:        μt = −ln(T)/λd   (per channel)      μs = S/λd      μa = μt − μs
             if any μa < 0: μt −= min(μa) (shift to enforce positivity)
             phase: Henyey–Greenstein, g = transmission_scatter_anisotropy
```

**HG phase** — sample and eval:

```
pdf_HG(cosθ) = (1 − g²) / ( 4π·(1 + g² − 2g·cosθ)^{3/2} )
cosθ = (1 + g² − ((1 − g²)/(1 + g − 2g·ξ))²) / (2g)        (g→0 ⇒ cosθ = 1 − 2ξ)
```

**In-medium transport in the wavefront shade kernel** (runs before surface shading when `path_media.inside`):

1. Pick channel c uniformly from {R,G,B} (or hero channel if dispersion active).
2. Sample free flight `t = −ln(1−ξ)/μt[c]`.
3. If `t < t_hit` (**volume event**): position = origin + t·dir; single-sample chromatic MIS weight:
   `throughput *= μs · exp(−μt·t) / ( ⅓·Σc μt[c]·exp(−μt[c]·t) )` (balance heuristic over the 3 channel strategies — this is spectral MIS and kills the color fireflies of naive single-channel tracking); sample HG for new direction; push continuation (path stays "inside"); this consumes the bounce. Optional later: NEE from volume points via equiangular sampling.
4. Else (**surface event**): `throughput *= exp(−μt·t_hit) / ( ⅓·Σc exp(−μt[c]·t_hit) )`; proceed to surface shading. Exiting transmission clears `path_media`.

**Dispersion** (spec): Cauchy `n(λ) = A + B/λ²` with

```
V_d = abbe_number / dispersion_scale        (scale = 0 ⇒ V_d = ∞ ⇒ off)
B   = (n_d − 1) / ( V_d·(λ_F⁻² − λ_C⁻²) )   λ_d = 587.6 nm, λ_F = 486.1 nm, λ_C = 656.3 nm
A   = n_d − B/λ_d²                           n_d = specular_ior (post-remap)
```

Implementation: **hero-channel RGB** — on first dispersive refraction, pick channel c (⅓ each), set `throughput = throughput ⊙ mask_c × 3`, store c in `path_media`, and use `n(λ_c)` with λ = {630, 532, 465} nm for every subsequent refraction of that path. Cheap, unbiased, converges the fringes progressively; documented variance cost.

## 3.12 Subsurface (`sss.slang`)

Physically: same dielectric interface as transmission, but the interior volume is the **subsurface medium** — so SSS reuses the whole §3.11 machinery. That makes random-walk SSS nearly free to add in a wavefront tracer (the walk is just more queue bounces).

**Coefficients from artist parameters** (spec + Chiang/van de Hulst inversion, per channel; C = subsurface_color, r = subsurface_radius · subsurface_radius_scale, g = subsurface_scatter_anisotropy):

```
μt = 1 / max(r, ε)
s  = 4.09712 + 4.20863·C − √(9.59217 + 41.6808·C + 17.7126·C²)     // van de Hulst inversion fit
α  = (1 − s²) / (1 − g·s²)                                          // single-scatter albedo
μs = α · μt
```

**Walk**: entry = sample the dielectric interface; the transmitted (refracted) direction enters the medium with `path_media = {mat, inside, walk}`; free-flight + HG events per §3.11; on reaching the boundary from inside, the interface Fresnel decides exit (refract out — lobe becomes outgoing radiance) vs TIR (keep walking). Cap walk length via the `walk depth : 6` bits in `path_media` (max 63; kill or force-exit beyond) + normal RR on throughput. Camera-side: SSS-entered paths keep their pixel slot; nothing about the queue design changes.

**thin_walled** (geometry_thin_walled): no interior — transmission passes straight through (no refraction bend, no medium, entry==exit point); SSS degrades to a diffuse transmission lobe (EON with subsurface_color on the back side). Gate both media/SSS code paths off when set.

**v1 fallback** (until B4 lands): treat subsurface_weight as a lerp toward EON diffuse with subsurface_color — keeps scenes rendering before the walk exists.

## 3.13 sample / eval / pdf assembly (`openpbr.slang`)

**Lobe selection weights** — computed from ωo once, exactly mirroring the eval-side attenuation chain (§3.2), using luminance of color factors and LUT albedos:

```slang
wl[FUZZ]  = fw · R_fuzz(μo, fr) · lum(fuzz_color);
a         = 1 − fw·R_fuzz;
wl[COAT]  = a · cw · E_ggx(μo, αc)·F̄(coat_ior);
a        *= lerp(1, lum(coat_color)·(1 − E_coat)·Δ, cw);
wl[METAL] = a · M · E_ggx-F82-est(μo);                       // F0·LUT.R + (1−F0)·LUT.G, luminance
wl[SPEC]  = a · (1−M) · E_dielec.R(μo, αs, η's);
a        *= (1−M) · (1 − E_dielec.R);
wl[TRANS] = a · T · E_dielec.T(μo, αs, η's) · lum(spec side);
wl[SSSIF] = a · (1−T) · S;
wl[DIFF]  = a · (1−T) · (1−S) · lum(ρ) · Ê_ON-ish;
normalize wl; build CDF; pick lobe by ξ.
```

**Sample** = sample chosen lobe's strategy (LTC / VNDF reflect / VNDF refract / cosine), then **evaluate f and pdf with the full mixture**:

```
f   = bsdf_eval(s, g, wo, wi, out pdf)      // sums ALL lobes with attenuations (§3.2)
pdf = Σ_l wl[l] · pdf_l(wi)                 // one-sample MIS over lobes
```

Consistency between sample/eval/pdf is **true by construction** — the old Disney port's bug class (sampled-lobe-only pdf vs summed eval) is structurally impossible. Cost: each sample evaluates every active lobe once; lobes gated by zero weights (fw==0 etc.) compile to early-outs, so the common case (plain diffuse+spec) stays cheap.

**Special events** (bypass the mixture): `TRANSMIT_MEDIUM` / `TRANSMIT_SSS` set path_media and event flags; delta lobes (α under threshold) and **geometry_opacity**: with probability `1 − opacity` the hit is a `PASSTHROUGH` (ray continues unchanged, throughput untouched, counts as a bounce for termination safety, excluded from MIS like delta events; also applied in `trace_occluded` as a stochastic alpha test — port note into `bvh.slang` alongside the legacy `spec_trans > 0.5` shadow hack, which retires with it).

**E — Emission**: `L_emit = emission_color · emission_luminance · Acoat(ωo) · Afz(ωo)` (coat absorption/darkening and fuzz occlusion apply to emitted light per the spec's slab propagation statement). Engine stays in radiance units — legacy `emission` vec4 maps 1:1; photometric (nits) calibration is host/tooling scope.

**NEE/ReSTIR interplay**: NEE (shade step 5) uses the same `bsdf_eval` — nothing special. ReSTIR's target function p̂ may use a **simplified eval** (diffuse + single GGX, no fuzz/coat/film) — the target function is arbitrary, so this is bias-free and much cheaper per candidate (§4).

## 3.14 Wavefront integration deltas

- Path state: `path_media` uint (set 1 binding 13) — zero-init at raygen (`NONE`), updated on TRANSMIT/exit events, carries hero channel + walk depth.
- Shade kernel: in-medium step (§3.11) runs before surface logic; epsilon offset flips to −ffnormal for transmission events.
- LUT bake kernel + 3 LUT bindings (14–16); fuzz table uploaded (host embeds the vendored data or loads a small binary asset — host touchpoint).
- The shadow kernel is unchanged (occlusion + stochastic opacity only — no colored shadows through media in v1; documented gap).

## 3.15 AOVs

At b == 0, from the assembled `OpenPBRSurface`: albedo AOV = diffuse-albedo estimate (`(1−M)·ρ + M·F0` — the denoiser-standard choice), shading normal (post normal-map, octahedral), depth/t, effective specular roughness (post coat-roughening), material id. Extra debug views: lobe-selection index as color, selection-weight bars, white-furnace mode (env ≡ 1, materials forced ρ=1 — the key energy-conservation gate), Ê/E LUT visualizers.

## 3.16 BSDF milestone track & validation

| # | Deliverable | Gate |
|---|---|---|
| **B0** | Framework: OpenPBRSurface + legacy adapter, lobe CDF machinery, EON diffuse, GGX dielectric reflection (VNDF + exact Fresnel + IOR remap), LUT bake (E_ggx, E_dielec), Turquin comp | white furnace flat at all roughness (diffuse-only, spec-only, both); f/pdf ratio image ≡ albedo (sample-consistency debug view) |
| **B1** | Metal F82-tint + anisotropy (both lobes) + specular_color tint | furnace with F0=1 metal flat; gold/copper reference spheres vs MaterialX viewer screenshots (informal) |
| **B2** | Coat (attenuation, absorption, darkening, roughening) + fuzz LTC | furnace incl. coat+fuzz (biggest energy-loss risk); coat darkening A/B matches spec figure qualitatively |
| **B3** | Transmission + interior media (Beer, HG scatter, chromatic MIS) + dispersion (hero channel) | glass sphere: absorption color matches Beer analytic slab; dispersion visible on prism scene; furnace with clear glass flat |
| **B4** | SSS random walk (inversion, TIR walk, walk cap) + thin_walled + opacity | skin-ish sphere vs subsurface_color target (spec constraint E = C at flat geometry); thin-walled leaf two-sided check |
| **B5** | Thin film (Belcour–Barla port, dielectric + conductor substrates) | soap-bubble / oil-slick reference fringes; weight-0 ⇒ bit-identical to B2 output |

B0 is required by M-A (below). B1–B5 land on the wavefront shade kernel after M-C, in any order except B4 after B3 (shares media machinery). Each B milestone extends the furnace + adds one reference scene to the repo's scene set.

---

## Phase 4 — ReSTIR DI (M-E → M-G)

Wavefront provides: decoupled visibility (shadow queue), dense pixel-indexed primary hits, HDR accumulator, G-buffer, re-fetchable materials. Motion is **camera-only** ⇒ no motion vectors; reprojection is analytic.

```slang
struct LightSampleRef { uint packed /* kind:2 | index:30 */; float2 bary; float _pad; };  // 16 B
struct Reservoir { LightSampleRef y; float w_sum; float M; float W; float p_hat_y; };     // 32 B
```
Target `p̂(x) = luminance(bsdf_eval_simplified · Le · G)` — diffuse+GGX only (§3.13), no visibility.

Two fixed-role buffers: `R_prev` (last frame's final reservoirs), `R_tmp`.
- **`restir_di_temporal`** (8×8): **M = 8 candidates** via the exact NEE selection distribution as source pdf; 1 shadow ray on the selected candidate (kill if occluded); reproject → similarity test vs prev G-buffer (depth within 10 % relative, normal dot > 0.9), **M-clamp prev ≤ 20·8**, merge → `R_tmp`; writes current G-buffer.
- **`restir_di_spatial`** (8×8): 5 taps, radius 30 px, same similarity tests, `R_tmp` → `R_prev`. One pass v1.
- **`shade` b == 0** (gated by `flags & RESTIR_DI`): contribution = `bsdf_eval(y)·Le·G·W` (full eval here, not simplified), one final `ShadowRay`. Bounces ≥ 1 keep standard NEE.

Frame graph: `raygen → intersect₀ → restir_temporal → restir_spatial → shade₀ → shadow₀ → [bounces 1..B] → accumulate` (+2 dispatches).

**Reprojection** (pinhole approx): world pos from `gbuf_pos` → rotate into prev camera frame → scale to `l.z = −focus_distance` → invert the affine viewport mapping of `generate_ray` (with y-flip). Out-of-bounds/similarity-fail ⇒ temporal M = 0.

**Bias stance:** started **biased** (naive merge — mild edge darkening, bounded by similarity tests + candidate visibility). **Unbiased reuse shipped 2026-07-15** (Bitterli 2020 Alg. 6 / GRIS 1/Z): `PT_FLAG_RESTIR_UNBIASED` swaps the finalize normalization `1/M`→`1/Z`, where Z sums only the confidences of reservoirs whose geometric domain could have produced the chosen sample (`light_ref_support`). Spatial retests each merged tap against the current-frame G-buffer; temporal retests history against the previous normal. Each reservoir retains raw `w_sum` separately from the final `1/Z` contribution weight so unbiased reservoirs compose correctly across passes. Flag off = the original biased 1/M merge; `RESTIR_DI` flag off still gives plain-NEE ground truth for A/B.

**Invalidation / accumulation policy change:** `frame == 0` ⇒ shader ignores `R_prev`; scene/material edits + resize ⇒ host zero-fills reservoirs + G-buffer. Camera motion keeps reservoir history while still resetting the accumulator — **product-visible reset-policy change**.

**Host touchpoints:** Camera UBO tail (prev_origin/prev_rotation/flags/debug_view), set-2 descriptors + reservoir/G-buffer lifecycle, 2 pipelines, revised reset policy.

## Phase 5 — ReSTIR GI (roadmap sketch only)

Per-pixel reservoir over indirect path samples: reconnection vertex (pos+normal), outgoing radiance, W. Populated from the wavefront path via a sample-recording side channel in shade; temporal+spatial passes mirror DI but the shift map is *reconnection* (solid-angle→area Jacobian in merge weights; roughness/distance validity rules at glossy vertices — note OpenPBR's coat/fuzz make "glossy vertex" classification lobe-dependent). Reuses the DI reservoir module, G-buffer, reprojection, similarity tests wholesale. References: Ouyang 2021 (ReSTIR GI), Lin 2022 (GRIS), SIGGRAPH 2023 course "A Gentle Introduction to ReSTIR".

## Milestones & verification (combined)

| # | Deliverable | Gate |
|---|---|---|
| M0 | slangc in scripts, gradient kernel, hot reload `.slang`, matrix + layout reflection checks | gradient renders; camera rotation identical to GLSL build |
| M-A | **Slang megakernel** (`mega.slang`) with **B0 BSDF via legacy adapter**, new RNG, rgba32f accumulator | converged A/B vs GLSL within documented intentional diffs (OpenPBR vs Disney port, LOD-0 textures, new RNG — expect visible but explainable material differences); white furnace flat; perf ±30 % |
| M-B | raygen/intersect/shade/accumulate, 1 bounce, emission+sky only | matches M-A debug mode; `headers[A].count == W·H`; AOVs sane in RenderDoc |
| M-C | full wavefront: bounce loop, shadow-queue NEE, MIS via `throughput.w`, RR, firefly clamp, tonemap. **GLSL path tracer retired after signoff** | converged relMSE vs M-A below noise; queue counts shrink monotonically; perf ≥ M-A on bounce-heavy scene |
| B1–B5 | OpenPBR completion track (§3.16) — lands on the wavefront shade kernel, parallel to M-D+ | per-milestone furnace + reference-scene gates (§3.16) |
| M-D | G-buffer + `debug_view` selector (albedo/normal/depth/roughness/mat-id/lobe-index/queue-occupancy/bounce-heatmap/furnace) | visual; feature-log "debug channels" done |
| M-E | ReSTIR DI candidates-only (M=8 RIS + both visibilities; reuse stubbed) | **converged image == M-C reference** (key unbiasedness gate); lower 1-frame variance on many-light scene |
| M-F | temporal reuse (reprojection, M-clamp, frame-0 invalidation) | static converges without drift; moving camera: no ghosting; flag off ⇒ M-E image |
| M-G | spatial reuse (1 pass, 5 taps/30 px) | noise A/B; edge bias bounded and documented |
| M-H | future work (unscheduled): ReSTIR GI, HW ray query / CWBVH inside intersect only, material-sorted shading, wave-aggregated queue atomics, ray-cone LOD, env-map NEE + env ReSTIR candidates, blue-noise, colored shadow rays through media, volume NEE (equiangular), Kulla–Conty reciprocal ms-comp, EON CLTC sampling, coat normal support, denoiser fed by AOVs | — |

Quantitative diffs need an accumulator readback/screenshot path (host touchpoint if absent); otherwise RenderDoc + visual A/B via debug views.

## Risks

1. **Buffer layout drift** — layout-rule-invariant structs, M0 reflection check, M-A render check.
2. **slangc version skew** — pin flags, print version, `SLANGC` override.
3. **Matrix convention** — flag + M0 visual check.
4. **Framebuffer format** — Slang `[format]` must match host VkFormat.
5. **Spec-constant fidelity** — coat darkening/roughening shapes and EON closed-form albedo are ported from spec/papers at implementation time (flagged inline in §3.6/§3.8); the furnace + reference-scene gates catch transcription errors.
6. **Vendored data** — fuzz LTC table and Belcour–Barla GLSL come from paper supplemental / MaterialX (both permissively licensed); record provenance in file headers.
7. **Media/SSS queue occupancy** — random walks lengthen path lifetimes (long-tail queue occupancy at late bounces); walk-depth cap + RR bound it; queue-occupancy debug view monitors it.
8. **Dispersion/chromatic variance** — hero-channel ×3 throughput adds variance; gated off at dispersion_scale = 0 and by the chromatic-MIS weights for media.
9. Queue atomic contention (~2–4 M atomics/frame) fine on desktop GPUs; wave-aggregation is a drop-in later.
10. Texture LOD-0 change may shimmer on minified textures; ray cones later.
11. ReSTIR temporal correlation slows apparent convergence; biased mode leaves small persistent bias in stills — flag-gated.
12. **Material buffer migration** (LegacyMaterial → OpenPBRMaterial, host side) is decoupled by the adapter, but scene authoring for new parameters (fuzz, film, media) is blocked on it — schedule host work before B2 if authored content is wanted for the B2+ gates; otherwise test via adapter-side parameter overrides (debug UBO).
