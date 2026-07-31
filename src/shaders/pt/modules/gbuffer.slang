// G-buffer / AOVs (BIGPLAN M-D, §3.15): octahedral normal codec and the
// set-1 storage images. gbuf_pos/gbuf_geom are written at the primary hit by
// restir_di_temporal (it owns the frame's first look at the surface); the two
// denoiser AOVs (aov_albedo, aov_normal) are written by shade at b == 0 so
// they exist with or without ReSTIR.
//
// Host touchpoints: rgba images at set 1 bindings 10–12 and 16 (gbuf_geom is
// an arrayed binding of 2 for the temporal ping-pong), resolution-sized,
// GENERAL layout, reallocated on resize. Ping-pong parity is carried in
// PT_FLAG_RESTIR_PARITY so camera-motion accumulation resets do not alias the
// current and previous images.

// gbuf_pos:  xyz = world position, w = hit t (0 => miss)
[[vk::binding(10, 1)]] [format("rgba32f")] RWTexture2D<float4> gbuf_pos;
// gbuf_geom: xy = octahedral shading normal, z = depth t, w = effective
// specular roughness (post coat-roughening)
[[vk::binding(11, 1)]] [format("rgba32f")] RWTexture2D<float4> gbuf_geom[2];
// aov_albedo: rgb = (1-M)*rho + M*F0 (denoiser-standard), w = material id
[[vk::binding(12, 1)]] [format("rgba16f")] RWTexture2D<float4> aov_albedo;
// aov_normal: xyz = front-facing shading normal at the primary hit (world
// space, unit; 0 on miss — OIDN convention), w unused
[[vk::binding(16, 1)]] [format("rgba16f")] RWTexture2D<float4> aov_normal;

// Octahedral encode/decode over [-1, 1]^2 (Meyer et al. / survey standard).
float2 oct_encode(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    if (n.z < 0.0) {
        float2 wrapped = (1.0 - abs(n.yx))
                       * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        return wrapped;
    }
    return n.xy;
}

float3 oct_decode(float2 e) {
    float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        float2 wrapped = (1.0 - abs(n.yx))
                       * float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n.x = wrapped.x;
        n.y = wrapped.y;
    }
    return normalize(n);
}

// Constant-index accessors: a runtime `gbuf_geom[parity]` would require the
// storage-image-array dynamic-indexing device feature — branch instead.
float4 gbuf_geom_read(uint parity, uint2 pixel) {
    return parity == 0u ? gbuf_geom[0][pixel] : gbuf_geom[1][pixel];
}

void gbuf_geom_write(uint parity, uint2 pixel, float4 value) {
    if (parity == 0u)
        gbuf_geom[0][pixel] = value;
    else
        gbuf_geom[1][pixel] = value;
}

void gbuffer_write(uint2 pixel, uint parity, float3 pos, float t, float3 n,
                   float roughness, float3 albedo, uint mat_id) {
    gbuf_pos[pixel] = float4(pos, t);
    gbuf_geom_write(parity & 1, pixel, float4(oct_encode(n), t, roughness));
    aov_albedo[pixel] = float4(albedo, float(mat_id));
}

void gbuffer_write_miss(uint2 pixel, uint parity) {
    gbuf_pos[pixel] = float4(0, 0, 0, 0);
    gbuf_geom_write(parity & 1, pixel, float4(0, 0, 0, 0));
    aov_albedo[pixel] = float4(0, 0, 0, 0);
}

// Similarity tests for temporal/spatial reuse (BIGPLAN Phase 4):
// depth within 10% relative, normals within ~25 degrees.
bool gbuffer_similar(float4 geom_a, float4 geom_b) {
    if (geom_a.z <= 0.0 || geom_b.z <= 0.0)
        return false;
    if (abs(geom_a.z - geom_b.z) > 0.1 * max(geom_a.z, geom_b.z))
        return false;
    return dot(oct_decode(geom_a.xy), oct_decode(geom_b.xy)) > 0.9;
}
