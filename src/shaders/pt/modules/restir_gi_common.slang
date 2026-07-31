// ReSTIR GI side channels (BIGPLAN Phase 5 / M-H): the sample-recording
// buffers the bounce loop writes and the GI passes consume after it.
//
// Recording contract (Ouyang 2021 sample-point reuse): at the bounce-0 BSDF
// continuation, a reconnectable non-delta EVENT_REFLECT draw stashes
//   beta1 = full post-scatter throughput (b0 hero mask included)
// plus the b0 solid-angle pdf, then rebase the carried throughput to 1 so
// every bounce>=1 contribution is recorded in L_o's measure (beta1 excluded).
// The b1 hit is the sample point x_s; b1 emitter-hit / env-miss are the BSDF
// arm of *direct* light at the visible point (refold beta1, keep them in
// path_radiance — L_o excludes them so ReSTIR DI / NEE MIS stays intact).
// An env miss still streams as a null GI candidate (M=1, weight=0); otherwise
// reuse would be conditioned on finding a secondary surface.
//
// Host touchpoints: five float4 buffers at set 1 bindings 20-24
// (resolution-sized, RestirResources), cleared per frame by raygen when
// PT_FLAG_RESTIR_GI is set.
import gbuffer;

// xyz = beta1; w = b0 solid-angle BSDF pdf (0 => GI inactive this frame)
[[vk::binding(20, 1)]] RWStructuredBuffer<float4> path_gi_beta1;
// xyz = L_o accumulator in the rebased measure (NEE b1 + everything b>=2)
[[vk::binding(21, 1)]] RWStructuredBuffer<float4> path_gi_radiance;
// xyz = x_s (the b1 hit); w = asfloat(oct16(face-forward geometric n_s))
[[vk::binding(22, 1)]] RWStructuredBuffer<float4> path_gi_vertex;
// copy of path_hit at b0 (t, bary_u, bary_v, asfloat(tri)) — path_hit is
// overwritten by later bounces, and the resolve pass must re-derive the full
// OpenPBR surface at the visible point
[[vk::binding(23, 1)]] RWStructuredBuffer<float4> gi_prim_hit;
// xyz = primary ray direction (post AA-jitter, post lens — DOF makes the ray
// non-re-derivable from the pixel); origin recovers as gbuf_pos.xyz - t * rd
[[vk::binding(24, 1)]] RWStructuredBuffer<float4> gi_prim_dir;

// Octahedral normal packed into one uint as two snorm16 channels. Uses only
// 32-bit int/float ops (no f32tof16), so it needs neither the shaderFloat16
// nor shaderInt16 device feature — and snorm16 is finer than f16 on [-1,1].
uint oct16_pack(float3 n) {
    float2 e = oct_encode(n); // [-1, 1]^2
    int x = int(round(clamp(e.x, -1.0, 1.0) * 32767.0));
    int y = int(round(clamp(e.y, -1.0, 1.0) * 32767.0));
    return (uint(x) & 0xFFFFu) | ((uint(y) & 0xFFFFu) << 16);
}

float3 oct16_unpack(uint p) {
    int x = int(p << 16) >> 16; // arithmetic shift sign-extends the low 16 bits
    int y = int(p) >> 16;
    return oct_decode(float2(float(x), float(y)) / 32767.0);
}
