// Wavefront resolve (BIGPLAN §2.8): firefly clamp, progressive running
// average into the rgba32f accumulator, filmic tonemap into the framebuffer.
// Byte-for-byte the megakernel tail — the parity-critical constants live in
// tonemap.slang.
import layouts;
import bindings;
import sampling;
import tonemap;
import queues;
import gbuffer;
import debug;

// Debug AOV resolve for the wavefront path, backed entirely by the existing
// set-1 G-buffer (aov_albedo / aov_normal written by shade at b0, gbuf_geom by
// the ReSTIR-DI / GI-owned write). Replaces the framebuffer only — the
// accumulator is written above, untouched, so toggling a view never disturbs
// convergence.
//
// Lobe/PDF/Throughput/Bounces have no cheap full-screen backing here (they'd
// need a per-bounce-accumulated buffer the split dispatches don't keep), so
// they fall through to beauty in wavefront mode and are greyed out for it in
// the GUI. They are available per-pixel in the probe, and full-screen in mega.
float3 wavefront_debug_view(uint2 pixel, uint parity, float3 beauty) {
    switch (cam.debug_view) {
    case DBG_VIEW_ALBEDO:
        return aov_albedo[pixel].rgb;
    case DBG_VIEW_NORMAL:
        return aov_normal[pixel].xyz * 0.5 + 0.5;
    case DBG_VIEW_DEPTH: {
        float t = gbuf_geom[parity][pixel].z;
        return dbg_ramp(t <= 0.0 ? 0.0 : 1.0 / (1.0 + t * 0.1));
    }
    case DBG_VIEW_ROUGHNESS: {
        float r = gbuf_geom[parity][pixel].w;
        return float3(r, r, r);
    }
    case DBG_VIEW_MATID:
        return dbg_id_color(uint(aov_albedo[pixel].w));
    default:
        return filmic_tone_mapping(beauty);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;

    uint slot = tid.y * cam.resolution.x + tid.x;
    float3 raw = path_radiance[slot].xyz;
    float3 color = suppress_fireflies(raw, 50.0);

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

    // Beauty by default; a debug view overrides only the displayed framebuffer.
    // QueueOccupancy is written directly by shade (it needs the live headers),
    // so accumulate leaves it alone by treating it as the beauty default.
    float3 shown = (cam.debug_view == DBG_VIEW_OFF
                    || cam.debug_view == DBG_VIEW_FURNACE
                    || cam.debug_view == DBG_VIEW_QUEUE)
        ? filmic_tone_mapping(next.rgb)
        : wavefront_debug_view(
            tid.xy,
            (pt_push.flags & PT_FLAG_RESTIR_PARITY) != 0u ? 1u : 0u,
            next.rgb);
    framebuffer[coord] = float4(shown, next.a);

    if (dbg_on(slot)) {
        debug_trace[0].header.radiance = raw;
        debug_trace[0].header.clamped = any(color != raw) ? 1u : 0u;
        debug_trace[0].header.accum_rgb = next.rgb;
        debug_trace[0].header.framebuf_rgb = shown;
    }
}
