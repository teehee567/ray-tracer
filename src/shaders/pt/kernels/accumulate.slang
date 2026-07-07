// Wavefront resolve (BIGPLAN §2.8): firefly clamp, progressive running
// average into the rgba32f accumulator, filmic tonemap into the framebuffer.
// Byte-for-byte the megakernel tail — the parity-critical constants live in
// tonemap.slang.
import layouts;
import bindings;
import sampling;
import tonemap;
import queues;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;

    uint slot = tid.y * cam.resolution.x + tid.x;
    float3 color = suppress_fireflies(path_radiance[slot].xyz, 5.0);

    int2 coord = int2(tid.xy);
    float4 prev = accumulator[coord];
    float alpha = 1.0 / float(cam.frame + 1);
    float4 next = lerp(prev, float4(color, 1.0), alpha);

    accumulator[coord] = next;
    framebuffer[coord] = float4(filmic_tone_mapping(next.rgb), next.a);
}
