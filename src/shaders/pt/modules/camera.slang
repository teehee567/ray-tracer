// Thin-lens camera ray generation — port of imports/generate_ray.comp.
import bindings;
import rng;
import sampling;

struct Ray {
    float3 origin;
    float3 direction;
};

Ray generate_ray(uint2 pixel, inout uint rng_state) {
    // Scale the virtual camera so the UV plane coincides with the focus plane.
    float2 focus_plane_uv = cam.uv * (cam.focus_distance / cam.focal_len);

    // World-space distance between pixels; Y grows downwards in Vulkan.
    float2 pixel_delta = focus_plane_uv / float2(cam.resolution) * float2(1, -1);

    // Top-left of the focus plane, shifted to the pixel center.
    float3 viewport_origin = float3(-focus_plane_uv.x / 2, focus_plane_uv.y / 2, -cam.focus_distance)
                           + float3(pixel_delta / 2, 0);

    float2 jitter = float2(rand(rng_state), rand(rng_state)) - 0.5; // AA
    float3 pixel_coords = viewport_origin + float3(pixel_delta * (float2(pixel) + jitter), 0);

    float3 aperture_offset = float3(sample_disc(rand(rng_state), rand(rng_state)), 0) * cam.aperture_radius;

    float3x3 rot = (float3x3)cam.rotation;
    Ray ray;
    ray.direction = mul(rot, normalize(pixel_coords - aperture_offset));
    ray.origin = mul(rot, aperture_offset) + cam.origin.xyz;
    return ray;
}
