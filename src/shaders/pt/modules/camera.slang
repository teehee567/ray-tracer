// Thin-lens camera ray generation — port of imports/generate_ray.comp.
import bindings;
import rng;
import sampler;
import sampling;

struct Ray {
    float3 origin;
    float3 direction;
};

Ray generate_ray(uint2 pixel, inout PathSampler sp) {
    // Scale the virtual camera so the UV plane coincides with the focus plane.
    float2 focus_plane_uv = cam.uv * (cam.focus_distance / cam.focal_len);

    // World-space distance between pixels; Y grows downwards in Vulkan.
    float2 pixel_delta = focus_plane_uv / float2(cam.resolution) * float2(1, -1);

    // Top-left of the focus plane, shifted to the pixel center.
    float3 viewport_origin = float3(-focus_plane_uv.x / 2, focus_plane_uv.y / 2, -cam.focus_distance)
                           + float3(pixel_delta / 2, 0);

    float2 jitter = sample_camera_2d(sp, DIM_CAMERA_AA) - 0.5; // AA
    float3 pixel_coords = viewport_origin + float3(pixel_delta * (float2(pixel) + jitter), 0);

    float2 lens = sample_camera_2d(sp, DIM_CAMERA_LENS);
    float3 aperture_offset = float3(sample_disc(lens.x, lens.y), 0) * cam.aperture_radius;

    float3x3 rot = (float3x3)cam.rotation;
    Ray ray;
    ray.direction = mul(rot, normalize(pixel_coords - aperture_offset));
    ray.origin = mul(rot, aperture_offset) + cam.origin.xyz;
    return ray;
}

// Inverse of generate_ray's viewport mapping for an arbitrary camera pose —
// ReSTIR temporal reprojection (BIGPLAN Phase 4). Pinhole approximation:
// aperture and jitter ignored; intrinsics (uv/focal/resolution) are assumed
// unchanged between frames. Returns the fractional pixel coordinate; false
// when the point is behind the camera or outside the viewport.
bool reproject_pixel(float3 pos_world, float3 origin, float4x4 rotation, out float2 pixel) {
    pixel = float2(0, 0);
    float3x3 rot = (float3x3)rotation;
    // orthonormal rotation: transpose == inverse
    float3 l = mul(transpose(rot), pos_world - origin);
    if (l.z >= -1e-6)
        return false; // camera looks down -z

    // scale onto the focus plane (z = -focus_distance), matching generate_ray
    float3 p = l * (cam.focus_distance / -l.z);

    float2 focus_plane_uv = cam.uv * (cam.focus_distance / cam.focal_len);
    float2 pixel_delta = focus_plane_uv / float2(cam.resolution) * float2(1, -1);
    float2 vp_origin = float2(-focus_plane_uv.x / 2, focus_plane_uv.y / 2) + pixel_delta / 2;

    pixel = (p.xy - vp_origin) / pixel_delta;
    return all(pixel >= 0.0)
        && pixel.x < float(cam.resolution.x)
        && pixel.y < float(cam.resolution.y);
}
