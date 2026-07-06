// Minimal megakernel path tracer — the clean Slang base for the BIGPLAN
// wavefront rewrite. Deliberately simple but correct: Lambertian BSDF only,
// with NEE + MIS, Russian roulette, progressive accumulation, filmic tonemap.
//
// Dropped vs the old GLSL main.comp (returns with OpenPBR / wavefront):
// Disney lobes, spec_trans transmission + Beer–Lambert interior hack
// (spec_trans > 0.5 still passes shadow rays for parity), normal mapping,
// metallic-roughness textures, SAMPLES inner loop, mesh_tests debug counter.
import layouts;
import bindings;
import rng;
import sampling;
import camera;
import bvh;
import lights;
import tonemap;

static const uint MAX_BOUNCES = 24;
static const float EPS = 0.001;

float3 path_trace(Ray primary, inout uint rng_state) {
    float3 radiance = float3(0, 0, 0);
    float3 beta = float3(1, 1, 1); // path throughput
    // Solid-angle pdf of the BSDF sample that produced the current ray;
    // 0 = "camera ray, no competing NEE estimator" MIS sentinel. The
    // wavefront tracer will carry this in path_throughput.w (BIGPLAN §2.6).
    float prev_pdf = 0.0;

    float3 ro = primary.origin;
    float3 rd = primary.direction;

    for (uint bounce = 0; bounce < MAX_BOUNCES; bounce++) {
        Hit hit = trace_closest(ro, rd);

        if (hit.tri == INVALID_INDEX) {
            radiance += beta * skybox.SampleLevel(rd, 0).rgb;
            break;
        }

        // Reconstruct the surface from the compact hit (tri + barycentrics).
        Triangle tri = triangles[hit.tri];
        Material mat = materials[tri.material_idx];
        float3 pos = ro + hit.t * rd;
        float w0 = 1.0 - hit.bary.x - hit.bary.y;

        float3 ns;
        if (mat.shaded_smooth != 0) {
            ns = normalize(tri.normals[0].xyz * w0
                         + tri.normals[1].xyz * hit.bary.x
                         + tri.normals[2].xyz * hit.bary.y);
        } else {
            ns = normalize(cross(tri.vertices[1].xyz - tri.vertices[0].xyz,
                                 tri.vertices[2].xyz - tri.vertices[0].xyz));
        }
        float3 ffnormal = dot(ns, rd) <= 0.0 ? ns : -ns;

        float2 uv = tri.uvs[0] * w0 + tri.uvs[1] * hit.bary.x + tri.uvs[2] * hit.bary.y;

        float3 albedo = mat.base_color.rgb;
        if (mat.base_color_tex != TEX_NONE)
            albedo *= textures[NonUniformResourceIndex(mat.base_color_tex)].SampleLevel(uv, 0).rgb;

        float3 emission = mat.emission.rgb;
        if (mat.emission_tex != TEX_NONE)
            emission *= textures[NonUniformResourceIndex(mat.emission_tex)].SampleLevel(uv, 0).rgb;

        // Emitter hit, MIS-weighted against the NEE strategy below.
        if (any(emission > 0.0)) {
            float mis_w = 1.0;
            if (prev_pdf > 0.0) {
                float l_pdf = light_pdf_for_hit(hit.tri, hit.t, rd);
                if (l_pdf > 0.0)
                    mis_w = power_heuristic(prev_pdf, l_pdf);
            }
            radiance += mis_w * beta * emission;
        }

        // Next-event estimation.
        LightSample ls;
        if (sample_lights(pos, rng_state, ls) && ls.pdf > 0.0) {
            float cos_i = dot(ffnormal, ls.dir);
            if (cos_i > 0.0) {
                float3 f = albedo * INV_PI * cos_i; // Lambertian × cosθ
                float bsdf_pdf = cos_i * INV_PI;
                float mis_w = ls.is_delta ? 1.0 : power_heuristic(ls.pdf, bsdf_pdf);
                if (!trace_occluded(pos + ffnormal * EPS, ls.dir, ls.dist - 2.0 * EPS))
                    radiance += beta * f * ls.radiance * mis_w / ls.pdf;
            }
        }

        // Cosine-sampled Lambertian continuation: f/pdf collapses to albedo.
        float3 t, b;
        onb(ffnormal, t, b);
        float3 local = sample_cosine_hemisphere(rand(rng_state), rand(rng_state));
        if (local.z <= 0.0)
            break;
        float3 wi = to_world(t, b, ffnormal, local);
        beta *= albedo;
        prev_pdf = local.z * INV_PI;

        // Russian roulette after bounce 2.
        if (bounce > 2) {
            float p = clamp(max(beta.r, max(beta.g, beta.b)), 0.05, 0.95);
            if (rand(rng_state) > p)
                break;
            beta /= p;
        }

        ro = pos + ffnormal * EPS;
        rd = wi;
    }

    return radiance;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 tid: SV_DispatchThreadID) {
    if (tid.x >= cam.resolution.x || tid.y >= cam.resolution.y)
        return;

    uint pixel_index = tid.y * cam.resolution.x + tid.x;
    uint rng_state = seed_rng(pixel_index, cam.frame);

    Ray ray = generate_ray(tid.xy, rng_state);
    float3 color = suppress_fireflies(path_trace(ray, rng_state), 5.0);

    int2 coord = int2(tid.xy);
    float4 prev = accumulator[coord];
    float alpha = 1.0 / float(cam.frame + 1);
    float4 next = lerp(prev, float4(color, 1.0), alpha);

    accumulator[coord] = next;
    framebuffer[coord] = float4(filmic_tone_mapping(next.rgb), next.a);
}
