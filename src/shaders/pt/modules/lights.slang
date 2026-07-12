// Next-event estimation: uniform bucket pick over point lights + the emissive
// mesh set (power-CDF) + the environment (luminance-CDF, env.slang), plus the
// pdfs needed to MIS-weight BSDF emitter/environment hits.
// Simplified port of the light half of imports/disney.comp.
import layouts;
import bindings;
import rng;
import sampling;
import env;

struct LightSample {
    float3 dir;      // surface -> light, normalized
    float dist;
    float3 radiance;
    float pdf;       // solid-angle pdf × selection probability (delta: see below)
    bool is_delta;   // point lights: no competing BSDF estimator, MIS weight 1
};

uint num_point_lights() {
    uint n, stride;
    point_lights.GetDimensions(n, stride);
    return n;
}

uint num_mesh_lights() {
    uint n, stride;
    emissive_tris.GetDimensions(n, stride);
    return n;
}

float3 triangle_emission(Triangle tri, float3 bary) {
    Material mat = materials[tri.material_idx];
    float3 emission = mat.emission.rgb;
    if (mat.emission_tex != TEX_NONE) {
        float2 uv = tri.uvs[0] * bary.x + tri.uvs[1] * bary.y + tri.uvs[2] * bary.z;
        emission *= textures[NonUniformResourceIndex(mat.emission_tex)]
                        .SampleLevel(uv, 0).rgb;
    }
    return emission;
}

// Pick an emissive triangle by power. The CDF is stored un-normalized
// (cdf[last] == total power), so we search against r * total.
//
// The entry count MUST come from emissive_tris (16-B stride, never padded),
// not light_cdf.GetDimensions(): the host's descriptor range is 16-B aligned,
// so a float CDF whose length isn't a multiple of 4 reports extra elements
// and cdf[n - 1] reads undefined padding (total == 0 => pdf inf => no NEE).
uint sample_cdf(float r, out float tri_prob) {
    uint n = num_mesh_lights();
    float total = light_cdf[n - 1];
    float target = r * total;

    uint lo = 0;
    uint hi = n - 1;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (light_cdf[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }

    float prev = lo > 0 ? light_cdf[lo - 1] : 0.0;
    tri_prob = (light_cdf[lo] - prev) / total;
    return lo;
}

// Sample one light for NEE. Returns false when there is nothing to sample
// (no lights, back side of an emitter, degenerate geometry).
bool sample_lights(float3 pos, inout uint rng_state, out LightSample ls) {
    ls.dir = float3(0, 0, 1);
    ls.dist = 0.0;
    ls.radiance = float3(0, 0, 0);
    ls.pdf = 0.0;
    ls.is_delta = false;

    uint n_point = num_point_lights();
    uint n_mesh = num_mesh_lights();
    uint n_env = env_enabled() ? 1u : 0u;
    uint n_total = n_point + n_mesh + n_env;
    if (n_total == 0)
        return false;

    uint pick = min(uint(rand(rng_state) * float(n_total)), n_total - 1);

    // Environment: last bucket. The sample lives at infinity, so dist is the
    // INF sentinel and the shadow ray tests the whole open segment.
    if (pick >= n_point + n_mesh) {
        EnvSample es;
        if (!env_sample(rng_state, es))
            return false;
        ls.dir = es.dir;
        ls.dist = INF;
        ls.radiance = es.radiance;
        ls.pdf = es.pdf / float(n_total);
        ls.is_delta = false;
        return true;
    }

    if (pick < n_point) {
        Light light = point_lights[pick];
        float3 to_light = light.position.xyz - pos;
        float dist_sq = dot(to_light, to_light);
        if (dist_sq <= 0.0)
            return false;

        ls.dist = sqrt(dist_sq);
        ls.dir = to_light / ls.dist;
        ls.radiance = light.emission.xyz;
        ls.is_delta = true;
        // Delta light: fold the 1/r² falloff and the 1/n_total selection
        // probability into the pdf, so contribution = Le / pdf.
        ls.pdf = dist_sq / float(n_total);
        return true;
    }

    // Mesh light: triangle by power CDF, then a uniform point on it.
    float tri_prob;
    uint idx = sample_cdf(rand(rng_state), tri_prob);
    EmissiveTri et = emissive_tris[idx];
    Triangle tri = triangles[et.tri_index];

    float3 w = sample_triangle_bary(rand(rng_state), rand(rng_state));
    float3 light_pos = tri.vertices[0].xyz * w.x
                     + tri.vertices[1].xyz * w.y
                     + tri.vertices[2].xyz * w.z;

    float3 to_light = light_pos - pos;
    ls.dist = length(to_light);
    if (ls.dist <= 0.0)
        return false;
    ls.dir = to_light / ls.dist;

    float3 ln = normalize(cross(tri.vertices[1].xyz - tri.vertices[0].xyz,
                                tri.vertices[2].xyz - tri.vertices[0].xyz));
    float cos_theta = abs(dot(ln, ls.dir));
    if (cos_theta <= 0.0)
        return false;

    ls.radiance = triangle_emission(tri, w);
    if (all(ls.radiance <= 0.0))
        return false;
    ls.is_delta = false;

    // P(this triangle) = P(mesh bucket) * P(triangle | mesh).
    float select_prob = (float(n_mesh) / float(n_total)) * tri_prob;
    ls.pdf = select_prob * (ls.dist * ls.dist) / (et.area * max(cos_theta, 1e-4));
    return true;
}

// Solid-angle pdf that sample_lights would have used to reach the emissive
// triangle a BSDF ray just hit — used to MIS-weight emitter hits. Returns 0
// for surfaces NEE can't sample (so they get full weight). power_i =
// area_i * luminance(emission), matching the CPU CDF build; the area cancels.
float light_pdf_for_hit(uint tri_idx, float3 bary, float hit_dist, float3 ray_dir) {
    uint n_mesh = num_mesh_lights();
    if (n_mesh == 0)
        return 0.0;
    uint n_total = n_mesh + num_point_lights() + (env_enabled() ? 1u : 0u);

    float total_power = light_cdf[n_mesh - 1]; // un-normalized: last == total
    if (total_power <= 0.0)
        return 0.0;

    Triangle tri = triangles[tri_idx];

    float lum = luminance(triangle_emission(tri, bary));
    if (lum <= 0.0)
        return 0.0;

    float3 e1 = tri.vertices[1].xyz - tri.vertices[0].xyz;
    float3 e2 = tri.vertices[2].xyz - tri.vertices[0].xyz;
    float3 ln = cross(e1, e2);
    float area = 0.5 * length(ln);
    if (area <= 0.0)
        return 0.0;
    ln /= 2.0 * area;

    float cos_theta = abs(dot(ln, ray_dir));
    if (cos_theta <= 0.0)
        return 0.0;

    float select_prob = (float(n_mesh) / float(n_total)) * ((area * lum) / total_power);
    return select_prob * (hit_dist * hit_dist) / (area * cos_theta);
}

// Selection-weighted solid-angle pdf sample_lights would have used for a ray
// that escaped to the environment — MIS-weights env hits the same way
// light_pdf_for_hit weights emitter hits. 0 => full weight (no env NEE).
float env_light_pdf(float3 rd) {
    if (!env_enabled())
        return 0.0;
    uint n_total = num_point_lights() + num_mesh_lights() + 1u;
    return env_pdf(rd) / float(n_total);
}
