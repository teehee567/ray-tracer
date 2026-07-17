// Next-event estimation: power-proportional top-level pick over point lights
// + the emissive mesh set (SAOH light tree, light_tree.slang) + the
// environment (luminance-CDF, env.slang), plus the pdfs needed to MIS-weight
// BSDF emitter/environment hits. The tree pmf depends on the shading point,
// so the emitter-hit pdf takes the previous ray origin (from_pos).
import layouts;
import bindings;
import rng;
import sampler;
import sampling;
import env;
import light_tree;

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

// Non-empty buckets never drop below this share, so a dominant sun can't
// starve interior mesh lights (or vice versa).
static const float LIGHT_BUCKET_FLOOR = 0.1;

// Top-level selection probabilities (point lights : mesh tree : environment),
// proportional to total bucket power. Every pdf in this module and the ReSTIR
// candidate generator must use these same values.
//
// The light_cdf total MUST be read at index num_mesh_lights() - 1: the
// descriptor range is 16-B aligned, so GetDimensions over-reports the float
// CDF and the last padded element is undefined (see the old sample_cdf bug).
float3 light_bucket_probs() {
    uint n_point = num_point_lights();
    uint n_mesh = num_mesh_lights();

    float3 w = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < n_point; i++)
        w.x += 4.0 * PI * luminance(point_lights[i].emission.rgb);
    if (n_mesh > 0)
        w.y = PI * light_cdf[n_mesh - 1]; // lum·area total -> one-sided flux
    if (env_enabled()) {
        // lum·steradians scaled by the scene's squared bounding radius (from
        // the scene BVH root) so it is commensurate with mesh flux — pbrt's
        // infinite-light power convention
        uint nb, sb;
        bvh_nodes.GetDimensions(nb, sb);
        float r2 = 1.0;
        if (nb > 0) {
            float3 he = 0.5 * (bvh_nodes[0].bmax - bvh_nodes[0].bmin);
            r2 = max(dot(he, he), 1e-4);
        }
        w.z = PI * env_cdf[ENV_CDF_ENTRIES - 1] * r2;
    }

    float total = w.x + w.y + w.z;
    if (total <= 0.0)
        return float3(0.0, 0.0, 0.0);
    float3 p = w / total;
    p.x = w.x > 0.0 ? max(p.x, LIGHT_BUCKET_FLOOR) : 0.0;
    p.y = w.y > 0.0 ? max(p.y, LIGHT_BUCKET_FLOOR) : 0.0;
    p.z = w.z > 0.0 ? max(p.z, LIGHT_BUCKET_FLOOR) : 0.0;
    return p / (p.x + p.y + p.z);
}

// Sample one light for NEE. Returns false when there is nothing to sample
// (no lights, back side of an emitter, degenerate geometry).
//
// Low-discrepancy modes rescale the stratified bucket pick into the
// sub-selection (point index / env CDF / tree descent seed) so the whole
// discrete choice costs one dimension; PCG mode draws fresh randoms exactly
// like the pre-sampler renderer (bit-exact stream). No ternaries around the
// draws: both sides of ?: may be evaluated, which would double-draw.
bool sample_lights(float3 pos, inout PathSampler sp, out LightSample ls) {
    ls.dir = float3(0, 0, 1);
    ls.dist = 0.0;
    ls.radiance = float3(0, 0, 0);
    ls.pdf = 0.0;
    ls.is_delta = false;

    float3 probs = light_bucket_probs();
    if (probs.x + probs.y + probs.z <= 0.0)
        return false;

    bool ld = sp.mode != SAMPLER_PCG;
    float pick = sample_1d(sp, SLOT_NEE_SELECT);

    if (pick < probs.x) {
        uint n_point = num_point_lights();
        float u_sel;
        if (ld)
            u_sel = min(pick / probs.x, ONE_MINUS_EPS);
        else
            u_sel = rand(sp.pcg);
        uint i = min(uint(u_sel * float(n_point)), n_point - 1);
        Light light = point_lights[i];
        float3 to_light = light.position.xyz - pos;
        float dist_sq = dot(to_light, to_light);
        if (dist_sq <= 0.0)
            return false;

        ls.dist = sqrt(dist_sq);
        ls.dir = to_light / ls.dist;
        ls.radiance = light.emission.xyz;
        ls.is_delta = true;
        // Delta light: fold the 1/r² falloff and the selection probability
        // into the pdf, so contribution = Le / pdf.
        ls.pdf = dist_sq * probs.x / float(n_point);
        return true;
    }

    if (pick >= probs.x + probs.y) {
        // Environment: the sample lives at infinity, so dist is the INF
        // sentinel and the shadow ray tests the whole open segment.
        float u_sel;
        float2 uv;
        if (ld) {
            u_sel = min((pick - probs.x - probs.y) / probs.z, ONE_MINUS_EPS);
            uv = sample_2d(sp, SLOT_NEE_POS);
        } else {
            u_sel = rand(sp.pcg);
            uv = float2(rand(sp.pcg), rand(sp.pcg));
        }
        EnvSample es;
        if (!env_sample(u_sel, uv, es))
            return false;
        ls.dir = es.dir;
        ls.dist = INF;
        ls.radiance = es.radiance;
        ls.pdf = es.pdf * probs.z;
        ls.is_delta = false;
        return ls.pdf > 0.0;
    }

    // Mesh light: triangle by tree descent, then a uniform point on it.
    float u_tree = 0.0;
    if (ld)
        u_tree = min((pick - probs.x) / probs.y, ONE_MINUS_EPS);
    uint e_idx;
    float pmf;
    if (!light_tree_sample(pos, u_tree, sp, e_idx, pmf) || pmf <= 0.0)
        return false;
    EmissiveTri et = emissive_tris[e_idx];
    Triangle tri = triangles[et.tri_index];

    float2 uv_bary;
    if (ld)
        uv_bary = sample_2d(sp, SLOT_NEE_POS);
    else
        uv_bary = float2(rand(sp.pcg), rand(sp.pcg));
    float3 w = sample_triangle_bary(uv_bary.x, uv_bary.y);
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

    // P(this triangle) = P(mesh bucket) * P(triangle | tree, pos).
    float select_prob = probs.y * pmf;
    ls.pdf = select_prob * (ls.dist * ls.dist) / (et.area * max(cos_theta, 1e-4));
    return true;
}

// Solid-angle pdf that sample_lights would have used to reach the emissive
// triangle a BSDF ray just hit — used to MIS-weight emitter hits. Returns 0
// for surfaces NEE can't sample (so they get full weight). The tree pick
// probability depends on the vertex NEE ran from, so callers pass the origin
// of the ray that hit the emitter (from_pos).
float light_pdf_for_hit(uint tri_idx, float hit_dist, float3 ray_dir, float3 from_pos) {
    if (num_mesh_lights() == 0)
        return 0.0;
    float3 probs = light_bucket_probs();
    if (probs.y <= 0.0)
        return 0.0;

    uint e_idx = emissive_index_for_tri(tri_idx);
    if (e_idx == INVALID_INDEX)
        return 0.0;
    float pmf = light_tree_pmf(e_idx, from_pos);
    if (pmf <= 0.0)
        return 0.0;

    EmissiveTri et = emissive_tris[e_idx];
    Triangle tri = triangles[tri_idx];
    float3 ln = normalize(cross(tri.vertices[1].xyz - tri.vertices[0].xyz,
                                tri.vertices[2].xyz - tri.vertices[0].xyz));
    float cos_theta = abs(dot(ln, ray_dir));
    if (cos_theta <= 0.0)
        return 0.0;

    return probs.y * pmf * (hit_dist * hit_dist) / (et.area * max(cos_theta, 1e-4));
}

// Selection-weighted solid-angle pdf sample_lights would have used for a ray
// that escaped to the environment — MIS-weights env hits the same way
// light_pdf_for_hit weights emitter hits. 0 => full weight (no env NEE).
float env_light_pdf(float3 rd) {
    if (!env_enabled())
        return 0.0;
    float3 probs = light_bucket_probs();
    if (probs.z <= 0.0)
        return 0.0;
    return env_pdf(rd) * probs.z;
}
