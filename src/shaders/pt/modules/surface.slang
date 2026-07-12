// Surface reconstruction at the shading site (BIGPLAN §3.3): barycentric
// N/UV interpolation, TBN from UV derivatives, normal mapping, texture
// staging, legacy-material fetch -> (SurfaceGeom, OpenPBRSurface).
// Used by both the megakernel and the wavefront shade kernel; intersect
// hands over only (t, bary, tri).
import layouts;
import bindings;
import sampling;
import openpbr;

float3 bary_weights(float2 bary) {
    return float3(1.0 - bary.x - bary.y, bary.x, bary.y);
}

// Tangent frame from triangle edges and UV deltas; ONB fallback for
// degenerate UVs. t/b are orthonormalized against n.
void build_tbn(Triangle tri, float3 n, out float3 t, out float3 b) {
    float3 e1 = tri.vertices[1].xyz - tri.vertices[0].xyz;
    float3 e2 = tri.vertices[2].xyz - tri.vertices[0].xyz;
    float2 duv1 = tri.uvs[1] - tri.uvs[0];
    float2 duv2 = tri.uvs[2] - tri.uvs[0];

    float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) > 1e-8) {
        float3 tangent = (e1 * duv2.y - e2 * duv1.y) / det;
        // Gram-Schmidt against the shading normal
        tangent -= n * dot(n, tangent);
        float len = length(tangent);
        if (len > 1e-6) {
            t = tangent / len;
            b = cross(n, t);
            return;
        }
    }
    onb(n, t, b);
}

// Reconstructs geometry + material at a compact hit. All textures are
// sampled at LOD 0 (documented shimmer risk; ray cones are future work).
void reconstruct_surface(uint tri_idx, float2 bary, float3 ro, float3 rd, float t_hit,
                         out SurfaceGeom g, out OpenPBRSurface s) {
    Triangle tri = triangles[tri_idx];
    Material mat = materials[tri.material_idx];
    float3 w = bary_weights(bary);

    g.p = ro + t_hit * rd;
    g.uv = tri.uvs[0] * w.x + tri.uvs[1] * w.y + tri.uvs[2] * w.z;

    float3 face_n = normalize(cross(tri.vertices[1].xyz - tri.vertices[0].xyz,
                                    tri.vertices[2].xyz - tri.vertices[0].xyz));
    g.ng = face_n;
    g.backface = dot(face_n, rd) > 0.0;

    float3 ns = mat.shaded_smooth != 0
        ? normalize(tri.normals[0].xyz * w.x + tri.normals[1].xyz * w.y + tri.normals[2].xyz * w.z)
        : face_n;

    build_tbn(tri, ns, g.t, g.b);
    g.n = ns;

    // texture staging (before the adapter so it sees final legacy values)
    float3 base_color = mat.base_color.rgb;
    if (mat.base_color_tex != TEX_NONE)
        base_color *= textures[NonUniformResourceIndex(mat.base_color_tex)]
                          .SampleLevel(g.uv, 0).rgb;

    float metallic = mat.metallic;
    float roughness = mat.roughness;
    if (mat.metallic_roughness_tex != TEX_NONE) {
        // glTF convention: g = roughness, b = metallic
        float4 mr = textures[NonUniformResourceIndex(mat.metallic_roughness_tex)]
                        .SampleLevel(g.uv, 0);
        roughness *= mr.g;
        metallic *= mr.b;
    }

    float3 emission = mat.emission.rgb;
    if (mat.emission_tex != TEX_NONE)
        emission *= textures[NonUniformResourceIndex(mat.emission_tex)]
                        .SampleLevel(g.uv, 0).rgb;

    if (mat.normal_tex != TEX_NONE) {
        float3 n_ts = textures[NonUniformResourceIndex(mat.normal_tex)]
                          .SampleLevel(g.uv, 0).rgb * 2.0 - 1.0;
        float3 n_mapped = normalize(n_ts.x * g.t + n_ts.y * g.b + n_ts.z * g.n);
        g.n = n_mapped;
        // re-orthonormalize the frame around the mapped normal
        g.t = normalize(g.t - g.n * dot(g.n, g.t));
        g.b = cross(g.n, g.t);
    }

    s = openpbr_from_legacy(mat, base_color, metallic, roughness, emission);

    // Cutout mask (pbrt "texture alpha"): alpha is stored linear even in
    // sRGB-format textures, so .a is the mask value as authored.
    if (mat.alpha_tex != TEX_NONE)
        s.geometry_opacity = textures[NonUniformResourceIndex(mat.alpha_tex)]
                                 .SampleLevel(g.uv, 0).a;
}
