// Primary-hit surface view for the ReSTIR passes: both kernels re-derive the
// visible surface from path_hit (they run between intersect0 and shade0, so
// path_origin/path_dir still hold the primary rays).
import layouts;
import bindings;
import queues;
import surface;
import openpbr;
import coat;

struct PrimarySurface {
    bool valid;
    float3 pos;
    float t;
    float3 n;        // shading normal, oriented toward the viewer
    float3 wo;
    float3 albedo;   // (1-M)*rho + M*F0 — both are base_color under the legacy adapter
    float rough;     // effective specular roughness (post coat-roughening)
    float metal;
    uint mat_id;
};

PrimarySurface load_primary_surface(uint slot) {
    PrimarySurface ps;
    ps.valid = false;
    ps.pos = float3(0, 0, 0);
    ps.t = 0.0;
    ps.n = float3(0, 0, 1);
    ps.wo = float3(0, 0, 1);
    ps.albedo = float3(0, 0, 0);
    ps.rough = 1.0;
    ps.metal = 0.0;
    ps.mat_id = 0;

    float4 hit = path_hit[slot];
    uint tri = asuint(hit.w);
    if (tri == INVALID_INDEX)
        return ps;

    float3 ro = path_origin[slot].xyz;
    float3 rd = path_dir[slot].xyz;
    SurfaceGeom g;
    OpenPBRSurface s;
    reconstruct_surface(tri, hit.yz, ro, rd, hit.x, g, s);

    ps.pos = g.p;
    ps.t = hit.x;
    ps.wo = -rd;
    ps.n = dot(g.n, rd) <= 0.0 ? g.n : -g.n;
    ps.albedo = s.base_color;
    ps.rough = coat_roughen_base(s.specular_roughness, s.coat_roughness, s.coat_weight);
    ps.metal = s.base_metalness;
    ps.mat_id = triangles[tri].material_idx;
    ps.valid = true;
    return ps;
}
