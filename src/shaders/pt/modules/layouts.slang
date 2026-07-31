// Byte-exact mirrors of the Rust scene buffers (std430 + 16-B-aligned AVec3,
// see BIGPLAN.md "Byte-layout contract"). Every struct is laid out identically
// under std430 / scalar / structured-buffer rules: explicit padding, float4 in
// place of 16-byte-strided vec3 arrays. Do not reorder fields.

static const uint TEX_NONE = 0xFFFFFFFFu;
static const int LIGHT_POINT = 0;
static const uint INVALID_INDEX = 0xFFFFFFFFu; // path_hit / Hit miss sentinel
static const float INF = 1e30;

struct BvhNode {                // 32 B; amt != 0 => leaf (idx = first tri, amt = count),
    float3 bmin;                //       amt == 0 => children at idx, idx + 1
    uint idx;
    float3 bmax;
    uint amt;
};

struct Material {               // 112 B — the legacy Disney-parameter buffer
    float4 base_color;          // 0   (.w is AVec3 pad garbage — never read)
    float4 emission;            // 16
    float metallic;             // 32
    float roughness;
    float subsurface;
    float anisotropic;
    float specular_tint;        // 48
    float sheen;
    float sheen_tint;
    float clearcoat;
    float clearcoat_roughness;  // 64
    float spec_trans;
    float ior;
    uint shaded_smooth;         // 76 (GLSL bool: compare != 0)
    uint base_color_tex;        // 80 (TEX_NONE = no texture)
    uint metallic_roughness_tex;
    uint normal_tex;
    uint emission_tex;          // 92
    uint alpha_tex;             // 96 (cutout mask: sample .a; TEX_NONE = opaque)
    uint _pad0;                 // 100..112
    uint _pad1;
    uint _pad2;
};

struct Triangle {               // 144 B (vec3[3] has 16-B stride in std430)
    uint material_idx;          // 0
    uint is_sphere;             // 4 (vestigial — ignored)
    uint2 _pad0;                // 8
    float4 vertices[3];         // 16..64  (.xyz)
    float4 normals[3];          // 64..112 (.xyz)
    float2 uvs[3];              // 112..136
    float2 _pad1;               // 136..144
};

struct Light {                  // 48 B
    float4 position;
    float4 emission;
    int light_type;             // LIGHT_POINT; other types sample as point today
    int _pad0;                  // three scalar ints, NOT int3 (int3 would bump
    int _pad1;                  // std430 alignment to 16 and grow the struct)
    int _pad2;
};

struct EmissiveTri {            // 16 B
    uint tri_index;
    uint leaf_node;             // light-tree leaf holding this tri (pmf walk root)
    float area;
    float power;
};

struct LightTreeNode {          // 64 B, mirrors scene/light_tree.rs; SAOH light BVH
    float3 aabb_min;            // (Conty & Kulla / pbrt-v4 BVHLightSampler)
    float power;
    float3 aabb_max;
    uint parent;                // INVALID_INDEX at the root
    float3 axis;                // orientation cone; theta_e == pi/2 (two-sided
    float cos_theta_o;          // diffuse emitters), so it is not stored
    uint left;                  // INVALID_INDEX => leaf
    uint right;                 // leaf: emissive-tri index; else right child
    uint _pad0;
    uint _pad1;
};

struct CameraData {             // matches CameraBufferObject (no arrays => std140 == std430)
    uint2 resolution;
    float2 uv;
    float focal_len;
    float focus_distance;
    float aperture_radius;
    uint frame;
    float4 origin;
    float4x4 rotation;          // glam is column-major — slangc needs -matrix-layout-column-major
    uint max_bounces;           // runtime bounce cap (mega's loop bound)
    uint sampler_mode;          // SAMPLER_PCG / SAMPLER_SOBOL / SAMPLER_SOBOL_BN
    float clamp_direct;         // direct firefly clamp base, 0 = off
    float clamp_indirect;       // indirect firefly clamp base (frame-scaled), 0 = off
    float regularization;       // path-space regularization strength, 0 = off
    uint debug_view;            // DBG_VIEW_* (debug.slang), 0 = off
    uint debug_flags;           // DBG_PROBE / DBG_FURNACE / DBG_FREEZE_FRAME
    uint debug_pixel;           // probe target, y*W + x; 0xFFFFFFFF = none
    uint sample_index;           // monotonic RNG/Sobol index; camera resets frame only
};
