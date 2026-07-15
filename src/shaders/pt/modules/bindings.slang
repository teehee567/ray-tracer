// Descriptor set 0 — the existing scene set, same slots as the GLSL main.comp.
// Host touchpoint when linking: the accumulator image (binding 4) must move
// from rgba8 to rgba32f (BIGPLAN Phase 0 prerequisite).
import layouts;

[[vk::binding(0, 0)]] ConstantBuffer<CameraData> cam;
[[vk::binding(1, 0)]] StructuredBuffer<BvhNode> bvh_nodes;
[[vk::binding(2, 0)]] StructuredBuffer<Material> materials;
[[vk::binding(3, 0)]] StructuredBuffer<Triangle> triangles;
[[vk::binding(4, 0)]] [format("rgba32f")] RWTexture2D<float4> accumulator;
[[vk::binding(5, 0)]] [format("rgba8")] RWTexture2D<float4> framebuffer;
[[vk::binding(6, 0)]] Sampler2D textures[];
[[vk::binding(7, 0)]] SamplerCube skybox;
[[vk::binding(8, 0)]] StructuredBuffer<Light> point_lights;
[[vk::binding(9, 0)]] StructuredBuffer<EmissiveTri> emissive_tris;
[[vk::binding(10, 0)]] StructuredBuffer<float> light_cdf;
// Fixed 6 * ENV_CDF_FACE_SIZE^2 entries (env.slang) — the constant length
// sidesteps the light_cdf GetDimensions padding trap.
[[vk::binding(11, 0)]] StructuredBuffer<float> env_cdf;
// SAOH light BVH over the emissive set (light_tree.slang); root at 0.
[[vk::binding(12, 0)]] StructuredBuffer<LightTreeNode> light_tree;
