use crate::{accelerators::bvh::BvhNode, scene::TextureData};

mod camera_buffer_obj;
pub use camera_buffer_obj::*;

mod aligned;
pub use aligned::*;

mod material;
pub use material::*;

mod triangle;
pub use triangle::*;

mod light;
pub use light::*;

mod debug_probe;
pub use debug_probe::*;

#[derive(Clone, Default)]
pub struct SceneComponents {
    pub camera: CameraBufferObject,
    pub bvh: Vec<BvhNode>,
    pub materials: Vec<Material>,
    pub triangles: Vec<Triangle>,
    pub textures: Vec<TextureData>,
    pub skybox: TextureData,
    pub lights: Vec<Light>,
    pub mesh_light_sampler: MeshLightSampler,
    /// Unnormalized luminance CDF over a fixed 6 x S x S downsampling of the
    /// skybox, solid-angle weighted (Scene::build_env_sampler). The GPU
    /// importance-samples the environment from this; all-zero disables it.
    pub env_light_cdf: Vec<f32>,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct Sphere {
    center: AVec3,
    radius: Af32,
}
