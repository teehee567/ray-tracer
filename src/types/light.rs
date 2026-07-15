use glam::Vec3;

use super::{AVec3, Af32, Au32};

pub const POINT_LIGHT: u32 = 0;
pub const MESH_LIGHT: u32 = 1;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct EmissiveTri {
    pub tri_index: Au32,
    /// Light-tree leaf holding this triangle (scene/light_tree.rs); the GPU
    /// pmf walk starts here. Repurposed from the never-read mesh_index slot.
    pub leaf_node: Au32,
    pub area: Af32,
    pub power: Af32,
}

/// One light-BVH node; must match LightTreeNode in layouts.slang (64 B).
/// Interior nodes: left/right are child node indices. Leaves: left is
/// u32::MAX and right is the emissive-tri index. parent is u32::MAX at the
/// root. theta_e is pi/2 everywhere (two-sided diffuse) and is not stored.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct LightTreeNode {
    pub aabb_min: [f32; 3],
    pub power: f32,
    pub aabb_max: [f32; 3],
    pub parent: u32,
    pub axis: [f32; 3],
    pub cos_theta_o: f32,
    pub left: u32,
    pub right: u32,
    pub _pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct MeshLightSampler {
    pub tris: Vec<EmissiveTri>,
    /// Un-normalized power CDF. The GPU no longer samples from it (the light
    /// tree replaced that) but still reads the last entry as the bucket's
    /// total power for the top-level light split.
    pub cdf: Vec<f32>,
    pub light_tree: Vec<LightTreeNode>,
    pub total_power: f32,
}

#[repr(C)]
#[repr(align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Light {
    pub position: AVec3,
    pub emission: AVec3,
    pub light_type: Au32,
}

impl Light {
    pub fn point(position: Vec3, emission: Vec3) -> Self {
        Self {
            position: AVec3(position),
            emission: AVec3(emission),
            light_type: Au32(POINT_LIGHT),
        }
    }
}
