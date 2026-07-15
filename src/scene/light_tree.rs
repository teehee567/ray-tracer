//! Light BVH over the emissive-triangle set — the Conty & Kulla SAOH build
//! (pbrt-v4's BVHLightSampler): every node stores its bounds, a merged
//! orientation cone and total power; the GPU picks one triangle per NEE by
//! stochastic root-to-leaf descent (light_tree.slang) and recovers the same
//! pmf bottom-up through parent links when a BSDF ray hits an emitter.
//!
//! Leaves hold exactly one emissive triangle; a tree over N lights is
//! 2N - 1 nodes with the root at index 0, parents always before children.
//! All mesh emitters are two-sided (triangle_emission uses |cos|), so the
//! per-triangle cone is [normal, theta_o = 0] and the GPU importance takes
//! |axis . w|; the emission falloff theta_e is pi/2 everywhere and is not
//! stored.

use std::f32::consts::{FRAC_PI_2, PI};

use glam::{Quat, Vec3};

use crate::{EmissiveTri, LightTreeNode, Triangle};

pub const INVALID: u32 = u32::MAX;

const N_BUCKETS: usize = 12;
/// Past this depth splits fall back to equal counts, bounding both the host
/// recursion and the shader's traversal loop (guarded at 256 iterations).
const MAX_SAOH_DEPTH: u32 = 60;

struct BuildLight {
    e_idx: u32,
    bmin: Vec3,
    bmax: Vec3,
    centroid: Vec3,
    axis: Vec3,
    power: f32,
}

/// Bounds + orientation cone + power of a cluster (pbrt's LightBounds).
#[derive(Clone, Copy)]
struct LightBounds {
    bmin: Vec3,
    bmax: Vec3,
    axis: Vec3,
    cos_o: f32,
    power: f32,
}

impl LightBounds {
    const EMPTY: Self = Self {
        bmin: Vec3::splat(f32::INFINITY),
        bmax: Vec3::splat(f32::NEG_INFINITY),
        axis: Vec3::Z,
        cos_o: 1.0,
        power: 0.0,
    };

    fn is_empty(&self) -> bool {
        self.power <= 0.0
    }

    fn from_light(l: &BuildLight) -> Self {
        Self {
            bmin: l.bmin,
            bmax: l.bmax,
            axis: l.axis,
            cos_o: 1.0,
            power: l.power,
        }
    }

    fn union(a: &Self, b: &Self) -> Self {
        if a.is_empty() {
            return *b;
        }
        if b.is_empty() {
            return *a;
        }
        let (axis, cos_o) = cone_union((a.axis, a.cos_o), (b.axis, b.cos_o));
        Self {
            bmin: a.bmin.min(b.bmin),
            bmax: a.bmax.max(b.bmax),
            axis,
            cos_o,
            power: a.power + b.power,
        }
    }

    fn surface_area(&self) -> f32 {
        let d = (self.bmax - self.bmin).max(Vec3::ZERO);
        2.0 * (d.x * d.y + d.y * d.z + d.z * d.x)
    }

    /// SAOH split cost (pbrt-v4 EvaluateCost): power x cone solid-angle
    /// measure x surface area, regularized by Kr against thin slabs.
    fn cost(&self, parent_diag: Vec3, dim: usize) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let kr = parent_diag.max_element() / parent_diag[dim].max(1e-12);
        self.power * m_omega(self.cos_o) * kr * self.surface_area()
    }
}

/// Solid-angle measure of the cone's emission coverage with theta_e = pi/2
/// (pbrt-v4, eq. from Conty & Kulla).
fn m_omega(cos_o: f32) -> f32 {
    let cos_o = cos_o.clamp(-1.0, 1.0);
    let theta_o = cos_o.acos();
    let theta_w = (theta_o + FRAC_PI_2).min(PI);
    let sin_o = (1.0 - cos_o * cos_o).max(0.0).sqrt();
    2.0 * PI * (1.0 - cos_o)
        + FRAC_PI_2
            * (2.0 * theta_w * sin_o - (theta_o - 2.0 * theta_w).cos() - 2.0 * theta_o * sin_o
                + cos_o)
}

/// Smallest cone covering both cones (pbrt's DirectionCone::Union).
fn cone_union(a: (Vec3, f32), b: (Vec3, f32)) -> (Vec3, f32) {
    let theta_a = a.1.clamp(-1.0, 1.0).acos();
    let theta_b = b.1.clamp(-1.0, 1.0).acos();
    let theta_d = a.0.dot(b.0).clamp(-1.0, 1.0).acos();
    if (theta_d + theta_b).min(PI) <= theta_a {
        return a; // a already covers b
    }
    if (theta_d + theta_a).min(PI) <= theta_b {
        return b;
    }
    let theta_o = (theta_a + theta_d + theta_b) * 0.5;
    if theta_o >= PI {
        return (a.0, -1.0); // full sphere
    }
    let rot_axis = a.0.cross(b.0);
    if rot_axis.length_squared() < 1e-12 {
        // parallel handled above; antiparallel has no unique rotation plane
        return (a.0, -1.0);
    }
    let w = Quat::from_axis_angle(rot_axis.normalize(), theta_o - theta_a) * a.0;
    (w.normalize(), theta_o.cos())
}

/// Builds the tree. Returns the flattened nodes and, per emissive-tri index,
/// the leaf node holding it (stored into EmissiveTri.leaf_node by the caller
/// so the GPU pmf walk can start at the right leaf).
pub fn build_light_tree(
    tris: &[EmissiveTri],
    triangles: &[Triangle],
) -> (Vec<LightTreeNode>, Vec<u32>) {
    if tris.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut lights: Vec<BuildLight> = tris
        .iter()
        .enumerate()
        .map(|(e_idx, et)| {
            let tri = &triangles[et.tri_index.0 as usize];
            let (v0, v1, v2) = (tri.vertices[0].0, tri.vertices[1].0, tri.vertices[2].0);
            let bmin = v0.min(v1).min(v2);
            let bmax = v0.max(v1).max(v2);
            // area > 0 is guaranteed by build_lights, so the normal is finite
            let axis = (v1 - v0).cross(v2 - v0).normalize();
            BuildLight {
                e_idx: e_idx as u32,
                bmin,
                bmax,
                centroid: 0.5 * (bmin + bmax),
                axis,
                power: et.power.0,
            }
        })
        .collect();

    let mut nodes = Vec::with_capacity(2 * tris.len() - 1);
    let mut leaf_of = vec![INVALID; tris.len()];
    build_node(&mut lights, INVALID, 0, &mut nodes, &mut leaf_of);
    (nodes, leaf_of)
}

fn build_node(
    lights: &mut [BuildLight],
    parent: u32,
    depth: u32,
    nodes: &mut Vec<LightTreeNode>,
    leaf_of: &mut [u32],
) -> u32 {
    let idx = nodes.len() as u32;
    nodes.push(LightTreeNode::default());

    let mut lb = LightBounds::EMPTY;
    for l in lights.iter() {
        lb = LightBounds::union(&lb, &LightBounds::from_light(l));
    }
    {
        let n = &mut nodes[idx as usize];
        n.aabb_min = lb.bmin.to_array();
        n.power = lb.power;
        n.aabb_max = lb.bmax.to_array();
        n.parent = parent;
        n.axis = lb.axis.to_array();
        n.cos_theta_o = lb.cos_o;
    }

    if lights.len() == 1 {
        nodes[idx as usize].left = INVALID;
        nodes[idx as usize].right = lights[0].e_idx;
        leaf_of[lights[0].e_idx as usize] = idx;
        return idx;
    }

    let mut cmin = Vec3::splat(f32::INFINITY);
    let mut cmax = Vec3::splat(f32::NEG_INFINITY);
    for l in lights.iter() {
        cmin = cmin.min(l.centroid);
        cmax = cmax.max(l.centroid);
    }
    let parent_diag = (lb.bmax - lb.bmin).max(Vec3::ZERO);

    // best (dim, last bucket on the left side) over the SAOH sweep
    let mut best: Option<(usize, usize, f32)> = None;
    if depth < MAX_SAOH_DEPTH {
        for dim in 0..3 {
            let extent = cmax[dim] - cmin[dim];
            if extent <= 1e-12 {
                continue;
            }
            let mut buckets = [LightBounds::EMPTY; N_BUCKETS];
            for l in lights.iter() {
                let b = bucket_of(l.centroid[dim], cmin[dim], extent);
                buckets[b] = LightBounds::union(&buckets[b], &LightBounds::from_light(l));
            }
            for split in 0..N_BUCKETS - 1 {
                let mut left = LightBounds::EMPTY;
                let mut right = LightBounds::EMPTY;
                for (b, bucket) in buckets.iter().enumerate() {
                    if b <= split {
                        left = LightBounds::union(&left, bucket);
                    } else {
                        right = LightBounds::union(&right, bucket);
                    }
                }
                if left.is_empty() || right.is_empty() {
                    continue;
                }
                let cost = left.cost(parent_diag, dim) + right.cost(parent_diag, dim);
                if cost.is_finite() && best.map_or(true, |(_, _, c)| cost < c) {
                    best = Some((dim, split, cost));
                }
            }
        }
    }

    let mid = match best {
        Some((dim, split, _)) => {
            let extent = cmax[dim] - cmin[dim];
            let m = partition(lights, |l| {
                bucket_of(l.centroid[dim], cmin[dim], extent) <= split
            });
            debug_assert!(m > 0 && m < lights.len());
            m
        }
        None => {
            // identical centroids or depth cap: equal counts along the
            // longest centroid axis keeps the tree balanced
            let d = cmax - cmin;
            let dim = if d.x >= d.y && d.x >= d.z {
                0
            } else if d.y >= d.z {
                1
            } else {
                2
            };
            let m = lights.len() / 2;
            lights.select_nth_unstable_by(m, |a, b| {
                a.centroid[dim].total_cmp(&b.centroid[dim])
            });
            m
        }
    };

    let (l_half, r_half) = lights.split_at_mut(mid);
    let left = build_node(l_half, idx, depth + 1, nodes, leaf_of);
    let right = build_node(r_half, idx, depth + 1, nodes, leaf_of);
    nodes[idx as usize].left = left;
    nodes[idx as usize].right = right;
    idx
}

fn bucket_of(c: f32, min: f32, extent: f32) -> usize {
    (((c - min) / extent * N_BUCKETS as f32) as usize).min(N_BUCKETS - 1)
}

/// In-place stable-order-free partition; returns the first false index.
fn partition<T>(items: &mut [T], pred: impl Fn(&T) -> bool) -> usize {
    let mut mid = 0;
    for i in 0..items.len() {
        if pred(&items[i]) {
            items.swap(i, mid);
            mid += 1;
        }
    }
    mid
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AVec2, AVec3, Af32, Au32};

    fn quad_tris(offset: Vec3, emission_power: f32) -> (Vec<Triangle>, Vec<EmissiveTri>) {
        // one unit right triangle per call, facing +Z
        let tri = Triangle {
            material_index: Au32(0),
            is_sphere: Au32(0),
            vertices: [
                AVec3(offset),
                AVec3(offset + Vec3::X),
                AVec3(offset + Vec3::Y),
            ],
            normals: [AVec3(Vec3::Z); 3],
            uvs: [AVec2(glam::Vec2::ZERO); 3],
        };
        let et = EmissiveTri {
            tri_index: Au32(0),
            leaf_node: Au32(0),
            area: Af32(0.5),
            power: Af32(emission_power),
        };
        (vec![tri], vec![et])
    }

    #[test]
    fn tree_invariants() {
        // a grid of emitters with varying power
        let mut triangles = Vec::new();
        let mut tris = Vec::new();
        for i in 0..37u32 {
            let (t, mut e) = quad_tris(
                Vec3::new((i % 7) as f32 * 3.0, (i / 7) as f32 * 2.0, (i % 3) as f32),
                1.0 + i as f32,
            );
            e[0].tri_index = Au32(triangles.len() as u32);
            triangles.extend(t);
            tris.extend(e);
        }

        let (nodes, leaf_of) = build_light_tree(&tris, &triangles);
        assert_eq!(nodes.len(), 2 * tris.len() - 1);
        assert_eq!(leaf_of.len(), tris.len());

        // every emissive tri maps to a leaf that points back at it
        for (e_idx, &leaf) in leaf_of.iter().enumerate() {
            let n = &nodes[leaf as usize];
            assert_eq!(n.left, INVALID);
            assert_eq!(n.right as usize, e_idx);
        }

        // parents precede children and child->parent links are consistent;
        // interior power equals the sum of its children
        let total: f32 = tris.iter().map(|t| t.power.0).sum();
        assert!((nodes[0].power - total).abs() <= total * 1e-4);
        assert_eq!(nodes[0].parent, INVALID);
        for (i, n) in nodes.iter().enumerate() {
            if n.left == INVALID {
                continue;
            }
            for child in [n.left, n.right] {
                assert!(child as usize > i);
                assert_eq!(nodes[child as usize].parent as usize, i);
            }
            let sum = nodes[n.left as usize].power + nodes[n.right as usize].power;
            assert!((n.power - sum).abs() <= sum * 1e-4);
            assert!(n.cos_theta_o <= 1.0 && n.cos_theta_o >= -1.0);
        }
    }
}
