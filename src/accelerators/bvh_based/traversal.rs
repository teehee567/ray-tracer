//! CPU closest-hit queries over the renderer's flattened binary BVH.
//!
//! Uses the same triangle ordering as the builder. The interval and triangle
//! tests use double precision like the HQ builder's hit-parity tests. Only
//! triangle geometry is supported, as in the software path-tracing shader.

use glam::{DVec2, DVec3};
use rayon::prelude::*;

use super::bvh::BvhNode;
use crate::Triangle;

#[derive(Clone, Copy, Debug)]
pub struct TraceRay {
    pub origin: DVec3,
    /// Does not need to be normalized.
    pub direction: DVec3,
}

// At most one postponed sibling per level, with root at depth zero.
const MAX_DEPTH: usize = 64;
type Stack = [(usize, f64); MAX_DEPTH];

/// Return the smallest positive `t` in `origin + t * direction`, or infinity
/// on a miss. Supply the reordered triangles belonging to this BVH.
pub fn closest_hit(nodes: &[BvhNode], tris: &[Triangle], ray: TraceRay) -> f64 {
    trace(nodes, tris, ray, &mut [(0, 0.0); MAX_DEPTH])
}

/// Trace independent rays in parallel, storing the results in input order.
/// The output slice must have the same length as the ray slice.
pub fn closest_hits(
    nodes: &[BvhNode],
    tris: &[Triangle],
    rays: &[TraceRay],
    distances: &mut [f64],
) {
    assert_eq!(rays.len(), distances.len());
    // Reuse a fixed stack within a chunk and keep consecutive writes together.
    let batch = |input: &[TraceRay], out: &mut [f64]| {
        let mut stack = [(0, 0.0); MAX_DEPTH];
        for (&ray, value) in input.iter().zip(out) {
            *value = trace(nodes, tris, ray, &mut stack);
        }
    };
    const CHUNK: usize = 64;
    if rays.len() <= CHUNK {
        batch(rays, distances);
    } else {
        rays.par_chunks(CHUNK)
            .zip(distances.par_chunks_mut(CHUNK))
            .for_each(|(input, out)| batch(input, out));
    }
}

#[inline]
fn trace(nodes: &[BvhNode], tris: &[Triangle], ray: TraceRay, stack: &mut Stack) -> f64 {
    // The legacy builder returns an inverted interior root pointing at itself
    // for an empty scene. Valid interior nodes always have a nonzero child id.
    if nodes.is_empty() || tris.is_empty() || (!nodes[0].is_leaf() && nodes[0].idx() == 0) {
        return f64::INFINITY;
    }
    let inv = ray.direction.recip();
    if inv.is_finite() {
        walk::<false>(nodes, tris, ray, inv, stack)
    } else {
        walk::<true>(nodes, tris, ray, inv, stack)
    }
}

fn walk<const SPECIAL: bool>(
    nodes: &[BvhNode],
    tris: &[Triangle],
    ray: TraceRay,
    inv: DVec3,
    stack: &mut Stack,
) -> f64 {
    let mut best = f64::INFINITY;
    let mut current = 0;
    let mut sp = 0;
    'visit: loop {
        let node = &nodes[current];
        let first = node.idx() as usize;
        if node.is_leaf() {
            for tri in &tris[first..first + node.amt() as usize] {
                let t = triangle_hit(tri, ray);
                if t > 0.0 && t < best {
                    best = t;
                }
            }
        } else {
            let entries = child_entries::<SPECIAL>(&nodes[first], &nodes[first + 1], ray, inv);
            let (near, far, next, deferred) = if entries.x < entries.y {
                (entries.x, entries.y, first, first + 1)
            } else {
                (entries.y, entries.x, first + 1, first)
            };
            if near < best {
                if far < best {
                    stack[sp] = (deferred, far);
                    sp += 1;
                }
                current = next;
                continue;
            }
        }
        // A near hit can invalidate several queued nodes at once. Compare
        // cached entry distances before touching their bounds or triangles.
        while sp > 0 {
            sp -= 1;
            let (id, entry) = stack[sp];
            if entry < best {
                current = id;
                continue 'visit;
            }
        }
        return best;
    }
}

// Evaluate both siblings together. Each two-lane value holds the left and
// right child respectively. Normal rays need no divisions in the node loop.
#[inline(always)]
fn child_entries<const SPECIAL: bool>(
    left: &BvhNode,
    right: &BvhNode,
    ray: TraceRay,
    inv: DVec3,
) -> DVec2 {
    let mut near = DVec2::NEG_INFINITY;
    let mut far = DVec2::INFINITY;
    let (lmin, lmax) = (left.min(), left.max());
    let (rmin, rmax) = (right.min(), right.max());
    for axis in 0..3 {
        let lo = DVec2::new(lmin[axis] as f64, rmin[axis] as f64) - ray.origin[axis];
        let hi = DVec2::new(lmax[axis] as f64, rmax[axis] as f64) - ray.origin[axis];
        let (x, y) = if SPECIAL && !inv[axis].is_finite() {
            let d = ray.direction[axis];
            if d == 0.0 {
                // Closed slabs include a parallel ray exactly on a box face.
                let outside = lo.cmpgt(DVec2::ZERO) | hi.cmplt(DVec2::ZERO);
                far = DVec2::select(outside, DVec2::NEG_INFINITY, far);
                continue;
            }
            // Tiny nonzero directions can overflow their reciprocal.
            (lo / d, hi / d)
        } else {
            (lo * inv[axis], hi * inv[axis])
        };
        // Round outward like the HQ reference, allowing two additional ulps
        // for the rounded reciprocal and multiply.
        let error = x.abs().max(y.abs()) * (18.0 * f64::EPSILON);
        near = near.max(x.min(y) - error);
        far = far.min(x.max(y) + error);
    }
    let valid = near.cmple(far) & far.cmpgt(DVec2::ZERO);
    DVec2::select(valid, near, DVec2::INFINITY)
}

#[inline]
fn triangle_hit(tri: &Triangle, ray: TraceRay) -> f64 {
    let [a, b, c] = tri.vertices.map(|v| v.0.as_dvec3());
    let e = b - a;
    let f = c - a;
    let p = ray.direction.cross(f);
    let det = e.dot(p);
    if det == 0.0 {
        return f64::INFINITY;
    }
    let q = ray.origin - a;
    let u = q.dot(p) / det;
    if !(0.0..=1.0).contains(&u) {
        return f64::INFINITY;
    }
    let cross = q.cross(e);
    let v = ray.direction.dot(cross) / det;
    if v < 0.0 || u + v > 1.0 {
        return f64::INFINITY;
    }
    f.dot(cross) / det
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AVec3;
    use glam::Vec3;

    fn triangle(z: f32, scale: f32) -> Triangle {
        Triangle {
            vertices: [Vec3::ZERO, Vec3::X, Vec3::Y].map(|v| AVec3((v + Vec3::Z * z) * scale)),
            ..Triangle::default()
        }
    }

    fn leaf(t: &Triangle, id: u32) -> BvhNode {
        BvhNode::leaf(t.min_bound(), t.max_bound(), id, 1)
    }

    #[test]
    fn empty_and_single_leaf() {
        let ray = TraceRay {
            origin: DVec3::ZERO,
            direction: DVec3::Z,
        };
        assert_eq!(closest_hit(&[], &[], ray), f64::INFINITY);
        let tris = [triangle(1.0, 1.0)];
        let empty = BvhNode::interior(Vec3::ONE, Vec3::NEG_ONE, 0);
        assert_eq!(closest_hit(&[empty], &tris, ray), f64::INFINITY);
        assert_eq!(closest_hit(&[leaf(&tris[0], 0)], &tris, ray), 1.0);
    }

    #[test]
    fn parallel_slab_faces_and_non_unit_directions() {
        for scale in [1e-30_f32, 1.0, 1e30] {
            let tris = [triangle(2.0, scale), triangle(1.0, scale)];
            let nodes = [
                BvhNode::interior(tris[1].min_bound(), tris[0].max_bound(), 1),
                leaf(&tris[0], 0),
                leaf(&tris[1], 1),
            ];
            let s = scale as f64;
            let rays = [
                // Edge hit, parallel to the X and Y slabs.
                TraceRay {
                    origin: DVec3::new(0.0, 0.25 * s, 0.0),
                    direction: DVec3::new(-0.0, 0.0, s),
                },
                TraceRay {
                    origin: DVec3::new(-s, 0.0, 0.0),
                    direction: DVec3::Z,
                },
                // Ignore t == 0 at the nearer layer.
                TraceRay {
                    origin: DVec3::new(0.0, 0.0, s),
                    direction: DVec3::Z * (2.0 * s),
                },
                TraceRay {
                    origin: DVec3::ZERO,
                    direction: -DVec3::Z,
                },
                // Nonzero direction whose reciprocal overflows.
                TraceRay {
                    origin: DVec3::new(0.0, 0.25 * s, 0.0),
                    direction: DVec3::new(1e-310, 0.0, s),
                },
            ];
            let expected = [1.0, f64::INFINITY, 0.5, f64::INFINITY, 1.0];
            for (ray, t) in rays.into_iter().zip(expected) {
                assert_eq!(closest_hit(&nodes, &tris, ray), t);
            }
        }
    }

    #[test]
    fn full_depth_keeps_all_deferred_siblings() {
        // Descend through 64 overlapping boxes before seeing the first leaf.
        // Only the outermost sibling contains a hit, so it must survive until
        // every inner sibling has been popped.
        let tris = [triangle(2.0, 1.0), triangle(1.0, 1.0)];
        let mut nodes = vec![leaf(&tris[0], 0); MAX_DEPTH * 2 + 1];
        let mut parent = 0;
        for level in 0..MAX_DEPTH {
            let left = 2 * level + 1;
            nodes[parent] = BvhNode::interior(Vec3::ZERO, Vec3::splat(2.0), left as u32);
            if level == 0 {
                nodes[left + 1] = leaf(&tris[0], 0);
            } else {
                nodes[left + 1] = leaf(&tris[1], 1);
            }
            parent = left;
        }
        nodes[parent] = leaf(&tris[1], 1);
        let ray = TraceRay {
            origin: DVec3::new(0.9, 0.9, 0.0),
            direction: DVec3::new(-0.25, -0.25, 1.0),
        };
        assert_eq!(closest_hit(&nodes, &tris, ray), 2.0);
    }

    #[test]
    fn batch_matches_brute_force_in_input_order() {
        use crate::accelerators::bin_sah_ast32::BinSah;
        let mut tris: Vec<_> = (1..=73).map(|i| triangle(i as f32, 1.0)).collect();
        let rays: Vec<_> = (0..1025)
            .map(|i| TraceRay {
                origin: DVec3::new((i % 7) as f64 * 0.2, 0.2, (i % 76) as f64),
                direction: DVec3::new(0.03, -0.01, if i % 2 == 0 { 2.0 } else { -1.0 }),
            })
            .collect();
        let (nodes, _) = BinSah::default().build_with_stats(&mut tris);
        let mut out = vec![0.0; rays.len()];
        closest_hits(&nodes, &tris, &rays, &mut out);
        for (ray, hit) in rays.into_iter().zip(out) {
            let expected = tris
                .iter()
                .map(|t| triangle_hit(t, ray))
                .filter(|&t| t > 0.0)
                .fold(f64::INFINITY, f64::min);
            assert_eq!(hit, expected);
        }
    }
}
