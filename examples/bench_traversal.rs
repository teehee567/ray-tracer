//! Compare CPU closest-hit traversal with `cargo run --release --example bench_traversal`.
//! Each variant traces the same double-precision rays through the same AST32 BVH.

mod common;

use std::{error::Error, hint::black_box, time::Instant};

use glam::{DVec3, Vec3};
use rayon::prelude::*;
use raytracer::Triangle;
use raytracer::accelerators::{
    bin_sah_ast32::BinSah,
    bvh::BvhNode,
    traversal::{TraceRay, closest_hit, closest_hits},
};

const RAYS: usize = 131_072;
const SAMPLES: usize = 5;

// Reproduce the workload documented in bin_sah_hq.rs, including its f32 RNG.
// Pick targets in the original mesh before the builder reorders the triangles.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 32) as u32
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 8) as f32 / 16777216.0
    }
    fn v(&mut self) -> Vec3 {
        Vec3::new(self.f(), self.f(), self.f()) * 2.0 - Vec3::ONE
    }
}

fn rays(input: &[Triangle]) -> Vec<TraceRay> {
    let mut rng = Rng(71);
    (0..RAYS)
        .map(|i| {
            let t = &input[(i * 7919) % input.len()];
            let [a, b, c] = t.vertices.map(|v| v.0.as_dvec3());
            let target = (a + b + c) / 3.0;
            let origin = target + 2.0 * rng.v().as_dvec3();
            TraceRay {
                origin,
                direction: target - origin,
            }
        })
        .collect()
}

// The original scalar reference is private to bin_sah_hq::tests. Keep these
// three functions in sync with that oracle, including conservative slab tests.
fn triangle_hit(t: &Triangle, o: DVec3, d: DVec3) -> f64 {
    let a = t.vertices[0].0.as_dvec3();
    let e = t.vertices[1].0.as_dvec3() - a;
    let f = t.vertices[2].0.as_dvec3() - a;
    let p = d.cross(f);
    let det = e.dot(p);
    if det == 0.0 {
        return f64::INFINITY;
    }
    let q = o - a;
    let u = q.dot(p) / det;
    if !(0.0..=1.0).contains(&u) {
        return f64::INFINITY;
    }
    let cross = q.cross(e);
    let v = d.dot(cross) / det;
    if v < 0.0 || u + v > 1.0 {
        return f64::INFINITY;
    }
    let dist = f.dot(cross) / det;
    if dist > 0.0 { dist } else { f64::INFINITY }
}

fn aabb_distance(n: &BvhNode, o: DVec3, d: DVec3) -> f64 {
    let mut near = f64::NEG_INFINITY;
    let mut far = f64::INFINITY;
    for axis in 0..3 {
        let a = n.min()[axis] as f64;
        let b = n.max()[axis] as f64;
        if d[axis] == 0.0 {
            if o[axis] < a || o[axis] > b {
                return f64::INFINITY;
            }
        } else {
            let x = (a - o[axis]) / d[axis];
            let y = (b - o[axis]) / d[axis];
            // Outward interval arithmetic in the test oracle prevents a
            // rounded vertex ray accepted by Moller-Trumbore from being
            // rejected by a few ulps of independent slab arithmetic.
            let error = 16.0 * f64::EPSILON * x.abs().max(y.abs());
            near = near.max(x.min(y) - error);
            far = far.min(x.max(y) + error);
        }
    }
    if near <= far && far > 0.0 {
        near
    } else {
        f64::INFINITY
    }
}

fn trace(nodes: &[BvhNode], tris: &[Triangle], o: DVec3, d: DVec3) -> (f64, usize, usize) {
    let mut best = f64::INFINITY;
    let mut stack = vec![0usize];
    let mut visits = 0;
    let mut tests = 0;
    while let Some(idx) = stack.pop() {
        visits += 1;
        let n = nodes[idx];
        if n.is_leaf() {
            for t in &tris[n.idx() as usize..(n.idx() + n.amt()) as usize] {
                tests += 1;
                best = best.min(triangle_hit(t, o, d));
            }
        } else {
            // Follow the actual shader's contract: root is never box-tested.
            let left = n.idx() as usize;
            let dl = aabb_distance(&nodes[left], o, d);
            let dr = aabb_distance(&nodes[left + 1], o, d);
            if dl < dr {
                if dr < best {
                    stack.push(left + 1);
                }
                if dl < best {
                    stack.push(left);
                }
            } else {
                if dl < best {
                    stack.push(left);
                }
                if dr < best {
                    stack.push(left + 1);
                }
            }
        }
    }
    (best, visits, tests)
}

fn compare(name: &str, mut triangles: Vec<Triangle>) {
    let rays = rays(&triangles);
    let (nodes, _) = BinSah::default().build_with_stats(&mut triangles);
    let hq = |ray: &TraceRay| trace(&nodes, &triangles, ray.origin, ray.direction).0;
    let mut expected = vec![0.0; RAYS];
    let mut output = vec![0.0; RAYS];
    let mut times = [[0.0; SAMPLES]; 4];

    // Round zero warms up all variants and records the reference distances.
    // Rotate the order, keeping setup and all checks outside the timed region.
    for round in 0..=SAMPLES {
        for step in 0..times.len() {
            let variant = (round + step) % times.len();
            output.fill(f64::NAN);
            let start = Instant::now();
            match variant {
                0 => output
                    .iter_mut()
                    .zip(&rays)
                    .for_each(|(d, ray)| *d = hq(ray)),
                1 => output
                    .par_iter_mut()
                    .zip(&rays)
                    .for_each(|(d, ray)| *d = hq(ray)),
                2 => output.iter_mut().zip(&rays).for_each(|(d, ray)| {
                    *d = closest_hit(&nodes, &triangles, *ray);
                }),
                _ => closest_hits(&nodes, &triangles, &rays, &mut output),
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            black_box(&output);
            if round == 0 && variant == 0 {
                expected.copy_from_slice(&output);
            }
            for (i, (&actual, &reference)) in output.iter().zip(&expected).enumerate() {
                assert!(
                    actual == reference
                        || (reference.is_finite()
                            && (actual - reference).abs()
                                <= reference.abs() * 1e-8 + f64::MIN_POSITIVE),
                    "{name} variant {variant} ray {i} got {actual}, expected {reference}"
                );
            }
            if round > 0 {
                times[variant][round - 1] = ms;
            }
        }
    }
    let [serial, parallel, single, batch] = times.map(|mut t| {
        t.sort_unstable_by(f64::total_cmp);
        t[SAMPLES / 2]
    });
    let hits = expected.iter().filter(|d| d.is_finite()).count();
    println!("{name} ({} triangles, {hits} hits)", triangles.len());
    println!(
        "  Single thread  HQ {serial:.2} ms  AST32 {single:.2} ms  {:.2}x",
        serial / single
    );
    println!(
        "  Rayon batch    HQ {parallel:.2} ms  AST32 {batch:.2} ms  {:.2}x",
        parallel / batch
    );
    println!("  AST32 batch vs single-thread HQ  {:.2}x", serial / batch);
}

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "{RAYS} rays per scene, {} Rayon workers, medians of {SAMPLES} runs",
        rayon::current_num_threads()
    );
    compare("Sponza", common::sponza()?);
    compare("Dragon", common::dragon()?);
    Ok(())
}
