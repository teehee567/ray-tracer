//! A/B harness: `bin_sah_hq` (reference) against `bin_sah_fab52`.
//!
//! `cargo run --release --example bvh_fab52 -- [scene ...] [--presets a,b] [--reps N] [--skip-hq]`
//!
//! Loads geometry only (opaque default material, glTF node transforms applied),
//! builds each preset with both builders, reports the best-of-N build time and
//! checks that the two outputs are bit-identical (nodes and triangle order).

use std::time::Instant;

use glam::{Mat4, Vec3};
use raytracer::accelerators::bin_sah_fab52 as fab;
use raytracer::accelerators::bin_sah_hq as hq;
use raytracer::accelerators::bvh::BvhNode;
use raytracer::{AVec3, Material, Triangle};

fn tri(v: [Vec3; 3]) -> Triangle {
    Triangle {
        vertices: v.map(AVec3),
        ..Triangle::default()
    }
}

fn load_gltf(path: &str) -> Vec<Triangle> {
    let (doc, buffers, _) = gltf::import(path).expect("gltf import");
    let mut out = Vec::new();
    fn visit(
        node: gltf::Node<'_>,
        parent: Mat4,
        buffers: &[gltf::buffer::Data],
        out: &mut Vec<Triangle>,
    ) {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(mesh) = node.mesh() {
            for prim in mesh.primitives() {
                if prim.mode() != gltf::mesh::Mode::Triangles {
                    continue;
                }
                let reader = prim.reader(|b| Some(&buffers[b.index()]));
                let Some(positions) = reader.read_positions() else {
                    continue;
                };
                let positions: Vec<Vec3> = positions
                    .map(|p| world.transform_point3(Vec3::from(p)))
                    .collect();
                let indices: Vec<u32> = match reader.read_indices() {
                    Some(i) => i.into_u32().collect(),
                    None => (0..positions.len() as u32).collect(),
                };
                for c in indices.chunks_exact(3) {
                    out.push(tri([
                        positions[c[0] as usize],
                        positions[c[1] as usize],
                        positions[c[2] as usize],
                    ]));
                }
            }
        }
        for child in node.children() {
            visit(child, world, buffers, out);
        }
    }
    for scene in doc.scenes() {
        for node in scene.nodes() {
            visit(node, Mat4::IDENTITY, &buffers, &mut out);
        }
    }
    out
}

fn load_obj(path: &str) -> Vec<Triangle> {
    let (models, _) = tobj::load_obj(
        path,
        &tobj::LoadOptions {
            triangulate: true,
            single_index: true,
            ..Default::default()
        },
    )
    .expect("obj import");
    let mut out = Vec::new();
    for m in models {
        let p = &m.mesh.positions;
        let v = |i: u32| Vec3::new(p[3 * i as usize], p[3 * i as usize + 1], p[3 * i as usize + 2]);
        for c in m.mesh.indices.chunks_exact(3) {
            out.push(tri([v(c[0]), v(c[1]), v(c[2])]));
        }
    }
    out
}

fn same_nodes(a: &[BvhNode], b: &[BvhNode]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.idx() == y.idx()
                && x.amt() == y.amt()
                && x.min().to_array().map(f32::to_bits) == y.min().to_array().map(f32::to_bits)
                && x.max().to_array().map(f32::to_bits) == y.max().to_array().map(f32::to_bits)
        })
}

fn main() {
    let mut scenes = Vec::new();
    let mut presets = vec!["fast", "default", "spatial", "exhaustive"]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
    let mut reps = 3usize;
    let mut skip_hq = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--presets" => {
                presets = args
                    .next()
                    .unwrap()
                    .split(',')
                    .map(String::from)
                    .collect()
            }
            "--reps" => reps = args.next().unwrap().parse().unwrap(),
            "--skip-hq" => skip_hq = true,
            _ => scenes.push(a),
        }
    }
    if scenes.is_empty() {
        scenes.push("scenes/sponza/Sponza.gltf".to_string());
    }
    let materials = vec![Material::default()];
    println!("threads: {}", rayon::current_num_threads());
    for path in &scenes {
        let t = Instant::now();
        let input = if path.to_ascii_lowercase().ends_with(".obj") {
            load_obj(path)
        } else {
            load_gltf(path)
        };
        println!(
            "\n== {path}: {} triangles (loaded in {:.2}s)",
            input.len(),
            t.elapsed().as_secs_f64()
        );
        for preset in &presets {
            let (h, f) = match preset.as_str() {
                "fast" => (hq::BinSah::fast(), fab::BinSah::fast()),
                "default" => (hq::BinSah::default(), fab::BinSah::default()),
                "spatial" => (hq::BinSah::spatial(), fab::BinSah::spatial()),
                "exhaustive" => (hq::BinSah::exhaustive(), fab::BinSah::exhaustive()),
                other => panic!("unknown preset {other}"),
            };
            let mut fab_best = f64::INFINITY;
            let mut fab_out = None;
            for _ in 0..reps.max(1) {
                let mut tris = input.clone();
                let t = Instant::now();
                let (nodes, stats) = f.try_build_with_stats(&mut tris, &materials).unwrap();
                fab_best = fab_best.min(t.elapsed().as_secs_f64());
                fab_out = Some((nodes, tris, stats));
            }
            let (fn_, ft, fs) = fab_out.unwrap();
            if skip_hq {
                println!(
                    "{preset:>10}: fab52 {:9.2} ms | sah {:.4} (pre-opt {:.4}) refs {} nodes {} depth {}",
                    fab_best * 1e3,
                    fs.sah_cost,
                    fs.sah_cost_before_optimization,
                    ft.len(),
                    fn_.len(),
                    fs.max_depth
                );
                continue;
            }
            let hq_reps = if preset == "exhaustive" { 1 } else { reps.max(1) };
            let mut hq_best = f64::INFINITY;
            let mut hq_out = None;
            for _ in 0..hq_reps {
                let mut tris = input.clone();
                let t = Instant::now();
                let (nodes, stats) = h.try_build_with_stats(&mut tris, &materials).unwrap();
                hq_best = hq_best.min(t.elapsed().as_secs_f64());
                hq_out = Some((nodes, tris, stats));
            }
            let (hn, ht, hs) = hq_out.unwrap();
            let identical = same_nodes(&hn, &fn_) && ht == ft;
            println!(
                "{preset:>10}: hq {:9.2} ms | fab52 {:9.2} ms | {:6.2}x | identical={identical} | sah hq {:.4} fab {:.4} | refs hq {} fab {} | nodes hq {} fab {}",
                hq_best * 1e3,
                fab_best * 1e3,
                hq_best / fab_best,
                hs.sah_cost,
                fs.sah_cost,
                ht.len(),
                ft.len(),
                hn.len(),
                fn_.len(),
            );
        }
    }
}
