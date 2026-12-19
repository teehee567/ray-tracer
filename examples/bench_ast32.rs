//! Compare default CPU builders with `cargo run --release --example bench_ast32`.
//! Append `-- 4` to measure four treelet passes in both builders.

mod common;

use std::{error::Error, hint::black_box, time::Instant};

use common::{dragon, sponza};
use raytracer::accelerators::{bin_sah_ast32, bin_sah_hq};
use raytracer::{Material, Triangle};

fn compare(name: &str, input: &[Triangle], passes: u32) {
    const SAMPLES: usize = 7;
    let hq = bin_sah_hq::BinSah {
        optimization_passes: passes,
        ..Default::default()
    };
    let ast32 = bin_sah_ast32::BinSah {
        optimization_passes: passes,
        ..Default::default()
    };
    let mut workspace = bin_sah_ast32::BuildWorkspace::default();
    let mut output = Vec::new();
    let materials = [Material::default()];
    let mut times = [[0.0; SAMPLES]; 3];

    // Check the complete output while warming up. Clone inputs outside timing.
    let cost = {
        let mut expected = input.to_vec();
        let (nodes, stats) = hq.try_build_with_stats(&mut expected, &materials).unwrap();
        let mut actual = input.to_vec();
        let measured = ast32
            .build_into(&mut actual, &materials, &mut output, &mut workspace)
            .unwrap();
        assert_eq!(actual, expected);
        assert_eq!(nodes.len(), output.len());
        for (a, b) in nodes.iter().zip(&output) {
            assert_eq!(
                (a.idx(), a.amt(), a.min(), a.max()),
                (b.idx(), b.amt(), b.min(), b.max())
            );
        }
        assert!((stats.sah_cost - measured.sah_cost).abs() <= stats.sah_cost * 1e-10);
        stats.sah_cost
    };

    for round in 0..SAMPLES {
        for step in 0..3 {
            let i = (step + round) % 3;
            let mut triangles = input.to_vec();
            let start = Instant::now();
            let (nodes, sah) = match i {
                0 => {
                    let (n, s) = hq.try_build_with_stats(&mut triangles, &materials).unwrap();
                    (Some(n), s.sah_cost)
                }
                1 => {
                    let (n, s) = ast32
                        .try_build_with_stats(&mut triangles, &materials)
                        .unwrap();
                    (Some(n), s.sah_cost)
                }
                _ => {
                    let s = ast32
                        .build_into(&mut triangles, &materials, &mut output, &mut workspace)
                        .unwrap();
                    (None, s.sah_cost)
                }
            };
            times[i][round] = start.elapsed().as_secs_f64() * 1000.0;
            black_box((nodes.as_ref().unwrap_or(&output), &triangles));
            assert_eq!(triangles.len(), input.len());
            assert!((sah - cost).abs() <= cost * 1e-10);
        }
    }
    let [hq_ms, ast_ms, reuse_ms] = times.map(|mut values| {
        values.sort_unstable_by(f64::total_cmp);
        values[SAMPLES / 2]
    });
    println!(
        "{name} ({} triangles, SAH {cost:.4}, medians of {SAMPLES} builds)  HQ {hq_ms:.2} ms  AST32 {ast_ms:.2} ms ({:.2}x)  AST32 reusing buffers {reuse_ms:.2} ms ({:.2}x)",
        input.len(),
        hq_ms / ast_ms,
        hq_ms / reuse_ms
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let passes = std::env::args()
        .nth(1)
        .map(|n| n.parse())
        .transpose()?
        .unwrap_or(bin_sah_hq::BinSah::default().optimization_passes);
    println!(
        "{} Rayon workers, {passes} treelet passes",
        rayon::current_num_threads()
    );
    compare("Sponza", &sponza()?, passes);
    compare("Dragon", &dragon()?, passes);
    Ok(())
}
