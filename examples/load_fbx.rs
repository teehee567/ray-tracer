//! Smoke test for the FBX loader: `cargo run --example load_fbx -- <path>`.
//! Prints geometry/material/texture counts and a few material summaries.

use raytracer::scene::Scene;

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "scenes/Bistro_v5_2/BistroInterior.fbx".to_string());

    let scene = Scene::from_new(&path)?;
    let c = &scene.components;

    println!("---- loaded {path} ----");
    println!("triangles: {}", c.triangles.len());
    println!("materials: {}", c.materials.len());
    println!("textures:  {}", c.textures.len());

    let textured = c
        .materials
        .iter()
        .filter(|m| m.base_color_tex.0 != u32::MAX)
        .count();
    let emissive = c
        .materials
        .iter()
        .filter(|m| m.emission.0.length_squared() > 0.0)
        .count();
    println!("materials with base-color texture: {textured}");
    println!("emissive materials: {emissive}");
    println!("emissive triangles: {}", c.mesh_light_sampler.tris.len());

    for (i, m) in c.materials.iter().take(6).enumerate() {
        println!(
            "  mat[{i}] base={:?} metal={:.2} rough={:.2} tex(base={},mr={},norm={},emis={})",
            m.base_colour.0,
            m.metallic.0,
            m.roughness.0,
            m.base_color_tex.0 as i64,
            m.metallic_roughness_tex.0 as i64,
            m.normal_tex.0 as i64,
            m.emission_tex.0 as i64,
        );
    }

    println!("camera location: {:?}", c.camera.location.0);
    Ok(())
}
