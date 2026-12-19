//! Load raw meshes for the BVH benchmarks. The scene loader would already
//! have built its own BVH and reordered or duplicated the triangles.

use std::error::Error;

use glam::{Mat4, Vec3};
use raytracer::{AVec3, Triangle};

fn append_faces(out: &mut Vec<Triangle>, indices: &[u32], vertex: impl Fn(usize) -> Vec3) {
    for face in indices.chunks_exact(3) {
        out.push(Triangle {
            vertices: std::array::from_fn(|i| AVec3(vertex(face[i] as usize))),
            ..Triangle::default()
        });
    }
}

pub fn sponza() -> Result<Vec<Triangle>, Box<dyn Error>> {
    let gltf = gltf::Gltf::open("scenes/sponza/Sponza.gltf")?;
    let buffer = std::fs::read("scenes/sponza/Sponza.bin")?;
    let node = gltf.nodes().next().unwrap();
    let transform = Mat4::from_cols_array_2d(&node.transform().matrix());
    let mut triangles = Vec::new();
    for primitive in node.mesh().unwrap().primitives() {
        let reader = primitive.reader(|_| Some(&buffer));
        let positions: Vec<_> = reader.read_positions().unwrap().collect();
        let indices: Vec<_> = reader.read_indices().unwrap().into_u32().collect();
        append_faces(&mut triangles, &indices, |i| {
            transform.transform_point3(Vec3::from(positions[i]))
        });
    }
    Ok(triangles)
}

pub fn dragon() -> Result<Vec<Triangle>, Box<dyn Error>> {
    let (models, _) = tobj::load_obj(
        "scenes/nice/data/stanford_dragon_fullres.obj",
        &tobj::LoadOptions {
            triangulate: true,
            single_index: true,
            ..Default::default()
        },
    )?;
    let mut triangles = Vec::new();
    for model in models {
        let mesh = model.mesh;
        append_faces(&mut triangles, &mesh.indices, |i| {
            Vec3::from_slice(&mesh.positions[3 * i..])
        });
    }
    Ok(triangles)
}
