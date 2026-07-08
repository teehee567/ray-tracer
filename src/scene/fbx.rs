//! FBX scene loader for the Amazon Lumberyard Bistro assets (and any other
//! FBX + DDS/TGA model that follows the ORCA texture convention).
//!
//! Geometry and the material graph come from `ufbx` (a robust C loader that
//! handles every FBX version, ASCII/binary, triangulation and coordinate/unit
//! conversion). Textures are the compressed `.dds`/`.tga` files that ship
//! alongside the `.fbx`; they are decoded to RGBA8 with `image_dds`/`image`.
//!
//! Bistro's texture naming convention (see `Bistro_v5_2/README.txt`) is what
//! lets us bind each map to the right material slot regardless of which FBX
//! property it was authored under:
//!   * `*_BaseColor` — RGB base colour, A opacity      -> `base_color_tex`
//!   * `*_Specular`  — R occlusion, G roughness, B metal -> `metallic_roughness_tex`
//!   * `*_Normal`    — DirectX-style tangent normal     -> `normal_tex`
//!   * `*_Emissive`  — RGB emissive                      -> `emission_tex`
//!
//! The `metallic_roughness_tex` slot matches [`surface.slang`] which reads
//! `g = roughness, b = metallic`, so the Bistro "Specular" packing drops in
//! directly.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use glam::{Vec2, Vec3, camera::rh::view};
use rayon::prelude::*;

use crate::types::viewport_uv;
use crate::{
    AMat4, AUVec2, AVec2, AVec3, Af32, Au32, CameraBufferObject, Light as SceneLight, Material,
    SceneComponents, Triangle,
};

use super::{Scene, TextureData, TextureFormat};

/// UVs are authored bottom-left (Maya/FBX) but sampled top-left (Vulkan/DDS),
/// so V is flipped on load.
const FLIP_V: bool = true;

impl Scene {
    /// Load a bare `.fbx` file (no environment map).
    pub fn from_fbx(path: &str) -> Result<Self> {
        Self::load_fbx_scene(Path::new(path), None, 1.0)
    }

    /// Load a Falcor `.pyscene` descriptor. Only the two directives Bistro
    /// uses are honoured: `sceneBuilder.importScene("...fbx")` and the
    /// `EnvMap(...)` / `.intensity` environment map. Anything else is ignored.
    pub fn from_pyscene(path: &str) -> Result<Self> {
        let path = Path::new(path);
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read pyscene {}", path.display()))?;

        let spec = parse_pyscene(&text)
            .ok_or_else(|| anyhow!("no importScene(\"*.fbx\") found in {}", path.display()))?;

        let fbx_path = dir.join(&spec.fbx);
        let env = spec.env_map.map(|name| EnvMapSpec {
            path: dir.join(name),
            intensity: spec.env_intensity,
        });
        Self::load_fbx_scene(&fbx_path, env, spec.emissive_scale)
    }

    fn load_fbx_scene(
        fbx_path: &Path,
        env: Option<EnvMapSpec>,
        emissive_scale: f32,
    ) -> Result<Self> {
        let scene_dir = fbx_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();

        println!("loading FBX {}...", fbx_path.display());
        let start = std::time::Instant::now();

        let opts = ufbx::LoadOpts {
            // Match glam's right-handed, Y-up, metres convention; ufbx bakes
            // the axis/unit conversion into the geometry-to-world transforms.
            target_axes: ufbx::CoordinateAxes::right_handed_y_up(),
            target_unit_meters: 1.0,
            generate_missing_normals: true,
            ..Default::default()
        };
        let fbx = ufbx::load_file(
            fbx_path
                .to_str()
                .ok_or_else(|| anyhow!("FBX path is not valid UTF-8: {}", fbx_path.display()))?,
            opts,
        )
        .map_err(|e| {
            anyhow!(
                "ufbx failed to load {}: {} {}",
                fbx_path.display(),
                e.description,
                e.info()
            )
        })?;

        let mut components = SceneComponents::default();

        // Materials + the deduplicated texture set they reference.
        let mut loader = TextureLoader::new(scene_dir);
        components.materials = build_materials(&fbx, &mut loader, emissive_scale);
        // Fallback material for meshes/faces without one (index == materials.len()).
        let default_material_index = components.materials.len() as u32;
        components.materials.push(Material::default());

        println!(
            "  {} materials, decoding {} textures...",
            components.materials.len(),
            loader.paths.len()
        );
        components.textures = loader.decode_all();

        // Geometry.
        let bounds = extract_geometry(&fbx, &mut components.triangles, default_material_index);
        println!("  {} triangles", components.triangles.len());
        components.lights = extract_lights(&fbx);
        println!("  {} analytic lights", components.lights.len());

        // A camera framing the whole model so the scene is visible on load.
        components.camera = framing_camera(bounds);

        // Optional environment map baked into the skybox cube (best effort).
        if let Some(env) = env {
            match load_env_cubemap(&env) {
                Ok(skybox) => components.skybox = skybox,
                Err(e) => eprintln!("  environment map {} failed: {e:#}", env.path.display()),
            }
        }

        let mut scene = Scene {
            root: serde_yaml::Value::default(),
            components,
        };
        scene.build_bvh();
        scene.build_lights();

        println!("FBX scene loaded in {:.2}s", start.elapsed().as_secs_f32());
        Ok(scene)
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// Axis-aligned bounds of everything loaded, used to frame the camera.
#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    fn grow(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }
}

/// Walk every node instance, triangulate its mesh and append world-space
/// triangles. Returns the scene bounds.
fn extract_geometry(
    fbx: &ufbx::Scene,
    triangles: &mut Vec<Triangle>,
    default_material_index: u32,
) -> Bounds {
    // Map each material's arena address to its global index in `materials`.
    let mut material_global: HashMap<usize, u32> = HashMap::new();
    for (i, mat) in fbx.materials.iter().enumerate() {
        material_global.insert(mat.as_ref() as *const ufbx::Material as usize, i as u32);
    }

    let mut bounds = Bounds::empty();
    let mut tri_indices: Vec<u32> = Vec::new();

    for node in &fbx.nodes {
        let Some(mesh) = node.mesh.as_ref() else {
            continue;
        };
        let mesh: &ufbx::Mesh = mesh;

        // Local (per-mesh) material index -> global material index.
        let local_to_global: Vec<u32> = mesh
            .materials
            .iter()
            .map(|m| {
                material_global
                    .get(&(m.as_ref() as *const ufbx::Material as usize))
                    .copied()
                    .unwrap_or(default_material_index)
            })
            .collect();

        let m = &node.geometry_to_world;
        let has_normals = mesh.vertex_normal.exists;
        let has_uv = mesh.vertex_uv.exists;

        for (face_idx, face) in mesh.faces.iter().enumerate() {
            let num_tris = ufbx::triangulate_face_vec(&mut tri_indices, mesh, *face);
            if num_tris == 0 {
                continue;
            }

            let material_index = mesh
                .face_material
                .get(face_idx)
                .and_then(|&local| local_to_global.get(local as usize).copied())
                .unwrap_or(default_material_index);

            for t in 0..num_tris as usize {
                let mut verts = [Vec3::ZERO; 3];
                let mut norms = [Vec3::ZERO; 3];
                let mut uvs = [Vec2::ZERO; 3];

                for k in 0..3 {
                    let ix = tri_indices[t * 3 + k] as usize;

                    let p = mesh.vertex_position[ix];
                    let world = transform_point(m, p);
                    verts[k] = world;
                    bounds.grow(world);

                    norms[k] = if has_normals {
                        transform_dir(m, mesh.vertex_normal[ix]).normalize_or_zero()
                    } else {
                        Vec3::ZERO
                    };

                    if has_uv {
                        let uv = mesh.vertex_uv[ix];
                        let v = if FLIP_V {
                            1.0 - uv.y as f32
                        } else {
                            uv.y as f32
                        };
                        uvs[k] = Vec2::new(uv.x as f32, v);
                    }
                }

                // Flat-shade fallback so degenerate/normal-less meshes still
                // light sensibly.
                if !has_normals {
                    let n = (verts[1] - verts[0])
                        .cross(verts[2] - verts[0])
                        .normalize_or_zero();
                    norms = [n; 3];
                }

                triangles.push(Triangle {
                    material_index: Au32(material_index),
                    is_sphere: Au32(0),
                    vertices: [AVec3(verts[0]), AVec3(verts[1]), AVec3(verts[2])],
                    normals: [AVec3(norms[0]), AVec3(norms[1]), AVec3(norms[2])],
                    uvs: [AVec2(uvs[0]), AVec2(uvs[1]), AVec2(uvs[2])],
                });
            }
        }
    }

    if bounds.min.x > bounds.max.x {
        // No geometry; keep a sane unit box.
        bounds = Bounds {
            min: Vec3::splat(-1.0),
            max: Vec3::splat(1.0),
        };
    }
    bounds
}

/// ufbx stores a column-major 3x4 affine matrix; apply it to a position.
fn transform_point(m: &ufbx::Matrix, p: ufbx::Vec3) -> Vec3 {
    Vec3::new(
        (m.m00 * p.x + m.m01 * p.y + m.m02 * p.z + m.m03) as f32,
        (m.m10 * p.x + m.m11 * p.y + m.m12 * p.z + m.m13) as f32,
        (m.m20 * p.x + m.m21 * p.y + m.m22 * p.z + m.m23) as f32,
    )
}

/// Rotate/scale a direction by the matrix's linear part (translation omitted).
/// Non-uniform scale is approximated; normals are renormalised by the caller.
fn transform_dir(m: &ufbx::Matrix, v: ufbx::Vec3) -> Vec3 {
    Vec3::new(
        (m.m00 * v.x + m.m01 * v.y + m.m02 * v.z) as f32,
        (m.m10 * v.x + m.m11 * v.y + m.m12 * v.z) as f32,
        (m.m20 * v.x + m.m21 * v.y + m.m22 * v.z) as f32,
    )
}

fn matrix_translation(m: &ufbx::Matrix) -> Vec3 {
    Vec3::new(m.m03 as f32, m.m13 as f32, m.m23 as f32)
}

fn extract_lights(fbx: &ufbx::Scene) -> Vec<SceneLight> {
    let mut lights = Vec::new();

    for node in &fbx.nodes {
        let Some(light) = node.light.as_ref() else {
            continue;
        };
        if !light.cast_light {
            continue;
        }

        match light.type_ {
            ufbx::LightType::Point | ufbx::LightType::Spot | ufbx::LightType::Area => {}
            ufbx::LightType::Directional | ufbx::LightType::Volume => continue,
        }

        let position = matrix_translation(&node.node_to_world);
        let color = Vec3::new(
            light.color.x as f32,
            light.color.y as f32,
            light.color.z as f32,
        );
        let intensity = light.intensity as f32;
        if intensity <= 0.0 || color.length_squared() <= 0.0 {
            continue;
        }

        lights.push(SceneLight::point(position, color * intensity));
    }

    lights
}

fn framing_camera(bounds: Bounds) -> CameraBufferObject {
    let center = (bounds.min + bounds.max) * 0.5;
    let radius = ((bounds.max - bounds.min).length() * 0.5).max(1.0);

    let location = center + Vec3::new(radius * 0.9, radius * 0.35, radius * 0.9);
    let resolution = glam::UVec2::new(1920, 1080);

    CameraBufferObject {
        focal_length: Af32(1.2),
        focus_distance: Af32(radius),
        aperture_radius: Af32(0.0),
        location: AVec3(location),
        rotation: AMat4(view::look_at_mat4(location, center, Vec3::Y).transpose()),
        view_port_uv: AVec2(viewport_uv(resolution)),
        resolution: AUVec2(resolution),
        time: Au32(0),
    }
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum TexRole {
    BaseColor,
    Specular,
    Normal,
    Emissive,
    Unknown,
}

/// Classify a texture purely by the ORCA filename suffix.
fn classify(name: &str) -> TexRole {
    let stem = Path::new(name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if stem.ends_with("basecolor") {
        TexRole::BaseColor
    } else if stem.ends_with("specular") {
        TexRole::Specular
    } else if stem.ends_with("normal") {
        TexRole::Normal
    } else if stem.ends_with("emissive") {
        TexRole::Emissive
    } else {
        TexRole::Unknown
    }
}

fn build_materials(
    fbx: &ufbx::Scene,
    loader: &mut TextureLoader,
    emissive_scale: f32,
) -> Vec<Material> {
    let mut materials = Vec::with_capacity(fbx.materials.len());

    for mat in &fbx.materials {
        let mut base_tex = Au32(u32::MAX);
        let mut spec_tex = Au32(u32::MAX);
        let mut normal_tex = Au32(u32::MAX);
        let mut emission_tex = Au32(u32::MAX);

        for tex_binding in &mat.textures {
            let tex: &ufbx::Texture = &tex_binding.texture;
            let Some(name) = texture_raw_name(tex) else {
                continue;
            };
            let role = classify(&name);
            if role == TexRole::Unknown {
                continue;
            }
            let Some(index) = loader.intern(&name) else {
                continue;
            };
            match role {
                TexRole::BaseColor => base_tex = Au32(index),
                TexRole::Specular => spec_tex = Au32(index),
                TexRole::Normal => normal_tex = Au32(index),
                TexRole::Emissive => emission_tex = Au32(index),
                TexRole::Unknown => {}
            }
        }

        // Scalar/colour factors. When a texture drives a channel we set the
        // factor to identity so the shader's `factor * texture` is the texture.
        let base_colour = if base_tex.0 != u32::MAX {
            Vec3::ONE
        } else {
            map_color(&mat.pbr.base_color).unwrap_or(Vec3::splat(0.8))
        };

        let (metallic, roughness) = if spec_tex.0 != u32::MAX {
            (1.0, 1.0)
        } else {
            (
                map_scalar(&mat.pbr.metalness).unwrap_or(0.0),
                map_scalar(&mat.pbr.roughness).unwrap_or(0.8),
            )
        };

        let emission = if emission_tex.0 != u32::MAX {
            // Texture carries the colour; drive it at unit factor.
            Vec3::splat(map_scalar(&mat.pbr.emission_factor).unwrap_or(1.0).max(1.0))
        } else {
            let factor = map_scalar(&mat.pbr.emission_factor).unwrap_or(1.0);
            map_color(&mat.pbr.emission_color)
                .map(|c| c * factor)
                .unwrap_or(Vec3::ZERO)
        } * emissive_scale;

        let ior = map_scalar(&mat.pbr.specular_ior).unwrap_or(1.5);
        let transmission = map_scalar(&mat.pbr.transmission_factor).unwrap_or(0.0);

        materials.push(Material {
            base_colour: AVec3(base_colour),
            emission: AVec3(emission),
            metallic: Af32(metallic),
            roughness: Af32(roughness),
            ior: Af32(ior),
            spec_trans: Af32(transmission),
            shade_smooth: Au32(1),
            base_color_tex: base_tex,
            metallic_roughness_tex: spec_tex,
            normal_tex,
            emission_tex,
            ..Default::default()
        });
    }

    materials
}

/// Read a scalar `MaterialMap` (its first component) if the FBX set one.
fn map_scalar(map: &ufbx::MaterialMap) -> Option<f32> {
    map.has_value.then_some(map.value_vec4.x as f32)
}

/// Read an RGB `MaterialMap` if the FBX set one.
fn map_color(map: &ufbx::MaterialMap) -> Option<Vec3> {
    map.has_value.then(|| {
        Vec3::new(
            map.value_vec4.x as f32,
            map.value_vec4.y as f32,
            map.value_vec4.z as f32,
        )
    })
}

/// Best filename for a texture: prefer the relative path the FBX recorded,
/// falling back to nested file textures for layered maps.
fn texture_raw_name(tex: &ufbx::Texture) -> Option<String> {
    for candidate in [
        &tex.relative_filename,
        &tex.filename,
        &tex.absolute_filename,
    ] {
        if !candidate.is_empty() {
            return Some(candidate.to_string());
        }
    }
    for file in &tex.file_textures {
        if !file.filename.is_empty() {
            return Some(file.filename.to_string());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Texture loading (dedup + parallel decode)
// ---------------------------------------------------------------------------

struct TextureLoader {
    scene_dir: PathBuf,
    paths: Vec<PathBuf>,
    index: HashMap<PathBuf, u32>,
}

impl TextureLoader {
    fn new(scene_dir: PathBuf) -> Self {
        Self {
            scene_dir,
            paths: Vec::new(),
            index: HashMap::new(),
        }
    }

    /// Resolve `raw_name` to a file on disk and return a stable texture index,
    /// loading each unique file only once. `None` if the file can't be found.
    fn intern(&mut self, raw_name: &str) -> Option<u32> {
        let resolved = resolve_texture(&self.scene_dir, raw_name)?;
        if let Some(&i) = self.index.get(&resolved) {
            return Some(i);
        }
        let i = self.paths.len() as u32;
        self.index.insert(resolved.clone(), i);
        self.paths.push(resolved);
        Some(i)
    }

    /// Decode every interned texture to RGBA8 in parallel. A file that fails
    /// to decode becomes a 1x1 white texel so material indices stay valid.
    fn decode_all(&self) -> Vec<TextureData> {
        self.paths
            .par_iter()
            .map(|path| {
                load_texture_file(path).unwrap_or_else(|e| {
                    eprintln!("  texture {} failed: {e:#}", path.display());
                    TextureData::default()
                })
            })
            .collect()
    }
}

/// Locate a texture referenced by the FBX. Author paths are frequently
/// absolute or point at a sibling folder, so we match on the file name against
/// the scene directory and its `Textures/` subfolder, trying the common
/// extensions if the recorded one is missing.
fn resolve_texture(scene_dir: &Path, raw_name: &str) -> Option<PathBuf> {
    let file_name = Path::new(raw_name.trim()).file_name()?;
    let dirs = [scene_dir.join("Textures"), scene_dir.to_path_buf()];

    for dir in &dirs {
        let direct = dir.join(file_name);
        if direct.is_file() {
            return Some(direct);
        }
        for ext in ["dds", "DDS", "tga", "TGA", "png", "jpg"] {
            let alt = direct.with_extension(ext);
            if alt.is_file() {
                return Some(alt);
            }
        }
    }
    None
}

fn load_texture_file(path: &Path) -> Result<TextureData> {
    let is_dds = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("dds"))
        .unwrap_or(false);

    let rgba = if is_dds {
        let dds = image_dds::ddsfile::Dds::read(
            File::open(path).with_context(|| format!("open {}", path.display()))?,
        )
        .map_err(|e| anyhow!("read dds header: {e}"))?;
        image_dds::image_from_dds(&dds, 0).map_err(|e| anyhow!("decode dds: {e}"))?
    } else {
        image::open(path)
            .with_context(|| format!("open {}", path.display()))?
            .to_rgba8()
    };

    let (width, height) = rgba.dimensions();
    Ok(TextureData {
        width,
        height,
        format: TextureFormat::R8G8B8A8,
        pixels: rgba.into_raw(),
    })
}

// ---------------------------------------------------------------------------
// pyscene + environment map
// ---------------------------------------------------------------------------

struct PySceneSpec {
    fbx: String,
    env_map: Option<String>,
    env_intensity: f32,
    emissive_scale: f32,
}

struct EnvMapSpec {
    path: PathBuf,
    intensity: f32,
}

/// Extract the handful of directives Bistro's `.pyscene` files use. This is a
/// deliberately tiny line scanner, not a Python interpreter.
fn parse_pyscene(text: &str) -> Option<PySceneSpec> {
    let mut fbx = None;
    let mut env_map = None;
    let mut env_intensity = 1.0;
    let mut emissive_scale = 1.0;

    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        if let Some(name) = extract_call_arg(line, "importScene") {
            if name.to_ascii_lowercase().ends_with(".fbx") {
                fbx = Some(name);
            }
        }
        if let Some(name) = extract_call_arg(line, "EnvMap") {
            env_map = Some(name);
        }
        if line.contains("intensity") {
            if let Some((_, rhs)) = line.split_once('=') {
                if let Ok(v) = rhs.trim().parse::<f32>() {
                    env_intensity = v;
                }
            }
        }
        if line.contains("emissiveFactor") {
            if let Some((_, rhs)) = line.split_once("*=") {
                if let Ok(v) = rhs.trim().parse::<f32>() {
                    emissive_scale *= v;
                }
            } else if let Some((_, rhs)) = line.split_once('=') {
                if let Ok(v) = rhs.trim().parse::<f32>() {
                    emissive_scale = v;
                }
            }
        }
    }

    fbx.map(|fbx| PySceneSpec {
        fbx,
        env_map,
        env_intensity,
        emissive_scale,
    })
}

/// Pull the first quoted argument out of `func("arg")`.
fn extract_call_arg(line: &str, func: &str) -> Option<String> {
    let after = line.split_once(func)?.1;
    let open = after.find('(')?;
    let rest = &after[open + 1..];
    let start = rest.find(['"', '\''])?;
    let quote = rest.as_bytes()[start] as char;
    let end = rest[start + 1..].find(quote)? + start + 1;
    Some(rest[start + 1..end].to_string())
}

/// Bake an equirectangular HDR into a low-res RGBA8 cubemap for the skybox.
///
/// This is an LDR approximation (the skybox binding is an 8-bit sRGB cube):
/// radiance is scaled by the env-map intensity, Reinhard tone-mapped and
/// sRGB-encoded. True HDR image-based lighting would need a float cube and is
/// left as future work.
fn load_env_cubemap(env: &EnvMapSpec) -> Result<TextureData> {
    const FACE: u32 = 256;

    let hdr = image::open(&env.path)
        .with_context(|| format!("open {}", env.path.display()))?
        .to_rgb32f();
    let (hw, hh) = hdr.dimensions();

    let sample = |dir: Vec3| -> [f32; 3] {
        let d = dir.normalize_or_zero();
        let u = 0.5 + d.z.atan2(d.x) / std::f32::consts::TAU;
        let v = 0.5 - d.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI;
        let x = ((u * hw as f32) as u32).min(hw - 1);
        let y = ((v * hh as f32) as u32).min(hh - 1);
        hdr.get_pixel(x, y).0
    };

    // Vulkan cube layer order: +X, -X, +Y, -Y, +Z, -Z.
    let face_dir = |face: usize, s: f32, t: f32| -> Vec3 {
        match face {
            0 => Vec3::new(1.0, -t, -s),
            1 => Vec3::new(-1.0, -t, s),
            2 => Vec3::new(s, 1.0, t),
            3 => Vec3::new(s, -1.0, -t),
            4 => Vec3::new(s, -t, 1.0),
            _ => Vec3::new(-s, -t, -1.0),
        }
    };

    let mut pixels = Vec::with_capacity(6 * (FACE * FACE) as usize * 4);
    for face in 0..6usize {
        for y in 0..FACE {
            for x in 0..FACE {
                let s = (x as f32 + 0.5) / FACE as f32 * 2.0 - 1.0;
                let t = (y as f32 + 0.5) / FACE as f32 * 2.0 - 1.0;
                let c = sample(face_dir(face, s, t));
                for ch in 0..3 {
                    let lit = (c[ch] * env.intensity).max(0.0);
                    let tone = lit / (1.0 + lit); // Reinhard
                    pixels.push((linear_to_srgb(tone) * 255.0 + 0.5) as u8);
                }
                pixels.push(255);
            }
        }
    }

    Ok(TextureData {
        width: FACE,
        height: FACE,
        format: TextureFormat::R8G8B8A8,
        pixels,
    })
}

fn linear_to_srgb(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}
