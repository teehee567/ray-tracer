use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, bail};
use glam::{Mat4, UVec2, Vec2, Vec3, camera::rh::view};
use quick_xml::{Reader, XmlVersion, events::Event};

use crate::types::viewport_uv;
use crate::{
    AMat4, AUVec2, AVec2, AVec3, Af32, Au32, CameraBufferObject, Material, SceneComponents,
    Triangle,
};

use super::{f32_to_f16_bits, Scene, TextureData, TextureFormat};

impl Scene {
    pub fn from_mitsuba_xml(path: &str) -> Result<Self> {
        let path = Path::new(path);
        let scene_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read Mitsuba scene {}", path.display()))?;
        let root = parse_xml_tree(&text)?;
        let scene_node = root
            .child("scene")
            .ok_or_else(|| anyhow!("{} does not contain a <scene> root", path.display()))?;

        println!("loading Mitsuba XML {}...", path.display());
        let start = std::time::Instant::now();

        let defaults = Defaults::from_scene(scene_node);
        let mut texture_loader = TextureLoader::new(scene_dir.to_path_buf());
        let mut material_ids = HashMap::new();
        let mut components = SceneComponents::default();

        for node in scene_node.children_named("bsdf") {
            let Some(id) = node.attr("id") else {
                continue;
            };
            let material = material_from_bsdf(node, &mut texture_loader);
            material_ids.insert(id.to_string(), components.materials.len() as u32);
            components.materials.push(material);
        }

        let default_material = components.materials.len() as u32;
        components.materials.push(Material::default());
        components.camera = camera_from_sensor(scene_node.child("sensor"), &defaults);

        let mut bounds = Bounds::empty();
        let mut inline_materials = HashMap::new();
        for shape in scene_node.children_named("shape") {
            load_shape(
                shape,
                scene_dir,
                &material_ids,
                default_material,
                &mut inline_materials,
                &mut texture_loader,
                &mut components,
                &mut bounds,
            )?;
        }
        if let Some(envmap) = scene_node
            .children_named("emitter")
            .find(|node| node.attr("type") == Some("envmap"))
        {
            match load_env_cubemap(scene_dir, envmap) {
                Ok(skybox) => components.skybox = skybox,
                Err(e) => eprintln!("  environment map failed: {e:#}"),
            }
        }
        components.textures = texture_loader.decode_all();

        if bounds.is_empty() {
            bail!("{} did not load any supported geometry", path.display());
        }

        println!(
            "  {} materials, {} textures, {} triangles",
            components.materials.len(),
            components.textures.len(),
            components.triangles.len()
        );

        let mut scene = Scene {
            root: serde_yaml::Value::default(),
            components,
        };
        scene.build_bvh();
        scene.build_lights();

        println!(
            "Mitsuba scene loaded in {:.2}s",
            start.elapsed().as_secs_f32()
        );
        Ok(scene)
    }
}

#[derive(Clone, Debug)]
struct XmlNode {
    name: String,
    attrs: HashMap<String, String>,
    children: Vec<XmlNode>,
}

impl XmlNode {
    fn new(name: String, attrs: HashMap<String, String>) -> Self {
        Self {
            name,
            attrs,
            children: Vec::new(),
        }
    }

    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs.get(name).map(String::as_str)
    }

    fn child(&self, name: &str) -> Option<&XmlNode> {
        self.children.iter().find(|child| child.name == name)
    }

    fn children_named<'a>(&'a self, name: &str) -> impl Iterator<Item = &'a XmlNode> + 'a {
        let name = name.to_string();
        self.children.iter().filter(move |child| child.name == name)
    }

    fn property_value(&self, tag: &str, property_name: &str) -> Option<&str> {
        self.children_named(tag)
            .find(|child| child.attr("name") == Some(property_name))
            .and_then(|child| child.attr("value"))
    }

    fn recursive_property_value(&self, tag: &str, property_name: &str) -> Option<&str> {
        self.property_value(tag, property_name).or_else(|| {
            self.children
                .iter()
                .find_map(|child| child.recursive_property_value(tag, property_name))
        })
    }

    fn recursive_texture_filename(&self, property_name: &str) -> Option<&str> {
        self.children_named("texture")
            .find(|child| child.attr("name") == Some(property_name))
            .and_then(bitmap_filename)
            .or_else(|| {
                self.children
                    .iter()
                    .find_map(|child| child.recursive_texture_filename(property_name))
            })
    }
}

fn parse_xml_tree(text: &str) -> Result<XmlNode> {
    let mut reader = Reader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut stack = vec![XmlNode::new("document".to_string(), HashMap::new())];

    loop {
        match reader.read_event()? {
            Event::Start(event) => {
                let node = XmlNode::new(
                    String::from_utf8_lossy(event.name().as_ref()).to_string(),
                    attrs(&reader, &event)?,
                );
                stack.push(node);
            }
            Event::Empty(event) => {
                let node = XmlNode::new(
                    String::from_utf8_lossy(event.name().as_ref()).to_string(),
                    attrs(&reader, &event)?,
                );
                stack
                    .last_mut()
                    .ok_or_else(|| anyhow!("malformed XML stack"))?
                    .children
                    .push(node);
            }
            Event::End(_) => {
                let node = stack.pop().ok_or_else(|| anyhow!("malformed XML stack"))?;
                stack
                    .last_mut()
                    .ok_or_else(|| anyhow!("malformed XML stack"))?
                    .children
                    .push(node);
            }
            Event::Eof => break,
            _ => {}
        }
    }

    if stack.len() != 1 {
        bail!("malformed XML: unclosed elements remain");
    }
    stack.pop().ok_or_else(|| anyhow!("empty XML stack"))
}

fn attrs(
    reader: &Reader<&[u8]>,
    event: &quick_xml::events::BytesStart<'_>,
) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    for attr in event.attributes() {
        let attr = attr?;
        let key = String::from_utf8_lossy(attr.key.as_ref()).to_string();
        let value = attr
            .decoded_and_normalized_value(XmlVersion::Implicit1_0, reader.decoder())?
            .into_owned();
        out.insert(key, value);
    }
    Ok(out)
}

#[derive(Default)]
struct Defaults {
    values: HashMap<String, String>,
}

impl Defaults {
    fn from_scene(scene: &XmlNode) -> Self {
        let values = scene
            .children_named("default")
            .filter_map(|node| {
                Some((
                    node.attr("name")?.to_string(),
                    node.attr("value")?.to_string(),
                ))
            })
            .collect();
        Self { values }
    }

    fn resolve<'a>(&'a self, value: &'a str) -> &'a str {
        value
            .strip_prefix('$')
            .and_then(|name| self.values.get(name))
            .map(String::as_str)
            .unwrap_or(value)
    }

    fn parse_u32(&self, value: Option<&str>, default: u32) -> u32 {
        value
            .map(|value| self.resolve(value))
            .and_then(|value| value.parse().ok())
            .unwrap_or(default)
    }
}

fn camera_from_sensor(sensor: Option<&XmlNode>, defaults: &Defaults) -> CameraBufferObject {
    let Some(sensor) = sensor else {
        return CameraBufferObject::default();
    };

    let fov_degrees = sensor
        .property_value("float", "fov")
        .and_then(|value| value.parse::<f32>().ok())
        .unwrap_or(60.0);
    let focal_length = 1.0 / (fov_degrees.to_radians() * 0.5).tan();

    let film = sensor.child("film");
    let width = film
        .map(|film| defaults.parse_u32(film.property_value("integer", "width"), 1920))
        .unwrap_or(1920);
    let height = film
        .map(|film| defaults.parse_u32(film.property_value("integer", "height"), 1080))
        .unwrap_or(1080);
    let resolution = UVec2::new(width, height);

    let transform = sensor
        .child("transform")
        .and_then(|transform| transform.child("matrix"))
        .and_then(|matrix| matrix.attr("value"))
        .and_then(parse_matrix)
        .unwrap_or(Mat4::IDENTITY);
    let location = transform.transform_point3(Vec3::ZERO);

    let forward = transform.transform_vector3(Vec3::Z).normalize_or_zero();
    let up = transform.transform_vector3(Vec3::Y).normalize_or_zero();
    let rotation = if forward.length_squared() > 0.0 && up.length_squared() > 0.0 {
        view::look_at_mat4(location, location + forward, up).transpose()
    } else {
        transform
    };

    CameraBufferObject {
        resolution: AUVec2(resolution),
        view_port_uv: AVec2(viewport_uv(resolution)),
        focal_length: Af32(focal_length),
        focus_distance: Af32(55.0),
        aperture_radius: Af32(0.0),
        time: Au32(0),
        location: AVec3(location),
        rotation: AMat4(rotation),
        max_bounces: Au32(8),
    }
}

fn load_shape(
    shape: &XmlNode,
    scene_dir: &Path,
    material_ids: &HashMap<String, u32>,
    default_material: u32,
    inline_materials: &mut HashMap<MaterialKey, u32>,
    texture_loader: &mut TextureLoader,
    components: &mut SceneComponents,
    bounds: &mut Bounds,
) -> Result<()> {
    let transform = shape
        .child("transform")
        .and_then(|transform| transform.child("matrix"))
        .and_then(|matrix| matrix.attr("value"))
        .and_then(parse_matrix)
        .unwrap_or(Mat4::IDENTITY);

    let material_index = shape_material_index(
        shape,
        material_ids,
        default_material,
        inline_materials,
        texture_loader,
        components,
    );

    match shape.attr("type") {
        Some("obj") => {
            let filename = shape
                .property_value("string", "filename")
                .ok_or_else(|| anyhow!("OBJ shape is missing filename"))?;
            let path = scene_dir.join(filename);
            let face_normals = shape
                .property_value("boolean", "face_normals")
                .map(|value| value.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
            load_obj_shape(
                &path,
                transform,
                material_index,
                face_normals,
                components,
                bounds,
            )
        }
        Some("rectangle") => {
            load_rectangle_shape(transform, material_index, components, bounds);
            Ok(())
        }
        Some(other) => {
            eprintln!("  unsupported Mitsuba shape type `{other}` ignored");
            Ok(())
        }
        None => Ok(()),
    }
}

fn shape_material_index(
    shape: &XmlNode,
    material_ids: &HashMap<String, u32>,
    default_material: u32,
    inline_materials: &mut HashMap<MaterialKey, u32>,
    texture_loader: &mut TextureLoader,
    components: &mut SceneComponents,
) -> u32 {
    if let Some(id) = shape.child("ref").and_then(|node| node.attr("id")) {
        return material_ids.get(id).copied().unwrap_or(default_material);
    }

    let mut material = shape
        .child("bsdf")
        .map(|bsdf| material_from_bsdf(bsdf, texture_loader))
        .unwrap_or_default();

    if let Some(emitter) = shape.child("emitter") {
        if let Some(radiance) = emitter
            .property_value("rgb", "radiance")
            .and_then(parse_vec3)
        {
            material.emission = AVec3(radiance);
        }
    }

    let key = MaterialKey::from(&material);
    if let Some(index) = inline_materials.get(&key) {
        return *index;
    }

    let index = components.materials.len() as u32;
    components.materials.push(material);
    inline_materials.insert(key, index);
    index
}

fn load_obj_shape(
    path: &Path,
    transform: Mat4,
    material_index: u32,
    face_normals: bool,
    components: &mut SceneComponents,
    bounds: &mut Bounds,
) -> Result<()> {
    let (models, _) = tobj::load_obj(
        path,
        &tobj::LoadOptions {
            single_index: true,
            triangulate: true,
            ..Default::default()
        },
    )
    .with_context(|| format!("failed to load OBJ {}", path.display()))?;

    for model in models {
        let mesh = &model.mesh;
        for face in 0..mesh.indices.len() / 3 {
            let ids = [
                mesh.indices[face * 3] as usize,
                mesh.indices[face * 3 + 1] as usize,
                mesh.indices[face * 3 + 2] as usize,
            ];
            let positions = ids.map(|i| {
                transform.transform_point3(Vec3::new(
                    mesh.positions[i * 3],
                    mesh.positions[i * 3 + 1],
                    mesh.positions[i * 3 + 2],
                ))
            });

            let geometric_normal = (positions[1] - positions[0])
                .cross(positions[2] - positions[0])
                .normalize_or_zero();
            let normals = if face_normals || mesh.normals.is_empty() {
                [geometric_normal; 3]
            } else {
                ids.map(|i| {
                    transform
                        .transform_vector3(Vec3::new(
                            mesh.normals[i * 3],
                            mesh.normals[i * 3 + 1],
                            mesh.normals[i * 3 + 2],
                        ))
                        .normalize_or_zero()
                })
            };
            let uvs = if mesh.texcoords.is_empty() {
                [Vec2::ZERO; 3]
            } else {
                ids.map(|i| Vec2::new(mesh.texcoords[i * 2], 1.0 - mesh.texcoords[i * 2 + 1]))
            };

            push_triangle(components, bounds, material_index, positions, normals, uvs);
        }
    }

    Ok(())
}

fn load_rectangle_shape(
    transform: Mat4,
    material_index: u32,
    components: &mut SceneComponents,
    bounds: &mut Bounds,
) {
    let local_positions = [
        Vec3::new(-1.0, -1.0, 0.0),
        Vec3::new(1.0, -1.0, 0.0),
        Vec3::new(1.0, 1.0, 0.0),
        Vec3::new(-1.0, 1.0, 0.0),
    ];
    let positions = local_positions.map(|p| transform.transform_point3(p));
    let normal = transform.transform_vector3(Vec3::Z).normalize_or_zero();
    let uvs = [
        Vec2::new(0.0, 0.0),
        Vec2::new(1.0, 0.0),
        Vec2::new(1.0, 1.0),
        Vec2::new(0.0, 1.0),
    ];

    push_triangle(
        components,
        bounds,
        material_index,
        [positions[0], positions[1], positions[2]],
        [normal; 3],
        [uvs[0], uvs[1], uvs[2]],
    );
    push_triangle(
        components,
        bounds,
        material_index,
        [positions[0], positions[2], positions[3]],
        [normal; 3],
        [uvs[0], uvs[2], uvs[3]],
    );
}

fn push_triangle(
    components: &mut SceneComponents,
    bounds: &mut Bounds,
    material_index: u32,
    positions: [Vec3; 3],
    normals: [Vec3; 3],
    uvs: [Vec2; 3],
) {
    for position in positions {
        bounds.grow(position);
    }

    components.triangles.push(Triangle {
        material_index: Au32(material_index),
        is_sphere: Au32(0),
        vertices: positions.map(AVec3),
        normals: normals.map(AVec3),
        uvs: uvs.map(AVec2),
    });
}

fn material_from_bsdf(node: &XmlNode, textures: &mut TextureLoader) -> Material {
    if node.attr("type") == Some("twosided") {
        if let Some(inner) = node.child("bsdf") {
            return material_from_bsdf(inner, textures);
        }
    }

    let mut material = Material::default();
    material.shade_smooth = Au32(1);

    match node.attr("type").unwrap_or("diffuse") {
        "diffuse" => {
            set_base_colour(node, "reflectance", &mut material, textures);
            material.roughness = Af32(0.75);
        }
        "plastic" | "roughplastic" => {
            set_base_colour(node, "diffuse_reflectance", &mut material, textures);
            material.roughness = Af32(
                node.recursive_property_value("float", "alpha")
                    .and_then(parse_f32)
                    .unwrap_or(0.35),
            );
            material.ior = Af32(
                node.recursive_property_value("float", "int_ior")
                    .and_then(parse_f32)
                    .unwrap_or(1.5),
            );
        }
        "conductor" | "roughconductor" => {
            set_base_colour(node, "specular_reflectance", &mut material, textures);
            material.metallic = Af32(1.0);
            material.roughness = Af32(
                node.recursive_property_value("float", "alpha")
                    .and_then(parse_f32)
                    .unwrap_or(0.02),
            );
        }
        "dielectric" | "roughdielectric" => {
            material.base_colour = AVec3(Vec3::ONE);
            material.spec_trans = Af32(0.95);
            material.roughness = Af32(
                node.recursive_property_value("float", "alpha")
                    .and_then(parse_f32)
                    .unwrap_or(0.02),
            );
            material.ior = Af32(
                node.recursive_property_value("float", "int_ior")
                    .and_then(parse_f32)
                    .unwrap_or(1.5),
            );
        }
        _ => {
            set_base_colour(node, "reflectance", &mut material, textures);
            set_base_colour(node, "diffuse_reflectance", &mut material, textures);
        }
    }

    material
}

fn set_base_colour(
    node: &XmlNode,
    property_name: &str,
    material: &mut Material,
    textures: &mut TextureLoader,
) {
    if let Some(colour) = node
        .recursive_property_value("rgb", property_name)
        .and_then(parse_vec3)
    {
        material.base_colour = AVec3(colour);
    }
    if let Some(filename) = node.recursive_texture_filename(property_name) {
        if let Some(index) = textures.intern(filename) {
            material.base_color_tex = Au32(index);
        }
    }
}

fn bitmap_filename(texture: &XmlNode) -> Option<&str> {
    texture
        .children_named("string")
        .find(|node| node.attr("name") == Some("filename"))
        .and_then(|node| node.attr("value"))
}

fn parse_matrix(value: &str) -> Option<Mat4> {
    let values = parse_f32_list(value);
    if values.len() != 16 {
        return None;
    }
    Some(Mat4::from_cols_array(&[
        values[0], values[4], values[8], values[12], values[1], values[5], values[9], values[13],
        values[2], values[6], values[10], values[14], values[3], values[7], values[11], values[15],
    ]))
}

fn parse_vec3(value: &str) -> Option<Vec3> {
    let values = parse_f32_list(value);
    (values.len() >= 3).then(|| Vec3::new(values[0], values[1], values[2]))
}

fn parse_f32(value: &str) -> Option<f32> {
    value.parse().ok()
}

fn parse_f32_list(value: &str) -> Vec<f32> {
    value
        .split([',', ' ', '\t', '\n', '\r'])
        .filter_map(|part| {
            let part = part.trim();
            (!part.is_empty())
                .then(|| part.parse::<f32>().ok())
                .flatten()
        })
        .collect()
}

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

    fn is_empty(&self) -> bool {
        !self.min.is_finite() || !self.max.is_finite()
    }
}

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

    fn decode_all(&self) -> Vec<TextureData> {
        self.paths
            .iter()
            .map(|path| {
                load_texture_file(path).unwrap_or_else(|e| {
                    eprintln!("  texture {} failed: {e:#}", path.display());
                    TextureData::default()
                })
            })
            .collect()
    }
}

fn resolve_texture(scene_dir: &Path, raw_name: &str) -> Option<PathBuf> {
    let raw_path = Path::new(raw_name.trim());
    let direct = scene_dir.join(raw_path);
    if direct.is_file() {
        return Some(direct);
    }

    let file_name = raw_path.file_name()?;
    for dir in [
        scene_dir.join("textures"),
        scene_dir.join("Textures"),
        scene_dir.to_path_buf(),
    ] {
        let direct = dir.join(file_name);
        if direct.is_file() {
            return Some(direct);
        }
        for ext in ["png", "jpg", "jpeg", "PNG", "JPG", "JPEG"] {
            let alt = direct.with_extension(ext);
            if alt.is_file() {
                return Some(alt);
            }
        }
    }

    None
}

fn load_texture_file(path: &Path) -> Result<TextureData> {
    let rgba = image::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .to_rgba8();
    let (width, height) = rgba.dimensions();
    Ok(TextureData {
        width,
        height,
        format: TextureFormat::R8G8B8A8,
        pixels: rgba.into_raw(),
    })
}

fn load_env_cubemap(scene_dir: &Path, emitter: &XmlNode) -> Result<TextureData> {
    const FACE: u32 = 256;

    let filename = emitter
        .property_value("string", "filename")
        .ok_or_else(|| anyhow!("envmap emitter is missing filename"))?;
    let path = resolve_texture(scene_dir, filename)
        .ok_or_else(|| anyhow!("failed to resolve envmap texture `{filename}`"))?;
    let scale = emitter
        .property_value("float", "scale")
        .and_then(parse_f32)
        .unwrap_or(1.0);

    let hdr = image::open(&path)
        .with_context(|| format!("open {}", path.display()))?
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

    let mut pixels = Vec::with_capacity(6 * (FACE * FACE) as usize * 8);
    for face in 0..6usize {
        for y in 0..FACE {
            for x in 0..FACE {
                let s = (x as f32 + 0.5) / FACE as f32 * 2.0 - 1.0;
                let t = (y as f32 + 0.5) / FACE as f32 * 2.0 - 1.0;
                let c = sample(face_dir(face, s, t));
                for ch in 0..3 {
                    let lit = (c[ch] * scale).max(0.0);
                    pixels.extend_from_slice(&f32_to_f16_bits(lit).to_le_bytes());
                }
                pixels.extend_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
            }
        }
    }

    Ok(TextureData {
        width: FACE,
        height: FACE,
        format: TextureFormat::R16G16B16A16F,
        pixels,
    })
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct MaterialKey {
    base: [u32; 3],
    emission: [u32; 3],
    metallic: u32,
    roughness: u32,
    spec_trans: u32,
    base_color_tex: u32,
    emission_tex: u32,
}

impl From<&Material> for MaterialKey {
    fn from(material: &Material) -> Self {
        Self {
            base: material.base_colour.0.to_array().map(f32::to_bits),
            emission: material.emission.0.to_array().map(f32::to_bits),
            metallic: material.metallic.0.to_bits(),
            roughness: material.roughness.0.to_bits(),
            spec_trans: material.spec_trans.0.to_bits(),
            base_color_tex: material.base_color_tex.0,
            emission_tex: material.emission_tex.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_row_major_mitsuba_matrix_translation() {
        let matrix = parse_matrix("1 0 0 4 0 1 0 5 0 0 1 6 0 0 0 1").unwrap();
        assert_eq!(
            matrix.transform_point3(Vec3::ZERO),
            Vec3::new(4.0, 5.0, 6.0)
        );
    }

    #[test]
    fn parses_bathroom_scene_xml_subset() {
        let xml = include_str!("../../scenes/mitsuba/bathroom2/scene.xml");
        let root = parse_xml_tree(xml).unwrap();
        let scene = root.child("scene").unwrap();
        let bsdf_count = scene.children_named("bsdf").count();
        let shape_count = scene.children_named("shape").count();

        assert!(bsdf_count >= 10);
        assert!(shape_count >= 60);
        assert!(scene.child("sensor").is_some());
        assert_eq!(
            scene
                .children_named("bsdf")
                .find(|node| node.attr("id") == Some("WoodBSDF"))
                .and_then(|node| node.recursive_texture_filename("diffuse_reflectance")),
            Some("textures/WoodPanel.png")
        );
    }

    #[test]
    #[ignore = "loads the full bathroom asset and builds its BVH"]
    fn loads_bathroom_scene() {
        let scene = Scene::from_mitsuba_xml("scenes/mitsuba/bathroom2/scene.xml").unwrap();
        assert!(scene.components.triangles.len() > 1_000);
        assert!(scene.components.textures.len() >= 3);
        assert!(!scene.components.mesh_light_sampler.tris.is_empty());
    }
}
