//! Minimal PBRT v3/v4 scene loader.
//!
//! The loader intentionally maps PBRT's broad scene description into the
//! renderer's existing triangle/material/texture buffers. It supports the
//! features used by the common `pbrt-v4-scenes` assets: includes, transforms,
//! cameras/film, named materials, imagemap textures, area/infinite/point
//! lights, `plymesh`, and inline `trianglemesh`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use flate2::read::GzDecoder;
use glam::{Mat3, Mat4, Vec2, Vec3, camera::rh::view};

use crate::types::viewport_uv;
use crate::{AMat4, AUVec2, AVec2, AVec3, Af32, Au32, Light, Material, SceneComponents, Triangle};

use super::{Scene, TextureData, TextureFormat, f32_to_f16_bits};

impl Scene {
    pub fn from_pbrt(path: &str) -> Result<Self> {
        let path = Path::new(path);
        println!("loading PBRT {}...", path.display());
        let start = Instant::now();

        let mut loader = PbrtLoader::new();
        loader.parse_file(path)?;
        let mut scene = Scene {
            root: serde_yaml::Value::default(),
            components: loader.finish(),
        };

        if scene.components.triangles.is_empty() {
            bail!(
                "PBRT scene {} did not produce any triangles",
                path.display()
            );
        }

        scene.build_bvh();
        scene.build_lights();
        println!("Triangles: {}", scene.components.triangles.len());
        println!("PBRT scene loaded in {:.2}s", start.elapsed().as_secs_f32());
        Ok(scene)
    }
}

#[derive(Clone, Debug)]
struct AttrState {
    transform: Mat4,
    material_index: u32,
    area_light: Option<Vec3>,
    reverse_orientation: bool,
}

impl Default for AttrState {
    fn default() -> Self {
        Self {
            transform: Mat4::IDENTITY,
            material_index: 0,
            area_light: None,
            reverse_orientation: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TextureBinding {
    index: u32,
    scale: Vec3,
}

struct PbrtLoader {
    components: SceneComponents,
    state: AttrState,
    stack: Vec<AttrState>,
    named_materials: HashMap<String, u32>,
    texture_bindings: HashMap<String, TextureBinding>,
    // keyed by (path, srgb): the same file can serve as both a color map
    // (sRGB) and a data map (linear), which need distinct GPU formats
    texture_paths: HashMap<(PathBuf, bool), u32>,
    scene_dir: Option<PathBuf>,
    include_stack: Vec<PathBuf>,
    warned: HashSet<String>,
    camera_from_look_at: bool,
}

impl PbrtLoader {
    fn new() -> Self {
        let mut components = SceneComponents::default();
        components.materials.push(Material::default());
        Self {
            components,
            state: AttrState::default(),
            stack: Vec::new(),
            named_materials: HashMap::new(),
            texture_bindings: HashMap::new(),
            texture_paths: HashMap::new(),
            scene_dir: None,
            include_stack: Vec::new(),
            warned: HashSet::new(),
            camera_from_look_at: false,
        }
    }

    fn finish(self) -> SceneComponents {
        self.components
    }

    fn parse_file(&mut self, path: &Path) -> Result<()> {
        let path = normalize_existing_path(path);
        if self.include_stack.is_empty() {
            self.scene_dir = Some(
                path.parent()
                    .unwrap_or_else(|| Path::new("."))
                    .to_path_buf(),
            );
        }
        if self.include_stack.iter().any(|p| p == &path) {
            bail!("recursive PBRT Include detected at {}", path.display());
        }
        self.include_stack.push(path.clone());

        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("failed to read PBRT file {}", path.display()))?;
        let tokens =
            tokenize(&text).with_context(|| format!("failed to tokenize {}", path.display()))?;
        let mut cursor = Cursor::new(tokens);
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));

        while !cursor.is_done() {
            let Some(command) = cursor.next_word()? else {
                break;
            };
            self.dispatch(&command, &mut cursor, base_dir)
                .with_context(|| {
                    format!("while parsing {} directive in {}", command, path.display())
                })?;
        }

        self.include_stack.pop();
        Ok(())
    }

    fn dispatch(&mut self, command: &str, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        match command {
            "WorldBegin" => {
                self.state = AttrState {
                    material_index: self.state.material_index,
                    ..AttrState::default()
                };
                self.stack.clear();
            }
            "WorldEnd" => {}
            "AttributeBegin" | "TransformBegin" => self.stack.push(self.state.clone()),
            "AttributeEnd" | "TransformEnd" => {
                self.state = self.stack.pop().unwrap_or_default();
            }
            "Identity" => self.state.transform = Mat4::IDENTITY,
            "Transform" => {
                self.state.transform = matrix_from_pbrt(&cursor.matrix16()?);
            }
            "ConcatTransform" => {
                self.state.transform *= matrix_from_pbrt(&cursor.matrix16()?);
            }
            "Translate" => {
                let v = cursor.fixed_f32::<3>()?;
                self.state.transform *= Mat4::from_translation(Vec3::new(v[0], v[1], v[2]));
            }
            "Scale" => {
                let v = cursor.fixed_f32::<3>()?;
                self.state.transform *= Mat4::from_scale(Vec3::new(v[0], v[1], v[2]));
            }
            "Rotate" => {
                let v = cursor.fixed_f32::<4>()?;
                let axis = Vec3::new(v[1], v[2], v[3]).normalize_or_zero();
                if axis.length_squared() > 0.0 {
                    self.state.transform *= Mat4::from_axis_angle(axis, v[0].to_radians());
                }
            }
            "LookAt" => self.parse_look_at(cursor)?,
            "Camera" => {
                let _kind = cursor.value_string()?;
                let params = cursor.params()?;
                self.apply_camera(&params);
            }
            "Film" => {
                let _kind = cursor.value_string()?;
                let params = cursor.params()?;
                self.apply_film(&params);
            }
            "Sampler" | "Integrator" | "PixelFilter" | "Accelerator" => {
                let _ = cursor.value_string();
                let _ = cursor.params()?;
            }
            "Include" => {
                let include = cursor.value_string()?;
                let include_path = self
                    .resolve_path(base_dir, &include, &["pbrt"])
                    .ok_or_else(|| anyhow!("PBRT include not found: {}", include))?;
                self.parse_file(&include_path)?;
            }
            "Texture" => self.parse_texture(cursor, base_dir)?,
            "MakeNamedMaterial" => self.parse_named_material(cursor, base_dir)?,
            "Material" => self.parse_inline_material(cursor, base_dir)?,
            "NamedMaterial" => {
                let name = cursor.value_string()?;
                self.state.material_index =
                    self.named_materials.get(&name).copied().unwrap_or_else(|| {
                        self.warn_once(format!("unknown material '{}'", name));
                        0
                    });
            }
            "AreaLightSource" => {
                let _kind = cursor.value_string()?;
                let params = cursor.params()?;
                self.state.area_light = Some(light_emission(&params));
            }
            "LightSource" => self.parse_light(cursor, base_dir)?,
            "Shape" => self.parse_shape(cursor, base_dir)?,
            "ReverseOrientation" => {
                self.state.reverse_orientation = !self.state.reverse_orientation;
            }
            "ObjectBegin" | "ObjectEnd" | "ObjectInstance" | "ActiveTransform"
            | "CoordinateSystem" | "CoordSysTransform" | "MediumInterface" => {
                self.warn_once(format!("PBRT directive '{}' is ignored", command));
                cursor.skip_statement();
            }
            other => {
                self.warn_once(format!("unsupported PBRT directive '{}'", other));
                cursor.skip_statement();
            }
        }
        Ok(())
    }

    fn parse_look_at(&mut self, cursor: &mut Cursor) -> Result<()> {
        let v = cursor.fixed_f32::<9>()?;
        let location = Vec3::new(v[0], v[1], v[2]);
        let target = Vec3::new(v[3], v[4], v[5]);
        let up = Vec3::new(v[6], v[7], v[8]).normalize_or_zero();
        let up = if up.length_squared() > 0.0 {
            up
        } else {
            Vec3::Y
        };
        let focus_distance = location.distance(target).max(0.001);
        self.components.camera.location = AVec3(location);
        self.components.camera.rotation =
            AMat4(view::look_at_mat4(location, target, up).transpose());
        self.components.camera.focus_distance = Af32(focus_distance);
        self.camera_from_look_at = true;
        Ok(())
    }

    fn apply_camera(&mut self, params: &ParamList) {
        if let Some(fov) = params.f32_any(&["fov"]) {
            self.components.camera.focal_length = Af32(1.0 / (fov.to_radians() * 0.5).tan());
        }
        if let Some(focus) = params.f32_any(&["focaldistance", "focusdistance"]) {
            self.components.camera.focus_distance = Af32(focus.max(0.001));
        }
        if let Some(lens) = params.f32_any(&["lensradius", "aperture"]) {
            self.components.camera.aperture_radius = Af32(lens.max(0.0));
        }

        if !self.camera_from_look_at {
            self.components.camera.location =
                AVec3(self.state.transform.transform_point3(Vec3::ZERO));
            self.components.camera.rotation = AMat4(self.state.transform);
        }
    }

    fn apply_film(&mut self, params: &ParamList) {
        let mut resolution = self.components.camera.resolution.0;
        if let Some(x) = params.u32_any(&["xresolution"]) {
            resolution.x = x.max(1);
        }
        if let Some(y) = params.u32_any(&["yresolution"]) {
            resolution.y = y.max(1);
        }
        self.components.camera.resolution = AUVec2(resolution);
        self.components.camera.view_port_uv = AVec2(viewport_uv(resolution));
    }

    fn parse_texture(&mut self, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        let name = cursor.value_string()?;
        let _class = cursor.value_string()?;
        let kind = cursor.value_string()?;
        let params = cursor.params()?;

        match kind.as_str() {
            "imagemap" => {
                if let Some(filename) = params.string_any(&["filename"]) {
                    if let Some(index) = self.intern_texture(base_dir, &filename, true) {
                        self.texture_bindings.insert(
                            name,
                            TextureBinding {
                                index,
                                scale: Vec3::ONE,
                            },
                        );
                    }
                }
            }
            "scale" => {
                let source = params
                    .string_any(&["tex", "texture"])
                    .and_then(|name| self.texture_bindings.get(&name).copied());
                if let Some(mut binding) = source {
                    binding.scale *= params
                        .vec3_any(&["scale"])
                        .unwrap_or_else(|| Vec3::splat(params.f32_any(&["scale"]).unwrap_or(1.0)));
                    self.texture_bindings.insert(name, binding);
                }
            }
            "constant" => {
                if let Some(color) = params.vec3_any(&["value"]) {
                    let index = self.push_constant_texture(color);
                    self.texture_bindings.insert(
                        name,
                        TextureBinding {
                            index,
                            scale: Vec3::ONE,
                        },
                    );
                }
            }
            other => self.warn_once(format!("PBRT texture type '{}' is ignored", other)),
        }

        Ok(())
    }

    fn parse_named_material(&mut self, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        let name = cursor.value_string()?;
        let params = cursor.params()?;
        let material = self.material_from_params(&params, base_dir);
        let index = self.components.materials.len() as u32;
        self.components.materials.push(material);
        self.named_materials.insert(name, index);
        Ok(())
    }

    fn parse_inline_material(&mut self, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        let kind = cursor.value_string()?;
        let mut params = cursor.params()?;
        if params.get("type").is_none() {
            params.params.push(Param {
                ty: "string".to_string(),
                name: "type".to_string(),
                values: vec![Atom::String(kind)],
            });
        }
        let material = self.material_from_params(&params, base_dir);
        let index = self.components.materials.len() as u32;
        self.components.materials.push(material);
        self.state.material_index = index;
        Ok(())
    }

    fn material_from_params(&mut self, params: &ParamList, base_dir: &Path) -> Material {
        let kind = params
            .string_any(&["type"])
            .unwrap_or_else(|| "diffuse".to_string())
            .to_ascii_lowercase();

        if kind == "mix" {
            if let Some(names) = params.strings_any(&["materials"]) {
                if names.len() >= 2 {
                    let amount = params.f32_any(&["amount"]).unwrap_or(0.5).clamp(0.0, 1.0);
                    let a = self
                        .named_materials
                        .get(&names[0])
                        .and_then(|&i| self.components.materials.get(i as usize))
                        .copied();
                    let b = self
                        .named_materials
                        .get(&names[1])
                        .and_then(|&i| self.components.materials.get(i as usize))
                        .copied();
                    if let (Some(a), Some(b)) = (a, b) {
                        return mix_material(a, b, amount);
                    }
                }
            }
        }

        let mut material = Material::default();
        material.roughness = Af32(
            params
                .f32_any(&["roughness", "interface.roughness", "conductor.roughness"])
                .unwrap_or_else(|| {
                    let u = params.f32_any(&["uroughness"]);
                    let v = params.f32_any(&["vroughness"]);
                    match (u, v) {
                        (Some(u), Some(v)) => (u + v) * 0.5,
                        (Some(u), None) => u,
                        (None, Some(v)) => v,
                        _ => 0.5,
                    }
                }),
        );

        material.ior = Af32(params.f32_any(&["eta", "ior", "index"]).unwrap_or(1.45));
        // pbrt's default conductor is copper (measured Cu eta/k); grey reads
        // as unfinished metal, so approximate the tint instead.
        let default_base = if kind.contains("conductor") {
            Vec3::new(0.95, 0.64, 0.54)
        } else {
            Vec3::splat(0.8)
        };
        material.base_colour = AVec3(
            params
                .vec3_any(&[
                    "reflectance",
                    "base",
                    "basecolor",
                    "base_color",
                    "Kd",
                    "color",
                ])
                .unwrap_or(default_base),
        );

        if let Some(binding) = self.bind_texture_param(
            params,
            &[
                "reflectance",
                "base",
                "basecolor",
                "base_color",
                "Kd",
                "color",
            ],
            base_dir,
        ) {
            material.base_color_tex = Au32(binding.index);
            material.base_colour = AVec3(binding.scale);
        }

        if let Some(binding) = self.bind_texture_param(params, &["normalmap", "bumpmap"], base_dir)
        {
            material.normal_tex = Au32(binding.index);
        } else if let Some(path) = params.string_any(&["normalmap", "bumpmap"]) {
            // Normal maps hold direction data, not color: upload linear.
            if let Some(index) = self.intern_texture(base_dir, &path, false) {
                material.normal_tex = Au32(index);
            }
        }

        if let Some(binding) = self.bind_texture_param(params, &["emission", "Le", "L"], base_dir) {
            material.emission_tex = Au32(binding.index);
            material.emission = AVec3(binding.scale);
        }

        material.emission = AVec3(
            params
                .vec3_any(&["emission", "Le", "L"])
                .unwrap_or(material.emission.0),
        );

        material.metallic = Af32(params.f32_any(&["metallic"]).unwrap_or_else(|| {
            if kind.contains("conductor") || kind.contains("metal") {
                1.0
            } else {
                0.0
            }
        }));

        if kind.contains("dielectric") || kind.contains("glass") {
            material.spec_trans = Af32(1.0);
            material.base_colour = AVec3(Vec3::ONE);
            material.roughness = Af32(material.roughness.0.min(0.05));
        }
        if kind.contains("subsurface") {
            material.subsurface = Af32(1.0);
        }

        material.shade_smooth = Au32(1);
        material
    }

    fn bind_texture_param(
        &mut self,
        params: &ParamList,
        names: &[&str],
        base_dir: &Path,
    ) -> Option<TextureBinding> {
        let texture_name = params.texture_string_any(names)?;
        if let Some(binding) = self.texture_bindings.get(&texture_name).copied() {
            return Some(binding);
        }
        self.intern_texture(base_dir, &texture_name, true)
            .map(|index| TextureBinding {
                index,
                scale: Vec3::ONE,
            })
    }

    fn parse_light(&mut self, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        let kind = cursor.value_string()?;
        let params = cursor.params()?;
        match kind.as_str() {
            "infinite" => {
                let scale = params
                    .vec3_any(&["scale"])
                    .unwrap_or_else(|| Vec3::splat(params.f32_any(&["scale"]).unwrap_or(1.0)));
                let l = params.vec3_any(&["L"]).unwrap_or(Vec3::ONE) * scale;
                let world_from_light = light_rotation(self.state.transform);
                if let Some(filename) = params.string_any(&["filename"]) {
                    if let Some(path) =
                        self.resolve_path(base_dir, &filename, &["exr", "hdr", "png", "jpg"])
                    {
                        match load_env_cubemap(&path, l, world_from_light) {
                            Ok(skybox) => self.components.skybox = skybox,
                            Err(e) => {
                                self.warn_once(format!(
                                    "infinite light texture {} failed: {e:#}",
                                    path.display()
                                ));
                                self.components.skybox = constant_skybox(l);
                            }
                        }
                    } else {
                        self.warn_once(format!("infinite light image not found: {}", filename));
                        self.components.skybox = constant_skybox(l);
                    }
                } else {
                    self.components.skybox = constant_skybox(l);
                }
            }
            "point" | "spot" => {
                let p = params.vec3_any(&["from", "p"]).unwrap_or(Vec3::ZERO);
                let intensity = params
                    .vec3_any(&["I", "L"])
                    .unwrap_or_else(|| Vec3::splat(params.f32_any(&["scale"]).unwrap_or(1.0)));
                self.components.lights.push(Light::point(
                    self.state.transform.transform_point3(p),
                    intensity,
                ));
            }
            other => self.warn_once(format!("PBRT light type '{}' is ignored", other)),
        }
        Ok(())
    }

    fn parse_shape(&mut self, cursor: &mut Cursor, base_dir: &Path) -> Result<()> {
        let kind = cursor.value_string()?;
        let params = cursor.params()?;
        let material_index = self.shape_material_index(&params);

        match kind.as_str() {
            "plymesh" => {
                let filename = params
                    .string_any(&["filename"])
                    .ok_or_else(|| anyhow!("plymesh missing string filename"))?;
                let path = self
                    .resolve_path(base_dir, &filename, &["ply", "ply.gz"])
                    .ok_or_else(|| anyhow!("PLY mesh not found: {}", filename))?;
                let mesh =
                    load_ply_mesh(&path).with_context(|| format!("load PLY {}", path.display()))?;
                append_mesh(
                    &mut self.components.triangles,
                    &mesh.positions,
                    mesh.normals.as_deref(),
                    mesh.uvs.as_deref(),
                    &mesh.faces,
                    material_index,
                    self.state.transform,
                    self.state.reverse_orientation,
                );
            }
            "trianglemesh" => {
                let positions = params
                    .vec3_array_any(&["P"])
                    .ok_or_else(|| anyhow!("trianglemesh missing point P"))?;
                let normals = params.vec3_array_any(&["N"]);
                let uvs = params.vec2_array_any(&["uv", "st"]);
                let faces = trianglemesh_faces(&params, positions.len());
                append_mesh(
                    &mut self.components.triangles,
                    &positions,
                    normals.as_deref(),
                    uvs.as_deref(),
                    &faces,
                    material_index,
                    self.state.transform,
                    self.state.reverse_orientation,
                );
            }
            "sphere" => {
                append_sphere(
                    &mut self.components.triangles,
                    material_index,
                    self.state.transform,
                    self.state.reverse_orientation,
                    params.f32_any(&["radius"]).unwrap_or(1.0),
                );
            }
            "disk" => {
                append_disk(
                    &mut self.components.triangles,
                    material_index,
                    self.state.transform,
                    self.state.reverse_orientation,
                    params.f32_any(&["radius"]).unwrap_or(1.0),
                    params.f32_any(&["height"]).unwrap_or(0.0),
                );
            }
            other => self.warn_once(format!("PBRT shape '{}' is ignored", other)),
        }

        Ok(())
    }

    /// Material for the shape being parsed. Area-light emission and a
    /// per-shape `"texture alpha"` cutout both clone the bound material so
    /// the override stays local to this shape.
    fn shape_material_index(&mut self, params: &ParamList) -> u32 {
        let alpha_tex = params
            .texture_string_any(&["alpha"])
            .and_then(|name| self.texture_bindings.get(&name).map(|b| b.index));
        let emission = self.state.area_light;
        if emission.is_none() && alpha_tex.is_none() {
            return self.state.material_index;
        }

        let mut material = self
            .components
            .materials
            .get(self.state.material_index as usize)
            .copied()
            .unwrap_or_default();
        if let Some(emission) = emission {
            material.emission = AVec3(emission);
        }
        if let Some(alpha_tex) = alpha_tex {
            material.alpha_tex = Au32(alpha_tex);
        }
        let index = self.components.materials.len() as u32;
        self.components.materials.push(material);
        index
    }

    fn resolve_path(&self, base_dir: &Path, raw: &str, extensions: &[&str]) -> Option<PathBuf> {
        resolve_path(base_dir, raw, extensions).or_else(|| {
            let scene_dir = self.scene_dir.as_deref()?;
            (scene_dir != base_dir)
                .then(|| resolve_path(scene_dir, raw, extensions))
                .flatten()
        })
    }

    fn intern_texture(&mut self, base_dir: &Path, raw: &str, srgb: bool) -> Option<u32> {
        let path = self.resolve_path(
            base_dir,
            raw,
            &[
                "png", "jpg", "jpeg", "tga", "tif", "tiff", "dds", "exr", "hdr",
            ],
        )?;
        let key = (normalize_existing_path(&path), srgb);
        if let Some(&index) = self.texture_paths.get(&key) {
            return Some(index);
        }

        let mut texture = load_texture_file(&key.0).unwrap_or_else(|e| {
            self.warn_once(format!("texture {} failed: {e:#}", key.0.display()));
            white_rgba_texture()
        });
        texture.srgb = srgb;
        let index = self.components.textures.len() as u32;
        self.components.textures.push(texture);
        self.texture_paths.insert(key, index);
        Some(index)
    }

    fn push_constant_texture(&mut self, color: Vec3) -> u32 {
        let rgba = [
            linear_to_srgb_u8(color.x),
            linear_to_srgb_u8(color.y),
            linear_to_srgb_u8(color.z),
            255,
        ];
        let index = self.components.textures.len() as u32;
        self.components.textures.push(TextureData {
            width: 1,
            height: 1,
            format: TextureFormat::R8G8B8A8,
            srgb: true,
            pixels: rgba.to_vec(),
        });
        index
    }

    fn warn_once(&mut self, message: String) {
        if self.warned.insert(message.clone()) {
            eprintln!("  PBRT warning: {message}");
        }
    }
}

// ---------------------------------------------------------------------------
// Tokenization and parameter lists
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Word(String),
    String(String),
    LBracket,
    RBracket,
}

fn tokenize(text: &str) -> Result<Vec<Token>> {
    let mut tokens = Vec::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '#' => {
                for ch in chars.by_ref() {
                    if ch == '\n' {
                        break;
                    }
                }
            }
            '[' => tokens.push(Token::LBracket),
            ']' => tokens.push(Token::RBracket),
            '"' => {
                let mut s = String::new();
                let mut closed = false;
                while let Some(ch) = chars.next() {
                    match ch {
                        '"' => {
                            closed = true;
                            break;
                        }
                        '\\' => {
                            if let Some(next) = chars.next() {
                                s.push(next);
                            }
                        }
                        _ => s.push(ch),
                    }
                }
                if !closed {
                    bail!("unterminated string literal");
                }
                tokens.push(Token::String(s));
            }
            ch if ch.is_whitespace() => {}
            ch => {
                let mut s = String::new();
                s.push(ch);
                while let Some(&next) = chars.peek() {
                    if next.is_whitespace() || next == '[' || next == ']' || next == '#' {
                        break;
                    }
                    s.push(chars.next().unwrap());
                }
                tokens.push(Token::Word(s));
            }
        }
    }

    Ok(tokens)
}

struct Cursor {
    tokens: Vec<Token>,
    pos: usize,
}

impl Cursor {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn is_done(&self) -> bool {
        self.pos >= self.tokens.len()
    }

    fn next_word(&mut self) -> Result<Option<String>> {
        while matches!(self.tokens.get(self.pos), Some(Token::RBracket)) {
            self.pos += 1;
        }
        if self.is_done() {
            return Ok(None);
        }
        match self.tokens.get(self.pos).cloned() {
            Some(Token::Word(word)) => {
                self.pos += 1;
                Ok(Some(word))
            }
            Some(tok) => bail!("expected PBRT directive, found {:?}", tok),
            None => Ok(None),
        }
    }

    fn value_string(&mut self) -> Result<String> {
        match self.tokens.get(self.pos).cloned() {
            Some(Token::String(s) | Token::Word(s)) => {
                self.pos += 1;
                Ok(s)
            }
            Some(Token::LBracket) => {
                self.pos += 1;
                let s = self.value_string()?;
                self.expect_rbracket()?;
                Ok(s)
            }
            other => bail!("expected value string, found {:?}", other),
        }
    }

    fn fixed_f32<const N: usize>(&mut self) -> Result<[f32; N]> {
        let mut out = [0.0; N];
        for value in &mut out {
            *value = self.number()?;
        }
        Ok(out)
    }

    fn number(&mut self) -> Result<f32> {
        match self.tokens.get(self.pos).cloned() {
            Some(Token::Word(s) | Token::String(s)) => {
                self.pos += 1;
                s.parse::<f32>()
                    .with_context(|| format!("expected number, found '{}'", s))
            }
            Some(Token::LBracket) => {
                self.pos += 1;
                let n = self.number()?;
                self.expect_rbracket()?;
                Ok(n)
            }
            other => bail!("expected number, found {:?}", other),
        }
    }

    fn matrix16(&mut self) -> Result<[f32; 16]> {
        match self.tokens.get(self.pos) {
            Some(Token::LBracket) => self.pos += 1,
            other => bail!("expected matrix '[', found {:?}", other),
        }
        let mut out = [0.0; 16];
        for value in &mut out {
            *value = self.number()?;
        }
        self.expect_rbracket()?;
        Ok(out)
    }

    fn params(&mut self) -> Result<ParamList> {
        let mut params = Vec::new();
        while !self.is_done() && !is_directive(self.tokens.get(self.pos).unwrap()) {
            let key = match self.tokens.get(self.pos).cloned() {
                Some(Token::String(s)) => {
                    self.pos += 1;
                    s
                }
                Some(tok) => bail!("expected PBRT parameter name, found {:?}", tok),
                None => break,
            };
            let (ty, name) = split_param_key(&key);
            let values = self.param_values()?;
            params.push(Param { ty, name, values });
        }
        Ok(ParamList { params })
    }

    fn param_values(&mut self) -> Result<Vec<Atom>> {
        if matches!(self.tokens.get(self.pos), Some(Token::LBracket)) {
            self.pos += 1;
            let mut values = Vec::new();
            while !self.is_done() && !matches!(self.tokens.get(self.pos), Some(Token::RBracket)) {
                values.push(self.atom()?);
            }
            self.expect_rbracket()?;
            Ok(values)
        } else {
            Ok(vec![self.atom()?])
        }
    }

    fn atom(&mut self) -> Result<Atom> {
        match self.tokens.get(self.pos).cloned() {
            Some(Token::String(s)) => {
                self.pos += 1;
                Ok(Atom::String(s))
            }
            Some(Token::Word(s)) => {
                self.pos += 1;
                Ok(Atom::Word(s))
            }
            other => bail!("expected parameter value, found {:?}", other),
        }
    }

    fn expect_rbracket(&mut self) -> Result<()> {
        match self.tokens.get(self.pos) {
            Some(Token::RBracket) => {
                self.pos += 1;
                Ok(())
            }
            other => bail!("expected ']', found {:?}", other),
        }
    }

    fn skip_statement(&mut self) {
        while !self.is_done() && !is_directive(self.tokens.get(self.pos).unwrap()) {
            self.pos += 1;
        }
    }
}

#[derive(Clone, Debug)]
struct ParamList {
    params: Vec<Param>,
}

#[derive(Clone, Debug)]
struct Param {
    ty: String,
    name: String,
    values: Vec<Atom>,
}

#[derive(Clone, Debug)]
enum Atom {
    Word(String),
    String(String),
}

impl Atom {
    fn as_str(&self) -> &str {
        match self {
            Atom::Word(s) | Atom::String(s) => s,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        self.as_str().parse().ok()
    }

    fn as_i32(&self) -> Option<i32> {
        self.as_str().parse().ok()
    }
}

impl ParamList {
    fn get(&self, name: &str) -> Option<&Param> {
        self.params
            .iter()
            .rev()
            .find(|p| p.name.eq_ignore_ascii_case(name))
    }

    fn get_typed(&self, name: &str, ty: &str) -> Option<&Param> {
        self.params
            .iter()
            .rev()
            .find(|p| p.name.eq_ignore_ascii_case(name) && p.ty.eq_ignore_ascii_case(ty))
    }

    fn get_any(&self, names: &[&str]) -> Option<&Param> {
        names.iter().find_map(|name| self.get(name))
    }

    fn f32_any(&self, names: &[&str]) -> Option<f32> {
        self.get_any(names)?.values.first()?.as_f32()
    }

    fn u32_any(&self, names: &[&str]) -> Option<u32> {
        self.get_any(names)?
            .values
            .first()?
            .as_i32()
            .and_then(|v| u32::try_from(v).ok())
    }

    fn string_any(&self, names: &[&str]) -> Option<String> {
        self.get_any(names)?
            .values
            .first()
            .map(|v| v.as_str().to_string())
    }

    fn strings_any(&self, names: &[&str]) -> Option<Vec<String>> {
        Some(
            self.get_any(names)?
                .values
                .iter()
                .map(|v| v.as_str().to_string())
                .collect(),
        )
    }

    fn texture_string_any(&self, names: &[&str]) -> Option<String> {
        names
            .iter()
            .find_map(|name| self.get_typed(name, "texture"))
            .and_then(|p| p.values.first())
            .map(|v| v.as_str().to_string())
    }

    fn vec3_any(&self, names: &[&str]) -> Option<Vec3> {
        let p = self.get_any(names)?;
        if p.values.len() >= 3 {
            Some(Vec3::new(
                p.values[0].as_f32()?,
                p.values[1].as_f32()?,
                p.values[2].as_f32()?,
            ))
        } else {
            p.values.first()?.as_f32().map(Vec3::splat)
        }
    }

    fn vec3_array_any(&self, names: &[&str]) -> Option<Vec<Vec3>> {
        let p = self.get_any(names)?;
        let nums: Vec<f32> = p.values.iter().filter_map(Atom::as_f32).collect();
        if nums.len() < 3 {
            return None;
        }
        Some(
            nums.chunks_exact(3)
                .map(|c| Vec3::new(c[0], c[1], c[2]))
                .collect(),
        )
    }

    fn vec2_array_any(&self, names: &[&str]) -> Option<Vec<Vec2>> {
        let p = self.get_any(names)?;
        let nums: Vec<f32> = p.values.iter().filter_map(Atom::as_f32).collect();
        if nums.len() < 2 {
            return None;
        }
        Some(
            nums.chunks_exact(2)
                .map(|c| Vec2::new(c[0], c[1]))
                .collect(),
        )
    }

    fn i32_array_any(&self, names: &[&str]) -> Option<Vec<i32>> {
        Some(
            self.get_any(names)?
                .values
                .iter()
                .filter_map(Atom::as_i32)
                .collect(),
        )
    }
}

fn split_param_key(key: &str) -> (String, String) {
    let mut parts = key.splitn(2, char::is_whitespace);
    let ty = parts.next().unwrap_or("").trim().to_string();
    let name = parts.next().unwrap_or("").trim().to_string();
    (ty, name)
}

fn is_directive(token: &Token) -> bool {
    let Token::Word(word) = token else {
        return false;
    };
    matches!(
        word.as_str(),
        "Accelerator"
            | "ActiveTransform"
            | "AreaLightSource"
            | "AttributeBegin"
            | "AttributeEnd"
            | "Camera"
            | "ConcatTransform"
            | "CoordinateSystem"
            | "CoordSysTransform"
            | "Film"
            | "Identity"
            | "Include"
            | "Integrator"
            | "LightSource"
            | "LookAt"
            | "MakeNamedMaterial"
            | "Material"
            | "MediumInterface"
            | "NamedMaterial"
            | "ObjectBegin"
            | "ObjectEnd"
            | "ObjectInstance"
            | "PixelFilter"
            | "ReverseOrientation"
            | "Rotate"
            | "Sampler"
            | "Scale"
            | "Shape"
            | "Texture"
            | "Transform"
            | "TransformBegin"
            | "TransformEnd"
            | "Translate"
            | "WorldBegin"
            | "WorldEnd"
    )
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

struct PlyMesh {
    positions: Vec<Vec3>,
    normals: Option<Vec<Vec3>>,
    uvs: Option<Vec<Vec2>>,
    faces: Vec<Vec<u32>>,
}

fn append_mesh(
    triangles: &mut Vec<Triangle>,
    positions: &[Vec3],
    normals: Option<&[Vec3]>,
    uvs: Option<&[Vec2]>,
    faces: &[Vec<u32>],
    material_index: u32,
    transform: Mat4,
    reverse_orientation: bool,
) {
    let transform_swaps_handedness = transform.determinant() < 0.0;
    let flip_winding = reverse_orientation ^ transform_swaps_handedness;
    let normal_transform = transform.inverse().transpose();
    let normal_sign = if reverse_orientation { -1.0 } else { 1.0 };

    for face in faces {
        if face.len() < 3 {
            continue;
        }
        for i in 1..face.len() - 1 {
            let mut idx = [face[0] as usize, face[i] as usize, face[i + 1] as usize];
            if flip_winding {
                idx.swap(1, 2);
            }
            if idx.iter().any(|&i| i >= positions.len()) {
                continue;
            }

            let verts = [
                transform.transform_point3(positions[idx[0]]),
                transform.transform_point3(positions[idx[1]]),
                transform.transform_point3(positions[idx[2]]),
            ];

            let tri_normals = if let Some(normals) = normals {
                if idx.iter().all(|&i| i < normals.len()) {
                    [
                        (normal_transform.transform_vector3(normals[idx[0]]) * normal_sign)
                            .normalize_or_zero(),
                        (normal_transform.transform_vector3(normals[idx[1]]) * normal_sign)
                            .normalize_or_zero(),
                        (normal_transform.transform_vector3(normals[idx[2]]) * normal_sign)
                            .normalize_or_zero(),
                    ]
                } else {
                    flat_normals(verts)
                }
            } else {
                flat_normals(verts)
            };

            let tri_uvs = if let Some(uvs) = uvs {
                if idx.iter().all(|&i| i < uvs.len()) {
                    [uvs[idx[0]], uvs[idx[1]], uvs[idx[2]]]
                } else {
                    [Vec2::ZERO; 3]
                }
            } else {
                [Vec2::ZERO; 3]
            };

            triangles.push(Triangle {
                material_index: Au32(material_index),
                is_sphere: Au32(0),
                vertices: [AVec3(verts[0]), AVec3(verts[1]), AVec3(verts[2])],
                normals: [
                    AVec3(tri_normals[0]),
                    AVec3(tri_normals[1]),
                    AVec3(tri_normals[2]),
                ],
                uvs: [AVec2(tri_uvs[0]), AVec2(tri_uvs[1]), AVec2(tri_uvs[2])],
            });
        }
    }
}

fn flat_normals(verts: [Vec3; 3]) -> [Vec3; 3] {
    let n = (verts[1] - verts[0])
        .cross(verts[2] - verts[0])
        .normalize_or_zero();
    [n; 3]
}

fn trianglemesh_faces(params: &ParamList, vertex_count: usize) -> Vec<Vec<u32>> {
    if let Some(indices) = params.i32_array_any(&["indices"]) {
        return indices
            .chunks_exact(3)
            .map(|c| vec![c[0] as u32, c[1] as u32, c[2] as u32])
            .collect();
    }
    (0..vertex_count as u32)
        .collect::<Vec<_>>()
        .chunks_exact(3)
        .map(|c| c.to_vec())
        .collect()
}

fn append_sphere(
    triangles: &mut Vec<Triangle>,
    material_index: u32,
    transform: Mat4,
    reverse_orientation: bool,
    radius: f32,
) {
    const SLICES: usize = 32;
    const STACKS: usize = 16;

    let mut positions = Vec::with_capacity((SLICES + 1) * (STACKS + 1));
    let mut normals = Vec::with_capacity((SLICES + 1) * (STACKS + 1));
    let mut uvs = Vec::with_capacity((SLICES + 1) * (STACKS + 1));
    for y in 0..=STACKS {
        let v = y as f32 / STACKS as f32;
        let theta = v * std::f32::consts::PI;
        let sin_theta = theta.sin();
        let cos_theta = theta.cos();
        for x in 0..=SLICES {
            let u = x as f32 / SLICES as f32;
            let phi = u * std::f32::consts::TAU;
            let n = Vec3::new(phi.cos() * sin_theta, cos_theta, phi.sin() * sin_theta);
            positions.push(n * radius);
            normals.push(n);
            uvs.push(Vec2::new(u, v));
        }
    }

    let row = SLICES + 1;
    let mut faces = Vec::new();
    for y in 0..STACKS {
        for x in 0..SLICES {
            let a = (y * row + x) as u32;
            let b = a + 1;
            let c = ((y + 1) * row + x) as u32;
            let d = c + 1;
            faces.push(vec![a, c, b]);
            faces.push(vec![b, c, d]);
        }
    }

    append_mesh(
        triangles,
        &positions,
        Some(&normals),
        Some(&uvs),
        &faces,
        material_index,
        transform,
        reverse_orientation,
    );
}

fn append_disk(
    triangles: &mut Vec<Triangle>,
    material_index: u32,
    transform: Mat4,
    reverse_orientation: bool,
    radius: f32,
    height: f32,
) {
    const SEGMENTS: usize = 64;
    let mut positions = Vec::with_capacity(SEGMENTS + 1);
    let mut normals = Vec::with_capacity(SEGMENTS + 1);
    let mut uvs = Vec::with_capacity(SEGMENTS + 1);
    positions.push(Vec3::new(0.0, 0.0, height));
    normals.push(Vec3::Z);
    uvs.push(Vec2::new(0.5, 0.5));
    for i in 0..SEGMENTS {
        let a = i as f32 / SEGMENTS as f32 * std::f32::consts::TAU;
        let p = Vec3::new(a.cos() * radius, a.sin() * radius, height);
        positions.push(p);
        normals.push(Vec3::Z);
        uvs.push(Vec2::new(
            0.5 + 0.5 * p.x / radius.max(0.001),
            0.5 + 0.5 * p.y / radius.max(0.001),
        ));
    }
    let faces: Vec<Vec<u32>> = (0..SEGMENTS)
        .map(|i| vec![0, (i + 1) as u32, ((i + 1) % SEGMENTS + 1) as u32])
        .collect();
    append_mesh(
        triangles,
        &positions,
        Some(&normals),
        Some(&uvs),
        &faces,
        material_index,
        transform,
        reverse_orientation,
    );
}

// ---------------------------------------------------------------------------
// PLY
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlyFormat {
    Ascii,
    BinaryLittle,
}

#[derive(Clone, Copy, Debug)]
enum PlyType {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

#[derive(Clone, Debug)]
struct PlyProperty {
    name: String,
    ty: PlyType,
    list: Option<(PlyType, PlyType)>,
}

#[derive(Clone, Debug)]
struct PlyElement {
    name: String,
    count: usize,
    properties: Vec<PlyProperty>,
}

fn load_ply_mesh(path: &Path) -> Result<PlyMesh> {
    let bytes = read_maybe_gzip(path)?;
    let (header, data_start) = ply_header(&bytes)?;
    let (format, elements) = parse_ply_header(&header)?;
    match format {
        PlyFormat::Ascii => parse_ascii_ply(&bytes[data_start..], &elements),
        PlyFormat::BinaryLittle => parse_binary_ply(&bytes[data_start..], &elements),
    }
}

fn read_maybe_gzip(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gz"))
    {
        GzDecoder::new(File::open(path)?).read_to_end(&mut bytes)?;
    } else {
        File::open(path)?.read_to_end(&mut bytes)?;
    }
    Ok(bytes)
}

fn ply_header(bytes: &[u8]) -> Result<(String, usize)> {
    let marker = b"end_header";
    let start = bytes
        .windows(marker.len())
        .position(|w| w == marker)
        .ok_or_else(|| anyhow!("PLY missing end_header"))?;
    let mut data_start = start + marker.len();
    while data_start < bytes.len() && bytes[data_start] != b'\n' {
        data_start += 1;
    }
    if data_start < bytes.len() {
        data_start += 1;
    }
    let header = String::from_utf8_lossy(&bytes[..data_start]).to_string();
    Ok((header, data_start))
}

fn parse_ply_header(header: &str) -> Result<(PlyFormat, Vec<PlyElement>)> {
    let mut format = None;
    let mut elements = Vec::new();

    for line in header.lines() {
        let line = line.trim();
        if line.is_empty() || line == "ply" || line.starts_with("comment") {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["format", "ascii", ..] => format = Some(PlyFormat::Ascii),
            ["format", "binary_little_endian", ..] => format = Some(PlyFormat::BinaryLittle),
            ["format", other, ..] => bail!("unsupported PLY format '{}'", other),
            ["element", name, count] => elements.push(PlyElement {
                name: (*name).to_string(),
                count: count.parse()?,
                properties: Vec::new(),
            }),
            ["property", "list", count_ty, item_ty, name] => {
                let element = elements
                    .last_mut()
                    .ok_or_else(|| anyhow!("PLY property before element"))?;
                element.properties.push(PlyProperty {
                    name: (*name).to_string(),
                    ty: parse_ply_type(item_ty)?,
                    list: Some((parse_ply_type(count_ty)?, parse_ply_type(item_ty)?)),
                });
            }
            ["property", ty, name] => {
                let element = elements
                    .last_mut()
                    .ok_or_else(|| anyhow!("PLY property before element"))?;
                element.properties.push(PlyProperty {
                    name: (*name).to_string(),
                    ty: parse_ply_type(ty)?,
                    list: None,
                });
            }
            ["end_header"] => break,
            _ => {}
        }
    }

    Ok((
        format.ok_or_else(|| anyhow!("PLY missing format"))?,
        elements,
    ))
}

fn parse_ply_type(s: &str) -> Result<PlyType> {
    match s {
        "char" | "int8" => Ok(PlyType::I8),
        "uchar" | "uint8" => Ok(PlyType::U8),
        "short" | "int16" => Ok(PlyType::I16),
        "ushort" | "uint16" => Ok(PlyType::U16),
        "int" | "int32" => Ok(PlyType::I32),
        "uint" | "uint32" => Ok(PlyType::U32),
        "float" | "float32" => Ok(PlyType::F32),
        "double" | "float64" => Ok(PlyType::F64),
        other => bail!("unsupported PLY property type '{}'", other),
    }
}

fn parse_binary_ply(data: &[u8], elements: &[PlyElement]) -> Result<PlyMesh> {
    let mut offset = 0;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut has_normals = false;
    let mut has_uvs = false;
    let mut faces = Vec::new();

    for element in elements {
        match element.name.as_str() {
            "vertex" => {
                positions.reserve(element.count);
                normals.reserve(element.count);
                uvs.reserve(element.count);
                for _ in 0..element.count {
                    let mut p = Vec3::ZERO;
                    let mut n = Vec3::ZERO;
                    let mut uv = Vec2::ZERO;
                    for prop in &element.properties {
                        if let Some((count_ty, item_ty)) = prop.list {
                            let count = read_scalar(data, &mut offset, count_ty)? as usize;
                            for _ in 0..count {
                                let _ = read_scalar(data, &mut offset, item_ty)?;
                            }
                            continue;
                        }
                        let value = read_scalar(data, &mut offset, prop.ty)? as f32;
                        match prop.name.as_str() {
                            "x" => p.x = value,
                            "y" => p.y = value,
                            "z" => p.z = value,
                            "nx" => {
                                n.x = value;
                                has_normals = true;
                            }
                            "ny" => {
                                n.y = value;
                                has_normals = true;
                            }
                            "nz" => {
                                n.z = value;
                                has_normals = true;
                            }
                            "u" | "s" | "texture_u" | "texture_s" => {
                                uv.x = value;
                                has_uvs = true;
                            }
                            "v" | "t" | "texture_v" | "texture_t" => {
                                uv.y = value;
                                has_uvs = true;
                            }
                            _ => {}
                        }
                    }
                    positions.push(p);
                    normals.push(n);
                    uvs.push(uv);
                }
            }
            "face" => {
                faces.reserve(element.count);
                for _ in 0..element.count {
                    let mut face = None;
                    for prop in &element.properties {
                        if let Some((count_ty, item_ty)) = prop.list {
                            let count = read_scalar(data, &mut offset, count_ty)? as usize;
                            let mut indices = Vec::with_capacity(count);
                            for _ in 0..count {
                                indices.push(read_scalar(data, &mut offset, item_ty)? as u32);
                            }
                            if prop.name == "vertex_indices" || prop.name == "vertex_index" {
                                face = Some(indices);
                            }
                        } else {
                            let _ = read_scalar(data, &mut offset, prop.ty)?;
                        }
                    }
                    if let Some(face) = face {
                        faces.push(face);
                    }
                }
            }
            _ => skip_binary_element(data, &mut offset, element)?,
        }
    }

    Ok(PlyMesh {
        positions,
        normals: has_normals.then_some(normals),
        uvs: has_uvs.then_some(uvs),
        faces,
    })
}

fn parse_ascii_ply(data: &[u8], elements: &[PlyElement]) -> Result<PlyMesh> {
    let text = std::str::from_utf8(data)?;
    let mut words = text.split_whitespace();
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut has_normals = false;
    let mut has_uvs = false;
    let mut faces = Vec::new();

    for element in elements {
        match element.name.as_str() {
            "vertex" => {
                for _ in 0..element.count {
                    let mut p = Vec3::ZERO;
                    let mut n = Vec3::ZERO;
                    let mut uv = Vec2::ZERO;
                    for prop in &element.properties {
                        if let Some((_, _)) = prop.list {
                            let count = next_word(&mut words)?.parse::<usize>()?;
                            for _ in 0..count {
                                let _ = next_word(&mut words)?;
                            }
                            continue;
                        }
                        let value = next_word(&mut words)?.parse::<f32>()?;
                        match prop.name.as_str() {
                            "x" => p.x = value,
                            "y" => p.y = value,
                            "z" => p.z = value,
                            "nx" => {
                                n.x = value;
                                has_normals = true;
                            }
                            "ny" => {
                                n.y = value;
                                has_normals = true;
                            }
                            "nz" => {
                                n.z = value;
                                has_normals = true;
                            }
                            "u" | "s" | "texture_u" | "texture_s" => {
                                uv.x = value;
                                has_uvs = true;
                            }
                            "v" | "t" | "texture_v" | "texture_t" => {
                                uv.y = value;
                                has_uvs = true;
                            }
                            _ => {}
                        }
                    }
                    positions.push(p);
                    normals.push(n);
                    uvs.push(uv);
                }
            }
            "face" => {
                for _ in 0..element.count {
                    let mut face = None;
                    for prop in &element.properties {
                        if prop.list.is_some() {
                            let count = next_word(&mut words)?.parse::<usize>()?;
                            let mut indices = Vec::with_capacity(count);
                            for _ in 0..count {
                                indices.push(next_word(&mut words)?.parse::<u32>()?);
                            }
                            if prop.name == "vertex_indices" || prop.name == "vertex_index" {
                                face = Some(indices);
                            }
                        } else {
                            let _ = next_word(&mut words)?;
                        }
                    }
                    if let Some(face) = face {
                        faces.push(face);
                    }
                }
            }
            _ => {
                for _ in 0..element.count {
                    for prop in &element.properties {
                        if prop.list.is_some() {
                            let count = next_word(&mut words)?.parse::<usize>()?;
                            for _ in 0..count {
                                let _ = next_word(&mut words)?;
                            }
                        } else {
                            let _ = next_word(&mut words)?;
                        }
                    }
                }
            }
        }
    }

    Ok(PlyMesh {
        positions,
        normals: has_normals.then_some(normals),
        uvs: has_uvs.then_some(uvs),
        faces,
    })
}

fn next_word<'a>(words: &mut impl Iterator<Item = &'a str>) -> Result<&'a str> {
    words.next().ok_or_else(|| anyhow!("unexpected EOF in PLY"))
}

fn skip_binary_element(data: &[u8], offset: &mut usize, element: &PlyElement) -> Result<()> {
    for _ in 0..element.count {
        for prop in &element.properties {
            if let Some((count_ty, item_ty)) = prop.list {
                let count = read_scalar(data, offset, count_ty)? as usize;
                for _ in 0..count {
                    let _ = read_scalar(data, offset, item_ty)?;
                }
            } else {
                let _ = read_scalar(data, offset, prop.ty)?;
            }
        }
    }
    Ok(())
}

fn read_scalar(data: &[u8], offset: &mut usize, ty: PlyType) -> Result<f64> {
    Ok(match ty {
        PlyType::I8 => take::<1>(data, offset)?[0] as i8 as f64,
        PlyType::U8 => take::<1>(data, offset)?[0] as f64,
        PlyType::I16 => i16::from_le_bytes(take(data, offset)?) as f64,
        PlyType::U16 => u16::from_le_bytes(take(data, offset)?) as f64,
        PlyType::I32 => i32::from_le_bytes(take(data, offset)?) as f64,
        PlyType::U32 => u32::from_le_bytes(take(data, offset)?) as f64,
        PlyType::F32 => f32::from_le_bytes(take(data, offset)?) as f64,
        PlyType::F64 => f64::from_le_bytes(take(data, offset)?),
    })
}

fn take<const N: usize>(data: &[u8], offset: &mut usize) -> Result<[u8; N]> {
    if *offset + N > data.len() {
        bail!("unexpected EOF in binary PLY");
    }
    let mut out = [0u8; N];
    out.copy_from_slice(&data[*offset..*offset + N]);
    *offset += N;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Textures and lights
// ---------------------------------------------------------------------------

fn load_texture_file(path: &Path) -> Result<TextureData> {
    let is_dds = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("dds"));

    let rgba = if is_dds {
        let dds = image_dds::ddsfile::Dds::read(File::open(path)?)?;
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
        srgb: true,
        pixels: rgba.into_raw(),
    })
}

fn white_rgba_texture() -> TextureData {
    TextureData {
        width: 1,
        height: 1,
        format: TextureFormat::R8G8B8A8,
        srgb: true,
        pixels: vec![255, 255, 255, 255],
    }
}

/// Bake an infinite-light image into the skybox cubemap. Parameterization
/// (equal-area octahedral vs lat-long) and filtering live in
/// [`super::bake_env_cubemap`]; `world_from_light` is the rotation part of
/// the light's CTM.
fn load_env_cubemap(
    path: &Path,
    scale: Vec3,
    world_from_light: Option<Mat3>,
) -> Result<TextureData> {
    let hdr = image::open(path)
        .with_context(|| format!("open {}", path.display()))?
        .to_rgb32f();
    Ok(super::bake_env_cubemap(&hdr, scale, world_from_light))
}

fn constant_skybox(color: Vec3) -> TextureData {
    let mut pixels = Vec::with_capacity(6 * 8);
    for _ in 0..6 {
        write_f16_rgba(&mut pixels, color.max(Vec3::ZERO), 1.0);
    }
    TextureData {
        width: 1,
        height: 1,
        format: TextureFormat::R16G16B16A16F,
        srgb: true,
        pixels,
    }
}

fn write_f16_rgba(pixels: &mut Vec<u8>, rgb: Vec3, a: f32) {
    for ch in rgb.to_array() {
        pixels.extend_from_slice(&f32_to_f16_bits(ch).to_le_bytes());
    }
    pixels.extend_from_slice(&f32_to_f16_bits(a).to_le_bytes());
}

fn light_emission(params: &ParamList) -> Vec3 {
    let l = params.vec3_any(&["L", "Le"]).unwrap_or(Vec3::ONE);
    let scale = params
        .vec3_any(&["scale"])
        .unwrap_or_else(|| Vec3::splat(params.f32_any(&["scale"]).unwrap_or(1.0)));
    l * scale
}

// ---------------------------------------------------------------------------
// Misc helpers
// ---------------------------------------------------------------------------

fn matrix_from_pbrt(values: &[f32; 16]) -> Mat4 {
    Mat4::from_cols_array(values)
}

/// Rotation part of a light's CTM (light-to-world), with scale stripped.
/// None when the transform is identity-ish or degenerate.
fn light_rotation(transform: Mat4) -> Option<Mat3> {
    let m = Mat3::from_mat4(transform);
    let rot = Mat3::from_cols(
        m.x_axis.normalize_or_zero(),
        m.y_axis.normalize_or_zero(),
        m.z_axis.normalize_or_zero(),
    );
    if rot.determinant().abs() < 0.5 || rot.abs_diff_eq(Mat3::IDENTITY, 1e-6) {
        None
    } else {
        Some(rot)
    }
}

fn mix_material(a: Material, b: Material, amount: f32) -> Material {
    let lerp = |x: f32, y: f32| x * (1.0 - amount) + y * amount;
    let mut out = a;
    out.base_colour = AVec3(a.base_colour.0.lerp(b.base_colour.0, amount));
    out.emission = AVec3(a.emission.0.lerp(b.emission.0, amount));
    out.metallic = Af32(lerp(a.metallic.0, b.metallic.0));
    out.roughness = Af32(lerp(a.roughness.0, b.roughness.0));
    out.spec_trans = Af32(lerp(a.spec_trans.0, b.spec_trans.0));
    out.ior = Af32(lerp(a.ior.0, b.ior.0));
    if amount >= 0.5 {
        out.base_color_tex = b.base_color_tex;
        out.metallic_roughness_tex = b.metallic_roughness_tex;
        out.normal_tex = b.normal_tex;
        out.emission_tex = b.emission_tex;
    }
    out
}

fn resolve_path(base_dir: &Path, raw: &str, extensions: &[&str]) -> Option<PathBuf> {
    let raw = raw.trim();
    let mut candidates = Vec::new();
    candidates.push(raw.to_string());
    if let Some((prefix, rest)) = raw.split_once(':') {
        if !prefix.contains(['/', '\\']) {
            candidates.push(rest.to_string());
        }
    }

    for candidate in candidates {
        let path = Path::new(&candidate);
        let direct = if path.is_absolute() {
            path.to_path_buf()
        } else {
            base_dir.join(path)
        };
        if direct.is_file() {
            return Some(direct);
        }

        for ext in extensions {
            let with_ext = direct.with_extension(ext);
            if with_ext.is_file() {
                return Some(with_ext);
            }
        }
    }

    None
}

fn normalize_existing_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn linear_to_srgb_u8(x: f32) -> u8 {
    let x = x.clamp(0.0, 1.0);
    let srgb = if x <= 0.003_130_8 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::UVec2;

    #[test]
    fn tokenizes_arrays_strings_and_comments() {
        let tokens = tokenize(
            r#"
            # comment
            Shape "trianglemesh" "integer indices" [0 1 2] "point3 P" [0 0 0]
            "#,
        )
        .unwrap();
        assert!(matches!(tokens[0], Token::Word(ref s) if s == "Shape"));
        assert!(matches!(tokens[1], Token::String(ref s) if s == "trianglemesh"));
        assert!(tokens.iter().any(|t| matches!(t, Token::LBracket)));
    }

    #[test]
    fn parses_ascii_ply_triangle() {
        let bytes = br#"ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
"#;
        let (header, data_start) = ply_header(bytes).unwrap();
        let (_, elements) = parse_ply_header(&header).unwrap();
        let mesh = parse_ascii_ply(&bytes[data_start..], &elements).unwrap();
        assert_eq!(mesh.positions.len(), 3);
        assert_eq!(mesh.faces, vec![vec![0, 1, 2]]);
    }

    #[test]
    fn pbrt_matrix_uses_last_column_translation() {
        let mut m = [0.0; 16];
        m[0] = 1.0;
        m[5] = 1.0;
        m[10] = 1.0;
        m[15] = 1.0;
        m[12] = 2.0;
        m[13] = 3.0;
        m[14] = 4.0;
        assert_eq!(
            matrix_from_pbrt(&m).transform_point3(Vec3::ZERO),
            Vec3::new(2.0, 3.0, 4.0)
        );
    }

    #[test]
    fn default_camera_resolution_stays_valid() {
        let loader = PbrtLoader::new();
        assert_eq!(
            loader.components.camera.resolution.0,
            UVec2::new(1920, 1080)
        );
    }

    #[test]
    fn included_files_can_reference_assets_from_scene_root() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "raytracer_pbrt_root_asset_test_{}_{}",
            std::process::id(),
            unique
        ));
        let geometry = root.join("geometry");
        std::fs::create_dir_all(&geometry).unwrap();

        std::fs::write(
            root.join("scene.pbrt"),
            r#"
WorldBegin
Include "geometry/geom.pbrt"
WorldEnd
"#,
        )
        .unwrap();
        std::fs::write(
            geometry.join("geom.pbrt"),
            r#"
Shape "plymesh" "string filename" [ "geometry/tri.ply" ]
"#,
        )
        .unwrap();
        std::fs::write(
            geometry.join("tri.ply"),
            r#"ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
element face 1
property list uchar int vertex_indices
end_header
0 0 0
1 0 0
0 1 0
3 0 1 2
"#,
        )
        .unwrap();

        let mut loader = PbrtLoader::new();
        loader.parse_file(&root.join("scene.pbrt")).unwrap();
        assert_eq!(loader.components.triangles.len(), 1);

        std::fs::remove_dir_all(root).unwrap();
    }

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "raytracer_pbrt_{tag}_{}_{}",
            std::process::id(),
            unique
        ));
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn conductor_without_reflectance_defaults_to_copper() {
        let root = unique_temp_dir("copper");
        std::fs::write(
            root.join("scene.pbrt"),
            r#"
WorldBegin
MakeNamedMaterial "metal" "string type" "coatedconductor"
MakeNamedMaterial "wall" "string type" "coateddiffuse"
WorldEnd
"#,
        )
        .unwrap();

        let mut loader = PbrtLoader::new();
        loader.parse_file(&root.join("scene.pbrt")).unwrap();

        // index 0 is the loader's default material
        let metal = loader.components.materials[1];
        let wall = loader.components.materials[2];
        assert!(
            metal.base_colour.0.distance(Vec3::new(0.95, 0.64, 0.54)) < 1e-6,
            "conductor base {:?}",
            metal.base_colour.0
        );
        assert_eq!(metal.metallic.0, 1.0);
        assert_eq!(wall.base_colour.0, Vec3::splat(0.8));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn shape_texture_alpha_clones_material_with_cutout() {
        let root = unique_temp_dir("alpha");
        image::RgbaImage::new(4, 4)
            .save(root.join("mask.png"))
            .unwrap();
        std::fs::write(
            root.join("scene.pbrt"),
            r#"
WorldBegin
Texture "alpha:mask" "float" "imagemap" "string filename" "mask.png"
Shape "trianglemesh"
    "texture alpha" "alpha:mask"
    "integer indices" [0 1 2]
    "point3 P" [0 0 0  1 0 0  0 1 0]
Shape "trianglemesh"
    "integer indices" [0 1 2]
    "point3 P" [0 0 0  1 0 0  0 1 0]
WorldEnd
"#,
        )
        .unwrap();

        let mut loader = PbrtLoader::new();
        loader.parse_file(&root.join("scene.pbrt")).unwrap();

        let masked = loader.components.materials
            [loader.components.triangles[0].material_index.0 as usize];
        let plain = loader.components.materials
            [loader.components.triangles[1].material_index.0 as usize];
        assert_ne!(masked.alpha_tex.0, u32::MAX, "cutout must bind alpha_tex");
        assert_eq!(plain.alpha_tex.0, u32::MAX, "plain shape stays opaque");

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn normal_maps_intern_linear_alongside_srgb_color_use() {
        let root = unique_temp_dir("srgb");
        image::RgbaImage::new(4, 4).save(root.join("tex.png")).unwrap();
        std::fs::write(
            root.join("scene.pbrt"),
            r#"
WorldBegin
Texture "colortex" "spectrum" "imagemap" "string filename" "tex.png"
MakeNamedMaterial "m" "string type" "coateddiffuse"
    "texture reflectance" "colortex"
    "string normalmap" "tex.png"
WorldEnd
"#,
        )
        .unwrap();

        let mut loader = PbrtLoader::new();
        loader.parse_file(&root.join("scene.pbrt")).unwrap();

        let mat = loader.components.materials[1];
        assert_ne!(mat.base_color_tex.0, u32::MAX);
        assert_ne!(mat.normal_tex.0, u32::MAX);
        assert_ne!(
            mat.base_color_tex.0, mat.normal_tex.0,
            "same file, different color spaces => two textures"
        );
        assert!(loader.components.textures[mat.base_color_tex.0 as usize].srgb);
        assert!(!loader.components.textures[mat.normal_tex.0 as usize].srgb);

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    #[ignore]
    fn loads_local_head_scene() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("pbrt-v4-scenes/head/head.pbrt");
        let scene = Scene::from_pbrt(path.to_str().unwrap()).unwrap();
        assert!(!scene.components.triangles.is_empty());
        assert!(!scene.components.materials.is_empty());
    }
}
