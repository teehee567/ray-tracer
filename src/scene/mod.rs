use serde_yaml::Value;
use std::os::raw::c_void;
use std::path::Path;
use std::time::Instant;

use glam::{Mat4, Vec3};

use crate::accelerators::Accelerator;
use crate::{
    AMat4, AVec3, Af32, Au32, CameraBufferObject, EmissiveTri, MeshLightSampler, SceneComponents,
};

#[allow(unused)]
use crate::accelerators::bin_sah::BinSah;
#[allow(unused)]
use crate::accelerators::bvh::Bvh;

use anyhow::Result;

use bufferbuilder::BufferBuilder;
pub mod bufferbuilder;
// alternative scene loaders, kept around but not all wired up
pub mod fbx;
#[allow(dead_code)]
pub mod gltf;
pub mod loader;
pub mod mitsuba;
#[allow(dead_code)]
pub mod weird;
#[allow(dead_code)]
pub mod yaml;

#[derive(Clone, Copy, Debug)]
pub enum TextureFormat {
    R8,
    R8G8,
    R8G8B8,
    R8G8B8A8,
    B8G8R8,
    B8G8R8A8,
    /// Linear HDR, 4 x IEEE binary16 per pixel.
    R16G16B16A16F,
}

/// Convert a non-negative finite radiance value to IEEE binary16 bits.
/// Values above the f16 maximum clamp to it; subnormals flush to zero.
pub fn f32_to_f16_bits(value: f32) -> u16 {
    const F16_MAX: f32 = 65504.0;
    let v = if value.is_finite() {
        value.clamp(0.0, F16_MAX)
    } else if value > 0.0 {
        F16_MAX
    } else {
        0.0
    };
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp < -14 {
        return 0;
    }
    let mantissa = bits & 0x007f_ffff;
    let mut half = (((exp + 15) as u16) << 10) | (mantissa >> 13) as u16;
    if mantissa & 0x1000 != 0 {
        half += 1; // round to nearest; a carry into the exponent is still correct
    }
    half
}

#[derive(Clone, Debug)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub pixels: Vec<u8>,
}

impl Default for TextureData {
    fn default() -> Self {
        // 1x1 white (f16 1.0) on all six cube faces.
        Self {
            width: 1,
            height: 1,
            format: TextureFormat::R16G16B16A16F,
            pixels: 0x3C00u16
                .to_le_bytes()
                .repeat(6 * 4),
        }
    }
}

/// A scene loaded from a YAML file.
#[derive(Default, Clone)]
pub struct Scene {
    root: Value,
    pub components: SceneComponents,
}

impl std::fmt::Debug for Scene {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Scene")
            .field("root", &self.root)
            // Skip components since it does not implement Debug.
            .finish()
    }
}

impl Scene {
    pub fn build_bvh(&mut self) {
        println!("building BVH...");
        let start = Instant::now();

        // let file = File::create("bvh.bin").unwrap();
        // let writer = BufWriter::new(file);

        let accelerator = BinSah::spatial();
        self.components.bvh = accelerator.build(
            &mut self.components.triangles,
            &mut self.components.materials,
        );

        // serialize_into(writer, &self.components.bvh).unwrap();
        //
        // let file = File::open("bvh.bin").unwrap();
        // let reader = BufReader::new(file);
        // let decoded: Vec<BvhNode> = deserialize_from(reader).unwrap();

        // let json = serde_json::to_string_pretty(&self.components.bvh).unwrap();
        // let mut file = File::create("output.json").unwrap();
        // file.write_all(json.as_bytes()).unwrap();

        // let sah = SAH::new(2., 1.);
        // let max_leaf_size = 4;
        // let bvh = BVH::build(self.components.triangles.as_slice(), sah, max_leaf_size);
        // println!("{}", bvh.compute_debug_info());
        // self.components.bvh = bvh.nodes;

        println!("BVH built in :{:.4}s", start.elapsed().as_secs_f32());
        println!("done!");
    }

    pub fn get_buffer_sizes(&self) -> (usize, usize, usize, usize, usize, usize) {
        let mut bvh_buf = BufferBuilder::new();
        let mut mat_buf = BufferBuilder::new();
        let mut tri_buf = BufferBuilder::new();
        let mut light_buf = BufferBuilder::new();
        let mut emissive_tri_buf = BufferBuilder::new();
        let mut cdf_buf = BufferBuilder::new();

        for node in &self.components.bvh {
            bvh_buf.append(*node);
        }
        bvh_buf.align_to_16();
        for material in &self.components.materials {
            mat_buf.append(*material);
        }
        mat_buf.align_to_16();
        for triangle in &self.components.triangles {
            tri_buf.append(*triangle);
        }
        tri_buf.align_to_16();
        for light in &self.components.lights {
            light_buf.append(*light);
        }
        light_buf.align_to_16();
        for emissive_tri in &self.components.mesh_light_sampler.tris {
            emissive_tri_buf.append(*emissive_tri);
        }
        emissive_tri_buf.align_to_16();
        for cdf_val in &self.components.mesh_light_sampler.cdf {
            cdf_buf.append(*cdf_val);
        }
        cdf_buf.align_to_16();
        (
            bvh_buf.get_offset(),
            mat_buf.get_offset(),
            tri_buf.get_offset(),
            light_buf.get_offset(),
            emissive_tri_buf.get_offset(),
            cdf_buf.get_offset(),
        )
    }

    // pub fn get_total_size(&self) -> usize {
    //     let a = self.get_buffer_sizes();
    //     a.
    // }

    /// Writes all buffers into the given memory (dummy implementation).
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn write_buffers(&self, memory: *mut c_void) {
        let mut memory_buf = BufferBuilder::new();
        for node in &self.components.bvh {
            memory_buf.append(*node);
        }
        memory_buf.align_to_16();
        for material in &self.components.materials {
            memory_buf.append(*material);
        }
        memory_buf.align_to_16();
        for triangle in &self.components.triangles {
            memory_buf.append(*triangle);
        }
        memory_buf.align_to_16();
        for light in &self.components.lights {
            memory_buf.append(*light);
        }
        memory_buf.align_to_16();
        for emissive_tri in &self.components.mesh_light_sampler.tris {
            memory_buf.append(*emissive_tri);
        }
        memory_buf.align_to_16();
        for cdf_val in &self.components.mesh_light_sampler.cdf {
            memory_buf.append(*cdf_val);
        }
        memory_buf.align_to_16();
        unsafe {
            memory_buf.write(memory);
        }
    }

    pub fn get_camera_controls(&self) -> CameraBufferObject {
        self.components.camera
    }

    // set camera
    pub fn set_camera_pose(&mut self, location: Vec3, rotation: Mat4) {
        self.components.camera.location = AVec3(location);
        self.components.camera.rotation = AMat4(rotation);
    }

    pub fn build_lights(&mut self) {
        println!("building lights...");
        let start = Instant::now();

        let mut emissive_tris = Vec::new();
        let mut total_power = 0.0;

        // Find all triangles with emissive materials
        for (tri_idx, triangle) in self.components.triangles.iter().enumerate() {
            let mat_idx = triangle.material_index.0 as usize;
            if mat_idx < self.components.materials.len() {
                let material = &self.components.materials[mat_idx];
                let emission = material.emission.0 * self.emission_texture_average(material);

                // Check if material is emissive (has non-zero emission)
                if emission.length_squared() > 0.0 {
                    // Calculate triangle area: |(v1-v0) x (v2-v0)| * 0.5
                    let v0 = triangle.vertices[0].0;
                    let v1 = triangle.vertices[1].0;
                    let v2 = triangle.vertices[2].0;
                    let edge1 = v1 - v0;
                    let edge2 = v2 - v0;
                    let area = edge1.cross(edge2).length() * 0.5;

                    // Calculate power: luminance(emission) * area
                    // Using luminance = 0.2126*R + 0.7152*G + 0.0722*B
                    let luminance = emission.x * 0.2126 + emission.y * 0.7152 + emission.z * 0.0722;
                    let power = luminance * area;

                    if power > 0.0 {
                        emissive_tris.push(EmissiveTri {
                            tri_index: Au32(tri_idx as u32),
                            mesh_index: triangle.material_index, // Using material index as mesh index
                            area: Af32(area),
                            power: Af32(power),
                        });
                        total_power += power;
                    }
                }
            }
        }

        // Build CDF (cumulative distribution function)
        // store unnormalized
        let mut cdf = Vec::new();
        let mut cumulative = 0.0;
        for emissive_tri in &emissive_tris {
            cumulative += emissive_tri.power.0;
            cdf.push(cumulative);
        }

        self.components.mesh_light_sampler = MeshLightSampler {
            tris: emissive_tris,
            cdf,
            total_power,
        };

        println!("Lights built in :{:.4}s", start.elapsed().as_secs_f32());
        println!(
            "Found {} emissive triangles",
            self.components.mesh_light_sampler.tris.len()
        );
        println!("Total power: {}", total_power);
    }

    fn emission_texture_average(&self, material: &crate::Material) -> Vec3 {
        if material.emission_tex.0 == u32::MAX {
            return Vec3::ONE;
        }

        let Some(texture) = self
            .components
            .textures
            .get(material.emission_tex.0 as usize)
        else {
            return Vec3::ONE;
        };

        let mut sum = Vec3::ZERO;
        let mut count = 0.0;
        for px in texture.pixels.chunks_exact(4) {
            sum += Vec3::new(
                srgb_to_linear(px[0] as f32 / 255.0),
                srgb_to_linear(px[1] as f32 / 255.0),
                srgb_to_linear(px[2] as f32 / 255.0),
            );
            count += 1.0;
        }

        if count > 0.0 { sum / count } else { Vec3::ONE }
    }

    fn load_cubemap_textures<P: AsRef<Path>>(paths: [P; 6]) -> Result<TextureData> {
        let mut combined_pixels = Vec::new();
        let mut width = 0;
        let mut height = 0;

        for path in paths.iter() {
            let img = image::open(path)?;
            let img_rgba = img.into_rgba8();

            if width == 0 {
                width = img_rgba.width();
                height = img_rgba.height();
            } else if width != img_rgba.width() || height != img_rgba.height() {
                return Err(anyhow::anyhow!(
                    "All cubemap faces must have the same dimensions"
                ));
            }

            combined_pixels.extend_from_slice(&img_rgba.into_raw());
        }

        // The skybox binding is RGBA16F linear, so decode sRGB on the CPU.
        let mut pixels = Vec::with_capacity(combined_pixels.len() * 2);
        for px in combined_pixels.chunks_exact(4) {
            for ch in 0..3 {
                let linear = srgb_to_linear(px[ch] as f32 / 255.0);
                pixels.extend_from_slice(&f32_to_f16_bits(linear).to_le_bytes());
            }
            pixels.extend_from_slice(&f32_to_f16_bits(px[3] as f32 / 255.0).to_le_bytes());
        }

        Ok(TextureData {
            width,
            height,
            format: TextureFormat::R16G16B16A16F,
            pixels,
        })
    }
}

fn srgb_to_linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::f32_to_f16_bits;

    #[test]
    fn f16_conversion() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(0.5), 0x3800);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7BFF); // f16 max
        assert_eq!(f32_to_f16_bits(1e9), 0x7BFF); // clamps, never inf
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_bits(f32::NAN), 0x0000);
        assert_eq!(f32_to_f16_bits(-3.0), 0x0000); // radiance is non-negative
        assert_eq!(f32_to_f16_bits(1e-8), 0x0000); // subnormal flushes to zero

        // Round-trip error stays within half-precision ULP for HDR-ish values.
        for &v in &[0.001, 0.123, 1.7, 42.0, 900.0, 20000.0] {
            let bits = f32_to_f16_bits(v);
            let exp = ((bits >> 10) & 0x1f) as i32 - 15;
            let man = (bits & 0x3ff) as f32 / 1024.0;
            let back = (1.0 + man) * (exp as f32).exp2();
            let ulp = (exp as f32).exp2() / 1024.0;
            assert!((back - v).abs() <= ulp, "{v} -> {back}");
        }
    }
}
