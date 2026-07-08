//! Denoised frame save: read back the HDR accumulator plus the albedo and
//! normal AOVs, run OIDN on the CPU, apply the exact filmic tonemap from
//! tonemap.slang, and write the PNG.
//!
//! The caller must have the device idle — the copies read single-instance
//! images (accumulator, AOVs) that in-flight compute would otherwise be
//! writing. If OIDN is unavailable the frame is saved undenoised so a save
//! click never silently produces nothing.

use std::path::PathBuf;

use anyhow::Result;
use vulkanalia::prelude::v1_0::*;

use crate::vulkan::core::buffer::Buffer;
use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::context::VulkanContext;
use crate::vulkan::core::image::Image;

use super::save_frame::resolve_output_path;

pub struct DenoiseInputs<'a> {
    /// rgba32f running-average radiance (firefly-clamped, linear HDR).
    pub accumulator: &'a Image,
    /// rgba16f base-color albedo AOV (shade, bounce 0).
    pub aov_albedo: &'a Image,
    /// rgba16f world-space shading-normal AOV (shade, bounce 0).
    pub aov_normal: &'a Image,
}

/// Device must be idle. Copies the three images to host memory, denoises,
/// tonemaps and saves. Falls back to the undenoised image if OIDN fails.
pub unsafe fn save_frame_denoised(
    ctx: &VulkanContext,
    inputs: &DenoiseInputs,
    width: u32,
    height: u32,
    path: PathBuf,
) -> Result<()> {
    let px = width as u64 * height as u64;
    let dst = vk::BufferUsageFlags::TRANSFER_DST;
    let mut acc_buf = Buffer::new_host(ctx, 16 * px, dst)?; // rgba32f
    let mut alb_buf = Buffer::new_host(ctx, 8 * px, dst)?; // rgba16f
    let mut nrm_buf = Buffer::new_host(ctx, 8 * px, dst)?;

    let result = capture_and_save(
        ctx, inputs, width, height, path, &acc_buf, &alb_buf, &nrm_buf,
    );

    acc_buf.destroy(&ctx.device);
    alb_buf.destroy(&ctx.device);
    nrm_buf.destroy(&ctx.device);
    result
}

#[allow(clippy::too_many_arguments)]
unsafe fn capture_and_save(
    ctx: &VulkanContext,
    inputs: &DenoiseInputs,
    width: u32,
    height: u32,
    path: PathBuf,
    acc_buf: &Buffer,
    alb_buf: &Buffer,
    nrm_buf: &Buffer,
) -> Result<()> {
    with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
        // compute wrote these in GENERAL; make the writes visible to transfer
        let barrier = vk::MemoryBarrier::builder()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        ctx.device.cmd_pipeline_barrier(
            cb,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[] as &[vk::BufferMemoryBarrier],
            &[] as &[vk::ImageMemoryBarrier],
        );

        let region = vk::BufferImageCopy::builder()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::builder()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1)
                    .build(),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .build();

        for (image, buffer) in [
            (inputs.accumulator, acc_buf),
            (inputs.aov_albedo, alb_buf),
            (inputs.aov_normal, nrm_buf),
        ] {
            ctx.device.cmd_copy_image_to_buffer(
                cb,
                image.image,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &[region],
            );
        }
        Ok(())
    })?;

    let pixels = width as usize * height as usize;

    // rgba32f -> packed rgb f32, with the shader's non-finite guard
    let acc = acc_buf.read_bytes(pixels * 16)?;
    let mut color = vec![0.0f32; pixels * 3];
    for i in 0..pixels {
        for c in 0..3 {
            let mut v = f32::from_le_bytes(acc[i * 16 + c * 4..i * 16 + c * 4 + 4].try_into()?);
            if !v.is_finite() {
                v = 0.0;
            }
            color[i * 3 + c] = v.max(0.0);
        }
    }

    let albedo = rgba16f_to_rgb(alb_buf.read_bytes(pixels * 8)?, pixels, true);
    let normal = rgba16f_to_rgb(nrm_buf.read_bytes(pixels * 8)?, pixels, false);

    let denoised = match crate::denoise::denoise_hdr(width, height, &color, &albedo, &normal) {
        Ok(out) => out,
        Err(e) => {
            log::error!("OIDN denoise failed, saving undenoised frame: {e}");
            color
        }
    };

    let mut rgb = vec![0u8; pixels * 3];
    for i in 0..pixels {
        let mapped = filmic_tone_mapping([
            denoised[i * 3],
            denoised[i * 3 + 1],
            denoised[i * 3 + 2],
        ]);
        for c in 0..3 {
            rgb[i * 3 + c] = (mapped[c].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
    }

    let path = resolve_output_path(path)?;
    image::save_buffer(&path, &rgb, width, height, image::ExtendedColorType::Rgb8)?;
    println!("Saved denoised image to:{}", path.display());
    Ok(())
}

/// rgba16f pixels -> packed rgb f32 (alpha dropped), optionally clamped to
/// [0, 1] (OIDN requires that of albedo).
fn rgba16f_to_rgb(bytes: &[u8], pixels: usize, clamp01: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; pixels * 3];
    for i in 0..pixels {
        for c in 0..3 {
            let off = i * 8 + c * 2;
            let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
            let mut v = f16_to_f32(bits);
            if !v.is_finite() {
                v = 0.0;
            }
            if clamp01 {
                v = v.clamp(0.0, 1.0);
            }
            out[i * 3 + c] = v;
        }
    }
    out
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from(h >> 10) & 0x1f;
    let man = u32::from(h) & 0x3ff;
    let bits = if exp == 0 {
        if man == 0 {
            sign // signed zero
        } else {
            // subnormal: renormalize into f32
            let shift = man.leading_zeros() - 21; // shifts until bit 10 set
            let man = (man << shift) & 0x3ff; // drop the now-implicit 1
            sign | ((113 - shift) << 23) | (man << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (man << 13) // inf / nan
    } else {
        sign | ((exp + 112) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Exact port of tonemap.slang `filmic_tone_mapping` (Uncharted 2 curve,
/// pre-exposure 1.5, saturation 1.7, gamma 1/2.4) so the saved PNG matches
/// what the viewport shows.
fn filmic_tone_mapping(color: [f32; 3]) -> [f32; 3] {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    const WHITE: f32 = 11.2;

    let curve = |x: f32| ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
    let white_scale = curve(WHITE);

    let mut result = [0.0f32; 3];
    for c in 0..3 {
        result[c] = curve(color[c] * 1.5) / white_scale;
    }

    const SATURATION: f32 = 1.7;
    let lum = 0.2126 * result[0] + 0.7152 * result[1] + 0.0722 * result[2];
    result.map(|v| {
        let sat = lum + (v - lum) * SATURATION;
        sat.max(0.0).powf(1.0 / 2.4)
    })
}
