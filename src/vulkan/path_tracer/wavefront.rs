//! Wavefront path tracer host side (BIGPLAN Phase 2, §2.9): descriptor set 1
//! (path SoA, queues, headers, LUTs), the six compute pipelines on one shared
//! pipeline layout, and the per-frame §2.4 dispatch graph with indirect
//! dispatches fed by GPU-written queue headers.
//!
//! Set-1 state is single-instance (not per-frame-in-flight): every frame's
//! graph begins with a full compute->compute barrier, which serializes it
//! against the previous frame's compute work on the same queue — the same
//! pattern the megakernel already relies on for the shared accumulator. This
//! saves ~2x the working set (~290 MB at 1080p).

use anyhow::{Result, bail};
use glam::UVec2;
use vulkanalia::prelude::v1_0::*;

use crate::vulkan::core::buffer::Buffer;
use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::descriptors::{
    allocate_descriptor_sets, buffer_info, buffer_write, create_descriptor_pool,
    create_descriptor_set_layout, image_info, image_write,
};
use crate::vulkan::core::context::VulkanContext;
use crate::vulkan::core::image::{Image, ImageDesc, cmd_transition_image_layout};
use crate::vulkan::core::pipeline::create_compute_pipeline_with_layout;
use crate::vulkan::core::reflect::{
    ReflectedBinding, layout_bindings_for_set, merge_reflected, pool_sizes,
    reflect_descriptor_bindings,
};
use crate::vulkan::core::sampler::{SamplerDesc, create_sampler};

use super::PtShaderSet;

/// Bounce count of the host-recorded loop. The megakernel's own loop bound
/// (mega.slang MAX_BOUNCES) should match for parity comparisons.
pub const MAX_BOUNCES: u32 = 24;

const LUT_SIZE: u32 = 32;

/// Header buffer layout: [queue A, queue B, shadow], 16 B each; the first
/// 12 B of each header are the VkDispatchIndirectCommand (queues.slang).
const HEADER_STRIDE: u64 = 16;
const HEADER_SHADOW: u64 = 2;
/// Byte offsets of the fields the per-bounce resets touch.
const HEADER_GROUPS_X: u64 = 0;
const HEADER_COUNT: u64 = 12;

const RAYGEN_SPV: &[u8] = include_bytes!("../../shaders/out/pt_raygen.spv");
const INTERSECT_SPV: &[u8] = include_bytes!("../../shaders/out/pt_intersect.spv");
const SHADE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_shade.spv");
const SHADOW_SPV: &[u8] = include_bytes!("../../shaders/out/pt_shadow.spv");
const ACCUMULATE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_accumulate.spv");
const LUT_BAKE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_lut_bake.spv");

struct Pipelines {
    raygen: vk::Pipeline,
    intersect: vk::Pipeline,
    shade: vk::Pipeline,
    shadow: vk::Pipeline,
    accumulate: vk::Pipeline,
    lut_bake: vk::Pipeline,
}

impl Pipelines {
    unsafe fn create(
        device: &Device,
        layout: vk::PipelineLayout,
        set: &PtShaderSet,
    ) -> Result<Self> {
        Ok(Self {
            raygen: create_compute_pipeline_with_layout(device, layout, &set.raygen)?,
            intersect: create_compute_pipeline_with_layout(device, layout, &set.intersect)?,
            shade: create_compute_pipeline_with_layout(device, layout, &set.shade)?,
            shadow: create_compute_pipeline_with_layout(device, layout, &set.shadow)?,
            accumulate: create_compute_pipeline_with_layout(device, layout, &set.accumulate)?,
            lut_bake: create_compute_pipeline_with_layout(device, layout, &set.lut_bake)?,
        })
    }

    unsafe fn destroy(&mut self, device: &Device) {
        for p in [
            self.raygen,
            self.intersect,
            self.shade,
            self.shadow,
            self.accumulate,
            self.lut_bake,
        ] {
            device.destroy_pipeline(p, None);
        }
    }
}

/// The resolution-sized working set (set 1 bindings 0–9, 13). Sizes are the
/// §2.2 contract; queues can never overflow (at most one continuation and one
/// shadow ray per pixel per bounce).
struct PathBuffers {
    origin: Buffer,     // 0: float4
    dir: Buffer,        // 1: float4
    throughput: Buffer, // 2: float4 (.w = MIS pdf carrier)
    radiance: Buffer,   // 3: float4
    rng: Buffer,        // 4: uint
    hit: Buffer,        // 5: float4
    queue_a: Buffer,    // 6: uint
    queue_b: Buffer,    // 7: uint
    shadow: Buffer,     // 8: ShadowRay, 48 B
    headers: Buffer,    // 9: QueueHeader[3] — also the indirect-args source
    media: Buffer,      // 13: uint
}

impl PathBuffers {
    unsafe fn create(ctx: &VulkanContext, pixel_count: u64) -> Result<Self> {
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let make = |size: u64, usage: vk::BufferUsageFlags| -> Result<Buffer> {
            Buffer::new(ctx, size.max(4), usage, device_local)
        };

        Ok(Self {
            origin: make(16 * pixel_count, storage)?,
            dir: make(16 * pixel_count, storage)?,
            throughput: make(16 * pixel_count, storage)?,
            radiance: make(16 * pixel_count, storage)?,
            rng: make(4 * pixel_count, storage)?,
            hit: make(16 * pixel_count, storage)?,
            queue_a: make(4 * pixel_count, storage)?,
            queue_b: make(4 * pixel_count, storage)?,
            shadow: make(48 * pixel_count, storage)?,
            headers: make(
                3 * HEADER_STRIDE,
                storage
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )?,
            media: make(4 * pixel_count, storage)?,
        })
    }

    unsafe fn destroy(&mut self, device: &Device) {
        for b in [
            &mut self.origin,
            &mut self.dir,
            &mut self.throughput,
            &mut self.radiance,
            &mut self.rng,
            &mut self.hit,
            &mut self.queue_a,
            &mut self.queue_b,
            &mut self.shadow,
            &mut self.headers,
            &mut self.media,
        ] {
            b.destroy(device);
        }
    }
}

pub struct Wavefront {
    pipeline_layout: vk::PipelineLayout,
    set1_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set1: vk::DescriptorSet,
    pipelines: Pipelines,
    buffers: PathBuffers,
    lut_e_ggx: Image,
    lut_dielec: Image,
    lut_sampler: vk::Sampler,
    /// false forces a LUT bake dispatch at the head of the next recorded
    /// frame (startup and after every shader reload).
    luts_baked: bool,
    /// merged set-1 interface; hot reloads must preserve it
    binding_signature: Vec<ReflectedBinding>,
}

fn embedded_shader_set() -> PtShaderSet {
    PtShaderSet {
        mega: Vec::new(), // unused here; the megakernel pipeline is owned by PathTracer
        raygen: RAYGEN_SPV.to_vec(),
        intersect: INTERSECT_SPV.to_vec(),
        shade: SHADE_SPV.to_vec(),
        shadow: SHADOW_SPV.to_vec(),
        accumulate: ACCUMULATE_SPV.to_vec(),
        lut_bake: LUT_BAKE_SPV.to_vec(),
    }
}

fn reflect_wavefront(set: &PtShaderSet) -> Result<Vec<ReflectedBinding>> {
    let kernels = [
        &set.raygen,
        &set.intersect,
        &set.shade,
        &set.shadow,
        &set.accumulate,
        &set.lut_bake,
    ]
    .iter()
    .map(|spv| reflect_descriptor_bindings(spv, vk::ShaderStageFlags::COMPUTE))
    .collect::<Result<Vec<_>>>()?;
    merge_reflected(&kernels)
}

impl Wavefront {
    pub unsafe fn new(
        ctx: &VulkanContext,
        set0_layout: vk::DescriptorSetLayout,
        extent: vk::Extent2D,
    ) -> Result<Self> {
        let device = &ctx.device;
        let shaders = embedded_shader_set();
        let binding_signature = reflect_wavefront(&shaders)?;

        let set1_bindings = layout_bindings_for_set(&binding_signature, 1, &[])?;
        if set1_bindings.is_empty() {
            bail!("wavefront kernels declare no set-1 bindings");
        }
        let set1_layout = create_descriptor_set_layout(device, &set1_bindings)?;

        let push_range = vk::PushConstantRange::builder()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8); // PtPush { bounce, flags } — queues.slang
        let set_layouts = [set0_layout, set1_layout];
        let push_ranges = [push_range];
        let layout_info = vk::PipelineLayoutCreateInfo::builder()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

        let pipelines = Pipelines::create(device, pipeline_layout, &shaders)?;

        let pool = create_descriptor_pool(
            device,
            &pool_sizes(&set1_bindings, 1),
            1,
            vk::DescriptorPoolCreateFlags::empty(),
        )?;
        let set1 = allocate_descriptor_sets(device, pool, set1_layout, 1)?[0];

        let pixel_count = extent.width.max(1) as u64 * extent.height.max(1) as u64;
        let buffers = PathBuffers::create(ctx, pixel_count)?;

        // LUTs (§3.7): kept in GENERAL for both the bake (storage) and the
        // shade sampling (combined) bindings — no per-bake transitions.
        let lut_usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let lut_e_ggx = Image::new_2d(
            ctx,
            &ImageDesc {
                width: LUT_SIZE,
                height: LUT_SIZE,
                format: vk::Format::R16G16_SFLOAT,
                usage: lut_usage,
                ..Default::default()
            },
        )?;
        let lut_dielec = Image::new_3d(
            ctx,
            &ImageDesc {
                width: LUT_SIZE,
                height: LUT_SIZE,
                format: vk::Format::R16G16_SFLOAT,
                usage: lut_usage,
                ..Default::default()
            },
            LUT_SIZE,
        )?;
        with_single_time(device, ctx.command_pool, ctx.compute_queue, |cb| {
            for image in [&lut_e_ggx, &lut_dielec] {
                cmd_transition_image_layout(
                    device,
                    cb,
                    image.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    1,
                )?;
            }
            Ok(())
        })?;
        let lut_sampler = create_sampler(
            device,
            &SamplerDesc {
                filter: vk::Filter::LINEAR,
                address_mode: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                max_anisotropy: None,
            },
        )?;

        let wavefront = Self {
            pipeline_layout,
            set1_layout,
            pool,
            set1,
            pipelines,
            buffers,
            lut_e_ggx,
            lut_dielec,
            lut_sampler,
            luts_baked: false,
            binding_signature,
        };
        wavefront.write_descriptors(device);
        Ok(wavefront)
    }

    unsafe fn write_descriptors(&self, device: &Device) {
        let b = &self.buffers;
        let whole = |buf: &Buffer| [buffer_info(buf.buffer, 0, buf.size)];

        let origin = whole(&b.origin);
        let dir = whole(&b.dir);
        let throughput = whole(&b.throughput);
        let radiance = whole(&b.radiance);
        let rng = whole(&b.rng);
        let hit = whole(&b.hit);
        let queue_a = whole(&b.queue_a);
        let queue_b = whole(&b.queue_b);
        let shadow = whole(&b.shadow);
        let headers = whole(&b.headers);
        let media = whole(&b.media);

        let general = vk::ImageLayout::GENERAL;
        let e_ggx_sampled = [image_info(self.lut_sampler, self.lut_e_ggx.view, general)];
        let dielec_sampled = [image_info(self.lut_sampler, self.lut_dielec.view, general)];
        let e_ggx_storage = [image_info(vk::Sampler::null(), self.lut_e_ggx.view, general)];
        let dielec_storage = [image_info(vk::Sampler::null(), self.lut_dielec.view, general)];

        let ty = vk::DescriptorType::STORAGE_BUFFER;
        let combined = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
        let storage_img = vk::DescriptorType::STORAGE_IMAGE;
        let writes = [
            buffer_write(self.set1, 0, ty, &origin),
            buffer_write(self.set1, 1, ty, &dir),
            buffer_write(self.set1, 2, ty, &throughput),
            buffer_write(self.set1, 3, ty, &radiance),
            buffer_write(self.set1, 4, ty, &rng),
            buffer_write(self.set1, 5, ty, &hit),
            buffer_write(self.set1, 6, ty, &queue_a),
            buffer_write(self.set1, 7, ty, &queue_b),
            buffer_write(self.set1, 8, ty, &shadow),
            buffer_write(self.set1, 9, ty, &headers),
            buffer_write(self.set1, 13, ty, &media),
            image_write(self.set1, 14, combined, &e_ggx_sampled),
            image_write(self.set1, 15, combined, &dielec_sampled),
            image_write(self.set1, 17, storage_img, &e_ggx_storage),
            image_write(self.set1, 18, storage_img, &dielec_storage),
        ];
        device.update_descriptor_sets(&writes, &[] as &[vk::CopyDescriptorSet]);
    }

    pub unsafe fn handle_resize(&mut self, ctx: &VulkanContext, extent: vk::Extent2D) -> Result<()> {
        // caller (PathTracer::handle_resize path) has the device idle
        self.buffers.destroy(&ctx.device);
        let pixel_count = extent.width.max(1) as u64 * extent.height.max(1) as u64;
        self.buffers = PathBuffers::create(ctx, pixel_count)?;
        self.write_descriptors(&ctx.device);
        Ok(())
    }

    /// Swap in freshly compiled kernels (hot reload). The merged set-1
    /// interface must be unchanged; LUTs are re-baked on the next frame.
    pub unsafe fn rebuild_pipelines(&mut self, device: &Device, set: &PtShaderSet) -> Result<()> {
        let reflected = reflect_wavefront(set)?;
        if reflected != self.binding_signature {
            bail!(
                "wavefront binding interface changed; keeping current pipelines.\n  reloaded: {reflected:?}\n  expected: {:?}",
                self.binding_signature
            );
        }
        let new_pipelines = Pipelines::create(device, self.pipeline_layout, set)?;
        self.pipelines.destroy(device);
        self.pipelines = new_pipelines;
        self.luts_baked = false;
        Ok(())
    }

    /// Record the §2.4 frame graph. The caller began the command buffer and
    /// binds nothing; set 0 is the scene set for this frame slot.
    pub unsafe fn record(
        &mut self,
        device: &Device,
        cb: vk::CommandBuffer,
        set0: vk::DescriptorSet,
        extent: UVec2,
    ) {
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let indirect = vk::PipelineStageFlags::DRAW_INDIRECT;

        let barrier = |src_stage: vk::PipelineStageFlags,
                       dst_stage: vk::PipelineStageFlags,
                       src_access: vk::AccessFlags,
                       dst_access: vk::AccessFlags| {
            let mem = vk::MemoryBarrier::builder()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access);
            device.cmd_pipeline_barrier(
                cb,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[mem],
                &[] as &[vk::BufferMemoryBarrier],
                &[] as &[vk::ImageMemoryBarrier],
            );
        };

        let shader_rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        let shader_rw_indirect = shader_rw | vk::AccessFlags::INDIRECT_COMMAND_READ;

        // Serialize against the previous frame's compute: set-1 state and the
        // accumulator are single-instance across frames in flight.
        barrier(
            compute,
            compute | transfer,
            vk::AccessFlags::SHADER_WRITE,
            shader_rw | vk::AccessFlags::TRANSFER_WRITE,
        );

        device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[set0, self.set1],
            &[],
        );

        if !self.luts_baked {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.lut_bake);
            device.cmd_dispatch(cb, LUT_SIZE / 8, LUT_SIZE / 8, LUT_SIZE + 1);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
            self.luts_baked = true;
        }

        // raygen fills the path SoA, identity-fills queue A, and (thread 0)
        // initializes all three headers — no host setup fills needed.
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.raygen);
        device.cmd_dispatch(cb, extent.x.div_ceil(8).max(1), extent.y.div_ceil(8).max(1), 1);
        barrier(
            compute,
            compute | indirect,
            vk::AccessFlags::SHADER_WRITE,
            shader_rw_indirect,
        );

        let headers = self.buffers.headers.buffer;
        for bounce in 0..MAX_BOUNCES {
            let cur = (bounce & 1) as u64;
            let nxt = 1 - cur;

            if bounce > 0 {
                // reset the producer queue + shadow queue counts; groups_y/z
                // stay 1 from raygen's header init
                for header in [nxt, HEADER_SHADOW] {
                    let base = header * HEADER_STRIDE;
                    device.cmd_fill_buffer(cb, headers, base + HEADER_GROUPS_X, 4, 0);
                    device.cmd_fill_buffer(cb, headers, base + HEADER_COUNT, 4, 0);
                }
                barrier(
                    transfer,
                    compute | indirect,
                    vk::AccessFlags::TRANSFER_WRITE,
                    shader_rw_indirect,
                );
            }

            let push = [bounce, 0u32];
            device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck_bytes(&push),
            );

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.intersect);
            device.cmd_dispatch_indirect(cb, headers, cur * HEADER_STRIDE);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.shade);
            device.cmd_dispatch_indirect(cb, headers, cur * HEADER_STRIDE);
            barrier(
                compute,
                compute | indirect,
                vk::AccessFlags::SHADER_WRITE,
                shader_rw_indirect,
            );

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.shadow);
            device.cmd_dispatch_indirect(cb, headers, HEADER_SHADOW * HEADER_STRIDE);
            // radiance visible to the next shade/accumulate; TRANSFER covers
            // the write-after-read on the upcoming header fills
            barrier(
                compute,
                compute | transfer,
                vk::AccessFlags::SHADER_WRITE,
                shader_rw | vk::AccessFlags::TRANSFER_WRITE,
            );
        }

        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.accumulate);
        device.cmd_dispatch(cb, extent.x.div_ceil(8).max(1), extent.y.div_ceil(8).max(1), 1);
    }

    pub unsafe fn destroy(&mut self, device: &Device) {
        self.pipelines.destroy(device);
        device.destroy_pipeline_layout(self.pipeline_layout, None);
        device.destroy_descriptor_pool(self.pool, None);
        device.destroy_descriptor_set_layout(self.set1_layout, None);
        self.buffers.destroy(device);
        self.lut_e_ggx.destroy(device);
        self.lut_dielec.destroy(device);
        device.destroy_sampler(self.lut_sampler, None);
    }
}

/// &[u32] -> &[u8] for push constants (avoids a bytemuck dependency).
fn bytemuck_bytes(words: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}
