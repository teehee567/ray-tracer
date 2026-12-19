mod accel;
mod descriptors;
mod wavefront;

use anyhow::Result;
use ash::{Device, vk};
use glam::UVec2;
use log::info;

use crate::scene::Scene;
use crate::types::{CameraBufferObject, DEBUG_MAX_BOUNCES, DebugTrace};
use crate::vulkan::constants::{OFFSCREEN_FRAME_COUNT, TILE_SIZE};
use crate::vulkan::core::buffer::Buffer;
use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::context::VulkanContext;
use crate::vulkan::core::image::{
    Image, ImageDesc, TextureDesc, cmd_transition_image_layout, create_texture,
};
use crate::vulkan::core::pipeline::{create_compute_pipeline, create_compute_pipeline_with_layout};
use crate::vulkan::core::reflect::{ReflectedBinding, reflect_descriptor_bindings};
use crate::vulkan::core::sampler::{SamplerDesc, create_sampler};
use crate::vulkan::utils::stage_timer::StageTimer;

use accel::AccelStructures;
use wavefront::Wavefront;
pub use wavefront::MAX_BOUNCES;

const PATH_TRACER_SPV: &[u8] = include_bytes!("../../shaders/out/pt_mega.spv");

/// set 0 binding of the debug probe record; mirrors debug.slang.
const DEBUG_TRACE_BINDING: u32 = 13;

// The probe record is indexed by bounce, so its array must cover the bounce cap.
const _: () = assert!(DEBUG_MAX_BOUNCES == MAX_BOUNCES as usize);

/// The full set of freshly compiled pt kernels, as produced by the shader
/// hot-reload worker (out/pt_*.spv).
#[derive(Clone)]
pub struct PtShaderSet {
    pub mega: Vec<u8>,
    pub raygen: Vec<u8>,
    pub intersect: Vec<u8>,
    pub shade: Vec<u8>,
    pub shadow: Vec<u8>,
    pub accumulate: Vec<u8>,
    pub lut_bake: Vec<u8>,
    pub restir_temporal: Vec<u8>,
    pub restir_spatial: Vec<u8>,
    pub restir_gi_temporal: Vec<u8>,
    pub restir_gi_spatial: Vec<u8>,
    pub restir_gi_resolve: Vec<u8>,
    /// The megakernel and wavefront hardware variants can fall back independently.
    pub mega_hw: Option<Vec<u8>>,
    pub intersect_hw: Option<Vec<u8>>,
    pub shadow_hw: Option<Vec<u8>>,
    pub restir_temporal_hw: Option<Vec<u8>>,
    pub restir_gi_resolve_hw: Option<Vec<u8>>,
}

impl PtShaderSet {
    /// Wavefront dispatch needs the complete group of tracing kernels.
    pub fn has_hw_variants(&self) -> bool {
        self.intersect_hw.is_some()
            && self.shadow_hw.is_some()
            && self.restir_temporal_hw.is_some()
            && self.restir_gi_resolve_hw.is_some()
    }
}

/// Which path tracer the compute submission runs this frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtDispatch {
    /// BIGPLAN Phase 2 wavefront graph — the production path.
    Wavefront,
    /// Single-dispatch megakernel (M-A reference, kept for parity A/B).
    Megakernel,
    /// No path tracing this frame (e.g. heatmap mode).
    Off,
}

pub struct PathTracer {
    pub pipeline: vk::Pipeline,
    pub pipeline_layout: vk::PipelineLayout,
    pub descriptor_set_layout: vk::DescriptorSetLayout,
    pub descriptor_pool: vk::DescriptorPool,
    pub descriptor_sets: Vec<vk::DescriptorSet>,
    // hot reloads must preserve the reflected bindings
    binding_signature: Vec<ReflectedBinding>,
    wavefront: Wavefront,
    /// BLAS/TLAS for hardware ray query; None without device support.
    accel: Option<AccelStructures>,
    // each buffer is written after its frame fence signals
    pub uniform_buffers: Vec<Buffer>,
    /// Per-pixel debug probe record (set 0 binding 13), one per frame in flight
    /// so a completing frame's record is never torn by the next frame's writes.
    pub debug_buffers: Vec<Buffer>,
    pub ssbo: Buffer,
    pub accumulator: Image,
    pub framebuffer_images: Vec<Image>,
    pub framebuffer_format: vk::Format,
    pub textures: Vec<Image>,
    pub texture_sampler: vk::Sampler,
    pub skybox: Image,
    pub skybox_sampler: vk::Sampler,
}

impl PathTracer {
    // device must be idle
    pub unsafe fn rebuild_pipelines(&mut self, device: &Device, set: &PtShaderSet) -> Result<()> {
        let reflected = reflect_descriptor_bindings(&set.mega, vk::ShaderStageFlags::COMPUTE)?;
        if reflected != self.binding_signature {
            anyhow::bail!(
                "shader binding interface changed; keeping current pipeline.\n  reloaded: {reflected:?}\n  expected: {:?}",
                self.binding_signature
            );
        }

        // Stage the software megakernel before committing any replacements.
        // Its unchanged set-0 interface lets us keep the current layout.
        let pipeline =
            create_compute_pipeline_with_layout(device, self.pipeline_layout, &set.mega)?;
        if let Err(err) = self.wavefront.rebuild_pipelines(device, set, &reflected) {
            device.destroy_pipeline(pipeline, None);
            return Err(err);
        }
        device.destroy_pipeline(self.pipeline, None);
        self.pipeline = pipeline;
        Ok(())
    }

    pub unsafe fn new(
        ctx: &VulkanContext,
        scene: &Scene,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self> {
        let (framebuffer_images, accumulator) =
            Self::create_targets(ctx, extent.width, extent.height, format)?;

        let uniform_buffers = (0..OFFSCREEN_FRAME_COUNT)
            .map(|_| {
                Buffer::new_host(
                    ctx,
                    size_of::<CameraBufferObject>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        // Host-visible and persistently mapped: each record is ~11.5 KB, written
        // by at most one thread per dispatch, and read straight out of the
        // mapping once the frame fence signals — no staging copy, no extra
        // barrier. One per frame in flight (see debug_buffers doc comment).
        let debug_buffers = (0..OFFSCREEN_FRAME_COUNT)
            .map(|_| {
                Buffer::new_host(
                    ctx,
                    size_of::<DebugTrace>() as u64,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let scene_sizes = buffer_sizes(scene);
        // reserve a valid range for empty ssbo regions; device-local so BVH
        // and triangle fetches hit VRAM, filled via staging in upload_scene
        let ssbo = Buffer::new(
            ctx,
            scene_sizes.iter().sum::<u64>() + 4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;

        let texture_sampler = create_sampler(
            &ctx.device,
            &SamplerDesc {
                filter: vk::Filter::LINEAR,
                address_mode: vk::SamplerAddressMode::REPEAT,
                max_anisotropy: Some(16.0),
            },
        )?;
        let skybox_sampler = create_sampler(
            &ctx.device,
            &SamplerDesc {
                filter: vk::Filter::LINEAR,
                address_mode: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                max_anisotropy: Some(16.0),
            },
        )?;

        let mut textures = Vec::new();
        for texture_data in &scene.components.textures {
            textures.push(create_texture(
                ctx,
                &texture_data.pixels,
                &TextureDesc {
                    width: texture_data.width,
                    height: texture_data.height,
                    // Data maps (normal, metallic-roughness) are linear and
                    // must not be sRGB-decoded on sample.
                    format: if texture_data.srgb {
                        vk::Format::R8G8B8A8_SRGB
                    } else {
                        vk::Format::R8G8B8A8_UNORM
                    },
                    ..Default::default()
                },
            )?);
        }

        if textures.is_empty() {
            let default_pixels = [255u8, 255, 255, 255];
            textures.push(create_texture(
                ctx,
                &default_pixels,
                &TextureDesc {
                    width: 1,
                    height: 1,
                    ..Default::default()
                },
            )?);
        }

        let skybox_data = &scene.components.skybox;
        let skybox = create_texture(
            ctx,
            &skybox_data.pixels,
            &TextureDesc {
                width: skybox_data.width,
                height: skybox_data.height,
                // Every loader bakes the skybox to linear RGBA16F.
                format: vk::Format::R16G16B16A16_SFLOAT,
                layer_count: 6,
                flags: vk::ImageCreateFlags::CUBE_COMPATIBLE,
                view_type: vk::ImageViewType::CUBE,
                ..Default::default()
            },
        )?;

        let binding_signature =
            reflect_descriptor_bindings(PATH_TRACER_SPV, vk::ShaderStageFlags::COMPUTE)?;
        // The set-0 layout is reflected from mega alone and then reused by
        // every wavefront pipeline, so if Slang ever dead-strips debug_trace
        // out of mega, those pipelines reference a binding the layout doesn't
        // have. That surfaces as an opaque validation error at draw time;
        // catch it here with a message that names the cause.
        if !binding_signature
            .iter()
            .any(|b| b.set == 0 && b.binding == DEBUG_TRACE_BINDING)
        {
            anyhow::bail!(
                "megakernel SPIR-V has no set 0 binding {DEBUG_TRACE_BINDING} (debug_trace) — \
                 it was optimised out. The probe write must stay reachable behind a runtime \
                 branch, never an #ifdef; see debug.slang."
            );
        }
        let descriptor_set_layout =
            descriptors::create_layout(&ctx.device, &binding_signature, textures.len())?;
        let (pipeline_layout, pipeline) =
            create_compute_pipeline(&ctx.device, descriptor_set_layout, PATH_TRACER_SPV)?;

        // A mixed scene can need a second BLAS. Keep the software renderer
        // usable if the device cannot fit the ray-query structures.
        let accel = if ctx.ray_query_supported {
            match AccelStructures::build(ctx, scene) {
                Ok(accel) => accel,
                Err(e)
                    if e.downcast_ref::<vk::Result>()
                        == Some(&vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) =>
                {
                    log::warn!("Not enough GPU memory for ray queries, using software BVH");
                    None
                }
                Err(e) => return Err(e),
            }
        } else {
            None
        };
        let wavefront = Wavefront::new(
            ctx,
            descriptor_set_layout,
            &binding_signature,
            extent,
            accel.as_ref().map(|a| a.tlas),
        )?;
        let descriptor_pool = descriptors::create_pool(
            &ctx.device,
            &binding_signature,
            framebuffer_images.len(),
            textures.len(),
        )?;
        let descriptor_sets = descriptors::create_sets(
            &ctx.device,
            descriptor_set_layout,
            descriptor_pool,
            &descriptors::SceneBindings {
                framebuffer_images: &framebuffer_images,
                uniform_buffers: &uniform_buffers,
                ssbo: &ssbo,
                scene_sizes: &scene_sizes,
                accumulator_view: accumulator.view,
                textures: &textures,
                texture_sampler,
                skybox_view: skybox.view,
                skybox_sampler,
                debug_buffers: &debug_buffers,
            },
        )?;

        Ok(Self {
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            descriptor_pool,
            descriptor_sets,
            binding_signature,
            wavefront,
            accel,
            uniform_buffers,
            debug_buffers,
            ssbo,
            accumulator,
            framebuffer_images,
            framebuffer_format: format,
            textures,
            texture_sampler,
            skybox,
            skybox_sampler,
        })
    }

    unsafe fn create_targets(
        ctx: &VulkanContext,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<(Vec<Image>, Image)> {
        let mut framebuffer_images = Vec::with_capacity(OFFSCREEN_FRAME_COUNT);
        for _ in 0..OFFSCREEN_FRAME_COUNT {
            framebuffer_images.push(Image::new_2d(
                ctx,
                &ImageDesc {
                    width,
                    height,
                    format,
                    usage: vk::ImageUsageFlags::STORAGE
                        | vk::ImageUsageFlags::TRANSFER_SRC
                        | vk::ImageUsageFlags::TRANSFER_DST,
                    ..Default::default()
                },
            )?);
        }

        let accumulator = Image::new_2d(
            ctx,
            &ImageDesc {
                width,
                height,
                format: vk::Format::R32G32B32A32_SFLOAT,
                usage: vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                ..Default::default()
            },
        )?;

        with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
            for image in framebuffer_images
                .iter()
                .chain(std::iter::once(&accumulator))
            {
                cmd_transition_image_layout(
                    &ctx.device,
                    cb,
                    image.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    1,
                )?;
            }
            Ok(())
        })?;

        Ok((framebuffer_images, accumulator))
    }

    pub unsafe fn handle_resize(
        &mut self,
        ctx: &VulkanContext,
        extent: vk::Extent2D,
    ) -> Result<()> {
        let (w, h) = (extent.width.max(1), extent.height.max(1));
        if w == self.accumulator.width && h == self.accumulator.height {
            return Ok(());
        }

        let device = &ctx.device;
        for image in &mut self.framebuffer_images {
            image.destroy(device);
        }
        self.accumulator.destroy(device);

        let (framebuffer_images, accumulator) =
            Self::create_targets(ctx, w, h, self.framebuffer_format)?;
        self.framebuffer_images = framebuffer_images;
        self.accumulator = accumulator;

        descriptors::update_target_bindings(
            device,
            &self.descriptor_sets,
            &self.framebuffer_images,
            self.accumulator.view,
        );
        self.wavefront
            .handle_resize(ctx, vk::Extent2D { width: w, height: h })?;
        Ok(())
    }

    pub fn render_size(&self) -> UVec2 {
        UVec2::new(self.accumulator.width, self.accumulator.height)
    }

    /// Denoiser AOV images (albedo, normal) from the wavefront path; written
    /// by shade at bounce 0, so valid in wavefront mode with or without ReSTIR.
    pub fn aov_images(&self) -> (&Image, &Image) {
        self.wavefront.aov_images()
    }

    /// Prev-camera pose for ReSTIR temporal reprojection; written alongside
    /// the camera UBO for the same frame slot.
    pub unsafe fn write_restir_camera(
        &self,
        device: &Device,
        frame_index: usize,
        prev_origin: glam::Vec3,
        prev_rotation: glam::Mat4,
    ) -> Result<()> {
        self.wavefront
            .write_restir_camera(device, frame_index, prev_origin, prev_rotation)
    }

    pub unsafe fn upload_scene(&self, ctx: &VulkanContext, scene: &Scene) -> Result<()> {
        let sizes = buffer_sizes(scene);
        let total_size: u64 = sizes.iter().sum();

        // stage on the host, then copy into the device-local ssbo; only runs
        // at startup and scene reload, where the device is already idle
        if total_size > 0 {
            let mut staging =
                Buffer::new_host(ctx, total_size, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write_with(&ctx.device, total_size, |ptr| scene.write_buffers(ptr))?;

            with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(0)
                    .size(total_size);
                ctx.device
                    .cmd_copy_buffer(cb, staging.buffer, self.ssbo.buffer, &[region]);
                Ok(())
            })?;
            staging.destroy(&ctx.device);
        }

        info!(
            "uploaded scene, sizes: bvh({}), mat({}), tri({}), lights({}), emissive_tris({}), cdf({}), env_cdf({}), light_tree({}), total {}",
            sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5], sizes[6], sizes[7], total_size
        );

        Ok(())
    }

    pub unsafe fn record_dispatch(
        &mut self,
        device: &Device,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        render_extent: UVec2,
        query_pool: vk::QueryPool,
        mode: PtDispatch,
        restir_enabled: bool,
        restir_gi: bool,
        restir_unbiased: bool,
        history_valid: bool,
        restir_parity: bool,
        max_bounces: u32,
        use_hw_rq: bool,
        stage_timer: &mut StageTimer,
    ) -> Result<()> {
        let info = vk::CommandBufferBeginInfo::default();

        device.begin_command_buffer(command_buffer, &info)?;

        let first_query = frame_index as u32 * 2;
        device.cmd_reset_query_pool(command_buffer, query_pool, first_query, 2);
        device.cmd_write_timestamp(
            command_buffer,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            query_pool,
            first_query,
        );

        stage_timer.clear_slot(frame_index);
        if mode != PtDispatch::Off && render_extent.x > 0 && render_extent.y > 0 {
            match mode {
                PtDispatch::Wavefront => {
                    stage_timer.begin_slot(device, command_buffer, frame_index);
                    self.wavefront.record(
                        device,
                        command_buffer,
                        self.descriptor_sets[frame_index],
                        render_extent,
                        frame_index,
                        restir_enabled,
                        restir_gi,
                        restir_unbiased,
                        history_valid,
                        restir_parity,
                        max_bounces,
                        use_hw_rq,
                        stage_timer,
                    );
                }
                PtDispatch::Megakernel => {
                    // serialize accumulator access across submissions
                    let accumulate_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                        );
                    device.cmd_pipeline_barrier(
                        command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[accumulate_barrier],
                        &[] as &[vk::BufferMemoryBarrier],
                        &[] as &[vk::ImageMemoryBarrier],
                    );

                    let scene_set = self.descriptor_sets[frame_index];
                    if !use_hw_rq
                        || !self
                            .wavefront
                            .bind_hw_mega(device, command_buffer, scene_set)
                    {
                        device.cmd_bind_pipeline(
                            command_buffer,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipeline,
                        );
                        device.cmd_bind_descriptor_sets(
                            command_buffer,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipeline_layout,
                            0,
                            &[scene_set],
                            &[],
                        );
                    }

                    let groups_x = render_extent.x.div_ceil(TILE_SIZE);
                    let groups_y = render_extent.y.div_ceil(TILE_SIZE);
                    device.cmd_dispatch(command_buffer, groups_x.max(1), groups_y.max(1), 1);
                }
                PtDispatch::Off => unreachable!(),
            }
        }

        device.cmd_write_timestamp(
            command_buffer,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            query_pool,
            first_query + 1,
        );

        device.end_command_buffer(command_buffer)?;

        Ok(())
    }

    /// HW ray-query pipelines are ready (device support + AS + shaders).
    pub fn hw_ray_query_available(&self, mode: PtDispatch) -> bool {
        match mode {
            PtDispatch::Wavefront => self.wavefront.has_hw_pipelines(),
            PtDispatch::Megakernel => self.wavefront.has_hw_mega(),
            PtDispatch::Off => false,
        }
    }

    /// Read the probe record for a completed frame out of its persistent
    /// mapping. `frame_index` must be the frame whose fence has signalled — the
    /// caller owns that ordering, and reading the matching buffer is what keeps
    /// the record from being torn by a later in-flight frame.
    ///
    /// Returns `None` unless the record validates: `magic` at offset 0 and the
    /// sentinel in the last field of the last bounce must both be intact, which
    /// together catch both "never written" and "layout drifted".
    pub unsafe fn read_debug_trace(&self, frame_index: usize) -> Option<DebugTrace> {
        let bytes = self.debug_buffers[frame_index]
            .read_bytes(size_of::<DebugTrace>())
            .ok()?;
        let trace = std::ptr::read_unaligned(bytes.as_ptr().cast::<DebugTrace>());
        trace.validate().then_some(trace)
    }

    pub unsafe fn destroy(&mut self, ctx: &VulkanContext) {
        let device = &ctx.device;
        self.wavefront.destroy(device);
        if let Some(accel) = &mut self.accel {
            accel.destroy(ctx);
        }
        device.destroy_pipeline(self.pipeline, None);
        device.destroy_pipeline_layout(self.pipeline_layout, None);
        device.destroy_descriptor_pool(self.descriptor_pool, None);
        device.destroy_descriptor_set_layout(self.descriptor_set_layout, None);

        for buffer in &mut self.uniform_buffers {
            buffer.destroy(device);
        }
        for buffer in &mut self.debug_buffers {
            buffer.destroy(device);
        }
        self.ssbo.destroy(device);
        self.accumulator.destroy(device);
        for image in &mut self.framebuffer_images {
            image.destroy(device);
        }
        for texture in &mut self.textures {
            texture.destroy(device);
        }
        self.skybox.destroy(device);
        device.destroy_sampler(self.texture_sampler, None);
        device.destroy_sampler(self.skybox_sampler, None);
    }
}

fn buffer_sizes(scene: &Scene) -> [u64; 8] {
    let (bvh, mat, tri, lights, emissive, cdf, env_cdf, light_tree) = scene.get_buffer_sizes();
    [
        bvh as u64,
        mat as u64,
        tri as u64,
        lights as u64,
        emissive as u64,
        cdf as u64,
        env_cdf as u64,
        light_tree as u64,
    ]
}
