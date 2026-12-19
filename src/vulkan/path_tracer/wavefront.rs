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
use ash::{Device, vk};
use glam::UVec2;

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
use crate::vulkan::utils::stage_timer::{StageTag, StageTimer};

use super::PtShaderSet;

/// Upper limit of the runtime bounce-cap setting (the host loop bound is a
/// per-frame parameter; see VulkanRenderer::max_bounces).
pub const MAX_BOUNCES: u32 = 32;

const LUT_SIZE: u32 = 32;

/// Header buffer layout: [queue A, queue B, shadow], 16 B each; bytes 4..16
/// of each header are the VkDispatchIndirectCommand (queues.slang). count
/// sits first so count+groups_x reset with one 8-byte fill.
const HEADER_STRIDE: u64 = 16;
const HEADER_SHADOW: u64 = 2;
/// Byte offset of the VkDispatchIndirectCommand within a header.
const HEADER_INDIRECT: u64 = 4;
/// Byte offset + size of the per-bounce reset region (count + groups_x).
const HEADER_RESET_OFFSET: u64 = 0;
const HEADER_RESET_SIZE: u64 = 8;

/// Push-constant flags (queues.slang PT_FLAG_*).
const FLAG_RESTIR_DI: u32 = 1;
const FLAG_HISTORY_VALID: u32 = 2;
const FLAG_RESTIR_UNBIASED: u32 = 4;
const FLAG_RESTIR_GI: u32 = 8;
const FLAG_RESTIR_PARITY: u32 = 16;
const FLAG_HW_RQ: u32 = 32;

const RAYGEN_SPV: &[u8] = include_bytes!("../../shaders/out/pt_raygen.spv");
const INTERSECT_SPV: &[u8] = include_bytes!("../../shaders/out/pt_intersect.spv");
const SHADE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_shade.spv");
const SHADOW_SPV: &[u8] = include_bytes!("../../shaders/out/pt_shadow.spv");
const ACCUMULATE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_accumulate.spv");
const LUT_BAKE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_lut_bake.spv");
const RESTIR_TEMPORAL_SPV: &[u8] = include_bytes!("../../shaders/out/pt_restir_di_temporal.spv");
const RESTIR_SPATIAL_SPV: &[u8] = include_bytes!("../../shaders/out/pt_restir_di_spatial.spv");
const RESTIR_GI_TEMPORAL_SPV: &[u8] = include_bytes!("../../shaders/out/pt_restir_gi_temporal.spv");
const RESTIR_GI_SPATIAL_SPV: &[u8] = include_bytes!("../../shaders/out/pt_restir_gi_spatial.spv");
const RESTIR_GI_RESOLVE_SPV: &[u8] = include_bytes!("../../shaders/out/pt_restir_gi_resolve.spv");
const MEGA_HW_SPV: &[u8] = include_bytes!("../../shaders/out/pt_mega_hw.spv");
const INTERSECT_HW_SPV: &[u8] = include_bytes!("../../shaders/out/pt_intersect_hw.spv");
const SHADOW_HW_SPV: &[u8] = include_bytes!("../../shaders/out/pt_shadow_hw.spv");
const RESTIR_TEMPORAL_HW_SPV: &[u8] =
    include_bytes!("../../shaders/out/pt_restir_di_temporal_hw.spv");
const RESTIR_GI_RESOLVE_HW_SPV: &[u8] =
    include_bytes!("../../shaders/out/pt_restir_gi_resolve_hw.spv");

/// Prev-camera pose for ReSTIR reprojection (reservoir.slang RestirCamera).
/// One host-visible copy per frame in flight, written with the camera UBO.
#[repr(C)]
#[derive(Clone, Copy)]
struct RestirCameraUbo {
    prev_origin: [f32; 4],
    prev_rotation: glam::Mat4,
}

struct Pipelines {
    raygen: vk::Pipeline,
    intersect: vk::Pipeline,
    shade: vk::Pipeline,
    shadow: vk::Pipeline,
    accumulate: vk::Pipeline,
    lut_bake: vk::Pipeline,
    restir_temporal: vk::Pipeline,
    restir_spatial: vk::Pipeline,
    restir_gi_temporal: vk::Pipeline,
    restir_gi_spatial: vk::Pipeline,
    restir_gi_resolve: vk::Pipeline,
    hw: Option<HwPipelines>,
    // The hardware megakernel shares the wavefront layout and TLAS at set 1.
    mega_hw: Option<vk::Pipeline>,
}

/// Hardware ray-query replacements for the tracing kernels; the rest are
/// shared with the software set. GI temporal/spatial trace nothing (SW-only);
/// only GI resolve has a visibility ray, hence an HW variant.
struct HwPipelines {
    intersect: vk::Pipeline,
    shadow: vk::Pipeline,
    restir_temporal: vk::Pipeline,
    restir_gi_resolve: vk::Pipeline,
}

impl Pipelines {
    unsafe fn create(
        device: &Device,
        layout: vk::PipelineLayout,
        set: &PtShaderSet,
        with_hw: bool,
    ) -> Result<Self> {
        // Keep the old pipelines live until the complete replacement is ready.
        // A later failure must also free any handles created earlier in the batch.
        let mut pending = Vec::new();
        let mut make = |spv: &[u8]| -> Result<vk::Pipeline> {
            let pipeline = create_compute_pipeline_with_layout(device, layout, spv)?;
            pending.push(pipeline);
            Ok(pipeline)
        };
        let result = (|| -> Result<Self> {
            let hw = match (
                with_hw,
                &set.intersect_hw,
                &set.shadow_hw,
                &set.restir_temporal_hw,
                &set.restir_gi_resolve_hw,
            ) {
                (true, Some(intersect), Some(shadow), Some(temporal), Some(resolve)) => {
                    Some(HwPipelines {
                        intersect: make(intersect)?,
                        shadow: make(shadow)?,
                        restir_temporal: make(temporal)?,
                        restir_gi_resolve: make(resolve)?,
                    })
                }
                _ => None,
            };
            let mega_hw = if with_hw {
                set.mega_hw.as_deref().map(&mut make).transpose()?
            } else {
                None
            };
            Ok(Self {
                raygen: make(&set.raygen)?,
                intersect: make(&set.intersect)?,
                shade: make(&set.shade)?,
                shadow: make(&set.shadow)?,
                accumulate: make(&set.accumulate)?,
                lut_bake: make(&set.lut_bake)?,
                restir_temporal: make(&set.restir_temporal)?,
                restir_spatial: make(&set.restir_spatial)?,
                restir_gi_temporal: make(&set.restir_gi_temporal)?,
                restir_gi_spatial: make(&set.restir_gi_spatial)?,
                restir_gi_resolve: make(&set.restir_gi_resolve)?,
                hw,
                mega_hw,
            })
        })();
        if result.is_err() {
            for pipeline in pending {
                device.destroy_pipeline(pipeline, None);
            }
        }
        result
    }

    unsafe fn destroy(&mut self, device: &Device) {
        if let Some(pipeline) = self.mega_hw.take() {
            device.destroy_pipeline(pipeline, None);
        }
        if let Some(hw) = self.hw.take() {
            for p in [
                hw.intersect,
                hw.shadow,
                hw.restir_temporal,
                hw.restir_gi_resolve,
            ] {
                device.destroy_pipeline(p, None);
            }
        }
        for p in [
            self.raygen,
            self.intersect,
            self.shade,
            self.shadow,
            self.accumulate,
            self.lut_bake,
            self.restir_temporal,
            self.restir_spatial,
            self.restir_gi_temporal,
            self.restir_gi_spatial,
            self.restir_gi_resolve,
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

/// ReSTIR working set: reservoirs (set 2), the G-buffer it reads/writes
/// (set 1 bindings 10–12) and the per-frame prev-camera UBOs.
struct RestirResources {
    r_prev: Buffer, // set 2 binding 0: last frame's final reservoirs
    r_tmp: Buffer,  // set 2 binding 1: temporal -> spatial handoff
    camera_ubos: Vec<Buffer>, // set 2 binding 2, one per frame in flight
    gbuf_pos: Image,       // set 1 binding 10
    gbuf_geom: [Image; 2], // set 1 binding 11 (temporal ping-pong)
    aov_albedo: Image,     // set 1 binding 12
    aov_normal: Image,     // set 1 binding 16
    // ReSTIR GI (§Phase 5): set 2 bindings 3/4 reservoirs + set 1 bindings
    // 20-24 per-frame sample side channels.
    gi_prev: Buffer,       // set 2 binding 3: spatial output / next history
    gi_tmp: Buffer,        // set 2 binding 4: temporal -> spatial handoff
    gi_beta1: Buffer,      // set 1 binding 20
    gi_radiance: Buffer,   // set 1 binding 21
    gi_vertex: Buffer,     // set 1 binding 22
    gi_prim_hit: Buffer,   // set 1 binding 23
    gi_prim_dir: Buffer,   // set 1 binding 24
}

impl RestirResources {
    unsafe fn create(ctx: &VulkanContext, extent: vk::Extent2D) -> Result<Self> {
        let pixel_count = extent.width.max(1) as u64 * extent.height.max(1) as u64;
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;

        let camera_ubos = (0..crate::vulkan::constants::OFFSCREEN_FRAME_COUNT)
            .map(|_| {
                Buffer::new_host(
                    ctx,
                    std::mem::size_of::<RestirCameraUbo>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let gbuf = |format: vk::Format, usage: vk::ImageUsageFlags| -> Result<Image> {
            Image::new_2d(
                ctx,
                &ImageDesc {
                    width: extent.width.max(1),
                    height: extent.height.max(1),
                    format,
                    usage,
                    ..Default::default()
                },
            )
        };
        let storage_img = vk::ImageUsageFlags::STORAGE;
        // the AOVs are read back at save time for the denoiser
        let aov_usage = storage_img | vk::ImageUsageFlags::TRANSFER_SRC;
        let gbuf_pos = gbuf(vk::Format::R32G32B32A32_SFLOAT, storage_img)?;
        let gbuf_geom = [
            gbuf(vk::Format::R32G32B32A32_SFLOAT, storage_img)?,
            gbuf(vk::Format::R32G32B32A32_SFLOAT, storage_img)?,
        ];
        let aov_albedo = gbuf(vk::Format::R16G16B16A16_SFLOAT, aov_usage)?;
        let aov_normal = gbuf(vk::Format::R16G16B16A16_SFLOAT, aov_usage)?;

        with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
            for image in [
                &gbuf_pos,
                &gbuf_geom[0],
                &gbuf_geom[1],
                &aov_albedo,
                &aov_normal,
            ] {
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

        // GI reservoir stride is 64 B (gi_reservoir.slang GiReservoirPacked);
        // the five side channels are one float4 (16 B) per pixel.
        let gi_res = |bytes: u64| Buffer::new(ctx, (bytes * pixel_count).max(bytes), storage, device_local);

        Ok(Self {
            r_prev: Buffer::new(ctx, (32 * pixel_count).max(32), storage, device_local)?,
            r_tmp: Buffer::new(ctx, (32 * pixel_count).max(32), storage, device_local)?,
            camera_ubos,
            gbuf_pos,
            gbuf_geom,
            aov_albedo,
            aov_normal,
            gi_prev: gi_res(64)?,
            gi_tmp: gi_res(64)?,
            gi_beta1: gi_res(16)?,
            gi_radiance: gi_res(16)?,
            gi_vertex: gi_res(16)?,
            gi_prim_hit: gi_res(16)?,
            gi_prim_dir: gi_res(16)?,
        })
    }

    unsafe fn destroy(&mut self, device: &Device) {
        self.r_prev.destroy(device);
        self.r_tmp.destroy(device);
        for ubo in &mut self.camera_ubos {
            ubo.destroy(device);
        }
        self.gbuf_pos.destroy(device);
        for image in &mut self.gbuf_geom {
            image.destroy(device);
        }
        self.aov_albedo.destroy(device);
        self.aov_normal.destroy(device);
        for b in [
            &mut self.gi_prev,
            &mut self.gi_tmp,
            &mut self.gi_beta1,
            &mut self.gi_radiance,
            &mut self.gi_vertex,
            &mut self.gi_prim_hit,
            &mut self.gi_prim_dir,
        ] {
            b.destroy(device);
        }
    }
}

pub struct Wavefront {
    pipeline_layout: vk::PipelineLayout,
    set1_layout: vk::DescriptorSetLayout,
    set2_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set1: vk::DescriptorSet,
    set2: Vec<vk::DescriptorSet>, // per frame in flight (prev-camera UBO)
    pipelines: Pipelines,
    /// TLAS bound at set 1 binding 19 when the scene supports ray queries.
    tlas: Option<vk::AccelerationStructureKHR>,
    buffers: PathBuffers,
    restir: RestirResources,
    lut_e_ggx: Image,
    lut_dielec: Image,
    lut_sampler: vk::Sampler,
    /// false forces a LUT bake dispatch at the head of the next recorded
    /// frame (startup and after every shader reload).
    luts_baked: bool,
    /// merged set-1/set-2 interface; hot reloads must preserve it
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
        restir_temporal: RESTIR_TEMPORAL_SPV.to_vec(),
        restir_spatial: RESTIR_SPATIAL_SPV.to_vec(),
        restir_gi_temporal: RESTIR_GI_TEMPORAL_SPV.to_vec(),
        restir_gi_spatial: RESTIR_GI_SPATIAL_SPV.to_vec(),
        restir_gi_resolve: RESTIR_GI_RESOLVE_SPV.to_vec(),
        mega_hw: Some(MEGA_HW_SPV.to_vec()),
        intersect_hw: Some(INTERSECT_HW_SPV.to_vec()),
        shadow_hw: Some(SHADOW_HW_SPV.to_vec()),
        restir_temporal_hw: Some(RESTIR_TEMPORAL_HW_SPV.to_vec()),
        restir_gi_resolve_hw: Some(RESTIR_GI_RESOLVE_HW_SPV.to_vec()),
    }
}

/// The hardware megakernel binds only the scene set and the existing TLAS.
/// Validate it independently so optional shader files can appear or disappear
/// on reload without changing either descriptor layout.
fn reflect_wavefront(
    set: &PtShaderSet,
    with_hw: bool,
    scene_bindings: &[ReflectedBinding],
) -> Result<Vec<ReflectedBinding>> {
    let mut kernels: Vec<&Vec<u8>> = vec![
        &set.raygen,
        &set.intersect,
        &set.shade,
        &set.shadow,
        &set.accumulate,
        &set.lut_bake,
        &set.restir_temporal,
        &set.restir_spatial,
        &set.restir_gi_temporal,
        &set.restir_gi_spatial,
        &set.restir_gi_resolve,
    ];
    if with_hw && set.has_hw_variants() {
        kernels.extend(
            [
                &set.intersect_hw,
                &set.shadow_hw,
                &set.restir_temporal_hw,
                &set.restir_gi_resolve_hw,
            ]
            .iter()
            .filter_map(|spv| spv.as_ref()),
        );
    }
    let mut kernels = kernels
        .iter()
        .map(|spv| reflect_descriptor_bindings(spv, vk::ShaderStageFlags::COMPUTE))
        .collect::<Result<Vec<_>>>()?;
    if with_hw {
        let tlas = ReflectedBinding {
            set: 1,
            binding: 19,
            descriptor_type: vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
            count: 1,
            is_runtime_array: false,
            stages: vk::ShaderStageFlags::COMPUTE,
        };
        if let Some(mega) = &set.mega_hw {
            let bindings = reflect_descriptor_bindings(mega, vk::ShaderStageFlags::COMPUTE)?;
            if !bindings.contains(&tlas)
                || !bindings
                    .iter()
                    .any(|b| b.set == 0 && b.binding == super::DEBUG_TRACE_BINDING)
                || bindings
                    .iter()
                    .any(|b| b != &tlas && !scene_bindings.contains(b))
            {
                bail!(
                    "hardware megakernel must retain the scene probe and TLAS bindings and use no extra descriptors"
                );
            }
        }
        // Keep the TLAS slot even if all HW variants are absent on this reload.
        kernels.push(vec![tlas]);
    }
    merge_reflected(&kernels)
}

impl Wavefront {
    pub unsafe fn new(
        ctx: &VulkanContext,
        set0_layout: vk::DescriptorSetLayout,
        scene_bindings: &[ReflectedBinding],
        extent: vk::Extent2D,
        tlas: Option<vk::AccelerationStructureKHR>,
    ) -> Result<Self> {
        let device = &ctx.device;
        let shaders = embedded_shader_set();
        let with_hw = tlas.is_some();
        let binding_signature = reflect_wavefront(&shaders, with_hw, scene_bindings)?;
        let frame_count = crate::vulkan::constants::OFFSCREEN_FRAME_COUNT;

        let set1_bindings = layout_bindings_for_set(&binding_signature, 1, &[])?;
        let set2_bindings = layout_bindings_for_set(&binding_signature, 2, &[])?;
        if set1_bindings.is_empty() || set2_bindings.is_empty() {
            bail!("wavefront kernels declare no set-1/set-2 bindings");
        }
        let set1_layout = create_descriptor_set_layout(device, &set1_bindings)?;
        let set2_layout = create_descriptor_set_layout(device, &set2_bindings)?;

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8); // PtPush { bounce, flags } — queues.slang
        let set_layouts = [set0_layout, set1_layout, set2_layout];
        let push_ranges = [push_range];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

        let pipelines = Pipelines::create(device, pipeline_layout, &shaders, with_hw)?;

        // set 2 is per frame in flight (its prev-camera UBO is host-written
        // once the frame fence signals); set 1 is a single instance
        let mut sizes = pool_sizes(&set1_bindings, 1);
        sizes.extend(pool_sizes(&set2_bindings, frame_count as u32));
        let pool = create_descriptor_pool(
            device,
            &sizes,
            1 + frame_count as u32,
            vk::DescriptorPoolCreateFlags::empty(),
        )?;
        let set1 = allocate_descriptor_sets(device, pool, set1_layout, 1)?[0];
        let set2 = allocate_descriptor_sets(device, pool, set2_layout, frame_count)?;

        let pixel_count = extent.width.max(1) as u64 * extent.height.max(1) as u64;
        let buffers = PathBuffers::create(ctx, pixel_count)?;
        let restir = RestirResources::create(ctx, extent)?;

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
            set2_layout,
            pool,
            set1,
            set2,
            pipelines,
            tlas,
            buffers,
            restir,
            lut_e_ggx,
            lut_dielec,
            lut_sampler,
            luts_baked: false,
            binding_signature,
        };
        wavefront.write_descriptors(device);
        Ok(wavefront)
    }

    /// Denoiser AOV images (albedo, normal) — rgba16f, GENERAL layout,
    /// TRANSFER_SRC-capable, written by shade at bounce 0.
    pub fn aov_images(&self) -> (&Image, &Image) {
        (&self.restir.aov_albedo, &self.restir.aov_normal)
    }

    /// Host-side prev-camera write for ReSTIR reprojection; call alongside
    /// the camera UBO update (the slot's fence has signaled).
    pub unsafe fn write_restir_camera(
        &self,
        device: &Device,
        frame_index: usize,
        prev_origin: glam::Vec3,
        prev_rotation: glam::Mat4,
    ) -> Result<()> {
        let ubo = RestirCameraUbo {
            prev_origin: [prev_origin.x, prev_origin.y, prev_origin.z, 0.0],
            prev_rotation,
        };
        self.restir.camera_ubos[frame_index].write(device, std::slice::from_ref(&ubo))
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

        // ReSTIR GI set-1 side channels (bindings 20-24)
        let gi_beta1 = whole(&self.restir.gi_beta1);
        let gi_radiance = whole(&self.restir.gi_radiance);
        let gi_vertex = whole(&self.restir.gi_vertex);
        let gi_prim_hit = whole(&self.restir.gi_prim_hit);
        let gi_prim_dir = whole(&self.restir.gi_prim_dir);

        let general = vk::ImageLayout::GENERAL;
        let e_ggx_sampled = [image_info(self.lut_sampler, self.lut_e_ggx.view, general)];
        let dielec_sampled = [image_info(self.lut_sampler, self.lut_dielec.view, general)];
        let e_ggx_storage = [image_info(vk::Sampler::null(), self.lut_e_ggx.view, general)];
        let dielec_storage = [image_info(vk::Sampler::null(), self.lut_dielec.view, general)];

        let null_sampler = vk::Sampler::null();
        let gbuf_pos = [image_info(null_sampler, self.restir.gbuf_pos.view, general)];
        let gbuf_geom = [
            image_info(null_sampler, self.restir.gbuf_geom[0].view, general),
            image_info(null_sampler, self.restir.gbuf_geom[1].view, general),
        ];
        let aov_albedo = [image_info(null_sampler, self.restir.aov_albedo.view, general)];
        let aov_normal = [image_info(null_sampler, self.restir.aov_normal.view, general)];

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
            image_write(self.set1, 10, storage_img, &gbuf_pos),
            image_write(self.set1, 11, storage_img, &gbuf_geom),
            image_write(self.set1, 12, storage_img, &aov_albedo),
            buffer_write(self.set1, 13, ty, &media),
            image_write(self.set1, 14, combined, &e_ggx_sampled),
            image_write(self.set1, 15, combined, &dielec_sampled),
            image_write(self.set1, 16, storage_img, &aov_normal),
            image_write(self.set1, 17, storage_img, &e_ggx_storage),
            image_write(self.set1, 18, storage_img, &dielec_storage),
            buffer_write(self.set1, 20, ty, &gi_beta1),
            buffer_write(self.set1, 21, ty, &gi_radiance),
            buffer_write(self.set1, 22, ty, &gi_vertex),
            buffer_write(self.set1, 23, ty, &gi_prim_hit),
            buffer_write(self.set1, 24, ty, &gi_prim_dir),
        ];
        device.update_descriptor_sets(&writes, &[] as &[vk::CopyDescriptorSet]);

        // TLAS at binding 19 for the HW ray-query kernels
        if let Some(tlas) = self.tlas {
            let structures = [tlas];
            let mut accel_info = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                .acceleration_structures(&structures);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(self.set1)
                .dst_binding(19)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
            let mut write = write.push_next(&mut accel_info);
            // descriptorCount comes from the pNext chain length for AS writes
            write.descriptor_count = 1;
            device.update_descriptor_sets(&[write], &[] as &[vk::CopyDescriptorSet]);
        }

        // set 2: shared reservoirs (DI + GI) + this slot's prev-camera UBO
        let r_prev = whole(&self.restir.r_prev);
        let r_tmp = whole(&self.restir.r_tmp);
        let gi_prev = whole(&self.restir.gi_prev);
        let gi_tmp = whole(&self.restir.gi_tmp);
        for (set, ubo) in self.set2.iter().zip(&self.restir.camera_ubos) {
            let cam = [buffer_info(ubo.buffer, 0, ubo.size)];
            let writes = [
                buffer_write(*set, 0, ty, &r_prev),
                buffer_write(*set, 1, ty, &r_tmp),
                buffer_write(*set, 2, vk::DescriptorType::UNIFORM_BUFFER, &cam),
                buffer_write(*set, 3, ty, &gi_prev),
                buffer_write(*set, 4, ty, &gi_tmp),
            ];
            device.update_descriptor_sets(&writes, &[] as &[vk::CopyDescriptorSet]);
        }
    }

    pub unsafe fn handle_resize(&mut self, ctx: &VulkanContext, extent: vk::Extent2D) -> Result<()> {
        // caller (PathTracer::handle_resize path) has the device idle
        self.buffers.destroy(&ctx.device);
        self.restir.destroy(&ctx.device);
        let pixel_count = extent.width.max(1) as u64 * extent.height.max(1) as u64;
        self.buffers = PathBuffers::create(ctx, pixel_count)?;
        self.restir = RestirResources::create(ctx, extent)?;
        self.write_descriptors(&ctx.device);
        Ok(())
    }

    /// Swap in freshly compiled kernels (hot reload). The merged set-1
    /// interface must be unchanged; LUTs are re-baked on the next frame.
    pub unsafe fn rebuild_pipelines(
        &mut self,
        device: &Device,
        set: &PtShaderSet,
        scene_bindings: &[ReflectedBinding],
    ) -> Result<()> {
        let with_hw = self.tlas.is_some();
        let reflected = reflect_wavefront(set, with_hw, scene_bindings)?;
        if reflected != self.binding_signature {
            bail!(
                "wavefront binding interface changed; keeping current pipelines.\n  reloaded: {reflected:?}\n  expected: {:?}",
                self.binding_signature
            );
        }
        let new_pipelines = Pipelines::create(device, self.pipeline_layout, set, with_hw)?;
        self.pipelines.destroy(device);
        self.pipelines = new_pipelines;
        self.luts_baked = false;
        Ok(())
    }

    /// Record the §2.4 frame graph (with the Phase 4 ReSTIR passes spliced
    /// between intersect0 and shade0 when enabled). The caller began the
    /// command buffer and binds nothing; set 0 is the scene set for this
    /// frame slot.
    pub unsafe fn record(
        &mut self,
        device: &Device,
        cb: vk::CommandBuffer,
        set0: vk::DescriptorSet,
        extent: UVec2,
        frame_index: usize,
        restir_enabled: bool,
        restir_gi: bool,
        restir_unbiased: bool,
        history_valid: bool,
        restir_parity: bool,
        max_bounces: u32,
        use_hw_rq: bool,
        timer: &mut StageTimer,
    ) {
        // HW ray-query kernel substitutions (same layout, same queues)
        let hw = if use_hw_rq {
            self.pipelines.hw.as_ref()
        } else {
            None
        };
        let intersect_pipeline = hw.map_or(self.pipelines.intersect, |p| p.intersect);
        let shadow_pipeline = hw.map_or(self.pipelines.shadow, |p| p.shadow);
        let restir_temporal_pipeline = hw.map_or(self.pipelines.restir_temporal, |p| p.restir_temporal);
        let restir_gi_resolve_pipeline =
            hw.map_or(self.pipelines.restir_gi_resolve, |p| p.restir_gi_resolve);
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let indirect = vk::PipelineStageFlags::DRAW_INDIRECT;

        let barrier = |src_stage: vk::PipelineStageFlags,
                       dst_stage: vk::PipelineStageFlags,
                       src_access: vk::AccessFlags,
                       dst_access: vk::AccessFlags| {
            let mem = vk::MemoryBarrier::default()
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
            &[set0, self.set1, self.set2[frame_index]],
            &[],
        );

        // HISTORY_VALID / UNBIASED apply to whichever reuse estimator runs.
        let restir_any = restir_enabled || restir_gi;
        let flags = if restir_enabled { FLAG_RESTIR_DI } else { 0 }
            | if restir_gi { FLAG_RESTIR_GI } else { 0 }
            | if restir_any && history_valid { FLAG_HISTORY_VALID } else { 0 }
            | if restir_any && restir_unbiased { FLAG_RESTIR_UNBIASED } else { 0 }
            | if restir_any && restir_parity { FLAG_RESTIR_PARITY } else { 0 }
            | if hw.is_some() { FLAG_HW_RQ } else { 0 };

        // raygen reads pt_push.flags (the GI-clear gate) and runs before the
        // per-bounce push below, so seed the push constant up front.
        let push0 = [0u32, flags];
        device.cmd_push_constants(
            cb,
            self.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            bytemuck_bytes(&push0),
        );

        if !self.luts_baked {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.lut_bake);
            device.cmd_dispatch(cb, LUT_SIZE / 8, LUT_SIZE / 8, LUT_SIZE + 1);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
            self.luts_baked = true;
            timer.stamp(device, cb, frame_index, StageTag::LutBake);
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
        timer.stamp(device, cb, frame_index, StageTag::Raygen);

        let headers = self.buffers.headers.buffer;
        for bounce in 0..max_bounces.clamp(1, MAX_BOUNCES) {
            let cur = (bounce & 1) as u64;
            let nxt = 1 - cur;

            let push = [bounce, flags];
            device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck_bytes(&push),
            );

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, intersect_pipeline);
            device.cmd_dispatch_indirect(cb, headers, cur * HEADER_STRIDE + HEADER_INDIRECT);

            if bounce > 0 {
                // Reset the producer + shadow queue headers (count+groups_x;
                // groups_y/z stay 1 from raygen's init). Recorded after
                // intersect so the fills overlap it: they touch only [nxt] and
                // [shadow], which intersect neither reads nor writes. The
                // WAR against the previous bounce's shade/shadow reads of
                // these headers is ordered by the post-shadow barrier below
                // (dst stage TRANSFER).
                for header in [nxt, HEADER_SHADOW] {
                    let base = header * HEADER_STRIDE;
                    device.cmd_fill_buffer(
                        cb,
                        headers,
                        base + HEADER_RESET_OFFSET,
                        HEADER_RESET_SIZE,
                        0,
                    );
                }
            }

            // intersect's path_hit -> restir/shade, and the header fills ->
            // shade's queue pushes, in one merged barrier
            barrier(
                compute | transfer,
                compute,
                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                shader_rw,
            );
            timer.stamp(device, cb, frame_index, StageTag::Intersect(bounce));

            if bounce == 0 && restir_enabled {
                // ReSTIR DI on the primary hits: temporal (RIS + history,
                // writes the G-buffer + r_tmp) then spatial (r_tmp -> r_prev,
                // which shade0 consumes and next frame treats as history)
                let gx = extent.x.div_ceil(8).max(1);
                let gy = extent.y.div_ceil(8).max(1);
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, restir_temporal_pipeline);
                device.cmd_dispatch(cb, gx, gy, 1);
                barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
                timer.stamp(device, cb, frame_index, StageTag::RestirTemporal);

                device.cmd_bind_pipeline(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipelines.restir_spatial,
                );
                device.cmd_dispatch(cb, gx, gy, 1);
                barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
                timer.stamp(device, cb, frame_index, StageTag::RestirSpatial);
            }

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.shade);
            device.cmd_dispatch_indirect(cb, headers, cur * HEADER_STRIDE + HEADER_INDIRECT);
            barrier(
                compute,
                compute | indirect,
                vk::AccessFlags::SHADER_WRITE,
                shader_rw_indirect,
            );
            timer.stamp(device, cb, frame_index, StageTag::Shade(bounce));

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, shadow_pipeline);
            device.cmd_dispatch_indirect(cb, headers, HEADER_SHADOW * HEADER_STRIDE + HEADER_INDIRECT);
            // radiance visible to the next shade/accumulate; TRANSFER covers
            // the write-after-read on the next bounce's header fills
            barrier(
                compute,
                compute | transfer,
                vk::AccessFlags::SHADER_WRITE,
                shader_rw | vk::AccessFlags::TRANSFER_WRITE,
            );
            timer.stamp(device, cb, frame_index, StageTag::Shadow(bounce));
        }

        // ReSTIR GI (§Phase 5): the whole path is now recorded, so resample the
        // indirect samples and gather them into path_radiance before accumulate.
        // temporal (initial sample + history) -> spatial (taps) -> resolve
        // (BSDF eval + visibility). The loop's final post-shadow barrier makes
        // the path_gi_* / G-buffer writes visible to temporal.
        if restir_gi {
            let gx = extent.x.div_ceil(8).max(1);
            let gy = extent.y.div_ceil(8).max(1);
            // GI passes read only pt_push.flags (bounce unused)
            let push = [0u32, flags];
            device.cmd_push_constants(
                cb,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck_bytes(&push),
            );

            device.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipelines.restir_gi_temporal,
            );
            device.cmd_dispatch(cb, gx, gy, 1);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
            timer.stamp(device, cb, frame_index, StageTag::RestirGiTemporal);

            device.cmd_bind_pipeline(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipelines.restir_gi_spatial,
            );
            device.cmd_dispatch(cb, gx, gy, 1);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
            timer.stamp(device, cb, frame_index, StageTag::RestirGiSpatial);

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, restir_gi_resolve_pipeline);
            device.cmd_dispatch(cb, gx, gy, 1);
            barrier(compute, compute, vk::AccessFlags::SHADER_WRITE, shader_rw);
            timer.stamp(device, cb, frame_index, StageTag::RestirGiResolve);
        }

        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipelines.accumulate);
        device.cmd_dispatch(cb, extent.x.div_ceil(8).max(1), extent.y.div_ceil(8).max(1), 1);
        timer.stamp(device, cb, frame_index, StageTag::Accumulate);
    }

    /// HW ray-query pipelines exist (device + shader support).
    pub fn has_hw_pipelines(&self) -> bool {
        self.pipelines.hw.is_some()
    }

    pub fn has_hw_mega(&self) -> bool {
        self.pipelines.mega_hw.is_some()
    }

    /// Reuse this frame's scene set and the scene-lifetime TLAS. No queues,
    /// push constants, or set-2 reservoirs participate in this dispatch.
    pub unsafe fn bind_hw_mega(
        &self,
        device: &Device,
        cb: vk::CommandBuffer,
        scene_set: vk::DescriptorSet,
    ) -> bool {
        let Some(pipeline) = self.pipelines.mega_hw else {
            return false;
        };
        device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        device.cmd_bind_descriptor_sets(
            cb,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[scene_set, self.set1],
            &[],
        );
        true
    }

    pub unsafe fn destroy(&mut self, device: &Device) {
        self.pipelines.destroy(device);
        device.destroy_pipeline_layout(self.pipeline_layout, None);
        device.destroy_descriptor_pool(self.pool, None);
        device.destroy_descriptor_set_layout(self.set1_layout, None);
        device.destroy_descriptor_set_layout(self.set2_layout, None);
        self.buffers.destroy(device);
        self.restir.destroy(device);
        self.lut_e_ggx.destroy(device);
        self.lut_dielec.destroy(device);
        device.destroy_sampler(self.lut_sampler, None);
    }
}

/// &[u32] -> &[u8] for push constants (avoids a bytemuck dependency).
fn bytemuck_bytes(words: &[u32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_hardware_reload_preserves_descriptor_layouts() -> Result<()> {
        let mut shaders = embedded_shader_set();
        let scene = reflect_descriptor_bindings(
            super::super::PATH_TRACER_SPV,
            vk::ShaderStageFlags::COMPUTE,
        )?;
        let hardware = reflect_wavefront(&shaders, true, &scene)?;
        let software = reflect_wavefront(&shaders, false, &scene)?;
        assert!(hardware.iter().any(|b| b.set == 1 && b.binding == 19));
        assert!(!software.iter().any(|b| b.set == 1 && b.binding == 19));

        shaders.mega_hw = None;
        assert_eq!(reflect_wavefront(&shaders, true, &scene)?, hardware);
        shaders.intersect_hw = None;
        assert_eq!(reflect_wavefront(&shaders, true, &scene)?, hardware);

        // A software module in the hardware slot is missing the TLAS.
        shaders.mega_hw = Some(super::super::PATH_TRACER_SPV.to_vec());
        assert!(reflect_wavefront(&shaders, true, &scene).is_err());
        assert_eq!(reflect_wavefront(&shaders, false, &scene)?, software);
        Ok(())
    }
}
