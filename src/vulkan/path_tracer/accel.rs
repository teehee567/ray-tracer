//! Acceleration structures for the hardware ray-query path: one BLAS over the
//! scene's flat triangle list plus a TLAS with a single identity instance, so
//! `CommittedPrimitiveIndex()` equals the scene-buffer triangle index by
//! construction. Built once per scene (PathTracer lifetime); only created when
//! `VulkanContext::ray_query_supported`.

use anyhow::Result;
use ash::vk;

use crate::scene::Scene;
use crate::vulkan::core::buffer::Buffer;
use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::context::VulkanContext;

/// Conservative scratch-address alignment (>= any reported
/// minAccelerationStructureScratchOffsetAlignment).
const SCRATCH_ALIGN: u64 = 256;

/// VkAccelerationStructureInstanceKHR with the exact C byte layout, kept as an
/// explicit spec-layout struct so the bytes memcpy'd into the TLAS build input
/// are locally auditable. ash's `vk::AccelerationStructureInstanceKHR` (with
/// `Packed24_8`) is layout-correct and would be a valid drop-in.
#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceData {
    /// row-major 3x4
    transform: [[f32; 4]; 3],
    /// instanceCustomIndex:24 | mask:8
    custom_index_mask: u32,
    /// instanceShaderBindingTableRecordOffset:24 | flags:8
    sbt_offset_flags: u32,
    acceleration_structure_reference: u64,
}

const _: () = assert!(std::mem::size_of::<InstanceData>() == 64);

pub struct AccelStructures {
    pub tlas: vk::AccelerationStructureKHR,
    blas: vk::AccelerationStructureKHR,
    tlas_buffer: Buffer,
    blas_buffer: Buffer,
}

impl AccelStructures {
    pub unsafe fn build(ctx: &VulkanContext, scene: &Scene) -> Result<Option<Self>> {
        let triangles = &scene.components.triangles;
        if triangles.is_empty() {
            return Ok(None);
        }
        let device = &ctx.device;
        let accel_ext = ctx
            .accel_ext
            .as_ref()
            .expect("AccelStructures::build requires ray query support");
        let tri_count = triangles.len() as u32;

        // tightly packed positions, 3 consecutive vertices per primitive
        let mut positions = Vec::with_capacity(triangles.len() * 9);
        for tri in triangles {
            for v in &tri.vertices {
                positions.extend_from_slice(&[v.0.x, v.0.y, v.0.z]);
            }
        }
        let vertex_buffer = Buffer::from_slice(
            ctx,
            &positions,
            crate::vulkan::core::buffer::BufferOpts {
                usage: vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ..Default::default()
            },
        )?;

        // --- BLAS geometry -------------------------------------------------
        // NOT flagged OPAQUE: the occlusion query loop must see candidates to
        // reproduce the spec_trans shadow passthrough (bvh.slang semantics).
        let blas_triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(vk::DeviceOrHostAddressConstKHR {
                device_address: vertex_buffer.device_address(device),
            })
            .vertex_stride(12)
            .max_vertex(tri_count * 3 - 1)
            .index_type(vk::IndexType::NONE_KHR);
        let blas_geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                triangles: blas_triangles,
            })
            .flags(vk::GeometryFlagsKHR::empty());
        let blas_geometries = [blas_geometry];

        let mut blas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&blas_geometries);

        let mut blas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        accel_ext.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &blas_info,
            &[tri_count],
            &mut blas_sizes,
        );

        let blas_buffer = Buffer::new(
            ctx,
            blas_sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let blas = accel_ext.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(blas_buffer.buffer)
                .size(blas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL),
            None,
        )?;

        let blas_scratch = Buffer::new(
            ctx,
            blas_sizes.build_scratch_size + SCRATCH_ALIGN,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        blas_info.dst_acceleration_structure = blas;
        blas_info.scratch_data = vk::DeviceOrHostAddressKHR {
            device_address: align_up(blas_scratch.device_address(device), SCRATCH_ALIGN),
        };

        // --- TLAS: one identity instance ------------------------------------
        let blas_address = accel_ext.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(blas),
        );
        let instance = InstanceData {
            transform: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            custom_index_mask: 0xff << 24,
            sbt_offset_flags: vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw()
                << 24,
            acceleration_structure_reference: blas_address,
        };
        let instance_buffer = Buffer::from_slice(
            ctx,
            std::slice::from_ref(&instance),
            crate::vulkan::core::buffer::BufferOpts {
                usage: vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ..Default::default()
            },
        )?;

        let tlas_instances = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR {
                device_address: instance_buffer.device_address(device),
            });
        let tlas_geometry = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR {
                instances: tlas_instances,
            });
        let tlas_geometries = [tlas_geometry];

        let mut tlas_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&tlas_geometries);

        let mut tlas_sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        accel_ext.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &tlas_info,
            &[1],
            &mut tlas_sizes,
        );

        let tlas_buffer = Buffer::new(
            ctx,
            tlas_sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let tlas = accel_ext.create_acceleration_structure(
            &vk::AccelerationStructureCreateInfoKHR::default()
                .buffer(tlas_buffer.buffer)
                .size(tlas_sizes.acceleration_structure_size)
                .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL),
            None,
        )?;

        let tlas_scratch = Buffer::new(
            ctx,
            tlas_sizes.build_scratch_size + SCRATCH_ALIGN,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        tlas_info.dst_acceleration_structure = tlas;
        tlas_info.scratch_data = vk::DeviceOrHostAddressKHR {
            device_address: align_up(tlas_scratch.device_address(device), SCRATCH_ALIGN),
        };

        // --- build both in one submission -----------------------------------
        let blas_range =
            vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(tri_count);
        let tlas_range = vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(1);

        with_single_time(device, ctx.command_pool, ctx.compute_queue, |cb| {
            accel_ext.cmd_build_acceleration_structures(cb, &[blas_info], &[&[blas_range]]);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR)
                .dst_access_mask(vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR);
            device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[] as &[vk::BufferMemoryBarrier],
                &[] as &[vk::ImageMemoryBarrier],
            );
            accel_ext.cmd_build_acceleration_structures(cb, &[tlas_info], &[&[tlas_range]]);
            Ok(())
        })?;

        // with_single_time waits for idle, so the transient inputs can go
        for mut buffer in [vertex_buffer, instance_buffer, blas_scratch, tlas_scratch] {
            buffer.destroy(device);
        }

        log::info!(
            "built BLAS ({} tris, {} B) + TLAS ({} B)",
            tri_count,
            blas_sizes.acceleration_structure_size,
            tlas_sizes.acceleration_structure_size,
        );

        Ok(Some(Self {
            tlas,
            blas,
            tlas_buffer,
            blas_buffer,
        }))
    }

    pub unsafe fn destroy(&mut self, ctx: &VulkanContext) {
        let accel_ext = ctx
            .accel_ext
            .as_ref()
            .expect("AccelStructures exist only with ray query support");
        accel_ext.destroy_acceleration_structure(self.tlas, None);
        accel_ext.destroy_acceleration_structure(self.blas, None);
        self.tlas_buffer.destroy(&ctx.device);
        self.blas_buffer.destroy(&ctx.device);
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}
