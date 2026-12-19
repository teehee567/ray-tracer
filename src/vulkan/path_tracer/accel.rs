//! Hardware ray queries use a full-scene instance for closest hits. Mixed
//! scenes also get a shadow instance containing only the blocking triangles.
//! This lets both queries run entirely on the traversal unit.

use anyhow::{Context, Result};
use ash::vk;

use crate::scene::Scene;
use crate::types::{Material, Triangle};
use crate::vulkan::core::buffer::{Buffer, BufferOpts};
use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::context::VulkanContext;

// Match trace_hw.slang. Both bits can select the same instance.
const CLOSEST_MASK: u8 = 1;
const SHADOW_MASK: u8 = 2;

#[derive(Debug, PartialEq)]
enum Shadows {
    All,
    None,
    // Index the original packed vertices. No duplicate position upload.
    Subset(Vec<[u32; 3]>),
}

fn shadows(triangles: &[Triangle], materials: &[Material]) -> Result<Shadows> {
    // The scene's material buffer is immutable until the next scene build.
    let blocks = |t: &Triangle| {
        materials
            .get(t.material_index.0 as usize)
            .map(|m| m.spec_trans.0 <= 0.5)
            .context("invalid material index in ray-query geometry")
    };
    let mut count = 0;
    for t in triangles {
        count += usize::from(blocks(t)?);
    }
    if count == 0 {
        return Ok(Shadows::None);
    }
    if count == triangles.len() {
        return Ok(Shadows::All);
    }
    let mut indices = Vec::with_capacity(count);
    for (i, t) in triangles.iter().enumerate() {
        if blocks(t)? {
            let v = 3 * i as u32;
            indices.push([v, v + 1, v + 2]);
        }
    }
    Ok(Shadows::Subset(indices))
}

type Storage = (vk::AccelerationStructureKHR, Buffer);

pub struct AccelStructures {
    pub tlas: vk::AccelerationStructureKHR,
    storage: Vec<Storage>,
}

// Keep all build inputs alive until the queue finishes. On failure also
// release any structures that have not been handed off to the path tracer.
struct BuildBatch<'a> {
    ctx: &'a VulkanContext,
    api: &'a ash::khr::acceleration_structure::Device,
    inputs: Vec<Buffer>,
    storage: Vec<Storage>,
    scratch_size: u64,
}

struct Build<'a> {
    info: vk::AccelerationStructureBuildGeometryInfoKHR<'a>,
    range: vk::AccelerationStructureBuildRangeInfoKHR,
}

impl BuildBatch<'_> {
    unsafe fn input<T: Copy>(&mut self, data: &[T]) -> Result<vk::DeviceOrHostAddressConstKHR> {
        let buffer = Buffer::from_slice(
            self.ctx,
            data,
            BufferOpts {
                usage: vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                ..Default::default()
            },
        )?;
        let device_address = buffer.device_address(&self.ctx.device);
        self.inputs.push(buffer);
        Ok(vk::DeviceOrHostAddressConstKHR { device_address })
    }

    unsafe fn allocate<'a>(
        &mut self,
        ty: vk::AccelerationStructureTypeKHR,
        geometry: &'a vk::AccelerationStructureGeometryKHR<'a>,
        count: u32,
    ) -> Result<Build<'a>> {
        let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(ty)
            .flags(vk::BuildAccelerationStructureFlagsKHR::PREFER_FAST_TRACE)
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(std::slice::from_ref(geometry));
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        self.api.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &[count],
            &mut sizes,
        );
        let mut buffer = Buffer::new(
            self.ctx,
            sizes.acceleration_structure_size,
            vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let create = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(buffer.buffer)
            .size(buffer.size)
            .ty(ty);
        let handle = self
            .api
            .create_acceleration_structure(&create, None)
            .inspect_err(|_| {
                buffer.destroy(&self.ctx.device);
            })?;
        self.storage.push((handle, buffer));
        self.scratch_size = self.scratch_size.max(sizes.build_scratch_size);
        info.dst_acceleration_structure = handle;
        Ok(Build {
            info,
            range: vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(count),
        })
    }

    unsafe fn instance(&self, build: &Build<'_>, mask: u8) -> vk::AccelerationStructureInstanceKHR {
        let address = self.api.get_acceleration_structure_device_address(
            &vk::AccelerationStructureDeviceAddressInfoKHR::default()
                .acceleration_structure(build.info.dst_acceleration_structure),
        );
        vk::AccelerationStructureInstanceKHR {
            transform: vk::TransformMatrixKHR {
                matrix: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            },
            instance_custom_index_and_mask: vk::Packed24_8::new(0, mask),
            instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                0,
                vk::GeometryInstanceFlagsKHR::TRIANGLE_FACING_CULL_DISABLE.as_raw() as u8,
            ),
            acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                device_handle: address,
            },
        }
    }

    unsafe fn submit(&mut self, builds: &mut [Build<'_>]) -> Result<()> {
        let ctx = self.ctx;
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        ctx.instance.get_physical_device_properties2(
            ctx.physical_device,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props),
        );
        let alignment = u64::from(props.min_acceleration_structure_scratch_offset_alignment);
        let scratch = Buffer::new(
            ctx,
            self.scratch_size + alignment,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let address = scratch
            .device_address(&ctx.device)
            .next_multiple_of(alignment);
        self.inputs.push(scratch);

        with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
            let stage = vk::PipelineStageFlags::ACCELERATION_STRUCTURE_BUILD_KHR;
            let read = vk::AccessFlags::ACCELERATION_STRUCTURE_READ_KHR;
            let write = vk::AccessFlags::ACCELERATION_STRUCTURE_WRITE_KHR;
            for build in builds {
                build.info.scratch_data = vk::DeviceOrHostAddressKHR {
                    device_address: address,
                };
                self.api
                    .cmd_build_acceleration_structures(cb, &[build.info], &[&[build.range]]);
                // Serialize scratch reuse and make BLAS writes visible to the
                // TLAS build and all structures visible to compute queries.
                ctx.device.cmd_pipeline_barrier(
                    cb,
                    stage,
                    stage | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(read | write)
                        .dst_access_mask(read | write)],
                    &[],
                    &[],
                );
            }
            Ok(())
        })
    }
}

impl Drop for BuildBatch<'_> {
    fn drop(&mut self) {
        unsafe {
            for buffer in &mut self.inputs {
                buffer.destroy(&self.ctx.device);
            }
            destroy_storage(self.ctx, &mut self.storage);
        }
    }
}

unsafe fn destroy_storage(ctx: &VulkanContext, storage: &mut Vec<Storage>) {
    let api = ctx.accel_ext.as_ref().unwrap();
    for (handle, mut buffer) in storage.drain(..).rev() {
        api.destroy_acceleration_structure(handle, None);
        buffer.destroy(&ctx.device);
    }
}

impl AccelStructures {
    pub unsafe fn build(ctx: &VulkanContext, scene: &Scene) -> Result<Option<Self>> {
        let triangles = &scene.components.triangles;
        if triangles.is_empty() {
            return Ok(None);
        }
        let count = u32::try_from(triangles.len())?;
        let vertex_count = count.checked_mul(3).context("too many triangle vertices")?;
        let shadows = shadows(triangles, &scene.components.materials)?;
        let mut batch = BuildBatch {
            ctx,
            api: ctx.accel_ext.as_ref().context("ray queries unavailable")?,
            inputs: Vec::new(),
            storage: Vec::new(),
            scratch_size: 0,
        };

        let positions: Vec<_> = triangles
            .iter()
            .map(|t| t.vertices.map(|v| v.0.to_array()))
            .collect();
        let vertices = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(vk::Format::R32G32B32_SFLOAT)
            .vertex_data(batch.input(&positions)?)
            .vertex_stride(12)
            .max_vertex(vertex_count - 1)
            .index_type(vk::IndexType::NONE_KHR);
        drop(positions);
        let geometry = |triangles| {
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles })
                .flags(vk::GeometryFlagsKHR::OPAQUE)
        };

        // Keep the full scene in buffer order so CommittedPrimitiveIndex()
        // directly indexes the scene even when traversing glass.
        let full = geometry(vertices);
        let blas = vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL;
        let mut builds = vec![batch.allocate(blas, &full, count)?];
        let mask = if shadows == Shadows::All {
            CLOSEST_MASK | SHADOW_MASK
        } else {
            CLOSEST_MASK
        };
        let mut instances = vec![batch.instance(&builds[0], mask)];
        let subset;
        if let Shadows::Subset(indices) = shadows {
            subset = geometry(
                vertices
                    .index_type(vk::IndexType::UINT32)
                    .index_data(batch.input(&indices)?),
            );
            let shadow = batch.allocate(blas, &subset, indices.len() as u32)?;
            instances.push(batch.instance(&shadow, SHADOW_MASK));
            builds.push(shadow);
        }

        let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .data(batch.input(&instances)?);
        let top = vk::AccelerationStructureGeometryKHR::default()
            .geometry_type(vk::GeometryTypeKHR::INSTANCES)
            .geometry(vk::AccelerationStructureGeometryDataKHR { instances: data });
        let tlas = batch.allocate(
            vk::AccelerationStructureTypeKHR::TOP_LEVEL,
            &top,
            instances.len() as u32,
        )?;
        let handle = tlas.info.dst_acceleration_structure;
        builds.push(tlas);
        batch.submit(&mut builds)?;
        log::info!(
            "built {} BLAS + TLAS for {} triangles ({} bytes)",
            instances.len(),
            count,
            batch.storage.iter().map(|(_, b)| b.size).sum::<u64>(),
        );

        Ok(Some(Self {
            tlas: handle,
            storage: std::mem::take(&mut batch.storage),
        }))
    }

    pub unsafe fn destroy(&mut self, ctx: &VulkanContext) {
        destroy_storage(ctx, &mut self.storage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opaque_and_glass_only_scenes_need_no_second_blas() {
        let mut materials = [Material::default(); 2];
        materials[0].spec_trans.0 = 0.5;
        materials[1].spec_trans.0 = 1.0;
        let tris = [Triangle::default(); 2];
        assert_eq!(shadows(&tris, &materials).unwrap(), Shadows::All);
        assert_eq!(shadows(&tris, &materials[1..]).unwrap(), Shadows::None);
        assert!(shadows(&tris, &[]).is_err());
    }

    #[test]
    fn shadow_indices_reference_only_blockers_in_scene_order() {
        let mut materials = [Material::default(); 2];
        materials[0].spec_trans.0 = 0.5;
        materials[1].spec_trans.0 = 0.5001;
        let mut tris = [Triangle::default(); 4];
        tris[0].material_index.0 = 1;
        tris[2].material_index.0 = 1;
        assert_eq!(
            shadows(&tris, &materials).unwrap(),
            Shadows::Subset(vec![[3, 4, 5], [9, 10, 11]])
        );
    }
}
