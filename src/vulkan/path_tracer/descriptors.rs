use anyhow::Result;
use ash::{Device, vk};
use log::info;

use crate::types::{CameraBufferObject, DebugTrace};
use crate::vulkan::core::buffer::Buffer;
use crate::vulkan::core::descriptors::{
    allocate_descriptor_sets, buffer_info, buffer_write, create_descriptor_pool,
    create_descriptor_set_layout, image_info, image_write,
};
use crate::vulkan::core::image::Image;
use crate::vulkan::core::reflect::{ReflectedBinding, layout_bindings_for_set, pool_sizes};

const TEXTURES_BINDING: u32 = 6;

pub(super) unsafe fn create_layout(
    device: &Device,
    reflected: &[ReflectedBinding],
    texture_count: usize,
) -> Result<vk::DescriptorSetLayout> {
    let bindings =
        layout_bindings_for_set(reflected, 0, &[(TEXTURES_BINDING, texture_count as u32)])?;
    create_descriptor_set_layout(device, &bindings)
}

pub(super) unsafe fn create_pool(
    device: &Device,
    reflected: &[ReflectedBinding],
    set_count: usize,
    texture_count: usize,
) -> Result<vk::DescriptorPool> {
    let bindings =
        layout_bindings_for_set(reflected, 0, &[(TEXTURES_BINDING, texture_count as u32)])?;
    let sizes = pool_sizes(&bindings, set_count as u32);
    create_descriptor_pool(
        device,
        &sizes,
        set_count as u32,
        vk::DescriptorPoolCreateFlags::empty(),
    )
}

pub(super) struct SceneBindings<'a> {
    pub framebuffer_images: &'a [Image],
    pub uniform_buffers: &'a [Buffer],
    pub ssbo: &'a Buffer,
    pub scene_sizes: &'a [u64; 8],
    pub accumulator_view: vk::ImageView,
    pub textures: &'a [Image],
    pub texture_sampler: vk::Sampler,
    pub skybox_view: vk::ImageView,
    pub skybox_sampler: vk::Sampler,
    /// Per-pixel debug probe record (binding 13), one per frame in flight.
    /// Must be per-frame, not shared: with several frames submitted at once a
    /// single record would interleave a completing frame's late kernels with
    /// the next frame's raygen clear, so the host would read a torn trace.
    pub debug_buffers: &'a [Buffer],
}

pub(super) unsafe fn create_sets(
    device: &Device,
    layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    bindings: &SceneBindings,
) -> Result<Vec<vk::DescriptorSet>> {
    let sets = allocate_descriptor_sets(device, pool, layout, bindings.framebuffer_images.len())?;
    info!("Allocated Descriptor sets len {}", sets.len());

    // ssbo order matches bindings 1 2 3 8 9 10 11 12
    let mut ssbo_infos = [vk::DescriptorBufferInfo::default(); 8];
    let mut offset = 0;
    for (info, &size) in ssbo_infos.iter_mut().zip(bindings.scene_sizes) {
        *info = buffer_info(bindings.ssbo.buffer, offset, size.max(4));
        offset += size;
    }
    let [bvh, materials, triangles, lights, emissive, cdf, env_cdf, light_tree] =
        ssbo_infos.map(|i| [i]);

    let accumulator = [image_info(
        vk::Sampler::null(),
        bindings.accumulator_view,
        vk::ImageLayout::GENERAL,
    )];
    let texture_infos: Vec<_> = bindings
        .textures
        .iter()
        .map(|tex| {
            image_info(
                bindings.texture_sampler,
                tex.view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )
        })
        .collect();
    let skybox = [image_info(
        bindings.skybox_sampler,
        bindings.skybox_view,
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
    )];

    for (((set, framebuffer), uniform_buffer), debug_buffer) in sets
        .iter()
        .zip(bindings.framebuffer_images)
        .zip(bindings.uniform_buffers)
        .zip(bindings.debug_buffers)
    {
        let target = [image_info(
            vk::Sampler::null(),
            framebuffer.view,
            vk::ImageLayout::GENERAL,
        )];
        let uniform = [buffer_info(
            uniform_buffer.buffer,
            0,
            std::mem::size_of::<CameraBufferObject>() as u64,
        )];
        let debug = [buffer_info(
            debug_buffer.buffer,
            0,
            std::mem::size_of::<DebugTrace>() as u64,
        )];

        let writes = [
            buffer_write(*set, 0, vk::DescriptorType::UNIFORM_BUFFER, &uniform),
            buffer_write(*set, 1, vk::DescriptorType::STORAGE_BUFFER, &bvh),
            buffer_write(*set, 2, vk::DescriptorType::STORAGE_BUFFER, &materials),
            buffer_write(*set, 3, vk::DescriptorType::STORAGE_BUFFER, &triangles),
            image_write(*set, 4, vk::DescriptorType::STORAGE_IMAGE, &accumulator),
            image_write(*set, 5, vk::DescriptorType::STORAGE_IMAGE, &target),
            image_write(
                *set,
                6,
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                &texture_infos,
            ),
            image_write(*set, 7, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, &skybox),
            buffer_write(*set, 8, vk::DescriptorType::STORAGE_BUFFER, &lights),
            buffer_write(*set, 9, vk::DescriptorType::STORAGE_BUFFER, &emissive),
            buffer_write(*set, 10, vk::DescriptorType::STORAGE_BUFFER, &cdf),
            buffer_write(*set, 11, vk::DescriptorType::STORAGE_BUFFER, &env_cdf),
            buffer_write(*set, 12, vk::DescriptorType::STORAGE_BUFFER, &light_tree),
            buffer_write(*set, 13, vk::DescriptorType::STORAGE_BUFFER, &debug),
        ];

        device.update_descriptor_sets(&writes, &[] as &[vk::CopyDescriptorSet]);
    }

    Ok(sets)
}

pub(super) unsafe fn update_target_bindings(
    device: &Device,
    sets: &[vk::DescriptorSet],
    framebuffer_images: &[Image],
    accumulator_view: vk::ImageView,
) {
    let accumulator = [image_info(
        vk::Sampler::null(),
        accumulator_view,
        vk::ImageLayout::GENERAL,
    )];
    for (set, framebuffer) in sets.iter().zip(framebuffer_images) {
        let target = [image_info(
            vk::Sampler::null(),
            framebuffer.view,
            vk::ImageLayout::GENERAL,
        )];
        let writes = [
            image_write(*set, 4, vk::DescriptorType::STORAGE_IMAGE, &accumulator),
            image_write(*set, 5, vk::DescriptorType::STORAGE_IMAGE, &target),
        ];
        device.update_descriptor_sets(&writes, &[] as &[vk::CopyDescriptorSet]);
    }
}
