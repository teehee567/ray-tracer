use std::{ffi::c_void, mem, ptr};

use anyhow::{Result, anyhow};
use ash::{Device, vk};

use super::context::VulkanContext;

#[derive(Clone, Debug)]
pub struct Buffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: vk::DeviceSize,
    /// Persistent mapping for HOST_VISIBLE buffers (null otherwise); avoids
    /// map/unmap on every write.
    mapped: *mut c_void,
}

// SAFETY: `mapped` points into HOST_VISIBLE|HOST_COHERENT memory owned by this
// buffer; writes are externally synchronized (a slot's buffer is only written
// once its frame fence has signaled).
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Default for Buffer {
    fn default() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size: 0,
            mapped: ptr::null_mut(),
        }
    }
}

pub struct BufferOpts {
    pub usage: vk::BufferUsageFlags,
    pub properties: vk::MemoryPropertyFlags,
}

impl Default for BufferOpts {
    fn default() -> Self {
        Self {
            usage: vk::BufferUsageFlags::VERTEX_BUFFER,
            properties: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
        }
    }
}

impl Buffer {
    pub unsafe fn new(
        ctx: &VulkanContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // Keep partially allocated buffers safe to destroy if a large
        // acceleration structure runs out of device memory.
        let mut buffer = Self {
            buffer: ctx.device.create_buffer(&info, None)?,
            size,
            ..Self::default()
        };
        let requirements = ctx.device.get_buffer_memory_requirements(buffer.buffer);
        let memory_type = get_memory_type_index(ctx, properties, requirements)
            .inspect_err(|_| buffer.destroy(&ctx.device))?;
        let mut memory_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type);

        // device-address usage needs the matching allocation flag
        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            memory_info = memory_info.push_next(&mut flags_info);
        }

        buffer.memory = ctx
            .device
            .allocate_memory(&memory_info, None)
            .inspect_err(|_| buffer.destroy(&ctx.device))?;
        ctx.device
            .bind_buffer_memory(buffer.buffer, buffer.memory, 0)
            .inspect_err(|_| buffer.destroy(&ctx.device))?;
        if properties.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            buffer.mapped = ctx
                .device
                .map_memory(
                    buffer.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                )
                .inspect_err(|_| buffer.destroy(&ctx.device))?;
        }
        Ok(buffer)
    }

    pub unsafe fn from_slice<T: Copy>(
        ctx: &VulkanContext,
        slice: &[T],
        opts: BufferOpts,
    ) -> Result<Self> {
        let size = mem::size_of_val(slice) as u64;
        let buffer = Self::new(ctx, size as u64, opts.usage, opts.properties)?;
        buffer.write(&ctx.device, slice)?;

        Ok(buffer)
    }

    pub unsafe fn new_host(
        ctx: &VulkanContext,
        size: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::new(
            ctx,
            size,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }

    pub unsafe fn write_with<F>(&self, device: &Device, size: vk::DeviceSize, f: F) -> Result<()>
    where
        F: FnOnce(*mut c_void),
    {
        if !self.mapped.is_null() {
            f(self.mapped);
            return Ok(());
        }
        let mapped = device.map_memory(self.memory, 0, size, vk::MemoryMapFlags::empty())?;
        f(mapped);
        device.unmap_memory(self.memory);
        Ok(())
    }

    /// host visible
    pub unsafe fn write<T: Copy>(&self, device: &Device, data: &[T]) -> Result<()> {
        let size = mem::size_of_val(data) as vk::DeviceSize;
        self.write_with(device, size, |mapped| {
            ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast(), data.len());
        })
    }

    /// Requires SHADER_DEVICE_ADDRESS usage (Vulkan 1.2 bufferDeviceAddress).
    pub unsafe fn device_address(&self, device: &Device) -> vk::DeviceAddress {
        let info = vk::BufferDeviceAddressInfo::default().buffer(self.buffer);
        device.get_buffer_device_address(&info)
    }

    /// host visible: borrow the first `len` bytes of the persistent mapping
    pub unsafe fn read_bytes(&self, len: usize) -> Result<&[u8]> {
        if self.mapped.is_null() {
            return Err(anyhow!("buffer is not host mapped"));
        }
        if len as u64 > self.size {
            return Err(anyhow!("read past end of buffer"));
        }
        Ok(std::slice::from_raw_parts(self.mapped.cast::<u8>(), len))
    }

    /// recreats buffer if lower than needed
    pub unsafe fn ensure_capacity(
        &mut self,
        ctx: &VulkanContext,
        needed: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
    ) -> Result<()> {
        if self.buffer != vk::Buffer::null() && self.size >= needed {
            return Ok(());
        }
        self.destroy(&ctx.device);
        *self = Self::new_host(ctx, needed.max(1), usage)?;
        Ok(())
    }

    pub unsafe fn destroy(&mut self, device: &Device) {
        if self.buffer != vk::Buffer::null() {
            device.destroy_buffer(self.buffer, None);
            self.buffer = vk::Buffer::null();
        }
        if self.memory != vk::DeviceMemory::null() {
            if !self.mapped.is_null() {
                device.unmap_memory(self.memory);
                self.mapped = ptr::null_mut();
            }
            device.free_memory(self.memory, None);
            self.memory = vk::DeviceMemory::null();
        }
        self.size = 0;
    }
}

pub unsafe fn get_memory_type_index(
    ctx: &VulkanContext,
    properties: vk::MemoryPropertyFlags,
    requirements: vk::MemoryRequirements,
) -> Result<u32> {
    let memory = ctx
        .instance
        .get_physical_device_memory_properties(ctx.physical_device);
    (0..memory.memory_type_count)
        .find(|i| {
            let suitable = (requirements.memory_type_bits & (1 << i)) != 0;
            let memory_type = memory.memory_types[*i as usize];
            suitable && memory_type.property_flags.contains(properties)
        })
        .ok_or_else(|| anyhow!("Failed to find suitable memory type."))
}
