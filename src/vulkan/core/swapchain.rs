use ash::{Device, vk};
use log::info;
use winit::window::Window;

use anyhow::{Result, anyhow};

use super::context::{SuitabilityError, SwapchainSupport, VulkanContext};

#[derive(Clone, Debug)]
pub struct Swapchain {
    pub swapchain: vk::SwapchainKHR,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub images: Vec<vk::Image>,
    pub image_layouts: Vec<vk::ImageLayout>,
    pub image_views: Vec<vk::ImageView>,
    pub framebuffers: Vec<vk::Framebuffer>,
    pub render_pass: vk::RenderPass,
    /// Variant with `loadOp = CLEAR` / `initialLayout = UNDEFINED`, used when
    /// nothing was blitted into the swapchain image beforehand (heatmap mode).
    /// Compatible with the same framebuffers (load ops don't affect
    /// render-pass compatibility).
    pub render_pass_clear: vk::RenderPass,
    required_usage: vk::ImageUsageFlags,
}

impl Swapchain {
    pub unsafe fn new(ctx: &VulkanContext, window: &Window) -> Result<Self> {
        let support = SwapchainSupport::get(&ctx.surface_loader, ctx.surface, ctx.physical_device)?;

        let required_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if !support
            .capabilities
            .supported_usage_flags
            .contains(required_usage)
        {
            return Err(anyhow!(SuitabilityError(
                "Current GPU's swapchain images do not support required storage/transfer usage",
            )));
        }

        let format = get_surface_format(&support.formats).format;
        let render_pass = create_render_pass(&ctx.device, format, false)?;
        let render_pass_clear = create_render_pass(&ctx.device, format, true)?;

        let mut swapchain = Self {
            swapchain: vk::SwapchainKHR::null(),
            format,
            extent: vk::Extent2D::default(),
            images: Vec::new(),
            image_layouts: Vec::new(),
            image_views: Vec::new(),
            framebuffers: Vec::new(),
            render_pass,
            render_pass_clear,
            required_usage,
        };
        let size = window.inner_size();
        swapchain.rebuild(ctx, size.width, size.height)?;
        Ok(swapchain)
    }

    /// rebuild swapchain size stuff
    pub unsafe fn recreate(&mut self, ctx: &VulkanContext, width: u32, height: u32) -> Result<()> {
        ctx.device.device_wait_idle()?;
        self.destroy_size_dependent(ctx);
        self.rebuild(ctx, width, height)
    }

    unsafe fn rebuild(&mut self, ctx: &VulkanContext, width: u32, height: u32) -> Result<()> {
        let device = &ctx.device;
        let support = SwapchainSupport::get(&ctx.surface_loader, ctx.surface, ctx.physical_device)?;

        let surface_format = get_surface_format(&support.formats);
        let present_mode = get_present_mode(&support.present_modes);
        info!(
            "Swapchain present modes: supported {:?}, chosen {:?}",
            support.present_modes, present_mode
        );
        info!(
            "Swapchain surface format: {:?} / {:?}",
            surface_format.format, surface_format.color_space
        );
        let extent = pick_extent(&support.capabilities, width, height);
        let format = self.format;

        let mut image_count = support.capabilities.min_image_count + 1;
        if support.capabilities.max_image_count != 0
            && image_count > support.capabilities.max_image_count
        {
            image_count = support.capabilities.max_image_count;
        }
        info!(
            "Swapchain image count: {} (min {}, max {})",
            image_count,
            support.capabilities.min_image_count,
            support.capabilities.max_image_count
        );

        let indices = ctx.queue_indices;
        let mut queue_family_indices = vec![];
        let image_sharing_mode = if indices.graphics != indices.present
            && indices.graphics != indices.compute
            && indices.present != indices.compute
        {
            queue_family_indices.push(indices.graphics);
            queue_family_indices.push(indices.present);
            queue_family_indices.push(indices.compute);
            info!("Queues are split");
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        };

        let swapchain_info = vk::SwapchainCreateInfoKHR::default()
            .surface(ctx.surface)
            .min_image_count(image_count)
            .image_format(format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(self.required_usage)
            .image_sharing_mode(image_sharing_mode)
            .queue_family_indices(&queue_family_indices)
            .pre_transform(support.capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(vk::SwapchainKHR::null());

        let swapchain = ctx
            .swapchain_loader
            .create_swapchain(&swapchain_info, None)?;
        info!("Created Swapchain: {:?}", swapchain);

        let images = ctx.swapchain_loader.get_swapchain_images(swapchain)?;
        info!("Created {} Swapchain Images: {:?}", images.len(), images);
        let image_layouts = vec![vk::ImageLayout::UNDEFINED; images.len()];

        let image_views = images
            .iter()
            .map(|i| {
                let subresource_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1);

                let info = vk::ImageViewCreateInfo::default()
                    .image(*i)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(subresource_range);

                device.create_image_view(&info, None)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut framebuffers = Vec::with_capacity(image_views.len());
        for &view in &image_views {
            let attachments = [view];
            let info = vk::FramebufferCreateInfo::default()
                .render_pass(self.render_pass)
                .attachments(&attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);

            framebuffers.push(device.create_framebuffer(&info, None)?);
        }

        self.swapchain = swapchain;
        self.extent = extent;
        self.images = images;
        self.image_layouts = image_layouts;
        self.image_views = image_views;
        self.framebuffers = framebuffers;
        Ok(())
    }

    /// drop swapchain size stuff
    unsafe fn destroy_size_dependent(&mut self, ctx: &VulkanContext) {
        let device = &ctx.device;
        for &framebuffer in &self.framebuffers {
            device.destroy_framebuffer(framebuffer, None);
        }
        self.framebuffers.clear();
        for &view in &self.image_views {
            device.destroy_image_view(view, None);
        }
        self.image_views.clear();
        ctx.swapchain_loader.destroy_swapchain(self.swapchain, None);
        self.image_layouts.clear();
    }

    pub unsafe fn destroy(&mut self, ctx: &VulkanContext) {
        let device = &ctx.device;
        self.destroy_size_dependent(ctx);
        device.destroy_render_pass(self.render_pass, None);
        device.destroy_render_pass(self.render_pass_clear, None);
    }
}

fn get_surface_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    formats
        .iter()
        .cloned()
        .find(|f| {
            f.format == vk::Format::B8G8R8A8_UNORM
                && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
        })
        .unwrap_or_else(|| formats[0])
}

// chose present mode
const PRESENT_MODE_PREFERENCE: &[vk::PresentModeKHR] =
    &[vk::PresentModeKHR::IMMEDIATE, vk::PresentModeKHR::MAILBOX];

fn get_present_mode(present_modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    PRESENT_MODE_PREFERENCE
        .iter()
        .cloned()
        .find(|m| present_modes.contains(m))
        .unwrap_or(vk::PresentModeKHR::FIFO)
}

#[rustfmt::skip]
fn pick_extent(capabilities: &vk::SurfaceCapabilitiesKHR, width: u32, height: u32) -> vk::Extent2D {
    if capabilities.current_extent.width != u32::MAX {
        capabilities.current_extent
    } else {
        vk::Extent2D::default()
            .width(width.clamp(
                capabilities.min_image_extent.width,
                capabilities.max_image_extent.width,
            ))
            .height(height.clamp(
                capabilities.min_image_extent.height,
                capabilities.max_image_extent.height,
            ))
    }
}

unsafe fn create_render_pass(device: &Device, format: vk::Format, clear: bool) -> Result<vk::RenderPass> {
    // attachments

    let (load_op, initial_layout) = if clear {
        // the pass itself clears and transitions from UNDEFINED, so no
        // pre-pass barrier or transfer clear is needed
        (vk::AttachmentLoadOp::CLEAR, vk::ImageLayout::UNDEFINED)
    } else {
        (
            vk::AttachmentLoadOp::LOAD,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        )
    };

    let color_attachment = vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(load_op)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(initial_layout)
        .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);

    // subpasses

    let color_attachment_ref = vk::AttachmentReference::default()
        .attachment(0)
        .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);

    let color_attachments = &[color_attachment_ref];
    let subpass = vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .color_attachments(color_attachments);

    // dependencies

    let dependency = vk::SubpassDependency::default()
        .src_subpass(vk::SUBPASS_EXTERNAL)
        .dst_subpass(0)
        .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
        // load reads and writes
        .dst_access_mask(
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
        );

    // create

    let attachments = &[color_attachment];
    let subpasses = &[subpass];
    let dependencies = &[dependency];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(attachments)
        .subpasses(subpasses)
        .dependencies(dependencies);

    let render_pass = device.create_render_pass(&info, None)?;
    info!("Created a render_pass: {:?}", render_pass);

    Ok(render_pass)
}
