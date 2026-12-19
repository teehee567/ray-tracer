use ash::{Device, vk};
use log::info;

use anyhow::{Result, anyhow};

pub unsafe fn create_shader_module(device: &Device, bytecode: &[u8]) -> Result<vk::ShaderModule> {
    // No unwrap: runtime-compiled bytes from shader hot reload pass through here.
    let words = ash::util::read_spv(&mut std::io::Cursor::new(bytecode))
        .map_err(|err| anyhow!("invalid SPIR-V: {err:?}"))?;

    let info = vk::ShaderModuleCreateInfo::default().code(&words);

    Ok(device.create_shader_module(&info, None)?)
}

pub unsafe fn create_compute_pipeline(
    device: &Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
    shader_spv: &[u8],
) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
    let set_layouts = [descriptor_set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
    let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

    let pipeline = create_compute_pipeline_with_layout(device, pipeline_layout, shader_spv)?;

    Ok((pipeline_layout, pipeline))
}

/// Compute pipeline on a caller-owned pipeline layout (shared across the
/// wavefront kernels).
pub unsafe fn create_compute_pipeline_with_layout(
    device: &Device,
    pipeline_layout: vk::PipelineLayout,
    shader_spv: &[u8],
) -> Result<vk::Pipeline> {
    let shader = create_shader_module(device, shader_spv)?;

    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader)
        .name(c"main");

    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .layout(pipeline_layout)
        .stage(stage_info);

    let result = device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None);
    device.destroy_shader_module(shader, None);
    let pipeline = result.map_err(|(_, e)| anyhow!("compute pipeline creation failed: {e}"))?[0];
    info!("Created a Compute Pipeline: {:?}", pipeline);

    Ok(pipeline)
}

pub struct GraphicsPipelineConfig<'a> {
    pub shaders: &'a [vk::PipelineShaderStageCreateInfo<'a>],
    pub vertex_bindings: &'a [vk::VertexInputBindingDescription],
    pub vertex_attributes: &'a [vk::VertexInputAttributeDescription],
    pub blend_attachments: &'a [vk::PipelineColorBlendAttachmentState],
    pub dynamic_states: &'a [vk::DynamicState],
    pub layout: vk::PipelineLayout,
    pub render_pass: vk::RenderPass,
    pub subpass: u32,
    pub topology: vk::PrimitiveTopology,
    pub cull_mode: vk::CullModeFlags,
}

pub unsafe fn create_graphics_pipeline(
    device: &Device,
    config: GraphicsPipelineConfig,
) -> Result<vk::Pipeline> {
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(config.vertex_bindings)
        .vertex_attribute_descriptions(config.vertex_attributes);

    let input_assembly =
        vk::PipelineInputAssemblyStateCreateInfo::default().topology(config.topology);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterizer = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(config.cull_mode)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);

    let color_blend =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(config.blend_attachments);

    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(config.dynamic_states);

    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(config.shaders)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterizer)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic_state)
        .layout(config.layout)
        .render_pass(config.render_pass)
        .subpass(config.subpass);

    let pipeline = device
        .create_graphics_pipelines(vk::PipelineCache::null(), &[info], None)
        .map_err(|(_, e)| anyhow!("graphics pipeline creation failed: {e}"))?[0];

    Ok(pipeline)
}
