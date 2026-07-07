use anyhow::{Result, anyhow, bail};
use spirq::prelude::*;
use vulkanalia::prelude::v1_0::*;

use crate::vulkan::core::descriptors::{binding as make_binding, pool_size};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectedBinding {
    pub set: u32,
    pub binding: u32,
    pub descriptor_type: vk::DescriptorType,
    pub count: u32,
    pub is_runtime_array: bool,
    pub stages: vk::ShaderStageFlags,
}

pub fn reflect_descriptor_bindings(
    spv: &[u8],
    stages: vk::ShaderStageFlags,
) -> Result<Vec<ReflectedBinding>> {
    let entry_points = ReflectConfig::new()
        .spv(spv)
        // include unused resources in the reflected interface
        .ref_all_rscs(true)
        .reflect()
        .map_err(|e| anyhow!("SPIR-V reflection failed: {e}"))?;

    let mut out: Vec<ReflectedBinding> = Vec::new();
    for ep in &entry_points {
        for var in &ep.vars {
            let Variable::Descriptor {
                desc_bind,
                desc_ty,
                nbind,
                ..
            } = var
            else {
                continue;
            };

            let reflected = ReflectedBinding {
                set: desc_bind.set(),
                binding: desc_bind.bind(),
                descriptor_type: map_descriptor_type(desc_ty)?,
                // zero bindings marks a runtime array
                count: *nbind,
                is_runtime_array: *nbind == 0,
                stages,
            };

            // merge bindings shared by entry points
            match out
                .iter_mut()
                .find(|b| b.set == reflected.set && b.binding == reflected.binding)
            {
                Some(existing) => existing.stages |= stages,
                None => out.push(reflected),
            }
        }
    }

    out.sort_by_key(|b| (b.set, b.binding));
    Ok(out)
}

/// Merge per-kernel reflections into one interface (union over kernels,
/// stages OR'd). Fails if two kernels disagree on a binding's type/count —
/// that would make a shared pipeline layout impossible.
pub fn merge_reflected(kernels: &[Vec<ReflectedBinding>]) -> Result<Vec<ReflectedBinding>> {
    let mut out: Vec<ReflectedBinding> = Vec::new();
    for reflected in kernels {
        for b in reflected {
            match out
                .iter_mut()
                .find(|e| e.set == b.set && e.binding == b.binding)
            {
                Some(existing) => {
                    if existing.descriptor_type != b.descriptor_type
                        || existing.count != b.count
                        || existing.is_runtime_array != b.is_runtime_array
                    {
                        bail!(
                            "kernels disagree at set {} binding {}: {:?} vs {:?}",
                            b.set,
                            b.binding,
                            existing,
                            b
                        );
                    }
                    existing.stages |= b.stages;
                }
                None => out.push(b.clone()),
            }
        }
    }
    out.sort_by_key(|b| (b.set, b.binding));
    Ok(out)
}

pub fn layout_bindings_for_set(
    reflected: &[ReflectedBinding],
    set: u32,
    runtime_counts: &[(u32, u32)],
) -> Result<Vec<vk::DescriptorSetLayoutBinding>> {
    reflected
        .iter()
        .filter(|b| b.set == set)
        .map(|b| {
            let count = if b.is_runtime_array {
                runtime_counts
                    .iter()
                    .find(|(bind, _)| *bind == b.binding)
                    .map(|(_, count)| *count)
                    .ok_or_else(|| {
                        anyhow!(
                            "runtime-sized array at set {} binding {} needs an injected count",
                            b.set,
                            b.binding
                        )
                    })?
            } else {
                b.count
            };
            Ok(make_binding(b.binding, b.descriptor_type, count, b.stages))
        })
        .collect()
}

pub fn pool_sizes(
    bindings: &[vk::DescriptorSetLayoutBinding],
    set_count: u32,
) -> Vec<vk::DescriptorPoolSize> {
    let mut totals: Vec<(vk::DescriptorType, u32)> = Vec::new();
    for b in bindings {
        match totals.iter_mut().find(|(ty, _)| *ty == b.descriptor_type) {
            Some((_, count)) => *count += b.descriptor_count,
            None => totals.push((b.descriptor_type, b.descriptor_count)),
        }
    }
    totals
        .into_iter()
        .map(|(ty, count)| pool_size(ty, count * set_count))
        .collect()
}

fn map_descriptor_type(ty: &DescriptorType) -> Result<vk::DescriptorType> {
    Ok(match ty {
        DescriptorType::Sampler() => vk::DescriptorType::SAMPLER,
        DescriptorType::CombinedImageSampler() => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        DescriptorType::SampledImage() => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorType::StorageImage(_) => vk::DescriptorType::STORAGE_IMAGE,
        DescriptorType::UniformTexelBuffer() => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        DescriptorType::StorageTexelBuffer(_) => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        DescriptorType::UniformBuffer() => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorType::StorageBuffer(_) => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorType::InputAttachment(_) => vk::DescriptorType::INPUT_ATTACHMENT,
        DescriptorType::AccelStruct() => {
            bail!("Implement hardware ray tracing structures")
        }
    })
}
