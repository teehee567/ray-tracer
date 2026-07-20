//! Per-kernel GPU timestamps for the wavefront dispatch graph. Every wavefront
//! dispatch is followed by a full barrier, so the delta between consecutive
//! bottom-of-pipe stamps is that dispatch's true duration (barrier bubble
//! included — which is exactly what we want to attribute).

use anyhow::Result;
use ash::{Device, vk};

use crate::vulkan::core::commands::with_single_time;
use crate::vulkan::core::context::VulkanContext;

/// begin stamp + lut_bake + raygen + 2 restir DI + 3 restir GI + 3 per bounce
/// (<=32) + accumulate
pub const MAX_QUERIES_PER_SLOT: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageTag {
    LutBake,
    Raygen,
    Intersect(u32),
    RestirTemporal,
    RestirSpatial,
    RestirGiTemporal,
    RestirGiSpatial,
    RestirGiResolve,
    Shade(u32),
    Shadow(u32),
    Accumulate,
}

/// Aggregated per-kernel times for one completed wavefront frame.
#[derive(Clone, Debug, Default)]
pub struct StageBreakdown {
    pub raygen_ms: f64,
    pub intersect_ms: f64,
    pub restir_ms: f64,
    pub restir_gi_ms: f64,
    pub shade_ms: f64,
    pub shadow_ms: f64,
    pub accumulate_ms: f64,
    pub other_ms: f64,
    pub total_ms: f64,
    /// `[intersect, shade, shadow]` per bounce, in ms.
    pub per_bounce: Vec<[f64; 3]>,
}

pub struct StageTimer {
    period: f32,
    query_pool: vk::QueryPool,
    /// Stamp tags per frame slot, in recording order; empty = nothing to read.
    tags: Vec<Vec<StageTag>>,
    last: Option<StageBreakdown>,
}

impl StageTimer {
    pub unsafe fn new(ctx: &VulkanContext, frame_count: usize) -> Result<Self> {
        let period = ctx
            .instance
            .get_physical_device_properties(ctx.physical_device)
            .limits
            .timestamp_period;
        let query_count = frame_count as u32 * MAX_QUERIES_PER_SLOT;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(query_count);
        let query_pool = ctx.device.create_query_pool(&info, None)?;

        // queries must be reset once before first use (same as GpuTimer)
        with_single_time(&ctx.device, ctx.command_pool, ctx.compute_queue, |cb| {
            ctx.device.cmd_reset_query_pool(cb, query_pool, 0, query_count);
            Ok(())
        })?;

        Ok(Self {
            period,
            query_pool,
            tags: vec![Vec::new(); frame_count],
            last: None,
        })
    }

    /// Reset this slot's query range inside the command buffer and write the
    /// starting timestamp. Call once per wavefront recording.
    pub unsafe fn begin_slot(
        &mut self,
        device: &Device,
        cb: vk::CommandBuffer,
        frame_index: usize,
    ) {
        let first = frame_index as u32 * MAX_QUERIES_PER_SLOT;
        device.cmd_reset_query_pool(cb, self.query_pool, first, MAX_QUERIES_PER_SLOT);
        device.cmd_write_timestamp(
            cb,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            self.query_pool,
            first,
        );
        self.tags[frame_index].clear();
    }

    /// Mark this slot as carrying no wavefront stamps (megakernel/heatmap
    /// recordings), so the next read of the slot is skipped.
    pub fn clear_slot(&mut self, frame_index: usize) {
        self.tags[frame_index].clear();
    }

    /// Timestamp the completion of the stage that was just recorded.
    pub unsafe fn stamp(
        &mut self,
        device: &Device,
        cb: vk::CommandBuffer,
        frame_index: usize,
        tag: StageTag,
    ) {
        let used = self.tags[frame_index].len() as u32 + 1;
        if used >= MAX_QUERIES_PER_SLOT {
            debug_assert!(false, "StageTimer slot overflow");
            return;
        }
        device.cmd_write_timestamp(
            cb,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            self.query_pool,
            frame_index as u32 * MAX_QUERIES_PER_SLOT + used,
        );
        self.tags[frame_index].push(tag);
    }

    /// Read the slot's stamps (recorded by its previous, now-fenced frame) and
    /// aggregate them into the latest breakdown.
    pub unsafe fn read_slot(&mut self, device: &Device, frame_index: usize) -> Result<()> {
        let tags = &self.tags[frame_index];
        if tags.is_empty() {
            return Ok(());
        }
        let count = tags.len() as u32 + 1;
        let mut ticks = vec![0u64; count as usize];
        match device.get_query_pool_results(
            self.query_pool,
            frame_index as u32 * MAX_QUERIES_PER_SLOT,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64,
        ) {
            Ok(()) => {}
            Err(vk::Result::NOT_READY) => return Ok(()),
            Err(e) => return Err(e.into()),
        }
        let to_ms = self.period as f64 / 1_000_000.0;

        let mut out = StageBreakdown::default();
        for (i, tag) in tags.iter().enumerate() {
            let ms = ticks[i + 1].wrapping_sub(ticks[i]) as f64 * to_ms;
            let bounce = match tag {
                StageTag::Intersect(b) | StageTag::Shade(b) | StageTag::Shadow(b) => {
                    Some(*b as usize)
                }
                _ => None,
            };
            if let Some(b) = bounce {
                if out.per_bounce.len() <= b {
                    out.per_bounce.resize(b + 1, [0.0; 3]);
                }
            }
            match tag {
                StageTag::LutBake => out.other_ms += ms,
                StageTag::Raygen => out.raygen_ms += ms,
                StageTag::Intersect(b) => {
                    out.intersect_ms += ms;
                    out.per_bounce[*b as usize][0] += ms;
                }
                StageTag::RestirTemporal | StageTag::RestirSpatial => out.restir_ms += ms,
                StageTag::RestirGiTemporal
                | StageTag::RestirGiSpatial
                | StageTag::RestirGiResolve => out.restir_gi_ms += ms,
                StageTag::Shade(b) => {
                    out.shade_ms += ms;
                    out.per_bounce[*b as usize][1] += ms;
                }
                StageTag::Shadow(b) => {
                    out.shadow_ms += ms;
                    out.per_bounce[*b as usize][2] += ms;
                }
                StageTag::Accumulate => out.accumulate_ms += ms,
            }
        }
        out.total_ms = ticks[count as usize - 1].wrapping_sub(ticks[0]) as f64 * to_ms;
        self.last = Some(out);
        Ok(())
    }

    pub fn last_breakdown(&self) -> Option<&StageBreakdown> {
        self.last.as_ref()
    }

    pub unsafe fn destroy(&mut self, device: &Device) {
        device.destroy_query_pool(self.query_pool, None);
    }
}
