use std::{collections::VecDeque, path::PathBuf};

use crate::gui::components::perf_graph::PERF_HISTORY_LEN;
use crate::types::DebugTrace;
use crate::vulkan::StageBreakdown;

/// Which backend output is shown in the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RenderMode {
    /// Wavefront path tracer (the production path).
    #[default]
    PathTracer,
    /// Single-dispatch megakernel — the M-A reference, kept for parity A/B.
    Megakernel,
    BvhHeatmap,
}

impl RenderMode {
    pub const ALL: [RenderMode; 3] = [
        RenderMode::PathTracer,
        RenderMode::Megakernel,
        RenderMode::BvhHeatmap,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RenderMode::PathTracer => "Path tracer (wavefront)",
            RenderMode::Megakernel => "Path tracer (mega)",
            RenderMode::BvhHeatmap => "BVH heatmap",
        }
    }
}

/// Path-sampling sequence (mirrors SAMPLER_* in sampler.slang).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SamplerMode {
    /// Legacy hashed-PCG white noise.
    #[default]
    Pcg,
    /// Stateless Sobol–Burley (hash-based Owen scrambling, Burley 2020).
    Sobol,
    /// Sobol–Burley with blue-noise pixel ordering (Ahmed–Wonka, Cycles 4.x).
    SobolBlueNoise,
}

impl SamplerMode {
    pub const ALL: [SamplerMode; 3] = [
        SamplerMode::Pcg,
        SamplerMode::Sobol,
        SamplerMode::SobolBlueNoise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SamplerMode::Pcg => "PCG (white noise)",
            SamplerMode::Sobol => "Sobol\u{2013}Burley",
            SamplerMode::SobolBlueNoise => "Sobol\u{2013}Burley + blue noise",
        }
    }

    /// The CameraData.sampler_mode value.
    pub fn as_u32(self) -> u32 {
        match self {
            SamplerMode::Pcg => 0,
            SamplerMode::Sobol => 1,
            SamplerMode::SobolBlueNoise => 2,
        }
    }
}

/// Debug AOV selector (mirrors DBG_VIEW_* in debug.slang). These replace the
/// framebuffer only — the accumulator is untouched, so switching views never
/// disturbs convergence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DebugView {
    #[default]
    Off,
    Albedo,
    Normal,
    Depth,
    Roughness,
    MatId,
    Lobe,
    Pdf,
    Throughput,
    Bounces,
    QueueOccupancy,
    Furnace,
}

impl DebugView {
    pub const ALL: [DebugView; 12] = [
        DebugView::Off,
        DebugView::Albedo,
        DebugView::Normal,
        DebugView::Depth,
        DebugView::Roughness,
        DebugView::MatId,
        DebugView::Lobe,
        DebugView::Pdf,
        DebugView::Throughput,
        DebugView::Bounces,
        DebugView::QueueOccupancy,
        DebugView::Furnace,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DebugView::Off => "Off (beauty)",
            DebugView::Albedo => "Albedo",
            DebugView::Normal => "Normal",
            DebugView::Depth => "Depth",
            DebugView::Roughness => "Roughness",
            DebugView::MatId => "Material ID",
            DebugView::Lobe => "BSDF lobe",
            DebugView::Pdf => "BSDF pdf",
            DebugView::Throughput => "Throughput",
            DebugView::Bounces => "Bounce count",
            DebugView::QueueOccupancy => "Queue occupancy",
            DebugView::Furnace => "White furnace",
        }
    }

    /// The CameraData.debug_view value.
    pub fn as_u32(self) -> u32 {
        match self {
            DebugView::Off => 0,
            DebugView::Albedo => 1,
            DebugView::Normal => 2,
            DebugView::Depth => 3,
            DebugView::Roughness => 4,
            DebugView::MatId => 5,
            DebugView::Lobe => 6,
            DebugView::Pdf => 7,
            DebugView::Throughput => 8,
            DebugView::Bounces => 9,
            DebugView::QueueOccupancy => 10,
            DebugView::Furnace => 11,
        }
    }

    /// Queue occupancy has no megakernel analogue — there are no queues.
    pub fn available_in(self, mode: RenderMode) -> bool {
        match self {
            DebugView::QueueOccupancy => mode == RenderMode::PathTracer,
            _ => mode != RenderMode::BvhHeatmap,
        }
    }

    /// Changing the integrand (rather than just the display) forces the
    /// accumulator to restart.
    pub fn changes_integrand(self) -> bool {
        self == DebugView::Furnace
    }
}

#[derive(Clone, Debug)]
pub enum PushRender {
    SaveFrame {
        path: PathBuf,
        /// Run OIDN (albedo + normal guided) before writing the file.
        denoise: bool,
    },
    SetHeatmapBand {
        low: u32,
        high: u32,
    },
    SetRenderMode(RenderMode),
    /// ReSTIR DI on the wavefront path (off = plain NEE ground truth).
    SetRestirDi(bool),
    /// ReSTIR GI (indirect resampling) on the wavefront path.
    SetRestirGi(bool),
    /// Unbiased ReSTIR reuse (Alg. 6 / GRIS 1/Z) vs the biased 1/M merge.
    SetRestirUnbiased(bool),
    /// Bounce cap of the path-trace loop (clamped to 1..=MAX_BOUNCES).
    SetMaxBounces(u32),
    /// Hardware ray query (VK_KHR_ray_query) instead of the software BVH.
    SetHwRayQuery(bool),
    /// Path-sampling sequence (PCG / Sobol–Burley / + blue noise).
    SetSamplerMode(SamplerMode),
    /// Probe target in render-pixel coordinates; None clears the probe.
    SetDebugPixel(Option<(u32, u32)>),
    /// Debug AOV shown in the viewport.
    SetDebugView(DebugView),
    /// Pin cam.frame so an A/B capture reseeds identically in both backends.
    SetFreezeFrame(bool),
}

pub enum PushGui {
    Status {
        samples: u32,
        paused: bool,
    },
    ShaderReload {
        error: Option<String>,
    },
    SceneReload {
        error: Option<String>,
    },
    PerfUpdate {
        compute_fps: f64,
        compute_ms: f64,
        present_fps: f64,
        present_ms: f64,
        heatmap_ms: f64,
        compositor_ms: f64,
        /// Per-kernel wavefront breakdown (None outside wavefront mode).
        wavefront: Option<StageBreakdown>,
    },
    HeatmapInfo {
        max_depth: u32,
    },
    /// One-shot device capabilities, sent when the render thread starts.
    Capabilities {
        hw_ray_query: bool,
    },
    RenderResolution {
        width: u32,
        height: u32,
    },
    /// A fresh probe record read back after the frame fence signalled. Boxed:
    /// ~11.5 KB is far too large to move through the channel inline.
    DebugProbe(Box<DebugTrace>),
}

#[derive(Debug, Default)]
pub struct GuiData {
    pub compute_fps: f64,
    pub compute_ms: f64,

    pub present_fps: f64,
    pub present_ms: f64,

    pub heatmap_ms: f64,
    pub compositor_ms: f64,

    pub save_file_path: String,
    /// OIDN denoise (albedo + normal guided) when saving a frame.
    pub denoise_on_save: bool,
    pub perf_history: PerfHistory,

    /// Last shader compile/reload error; cleared by a successful reload.
    pub shader_error: Option<String>,

    pub scene_error: Option<String>,

    pub render_mode: RenderMode,
    pub sampler_mode: SamplerMode,
    pub restir_di: bool,
    /// ReSTIR GI (indirect resampling); needs >=2 bounces.
    pub restir_gi: bool,
    /// Unbiased ReSTIR reuse (Alg. 6 / GRIS); off = biased 1/M merge.
    pub restir_unbiased: bool,
    /// Path-trace bounce cap (slider, 1..=MAX_BOUNCES).
    pub max_bounces: u32,
    /// Device supports VK_KHR_ray_query (checkbox hidden otherwise).
    pub hw_rq_supported: bool,
    pub hw_ray_query: bool,
    /// Latest per-kernel wavefront timings, if the wavefront path is active.
    pub wavefront_perf: Option<StageBreakdown>,
    pub user_paused: bool,
    pub sample_count: u32,
    /// Actual paused state on the render thread (user pause or minimized).
    pub effective_paused: bool,
    pub heatmap_depth_low: u32,
    pub heatmap_depth_high: u32,
    pub heatmap_max_depth: u32,

    // actual render target size
    pub render_width: u32,
    pub render_height: u32,

    /// Debug AOV shown in the viewport.
    pub debug_view: DebugView,
    /// Probe target in render-pixel coordinates, set by clicking the viewport.
    pub debug_pixel: Option<(u32, u32)>,
    /// Pin cam.frame so both backends reseed identically across an A/B capture.
    pub debug_freeze_frame: bool,
    /// Most recent probe readback.
    pub probe_live: Option<Box<DebugTrace>>,
    /// Captured snapshots for the A/B diff.
    pub probe_a: Option<Box<DebugTrace>>,
    pub probe_b: Option<Box<DebugTrace>>,
    /// Show every field in the diff, not just the differing ones.
    pub probe_diff_show_all: bool,
}

impl GuiData {
    pub fn new() -> Self {
        Self {
            perf_history: PerfHistory::new(PERF_HISTORY_LEN),
            restir_di: true,
            restir_unbiased: true,
            max_bounces: 8,
            hw_ray_query: true,
            denoise_on_save: true,
            ..Default::default()
        }
    }
}

#[derive(Debug, Default)]
pub struct PerfHistory {
    pub present_ms: VecDeque<f32>,
    pub compute_ms: VecDeque<f32>,
    pub heatmap_ms: VecDeque<f32>,
    pub compositor_ms: VecDeque<f32>,
    capacity: usize,
}

impl PerfHistory {
    pub fn new(capacity: usize) -> Self {
        Self {
            present_ms: VecDeque::with_capacity(capacity),
            compute_ms: VecDeque::with_capacity(capacity),
            heatmap_ms: VecDeque::with_capacity(capacity),
            compositor_ms: VecDeque::with_capacity(capacity),
            capacity,
        }
    }

    pub fn push(&mut self, compute_ms: f32, present_ms: f32, heatmap_ms: f32, compositor_ms: f32) {
        push_capped(&mut self.compute_ms, compute_ms, self.capacity);
        push_capped(&mut self.present_ms, present_ms, self.capacity);
        push_capped(&mut self.heatmap_ms, heatmap_ms, self.capacity);
        push_capped(&mut self.compositor_ms, compositor_ms, self.capacity);
    }
}

fn push_capped(buf: &mut VecDeque<f32>, value: f32, capacity: usize) {
    if buf.len() >= capacity {
        buf.pop_front();
    }
    buf.push_back(value);
}
