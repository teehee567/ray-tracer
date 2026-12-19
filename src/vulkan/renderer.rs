use std::sync::Arc;

use anyhow::{Result, anyhow};
use crossbeam_channel::Sender;
use glam::camera::rh::proj::directx;
use glam::{Mat3, Mat4, Vec3};
use ash::vk;
use log::info;
use winit::window::Window;

use crate::fps_counter::FPSCounter;
use crate::gui::{self, PushGui, PushRender, RenderMode, SamplerMode};
use crate::scene::Scene;
use crate::types::{
    AUVec2, AVec2, Af32, Au32, DBG_FREEZE_FRAME, DBG_FURNACE, DBG_PROBE, DebugTrace, viewport_uv,
};
use crate::vulkan::heatmap_renderer::HeatmapRenderer;
use crate::vulkan::utils::denoise_save::{DenoiseInputs, save_frame_denoised};
use crate::vulkan::utils::save_frame::SaveImage;

use super::constants::OFFSCREEN_FRAME_COUNT;
use super::core::context::VulkanContext;
use super::core::swapchain::Swapchain;
use super::core::sync::SyncState;
use super::gui_renderer::GuiRenderer;
use super::path_tracer::{PathTracer, PtDispatch, PtShaderSet};
use super::present::{HeatmapParams, PresentFrame, PresentTimers, record_present_commands};
use super::utils::gpu_timer::GpuTimer;
use super::utils::stage_timer::{StageBreakdown, StageTimer};

/// Snapshot of the renderer's timing counters, handed to the GUI each frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct TimerPerf {
    pub compute_fps: f64,
    pub compute_ms: f64,
    pub present_fps: f64,
    pub present_ms: f64,
    pub heatmap_ms: f64,
    pub compositor_ms: f64,
}

/// The Vulkan backend. Everything Vulkan lives behind this type; the
/// render thread drives it through this API only.
pub struct VulkanRenderer {
    ctx: VulkanContext,
    swapchain: Swapchain,
    path_tracer: PathTracer,
    gui: GuiRenderer,
    heatmap: HeatmapRenderer,
    sync: SyncState,
    scene: Scene,
    frame: usize,
    /// Monotonic RNG/Sobol sequence; camera motion resets accumulation only.
    sample_index: u32,
    resized: bool,
    compute_timer: GpuTimer,
    /// Per-kernel wavefront timings (intersect/shade/shadow/... per bounce).
    stage_timer: StageTimer,
    present_timer: GpuTimer,
    heatmap_timer: GpuTimer,
    compositor_timer: GpuTimer,
    present_rate: FPSCounter,
    gui_sender: Option<Sender<PushGui>>,
    render_mode: RenderMode,
    /// ReSTIR DI on the wavefront path; off = plain NEE ground truth.
    restir_di: bool,
    /// ReSTIR GI (indirect resampling) on the wavefront path; needs >=2 bounces.
    restir_gi: bool,
    /// Unbiased ReSTIR reuse (Alg. 6 / GRIS 1/Z); off = biased 1/M merge.
    restir_unbiased: bool,
    /// Bounce cap of the wavefront host loop (and mega's, via the camera UBO).
    max_bounces: u32,
    /// Prefer hardware traversal when the active path tracer supports it.
    hw_ray_query: bool,
    /// Path-sampling sequence (PCG / Sobol–Burley / + blue noise), handed to
    /// the shaders through the camera UBO.
    sampler_mode: SamplerMode,
    /// Debug AOV selector; 0 = normal beauty output.
    debug_view: u32,
    /// `DBG_*` bits (probe enable / furnace / freeze frame).
    debug_flags: u32,
    /// Probe target as `y * W + x`, already clamped to the render extent.
    debug_pixel: Option<u32>,
    /// Last camera pose handed to the GPU — the ReSTIR reprojection source.
    prev_camera: Option<(Vec3, Mat4)>,
    /// Reservoir/G-buffer history validity is independent of accumulation:
    /// camera motion restarts accumulation but should preserve ReSTIR history.
    restir_history_valid: bool,
    /// Current write index for the two temporal G-buffer images. This cannot
    /// use the accumulation frame because camera motion resets that counter.
    restir_parity: bool,
    heatmap_band: (u32, u32),
    last_shader_spv: Option<Arc<PtShaderSet>>,
}

impl VulkanRenderer {
    pub unsafe fn create(window: &Window, scene: Scene) -> Result<Self> {
        let ctx = VulkanContext::new(window)?;
        let swapchain = Swapchain::new(&ctx, window)?;
        let path_tracer = PathTracer::new(&ctx, &scene, swapchain.format, swapchain.extent)?;
        let sync = SyncState::new(
            &ctx.device,
            ctx.command_pool,
            OFFSCREEN_FRAME_COUNT,
            swapchain.images.len(),
        )?;

        let compute_timer = GpuTimer::new(&ctx, OFFSCREEN_FRAME_COUNT)?;
        let stage_timer = StageTimer::new(&ctx, OFFSCREEN_FRAME_COUNT)?;
        let present_timer = GpuTimer::new(&ctx, OFFSCREEN_FRAME_COUNT)?;
        let heatmap_timer = GpuTimer::new(&ctx, OFFSCREEN_FRAME_COUNT)?;
        let compositor_timer = GpuTimer::new(&ctx, OFFSCREEN_FRAME_COUNT)?;

        info!("Finished initialisation of Vulkan Resources");
        let render_resolution = scene.get_camera_controls().resolution.0;
        let gui = GuiRenderer::new(
            &ctx,
            swapchain.render_pass,
            swapchain.extent,
            render_resolution,
        )?;

        // size to renderer part
        let render_extent = gui.render_extent();
        let heatmap = HeatmapRenderer::new(
            &ctx,
            swapchain.render_pass,
            vk::Extent2D {
                width: render_extent.x,
                height: render_extent.y,
            },
            &scene,
        )?;
        let heatmap_max_depth = heatmap.max_depth();

        Ok(Self {
            ctx,
            swapchain,
            path_tracer,
            gui,
            heatmap,
            sync,
            scene,
            frame: 0,
            sample_index: 0,
            resized: false,
            compute_timer,
            stage_timer,
            present_timer,
            heatmap_timer,
            compositor_timer,
            present_rate: FPSCounter::new(60),
            gui_sender: None,
            render_mode: RenderMode::default(),
            restir_di: true,
            // off by default until the unbiased path (M4) is signed off
            restir_gi: false,
            restir_unbiased: true,
            max_bounces: 8,
            // default to hardware traversal wherever it exists
            hw_ray_query: true,
            sampler_mode: SamplerMode::default(),
            debug_view: 0,
            debug_flags: 0,
            debug_pixel: None,
            prev_camera: None,
            restir_history_valid: false,
            restir_parity: false,
            heatmap_band: (0, heatmap_max_depth),
            last_shader_spv: None,
        })
    }

    pub unsafe fn upload_scene(&mut self) -> Result<()> {
        self.path_tracer.upload_scene(&self.ctx, &self.scene)
    }

    pub fn set_gui_sender(&mut self, sender: Sender<PushGui>) {
        let _ = sender.try_send(PushGui::HeatmapInfo {
            max_depth: self.heatmap.max_depth(),
        });
        self.gui_sender = Some(sender);
        self.send_capabilities();
    }

    fn dispatch_mode(&self) -> PtDispatch {
        match self.render_mode {
            RenderMode::PathTracer => PtDispatch::Wavefront,
            RenderMode::Megakernel => PtDispatch::Megakernel,
            RenderMode::BvhHeatmap => PtDispatch::Off,
        }
    }

    fn send_capabilities(&self) {
        if let Some(sender) = &self.gui_sender {
            let _ = sender.try_send(PushGui::Capabilities {
                hw_ray_query: self.path_tracer.hw_ray_query_available(self.dispatch_mode()),
            });
        }
    }

    pub fn handle_resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        self.gui.handle_resize(width, height);
        let render_extent = self.gui.render_extent();
        let extent = vk::Extent2D {
            width: render_extent.x,
            height: render_extent.y,
        };

        unsafe {
            // rebuild swapchain before targets
            if let Err(e) = self.swapchain.recreate(&self.ctx, width, height) {
                log::error!("swapchain resize failed: {e}");
                return;
            }
            if let Err(e) = self.path_tracer.handle_resize(&self.ctx, extent) {
                log::error!("path tracer resize failed: {e}");
            }
            if let Err(e) = self.heatmap.handle_resize(&self.ctx, extent) {
                log::error!("heatmap resize failed: {e}");
            }
        }

        // restart accumulation after resize
        self.reset_accumulator();
        self.resized = true;
    }

    //reset for new camera
    pub fn set_camera_pose(&mut self, location: Vec3, rotation: Mat4) {
        self.scene.set_camera_pose(location, rotation);
        // Preserve the last rendered pose and reservoir history: the temporal
        // passes analytically reproject camera motion. Only accumulation must
        // restart because the pixel integrals changed.
        self.frame = 0;
    }

    pub fn reset_accumulator(&mut self) {
        // No GPU stall needed: uniforms are per-slot (a slot is only rewritten
        // after its fence signals) and the dispatch-order barrier in
        // record_dispatch makes the frame-0 dispatch overwrite anything stale
        // still in flight. The shader must bypass the accumulator read on
        // frame 0; lerp(prev, color, 1) would keep NaNs from stale memory alive.
        self.frame = 0;
        self.prev_camera = None;
        self.restir_history_valid = false;
        self.restir_parity = false;
    }

    /// Accumulated path-trace samples (includes any in-flight dispatch).
    pub fn sample_count(&self) -> u32 {
        self.frame as u32
    }

    pub unsafe fn reload_path_tracer_shader(&mut self, set: &Arc<PtShaderSet>) -> Result<()> {
        self.ctx.device.device_wait_idle()?;
        self.path_tracer.rebuild_pipelines(&self.ctx.device, set)?;
        self.last_shader_spv = Some(set.clone());
        self.send_capabilities();
        // restart accumulation so old-shader samples aren't blended in
        self.reset_accumulator();
        Ok(())
    }

    pub unsafe fn reload_scene(&mut self, mut new_scene: Scene) -> Result<()> {
        let old_camera = &self.scene.components.camera;
        new_scene.components.camera.location = old_camera.location;
        new_scene.components.camera.rotation = old_camera.rotation;

        self.ctx.device.device_wait_idle()?;

        let render_size = self.path_tracer.render_size();
        let mut new_path_tracer = PathTracer::new(
            &self.ctx,
            &new_scene,
            self.path_tracer.framebuffer_format,
            vk::Extent2D {
                width: render_size.x,
                height: render_size.y,
            },
        )?;
        if let Some(spv) = &self.last_shader_spv {
            if let Err(e) = new_path_tracer.rebuild_pipelines(&self.ctx.device, spv) {
                log::warn!("scene reload kept embedded shader: {e}");
            }
        }
        self.path_tracer.destroy(&self.ctx);
        self.path_tracer = new_path_tracer;
        self.send_capabilities();
        self.scene = new_scene;
        self.path_tracer.upload_scene(&self.ctx, &self.scene)?;

        self.heatmap.reload_scene(&self.ctx, &self.scene)?;
        self.heatmap_band = (0, self.heatmap.max_depth());
        if let Some(sender) = &self.gui_sender {
            let _ = sender.try_send(PushGui::HeatmapInfo {
                max_depth: self.heatmap.max_depth(),
            });
        }

        // restart accumulation; device is already idle
        self.reset_accumulator();
        Ok(())
    }

    /// actual render target size
    pub fn render_resolution(&self) -> (u32, u32) {
        let size = self.path_tracer.render_size();
        (size.x, size.y)
    }

    /// Per-kernel breakdown of the last completed wavefront frame.
    pub fn wavefront_breakdown(&self) -> Option<StageBreakdown> {
        self.stage_timer.last_breakdown().cloned()
    }

    pub fn last_timer_perf(&self) -> TimerPerf {
        TimerPerf {
            compute_fps: self.compute_timer.fps(),
            compute_ms: self.compute_timer.last_ms(),
            present_fps: self.present_rate.get_fps(),
            present_ms: self.present_rate.last_frame_ms(),
            heatmap_ms: self.heatmap_timer.last_ms(),
            compositor_ms: self.compositor_timer.last_ms(),
        }
    }

    // is frame_index work complete
    pub unsafe fn frame_complete(&self, frame_index: usize) -> Result<bool> {
        Ok(self
            .ctx
            .device
            .get_fence_status(self.sync.frame_fences[frame_index])?)
    }

    pub unsafe fn present_ready(&self) -> Result<bool> {
        Ok(self.ctx.device.get_fence_status(self.sync.present_fence)?)
    }

    pub unsafe fn dispatch_compute(&mut self, frame_index: usize) -> Result<()> {
        self.sync.timeline_counter += 1;
        let timeline_value = self.sync.timeline_counter;
        self.sync.slot_timeline_values[frame_index] = timeline_value;

        let command_buffer = self.sync.compute_command_buffers[frame_index];

        self.compute_timer
            .read_slot(&self.ctx.device, frame_index)?;
        self.stage_timer.read_slot(&self.ctx.device, frame_index)?;

        // Headless profiling: PT_STAGE_LOG=1 dumps the wavefront stage
        // breakdown every 100 frames.
        if self.frame % 100 == 50 && std::env::var_os("PT_STAGE_LOG").is_some() {
            if let Some(b) = self.stage_timer.last_breakdown() {
                println!(
                    "[stage] total {:6.1}ms | raygen {:5.1} intersect {:6.1} restir {:5.1} \
                     gi {:5.1} shade {:6.1} shadow {:6.1} accum {:4.1} other {:4.1} | fps {:.1}",
                    b.total_ms,
                    b.raygen_ms,
                    b.intersect_ms,
                    b.restir_ms,
                    b.restir_gi_ms,
                    b.shade_ms,
                    b.shadow_ms,
                    b.accumulate_ms,
                    b.other_ms,
                    self.compute_timer.fps(),
                );
                for (i, [isect, shade, shadow]) in b.per_bounce.iter().enumerate() {
                    println!(
                        "[stage]   bounce {i}: intersect {isect:6.2} shade {shade:6.2} shadow {shadow:6.2}"
                    );
                }
            }
        }

        self.ctx
            .device
            .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())?;

        let mode = self.dispatch_mode();
        let path_trace = mode != PtDispatch::Off;
        // freeze accumulation counter if showing heatmap
        if path_trace {
            self.update_uniform_buffer(frame_index)?;
        }
        let restir = self.restir_di && mode == PtDispatch::Wavefront;
        // GI needs a bounce-1 shade to record x_s; below 2 bounces there is no
        // indirect sample and the stale-vertex hazard would surface.
        let restir_gi =
            self.restir_gi && mode == PtDispatch::Wavefront && self.max_bounces >= 2;
        let history_valid = self.restir_history_valid;
        let render_extent = self.path_tracer.render_size();
        let device = &self.ctx.device;
        self.path_tracer.record_dispatch(
            device,
            command_buffer,
            frame_index,
            render_extent,
            self.compute_timer.query_pool(),
            mode,
            restir,
            restir_gi,
            self.restir_unbiased,
            history_valid,
            self.restir_parity,
            self.max_bounces,
            self.hw_ray_query,
            &mut self.stage_timer,
        )?;

        device.reset_fences(&[self.sync.frame_fences[frame_index]])?;

        let command_buffers = &[command_buffer];

        let signal_semaphores = &[self.sync.compute_timeline];
        let signal_values = &[timeline_value];
        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(signal_values);
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(command_buffers)
            .signal_semaphores(signal_semaphores)
            .push_next(&mut timeline_info);

        device.queue_submit(
            self.ctx.compute_queue,
            &[submit_info],
            self.sync.frame_fences[frame_index],
        )?;
        if restir || restir_gi {
            self.restir_history_valid = true;
            self.restir_parity = !self.restir_parity;
        }

        // DBG_FREEZE_FRAME pins both accumulation and stochastic sequence so
        // wavefront/mega A/B probes use identical samples.
        if path_trace && self.debug_flags & DBG_FREEZE_FRAME == 0 {
            self.frame += 1;
            self.sample_index = self.sample_index.wrapping_add(1);
        }

        Ok(())
    }

    pub unsafe fn present_frame(
        &mut self,
        frame_index: usize,
        gui_frame: Option<Arc<gui::GuiFrame>>,
        commands: &[PushRender],
    ) -> Result<()> {
        // No fence wait here: the render loop only calls this after present_ready()
        // returned true, so the present fence is already signaled.

        self.present_rate.tick();

        let mut save_request: Option<(std::path::PathBuf, bool)> = None;
        for command in commands {
            match command {
                PushRender::SetHeatmapBand { low, high } => self.heatmap_band = (*low, *high),
                PushRender::SetRenderMode(mode) => {
                    if *mode != self.render_mode {
                        self.render_mode = *mode;
                        self.send_capabilities();
                        // Reset on estimator changes. The megakernel uses
                        // analytic albedo and has no ReSTIR or SSS walk.
                        self.reset_accumulator();
                    }
                }
                PushRender::SetRestirDi(enabled) => {
                    self.restir_di = *enabled;
                    // restart accumulation: the two estimators may not match
                    // exactly (documented ReSTIR bias stance)
                    self.reset_accumulator();
                }
                PushRender::SetRestirGi(enabled) => {
                    if *enabled != self.restir_gi {
                        self.restir_gi = *enabled;
                        // A full reset drops the independent temporal-history
                        // state, so stale G-buffer/reservoir data cannot reuse.
                        self.reset_accumulator();
                    }
                }
                PushRender::SetRestirUnbiased(enabled) => {
                    if *enabled != self.restir_unbiased {
                        self.restir_unbiased = *enabled;
                        // biased 1/M vs unbiased 1/Z converge to different
                        // images — don't blend the two estimators
                        self.reset_accumulator();
                    }
                }
                PushRender::SetMaxBounces(bounces) => {
                    let clamped = (*bounces).clamp(1, super::path_tracer::MAX_BOUNCES);
                    if clamped != self.max_bounces {
                        self.max_bounces = clamped;
                        // the bounce cap changes the integrand
                        self.reset_accumulator();
                    }
                }
                PushRender::SetHwRayQuery(enabled) => {
                    if *enabled != self.hw_ray_query {
                        self.hw_ray_query = *enabled;
                        // HW watertight traversal vs Möller-Trumbore epsilons
                        // differ slightly; don't blend the two estimators
                        self.reset_accumulator();
                    }
                }
                PushRender::SetSamplerMode(mode) => {
                    if *mode != self.sampler_mode {
                        self.sampler_mode = *mode;
                        // the sequences converge to the same image but must
                        // not be blended mid-accumulation
                        self.reset_accumulator();
                    }
                }
                PushRender::SetDebugPixel(pixel) => {
                    // clamp here rather than in the GUI: the render thread owns
                    // the render extent, which can differ from the window size
                    self.debug_pixel = pixel.and_then(|(x, y)| {
                        let size = self.path_tracer.render_size();
                        (x < size.x && y < size.y).then(|| y * size.x + x)
                    });
                    if self.debug_pixel.is_some() {
                        self.debug_flags |= DBG_PROBE;
                    } else {
                        self.debug_flags &= !DBG_PROBE;
                    }
                }
                PushRender::SetDebugView(view) => {
                    let was_furnace = self.debug_flags & DBG_FURNACE != 0;
                    let now_furnace = view.changes_integrand();
                    self.debug_view = view.as_u32();
                    if now_furnace {
                        self.debug_flags |= DBG_FURNACE;
                    } else {
                        self.debug_flags &= !DBG_FURNACE;
                    }
                    // the furnace forces the environment to 1 and drops
                    // emitters — a different integrand, not a different display
                    if was_furnace != now_furnace {
                        self.reset_accumulator();
                    }
                }
                PushRender::SetFreezeFrame(enabled) => {
                    if *enabled {
                        self.debug_flags |= DBG_FREEZE_FRAME;
                    } else {
                        self.debug_flags &= !DBG_FREEZE_FRAME;
                    }
                }
                PushRender::SaveFrame { path, denoise } => {
                    save_request = Some((path.clone(), *denoise));
                }
            }
        }

        // The denoised path reads the HDR accumulator + wavefront AOVs after
        // the frame; other modes (or denoise off) keep the framebuffer copy.
        let denoised_save = matches!(&save_request, Some((_, true)))
            && self.render_mode == RenderMode::PathTracer;

        if let Some(frame) = gui_frame.as_deref() {
            self.gui.update(&self.ctx, self.swapchain.extent, frame)?;
        }

        self.gui.prepare_frame(&self.ctx, frame_index)?;

        let render_extent = self.path_tracer.render_size();
        let panel_width = self.gui.panel_width();
        let device = &self.ctx.device;

        let result = self.ctx.swapchain_ext.acquire_next_image(
            self.swapchain.swapchain,
            u64::MAX,
            self.sync.image_available_semaphore,
            vk::Fence::null(),
        );

        let image_index = match result {
            Ok((image_index, _suboptimal)) => image_index as usize,
            Err(e) => return Err(anyhow!(e)),
        };

        self.present_timer.read_slot(device, frame_index)?;
        self.heatmap_timer.read_slot(device, frame_index)?;
        self.compositor_timer.read_slot(device, frame_index)?;

        device.reset_command_buffer(
            self.sync.present_command_buffer,
            vk::CommandBufferResetFlags::empty(),
        )?;

        let save_image_buffer = if save_request.is_some() && !denoised_save {
            Some(SaveImage::new(&self.ctx, render_extent.x, render_extent.y)?)
        } else {
            None
        };

        let heatmap_view_proj = self.heatmap_view_proj();

        record_present_commands(
            device,
            &mut self.swapchain,
            &self.gui,
            &mut self.heatmap,
            &PresentFrame {
                command_buffer: self.sync.present_command_buffer,
                swapchain_index: image_index,
                frame_index,
                framebuffer_image: self.path_tracer.framebuffer_images[frame_index].image,
                panel_width,
                render_extent,
                save_image: save_image_buffer.as_ref(),
            },
            &HeatmapParams {
                active: self.render_mode == RenderMode::BvhHeatmap,
                view_proj: heatmap_view_proj,
                band: self.heatmap_band,
            },
            &PresentTimers {
                present: self.present_timer.query_pool(),
                heatmap: self.heatmap_timer.query_pool(),
                compositor: self.compositor_timer.query_pool(),
            },
        )?;

        let wait_semaphores = &[
            self.sync.image_available_semaphore,
            self.sync.compute_timeline,
        ];
        let command_buffers = &[self.sync.present_command_buffer];
        let signal_semaphores = &[self.sync.render_finished_semaphores[image_index]];
        let wait_stage_masks = [
            vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::TRANSFER,
        ];
        let wait_values = &[0, self.sync.slot_timeline_values[frame_index]];
        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(wait_values);
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(wait_semaphores)
            .wait_dst_stage_mask(&wait_stage_masks)
            .command_buffers(command_buffers)
            .signal_semaphores(signal_semaphores)
            .push_next(&mut timeline_info);

        // Reset immediately before submit so an early return above doesnt kill
        device.reset_fences(&[self.sync.present_fence])?;

        device.queue_submit(
            self.ctx.present_queue,
            &[submit_info],
            self.sync.present_fence,
        )?;

        if let Some(mut staging) = save_image_buffer {
            device.wait_for_fences(&[self.sync.present_fence], true, u64::MAX)?;
            if let Some((path, _)) = &save_request {
                let _ = staging.save_frame(&self.ctx, path.clone());
            }
            staging.destroy(&self.ctx.device);
        }

        let swapchains = &[self.swapchain.swapchain];
        let image_indices = &[image_index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(signal_semaphores)
            .swapchains(swapchains)
            .image_indices(image_indices);

        // Ok(true) = suboptimal
        let result = self
            .ctx
            .swapchain_ext
            .queue_present(self.ctx.present_queue, &present_info);
        let changed = matches!(result, Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR));
        if self.resized || changed {
            self.resized = false;
        } else if let Err(e) = result {
            return Err(anyhow!(e));
        }

        if denoised_save {
            if let Some((path, _)) = save_request {
                if let Err(e) = self.save_frame_denoised(path) {
                    log::error!("denoised frame save failed: {e}");
                }
            }
        }

        Ok(())
    }

    /// Save the current frame through OIDN: idle the device (a save click can
    /// afford the hitch, and the accumulator/AOVs are single-instance across
    /// frames in flight), read back HDR color + albedo + normal, denoise,
    /// tonemap on the CPU (exact filmic parity) and write the PNG.
    unsafe fn save_frame_denoised(&mut self, path: std::path::PathBuf) -> Result<()> {
        self.ctx.device.device_wait_idle()?;
        let size = self.path_tracer.render_size();
        let (aov_albedo, aov_normal) = self.path_tracer.aov_images();
        save_frame_denoised(
            &self.ctx,
            &DenoiseInputs {
                accumulator: &self.path_tracer.accumulator,
                aov_albedo,
                aov_normal,
            },
            size.x,
            size.y,
            path,
        )
    }

    /// Probe record for the frame that just completed, or None when the probe
    /// is disarmed or the record failed its magic/sentinel check.
    ///
    /// Only call once the frame's fence has signalled — the buffer is host
    /// coherent with no synchronisation of its own.
    pub unsafe fn take_debug_trace(&self, frame_index: usize) -> Option<DebugTrace> {
        if self.debug_flags & DBG_PROBE == 0 {
            return None;
        }
        self.path_tracer.read_debug_trace(frame_index)
    }

    unsafe fn update_uniform_buffer(&mut self, frame_index: usize) -> Result<()> {
        let mut ubo = self.scene.get_camera_controls();
        let render_extent = self.path_tracer.render_size();
        ubo.resolution = AUVec2(render_extent);
        ubo.view_port_uv = AVec2(viewport_uv(render_extent));
        ubo.time = Au32(self.frame as u32);
        ubo.max_bounces = Au32(self.max_bounces);
        ubo.sampler_mode = Au32(self.sampler_mode.as_u32());
        // stage-2 knobs (firefly clamps + regularization): reserved, off
        ubo.clamp_direct = Af32(0.0);
        ubo.clamp_indirect = Af32(0.0);
        ubo.regularization = Af32(0.0);
        ubo.debug_view = Au32(self.debug_view);
        ubo.debug_flags = Au32(self.debug_flags);
        ubo.debug_pixel = Au32(self.debug_pixel.unwrap_or(u32::MAX));
        ubo.sample_index = Au32(self.sample_index);

        // ReSTIR reprojection source: last frame's pose (current on frame 0)
        let current = (ubo.location.0, ubo.rotation.0);
        let (prev_origin, prev_rotation) = self.prev_camera.unwrap_or(current);
        self.path_tracer.write_restir_camera(
            &self.ctx.device,
            frame_index,
            prev_origin,
            prev_rotation,
        )?;
        self.prev_camera = Some(current);

        self.path_tracer.uniform_buffers[frame_index]
            .write(&self.ctx.device, std::slice::from_ref(&ubo))
    }

    // view projection
    fn heatmap_view_proj(&self) -> Mat4 {
        let cam = self.scene.get_camera_controls();
        let r = Mat3::from_mat4(cam.rotation.0);
        let view = Mat4::from_mat3(r.transpose()) * Mat4::from_translation(-cam.location.0);
        // match viewport to resize
        let view_port_uv = viewport_uv(self.path_tracer.render_size());
        let tan_half_y = view_port_uv.y / (2.0 * cam.focal_length.0);
        let fov_y = 2.0 * tan_half_y.atan();
        let aspect = view_port_uv.x / view_port_uv.y;
        let mut proj = directx::perspective(fov_y, aspect, 0.01, 10_000.0);
        // flip for vulkan
        proj.y_axis.y *= -1.0;
        proj * view
    }

    pub unsafe fn destroy(&mut self) {
        let device = &self.ctx.device;
        device.device_wait_idle().unwrap();

        self.present_timer.destroy(device);
        self.compute_timer.destroy(device);
        self.stage_timer.destroy(device);
        self.heatmap_timer.destroy(device);
        self.compositor_timer.destroy(device);
        self.gui.destroy(device);
        self.heatmap.destroy(device);
        self.path_tracer.destroy(&self.ctx);
        self.sync.destroy(&self.ctx.device, self.ctx.command_pool);
        self.swapchain.destroy(&self.ctx);
        self.ctx.destroy();
    }
}
