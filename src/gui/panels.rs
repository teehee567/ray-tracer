use std::path::PathBuf;

use crate::app::render_controller::RenderCommand;
use crate::app::shader_reload::ReloadRequest;
use crate::gui::components::perf_graph::draw_perf_graph;
use crate::gui::components::probe_panel::{draw_diff, draw_probe};
use crate::gui::gui_data::{DebugView, PushRender, RenderMode, SamplerMode};
use anyhow::Result;

use super::GuiData;
use super::frontend::{PANEL_WIDTH_POINTS, panel_width_pixels};
use crossbeam_channel::Sender;

pub struct GuiPanels {
    render_sender: Sender<RenderCommand>,
    reload_sender: Sender<ReloadRequest>,
    scene_reload_sender: Sender<ReloadRequest>,
}

impl GuiPanels {
    pub fn new(
        render_sender: Sender<RenderCommand>,
        reload_sender: Sender<ReloadRequest>,
        scene_reload_sender: Sender<ReloadRequest>,
    ) -> Self {
        Self {
            render_sender,
            reload_sender,
            scene_reload_sender,
        }
    }

    pub fn draw(
        &mut self,
        root_ui: &mut egui::Ui,
        gui_data: &mut GuiData,
        panel_height: u32,
        pixels_per_point: f32,
    ) {
        egui::Panel::left("control_panel")
            .resizable(false)
            .exact_size(PANEL_WIDTH_POINTS)
            .show(root_ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Ray Tracer");
                    ui.label(format!("v{}", env!("CARGO_PKG_VERSION")));

                    ui.separator();

                    ui.heading("Renderer");

                    if ui
                        .toggle_value(&mut gui_data.user_paused, "Pause rendering")
                        .changed()
                    {
                        let _ =
                            self.send_command(RenderCommand::SetUserPaused(gui_data.user_paused));
                    }
                    let paused_suffix = if gui_data.effective_paused {
                        " (paused)"
                    } else {
                        ""
                    };
                    ui.label(format!(
                        "Samples: {}{}",
                        gui_data.sample_count, paused_suffix
                    ));

                    ui.label(format!("Compute: {:.2}", gui_data.compute_fps));
                    ui.label(format!("Compute (GPU): {:.2} ms", gui_data.compute_ms));

                    ui.label(format!("Present FPS: {:.2}", gui_data.present_fps));
                    ui.label(format!("Present: {:.2} ms", gui_data.present_ms));

                    ui.label(format!("Heatmap (GPU): {:.2} ms", gui_data.heatmap_ms));
                    ui.label(format!(
                        "Compositor (GPU): {:.2} ms",
                        gui_data.compositor_ms
                    ));

                    ui.separator();
                    self.draw_render_mode_controls(ui, gui_data);

                    ui.separator();
                    self.draw_debug_controls(ui, gui_data);

                    ui.separator();
                    self.draw_shader_controls(ui, gui_data);

                    ui.separator();
                    self.draw_scene_controls(ui, gui_data);

                    ui.separator();
                    ui.heading("Frame timing");
                    draw_perf_graph(ui, &gui_data.perf_history);

                    Self::draw_wavefront_breakdown(ui, gui_data);

                    ui.separator();
                    ui.heading("Panel");
                    let width_px = panel_width_pixels(pixels_per_point);
                    ui.label(format!("Resolution: {} × {} px", width_px, panel_height));
                    ui.label(format!(
                        "Render: {} × {} px",
                        gui_data.render_width, gui_data.render_height
                    ));

                    ui.text_edit_singleline(&mut gui_data.save_file_path);

                    ui.checkbox(&mut gui_data.denoise_on_save, "Denoise (OIDN)")
                        .on_hover_text(
                            "Denoise the saved frame with Open Image Denoise, \
                             guided by the albedo + normal AOVs",
                        );

                    if ui.button("Save Current Frame").clicked() {
                        let _ = self.send(PushRender::SaveFrame {
                            path: PathBuf::from(&gui_data.save_file_path),
                            denoise: gui_data.denoise_on_save,
                        });
                    }
                });
            });

        egui::CentralPanel::default().show(root_ui, |_| {});
    }

    fn draw_debug_controls(&self, ui: &mut egui::Ui, gui_data: &mut GuiData) {
        ui.heading("Debug");

        let current = gui_data.debug_view;
        egui::ComboBox::from_label("Debug view")
            .selected_text(current.label())
            .show_ui(ui, |ui| {
                for view in DebugView::ALL {
                    let enabled = view.available_in(gui_data.render_mode);
                    ui.add_enabled_ui(enabled, |ui| {
                        if ui
                            .selectable_label(current == view, view.label())
                            .clicked()
                        {
                            gui_data.debug_view = view;
                            let _ = self.send(PushRender::SetDebugView(view));
                        }
                    });
                }
            });
        if gui_data.debug_view == DebugView::Furnace {
            ui.label(
                egui::RichText::new(
                    "Furnace: env forced to 1, emitters off. A correct BSDF \
                     converges to exactly 1.0 everywhere.",
                )
                .small(),
            );
        }

        if ui
            .checkbox(&mut gui_data.debug_freeze_frame, "Freeze frame counter")
            .on_hover_text(
                "Pin cam.frame so both backends reseed identically. Required \
                 for an exact A/B probe diff — without it the two captures \
                 draw different random numbers and every field differs.",
            )
            .changed()
        {
            let _ = self.send(PushRender::SetFreezeFrame(gui_data.debug_freeze_frame));
        }

        ui.separator();
        match gui_data.debug_pixel {
            Some((x, y)) => {
                ui.horizontal(|ui| {
                    ui.label(format!("Probe: ({x}, {y})"));
                    if ui.button("Clear").clicked() {
                        gui_data.debug_pixel = None;
                        gui_data.probe_live = None;
                        let _ = self.send(PushRender::SetDebugPixel(None));
                    }
                });
            }
            None => {
                ui.label("Probe: click the viewport to pick a pixel");
            }
        }

        if let Some(trace) = &gui_data.probe_live {
            egui::CollapsingHeader::new("Path")
                .default_open(true)
                .show(ui, |ui| draw_probe(ui, trace));

            ui.horizontal(|ui| {
                if ui.button("Capture A").clicked() {
                    gui_data.probe_a = Some(trace.clone());
                }
                if ui.button("Capture B").clicked() {
                    gui_data.probe_b = Some(trace.clone());
                }
                if ui.button("Clear A/B").clicked() {
                    gui_data.probe_a = None;
                    gui_data.probe_b = None;
                }
            });
        }

        if let (Some(a), Some(b)) = (&gui_data.probe_a, &gui_data.probe_b) {
            egui::CollapsingHeader::new("Diff A vs B")
                .default_open(true)
                .show(ui, |ui| {
                    ui.checkbox(&mut gui_data.probe_diff_show_all, "Show matching fields");
                    draw_diff(ui, a, b, gui_data.probe_diff_show_all);
                });
        }
    }

    pub fn send(&self, req: PushRender) -> Result<()> {
        self.render_sender
            .try_send(RenderCommand::BackendCommand(req))?;
        Ok(())
    }

    pub fn send_command(&self, command: RenderCommand) -> Result<()> {
        self.render_sender.try_send(command)?;
        Ok(())
    }

    /// Per-kernel GPU times of the last completed wavefront frame, with an
    /// expandable per-bounce table.
    fn draw_wavefront_breakdown(ui: &mut egui::Ui, gui_data: &GuiData) {
        let Some(perf) = &gui_data.wavefront_perf else {
            return;
        };
        if gui_data.render_mode != RenderMode::PathTracer {
            return;
        }
        egui::CollapsingHeader::new("Wavefront breakdown")
            .default_open(false)
            .show(ui, |ui| {
                let rows: [(&str, f64); 8] = [
                    ("Raygen", perf.raygen_ms),
                    ("Intersect", perf.intersect_ms),
                    ("ReSTIR DI", perf.restir_ms),
                    ("ReSTIR GI", perf.restir_gi_ms),
                    ("Shade", perf.shade_ms),
                    ("Shadow", perf.shadow_ms),
                    ("Accumulate", perf.accumulate_ms),
                    ("Other", perf.other_ms),
                ];
                for (name, ms) in rows {
                    ui.label(format!("{name}: {ms:.3} ms"));
                }
                ui.label(format!("Total: {:.3} ms", perf.total_ms));

                egui::CollapsingHeader::new("Per bounce")
                    .default_open(false)
                    .show(ui, |ui| {
                        ui.monospace("bounce  isect   shade   shadow");
                        for (b, [isect, shade, shadow]) in perf.per_bounce.iter().enumerate() {
                            ui.monospace(format!(
                                "{b:>6}  {isect:>6.3}  {shade:>6.3}  {shadow:>6.3}"
                            ));
                        }
                    });
            });
    }

    fn draw_shader_controls(&self, ui: &mut egui::Ui, gui_data: &GuiData) {
        ui.heading("Shaders");

        if ui.button("Reload shaders").clicked() {
            let _ = self.reload_sender.try_send(ReloadRequest::Manual);
        }

        if let Some(error) = &gui_data.shader_error {
            egui::ScrollArea::vertical()
                .id_salt("shader_error")
                .max_height(120.0)
                .show(ui, |ui| {
                    ui.colored_label(egui::Color32::LIGHT_RED, error);
                });
        }
    }

    fn draw_scene_controls(&self, ui: &mut egui::Ui, gui_data: &GuiData) {
        ui.heading("Scene");

        if ui.button("Reload scene").clicked() {
            let _ = self.scene_reload_sender.try_send(ReloadRequest::Manual);
        }

        if let Some(error) = &gui_data.scene_error {
            egui::ScrollArea::vertical()
                .id_salt("scene_error")
                .max_height(120.0)
                .show(ui, |ui| {
                    ui.colored_label(egui::Color32::LIGHT_RED, error);
                });
        }
    }

    fn draw_render_mode_controls(&self, ui: &mut egui::Ui, gui_data: &mut GuiData) {
        ui.heading("Render mode");

        let previous_mode = gui_data.render_mode;
        egui::ComboBox::from_label("Mode")
            .selected_text(gui_data.render_mode.label())
            .show_ui(ui, |ui| {
                for mode in RenderMode::ALL {
                    ui.selectable_value(&mut gui_data.render_mode, mode, mode.label());
                }
            });
        if gui_data.render_mode != previous_mode {
            let _ = self.send(PushRender::SetRenderMode(gui_data.render_mode));
        }

        if gui_data.render_mode == RenderMode::PathTracer {
            let previous_restir = gui_data.restir_di;
            ui.checkbox(&mut gui_data.restir_di, "ReSTIR DI");
            if gui_data.restir_di != previous_restir {
                let _ = self.send(PushRender::SetRestirDi(gui_data.restir_di));
            }

            let previous_restir_gi = gui_data.restir_gi;
            ui.checkbox(&mut gui_data.restir_gi, "ReSTIR GI")
                .on_hover_text("Resample indirect (secondary-bounce) samples across space + time (Ouyang 2021). Needs >=2 bounces.");
            if gui_data.restir_gi != previous_restir_gi {
                let _ = self.send(PushRender::SetRestirGi(gui_data.restir_gi));
            }

            if gui_data.restir_di || gui_data.restir_gi {
                let previous_unbiased = gui_data.restir_unbiased;
                ui.checkbox(&mut gui_data.restir_unbiased, "Unbiased reuse")
                    .on_hover_text("Alg. 6 / GRIS 1/Z bias correction (off = biased 1/M merge, faster but darkens edges)");
                if gui_data.restir_unbiased != previous_unbiased {
                    let _ = self.send(PushRender::SetRestirUnbiased(gui_data.restir_unbiased));
                }
            }

            if gui_data.hw_rq_supported {
                let previous_hw = gui_data.hw_ray_query;
                ui.checkbox(&mut gui_data.hw_ray_query, "HW ray query")
                    .on_hover_text("Trace with RT cores (VK_KHR_ray_query) instead of the software BVH");
                if gui_data.hw_ray_query != previous_hw {
                    let _ = self.send(PushRender::SetHwRayQuery(gui_data.hw_ray_query));
                }
            }
        }

        if gui_data.render_mode != RenderMode::BvhHeatmap {
            let slider = egui::Slider::new(
                &mut gui_data.max_bounces,
                1..=crate::vulkan::MAX_BOUNCES,
            )
            .text("Max bounces");
            if ui.add(slider).changed() {
                let _ = self.send(PushRender::SetMaxBounces(gui_data.max_bounces));
            }

            let previous_sampler = gui_data.sampler_mode;
            egui::ComboBox::from_label("Sampler")
                .selected_text(gui_data.sampler_mode.label())
                .show_ui(ui, |ui| {
                    for mode in SamplerMode::ALL {
                        ui.selectable_value(&mut gui_data.sampler_mode, mode, mode.label());
                    }
                });
            if gui_data.sampler_mode != previous_sampler {
                let _ = self.send(PushRender::SetSamplerMode(gui_data.sampler_mode));
            }
        }

        if gui_data.render_mode != RenderMode::BvhHeatmap {
            return;
        }

        if Self::draw_heatmap_depth_band(ui, gui_data) {
            let _ = self.send(PushRender::SetHeatmapBand {
                low: gui_data.heatmap_depth_low,
                high: gui_data.heatmap_depth_high,
            });
        }
    }

    fn draw_heatmap_depth_band(ui: &mut egui::Ui, gui_data: &mut GuiData) -> bool {
        let max_depth = gui_data.heatmap_max_depth;
        let mut changed = false;

        if Self::heatmap_depth_slider(ui, "Min depth", &mut gui_data.heatmap_depth_low, max_depth) {
            gui_data.heatmap_depth_high =
                gui_data.heatmap_depth_high.max(gui_data.heatmap_depth_low);
            changed = true;
        }

        if Self::heatmap_depth_slider(ui, "Max depth", &mut gui_data.heatmap_depth_high, max_depth)
        {
            gui_data.heatmap_depth_low =
                gui_data.heatmap_depth_low.min(gui_data.heatmap_depth_high);
            changed = true;
        }

        changed
    }

    fn heatmap_depth_slider(
        ui: &mut egui::Ui,
        label: &str,
        value: &mut u32,
        max_depth: u32,
    ) -> bool {
        ui.add(egui::Slider::new(value, 0..=max_depth).text(label))
            .changed()
    }
}
