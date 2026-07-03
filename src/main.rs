// Vulkan code is wall-to-wall unsafe calls inside unsafe fns; per-call
// unsafe blocks (edition 2024 style) would add noise without clarity.
#![allow(unsafe_op_in_unsafe_fn)]

use std::time::{Duration, Instant};
use std::{env, path};

use anyhow::Result;
use scene::Scene;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

// BVH/AABB helpers not all wired up yet; kept for accelerator development
#[allow(dead_code)]
mod accelerators;
mod app;
mod fps_counter;
mod gui;
mod scene;
mod types;
mod vulkan;

pub use types::*;

use app::{RenderController, SceneReloader, ShaderReloader};
use vulkan::VulkanRenderer;

struct AppState {
    window: Window,
    render_controller: RenderController,
    gui: gui::GuiFrontend,
    _shader_reloader: ShaderReloader,
    _scene_reloader: SceneReloader,
    minimized: bool,
    /// When the next egui pass is due. Rendering runs on its own thread; the
    /// main thread only wakes for input or this deadline.
    next_repaint: Instant,
}

struct App {
    // Consumed when the window is created on the first `resumed` call.
    scene: Option<Scene>,
    scene_path: path::PathBuf,
    state: Option<AppState>,
}

impl App {
    fn init(&mut self, event_loop: &ActiveEventLoop) -> Result<AppState> {
        let scene = self
            .scene
            .take()
            .expect("scene already consumed by a previous resume");
        let initial_camera = scene.get_camera_controls();
        let render_resolution = initial_camera.resolution.0;

        let attributes = Window::default_attributes()
            .with_title("ray-tracer")
            .with_inner_size(PhysicalSize::new(render_resolution.x, render_resolution.y));
        let window = event_loop.create_window(attributes)?;

        let scale_factor = window.scale_factor() as f32;
        let panel_width_px = gui::panel_width_pixels(scale_factor);
        if panel_width_px > 0 {
            let total_width = render_resolution.x + panel_width_px;
            let _ = window.request_inner_size(PhysicalSize::new(total_width, render_resolution.y));
        }

        let mut renderer = unsafe { VulkanRenderer::create(&window, scene)? };
        unsafe {
            renderer.upload_scene()?;
        }

        let gui_shared = gui::create_shared_state();
        let render_controller = RenderController::spawn(renderer, gui_shared.clone())?;
        let (gui_data_rx, render_sender) = render_controller.gui_channels();
        let shader_reloader =
            ShaderReloader::spawn(render_sender.clone(), render_controller.gui_push_sender());
        let scene_reloader = SceneReloader::spawn(
            self.scene_path.clone(),
            render_sender.clone(),
            render_controller.gui_push_sender(),
        );
        let gui = gui::GuiFrontend::new(
            &window,
            gui_shared,
            gui_data_rx,
            render_sender,
            shader_reloader.request_sender(),
            scene_reloader.request_sender(),
            initial_camera,
        );

        Ok(AppState {
            window,
            render_controller,
            gui,
            _shader_reloader: shader_reloader,
            _scene_reloader: scene_reloader,
            minimized: false,
            next_repaint: Instant::now(),
        })
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let state = self
                .init(event_loop)
                .expect("failed to initialize renderer");
            self.state = Some(state);
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if state.minimized {
            event_loop.set_control_flow(ControlFlow::Wait);
            return;
        }
        if Instant::now() >= state.next_repaint {
            state.window.request_redraw();
            // RedrawRequested reschedules precisely; this only stops re-requests
            // while the redraw is still queued.
            state.next_repaint = Instant::now() + Duration::from_millis(100);
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(state.next_repaint));
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        let egui_repaint = state.gui.handle_event(&state.window, &event);

        match event {
            WindowEvent::RedrawRequested => {
                let outcome = state.gui.run_frame(&state.window);
                // Held camera keys produce no window events, so poll at ~250 Hz
                // while the pose is changing. 100 ms cap keeps the perf panel live.
                let delay = if outcome.camera_active {
                    Duration::from_millis(4)
                } else {
                    outcome.repaint_delay.min(Duration::from_millis(100))
                };
                state.next_repaint = Instant::now() + delay;
            }
            WindowEvent::Resized(size) => {
                if size.width == 0 || size.height == 0 {
                    if !state.minimized {
                        state.minimized = true;
                        state.render_controller.pause();
                    }
                } else {
                    state.minimized = false;
                    state.render_controller.resize(size.width, size.height);
                    state.render_controller.resume();
                }
            }
            WindowEvent::CloseRequested => {
                state.render_controller.shutdown();
                event_loop.exit();
            }
            _ => {
                if egui_repaint {
                    state.window.request_redraw();
                }
            }
        }
    }
}

fn main() -> Result<()> {
    pretty_env_logger::init();

    let scene_path = env::args()
        .nth(1)
        .unwrap_or_else(|| "./scenes/nice/lego_bulldozer.yaml".into());
    let scene = Scene::from_new(&scene_path)?;

    let event_loop = EventLoop::new()?;
    let mut app = App {
        scene: Some(scene),
        scene_path: scene_path.into(),
        state: None,
    };
    event_loop.run_app(&mut app)?;

    Ok(())
}
