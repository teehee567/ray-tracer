use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use std::{fmt, fs};

use crossbeam_channel::{Receiver, Sender, bounded};
use notify_debouncer_mini::notify::{RecommendedWatcher, RecursiveMode};
use notify_debouncer_mini::{DebounceEventResult, Debouncer, new_debouncer};

use crate::app::render_controller::RenderCommand;
use crate::gui::PushGui;
use crate::vulkan::PtShaderSet;

/// Freshly compiled path tracer kernels on their way to the render thread.
#[derive(Clone)]
pub struct ShaderBlob(pub Arc<PtShaderSet>);

impl fmt::Debug for ShaderBlob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = &self.0;
        let total = s.mega.len()
            + s.raygen.len()
            + s.intersect.len()
            + s.shade.len()
            + s.shadow.len()
            + s.accumulate.len()
            + s.lut_bake.len();
        write!(f, "ShaderBlob({total} bytes, 7 kernels)")
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ReloadRequest {
    Manual,
    FileChanged,
}

/// Hot reload for the path tracer compute shader: watches `src/shaders`, runs
/// the project's full shader build off-thread, then hands the newly generated
/// `out/pt_mega.spv` to the render thread. Compile errors go to the GUI. The
/// embedded SPIR-V from build time remains the startup pipeline; this only
/// swaps it afterwards.
pub struct ShaderReloader {
    request_tx: Sender<ReloadRequest>,
    // Kept alive for the lifetime of the app; dropping stops the watcher.
    _debouncer: Option<Debouncer<RecommendedWatcher>>,
}

impl ShaderReloader {
    pub fn spawn(command_tx: Sender<RenderCommand>, gui_tx: Sender<PushGui>) -> Self {
        let (request_tx, request_rx) = bounded::<ReloadRequest>(16);

        let shader_dir = find_shader_dir();
        let debouncer = shader_dir
            .as_deref()
            .and_then(|dir| start_watcher(dir, request_tx.clone()));

        // The worker exits when every request sender is dropped; no join
        // needed for an app-lifetime helper.
        let _ = thread::Builder::new()
            .name("shader-reload".into())
            .spawn(move || reload_worker(request_rx, shader_dir, command_tx, gui_tx));

        Self {
            request_tx,
            _debouncer: debouncer,
        }
    }

    pub fn request_sender(&self) -> Sender<ReloadRequest> {
        self.request_tx.clone()
    }
}

fn find_shader_dir() -> Option<PathBuf> {
    let candidates = [
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders"),
        PathBuf::from("./src/shaders"),
    ];
    let found = candidates
        .into_iter()
        .find(|dir| dir.join("main.comp").is_file());
    if found.is_none() {
        log::warn!("src/shaders not found; shader hot reload disabled");
    }
    found
}

fn start_watcher(
    dir: &Path,
    request_tx: Sender<ReloadRequest>,
) -> Option<Debouncer<RecommendedWatcher>> {
    let debouncer = new_debouncer(
        Duration::from_millis(300),
        move |result: DebounceEventResult| {
            let Ok(events) = result else { return };
            // Shader sources only; ignores the generated .spv files in `out`.
            let relevant = events.iter().any(|event| {
                matches!(
                    event.path.extension().and_then(|ext| ext.to_str()),
                    Some("comp" | "vert" | "frag" | "glsl" | "slang")
                )
            });
            if relevant {
                let _ = request_tx.try_send(ReloadRequest::FileChanged);
            }
        },
    );

    match debouncer {
        Ok(mut debouncer) => match debouncer.watcher().watch(dir, RecursiveMode::Recursive) {
            Ok(()) => Some(debouncer),
            Err(err) => {
                log::warn!(
                    "failed to watch {}: {err}; hot reload via button only",
                    dir.display()
                );
                None
            }
        },
        Err(err) => {
            log::warn!("failed to create shader watcher: {err}; hot reload via button only");
            None
        }
    }
}

fn reload_worker(
    request_rx: Receiver<ReloadRequest>,
    shader_dir: Option<PathBuf>,
    command_tx: Sender<RenderCommand>,
    gui_tx: Sender<PushGui>,
) {
    while let Ok(request) = request_rx.recv() {
        // coalesce a burst of requests into a single compile
        while request_rx.try_recv().is_ok() {}

        let Some(dir) = shader_dir.as_deref() else {
            let _ = gui_tx.try_send(PushGui::ShaderReload {
                error: Some("shader source directory not found".into()),
            });
            continue;
        };

        log::info!("recompiling all shaders ({request:?})");
        match compile_all_shaders(dir) {
            Ok(set) => {
                let _ = command_tx.send(RenderCommand::ReloadShader(ShaderBlob(Arc::new(set))));
            }
            Err(err) => {
                log::warn!("shader compile failed:\n{err}");
                let _ = gui_tx.try_send(PushGui::ShaderReload { error: Some(err) });
            }
        }
    }
}

fn compile_all_shaders(shader_dir: &Path) -> Result<PtShaderSet, String> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    #[cfg(target_os = "windows")]
    let mut command = {
        let mut command = Command::new("cmd");
        command
            .arg("/C")
            .arg(shader_dir.join("compile_shaders.bat"));
        command
    };

    #[cfg(not(target_os = "windows"))]
    let mut command = {
        let mut command = Command::new("sh");
        command.arg(shader_dir.join("compile_shaders.sh"));
        command
    };

    let output = command
        .current_dir(manifest_dir)
        .output()
        .map_err(|err| format!("failed to run shader compile script: {err}"))?;

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{stdout}{stderr}"));
    }

    let read = |name: &str| read_spv(&shader_dir.join("out").join(name));
    // HW ray-query variants are optional: a missing file degrades the reload
    // to software-only instead of failing it
    let read_opt = |name: &str| match read_spv(&shader_dir.join("out").join(name)) {
        Ok(spv) => Some(spv),
        Err(err) => {
            log::warn!("{err}; hardware ray-query variant skipped");
            None
        }
    };
    Ok(PtShaderSet {
        mega: read("pt_mega.spv")?,
        raygen: read("pt_raygen.spv")?,
        intersect: read("pt_intersect.spv")?,
        shade: read("pt_shade.spv")?,
        shadow: read("pt_shadow.spv")?,
        accumulate: read("pt_accumulate.spv")?,
        lut_bake: read("pt_lut_bake.spv")?,
        restir_temporal: read("pt_restir_di_temporal.spv")?,
        restir_spatial: read("pt_restir_di_spatial.spv")?,
        restir_gi_temporal: read("pt_restir_gi_temporal.spv")?,
        restir_gi_spatial: read("pt_restir_gi_spatial.spv")?,
        restir_gi_resolve: read("pt_restir_gi_resolve.spv")?,
        intersect_hw: read_opt("pt_intersect_hw.spv"),
        shadow_hw: read_opt("pt_shadow_hw.spv"),
        restir_temporal_hw: read_opt("pt_restir_di_temporal_hw.spv"),
        restir_gi_resolve_hw: read_opt("pt_restir_gi_resolve_hw.spv"),
    })
}

fn read_spv(path: &Path) -> Result<Vec<u8>, String> {
    let spv =
        fs::read(path).map_err(|err| format!("failed to read {}: {err}", path.display()))?;

    // guard before the bytes ever reach vkCreateShaderModule
    let valid = spv.len() >= 4 && spv.len() % 4 == 0 && spv[..4] == 0x0723_0203u32.to_le_bytes();
    if !valid {
        return Err(format!(
            "shader build produced invalid SPIR-V at {}",
            path.display()
        ));
    }
    Ok(spv)
}
