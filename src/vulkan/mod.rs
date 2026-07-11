//! The Vulkan backend. The rest of the crate interacts with it solely
//! through [`VulkanRenderer`], [`OFFSCREEN_FRAME_COUNT`] and the plain-bytes
//! [`PtShaderSet`]; no vulkanalia types escape this module.

pub mod constants;
pub mod core;
mod gui_renderer;
mod heatmap_renderer;
mod path_tracer;
mod present;
mod renderer;
mod utils;

pub use constants::OFFSCREEN_FRAME_COUNT;
pub use path_tracer::{MAX_BOUNCES, PtShaderSet};
pub use renderer::VulkanRenderer;
pub use utils::stage_timer::StageBreakdown;
