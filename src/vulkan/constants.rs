use vulkanalia::{Version, vk};

pub const VALIDATION_LAYER: vk::ExtensionName =
    vk::ExtensionName::from_bytes(b"VK_LAYER_KHRONOS_validation");

/// Validation defaults to on in debug builds only; flip this to force it on/off.
pub const VALIDATION_ENABLED: bool = cfg!(debug_assertions);

/// Synchronization validation (only takes effect when validation is enabled).
pub const VALIDATION_SYNC: bool = true;

/// Best-practices validation (only takes effect when validation is enabled).
pub const VALIDATION_BEST_PRACTICES: bool = true;

/// Include INFO/VERBOSE severities in the debug messenger (per-call CPU cost).
pub const VALIDATION_VERBOSE: bool = false;

// mutually exclusive to printf
// has gpu overhead, off for now
pub const VALIDATION_GPU_ASSISTED: bool = false;

pub const VALIDATION_DEBUG_PRINTF: bool = false;

pub const DEVICE_EXTENSIONS: &[vk::ExtensionName] = &[
    vk::KHR_SWAPCHAIN_EXTENSION.name,
    vk::KHR_SHADER_NON_SEMANTIC_INFO_EXTENSION.name,
];

/// Optional hardware ray-query set: enabled together when the device supports
/// all of them (plus the accelerationStructure/rayQuery/bufferDeviceAddress
/// features); see VulkanContext::ray_query_supported.
pub const RAY_QUERY_EXTENSIONS: &[vk::ExtensionName] = &[
    vk::KHR_ACCELERATION_STRUCTURE_EXTENSION.name,
    vk::KHR_RAY_QUERY_EXTENSION.name,
    vk::KHR_DEFERRED_HOST_OPERATIONS_EXTENSION.name,
];

pub const PORTABILITY_MACOS_VERSION: Version = Version::new(1, 3, 216);
pub const TILE_SIZE: u32 = 8;
pub const OFFSCREEN_FRAME_COUNT: usize = 3;
