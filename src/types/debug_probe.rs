//! Per-pixel debug probe record — the host mirror of `debug.slang`.
//!
//! One `DebugTrace` lives at descriptor set 0 binding 13 (set 0 because the
//! megakernel's pipeline layout is set-0-only, and both backends must be able
//! to write the same record). A kernel writes it only when
//! `cam.debug_flags & DBG_PROBE` and `slot == cam.debug_pixel`, so at most one
//! thread per dispatch touches it and no atomics are needed.
//!
//! The record is fixed-stride and indexed by bounce, not appended: the
//! megakernel writes `bounces[b]` from its loop counter and the wavefront
//! kernels write `bounces[pt_push.bounce]`, which stays valid across the
//! intersect -> shade -> shadow dispatches of one bounce. Both backends
//! therefore produce structurally identical records, which is what makes an
//! A/B diff a straight field-by-field comparison.
//!
//! Layout is hand-matched to a scalar Slang struct, so this uses plain `f32` /
//! `u32` with visible padding rather than the `Af32` / `AVec3` wrappers. Do not
//! reorder fields — `debug.slang` mirrors this byte for byte, and the only
//! things standing between the two are the `size_of` assert at the bottom and
//! the `magic` / `sentinel` self-checks.

/// Kept equal to `vulkan::MAX_BOUNCES` by an assert on the vulkan side —
/// declared locally so `types` stays below `vulkan` in the module order.
pub const DEBUG_MAX_BOUNCES: usize = 32;

/// `header.magic` — bumped whenever the layout changes, so a stale shader
/// binary is rejected instead of being read as garbage.
pub const DEBUG_MAGIC: u32 = 0x0DEB_0001;
/// Written into the last field of the last bounce; catches a stride mismatch
/// that `magic` alone (at offset 0) would miss.
pub const DEBUG_SENTINEL: u32 = 0xB0FF_1E5E;

pub const DEBUG_BACKEND_WAVEFRONT: u32 = 0;
pub const DEBUG_BACKEND_MEGA: u32 = 1;

// cam.debug_flags bits
pub const DBG_PROBE: u32 = 1 << 0;
pub const DBG_FURNACE: u32 = 1 << 1;
pub const DBG_FREEZE_FRAME: u32 = 1 << 2;

// header.config bits — the estimator configuration the trace was captured under
pub const DBG_CFG_RESTIR_DI: u32 = 1 << 0;
pub const DBG_CFG_RESTIR_GI: u32 = 1 << 1;
pub const DBG_CFG_UNBIASED: u32 = 1 << 2;
pub const DBG_CFG_HW_RQ: u32 = 1 << 3;
pub const DBG_CFG_LUTS: u32 = 1 << 4;
pub const DBG_CFG_SSS_WALK: u32 = 1 << 5;

// DebugBounce::stage_mask bits — which kernel/branch actually ran for this
// bounce. This is how the megakernel silently skipping media/SSS becomes
// visible rather than just showing up as a brightness difference.
pub const DBG_STAGE_INTERSECT: u32 = 1 << 0;
pub const DBG_STAGE_SHADE_SURFACE: u32 = 1 << 1;
pub const DBG_STAGE_SHADE_MISS: u32 = 1 << 2;
pub const DBG_STAGE_NEE: u32 = 1 << 3;
pub const DBG_STAGE_RESTIR_DI: u32 = 1 << 4;
pub const DBG_STAGE_SHADOW: u32 = 1 << 5;
pub const DBG_STAGE_BSDF: u32 = 1 << 6;
pub const DBG_STAGE_MEDIUM: u32 = 1 << 7;
pub const DBG_STAGE_SSS_WALK: u32 = 1 << 8;
pub const DBG_STAGE_RR_KILL: u32 = 1 << 9;
pub const DBG_STAGE_ABSORBED: u32 = 1 << 10;

pub const DEBUG_INVALID_INDEX: u32 = u32::MAX;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct DebugBounce {
    // --- ray + intersect ---------------------------------------------- 48 B
    pub ray_origin: [f32; 3],
    pub hit_t: f32,
    pub ray_dir: [f32; 3],
    /// `DEBUG_INVALID_INDEX` = miss.
    pub tri_index: u32,
    pub bary: [f32; 2],
    pub media: u32,
    pub stage_mask: u32,

    // --- surface ------------------------------------------------------- 48 B
    pub hit_pos: [f32; 3],
    pub mat_id: u32,
    pub normal_shade: [f32; 3],
    pub _p0: f32,
    pub normal_ff: [f32; 3],
    pub backface: u32,

    // --- resolved OpenPBR params --------------------------------------- 64 B
    // Post-adapter, post-texture. The material buffer is still the legacy
    // Disney parameterisation (types::material) while shading is OpenPBR, so
    // this is where "the material is wrong" actually becomes answerable.
    pub base_color: [f32; 3],
    pub base_metalness: f32,
    pub spec_color: [f32; 3],
    pub spec_roughness: f32,
    pub spec_ior: f32,
    pub transmission_weight: f32,
    pub subsurface_weight: f32,
    pub coat_weight: f32,
    pub fuzz_weight: f32,
    pub geometry_opacity: f32,
    pub thin_walled: u32,
    pub _p1: u32,

    // --- emitter hit + MIS --------------------------------------------- 32 B
    // `emit_light_pdf` > 0 on a triangle that sample_lights would have
    // rejected is the signature of the lights.slang sample/pdf asymmetry.
    pub emitted: [f32; 3],
    pub emit_mis_w: f32,
    pub emit_light_pdf: f32,
    pub prev_pdf: f32,
    pub _p2: [u32; 2],

    // --- direct lighting ----------------------------------------------- 80 B
    pub nee_dir: [f32; 3],
    pub nee_dist: f32,
    pub nee_radiance: [f32; 3],
    pub nee_pdf: f32,
    pub nee_f: [f32; 3],
    pub nee_bsdf_pdf: f32,
    pub nee_contribution: [f32; 3],
    pub nee_mis_w: f32,
    pub nee_light_ref: u32,
    pub nee_kind: u32,
    /// Written by the shadow kernel (wavefront) or inline (mega). Disagreement
    /// here between HW and SW traversal is the fake-glass passthrough split.
    pub nee_visible: u32,
    pub nee_is_delta: u32,

    // --- BSDF continuation ---------------------------------------------- 48 B
    pub bsdf_wi: [f32; 3],
    pub bsdf_pdf: f32,
    pub bsdf_f: [f32; 3],
    pub rr_p: f32,
    pub lobe: u32,
    pub event: u32,
    pub is_delta: u32,
    pub _p3: u32,

    // --- path state ------------------------------------------------------ 32 B
    pub beta_in: [f32; 3],
    pub _p4: f32,
    pub beta_out: [f32; 3],
    /// Only the final bounce carries `DEBUG_SENTINEL`; see the stride check in
    /// `DebugTrace::validate`.
    pub sentinel: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DebugHeader {
    pub magic: u32,
    pub frame: u32,
    pub pixel_x: u32,
    pub pixel_y: u32,
    pub backend: u32,
    /// `DBG_CFG_*` bits.
    pub config: u32,
    pub max_bounces: u32,
    pub bounces_reached: u32,

    /// Path radiance before the firefly clamp.
    pub radiance: [f32; 3],
    pub clamped: u32,
    pub accum_rgb: [f32; 3],
    pub _p0: f32,
    pub framebuf_rgb: [f32; 3],
    pub _p1: f32,

    // ReSTIR DI reservoir state after each reuse pass (bounce 0 only).
    pub restir_t_m: f32,
    pub restir_t_w: f32,
    pub restir_t_phat: f32,
    pub restir_t_ref: u32,
    pub restir_s_m: f32,
    pub restir_s_w: f32,
    pub restir_s_phat: f32,
    pub restir_s_ref: u32,

    /// Queue occupancy per bounce; wavefront only (mega leaves this zeroed).
    pub queue_count: [u32; DEBUG_MAX_BOUNCES],
}

impl Default for DebugHeader {
    fn default() -> Self {
        // [u32; 32] has no Default impl, so this can't be derived.
        Self {
            magic: 0,
            frame: 0,
            pixel_x: 0,
            pixel_y: 0,
            backend: 0,
            config: 0,
            max_bounces: 0,
            bounces_reached: 0,
            radiance: [0.0; 3],
            clamped: 0,
            accum_rgb: [0.0; 3],
            _p0: 0.0,
            framebuf_rgb: [0.0; 3],
            _p1: 0.0,
            restir_t_m: 0.0,
            restir_t_w: 0.0,
            restir_t_phat: 0.0,
            restir_t_ref: 0,
            restir_s_m: 0.0,
            restir_s_w: 0.0,
            restir_s_phat: 0.0,
            restir_s_ref: 0,
            queue_count: [0; DEBUG_MAX_BOUNCES],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct DebugTrace {
    pub header: DebugHeader,
    pub bounces: [DebugBounce; DEBUG_MAX_BOUNCES],
}

impl Default for DebugTrace {
    fn default() -> Self {
        Self {
            header: DebugHeader::default(),
            bounces: [DebugBounce::default(); DEBUG_MAX_BOUNCES],
        }
    }
}

impl DebugTrace {
    /// Reject a record the shader never wrote, or one whose stride disagrees
    /// with ours. `magic` sits at offset 0 and `sentinel` in the last field of
    /// the last bounce, so together they bracket the whole struct: a stride
    /// mismatch moves the sentinel out from under us even though `magic` still
    /// reads correctly.
    pub fn validate(&self) -> bool {
        self.header.magic == DEBUG_MAGIC
            && self.bounces[DEBUG_MAX_BOUNCES - 1].sentinel == DEBUG_SENTINEL
    }

    /// Bounces the path actually reached, clamped to the array.
    pub fn live_bounces(&self) -> &[DebugBounce] {
        let n = (self.header.bounces_reached as usize).min(DEBUG_MAX_BOUNCES);
        &self.bounces[..n]
    }

    pub fn backend_name(&self) -> &'static str {
        match self.header.backend {
            DEBUG_BACKEND_MEGA => "MEGA",
            _ => "WAVEFRONT",
        }
    }
}

// The Rust <-> Slang mirrors in this project are hand-maintained with no
// runtime link (see layouts.slang). These are the compile-time half of the
// guard; the sentinel above is the runtime half.
const _: () = assert!(std::mem::size_of::<DebugBounce>() == 352);
const _: () = assert!(std::mem::size_of::<DebugHeader>() == 112 + 4 * DEBUG_MAX_BOUNCES);
const _: () = assert!(
    std::mem::size_of::<DebugTrace>()
        == std::mem::size_of::<DebugHeader>() + 352 * DEBUG_MAX_BOUNCES
);
