//! Per-pixel debug probe UI: the per-bounce path table and the A/B diff.
//!
//! The diff is the point of the whole tool. Both backends seed from
//! `seed_rng(slot, cam.frame)`, so with the frame frozen and ReSTIR off they
//! draw the *same* random numbers for the same pixel — meaning a field-by-field
//! comparison of two captures is exact, not statistical. Any difference is a
//! real difference in the math, not sampling noise.

use egui::Color32;

use crate::types::{
    DBG_STAGE_ABSORBED, DBG_STAGE_BSDF, DBG_STAGE_INTERSECT, DBG_STAGE_MEDIUM, DBG_STAGE_NEE,
    DBG_STAGE_RESTIR_DI, DBG_STAGE_RR_KILL, DBG_STAGE_SHADE_MISS, DBG_STAGE_SHADE_SURFACE,
    DBG_STAGE_SHADOW, DBG_STAGE_SSS_WALK, DEBUG_INVALID_INDEX, DebugBounce, DebugTrace,
};

const DIFF_COLOR: Color32 = Color32::from_rgb(255, 130, 130);
/// Relative tolerance for "these two floats are the same number". Loose enough
/// to ignore reassociation in an -O2 shader, tight enough that a genuine
/// difference in the math shows up.
const DIFF_EPS: f32 = 1e-5;

fn lobe_name(lobe: u32) -> &'static str {
    match lobe {
        0 => "COAT",
        1 => "METAL",
        2 => "DIELEC",
        3 => "DIFF",
        4 => "FUZZ",
        5 => "SSS",
        6 => "none",
        7 => "PASSTHRU",
        _ => "?",
    }
}

fn event_name(event: u32) -> &'static str {
    match event {
        0 => "REFLECT",
        1 => "TRANSMIT_MEDIUM",
        2 => "TRANSMIT_SSS",
        3 => "PASSTHROUGH",
        _ => "?",
    }
}

/// Which kernels/branches ran, as a compact string. A megakernel trace missing
/// MEDIUM/SSS where a wavefront trace has them is the structural half of the
/// mega-vs-wavefront divergence, and this is where it's visible.
fn stage_names(mask: u32) -> String {
    const NAMES: [(u32, &str); 11] = [
        (DBG_STAGE_INTERSECT, "isect"),
        (DBG_STAGE_SHADE_SURFACE, "surf"),
        (DBG_STAGE_SHADE_MISS, "miss"),
        (DBG_STAGE_MEDIUM, "medium"),
        (DBG_STAGE_SSS_WALK, "sss"),
        (DBG_STAGE_RESTIR_DI, "restir"),
        (DBG_STAGE_NEE, "nee"),
        (DBG_STAGE_SHADOW, "shadow"),
        (DBG_STAGE_BSDF, "bsdf"),
        (DBG_STAGE_RR_KILL, "rr-kill"),
        (DBG_STAGE_ABSORBED, "absorbed"),
    ];
    let set: Vec<&str> = NAMES
        .iter()
        .filter(|(bit, _)| mask & bit != 0)
        .map(|(_, name)| *name)
        .collect();
    if set.is_empty() {
        "-".to_string()
    } else {
        set.join(" ")
    }
}

fn v3(v: [f32; 3]) -> String {
    format!("({:.4}, {:.4}, {:.4})", v[0], v[1], v[2])
}

fn idx(i: u32) -> String {
    if i == DEBUG_INVALID_INDEX {
        "-".to_string()
    } else {
        i.to_string()
    }
}

pub fn draw_probe(ui: &mut egui::Ui, trace: &DebugTrace) {
    let h = &trace.header;
    ui.label(format!(
        "{}  pixel ({}, {})  frame {}",
        trace.backend_name(),
        h.pixel_x,
        h.pixel_y,
        h.frame
    ));
    ui.label(format!(
        "radiance {}{}",
        v3(h.radiance),
        if h.clamped != 0 { "  [clamped]" } else { "" }
    ));
    ui.label(format!("accum {}", v3(h.accum_rgb)));
    ui.label(format!(
        "bounces {} / {}",
        h.bounces_reached, h.max_bounces
    ));

    if h.restir_t_m > 0.0 || h.restir_s_m > 0.0 {
        ui.label(format!(
            "ReSTIR DI  temporal M={:.1} W={:.4} p̂={:.4} ref={}",
            h.restir_t_m,
            h.restir_t_w,
            h.restir_t_phat,
            idx(h.restir_t_ref)
        ));
        ui.label(format!(
            "           spatial  M={:.1} W={:.4} p̂={:.4} ref={}",
            h.restir_s_m,
            h.restir_s_w,
            h.restir_s_phat,
            idx(h.restir_s_ref)
        ));
    }

    for (b, bounce) in trace.live_bounces().iter().enumerate() {
        egui::CollapsingHeader::new(format!(
            "b{}  {}  t={:.4}",
            b,
            if bounce.tri_index == DEBUG_INVALID_INDEX {
                "miss".to_string()
            } else {
                format!("tri {}", bounce.tri_index)
            },
            bounce.hit_t
        ))
        .default_open(b == 0)
        .show(ui, |ui| draw_bounce(ui, bounce));
    }
}

fn draw_bounce(ui: &mut egui::Ui, b: &DebugBounce) {
    ui.monospace(format!("stages  {}", stage_names(b.stage_mask)));
    ui.monospace(format!("ray     o{} d{}", v3(b.ray_origin), v3(b.ray_dir)));

    if b.tri_index == DEBUG_INVALID_INDEX {
        ui.monospace(format!(
            "env     Le{} mis {:.4} pdf {:.6}",
            v3(b.emitted),
            b.emit_mis_w,
            b.emit_light_pdf
        ));
        return;
    }

    ui.monospace(format!(
        "hit     {} mat {} {}",
        v3(b.hit_pos),
        idx(b.mat_id),
        if b.backface != 0 { "(backface)" } else { "" }
    ));
    // The resolved OpenPBR parameters, not the raw Disney material buffer —
    // the adapter between the two is where "the material is wrong" lives.
    ui.monospace(format!(
        "OpenPBR base{} metal {:.3} rough {:.3} ior {:.3}",
        v3(b.base_color),
        b.base_metalness,
        b.spec_roughness,
        b.spec_ior
    ));
    ui.monospace(format!(
        "        trans {:.3} sss {:.3} coat {:.3} fuzz {:.3} opacity {:.3}{}",
        b.transmission_weight,
        b.subsurface_weight,
        b.coat_weight,
        b.fuzz_weight,
        b.geometry_opacity,
        if b.thin_walled != 0 { " thin" } else { "" }
    ));

    if b.emit_light_pdf > 0.0 || b.emitted.iter().any(|&c| c > 0.0) {
        ui.monospace(format!(
            "emit    Le{} mis {:.4} lpdf {:.6} prev_pdf {:.6}",
            v3(b.emitted),
            b.emit_mis_w,
            b.emit_light_pdf,
            b.prev_pdf
        ));
    }

    if b.stage_mask & DBG_STAGE_NEE != 0 {
        ui.monospace(format!(
            "NEE     ref {} pdf {:.6} bsdf_pdf {:.6} mis {:.4}{}",
            idx(b.nee_light_ref),
            b.nee_pdf,
            b.nee_bsdf_pdf,
            b.nee_mis_w,
            if b.nee_is_delta != 0 { " delta" } else { "" }
        ));
        ui.monospace(format!(
            "        f{} Li{} vis {}",
            v3(b.nee_f),
            v3(b.nee_radiance),
            if b.nee_visible != 0 { "yes" } else { "no" }
        ));
        ui.monospace(format!("        contrib {}", v3(b.nee_contribution)));
    }

    if b.stage_mask & DBG_STAGE_BSDF != 0 {
        ui.monospace(format!(
            "BSDF    lobe {} event {} pdf {:.6}{}",
            lobe_name(b.lobe),
            event_name(b.event),
            b.bsdf_pdf,
            if b.is_delta != 0 { " delta" } else { "" }
        ));
        ui.monospace(format!("        f{} wi{}", v3(b.bsdf_f), v3(b.bsdf_wi)));
    }

    if b.rr_p > 0.0 {
        ui.monospace(format!("RR      p {:.4}", b.rr_p));
    }
    ui.monospace(format!(
        "beta    {} -> {}",
        v3(b.beta_in),
        v3(b.beta_out)
    ));
}

// --- A/B diff ---------------------------------------------------------------

enum Val {
    F(f32),
    U(u32),
    V3([f32; 3]),
}

impl Val {
    fn differs(&self, other: &Val) -> bool {
        fn f_ne(a: f32, b: f32) -> bool {
            if a.is_nan() != b.is_nan() {
                return true;
            }
            if a.is_nan() {
                return false;
            }
            let scale = a.abs().max(b.abs()).max(1.0);
            (a - b).abs() > DIFF_EPS * scale
        }
        match (self, other) {
            (Val::F(a), Val::F(b)) => f_ne(*a, *b),
            (Val::U(a), Val::U(b)) => a != b,
            (Val::V3(a), Val::V3(b)) => a.iter().zip(b).any(|(x, y)| f_ne(*x, *y)),
            _ => true,
        }
    }

    fn show(&self) -> String {
        match self {
            Val::F(v) => format!("{v:.6}"),
            Val::U(v) => idx(*v),
            Val::V3(v) => v3(*v),
        }
    }
}

fn bounce_fields(b: &DebugBounce) -> Vec<(&'static str, Val)> {
    vec![
        ("stage_mask", Val::U(b.stage_mask)),
        ("tri_index", Val::U(b.tri_index)),
        ("hit_t", Val::F(b.hit_t)),
        ("ray_origin", Val::V3(b.ray_origin)),
        ("ray_dir", Val::V3(b.ray_dir)),
        ("hit_pos", Val::V3(b.hit_pos)),
        ("mat_id", Val::U(b.mat_id)),
        ("normal_shade", Val::V3(b.normal_shade)),
        ("base_color", Val::V3(b.base_color)),
        ("base_metalness", Val::F(b.base_metalness)),
        ("spec_color", Val::V3(b.spec_color)),
        ("spec_roughness", Val::F(b.spec_roughness)),
        ("spec_ior", Val::F(b.spec_ior)),
        ("transmission_weight", Val::F(b.transmission_weight)),
        ("subsurface_weight", Val::F(b.subsurface_weight)),
        ("coat_weight", Val::F(b.coat_weight)),
        ("fuzz_weight", Val::F(b.fuzz_weight)),
        ("geometry_opacity", Val::F(b.geometry_opacity)),
        ("emitted", Val::V3(b.emitted)),
        ("emit_mis_w", Val::F(b.emit_mis_w)),
        ("emit_light_pdf", Val::F(b.emit_light_pdf)),
        ("prev_pdf", Val::F(b.prev_pdf)),
        ("nee_light_ref", Val::U(b.nee_light_ref)),
        ("nee_pdf", Val::F(b.nee_pdf)),
        ("nee_f", Val::V3(b.nee_f)),
        ("nee_bsdf_pdf", Val::F(b.nee_bsdf_pdf)),
        ("nee_mis_w", Val::F(b.nee_mis_w)),
        ("nee_visible", Val::U(b.nee_visible)),
        ("nee_contribution", Val::V3(b.nee_contribution)),
        ("lobe", Val::U(b.lobe)),
        ("event", Val::U(b.event)),
        ("bsdf_f", Val::V3(b.bsdf_f)),
        ("bsdf_pdf", Val::F(b.bsdf_pdf)),
        ("bsdf_wi", Val::V3(b.bsdf_wi)),
        ("rr_p", Val::F(b.rr_p)),
        ("beta_in", Val::V3(b.beta_in)),
        ("beta_out", Val::V3(b.beta_out)),
    ]
}

fn header_fields(t: &DebugTrace) -> Vec<(&'static str, Val)> {
    let h = &t.header;
    vec![
        ("backend", Val::U(h.backend)),
        ("frame", Val::U(h.frame)),
        ("config", Val::U(h.config)),
        ("bounces_reached", Val::U(h.bounces_reached)),
        ("radiance", Val::V3(h.radiance)),
        ("clamped", Val::U(h.clamped)),
        ("restir_t_w", Val::F(h.restir_t_w)),
        ("restir_t_phat", Val::F(h.restir_t_phat)),
        ("restir_s_w", Val::F(h.restir_s_w)),
        ("restir_s_phat", Val::F(h.restir_s_phat)),
    ]
}

fn diff_rows(ui: &mut egui::Ui, rows: Vec<(&'static str, Val)>, b: Vec<(&str, Val)>, all: bool) {
    for ((name, va), (_, vb)) in rows.iter().zip(b.iter()) {
        let differs = va.differs(vb);
        if !differs && !all {
            continue;
        }
        let text = format!("{:<20} {:>14} | {:<14}", name, va.show(), vb.show());
        if differs {
            ui.colored_label(DIFF_COLOR, egui::RichText::new(text).monospace());
        } else {
            ui.monospace(text);
        }
    }
}

pub fn draw_diff(ui: &mut egui::Ui, a: &DebugTrace, b: &DebugTrace, show_all: bool) {
    if a.header.pixel_x != b.header.pixel_x || a.header.pixel_y != b.header.pixel_y {
        ui.colored_label(DIFF_COLOR, "A and B are different pixels — not comparable.");
        return;
    }
    if a.header.frame != b.header.frame {
        ui.colored_label(
            DIFF_COLOR,
            "A and B are different frames: the samplers diverge, so field \
             differences below are sampling noise, not bugs. Enable \"Freeze \
             frame\" before capturing.",
        );
    }

    ui.monospace(format!(
        "{:<20} {:>14} | {:<14}",
        "", a.backend_name(), b.backend_name()
    ));
    ui.separator();
    ui.monospace("header");
    diff_rows(ui, header_fields(a), header_fields(b), show_all);

    let n = (a.header.bounces_reached.max(b.header.bounces_reached) as usize)
        .min(a.bounces.len());
    for i in 0..n {
        ui.separator();
        ui.monospace(format!("bounce {i}"));
        diff_rows(
            ui,
            bounce_fields(&a.bounces[i]),
            bounce_fields(&b.bounces[i]),
            show_all,
        );
    }
}
