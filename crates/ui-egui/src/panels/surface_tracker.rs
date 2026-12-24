//! The Tracker panel's Surface section (pin a layer to the surface under a selected mask) and the
//! grid the viewer draws on the tracked surface. Everything goes through `track.*` commands.

use effectcraft_engine::geom::{Mat3, vec2 as gv2};
use effectcraft_engine::project::{Comp, GroupKind, LayerId, MaskMode, Uid};
use effectcraft_engine::surface_track::SURFACE_PIN;
use effectcraft_engine::time::Tick;
use effectcraft_engine::track::surface::{FrameSolution, FrameStatus};
use egui::{Align2, Color32, Pos2, Rect, Stroke, StrokeKind, pos2, vec2};
use serde_json::json;

use super::camera_tracker_ui::run;
use super::viewer::ViewerMap;
use crate::i18n::tr;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// Whether `target` carries the Corner Pin a surface track wrote (found by name, so a reopened
/// project still has it).
fn has_pin(comp: &Comp, target: LayerId) -> bool {
    comp.layer(target).and_then(|l| l.effects()).is_some_and(|fx| fx.groups().any(|g| g.name == SURFACE_PIN))
}

/// The frames of the last run, when it still belongs to `layer` of the active comp.
fn last_frames<'a>(app: &'a EffectcraftApp, comp: &Comp, layer: LayerId) -> Option<(&'a [f64], &'a [FrameSolution])> {
    let r = app.session.surface_last.as_ref()?;
    let here = Some(r.comp) == app.session.state.active_comp.map(|c| c.0) && r.layer == layer.0 && has_pin(comp, LayerId(r.target));
    here.then_some((&r.times[..], &r.track.frames[..]))
}

fn kind_color(s: FrameStatus, t: &Tokens) -> Color32 {
    match s {
        FrameStatus::Reference | FrameStatus::Tracked | FrameStatus::Recovered => t.accent,
        FrameStatus::Weak | FrameStatus::Interpolated => t.warning,
        FrameStatus::Lost | FrameStatus::Cut => t.danger,
    }
}

pub(super) fn section(app: &mut EffectcraftApp, ui: &mut egui::Ui, p: &egui::Painter, rect: Rect, mut y: f32, layer: LayerId, mask: Uid) -> f32 {
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let Some(comp) = app.session.active_comp_arc() else { return y };
    let x0 = rect.min.x + 10.0;
    let w = (rect.width() - 20.0).max(120.0);
    let field_x = x0 + 100.0;
    let field_w = (w - 100.0).max(80.0);
    let line = |y: f32, text: &str, col: Color32| {
        p.text(pos2(x0, y), Align2::LEFT_CENTER, text, Tokens::ui(11.0), col);
    };

    p.line_segment([pos2(x0, y), pos2(x0 + w, y)], Stroke::new(1.0, t.separator));
    y += 8.0;
    p.text(pos2(x0, y + 10.0), Align2::LEFT_CENTER, tr("Surface Pin:"), Tokens::ui(12.0), t.text_dim);
    let targets: Vec<(LayerId, String)> = comp.layers.iter().filter(|l| l.id != layer).map(|l| (l.id, l.name.clone())).collect();
    let exists = |id: LayerId| targets.iter().any(|(l, _)| *l == id);
    let target =
        app.ui.tracker_surface_target.map(LayerId).filter(|&l| exists(l)).or_else(|| targets.iter().find(|(l, _)| has_pin(&comp, *l)).map(|(l, _)| *l));
    let name = target.and_then(|id| targets.iter().find(|(l, _)| *l == id)).map(|(_, n)| n.clone()).unwrap_or_else(|| tr("Choose a layer").to_string());
    let dd = Rect::from_min_size(pos2(field_x, y), vec2(field_w, 20.0));
    let did = egui::Id::unique("tracker-surface-target-dd");
    if widgets::dropdown(ui, dd, &name, &t, did).clicked() {
        widgets::open_popup(ui, did);
    }
    app.auto.add("tracker.surface.target", dd, "Surface Pin");
    let labels: Vec<String> = targets.iter().map(|(_, n)| n.clone()).collect();
    if let Some(i) = widgets::popup_menu(ui, did, dd.left_bottom(), &labels, targets.iter().position(|(l, _)| Some(*l) == target))
        && let Some((l, _)) = targets.get(i)
    {
        app.ui.tracker_surface_target = Some(l.0);
    }
    y += 28.0;

    let running = app.session.is_surface_tracking();
    let busy = app.session.is_tracking() || app.session.is_mask_tracking();
    let text = if running { tr("Stop") } else { tr("Track Surface") }.to_string();
    let r = Rect::from_min_size(pos2(field_x, y), vec2(field_w.min(180.0), 22.0));
    let enabled = running || (target.is_some() && !busy);
    app.auto.add("tracker.surface.track", r, &text);
    let resp = ui.add_enabled_ui(enabled, |ui| widgets::text_button(ui, r, &text, false, &t, egui::Id::unique("tracker.surface.track"))).inner;
    if !enabled {
        p.rect_filled(r, r.height() / 2.0, t.field_bg);
        p.text(r.center(), Align2::CENTER_CENTER, &text, Tokens::medium(12.0), t.text_faint);
    }
    if resp.clicked() {
        if running {
            run(app, &ctx, "track.stop", json!({}));
        } else if let Some(target) = target {
            let update = has_pin(&comp, target);
            run(app, &ctx, "track.surface", json!({"layer": layer.0, "target": target.0, "mask": mask, "corners": "target", "update": update}));
        }
    }
    y += 32.0;
    if target.is_some_and(|id| has_pin(&comp, id)) {
        line(y, tr("Re-run replaces the pin keys. Undo restores."), t.text_faint);
        y += 16.0;
    }

    let mode = comp.layer(layer).and_then(|l| l.masks()).and_then(|m| m.groups().find(|g| g.uid == mask)).map(|g| g.kind.clone());
    if matches!(mode, Some(GroupKind::Mask { mode, .. }) if mode != MaskMode::None) {
        line(y, tr("Set this mask's mode to None."), t.warning);
        y += 16.0;
    }

    status(app, p, &comp, layer, rect, y);
    // The tallest status is three lines.
    y + 44.0
}

/// The status under the controls: the running track's progress, its error, or the last run's frame counts.
fn status(app: &mut EffectcraftApp, p: &egui::Painter, comp: &Comp, layer: LayerId, rect: Rect, y: f32) {
    let t = app.tokens;
    let running = app.session.is_surface_tracking();
    let x0 = rect.min.x + 10.0;
    let w = (rect.width() - 20.0).max(120.0);
    let line = |y: f32, text: &str, col: Color32| {
        p.text(pos2(x0, y), Align2::LEFT_CENTER, text, Tokens::ui(11.0), col);
    };
    if let Some(pr) = app.session.surface_progress().filter(|_| running) {
        let bar = Rect::from_min_size(pos2(x0, y), vec2(w, 6.0));
        p.rect_filled(bar, 3.0, t.field_bg);
        let f = if pr.total > 0 { pr.done as f32 / pr.total as f32 } else { 0.0 };
        p.rect_filled(Rect::from_min_size(bar.min, vec2(w * f.clamp(0.0, 1.0), 6.0)), 3.0, t.accent);
        app.auto.add("tracker.surface.progress", bar, "Surface tracking progress");
        line(y + 18.0, &format!("{} {} / {}", tr("Tracking surface"), pr.done, pr.total), t.text_dim);
        p.ctx().request_repaint_after(std::time::Duration::from_millis(50));
    } else if let Some(e) = &app.session.surface_error {
        line(y + 8.0, &format!("{} {e}", tr("Surface track failed:")), t.danger);
    } else if let Some((_, frames)) = last_frames(app, comp, layer) {
        // One slice per frame, then the same in words so colour is not the only signal.
        let bar = Rect::from_min_size(pos2(x0, y), vec2(w, 8.0));
        let step = w / frames.len().max(1) as f32;
        for (i, f) in frames.iter().enumerate() {
            let r = Rect::from_min_size(pos2(x0 + i as f32 * step, y), vec2(step.max(1.0), 8.0));
            p.rect_filled(r.intersect(bar), 0.0, kind_color(f.status, &t));
        }
        p.rect_stroke(bar, 0.0, Stroke::new(1.0, t.field_border), StrokeKind::Outside);
        let count = |k: &[FrameStatus]| frames.iter().filter(|f| k.contains(&f.status)).count();
        let summary = format!(
            "{} {} · {} {} · {} {} · {} {}",
            tr("Tracked"),
            count(&[FrameStatus::Reference, FrameStatus::Tracked, FrameStatus::Recovered]),
            tr("Weak"),
            count(&[FrameStatus::Weak]),
            tr("Guessed"),
            count(&[FrameStatus::Interpolated]),
            tr("Lost"),
            count(&[FrameStatus::Lost, FrameStatus::Cut]),
        );
        app.auto.add("tracker.surface.summary", bar, &summary);
        line(y + 20.0, &summary, t.text_dim);
        line(y + 36.0, tr("Check the grid on the video."), t.text_faint);
    } else {
        line(y + 8.0, tr("Put the layer on the surface, on this frame, then track."), t.text_faint);
    }
}

/// The layer whose tracked surface the viewer should draw: the last run's, while that layer or
/// the pinned one is selected.
pub(super) fn grid_layer(app: &EffectcraftApp, comp: &Comp, selected: &[LayerId]) -> Option<LayerId> {
    let r = app.session.surface_last.as_ref()?;
    let (layer, target) = (LayerId(r.layer), LayerId(r.target));
    (selected.contains(&layer) || selected.contains(&target)).then_some(layer).filter(|&l| last_frames(app, comp, l).is_some())
}

/// A grid lying on the tracked surface at `time`: solid where the frame was tracked, dashed where
/// it is weak or guessed, only a dashed outline where the surface is lost. `m` maps layer pixels of
/// the tracked layer to comp pixels.
pub(super) fn draw_grid(app: &mut EffectcraftApp, painter: &egui::Painter, map: &ViewerMap, m: &Mat3, comp: &Comp, layer: LayerId, time: Tick) {
    let t = app.tokens;
    let Some((times, frames)) = last_frames(app, comp, layer) else { return };
    let half = comp.frame_duration().seconds() / 2.0;
    let Some(f) = times.iter().position(|s| (s - time.seconds()).abs() <= half).and_then(|i| frames.get(i)) else { return };
    let h = Mat3::square_to_quad(f.corners.map(|c| gv2(c[0], c[1])));
    let scr = |u: f64, v: f64| -> Pos2 {
        let c = m.apply(h.apply(gv2(u, v)));
        map.to_screen([c.x, c.y])
    };
    let lost = matches!(f.status, FrameStatus::Lost | FrameStatus::Cut);
    let solid = matches!(f.status, FrameStatus::Reference | FrameStatus::Tracked | FrameStatus::Recovered);
    let col = kind_color(f.status, &t);
    const CELLS: usize = 6;
    let mut lines = vec![];
    for i in 0..=CELLS {
        let k = i as f64 / CELLS as f64;
        if !lost || i == 0 || i == CELLS {
            lines.push([scr(k, 0.0), scr(k, 1.0)]);
            lines.push([scr(0.0, k), scr(1.0, k)]);
        }
    }
    for l in &lines {
        // A dark under-stroke keeps the grid readable on bright footage.
        if solid {
            painter.line_segment(*l, Stroke::new(3.0, Color32::from_black_alpha(160)));
            painter.line_segment(*l, Stroke::new(1.2, col));
        } else {
            painter.extend(egui::Shape::dashed_line(l, Stroke::new(1.6, col), 6.0, 5.0));
        }
    }
    let text = match f.status {
        FrameStatus::Lost | FrameStatus::Cut => tr("Surface lost"),
        FrameStatus::Weak => tr("Surface weak"),
        FrameStatus::Interpolated => tr("Surface guessed"),
        _ => tr("Surface"),
    };
    let at = scr(0.0, 0.0);
    painter.text(at + vec2(1.0, -3.0), Align2::LEFT_BOTTOM, text, Tokens::medium(12.0), Color32::BLACK);
    painter.text(at + vec2(0.0, -4.0), Align2::LEFT_BOTTOM, text, Tokens::medium(12.0), col);
    app.auto.add("viewer.surfaceGrid", Rect::from_two_pos(at, scr(1.0, 1.0)), text);
}
