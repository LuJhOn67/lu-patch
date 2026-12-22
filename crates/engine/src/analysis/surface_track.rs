//! Planar Surface tracking (`track.surface`): follow one wall, floor or sign through the shot
//! and pin a target layer to it with a keyed Corner Pin.
//!
//! The user draws a tracking polygon on a reference frame and four target corners (on the same
//! surface, but free of the polygon). The algorithm is `effectcraft_track::surface`: every frame
//! is matched to a reference, lost frames are flagged and the wall is found again after them.
//! Frames are the layer's raw source pixels (before text and effects), so nothing printed on top
//! is tracked twice.
//!
//! Analysis runs on a thread like the mask track (progress, cancel, `wait`). Its result only
//! exists as a whole (a gap is filled from both sides), so the Corner Pin keys are written when
//! the job finishes, in the one undo step recorded at the start. The last result stays in the
//! session (`surface_last`) for `track.surfaceExport`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::{Comp, ItemId, Layer, LayerId, Project, PropGroup, Uid};
use effectcraft_render::{EvalCtx, ExprHost, FootageSource, LayerCache, Renderer};
use effectcraft_time::Tick;
use effectcraft_track::surface::{FrameStatus, SurfaceOptions, SurfaceSetup, SurfaceTrack, track_surface};
use serde::Serialize;

use crate::analysis::job::{Job, Shared};
use crate::tracking::{TrackProgress, apply_m, key, lock, source_frame};
use crate::{Event, Session};

/// What the job writes when it ends.
pub struct SurfaceInfo {
    pub target: LayerId,
    /// Comp times of the analysed frames; frame `i` of the track is `times[i]`.
    pub times: Vec<Tick>,
    /// Also key the target's Opacity to 0 on frames where the wall is not trustworthy.
    pub hide_lost: bool,
    /// Update: the Corner Pin of an earlier run, whose keys inside the analysed range are replaced
    /// (the rest of the shot stays as it was). `None` adds a new Corner Pin.
    pub update: Option<Uid>,
}

/// Name of the Corner Pin a surface track adds. A second run finds it and refuses to stack another.
pub const SURFACE_PIN: &str = "Surface Corner Pin";

/// The Corner Pin a surface track wrote on `target` (found by its name, so also after a reopen or
/// an undo), and whether that run hid the letters with Opacity keys.
pub(crate) fn pin_of(comp: &Comp, target: LayerId) -> Option<(&PropGroup, bool)> {
    let layer = comp.layer(target)?;
    let pin = layer.effects()?.groups().find(|g| g.name == SURFACE_PIN)?;
    Some((pin, hides_letters(layer, comp.frame_duration())))
}

/// Whether the Opacity keys of `layer` are the ones a hiding run writes: 0 or the property's own
/// value, stepping between them within one frame. Anything else (a fade) is the user's.
fn hides_letters(layer: &Layer, frame: Tick) -> bool {
    let Some(pr) = layer.transform().and_then(|t| t.get("opacity")).filter(|pr| pr.keys.len() > 1) else { return false };
    let step = (layer.layer_time(frame) - layer.layer_time(Tick::ZERO)).seconds().abs() * 1.5;
    pr.keys.iter().all(|k| k.value == Value::Scalar(0.0) || k.value == pr.value)
        && pr.keys.windows(2).all(|w| w[0].value == w[1].value || (w[1].time - w[0].time).seconds() <= step)
}

/// The whole result, or nothing (cancelled, or no detail inside the polygon).
pub type SurfaceOut = Mutex<Option<SurfaceTrack>>;

/// A running (or finished, not yet polled) surface track.
pub type SurfaceJob = Job<TrackProgress, SurfaceOut, SurfaceInfo>;

/// What the worker needs, detached from the session.
pub(crate) struct SurfaceWork {
    pub project: Arc<Project>,
    pub footage: Arc<dyn FootageSource>,
    pub expr: Option<Arc<dyn ExprHost>>,
    pub cache: Arc<LayerCache>,
    pub comp: ItemId,
    pub layer: LayerId,
    /// Comp times of the analysed frames; frame `i` of the track is `times[i]`.
    pub times: Vec<Tick>,
    pub setup: SurfaceSetup,
    pub opts: SurfaceOptions,
    /// Rectangles `[x, y, w, h]` (layer pixels) the tracker must ignore: the player, the weapon,
    /// the game's interface.
    pub exclude: Vec<[f64; 4]>,
}

/// The last finished surface track, for export and the grid preview.
#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SurfaceReport {
    pub comp: u64,
    pub layer: u64,
    pub target: u64,
    /// Comp time (seconds) of each frame of `track`.
    pub times: Vec<f64>,
    pub track: SurfaceTrack,
}

async fn run_work(w: SurfaceWork, shared: &Shared<TrackProgress, SurfaceOut>) {
    let t0 = web_time::Instant::now();
    let fail = |msg: &str| {
        let mut s = lock(&shared.state);
        s.error = Some(msg.to_string());
        s.finished = true;
    };
    // shortcut: frames are fetched on this thread one at a time; the browser worker (frames in
    // GPU passes, no blocking) is not supported, upgrade when a web user needs surface tracking.
    if cfg!(target_arch = "wasm32") || crate::offload::job_accel().is_some() {
        return fail("surface tracking is not available in the browser yet");
    }
    let Some(comp) = w.project.comp(w.comp) else { return fail("composition missing") };
    let Some(layer) = comp.layer(w.layer) else { return fail("layer missing") };
    let mut r = Renderer::new(&w.project, w.footage.as_ref(), crate::offload::analysis_opts(None));
    r.expr = w.expr.as_deref();
    r.cache = Some(&w.cache);
    let r = &r;
    let wr = &w;
    let mut fetch = |i: usize| {
        let t = *wr.times.get(i)?;
        source_frame(r, &wr.project, wr.comp, comp, layer, t, wr.expr.as_deref())
    };
    let inside = |_: usize, p: [f64; 2]| w.exclude.iter().any(|e| p[0] >= e[0] && p[0] <= e[0] + e[2] && p[1] >= e[1] && p[1] <= e[1] + e[3]);
    lock(&shared.state).total = w.times.len() as u64;
    let mut progress = |done: usize, total: usize| {
        let mut s = lock(&shared.state);
        s.done = done as u64;
        s.total = total as u64;
        s.elapsed = t0.elapsed().as_secs_f64();
        s.fps = if s.elapsed > 0.0 { done as f64 / s.elapsed } else { 0.0 };
        if let Some(t) = w.times.get(done.saturating_sub(1)) {
            s.time = t.seconds();
        }
        !shared.cancel.load(Ordering::Relaxed)
    };
    let out = track_surface(&w.setup, &w.opts, &mut fetch, &inside, &mut progress);
    let cancelled = shared.cancel.load(Ordering::Relaxed);
    let found = out.is_some();
    *lock(&shared.out) = out;
    let mut s = lock(&shared.state);
    s.elapsed = t0.elapsed().as_secs_f64();
    s.cancelled = cancelled;
    if !found && !cancelled {
        s.error = Some("no trackable detail inside the tracking polygon on the reference frame (draw it over a textured part of the surface)".into());
    }
    s.finished = true;
}

/// Update: drop the keys an earlier run wrote inside the range this track covers, so the new ones
/// replace them. The Opacity keys go too when this run hides letters (it wrote them last time).
fn clear_range(p: &mut Project, cid: ItemId, info: &SurfaceInfo, effect: Uid, track: &SurfaceTrack) -> Result<(), String> {
    let ends = (track.frames.first().and_then(|f| info.times.get(f.frame)), track.frames.last().and_then(|f| info.times.get(f.frame)));
    let (Some(&c0), Some(&c1)) = ends else { return Err("nothing was analysed".into()) };
    let layer = p.comp_mut(cid).and_then(|c| c.layer_mut(info.target)).ok_or("the target layer is gone")?;
    let (t0, t1) = (layer.layer_time(c0), layer.layer_time(c1));
    let outside = |k: &Keyframe| k.time < t0 || k.time > t1;
    let g = layer.props.find_group_mut(effect).ok_or("the Corner Pin of the last run is gone (run again without `update`)")?;
    for m in ["ul", "ur", "ll", "lr"] {
        if let Some(pr) = g.get_mut(m) {
            pr.keys.retain(outside);
        }
    }
    if info.hide_lost
        && let Some(pr) = layer.transform_mut().and_then(|t| t.get_mut("opacity"))
    {
        pr.keys.retain(outside);
    }
    Ok(())
}

/// The outline of mask `mask` of `layer` at comp time `t`, curves flattened (layer pixels).
pub(crate) fn mask_region(p: &Project, cid: ItemId, layer: LayerId, mask: Option<Uid>, t: Tick) -> Option<Vec<[f64; 2]>> {
    let comp = p.comp(cid)?;
    let layer = comp.layer(layer)?;
    let g = layer.masks()?.groups().find(|g| Some(g.uid) == mask)?;
    let Value::Path(path) = EvalCtx::new(p, cid, comp, t).group_value(layer, g, "path")? else { return None };
    Some(crate::mask_track::flatten(&path, 8))
}

/// Where `target` is seen at comp time `t`, as a quad (UL, UR, LR, LL) in the pixels of `source`:
/// where its surface pin holds it, else its own outline.
pub(crate) fn target_quad(p: &Project, cid: ItemId, source: LayerId, target: LayerId, t: Tick) -> Option<Vec<[f64; 2]>> {
    let comp = p.comp(cid)?;
    let (source, target) = (comp.layer(source)?, comp.layer(target)?);
    let ctx = EvalCtx::new(p, cid, comp, t);
    let into_source = ctx.layer_to_comp(source).0.inverse()?;
    let into_comp = ctx.effect_to_comp(target);
    let quad = match pin_of(comp, target.id) {
        Some((pin, _)) => {
            let corner = |m| if let Some(Value::Vec2(v)) = ctx.group_value(target, pin, m) { Some(v) } else { None };
            [corner("ul")?, corner("ur")?, corner("lr")?, corner("ll")?]
        }
        None => {
            let [w, h] = effectcraft_render::effect_bounds(p, comp, target).0;
            [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
        }
    };
    Some(quad.map(|q| apply_m(&into_source, apply_m(&into_comp, q))).to_vec())
}

/// Key a Corner Pin (and with `hide_lost` the Opacity) of `target` from a finished track.
/// Corners are source-layer pixels; the Corner Pin works in the target's effect space.
pub(crate) fn write_track(p: &mut Project, cid: ItemId, source: LayerId, info: &SurfaceInfo, track: &SurfaceTrack) -> Result<usize, String> {
    if let Some(effect) = info.update {
        clear_range(p, cid, info, effect, track)?;
    }
    let comp = p.comp(cid).ok_or("no composition")?.clone();
    let src = comp.layer(source).ok_or("the tracked layer is gone")?.clone();
    let target = comp.layer(info.target).ok_or("the target layer is gone")?.clone();
    let ttr = target.transform().ok_or("the target has no transform")?;
    let ctx0 = EvalCtx::new(p, cid, &comp, Tick::ZERO);
    // (target layer time, [ul, ur, ll, lr]) and (target layer time, visible) to write.
    let mut corner_keys = vec![];
    let mut visibility = vec![];
    for f in &track.frames {
        let Some(&ct) = info.times.get(f.frame) else { continue };
        let tt = target.layer_time(ct);
        let measured =
            matches!(f.status, FrameStatus::Reference | FrameStatus::Tracked | FrameStatus::Weak | FrameStatus::Recovered | FrameStatus::Interpolated);
        if measured {
            let ctx = ctx0.at(ct);
            let (ms, _) = ctx.layer_to_comp(&src);
            let inv = ctx.effect_to_comp(&target).inverse().ok_or("the target layer's transform is not invertible")?;
            let map = |q: [f64; 2]| apply_m(&inv, apply_m(&ms, q));
            let c = f.corners;
            // Surface corners run clockwise from the top-left; Corner Pin wants UL, UR, LL, LR.
            corner_keys.push((tt, [map(c[0]), map(c[1]), map(c[3]), map(c[2])]));
        }
        if info.hide_lost {
            visibility.push((tt, f.visible, ctx0.at(ct).f(&target, ttr, "opacity", 100.0)));
        }
    }
    if corner_keys.is_empty() {
        return Err("the surface was not found on any frame".into());
    }
    let spec = effectcraft_effects::find("ec.distort.cornerpin").ok_or("Corner Pin is not available")?;
    let size = effectcraft_render::effect_bounds(p, &comp, &target).0;
    let mut next = p.next_id;
    let layer = p.comp_mut(cid).and_then(|c| c.layer_mut(info.target)).ok_or("no target layer")?;
    let fx = layer.props.sub_mut("effects").ok_or("the target layer can't have effects")?;
    let put = |g: &mut PropGroup| {
        for (t, c) in &corner_keys {
            for (m, v) in ["ul", "ur", "ll", "lr"].iter().zip(c) {
                key(g, m, *t, Value::Vec2(*v));
            }
        }
    };
    match info.update {
        Some(u) => put(fx.find_group_mut(u).ok_or("the Corner Pin of the last run is gone (run again without `update`)")?),
        None => {
            let mut g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), SURFACE_PIN, size);
            put(&mut g);
            fx.children.push(g.into());
        }
    }
    // Only the edges of each hidden stretch are keyed (and the ends): a key on every frame would
    // bury the layer's own Opacity animation under copies of itself.
    let n = visibility.len();
    let edges = (0..n).filter(|&i| i == 0 || i + 1 == n || visibility[i].1 != visibility[i - 1].1 || visibility[i].1 != visibility[i + 1].1);
    let edges: Vec<_> = edges.map(|i| visibility[i]).collect();
    if let Some(tr) = layer.transform_mut() {
        for (t, visible, old) in &edges {
            if let Some(pr) = tr.get_mut("opacity") {
                effectcraft_keyframe::set_key(&mut pr.keys, Keyframe::new(*t, Value::Scalar(if *visible { *old } else { 0.0 })));
            }
        }
    }
    p.next_id = next;
    Ok(corner_keys.len())
}

impl Session {
    /// Whether a surface track is running.
    pub fn is_surface_tracking(&self) -> bool {
        self.surface_job.as_ref().is_some_and(|j| !j.is_finished())
    }

    /// Live progress of the running (or just finished) surface track.
    pub fn surface_progress(&self) -> Option<TrackProgress> {
        self.surface_job.as_ref().map(|j| j.progress())
    }

    /// Cancel the running surface track. Nothing is keyed.
    pub fn stop_surface_track(&mut self) -> bool {
        match &self.surface_job {
            Some(j) if !j.is_finished() => {
                j.cancel();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn start_surface_track(&mut self, work: SurfaceWork, info: SurfaceInfo, wait: bool) -> Result<(), String> {
        if self.is_surface_tracking() || self.is_mask_tracking() || self.is_tracking() {
            return Err("a track analysis is already running".into());
        }
        self.poll_surface_track();
        self.surface_error = None;
        self.surface_last = None;
        let levels = self.prefs.general.undo_levels as usize;
        self.history.record_current("Track Surface", &mut self.project, levels);
        let job = SurfaceJob::new(work.comp, work.layer, info);
        self.surface_job = Some(job.start("surface-track", wait, |sh| async move { run_work(work, &sh).await })?);
        self.poll_surface_track();
        Ok(())
    }

    /// Key the finished surface track and keep it for export; drop the job. Frontends call this
    /// every frame while tracking.
    pub fn poll_surface_track(&mut self) -> bool {
        if !self.surface_job.as_ref().is_some_and(|j| j.is_finished()) {
            return false;
        }
        let Some((job, st)) = Job::finish(&mut self.surface_job) else { return false };
        let track = lock(&job.shared.out).take();
        let mut msg = match (&st.error, st.cancelled) {
            (Some(e), _) => format!("Surface tracking stopped: {e}"),
            (None, true) => "Surface tracking cancelled".to_string(),
            _ => String::new(),
        };
        let mut error = st.error.is_some();
        self.surface_error = st.error.clone();
        if let Some(track) = track.filter(|_| !st.cancelled) {
            match write_track(Arc::make_mut(&mut self.project), job.comp, job.layer, &job.info, &track) {
                Ok(keyed) => {
                    let lost = track.frames.iter().filter(|f| !f.visible).count();
                    msg = format!("Tracked the surface over {} frame(s) in {:.1} s: {keyed} keyed, {lost} not trustworthy", track.frames.len(), st.elapsed);
                    if !track.skipped_pins.is_empty() {
                        msg += &format!("; {} pin(s) could not be used", track.skipped_pins.len());
                    }
                    self.surface_last = Some(SurfaceReport {
                        comp: job.comp.0,
                        layer: job.layer.0,
                        target: job.info.target.0,
                        times: job.info.times.iter().map(|t| t.seconds()).collect(),
                        track,
                    });
                    self.bump();
                }
                Err(e) => {
                    msg = format!("Surface tracking failed: {e}");
                    self.surface_error = Some(e);
                    error = true;
                }
            }
        }
        self.events.push(Event::Toast { message: msg, error });
        true
    }
}
