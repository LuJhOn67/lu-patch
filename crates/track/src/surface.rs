//! Planar surface tracking: follow one flat surface (a wall) through a shot with a single
//! perspective transform, and keep it through flashes, fast turns and short blackouts.
//!
//! Method (all textbook, clean-room):
//! - The user's **reference frame** fixes the surface coordinates. Features are Shi–Tomasi corners
//!   inside the tracking polygon, spread over a grid so a handful of moving sparks can't outvote
//!   the wall ([`crate::klt::good_features`]).
//! - Every frame is matched **to a reference, not to the previous frame**, so error doesn't pile
//!   up. Each feature's reference patch is warped by the predicted pose and aligned with
//!   Gauss–Newton on a zero-mean, unit-variance (ZNCC) residual, coarse to fine
//!   (Lucas & Kanade 1981; Baker & Matthews 2004). Gain and bias changes (flicker, muzzle light)
//!   cancel; burnt-out pixels get zero weight.
//! - The pose is one **homography** per frame: RANSAC ([`crate::fit::ransac`]), then
//!   iteratively re-weighted least squares (Tukey weights × correlation × grid-cell balance),
//!   then sanity checks (inlier count, coverage, collinearity, reprojection error both ways,
//!   flipped or over-stretched quads, area jumps).
//! - A frame that passes with high confidence and a new viewpoint becomes an extra **trusted
//!   reference**. Frames that fail never update a reference. When the wall reappears it is
//!   re-matched, then analysed **backwards** through the gap. A short gap with trusted ends is
//!   interpolated and flagged, never shown as tracked.
//! - Residual jitter is removed with a zero-phase Savitzky–Golay filter whose correction is
//!   capped at a fraction of a pixel, so fast camera motion isn't delayed.
//!
//! Coordinates in the API are layer pixels. Inside, everything runs on the analysis plane
//! (`layer = plane × factor − offset`).

use std::sync::Arc;

use effectcraft_raster::Image;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fit::{Model, ransac};
use crate::klt::{CornerOpts, GrayPyramid, analysis_factor, good_features};
use crate::mask::{bounds, inside_polygon};
use crate::solve::Homography;

const R: i32 = 6;
const SIDE: usize = (2 * R + 1) as usize;
const WIN: usize = SIDE * SIDE;
/// Luma at or above this is treated as burnt out.
const SAT: f32 = 0.97;
const THUMB: (usize, usize) = (48, 27);
const MAX_LEVELS: usize = 6;

/// Knobs of the surface tracker. Pixel values are source (layer) pixels.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SurfaceOptions {
    /// Longer side of the analysis image.
    pub analysis_side: u32,
    /// Features kept per grid cell (the grid is `cells` over the tracking polygon's box).
    pub per_cell: usize,
    pub cells: [usize; 2],
    /// Inlier distance of the homography fit.
    pub inlier_px: f64,
    pub min_inliers: usize,
    /// Cells of a 4 × 3 coverage grid that must hold an inlier.
    pub min_cells: usize,
    /// Smallest patch correlation a feature needs to vote.
    pub min_zncc: f64,
    /// Below this the frame is flagged weak; below `reject_conf` it is lost.
    pub weak_conf: f64,
    pub reject_conf: f64,
    /// Largest area change between neighbouring frames.
    pub max_area_step: f64,
    /// Longest blackout (frames) that may be bridged by interpolation.
    pub max_gap: usize,
    /// Mean absolute difference of the 48 × 27 thumbnails that makes a failed frame a cut.
    pub cut_mad: f32,
    /// Largest correction the smoothing may apply (source pixels).
    pub smooth_px: f64,
    pub max_refs: usize,
}

impl Default for SurfaceOptions {
    fn default() -> Self {
        SurfaceOptions {
            analysis_side: 960,
            per_cell: 10,
            cells: [8, 6],
            inlier_px: 1.5,
            min_inliers: 14,
            min_cells: 3,
            min_zncc: 0.55,
            weak_conf: 0.5,
            reject_conf: 0.3,
            max_area_step: 1.8,
            max_gap: 30,
            cut_mad: 0.2,
            smooth_px: 0.8,
            max_refs: 16,
        }
    }
}

/// What the user drew, on the reference frame.
#[derive(Clone, Debug)]
pub struct SurfaceSetup {
    pub ref_frame: usize,
    /// First and last frame to analyse (inclusive).
    pub first: usize,
    pub last: usize,
    /// The tracking polygon (layer pixels), independent of `corners`.
    pub region: Vec<[f64; 2]>,
    /// The four target corners (layer pixels): top-left, top-right, bottom-right, bottom-left.
    pub corners: [[f64; 2]; 4],
    /// Corrections: on frame `.0` the corners are exactly `.1` (layer pixels, same order as
    /// `corners`). Each becomes a trusted reference; the frames between two references are
    /// solved from both sides and the more confident result wins.
    pub pins: Vec<(usize, [[f64; 2]; 4])>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum FrameStatus {
    Reference,
    Tracked,
    /// A valid pose with low confidence.
    Weak,
    /// Found again after a loss.
    Recovered,
    /// Bridged across a short blackout: a guess, not a measurement.
    Interpolated,
    /// No evidence: the pose is held from the last good frame.
    Lost,
    /// A shot change ended the surface.
    Cut,
}

impl FrameStatus {
    /// The pose was measured on this frame.
    pub fn measured(self) -> bool {
        matches!(self, FrameStatus::Reference | FrameStatus::Tracked | FrameStatus::Weak | FrameStatus::Recovered)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FrameSolution {
    pub frame: usize,
    pub status: FrameStatus,
    pub confidence: f64,
    /// Whether text should be shown: only measured frames above the reject level.
    pub visible: bool,
    pub features: usize,
    pub inliers: usize,
    pub cells: usize,
    /// RMS inlier error in source pixels.
    pub rms_px: f64,
    /// Target corners on this frame (layer pixels).
    pub corners: [[f64; 2]; 4],
    /// Reference layer pixels → this frame's layer pixels.
    pub homography: [[f64; 3]; 3],
}

/// Most cells per side of the feature grid.
const MAX_CELLS: usize = 32;

/// A pin the tracker could not use, and why (the correction did not happen).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SkippedPin {
    pub frame: usize,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SurfaceTrack {
    pub ref_frame: usize,
    pub analysis_factor: usize,
    pub frames: Vec<FrameSolution>,
    pub cuts: Vec<usize>,
    /// The features the original reference frame tracks with (layer pixels), for the grid preview.
    pub ref_features: Vec<[f64; 2]>,
    /// Pins that were not applied.
    pub skipped_pins: Vec<SkippedPin>,
}

#[derive(Clone, Copy, Debug)]
struct Space {
    factor: f64,
    offset: [f64; 2],
}

impl Space {
    fn plane(&self, p: [f64; 2]) -> [f64; 2] {
        [(p[0] + self.offset[0]) / self.factor, (p[1] + self.offset[1]) / self.factor]
    }
    fn layer(&self, q: [f64; 2]) -> [f64; 2] {
        [q[0] * self.factor - self.offset[0], q[1] * self.factor - self.offset[1]]
    }
    /// A plane-space homography as a layer-space one.
    fn lift(&self, h: &Homography) -> Homography {
        let f = self.factor;
        let to_plane = Homography([[1.0 / f, 0.0, self.offset[0] / f], [0.0, 1.0 / f, self.offset[1] / f], [0.0, 0.0, 1.0]]);
        let to_layer = Homography([[f, 0.0, -self.offset[0]], [0.0, f, -self.offset[1]], [0.0, 0.0, 1.0]]);
        to_layer.then_after(&h.then_after(&to_plane))
    }
}

struct Prep {
    pyr: GrayPyramid,
    thumb: Vec<f32>,
}

fn prep(img: &Image, offset: [f64; 2], factor: usize) -> Prep {
    let pyr = GrayPyramid::from_image(img, offset, factor, MAX_LEVELS - 1);
    let mut thumb = vec![0.0f32; THUMB.0 * THUMB.1];
    if let Some(b) = pyr.levels.first() {
        let mut o = [0.0f32];
        for ty in 0..THUMB.1 {
            for tx in 0..THUMB.0 {
                b.sample((tx as f64 + 0.5) / THUMB.0 as f64 * b.w as f64, (ty as f64 + 0.5) / THUMB.1 as f64 * b.h as f64, &mut o);
                thumb[ty * THUMB.0 + tx] = o[0];
            }
        }
    }
    Prep { pyr, thumb }
}

/// A shot change: the thumbnails stopped correlating while both still show structure. A flash or a
/// blackout is flat, so it never counts as a cut.
fn thumb_cut(a: &[f32], b: &[f32]) -> bool {
    if a.len() != b.len() || a.is_empty() {
        return false;
    }
    let n = a.len() as f32;
    let (ma, mb) = (a.iter().sum::<f32>() / n, b.iter().sum::<f32>() / n);
    let (mut saa, mut sbb, mut sab) = (0.0f32, 0.0f32, 0.0f32);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (x - ma, y - mb);
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    let (sa, sb) = ((saa / n).sqrt(), (sbb / n).sqrt());
    sa > 0.03 && sb > 0.03 && sab / (n * sa * sb) < 0.35
}

fn thumb_mad(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32
}

/// A reference patch: zero-mean, unit-variance, with 0/1 weights (burnt pixels are 0).
#[derive(Clone)]
struct Patch {
    v: [f32; WIN],
    w: [f32; WIN],
}

fn make_patch(p: &crate::plane::Plane, c: [f64; 2]) -> Option<Patch> {
    let mut v = [0.0f32; WIN];
    let mut w = [0.0f32; WIN];
    let mut o = [0.0f32];
    let (mut sw, mut s) = (0.0f32, 0.0f32);
    let mut k = 0;
    for uy in -R..=R {
        for ux in -R..=R {
            p.sample(c[0] + ux as f64, c[1] + uy as f64, &mut o);
            v[k] = o[0];
            w[k] = if o[0] < SAT { 1.0 } else { 0.0 };
            sw += w[k];
            s += w[k] * o[0];
            k += 1;
        }
    }
    if sw < 0.6 * WIN as f32 {
        return None;
    }
    let mean = s / sw;
    let var = v.iter().zip(&w).map(|(x, w)| w * (x - mean) * (x - mean)).sum::<f32>() / sw;
    let sd = var.sqrt();
    if sd < 0.004 {
        return None;
    }
    for (x, w) in v.iter_mut().zip(&w) {
        *x = (*x - mean) / sd * w;
    }
    Some(Patch { v, w })
}

#[derive(Clone)]
struct Feat {
    /// Plane position on its reference frame.
    p: [f64; 2],
    /// Surface (reference-frame plane) position.
    s: [f64; 2],
    cell: usize,
    patches: Vec<Option<Patch>>,
}

struct RefFrame {
    /// Surface plane → this frame's plane.
    h: Homography,
    feats: Vec<Feat>,
}

/// Align `patches` (the feature's reference patch per level) with `cur`, starting from the pose
/// `w` (reference plane → current plane). Returns the matched plane position and the correlation.
fn track_one(patches: &[Option<Patch>], cur: &GrayPyramid, f: [f64; 2], w: &Homography, levels: usize) -> Option<([f64; 2], f32)> {
    let top = levels.min(cur.levels.len()).min(patches.len()).checked_sub(1)?;
    let mut d = [0.0f64; 2];
    let mut last = None;
    for l in (0..=top).rev() {
        if l < top {
            d = [d[0] * 2.0, d[1] * 2.0];
        }
        let Some(p) = patches[l].as_ref() else { continue };
        let s = (1u32 << l) as f64;
        let fl = [f[0] / s, f[1] / s];
        let wl = |q: [f64; 2]| {
            let m = w.apply([q[0] * s, q[1] * s]);
            [m[0] / s, m[1] / s]
        };
        let c0 = wl(fl);
        let (ex, ey) = (wl([fl[0] + 1.0, fl[1]]), wl([fl[0], fl[1] + 1.0]));
        let j = [[ex[0] - c0[0], ey[0] - c0[0]], [ex[1] - c0[1], ey[1] - c0[1]]];
        if !(c0[0].is_finite() && c0[1].is_finite() && j.iter().flatten().all(|v| v.is_finite())) {
            return None;
        }
        let (img, (gx, gy)) = (&cur.levels[l], &cur.grads[l]);
        let (mut iv, mut ix, mut iy) = ([0.0f32; WIN], [0.0f32; WIN], [0.0f32; WIN]);
        let mut o = [0.0f32];
        let mut zncc = 0.0f32;
        for it in 0..9 {
            let c = [c0[0] + d[0], c0[1] + d[1]];
            if c[0] < -(R as f64) || c[1] < -(R as f64) || c[0] > img.w as f64 + R as f64 || c[1] > img.h as f64 + R as f64 {
                return None;
            }
            let mut k = 0;
            let (mut sw, mut s1) = (0.0f32, 0.0f32);
            for uy in -R..=R {
                for ux in -R..=R {
                    let (ux, uy) = (ux as f64, uy as f64);
                    let pos = [c[0] + j[0][0] * ux + j[0][1] * uy, c[1] + j[1][0] * ux + j[1][1] * uy];
                    img.sample(pos[0], pos[1], &mut o);
                    iv[k] = o[0];
                    gx.sample(pos[0], pos[1], &mut o);
                    ix[k] = o[0];
                    gy.sample(pos[0], pos[1], &mut o);
                    iy[k] = o[0];
                    let wk = p.w[k] * if iv[k] < SAT { 1.0 } else { 0.0 };
                    sw += wk;
                    s1 += wk * iv[k];
                    k += 1;
                }
            }
            if sw < 0.5 * WIN as f32 {
                return None;
            }
            let mean = s1 / sw;
            let mut var = 0.0f32;
            for k in 0..WIN {
                let wk = p.w[k] * if iv[k] < SAT { 1.0 } else { 0.0 };
                var += wk * (iv[k] - mean) * (iv[k] - mean);
            }
            let sd = (var / sw).sqrt();
            if sd < 0.004 {
                return None;
            }
            let (mut hxx, mut hxy, mut hyy, mut bx, mut by, mut z) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for k in 0..WIN {
                let wk = (p.w[k] * if iv[k] < SAT { 1.0 } else { 0.0 }) as f64;
                if wk == 0.0 {
                    continue;
                }
                let inn = ((iv[k] - mean) / sd) as f64;
                let r = p.v[k] as f64 - inn;
                let (gxx, gyy) = (ix[k] as f64 / sd as f64, iy[k] as f64 / sd as f64);
                hxx += wk * gxx * gxx;
                hxy += wk * gxx * gyy;
                hyy += wk * gyy * gyy;
                bx += wk * gxx * r;
                by += wk * gyy * r;
                z += wk * p.v[k] as f64 * inn;
            }
            zncc = (z / sw as f64) as f32;
            let det = hxx * hyy - hxy * hxy;
            if det < 1e-9 * (sw as f64).powi(2) || it == 8 {
                last = Some(zncc);
                break;
            }
            let (dx, dy) = ((hyy * bx - hxy * by) / det, (hxx * by - hxy * bx) / det);
            let m = dx.hypot(dy);
            let k = if m > R as f64 { R as f64 / m } else { 1.0 };
            d[0] += dx * k;
            d[1] += dy * k;
            if !(d[0].is_finite() && d[1].is_finite()) {
                return None;
            }
            last = Some(zncc);
            if m < 0.02 {
                break;
            }
        }
        if l == 0 {
            return Some(([c0[0] + d[0], c0[1] + d[1]], zncc));
        }
    }
    // Level 0 had no valid patch.
    let _ = last;
    None
}

/// Weighted normalised DLT (`h33 = 1`): the homography taking `src` to `dst`.
fn fit_weighted(src: &[[f64; 2]], dst: &[[f64; 2]], w: &[f64]) -> Option<Homography> {
    let sw: f64 = w.iter().sum();
    if src.len() < 4 || sw < 1e-9 {
        return None;
    }
    let cen = |p: &[[f64; 2]]| [p.iter().zip(w).map(|(q, w)| q[0] * w).sum::<f64>() / sw, p.iter().zip(w).map(|(q, w)| q[1] * w).sum::<f64>() / sw];
    let (cs, cd) = (cen(src), cen(dst));
    let norm = |p: &[[f64; 2]], c: [f64; 2]| {
        let d = p.iter().zip(w).map(|(q, w)| w * (q[0] - c[0]).hypot(q[1] - c[1])).sum::<f64>() / sw;
        if d > 1e-12 { std::f64::consts::SQRT_2 / d } else { 1.0 }
    };
    let (ks, kd) = (norm(src, cs), norm(dst, cd));
    let mut a = [[0.0; 8]; 8];
    let mut b = [0.0; 8];
    for ((p, q), w) in src.iter().zip(dst).zip(w) {
        let (x, y) = ((p[0] - cs[0]) * ks, (p[1] - cs[1]) * ks);
        let (u, v) = ((q[0] - cd[0]) * kd, (q[1] - cd[1]) * kd);
        let rows = [([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y], u), ([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y], v)];
        for (r, t) in rows {
            for i in 0..8 {
                b[i] += w * r[i] * t;
                for j in 0..8 {
                    a[i][j] += w * r[i] * r[j];
                }
            }
        }
    }
    let h = crate::solve::solve_linear(a, b)?;
    let hn = Homography([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]]);
    let ts = Homography([[ks, 0.0, -ks * cs[0]], [0.0, ks, -ks * cs[1]], [0.0, 0.0, 1.0]]);
    let td_inv = Homography([[1.0 / kd, 0.0, cd[0]], [0.0, 1.0 / kd, cd[1]], [0.0, 0.0, 1.0]]);
    let m = td_inv.then_after(&hn.then_after(&ts));
    if m.0[2][2].abs() < 1e-12 {
        return None;
    }
    let m = m.normalized();
    m.0.iter().flatten().all(|v| v.is_finite()).then_some(m)
}

fn tukey(u: f64) -> f64 {
    if u >= 1.0 { 0.0 } else { (1.0 - u * u).powi(2) }
}

fn cross(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn quad_area(q: &[[f64; 2]; 4]) -> f64 {
    0.5 * (0..4).map(|i| q[i][0] * q[(i + 1) % 4][1] - q[(i + 1) % 4][0] * q[i][1]).sum::<f64>()
}

fn map_with(h: &Homography, pts: &[[f64; 2]]) -> Vec<[f64; 2]> {
    pts.iter().map(|p| h.apply(*p)).collect()
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// A solved frame before it is converted to layer pixels.
#[derive(Clone)]
struct Solved {
    h: Homography,
    features: usize,
    inliers: usize,
    cells: usize,
    rms: f64,
    conf: f64,
}

struct Ctx {
    opts: SurfaceOptions,
    space: Space,
    /// The tracking polygon and the corners of its box, in surface plane coordinates.
    region: Vec<[f64; 2]>,
    quad: [[f64; 2]; 4],
    target: [[f64; 2]; 4],
    size: [f64; 2],
}

impl Ctx {
    fn map_quad(&self, h: &Homography) -> [[f64; 2]; 4] {
        self.quad.map(|p| h.apply(p))
    }

    /// Mean corner distance between two poses (plane pixels).
    fn pose_dist(&self, a: &Homography, b: &Homography) -> f64 {
        self.quad.iter().map(|p| dist(a.apply(*p), b.apply(*p))).sum::<f64>() / 4.0
    }

    /// Whether `h` puts the user's polygon and target corners somewhere believable: in front of
    /// the camera, not flipped, not folded, not stretched into a sliver, and not a jump from
    /// the previous pose. Only the points the user drew count; the surface's far-away parts may
    /// legitimately sit beyond the horizon.
    fn quad_ok(&self, h: &Homography, prev: Option<&Homography>) -> bool {
        let m = &h.0;
        // A matrix is only defined up to sign, so "in front" means every point has the same sign.
        let w = |p: &[f64; 2]| m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
        let sign = w(&self.region[0]).signum();
        if !self.region.iter().chain(&self.target).all(|p| w(p) * sign > 1e-6) {
            return false;
        }
        let map = |pts: &[[f64; 2]]| -> Vec<[f64; 2]> { pts.iter().map(|p| h.apply(*p)).collect() };
        let (poly, t) = (map(&self.region), map(&self.target));
        if !poly.iter().chain(&t).flatten().all(|v| v.is_finite()) {
            return false;
        }
        let area = |p: &[[f64; 2]]| 0.5 * (0..p.len()).map(|i| p[i][0] * p[(i + 1) % p.len()][1] - p[(i + 1) % p.len()][0] * p[i][1]).sum::<f64>();
        let (base, a) = (area(&self.region), area(&poly));
        if a * base <= 0.0 || !(0.02..=40.0).contains(&(a / base)) {
            return false;
        }
        let tq = [t[0], t[1], t[2], t[3]];
        let sign = quad_area(&self.target_quad()).signum();
        if (0..4).any(|i| cross(tq[i], tq[(i + 1) % 4], tq[(i + 2) % 4]) * sign <= 0.0) {
            return false;
        }
        let e = |i: usize| dist(tq[i], tq[(i + 1) % 4]);
        let stretch = |a: f64, b: f64| a.max(b) / a.min(b).max(1e-9);
        if stretch(e(0), e(2)) > 6.0 || stretch(e(1), e(3)) > 6.0 {
            return false;
        }
        if let Some(p) = prev {
            let step = area(&map_with(p, &self.region));
            if step.abs() > 1e-9 {
                let r = a / step;
                if r > self.opts.max_area_step || r < 1.0 / self.opts.max_area_step {
                    return false;
                }
            }
        }
        true
    }

    fn target_quad(&self) -> [[f64; 2]; 4] {
        self.target
    }

    /// Align the reference's features with `cur`, starting from `pred`, and fit the surface pose.
    fn solve(
        &self,
        cur: &Prep,
        pred: &Homography,
        rf: &RefFrame,
        levels: usize,
        prev: Option<&Homography>,
        excl: &(dyn Fn([f64; 2]) -> bool + Sync),
    ) -> Option<Solved> {
        let kinv = rf.h.inverse()?;
        let w = pred.then_after(&kinv);
        let (iw, ih) = (cur.pyr.width() as f64, cur.pyr.height() as f64);
        let tr: Vec<Option<([f64; 2], f32)>> = rf.feats.par_iter().map(|f| track_one(&f.patches, &cur.pyr, f.p, &w, levels)).collect();
        let (mut src, mut dst, mut zs, mut cell) = (vec![], vec![], vec![], vec![]);
        for (f, t) in rf.feats.iter().zip(tr) {
            let Some((q, z)) = t else { continue };
            if (z as f64) < self.opts.min_zncc || q[0] < 2.0 || q[1] < 2.0 || q[0] > iw - 2.0 || q[1] > ih - 2.0 || excl(q) {
                continue;
            }
            src.push(f.s);
            dst.push(q);
            zs.push(z as f64);
            cell.push(f.cell);
        }
        let n = src.len();
        if n < self.opts.min_inliers.max(8) {
            return None;
        }
        let thr = (self.opts.inlier_px / self.space.factor).max(0.3);
        let fit = ransac(Model::Homography, &src, &dst, thr, 600, 0x5eed ^ n as u64)?;
        let mut h = fit.h;
        let ncell = self.opts.cells[0] * self.opts.cells[1];
        for _ in 0..3 {
            let res: Vec<f64> = src.iter().zip(&dst).map(|(s, d)| dist(h.apply(*s), *d)).collect();
            let mut count = vec![0usize; ncell.max(1)];
            for (i, r) in res.iter().enumerate() {
                if *r < 3.0 * thr {
                    count[cell[i].min(ncell.max(1) - 1)] += 1;
                }
            }
            let wt: Vec<f64> =
                (0..n).map(|i| zs[i] * zs[i] * tukey(res[i] / (3.0 * thr)) / (count[cell[i].min(ncell.max(1) - 1)].max(1) as f64).sqrt()).collect();
            match fit_weighted(&src, &dst, &wt) {
                Some(nh) => h = nh,
                None => break,
            }
        }
        let inl: Vec<usize> = (0..n).filter(|&i| dist(h.apply(src[i]), dst[i]) < thr).collect();
        let m = inl.len();
        if m < self.opts.min_inliers || (m as f64) < 0.2 * n as f64 {
            return None;
        }
        // Coverage and collinearity of the inliers.
        let bb = bounds(&self.region);
        let mut seen = [false; 12];
        for &i in &inl {
            let u = (((src[i][0] - bb[0]) / (bb[2] - bb[0]).max(1e-9)) * 4.0).clamp(0.0, 3.999) as usize;
            let v = (((src[i][1] - bb[1]) / (bb[3] - bb[1]).max(1e-9)) * 3.0).clamp(0.0, 2.999) as usize;
            seen[v * 4 + u] = true;
        }
        let cells = seen.iter().filter(|b| **b).count();
        if cells < self.opts.min_cells {
            return None;
        }
        let mc = [inl.iter().map(|&i| src[i][0]).sum::<f64>() / m as f64, inl.iter().map(|&i| src[i][1]).sum::<f64>() / m as f64];
        let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
        for &i in &inl {
            let (x, y) = (src[i][0] - mc[0], src[i][1] - mc[1]);
            sxx += x * x;
            sxy += x * y;
            syy += y * y;
        }
        let tr2 = sxx + syy;
        let disc = ((sxx - syy) * (sxx - syy) + 4.0 * sxy * sxy).sqrt();
        let (l1, l2) = (0.5 * (tr2 + disc), 0.5 * (tr2 - disc));
        if l2 < 0.03 * l1 {
            return None;
        }
        // Reprojection error forward (in the frame) and backward (on the surface).
        let hinv = h.inverse()?;
        let rms = (inl.iter().map(|&i| dist(h.apply(src[i]), dst[i]).powi(2)).sum::<f64>() / m as f64).sqrt();
        let back = (inl.iter().map(|&i| dist(hinv.apply(dst[i]), src[i]).powi(2)).sum::<f64>() / m as f64).sqrt();
        if rms > 0.8 * thr || back > 2.0 * thr {
            return None;
        }
        if !self.quad_ok(&h, prev) {
            return None;
        }
        let zm = inl.iter().map(|&i| zs[i]).sum::<f64>() / m as f64;
        let conf = (0.35 * (m as f64 / 60.0).min(1.0)
            + 0.2 * (m as f64 / n as f64)
            + 0.2 * (cells as f64 / 6.0).min(1.0)
            + 0.15 * ((zm - self.opts.min_zncc) / (1.0 - self.opts.min_zncc)).clamp(0.0, 1.0)
            + 0.1 * (1.0 - rms / thr).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
        if conf < self.opts.reject_conf {
            return None;
        }
        Some(Solved { h, features: n, inliers: m, cells, rms: rms * self.space.factor, conf })
    }

    /// Features of a new reference frame whose pose is `h` (surface → this frame).
    fn make_ref(&self, cur: &Prep, h: &Homography, excl: &(dyn Fn([f64; 2]) -> bool + Sync)) -> Option<RefFrame> {
        let poly: Vec<[f64; 2]> = self.region.iter().map(|p| h.apply(*p)).collect();
        let hinv = h.inverse()?;
        let inside = |p: [f64; 2]| inside_polygon(&poly, p) && !excl(p);
        let opts = CornerOpts { max_features: 2500, min_distance: 4.0, quality: 0.002, window: 2, border: R as usize + 4 };
        let pts = good_features(&cur.pyr, &opts, Some(&inside));
        let bb = bounds(&self.region);
        let [cx, cy] = self.opts.cells;
        let mut per = vec![0usize; (cx * cy).max(1)];
        let mut feats = vec![];
        for p in pts {
            let s = hinv.apply(p);
            let u = (((s[0] - bb[0]) / (bb[2] - bb[0]).max(1e-9)) * cx as f64).clamp(0.0, cx as f64 - 0.001) as usize;
            let v = (((s[1] - bb[1]) / (bb[3] - bb[1]).max(1e-9)) * cy as f64).clamp(0.0, cy as f64 - 0.001) as usize;
            let c = v * cx + u;
            if per[c] >= self.opts.per_cell {
                continue;
            }
            let patches: Vec<Option<Patch>> = cur
                .pyr
                .levels
                .iter()
                .enumerate()
                .map(|(l, pl)| {
                    let sc = (1u32 << l) as f64;
                    make_patch(pl, [p[0] / sc, p[1] / sc])
                })
                .collect();
            if patches.first().is_none_or(|p| p.is_none()) {
                continue;
            }
            per[c] += 1;
            feats.push(Feat { p, s, cell: c, patches });
        }
        (feats.len() >= self.opts.min_inliers.max(8)).then_some(RefFrame { h: *h, feats })
    }
}

#[derive(Default)]
struct Chain {
    good: Option<Homography>,
    h1: Option<Homography>,
    h2: Option<Homography>,
    thumb: Option<Vec<f32>>,
    lost: bool,
    /// The last frame-to-frame motion of a measured run, and frames lost since.
    vel: Option<Homography>,
    since: usize,
}

/// What the solver was asked to do for each frame.
type Fetch<'a> = dyn FnMut(usize) -> Option<(Arc<Image>, [f64; 2])> + 'a;
type Exclude<'a> = dyn Fn(usize, [f64; 2]) -> bool + Sync + 'a;
type Progress<'a> = dyn FnMut(usize, usize) -> bool + 'a;

struct Run<'a> {
    cx: Ctx,
    refs: Vec<RefFrame>,
    /// The references the running pass may use: its anchor's own (first) and the ones trusted
    /// since. A pin is a correction of the original, so a pass from it never goes back to it.
    family: Vec<usize>,
    out: Vec<Option<(FrameStatus, Solved)>>,
    first: usize,
    fetch: &'a mut Fetch<'a>,
    excl: &'a Exclude<'a>,
    cuts: Vec<usize>,
}

impl Run<'_> {
    fn frame(&mut self, t: usize) -> Option<Prep> {
        let (img, off) = (self.fetch)(t)?;
        // shortcut: one frame size and layer offset for the whole shot; a frame that differs
        // counts as missing. Upgrade when the engine hands out per-frame extents.
        let sp = self.cx.space;
        let size_ok = (img.width as f64 / sp.factor).ceil() == self.cx.size[0].ceil() && (img.height as f64 / sp.factor).ceil() == self.cx.size[1].ceil();
        (off == sp.offset && size_ok).then(|| prep(&img, off, sp.factor as usize))
    }

    fn levels_for(&self, ch: &Chain) -> usize {
        let speed = match (&ch.h1, &ch.h2) {
            (Some(a), Some(b)) => self.cx.pose_dist(a, b),
            _ => 0.0,
        };
        let need = (speed / (2.0 * R as f64)).max(1.0).log2().ceil() as usize + 3;
        if ch.lost { MAX_LEVELS } else { need.clamp(3, MAX_LEVELS) }
    }

    /// References to try for `pred`, nearest pose first, the original always among them.
    fn ref_order(&self, pred: &Homography) -> Vec<usize> {
        let mut idx = self.family.clone();
        idx.sort_by(|a, b| self.cx.pose_dist(&self.refs[*a].h, pred).total_cmp(&self.cx.pose_dist(&self.refs[*b].h, pred)));
        idx.truncate(2);
        if let Some(own) = self.family.first()
            && !idx.contains(own)
        {
            idx.push(*own);
        }
        idx
    }

    fn step(&mut self, t: usize, cur: &Prep, ch: &mut Chain) -> (FrameStatus, Option<Solved>) {
        let (excl, sp) = (self.excl, self.cx.space);
        let ex = move |q: [f64; 2]| excl(t, sp.layer(q));
        let cut = ch.thumb.as_ref().is_some_and(|p| thumb_mad(p, &cur.thumb) > self.cx.opts.cut_mad || thumb_cut(p, &cur.thumb));
        let mut preds: Vec<Homography> = vec![];
        if !cut
            && let (Some(a), Some(b)) = (&ch.h1, &ch.h2)
            && let Some(bi) = b.inverse()
        {
            preds.push(a.then_after(&bi).then_after(a));
        }
        if !cut && let Some(a) = &ch.h1 {
            preds.push(*a);
        }
        if let Some(g) = &ch.good {
            if preds.is_empty() || ch.lost || cut {
                preds.push(*g);
            }
            if ch.lost || cut {
                // A fast turn goes on turning while the surface is out of sight: try the last
                // motion carried forward (full and half speed), then a ring of shifts.
                if !cut && let Some(v) = &ch.vel {
                    for sp in [0.5, 1.0] {
                        let d = if sp == 1.0 { *v } else { v.lerp(&Homography::IDENTITY, 1.0 - sp) };
                        let mut p = *g;
                        for _ in 0..(ch.since + 1).min(24) {
                            p = d.then_after(&p);
                        }
                        preds.insert(0, p);
                    }
                }
                let reach = self.cx.size[0].max(self.cx.size[1]);
                for r in [0.06, 0.16] {
                    for k in 0..8 {
                        let a = k as f64 * std::f64::consts::FRAC_PI_4;
                        preds.push(Homography::translation([r * reach * a.cos(), r * reach * a.sin()]).then_after(g));
                    }
                }
                let c = g.apply(self.cx.quad.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] / 4.0, a[1] + p[1] / 4.0]));
                for k in [0.85, 1.18] {
                    preds.push(Homography::scale_about(k, c).then_after(g));
                }
            }
        }
        // The first frame after a seed has no speed to go by, and a reference taken in the middle
        // of a fast turn is followed by a big step: try the usual search, then once a wider one.
        let mut level_set = vec![self.levels_for(ch)];
        if ch.h2.is_none() && !ch.lost {
            level_set.push(5);
        }
        let prev = if ch.lost { None } else { ch.h1 };
        let mut best: Option<(Solved, usize)> = None;
        'p: for &levels in &level_set {
            for pred in &preds {
                for ri in self.ref_order(pred) {
                    if let Some(s) = self.cx.solve(cur, pred, &self.refs[ri], levels, prev.as_ref(), &ex)
                        && best.as_ref().is_none_or(|(b, _)| s.conf > b.conf)
                    {
                        let done = s.conf >= self.cx.opts.weak_conf;
                        best = Some((s, ri));
                        if done {
                            break 'p;
                        }
                    }
                }
            }
        }
        let Some((mut s, ri)) = best else { return (if cut { FrameStatus::Cut } else { FrameStatus::Lost }, None) };
        // Re-match to the original reference to cancel drift picked up through a later one.
        let own = self.family.first().copied().unwrap_or(0);
        if ri != own
            && let Some(r0) = self.refs.get(own)
            && let Some(s0) = self.cx.solve(cur, &s.h, r0, 3, prev.as_ref(), &ex)
            && s0.conf >= 0.9 * s.conf
        {
            s = s0;
        }
        let status = if ch.lost || cut {
            FrameStatus::Recovered
        } else if s.conf < self.cx.opts.weak_conf {
            FrameStatus::Weak
        } else {
            FrameStatus::Tracked
        };
        (status, Some(s))
    }

    /// Frames `order` in sequence, starting from the reference pose.
    fn pass(&mut self, order: &[usize], base: usize, mut ch: Chain, progress: &mut Progress<'_>, done: &mut usize, total: usize) -> bool {
        self.family = vec![base];
        for &t in order {
            if !progress((*done).min(total), total) {
                return false;
            }
            *done += 1;
            let Some(cur) = self.frame(t) else {
                self.put(t, FrameStatus::Lost, None);
                continue;
            };
            let (status, sol) = self.step(t, &cur, &mut ch);
            if status == FrameStatus::Cut {
                self.cuts.push(t);
            }
            match &sol {
                Some(s) => {
                    ch.h2 = ch.h1;
                    ch.h1 = Some(s.h);
                    ch.good = Some(s.h);
                    if let (Some(a), Some(b)) = (&ch.h1, &ch.h2)
                        && let Some(bi) = b.inverse()
                    {
                        ch.vel = Some(a.then_after(&bi));
                    }
                    ch.since = 0;
                    ch.lost = false;
                    // A confident new viewpoint becomes a trusted reference.
                    let far = self.refs.iter().map(|r| self.cx.pose_dist(&r.h, &s.h)).fold(f64::MAX, f64::min);
                    let diag = dist([0.0, 0.0], self.cx.size) * 0.04;
                    if s.conf >= 0.6 && s.inliers >= 25 && far > diag && self.refs.len() < self.cx.opts.max_refs {
                        let (excl, sp) = (self.excl, self.cx.space);
                        let ex = move |q: [f64; 2]| excl(t, sp.layer(q));
                        if let Some(r) = self.cx.make_ref(&cur, &s.h, &ex) {
                            self.refs.push(r);
                            self.family.push(self.refs.len() - 1);
                        }
                    }
                }
                None => {
                    ch.lost = true;
                    ch.since += 1;
                    ch.h1 = None;
                    ch.h2 = None;
                }
            }
            ch.thumb = Some(cur.thumb);
            self.put(t, status, sol);
        }
        true
    }

    fn put(&mut self, t: usize, status: FrameStatus, s: Option<Solved>) {
        let i = t - self.first;
        let old = self.out.get(i).and_then(|o| o.as_ref());
        match (old, &s) {
            (Some(_), None) => return,
            // Two passes met on this frame: the more confident measurement stays.
            (Some((st, o)), Some(n)) if st.measured() && o.conf >= n.conf => return,
            _ => {}
        }
        let s = s.unwrap_or(Solved { h: Homography::IDENTITY, features: 0, inliers: 0, cells: 0, rms: 0.0, conf: 0.0 });
        if let Some(slot) = self.out.get_mut(i) {
            *slot = Some((status, s));
        }
    }
}

/// Track the surface. `fetch` returns the (raw, un-lettered) frame and its layer offset;
/// `exclude(frame, layer_px)` says where moving things (player, weapon, HUD) must not be tracked;
/// `progress(done, total)` returns `false` to cancel.
pub fn track_surface(
    setup: &SurfaceSetup,
    opts: &SurfaceOptions,
    fetch: &mut Fetch<'_>,
    exclude: &Exclude<'_>,
    progress: &mut Progress<'_>,
) -> Option<SurfaceTrack> {
    let mut opts = opts.clone();
    // The options come from users and agents: bound them so a huge grid cannot exhaust memory.
    opts.cells = opts.cells.map(|c| c.clamp(1, MAX_CELLS));
    opts.per_cell = opts.per_cell.clamp(1, 64);
    opts.max_refs = opts.max_refs.clamp(1, 32);
    let opts = &opts;
    let (first, last, rf) = (setup.first.min(setup.ref_frame), setup.last.max(setup.ref_frame), setup.ref_frame);
    let (img0, off0) = fetch(rf)?;
    let factor = analysis_factor(img0.width, img0.height, opts.analysis_side);
    let space = Space { factor: factor as f64, offset: off0 };
    let region: Vec<[f64; 2]> = setup.region.iter().map(|p| space.plane(*p)).collect();
    if region.len() < 3 {
        return None;
    }
    let bb = bounds(&region);
    let quad = [[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]];
    let target = setup.corners.map(|p| space.plane(p));
    let (pw, ph) = (img0.width as f64 / factor as f64, img0.height as f64 / factor as f64);
    let cx = Ctx { opts: opts.clone(), space, region, quad, target, size: [pw, ph] };
    let base = prep(&img0, off0, factor);
    let ex0 = |q: [f64; 2]| exclude(rf, space.layer(q));
    let r0 = cx.make_ref(&base, &Homography::IDENTITY, &ex0)?;
    let n = last - first + 1;
    let mut run = Run { cx, refs: vec![r0], family: vec![0], out: (0..n).map(|_| None).collect(), first, fetch, excl: exclude, cuts: vec![] };
    let ref_sol = Solved { h: Homography::IDENTITY, features: run.refs[0].feats.len(), inliers: run.refs[0].feats.len(), cells: 12, rms: 0.0, conf: 1.0 };
    run.out[rf - first] = Some((FrameStatus::Reference, ref_sol));
    // Anchors: the reference frame and every usable pin, each with its pose and thumbnail.
    let mut anchors: Vec<(usize, Homography, Vec<f32>, usize)> = vec![(rf, Homography::IDENTITY, base.thumb.clone(), 0)];
    let mut skipped = vec![];
    for (pf, pc) in &setup.pins {
        let mut skip = |why: &str| skipped.push(SkippedPin { frame: *pf, reason: why.to_string() });
        if *pf < first || *pf > last {
            skip("outside the analysed frames");
            continue;
        }
        if anchors.iter().any(|a| a.0 == *pf) {
            skip(if *pf == rf { "this is the reference frame (move the reference instead)" } else { "another pin is already on this frame" });
            continue;
        }
        let Some(h) = Homography::from_points(target, pc.map(|p| space.plane(p))) else {
            skip("the corners do not form a valid quadrilateral");
            continue;
        };
        let Some((img, off)) = (run.fetch)(*pf) else {
            skip("the frame could not be read");
            continue;
        };
        if off != space.offset {
            skip("the frame has another size or offset than the reference");
            continue;
        }
        let pp = prep(&img, off, factor);
        let ex = |q: [f64; 2]| exclude(*pf, space.layer(q));
        let Some(r) = run.cx.make_ref(&pp, &h, &ex) else {
            skip("not enough detail on this frame to trust it as a reference");
            continue;
        };
        run.refs.push(r);
        let n_feat = run.refs.last().map_or(0, |r| r.feats.len());
        run.out[*pf - first] = Some((FrameStatus::Reference, Solved { h, features: n_feat, inliers: n_feat, cells: 12, rms: 0.0, conf: 1.0 }));
        anchors.push((*pf, h, pp.thumb, run.refs.len() - 1));
    }
    anchors.sort_by_key(|a| a.0);
    let mut done = 0;
    let seed = |h: Homography, thumb: &Vec<f32>| Chain { good: Some(h), h1: Some(h), h2: None, thumb: Some(thumb.clone()), lost: false, ..Default::default() };
    for (k, (a, h, thumb, own)) in anchors.iter().enumerate() {
        let next = anchors.get(k + 1).map_or(last + 1, |n| n.0);
        let prev = if k == 0 { first } else { anchors[k - 1].0 + 1 };
        let fwd: Vec<usize> = (a + 1..next).collect();
        let bwd: Vec<usize> = (prev..*a).rev().collect();
        if !run.pass(&fwd, *own, seed(*h, thumb), progress, &mut done, n) || !run.pass(&bwd, *own, seed(*h, thumb), progress, &mut done, n) {
            return None;
        }
    }
    if !run.fill_gaps(first, progress) {
        return None;
    }
    let mut track = run.finish(setup, factor);
    track.skipped_pins = skipped;
    Some(track)
}

impl Run<'_> {
    /// Measured frame at index `i` (not interpolated, not lost).
    fn measured(&self, i: usize) -> Option<&Solved> {
        self.out.get(i)?.as_ref().filter(|(s, _)| s.measured()).map(|(_, s)| s)
    }

    /// Analyse each blackout backwards from the frame where the surface came back, then bridge
    /// what is left if the gap is short.
    fn fill_gaps(&mut self, first: usize, progress: &mut Progress<'_>) -> bool {
        let n = self.out.len();
        let mut i = 0;
        while i < n {
            if self.measured(i).is_some() {
                i += 1;
                continue;
            }
            let a = i;
            while i < n && self.measured(i).is_none() {
                i += 1;
            }
            let b = i - 1;
            // Backwards from the first measured frame after the gap.
            if i < n
                && let (Some(r), Some(r2)) = (self.measured(i).cloned(), self.measured((i + 1).min(n - 1)).cloned())
            {
                let ch = Chain { good: Some(r.h), h1: Some(r.h), h2: (i + 1 < n).then_some(r2.h), thumb: None, lost: true, ..Default::default() };
                let order: Vec<usize> = (a..=b).rev().map(|k| k + first).collect();
                let mut fails = 0;
                let mut ch = ch;
                for t in order {
                    if !progress(n, n) {
                        return false;
                    }
                    let Some(cur) = self.frame(t) else { break };
                    let (status, sol) = self.step(t, &cur, &mut ch);
                    match sol {
                        Some(s) => {
                            ch.h2 = ch.h1;
                            ch.h1 = Some(s.h);
                            ch.good = Some(s.h);
                            if let (Some(a), Some(b)) = (&ch.h1, &ch.h2)
                                && let Some(bi) = b.inverse()
                            {
                                ch.vel = Some(a.then_after(&bi));
                            }
                            ch.since = 0;
                            fails = 0;
                            self.put(t, if status == FrameStatus::Weak { FrameStatus::Weak } else { FrameStatus::Recovered }, Some(s));
                        }
                        None => {
                            fails += 1;
                            if fails >= 3 {
                                break;
                            }
                        }
                    }
                }
            }
        }
        // Bridge short gaps between measured frames; mark them as guesses.
        let mut i = 0;
        while i < n {
            if self.measured(i).is_some() {
                i += 1;
                continue;
            }
            let a = i;
            while i < n && self.measured(i).is_none() {
                i += 1;
            }
            let b = i - 1;
            let left = a.checked_sub(1).and_then(|k| self.measured(k)).cloned();
            let right = if i < n { self.measured(i).cloned() } else { None };
            let len = b - a + 1;
            for k in a..=b {
                let st = match (&left, &right) {
                    (Some(l), Some(r)) if len <= self.cx.opts.max_gap => {
                        let t = (k - a + 1) as f64 / (len + 1) as f64;
                        let pts = |h: &Homography| self.cx.quad.map(|p| h.apply(p));
                        let (pl, pr) = (pts(&l.h), pts(&r.h));
                        let mix: [[f64; 2]; 4] = std::array::from_fn(|j| [pl[j][0] + (pr[j][0] - pl[j][0]) * t, pl[j][1] + (pr[j][1] - pl[j][1]) * t]);
                        Homography::from_points(self.cx.quad, mix)
                            .map(|h| (FrameStatus::Interpolated, Solved { h, features: 0, inliers: 0, cells: 0, rms: 0.0, conf: 0.15 }))
                    }
                    _ => None,
                };
                let keep = st.or_else(|| {
                    let h = left.as_ref().or(right.as_ref()).map(|s| s.h).unwrap_or(Homography::IDENTITY);
                    let was_cut = matches!(self.out[k].as_ref().map(|o| o.0), Some(FrameStatus::Cut));
                    Some((if was_cut { FrameStatus::Cut } else { FrameStatus::Lost }, Solved { h, features: 0, inliers: 0, cells: 0, rms: 0.0, conf: 0.0 }))
                });
                self.out[k] = keep;
            }
        }
        true
    }

    /// Smooth, then convert to layer pixels.
    fn finish(mut self, setup: &SurfaceSetup, factor: usize) -> SurfaceTrack {
        self.smooth();
        let sp = self.cx.space;
        let frames = self
            .out
            .iter()
            .enumerate()
            .map(|(i, o)| {
                let (status, s) =
                    o.clone().unwrap_or((FrameStatus::Lost, Solved { h: Homography::IDENTITY, features: 0, inliers: 0, cells: 0, rms: 0.0, conf: 0.0 }));
                let corners = self.cx.target.map(|p| sp.layer(s.h.apply(p)));
                FrameSolution {
                    frame: self.first + i,
                    status,
                    confidence: s.conf,
                    visible: status.measured() && s.conf >= self.cx.opts.reject_conf,
                    features: s.features,
                    inliers: s.inliers,
                    cells: s.cells,
                    rms_px: s.rms,
                    corners,
                    homography: sp.lift(&s.h).0,
                }
            })
            .collect();
        let mut cuts = self.cuts;
        cuts.sort_unstable();
        cuts.dedup();
        let ref_features = self.refs.first().map(|r| r.feats.iter().map(|f| sp.layer(f.s)).collect()).unwrap_or_default();
        SurfaceTrack { ref_frame: setup.ref_frame, analysis_factor: factor, frames, cuts, ref_features, skipped_pins: vec![] }
    }

    /// Zero-phase Savitzky–Golay (window 5, quadratic) on the four probe points of each run of
    /// measured frames. The correction is capped, so real motion is never smoothed away.
    fn smooth(&mut self) {
        const SG: [f64; 5] = [-3.0 / 35.0, 12.0 / 35.0, 17.0 / 35.0, 12.0 / 35.0, -3.0 / 35.0];
        let cap = self.cx.opts.smooth_px / self.cx.space.factor;
        let n = self.out.len();
        let pts: Vec<Option<[[f64; 2]; 4]>> = self.out.iter().map(|o| o.as_ref().filter(|(s, _)| s.measured()).map(|(_, s)| self.cx.map_quad(&s.h))).collect();
        for i in 2..n.saturating_sub(2) {
            if !(i - 2..=i + 2).all(|k| pts[k].is_some()) || !matches!(self.out[i].as_ref().map(|o| o.0), Some(FrameStatus::Tracked | FrameStatus::Recovered)) {
                continue;
            }
            let mut q = [[0.0; 2]; 4];
            for j in 0..4 {
                let mut m = [0.0; 2];
                for (k, w) in SG.iter().enumerate() {
                    if let Some(p) = &pts[i + k - 2] {
                        m[0] += w * p[j][0];
                        m[1] += w * p[j][1];
                    }
                }
                let raw = pts[i].map(|p| p[j]).unwrap_or(m);
                let d = [m[0] - raw[0], m[1] - raw[1]];
                let len = d[0].hypot(d[1]);
                let k = if len > cap { cap / len } else { 1.0 };
                q[j] = [raw[0] + d[0] * k, raw[1] + d[1] * k];
            }
            if let Some(h) = Homography::from_points(self.cx.quad, q)
                && self.cx.quad_ok(&h, None)
                && let Some((_, s)) = self.out[i].as_mut()
            {
                s.h = h;
            }
        }
    }
}

/// A point used only to *measure* a track: found at full resolution, away from the tracker's own
/// features, and re-located by local correlation on each frame.
pub struct CheckPoint {
    /// Layer pixels on the reference frame.
    pub pos: [f64; 2],
    p: [f64; 2],
    patches: Vec<Option<Patch>>,
}

/// Up to `want` check points inside `region` (layer pixels) on the reference image, at least
/// `avoid_px` away from every point of `avoid` (layer pixels), spread over the region.
pub fn check_points(img: &Image, offset: [f64; 2], region: &[[f64; 2]], avoid: &[[f64; 2]], avoid_px: f64, want: usize) -> Vec<CheckPoint> {
    let pr = prep(img, offset, 1);
    let sp = Space { factor: 1.0, offset };
    let poly: Vec<[f64; 2]> = region.iter().map(|p| sp.plane(*p)).collect();
    let inside = |p: [f64; 2]| inside_polygon(&poly, p);
    let opts = CornerOpts { max_features: 600, min_distance: 12.0, quality: 0.01, window: 2, border: R as usize + 6 };
    let pts: Vec<[f64; 2]> =
        good_features(&pr.pyr, &opts, Some(&inside)).into_iter().filter(|p| avoid.iter().all(|a| dist(sp.layer(*p), *a) > avoid_px)).collect();
    let step = (pts.len() / want.max(1)).max(1);
    pts.into_iter()
        .step_by(step)
        .take(want)
        .filter_map(|p| {
            let patches: Vec<Option<Patch>> =
                pr.pyr.levels.iter().enumerate().map(|(l, pl)| make_patch(pl, [p[0] / (1u32 << l) as f64, p[1] / (1u32 << l) as f64])).collect();
            patches.first()?.as_ref()?;
            Some(CheckPoint { pos: sp.layer(p), p, patches })
        })
        .collect()
}

/// How far (layer pixels) each check point is from where `h` (reference layer → this frame's
/// layer pixels) puts it, found by local correlation. `None` when the point can't be matched
/// (hidden, or correlation below 0.8), so a hidden frame is never scored as exact.
pub fn check_slips(cps: &[CheckPoint], cur: &Image, offset: [f64; 2], h: &Homography) -> Vec<Option<f64>> {
    let pr = prep(cur, offset, 1);
    let sp = Space { factor: 1.0, offset };
    let t = |s: f64| Homography::translation([s * offset[0], s * offset[1]]);
    let hp = t(1.0).then_after(&h.then_after(&t(-1.0)));
    let _ = sp;
    cps.par_iter()
        .map(|c| {
            let (q, z) = track_one(&c.patches, &pr.pyr, c.p, &hp, 3)?;
            (z >= 0.8).then(|| dist(q, hp.apply(c.p)))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(i: i64, j: i64) -> f64 {
        let mut v = (i.wrapping_mul(73856093) ^ j.wrapping_mul(19349663)) as u64;
        v ^= v >> 13;
        v = v.wrapping_mul(0x5bd1e995);
        v ^= v >> 15;
        (v % 1000) as f64 / 1000.0
    }

    fn noise(x: f64, y: f64, cell: f64) -> f64 {
        let (fx, fy) = (x / cell, y / cell);
        let (i, j) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - i, fy - j);
        let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
        let (i, j) = (i as i64, j as i64);
        let a = hash(i, j) + (hash(i + 1, j) - hash(i, j)) * sx;
        let b = hash(i, j + 1) + (hash(i + 1, j + 1) - hash(i, j + 1)) * sx;
        a + (b - a) * sy
    }

    /// The wall's pattern in surface pixels.
    fn wall(x: f64, y: f64) -> f64 {
        0.25 + 0.5 * (0.5 * noise(x, y, 9.0) + 0.3 * noise(x, y, 23.0) + 0.2 * noise(x, y, 5.0))
    }

    const W: u32 = 320;
    const H: u32 = 180;

    /// A synthetic shot of a 200 × 120 wall: a known perspective pose per frame, optional
    /// flicker, sparks, a full blackout and a cut.
    struct Shot {
        flicker: bool,
        sparks: bool,
        black: std::ops::Range<usize>,
        cut_at: Option<usize>,
        pose: fn(usize) -> Homography,
    }

    fn gentle(t: usize) -> Homography {
        let a = (t as f64 * 0.6).to_radians();
        let s = 1.0 + 0.004 * t as f64;
        Homography([
            [s * a.cos(), -s * a.sin(), 60.0 + 2.2 * t as f64],
            [s * a.sin(), s * a.cos(), 30.0 + 0.9 * t as f64],
            [0.00004 * t as f64, 0.00002 * t as f64, 1.0],
        ])
    }

    impl Shot {
        fn frame(&self, t: usize) -> Image {
            let mut im = Image::new(W, H);
            let inv = (self.pose)(t).inverse().unwrap_or(Homography::IDENTITY);
            let cut = self.cut_at.is_some_and(|c| t >= c);
            for y in 0..H {
                for x in 0..W {
                    let p = [x as f64 + 0.5, y as f64 + 0.5];
                    let s = inv.apply(p);
                    let mut v = if cut {
                        0.2 + 0.5 * noise(p[0] + 300.0, p[1], 6.0)
                    } else if s[0] >= 0.0 && s[0] < 200.0 && s[1] >= 0.0 && s[1] < 120.0 {
                        wall(s[0], s[1])
                    } else {
                        0.15 + 0.1 * noise(p[0], p[1], 40.0)
                    };
                    if self.flicker && t % 7 == 3 {
                        v = (v * 1.5 + 0.2).min(1.0);
                    }
                    if self.black.contains(&t) {
                        v = 0.5 + 0.05 * noise(p[0] * 0.3, p[1] * 0.3, 20.0);
                    }
                    if self.sparks {
                        for k in 0..6 {
                            let c = [(hash(k, 1) * 300.0 + 11.0 * t as f64) % 320.0, (hash(k, 2) * 160.0 + 7.0 * t as f64) % 180.0];
                            if (p[0] - c[0]).hypot(p[1] - c[1]) < 3.0 {
                                v = 1.0;
                            }
                        }
                    }
                    im.set(x, y, [v as f32, v as f32, v as f32, 1.0]);
                }
            }
            im
        }
    }

    fn run(shot: &Shot, n: usize) -> SurfaceTrack {
        let setup = SurfaceSetup {
            ref_frame: 0,
            first: 0,
            last: n - 1,
            region: vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]],
            corners: [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]],
            pins: vec![],
        };
        let opts = SurfaceOptions { analysis_side: 320, ..Default::default() };
        let mut cache: Vec<(usize, Arc<Image>)> = vec![];
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> {
            if let Some((_, i)) = cache.iter().find(|(k, _)| *k == t) {
                return Some((i.clone(), [0.0; 2]));
            }
            let im = Arc::new(shot.frame(t));
            cache.push((t, im.clone()));
            Some((im, [0.0; 2]))
        };
        track_surface(&setup, &opts, &mut fetch, &|_, _| false, &mut |_, _| true).expect("tracked")
    }

    /// A hard turn: 1.2 degrees a frame with perspective, the horizon staying out of the picture.
    fn hard(t: usize) -> Homography {
        let a = (t as f64 * 1.2).to_radians();
        Homography([[a.cos(), -a.sin(), 70.0 + 1.5 * t as f64], [a.sin(), a.cos(), 25.0 + 1.2 * t as f64], [0.0004 * t as f64, 0.0003 * t as f64, 1.0]])
    }

    /// The pose is defined for the wall's own pixels; the user's region sits at the same pixels
    /// of the reference frame, so the surface coordinates are the reference frame's.
    fn err(track: &SurfaceTrack, t: usize, pose: fn(usize) -> Homography) -> f64 {
        let f = &track.frames[t];
        let r0 = pose(0).inverse().unwrap_or(Homography::IDENTITY);
        let corners = [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]];
        (0..4).map(|j| dist(f.corners[j], pose(t).apply(r0.apply(corners[j])))).fold(0.0, f64::max)
    }

    #[test]
    fn follows_a_perspective_pan_through_flicker_and_sparks() {
        let t = run(&Shot { flicker: true, sparks: true, black: 0..0, cut_at: None, pose: gentle }, 30);
        for k in 1..30 {
            assert!(t.frames[k].status.measured(), "frame {k}: {:?}", t.frames[k].status);
            assert!(err(&t, k, gentle) < 1.5, "frame {k}: corner error {}", err(&t, k, gentle));
        }
    }

    #[test]
    fn a_blackout_is_marked_not_tracked_and_the_wall_is_found_again_without_a_jump() {
        let t = run(&Shot { flicker: false, sparks: false, black: 10..16, cut_at: None, pose: gentle }, 28);
        for k in 10..16 {
            assert!(!t.frames[k].visible, "frame {k} must not be shown as tracked");
            assert!(!t.frames[k].status.measured() || t.frames[k].confidence < 0.5, "frame {k}: {:?}", t.frames[k].status);
        }
        for k in (1..10).chain(16..28) {
            assert!(t.frames[k].status.measured(), "frame {k}: {:?}", t.frames[k].status);
            assert!(err(&t, k, gentle) < 2.0, "frame {k}: corner error {}", err(&t, k, gentle));
        }
    }

    #[test]
    fn a_hard_turn_with_strong_perspective_is_followed() {
        let t = run(&Shot { flicker: false, sparks: false, black: 0..0, cut_at: None, pose: hard }, 14);
        for k in 1..14 {
            assert!(t.frames[k].status.measured(), "frame {k}: {:?}", t.frames[k].status);
            assert!(err(&t, k, hard) < 2.5, "frame {k}: corner error {}", err(&t, k, hard));
        }
    }

    #[test]
    fn zero_cells_in_the_options_do_not_panic() {
        let setup = SurfaceSetup {
            ref_frame: 0,
            first: 0,
            last: 3,
            region: vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]],
            corners: [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]],
            pins: vec![],
        };
        let opts = SurfaceOptions { analysis_side: 320, cells: [0, 0], per_cell: 0, max_refs: 0, ..Default::default() };
        let shot = Shot { flicker: false, sparks: false, black: 0..0, cut_at: None, pose: gentle };
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((Arc::new(shot.frame(t)), [0.0; 2])) };
        // One feature per cell is too few for a reference, so no track; the point is not to panic.
        assert!(track_surface(&setup, &opts, &mut fetch, &|_, _| false, &mut |_, _| true).is_none());
    }

    #[test]
    fn the_pose_check_does_not_depend_on_the_sign_of_the_matrix() {
        let region = vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]];
        let bb = bounds(&region);
        let cx = Ctx {
            opts: SurfaceOptions::default(),
            space: Space { factor: 1.0, offset: [0.0; 2] },
            quad: [[bb[0], bb[1]], [bb[2], bb[1]], [bb[2], bb[3]], [bb[0], bb[3]]],
            target: [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]],
            region,
            size: [320.0, 180.0],
        };
        let h = gentle(10);
        let flipped = Homography(h.0.map(|r| r.map(|v| -v)));
        assert!(cx.quad_ok(&h, None));
        assert!(cx.quad_ok(&flipped, None), "the same transform written with the opposite sign must pass too");
    }

    #[test]
    fn cancelling_stops_the_track() {
        let setup = SurfaceSetup {
            ref_frame: 0,
            first: 0,
            last: 6,
            region: vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]],
            corners: [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]],
            pins: vec![],
        };
        let shot = Shot { flicker: false, sparks: false, black: 0..0, cut_at: None, pose: gentle };
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((Arc::new(shot.frame(t)), [0.0; 2])) };
        let opts = SurfaceOptions { analysis_side: 320, ..Default::default() };
        assert!(track_surface(&setup, &opts, &mut fetch, &|_, _| false, &mut |done, _| done < 2).is_none());
    }

    #[test]
    fn a_cut_ends_the_surface_and_does_not_jump_to_another_wall() {
        let t = run(&Shot { flicker: false, sparks: false, black: 0..0, cut_at: Some(12), pose: gentle }, 20);
        assert!(t.cuts.contains(&12), "cuts {:?}", t.cuts);
        for k in 12..20 {
            assert!(!t.frames[k].visible, "frame {k} after the cut must not be tracked");
        }
    }

    #[test]
    fn a_pinned_frame_is_exact_and_pulls_its_neighbours_but_not_the_reference() {
        let corners = [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]];
        let shift = [5.0, 3.0];
        let r0 = gentle(0).inverse().unwrap_or(Homography::IDENTITY);
        let pinned = [0, 1, 2, 3].map(|j| {
            let q = gentle(10).apply(r0.apply(corners[j]));
            [q[0] + shift[0], q[1] + shift[1]]
        });
        let setup = SurfaceSetup {
            ref_frame: 0,
            first: 0,
            last: 19,
            region: vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]],
            corners,
            pins: vec![(10, pinned)],
        };
        let shot = Shot { flicker: false, sparks: false, black: 0..0, cut_at: None, pose: gentle };
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((Arc::new(shot.frame(t)), [0.0; 2])) };
        let opts = SurfaceOptions { analysis_side: 320, ..Default::default() };
        let t = track_surface(&setup, &opts, &mut fetch, &|_, _| false, &mut |_, _| true).expect("a track");
        assert_eq!(t.frames[10].status, FrameStatus::Reference);
        for j in 0..4 {
            assert!(dist(t.frames[10].corners[j], pinned[j]) < 0.05, "pin corner {j}: {:?} vs {:?}", t.frames[10].corners[j], pinned[j]);
        }
        // Next to the pin the corners carry the correction; the reference frame keeps its own.
        let want = (0..4).map(|j| {
            let q = gentle(11).apply(r0.apply(corners[j]));
            dist(t.frames[11].corners[j], [q[0] + shift[0], q[1] + shift[1]])
        });
        assert!(want.fold(0.0, f64::max) < 1.5, "frame 11 does not follow the pin");
        assert!(err(&t, 0, gentle) < 0.05, "the pin moved the reference frame");
    }

    fn setup_with(pins: Vec<(usize, [[f64; 2]; 4])>) -> SurfaceSetup {
        SurfaceSetup {
            ref_frame: 0,
            first: 0,
            last: 11,
            region: vec![[60.0, 35.0], [250.0, 35.0], [250.0, 135.0], [60.0, 135.0]],
            corners: [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]],
            pins,
        }
    }

    #[test]
    fn pins_that_cannot_be_used_are_reported_not_dropped() {
        let quad = [[80.0, 60.0], [150.0, 60.0], [150.0, 90.0], [80.0, 90.0]];
        // Frames 5..8 are black: a pin there has nothing to match. A pin on the reference frame is no correction.
        let shot = Shot { flicker: false, sparks: false, black: 5..9, cut_at: None, pose: gentle };
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((Arc::new(shot.frame(t)), [0.0; 2])) };
        let opts = SurfaceOptions { analysis_side: 320, ..Default::default() };
        let pins = vec![(6, quad), (0, quad), (99, quad)];
        let t = track_surface(&setup_with(pins), &opts, &mut fetch, &|_, _| false, &mut |_, _| true).expect("a track");
        let mut frames: Vec<usize> = t.skipped_pins.iter().map(|p| p.frame).collect();
        frames.sort_unstable();
        assert_eq!(frames, vec![0, 6, 99], "{:?}", t.skipped_pins);
        assert!(t.skipped_pins.iter().all(|p| !p.reason.is_empty()));
    }

    #[test]
    fn a_huge_feature_grid_is_bounded() {
        let shot = Shot { flicker: false, sparks: false, black: 0..0, cut_at: None, pose: gentle };
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((Arc::new(shot.frame(t)), [0.0; 2])) };
        let opts = SurfaceOptions { analysis_side: 320, cells: [100_000, 100_000], per_cell: 1_000_000, max_refs: usize::MAX, ..Default::default() };
        // Without a bound this asks for tens of gigabytes; with it the track simply runs.
        let t = track_surface(&setup_with(vec![]), &opts, &mut fetch, &|_, _| false, &mut |_, _| true).expect("a track");
        assert_eq!(t.frames.len(), 12);
    }
}
