//! Measure the planar surface tracker against the old mask tracker on real footage.
//!
//! `surface_eval <dir> [--video] [--only N] [--options JSON] [--out NAME] [--checks NAME]`
//!
//! `--out` names the results folder (default `results`). `--checks` takes the check points' "not
//! on a tracker feature" list from another run's folder, so two option sets are scored on the same
//! points; options that change which features are picked (`perCell`, `cells`, `analysisSide`) may
//! then be scored on their own features and look better than they are. `summary.md` is written
//! only without `--only`.
//!
//! `<dir>` holds `frames.raw` (rgb24 frames, in the order of `list.txt`, of the size
//! `segments.json` names; 1920x1080 for a plain list) in `cache/`, `segments.json` and `list.txt`.
//!
//! Without `--checks` the score never uses the tracker's own features: independent check points
//! are found at full resolution and re-located by local correlation (see
//! `surface::check_points`). A frame whose points can't be found counts as not verifiable, never
//! as exact.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;

use effectcraft_raster::Image;
use effectcraft_track::fit::Model;
use effectcraft_track::mask::MaskTracker;
use effectcraft_track::surface::{SurfaceOptions, SurfaceSetup, SurfaceTrack, check_points, check_slips, track_surface};
use effectcraft_track::{Frame, Homography};
use rayon::prelude::*;
use serde::Deserialize;

/// Screen-fixed game interface and the player's weapon (x0, y0, x1, y1 in source pixels): what a
/// user would paint as exclusion masks. Both trackers' scores ignore points inside them. These are
/// the defaults of a plain list `segments.json` (the 1920 x 1080 `base.mp4` clips); an object
/// `segments.json` brings its own size, frame rate and rectangles.
const EXCLUDE: [[f64; 4]; 7] = [
    [0.0, 0.0, 720.0, 300.0],
    [480.0, 0.0, 1500.0, 95.0],
    [1500.0, 0.0, 1920.0, 300.0],
    [40.0, 690.0, 660.0, 1080.0],
    [1300.0, 830.0, 1920.0, 1080.0],
    [700.0, 690.0, 1280.0, 830.0],
    [600.0, 830.0, 1330.0, 1080.0],
];

fn excluded(rects: &[[f64; 4]], p: [f64; 2]) -> bool {
    rects.iter().any(|r| p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3])
}

/// `segments.json` as an object: says how the footage was extracted. (A plain list of clips means
/// 1920 x 1080 at 60 fps with the default exclusion rectangles.)
#[derive(Deserialize)]
struct Config {
    width: usize,
    height: usize,
    fps: f64,
    exclude: Vec<[f64; 4]>,
    segments: Vec<Seg>,
}

#[derive(Deserialize)]
struct Seg {
    name: String,
    start: usize,
    end: usize,
    /// A clear frame to mark the surface on (defaults to `start`).
    #[serde(default, rename = "ref")]
    ref_frame: Option<usize>,
    region: Vec<[f64; 2]>,
    /// More exclusion rectangles for this clip only: what is not on the surface (a tree in front
    /// of the wall, a game marker). The tracker skips them and no check point is taken there.
    /// Each is x0, y0, x1, y1 (corners), not x, y, w, h like `track.surface`'s `exclude`.
    #[serde(default)]
    exclude: Vec<[f64; 4]>,
}

struct Footage {
    w: usize,
    h: usize,
    fps: f64,
    file: File,
    index: HashMap<usize, usize>,
    cache: Vec<(usize, Arc<Image>)>,
}

impl Footage {
    fn raw(&mut self, n: usize) -> Vec<u8> {
        let i = self.index[&n];
        let mut buf = vec![0u8; self.w * self.h * 3];
        self.file.seek(SeekFrom::Start((i * self.w * self.h * 3) as u64)).expect("seek");
        self.file.read_exact(&mut buf).expect("read");
        buf
    }
    fn image(&mut self, n: usize) -> Arc<Image> {
        if let Some((_, i)) = self.cache.iter().find(|(k, _)| *k == n) {
            return i.clone();
        }
        let raw = self.raw(n);
        let mut img = Image::new(self.w as u32, self.h as u32);
        img.data
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, p)| *p = [raw[3 * i] as f32 / 255.0, raw[3 * i + 1] as f32 / 255.0, raw[3 * i + 2] as f32 / 255.0, 1.0]);
        let img = Arc::new(img);
        self.cache.push((n, img.clone()));
        // About 0.5 GB of decoded frames at most (an `Image` is 16 bytes a pixel).
        if self.cache.len() > ((512usize << 20) / (self.w * self.h * 16)).clamp(2, 8) {
            self.cache.remove(0);
        }
        img
    }
}

fn quantile(v: &mut [f64], q: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Per-frame outcome of one method.
#[derive(Clone, Default)]
struct Row {
    frame: usize,
    visible: bool,
    status: String,
    verified: usize,
    median: f64,
    valid: bool,
    h: [[f64; 3]; 3],
}

struct Score {
    rows: Vec<Row>,
    all_slips: Vec<f64>,
}

fn score(foot: &mut Footage, seg: &Seg, cps: &[effectcraft_track::surface::CheckPoint], poses: &[(bool, String, Homography, [[f64; 2]; 4])]) -> Score {
    let mut rows = vec![];
    let mut all = vec![];
    for (i, (visible, status, h, _)) in poses.iter().enumerate() {
        let n = seg.start + i;
        let img = foot.image(n);
        let s: Vec<f64> = check_slips(cps, &img, [0.0; 2], h).into_iter().flatten().collect();
        let mut m = s.clone();
        let median = quantile(&mut m, 0.5);
        let valid = s.len() >= 3 && median <= 2.0;
        if valid {
            all.extend(s.iter().copied());
        }
        rows.push(Row { frame: n, visible: *visible, status: status.clone(), verified: s.len(), median, valid, h: h.0 });
    }
    Score { rows, all_slips: all }
}

fn longest_run(rows: &[Row], bad: impl Fn(&Row) -> bool) -> usize {
    let (mut best, mut cur) = (0, 0);
    for r in rows {
        cur = if bad(r) { cur + 1 } else { 0 };
        best = best.max(cur);
    }
    best
}

/// Frames from the first one that is not visible to the next one that is (a surface that never
/// comes back counts every frame to the end).
fn recovery_frames(rows: &[Row]) -> usize {
    let mut lost = 0;
    let mut total = 0;
    for r in rows {
        if r.visible {
            total += lost;
            lost = 0;
        } else {
            lost += 1;
        }
    }
    total + lost
}

fn warp_quad(h: &Homography, target: &[[f64; 2]; 4]) -> [[f64; 2]; 4] {
    target.map(|p| h.apply(p))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(args.get(1).expect("usage: surface_eval <dir> [--video]"));
    let video = args.iter().any(|a| a == "--video");
    // `--options '{"maxRefs":1}'` overrides the tracker's defaults (the same JSON `track.surface` takes).
    let options: SurfaceOptions = args
        .iter()
        .position(|a| a == "--options")
        .and_then(|i| args.get(i + 1))
        .map(|j| serde_json::from_str(j).expect("--options: a JSON object of SurfaceOptions"))
        .unwrap_or_default();
    let only: Option<usize> = args.iter().position(|a| a == "--only").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok());
    let text = std::fs::read_to_string(dir.join("segments.json")).expect("segments.json");
    // Decide by the first character, so a missing field is named by serde instead of "no variant matched".
    let (w, h, fps, excl, segs) = if text.trim_start().starts_with('[') {
        (1920, 1080, 60.0, EXCLUDE.to_vec(), serde_json::from_str(&text).expect("segments.json (list of clips)"))
    } else {
        let c: Config = serde_json::from_str(&text).expect("segments.json (object: width, height, fps, exclude, segments)");
        (c.width, c.height, c.fps, c.exclude, c.segments)
    };
    let list: Vec<usize> = std::fs::read_to_string(dir.join("list.txt")).expect("list").split_whitespace().filter_map(|s| s.parse().ok()).collect();
    let mut foot = Footage {
        w,
        h,
        fps,
        file: File::open(dir.join("cache/frames.raw")).expect("frames.raw"),
        index: list.iter().enumerate().map(|(i, n)| (*n, i)).collect(),
        cache: vec![],
    };
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let res = dir.join(arg("--out").map_or("results", String::as_str));
    let checks = arg("--checks").map(|n| dir.join(n));
    std::fs::create_dir_all(&res).expect("results dir");
    let mut md = String::from(
        "| clip | method | frames | valid % | false lock | median slip (px) | p95 slip (px) | longest outage | recovery frames |\n|---|---|---|---|---|---|---|---|---|\n",
    );
    for (si, seg) in segs.iter().enumerate() {
        if only.is_some_and(|o| o != si) {
            continue;
        }
        let excl: Vec<[f64; 4]> = excl.iter().chain(&seg.exclude).copied().collect();
        let t0 = std::time::Instant::now();
        let n = seg.end - seg.start + 1;
        let bb = effectcraft_track::mask::bounds(&seg.region);
        let (cx, cy, hw, hh) = ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0, (bb[2] - bb[0]) * 0.2, (bb[3] - bb[1]) * 0.2);
        let target = [[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]];
        // New tracker.
        let rf = seg.ref_frame.unwrap_or(seg.start);
        let setup = SurfaceSetup { ref_frame: rf, first: seg.start, last: seg.end, region: seg.region.clone(), corners: target, pins: vec![] };
        let opts = options.clone();
        let foot_cell = std::cell::RefCell::new(&mut foot);
        let mut fetch = |t: usize| -> Option<(Arc<Image>, [f64; 2])> { Some((foot_cell.borrow_mut().image(t), [0.0; 2])) };
        let track: SurfaceTrack = track_surface(&setup, &opts, &mut fetch, &|_, p| excluded(&excl, p), &mut |_, _| true).expect("surface track");
        let t_new = t0.elapsed().as_secs_f64();
        // Old tracker: frame to frame, accumulated.
        let t1 = std::time::Instant::now();
        let first = foot.image(rf);
        let mut old_poses: Vec<(bool, String, Homography, [[f64; 2]; 4])> = vec![(false, "lost".to_string(), Homography::IDENTITY, target); n];
        old_poses[rf - seg.start] = (true, "reference".to_string(), Homography::IDENTITY, target);
        for order in [(rf + 1..=seg.end).collect::<Vec<_>>(), (seg.start..rf).rev().collect::<Vec<_>>()] {
            let mut old = MaskTracker::new(Model::Homography, seg.region.clone(), &Frame::new(&first));
            let mut acc = Homography::IDENTITY;
            let mut alive = true;
            for t in order {
                if alive {
                    let img = foot.image(t);
                    match old.step(&Frame::new(&img)) {
                        Some(s) => acc = s.motion.then_after(&acc),
                        None => alive = false,
                    }
                }
                old_poses[t - seg.start] = (alive, if alive { "tracked" } else { "lost" }.to_string(), acc, warp_quad(&acc, &target));
            }
        }
        let t_old = t1.elapsed().as_secs_f64();
        let new_poses: Vec<(bool, String, Homography, [[f64; 2]; 4])> =
            track.frames.iter().map(|f| (f.visible, format!("{:?}", f.status).to_lowercase(), Homography(f.homography), f.corners)).collect();
        // Independent check points on the reference frame.
        let avoid = match &checks {
            Some(d) => {
                let other = std::fs::read_to_string(d.join(format!("surface_{si}.json"))).expect("--checks: run that folder first");
                serde_json::from_str::<SurfaceTrack>(&other).expect("--checks: a surface_N.json").ref_features
            }
            None => track.ref_features.clone(),
        };
        let mut cps = check_points(&first, [0.0; 2], &seg.region, &avoid, 6.0, 120);
        cps.retain(|c| !excluded(&excl, c.pos));
        let s_old = score(&mut foot, seg, &cps, &old_poses);
        let s_new = score(&mut foot, seg, &cps, &new_poses);
        println!("[{}] {} ({} frames, {} check points) new {:.1}s old {:.1}s", si, seg.name, n, cps.len(), t_new, t_old);
        for (name, s) in [("old (frame-to-frame)", &s_old), ("new (planar surface)", &s_new)] {
            let valid = s.rows.iter().filter(|r| r.valid).count();
            let false_lock = s.rows.iter().filter(|r| r.visible && !r.valid && r.verified >= 3).count();
            let mut med: Vec<f64> = s.rows.iter().filter(|r| r.valid).map(|r| r.median).collect();
            let mut all = s.all_slips.clone();
            let outage = longest_run(&s.rows, |r| !r.valid);
            let rec = recovery_frames(&s.rows);
            md += &format!(
                "| {} | {} | {} | {:.0} | {} | {:.2} | {:.2} | {} | {} |\n",
                seg.name,
                name,
                n,
                100.0 * valid as f64 / n as f64,
                false_lock,
                quantile(&mut med, 0.5),
                quantile(&mut all, 0.95),
                outage,
                rec
            );
        }
        // Per-frame files.
        let mut csv = String::from("frame,old_visible,old_valid,old_verified,old_median,new_status,new_conf,new_visible,new_valid,new_verified,new_median\n");
        for i in 0..n {
            let (o, w) = (&s_old.rows[i], &s_new.rows[i]);
            csv += &format!(
                "{},{},{},{},{:.2},{},{:.2},{},{},{},{:.2}\n",
                o.frame, o.visible, o.valid, o.verified, o.median, w.status, track.frames[i].confidence, w.visible, w.valid, w.verified, w.median
            );
        }
        std::fs::write(res.join(format!("frames_{si}.csv")), csv).expect("csv");
        std::fs::write(res.join(format!("surface_{si}.json")), serde_json::to_string_pretty(&track).expect("json")).expect("json file");
        if video {
            make_video(&mut foot, &res, si, seg, &target, &s_old, &s_new);
        }
    }
    // Runs of one clip share the folder: each would leave a summary of its own clip only.
    if only.is_none() {
        std::fs::write(res.join("summary.md"), &md).expect("summary");
    }
    println!("{md}");
}

/// Old | new side by side at a quarter of the speed (a quarter of the footage's frame rate): a test grid
/// pinned to the tracked surface, with a bar on top (green tracked, amber weak, blue bridged,
/// red hidden).
fn make_video(foot: &mut Footage, res: &Path, si: usize, seg: &Seg, target: &[[f64; 2]; 4], old: &Score, new: &Score) {
    let out = res.join(format!("compare_{si}.mp4"));
    let cw = 960usize;
    let ch = (cw * foot.h / foot.w) & !1; // yuv420p needs even sizes
    let sc = foot.w as f64 / cw as f64;
    let mut ff = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{}x{}", cw * 2, ch),
            "-framerate",
            &format!("{}", foot.fps / 4.0),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&out)
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg");
    let mut stdin = ff.stdin.take().expect("stdin");
    let inner = [target[0], target[1], target[2], target[3]];
    let (tw, th) = (inner[1][0] - inner[0][0], inner[3][1] - inner[0][1]);
    for i in 0..=(seg.end - seg.start) {
        let raw = foot.raw(seg.start + i);
        let mut canvas = vec![0u8; cw * 2 * ch * 3];
        for (half, rows) in [&old.rows, &new.rows].into_iter().enumerate() {
            let r = &rows[i];
            let inv = Homography(r.h).inverse();
            for y in 0..ch {
                for x in 0..cw {
                    let src = (((y as f64 * sc) as usize) * foot.w + (x as f64 * sc) as usize) * 3;
                    let dst = (y * cw * 2 + half * cw + x) * 3;
                    let mut px = [raw[src] as f32, raw[src + 1] as f32, raw[src + 2] as f32];
                    if r.visible
                        && let Some(inv) = &inv
                    {
                        let u = inv.apply([(x as f64 + 0.5) * sc, (y as f64 + 0.5) * sc]);
                        let (a, b) = ((u[0] - inner[0][0]) / tw, (u[1] - inner[0][1]) / th);
                        if (0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b) {
                            let line = |v: f64, n: f64| (v * n - (v * n).round()).abs() < 0.04;
                            let edge = a < 0.02 || a > 0.98 || b < 0.03 || b > 0.97;
                            if edge {
                                px = [255.0, 230.0, 0.0];
                            } else if line(a, 8.0) || line(b, 4.0) {
                                px = [px[0] * 0.3 + 255.0 * 0.7, px[1] * 0.3, px[2] * 0.3 + 255.0 * 0.7];
                            }
                        }
                    }
                    if y < 10 {
                        px = match (r.visible, r.status.as_str()) {
                            (true, "weak") => [255.0, 160.0, 0.0],
                            (true, _) => [0.0, 200.0, 0.0],
                            (false, "interpolated") => [0.0, 120.0, 255.0],
                            _ => [220.0, 0.0, 0.0],
                        };
                    }
                    canvas[dst] = px[0] as u8;
                    canvas[dst + 1] = px[1] as u8;
                    canvas[dst + 2] = px[2] as u8;
                }
            }
        }
        stdin.write_all(&canvas).expect("write frame");
    }
    drop(stdin);
    let _ = ff.wait();
}
