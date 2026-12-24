//! H.264, HEVC and AV1 on the GPU: frames go to ffmpeg's `h264_nvenc` / `hevc_nvenc` /
//! `av1_nvenc` over a pipe, and its elementary stream (Annex B, or AV1 OBUs) comes back as MP4
//! samples. Opt-in with `EFFECTCRAFT_ENCODER=nvenc` (ffmpeg from PATH, or the path in
//! `EFFECTCRAFT_FFMPEG`); without it, or when ffmpeg cannot start, the built-in encoders are used.
//! No B-frames, so every sample has pts = dts and the edit list is not needed.

use std::io::{Read, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread::JoinHandle;
use std::time::Duration;

use craft_media::isobmff::{Av1Config, AvcConfig, CodecConfig, FourCc, HevcConfig, HevcNalArray, SampleEntry};
use effectcraft_project::render_queue::{OutputFormat, OutputModule, RateControlMode};
use effectcraft_time::FrameRate;

use super::{Codes, Packet, VideoEncoder, Yuv420, enc, rgba_to_yuv420, tag_nclx_limited};
use crate::{ExportError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Codec {
    H264,
    Hevc,
    Av1,
}

impl Codec {
    const ALL: [Codec; 3] = [Codec::H264, Codec::Hevc, Codec::Av1];
    fn encoder(self) -> &'static str {
        match self {
            Codec::H264 => "h264_nvenc",
            Codec::Hevc => "hevc_nvenc",
            Codec::Av1 => "av1_nvenc",
        }
    }
    fn muxer(self) -> &'static str {
        match self {
            Codec::H264 => "h264",
            Codec::Hevc => "hevc",
            Codec::Av1 => "obu",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rate {
    Bitrate(u32),
    /// Constant QP on the codec's own scale (HEVC 0–51, AV1 0–255).
    Qp(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub(crate) codec: Codec,
    /// 8, or 10 (HEVC Main 10, AV1 10-bit).
    pub(crate) bits: u8,
    pub(crate) rate: Rate,
    pub(crate) keyint: u32,
}

/// The NVENC settings of an output module, matching what the built-in encoder of the format
/// would use; `None` for formats NVENC does not write.
pub(crate) fn settings(fmt: OutputFormat, om: &OutputModule, rate: FrameRate) -> Option<Settings> {
    let o = &om.codec;
    let rc = |qp: u8| match o.rate_control {
        RateControlMode::Bitrate => Rate::Bitrate(om.bitrate_kbps.max(50)),
        RateControlMode::Quality => Rate::Qp(qp),
    };
    Some(match fmt {
        OutputFormat::H264 => {
            Settings { codec: Codec::H264, bits: 8, rate: Rate::Bitrate(om.bitrate_kbps.max(100)), keyint: (rate.as_f64() * 2.0).round().max(1.0) as u32 }
        }
        OutputFormat::Hevc => Settings { codec: Codec::Hevc, bits: o.profile.bit_depth(), rate: rc(o.hevc_qp()), keyint: om.keyint(rate.as_f64()) },
        OutputFormat::Av1 => Settings { codec: Codec::Av1, bits: o.profile.bit_depth(), rate: rc(o.av1_qindex()), keyint: om.keyint(rate.as_f64()) },
        _ => return None,
    })
}

/// 0: the current export does not use NVENC; else 1 + the index of its codec in [`Codec::ALL`].
static USED: AtomicU8 = AtomicU8::new(0);

/// The ffmpeg encoder the current (last) export runs on, for the render log.
pub(crate) fn used() -> Option<&'static str> {
    let i = USED.load(Ordering::Relaxed) as usize;
    i.checked_sub(1).and_then(|i| Codec::ALL.get(i)).map(|c| c.encoder())
}

pub(crate) fn mark(codec: Option<Codec>) {
    let v = codec.and_then(|c| Codec::ALL.iter().position(|&x| x == c)).map_or(0, |i| i as u8 + 1);
    USED.store(v, Ordering::Relaxed);
}

pub(crate) fn wanted() -> bool {
    std::env::var("EFFECTCRAFT_ENCODER").is_ok_and(|v| v.eq_ignore_ascii_case("nvenc"))
}

/// Parameter sets / sequence header, without start codes.
#[derive(Clone, Debug)]
enum Config {
    Avc {
        sps: Vec<u8>,
        pps: Vec<u8>,
    },
    Hevc {
        vps: Vec<u8>,
        sps: Vec<u8>,
        pps: Vec<u8>,
    },
    /// The whole sequence header OBU.
    Av1 {
        seq: Vec<u8>,
    },
}

enum Msg {
    /// Sent once, as soon as every parameter set is complete.
    Config(Config),
    /// One sample (length-prefixed NAL units, or OBUs) and whether it is a sync sample.
    Sample(Vec<u8>, bool),
    Failed(String),
}

/// A NAL unit's role in the stream.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Nal {
    Aud,
    Vps,
    Sps,
    Pps,
    Slice { key: bool },
}

fn nal_kind(codec: Codec, nal: &[u8]) -> Option<Nal> {
    let &h = nal.first()?;
    Some(match codec {
        Codec::Hevc => match (h >> 1) & 0x3f {
            35 => Nal::Aud,
            32 => Nal::Vps,
            33 => Nal::Sps,
            34 => Nal::Pps,
            t => Nal::Slice { key: (16..=21).contains(&t) },
        },
        _ => match h & 0x1f {
            9 => Nal::Aud,
            7 => Nal::Sps,
            8 => Nal::Pps,
            t => Nal::Slice { key: t == 5 },
        },
    })
}

/// (start of the start code, start of the NAL unit) for every `00 00 01` in `b`.
fn start_codes(b: &[u8]) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i + 3 <= b.len() {
        if b[i] == 0 && b[i + 1] == 0 && b[i + 2] == 1 {
            v.push((i, i + 3));
            i += 3;
        } else {
            i += 1;
        }
    }
    v
}

/// A NAL unit ends in its stop bit, so trailing zero bytes belong to the next (4-byte) start code.
fn trim(nal: &[u8]) -> &[u8] {
    let end = nal.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1);
    &nal[..end]
}

/// Splits an H.264 / HEVC Annex B stream (with access unit delimiters) into messages. A NAL unit
/// is only complete once the next start code arrives, so each access unit leaves when the next
/// AUD does.
struct AnnexB {
    codec: Codec,
    buf: Vec<u8>,
    au: Vec<Vec<u8>>,
    key: bool,
    vps: Option<Vec<u8>>,
    sps: Option<Vec<u8>>,
    sent: bool,
}

impl AnnexB {
    fn new(codec: Codec) -> AnnexB {
        AnnexB { codec, buf: Vec::new(), au: Vec::new(), key: false, vps: None, sps: None, sent: false }
    }

    fn push(&mut self, data: &[u8]) -> Vec<Msg> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        let starts = start_codes(&self.buf);
        for pair in starts.windows(2) {
            let nal = trim(&self.buf[pair[0].1..pair[1].0]).to_vec();
            self.nal(nal, &mut out);
        }
        if let Some(&(keep, _)) = starts.last() {
            self.buf.drain(..keep);
        }
        out
    }

    fn finish(&mut self) -> Vec<Msg> {
        let mut out = Vec::new();
        if let Some(&(_, body)) = start_codes(&self.buf).last() {
            let nal = trim(&self.buf[body..]).to_vec();
            self.nal(nal, &mut out);
        }
        self.buf.clear();
        self.end_au(&mut out);
        out
    }

    fn end_au(&mut self, out: &mut Vec<Msg>) {
        if !self.au.is_empty() {
            let nals = std::mem::take(&mut self.au);
            let mut data = Vec::with_capacity(nals.iter().map(|n| n.len() + 4).sum());
            for n in &nals {
                data.extend_from_slice(&(n.len() as u32).to_be_bytes());
                data.extend_from_slice(n);
            }
            out.push(Msg::Sample(data, std::mem::take(&mut self.key)));
        }
    }

    fn nal(&mut self, nal: Vec<u8>, out: &mut Vec<Msg>) {
        let Some(kind) = nal_kind(self.codec, &nal) else { return };
        match kind {
            Nal::Aud => self.end_au(out),
            // Repeated at every IRAP: the sample entry carries the first set.
            Nal::Vps => {
                self.vps.get_or_insert(nal);
            }
            Nal::Sps => {
                self.sps.get_or_insert(nal);
            }
            Nal::Pps => {
                if self.sent {
                    return;
                }
                let cfg = match (self.codec, self.vps.clone(), self.sps.clone()) {
                    (Codec::Hevc, Some(vps), Some(sps)) => Config::Hevc { vps, sps, pps: nal },
                    (Codec::H264, _, Some(sps)) => Config::Avc { sps, pps: nal },
                    _ => return,
                };
                out.push(Msg::Config(cfg));
                self.sent = true;
            }
            Nal::Slice { key } => {
                self.key |= key;
                self.au.push(nal);
            }
        }
    }
}

/// `leb128()` at the start of `b`: (value, bytes read), `None` while incomplete.
fn leb128(b: &[u8]) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for (i, &x) in b.iter().take(8).enumerate() {
        v |= u64::from(x & 0x7f) << (7 * i);
        if x & 0x80 == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

/// Splits a low-overhead AV1 OBU stream into temporal units. Temporal delimiters start a unit and
/// are left out of the samples (ISO/IEC 14496-15 AV1 binding); padding is dropped.
#[derive(Default)]
struct Obus {
    buf: Vec<u8>,
    tu: Vec<u8>,
    key: Option<bool>,
    sent: bool,
}

impl Obus {
    fn push(&mut self, data: &[u8]) -> Vec<Msg> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        let mut pos = 0;
        while let Some(&h) = self.buf.get(pos) {
            if h & 0x02 == 0 {
                out.push(Msg::Failed("an OBU without a size field".into()));
                self.buf.clear();
                return out;
            }
            let hdr = 1 + usize::from((h >> 2) & 1);
            let Some((size, n)) = self.buf.get(pos + hdr..).and_then(leb128) else { break };
            let total = hdr + n + size as usize;
            if self.buf.len() < pos + total {
                break;
            }
            let obu = &self.buf[pos..pos + total];
            let payload = &obu[hdr + n..];
            match (h >> 3) & 0x0f {
                2 => {
                    if !self.tu.is_empty() {
                        out.push(Msg::Sample(std::mem::take(&mut self.tu), self.key.take().unwrap_or(false)));
                    }
                }
                15 => {}
                t => {
                    if t == 1 && !self.sent {
                        out.push(Msg::Config(Config::Av1 { seq: obu.to_vec() }));
                        self.sent = true;
                    }
                    // Frame header / frame: show_existing_frame = 0 and frame_type = KEY_FRAME.
                    if (t == 3 || t == 6) && self.key.is_none() {
                        self.key = Some(payload.first().is_some_and(|&b| b & 0x80 == 0 && (b >> 5) & 3 == 0));
                    }
                    self.tu.extend_from_slice(obu);
                }
            }
            pos += total;
        }
        self.buf.drain(..pos);
        out
    }

    fn finish(&mut self) -> Vec<Msg> {
        let mut out = Vec::new();
        if !self.tu.is_empty() {
            out.push(Msg::Sample(std::mem::take(&mut self.tu), self.key.take().unwrap_or(false)));
        }
        out
    }
}

/// MSB-first bit reader.
struct Bits<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.b.get(self.pos / 8)?;
        let v = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(u32::from(v))
    }
    fn bits(&mut self, n: u32) -> Option<u32> {
        (0..n).try_fold(0u32, |v, _| Some((v << 1) | self.bit()?))
    }
    fn uvlc(&mut self) -> Option<u32> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros >= 32 {
                return None;
            }
        }
        Some(((1u64 << zeros) - 1 + u64::from(self.bits(zeros)?)) as u32)
    }
}

/// `seq_profile`, `seq_level_idx[0]` and `seq_tier[0]` of a sequence header OBU (AV1 spec 5.5).
fn av1_seq_fields(obu: &[u8]) -> Option<(u8, u8, bool)> {
    let &h = obu.first()?;
    let hdr = 1 + usize::from((h >> 2) & 1);
    let (_, n) = leb128(obu.get(hdr..)?)?;
    let mut r = Bits { b: obu.get(hdr + n..)?, pos: 0 };
    let profile = r.bits(3)? as u8;
    r.bit()?; // still_picture
    if r.bit()? == 1 {
        // reduced_still_picture_header
        return Some((profile, r.bits(5)? as u8, false));
    }
    if r.bit()? == 1 {
        // timing_info
        r.bits(32)?;
        r.bits(32)?;
        if r.bit()? == 1 {
            r.uvlc()?;
        }
        if r.bit()? == 1 {
            // decoder_model_info
            r.bits(5)?;
            r.bits(32)?;
            r.bits(5)?;
            r.bits(5)?;
        }
    }
    r.bit()?; // initial_display_delay_present_flag
    r.bits(5)?; // operating_points_cnt_minus_1
    r.bits(12)?; // operating_point_idc[0]
    let level = r.bits(5)? as u8;
    let tier = level > 7 && r.bit()? == 1;
    Some((profile, level, tier))
}

/// RBSP of a NAL unit payload: emulation prevention bytes (`00 00 03`) removed.
fn unescape(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len());
    let mut zeros = 0;
    for &x in b {
        if zeros >= 2 && x == 3 {
            zeros = 0;
            continue;
        }
        zeros = if x == 0 { zeros + 1 } else { 0 };
        out.push(x);
    }
    out
}

fn hevc_config(vps: Vec<u8>, sps: Vec<u8>, pps: Vec<u8>, bits: u8) -> HevcConfig {
    // SPS after its 2-byte header: vps id, max_sub_layers_minus1, temporal_id_nesting, then
    // profile_tier_level: profile space/tier/idc, 32 compatibility flags, 48 constraint flags, level.
    let r = unescape(sps.get(2..).unwrap_or_default());
    let mut c = HevcConfig {
        chroma_format_idc: 1,
        bit_depth_luma: bits,
        bit_depth_chroma: bits,
        num_temporal_layers: 1,
        temporal_id_nested: true,
        length_size: 4,
        ..Default::default()
    };
    if r.len() >= 13 {
        c.num_temporal_layers = ((r[0] >> 1) & 7) + 1;
        c.temporal_id_nested = r[0] & 1 == 1;
        c.general_profile_space = r[1] >> 6;
        c.general_tier_flag = r[1] & 0x20 != 0;
        c.general_profile_idc = r[1] & 0x1f;
        c.general_profile_compatibility_flags = u32::from_be_bytes([r[2], r[3], r[4], r[5]]);
        c.general_constraint_indicator_flags = r[6..12].iter().fold(0u64, |a, &x| (a << 8) | u64::from(x));
        c.general_level_idc = r[12];
    }
    let array = |nal_type: u8, n: Vec<u8>| HevcNalArray { completeness: true, nal_type, nalus: vec![n] };
    c.arrays = vec![array(32, vps), array(33, sps), array(34, pps)];
    c
}

fn av1_config(seq: Vec<u8>, bits: u8) -> Av1Config {
    let (seq_profile, seq_level_idx_0, seq_tier_0) = av1_seq_fields(&seq).unwrap_or((0, 0, false));
    Av1Config {
        seq_profile,
        seq_level_idx_0,
        seq_tier_0,
        high_bitdepth: bits > 8,
        twelve_bit: false,
        monochrome: false,
        chroma_subsampling_x: true,
        chroma_subsampling_y: true,
        chroma_sample_position: 0,
        initial_presentation_delay_minus_one: None,
        config_obus: seq,
    }
}

pub(crate) struct Nvenc {
    child: Child,
    stdin: Option<ChildStdin>,
    rx: Receiver<Msg>,
    log: Option<JoinHandle<String>>,
    w: u32,
    h: u32,
    bits: u8,
    codes: Codes,
    config: Option<Config>,
    failure: Option<String>,
    ready: Vec<Packet>,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    y16: Vec<u16>,
    u16_: Vec<u16>,
    v16: Vec<u16>,
    p010: Vec<u8>,
}

/// The command line: raw frames on standard input, the elementary stream on standard output.
fn ffmpeg_args(w: u32, h: u32, rate: FrameRate, s: &Settings, codes: &Codes) -> Vec<String> {
    let pix = if s.bits > 8 { "p010le" } else { "yuv420p" };
    // Said of the frames going in as well as the stream coming out: ffmpeg converts the colours
    // when only the output is tagged.
    let (matrix, primaries, transfer) = (codes.matrix.to_string(), codes.primaries.to_string(), codes.transfer.to_string());
    let color = ["-color_range", "tv", "-colorspace", &matrix, "-color_primaries", &primaries, "-color_trc", &transfer];
    let mut args: Vec<String> = Vec::new();
    let mut a = |xs: &[&str]| args.extend(xs.iter().map(|x| x.to_string()));
    a(&["-hide_banner", "-loglevel", "error"]);
    a(&color);
    a(&["-f", "rawvideo", "-pix_fmt", pix, "-s", &format!("{w}x{h}"), "-framerate", &format!("{}/{}", rate.num, rate.den), "-i", "pipe:0"]);
    a(&["-c:v", s.codec.encoder(), "-preset", "p5", "-tune", "hq"]);
    match s.codec {
        Codec::H264 => a(&["-profile:v", "high", "-aud", "1"]),
        Codec::Hevc => a(&["-profile:v", if s.bits > 8 { "main10" } else { "main" }, "-aud", "1"]),
        Codec::Av1 => {}
    }
    match s.rate {
        Rate::Bitrate(k) => a(&["-rc", "vbr", "-b:v", &format!("{k}k"), "-maxrate", &format!("{}k", k * 3 / 2), "-bufsize", &format!("{}k", k * 2)]),
        Rate::Qp(q) => a(&["-rc", "constqp", "-qp", &q.to_string()]),
    }
    a(&["-bf", "0", "-g", &s.keyint.max(1).to_string(), "-delay", "0", "-rc-lookahead", "0", "-zerolatency", "1"]);
    a(&color);
    a(&["-flush_packets", "1", "-f", s.codec.muxer(), "pipe:1"]);
    args
}

impl Nvenc {
    pub(crate) fn new(w: u32, h: u32, rate: FrameRate, s: Settings, codes: Codes) -> Result<Nvenc> {
        if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(ExportError::Unsupported("NVENC needs an even frame size".into()));
        }
        let ffmpeg = std::env::var("EFFECTCRAFT_FFMPEG").unwrap_or_else(|_| "ffmpeg".into());
        let args = ffmpeg_args(w, h, rate, &s, &codes);
        let mut child = Command::new(&ffmpeg)
            .args(&args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| enc(format!("could not start {ffmpeg} for NVENC: {e}")))?;
        let (Some(stdin), Some(mut stdout), Some(mut stderr)) = (child.stdin.take(), child.stdout.take(), child.stderr.take()) else {
            let _ = child.kill();
            return Err(enc("ffmpeg started without its pipes"));
        };
        let log = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let (tx, rx) = mpsc::channel();
        let codec = s.codec;
        std::thread::spawn(move || {
            let (mut annexb, mut obus) = (AnnexB::new(codec), Obus::default());
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = match stdout.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => n,
                };
                let msgs = if codec == Codec::Av1 { obus.push(&buf[..n]) } else { annexb.push(&buf[..n]) };
                for m in msgs {
                    if tx.send(m).is_err() {
                        return;
                    }
                }
            }
            for m in if codec == Codec::Av1 { obus.finish() } else { annexb.finish() } {
                let _ = tx.send(m);
            }
        });
        mark(Some(s.codec));
        Ok(Nvenc {
            child,
            stdin: Some(stdin),
            rx,
            log: Some(log),
            w,
            h,
            bits: s.bits,
            codes,
            config: None,
            failure: None,
            ready: Vec::new(),
            y: vec![],
            u: vec![],
            v: vec![],
            y16: vec![],
            u16_: vec![],
            v16: vec![],
            p010: vec![],
        })
    }

    fn take(&mut self, m: Msg) {
        match m {
            Msg::Config(c) => self.config = Some(c),
            Msg::Sample(data, key) => self.ready.push(Packet { data, key, cto: 0 }),
            Msg::Failed(e) => {
                self.failure.get_or_insert(e);
            }
        }
    }

    /// Stop ffmpeg and turn what it printed into the error.
    fn failed(&mut self, what: &str) -> ExportError {
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        let log = self.log.take().and_then(|h| h.join().ok()).unwrap_or_default();
        enc(format!("NVENC (ffmpeg) {what}: {}", log.trim()))
    }

    fn send(&mut self, planes: &[&[u8]]) -> Result<Vec<Packet>> {
        let wrote = match self.stdin.as_mut() {
            Some(s) => planes.iter().try_for_each(|p| s.write_all(p)).map_err(|e| e.to_string()),
            None => Err("was already flushed".to_string()),
        };
        if let Err(e) = wrote {
            return Err(self.failed(&format!("stopped taking frames ({e})")));
        }
        // Frame 1 fixes the sample entry (the caller asks for it after the first batch).
        while self.config.is_none() && self.failure.is_none() {
            match self.rx.recv_timeout(Duration::from_secs(20)) {
                Ok(m) => self.take(m),
                Err(_) => return Err(self.failed("sent no stream header")),
            }
        }
        while let Ok(m) = self.rx.try_recv() {
            self.take(m);
        }
        if let Some(e) = self.failure.take() {
            return Err(self.failed(&format!("wrote a stream this export cannot read ({e})")));
        }
        Ok(std::mem::take(&mut self.ready))
    }
}

impl Drop for Nvenc {
    fn drop(&mut self) {
        // A finished ffmpeg has exited already; this only ends one an error left running.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl VideoEncoder for Nvenc {
    fn sample_entry(&self) -> SampleEntry {
        let (w, h) = (self.w as u16, self.h as u16);
        let mut entry = match self.config.clone() {
            Some(Config::Hevc { vps, sps, pps }) => SampleEntry::hevc(hevc_config(vps, sps, pps, self.bits), w, h),
            Some(Config::Av1 { seq }) => SampleEntry::video(FourCc(*b"av01"), CodecConfig::Av1(av1_config(seq, self.bits)), w, h),
            avc => {
                let (sps, pps) = match avc {
                    Some(Config::Avc { sps, pps }) => (sps, pps),
                    _ => (vec![], vec![]),
                };
                let high = sps.get(1).is_some_and(|p| matches!(p, 100 | 110 | 122 | 244));
                let mut cfg = AvcConfig::new(vec![sps], vec![pps], 4);
                if high {
                    cfg.ext = vec![0xFC | 1, 0xF8, 0xF8, 0]; // 4:2:0, 8-bit luma and chroma, no SPS extensions
                }
                SampleEntry::avc(cfg, w, h)
            }
        };
        tag_nclx_limited(&mut entry, self.codes);
        entry
    }

    fn encode(&mut self, rgba: &[u8], _index: u64) -> Result<Vec<Packet>> {
        let (w, h) = (self.w as usize, self.h as usize);
        if self.bits > 8 {
            // P010: 16-bit little-endian samples with the value in the top 10 bits, Y then UV pairs.
            let (mut y, mut u, mut v) = (std::mem::take(&mut self.y16), std::mem::take(&mut self.u16_), std::mem::take(&mut self.v16));
            crate::hevc_av1::rgba_to_yuv420_bits(rgba, w, h, self.bits, &mut y, &mut u, &mut v);
            let mut p = std::mem::take(&mut self.p010);
            p.clear();
            p.extend(y.iter().flat_map(|s| (s << 6).to_le_bytes()));
            p.extend(u.iter().zip(&v).flat_map(|(a, b)| [(a << 6).to_le_bytes(), (b << 6).to_le_bytes()]).flatten());
            let r = self.send(&[&p]);
            (self.y16, self.u16_, self.v16, self.p010) = (y, u, v, p);
            return r;
        }
        let (mut y, mut u, mut v) = (std::mem::take(&mut self.y), std::mem::take(&mut self.u), std::mem::take(&mut self.v));
        rgba_to_yuv420(rgba, w, h, &mut y, &mut u, &mut v);
        let r = self.send(&[&y, &u, &v]);
        (self.y, self.u, self.v) = (y, u, v);
        r
    }

    fn takes_yuv420(&self) -> bool {
        self.bits == 8
    }

    fn encode_yuv420(&mut self, p: &Yuv420, _index: u64) -> Result<Vec<Packet>> {
        let (y, u, v) = p.slices(self.w as usize, self.h as usize);
        self.send(&[y, u, v])
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        drop(self.stdin.take());
        // The reader thread ends (and drops the sender) when ffmpeg closes its output.
        while let Ok(m) = self.rx.recv() {
            self.take(m);
        }
        let status = self.child.wait().map_err(enc)?;
        if !status.success() {
            return Err(self.failed(&format!("exited with {status}")));
        }
        if let Some(e) = self.failure.take() {
            return Err(self.failed(&format!("wrote a stream this export cannot read ({e})")));
        }
        Ok(std::mem::take(&mut self.ready))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(mut push: impl FnMut(&[u8]) -> Vec<Msg>, finish: impl FnOnce() -> Vec<Msg>, stream: &[u8], chunk: usize) -> (Vec<Config>, Vec<(Vec<u8>, bool)>) {
        let mut msgs: Vec<Msg> = stream.chunks(chunk).flat_map(&mut push).collect();
        msgs.extend(finish());
        let (mut cfg, mut samples) = (vec![], vec![]);
        for m in msgs {
            match m {
                Msg::Config(c) => cfg.push(c),
                Msg::Sample(d, k) => samples.push((d, k)),
                Msg::Failed(e) => panic!("{e}"),
            }
        }
        (cfg, samples)
    }

    #[test]
    fn annex_b_splits_into_one_header_and_access_units_across_any_chunking() {
        let nal = |hdr: &[u8], body: &[u8]| [&[0u8, 0, 0, 1][..], hdr, body].concat();
        // H.264: AUD 9, SPS 7, PPS 8, IDR 5, non-IDR 1. HEVC: AUD 35, VPS 32, SPS 33, PPS 34, IDR 19, TRAIL 1.
        let h264 = [
            nal(&[0x09], &[0x10]),
            nal(&[0x67], &[0x64, 0, 40, 1]),
            nal(&[0x68], &[0xEE, 0x3C, 0x80]),
            nal(&[0x65], &[0x88, 1, 2]),
            nal(&[0x09], &[0x30]),
            nal(&[0x41], &[0x9A, 3]),
            nal(&[0x09], &[0x30]),
            nal(&[0x41], &[0x9A, 4]),
        ]
        .concat();
        let hevc = [
            nal(&[0x46, 1], &[0x50]),
            nal(&[0x40, 1], &[0x0C, 1]),
            nal(&[0x42, 1], &[1, 1, 0x60]),
            nal(&[0x44, 1], &[0xC1, 0x72]),
            nal(&[0x26, 1], &[0xAF, 9]),
            nal(&[0x46, 1], &[0x50]),
            nal(&[0x02, 1], &[0xD0, 7]),
            nal(&[0x46, 1], &[0x50]),
            nal(&[0x02, 1], &[0xD0, 8]),
        ]
        .concat();
        for (codec, stream) in [(Codec::H264, h264), (Codec::Hevc, hevc)] {
            for chunk in [1, 3, 7, stream.len()] {
                let s = std::cell::RefCell::new(AnnexB::new(codec));
                let (cfg, samples) = run(|c| s.borrow_mut().push(c), || s.borrow_mut().finish(), &stream, chunk);
                assert_eq!(cfg.len(), 1, "{codec:?} chunk {chunk}");
                assert_eq!(samples.len(), 3, "{codec:?} chunk {chunk}");
                assert!(samples[0].1 && !samples[1].1 && !samples[2].1, "{codec:?} chunk {chunk}");
                // Samples hold only slice NALs, length-prefixed: no start codes or parameter sets.
                assert!(samples.iter().all(|(d, _)| d.len() > 4 && matches!(nal_kind(codec, &d[4..]), Some(Nal::Slice { .. }))), "{codec:?} chunk {chunk}");
            }
        }
    }

    #[test]
    fn obus_split_into_temporal_units_without_delimiters() {
        let obu = |t: u8, payload: &[u8]| [&[(t << 3) | 2, payload.len() as u8][..], payload].concat();
        // Sequence header: profile 0, not still, not reduced, no timing, no initial delay, 1 op,
        // idc 0, level 8 (> 7, so a tier bit follows: 1).
        let seq = obu(1, &[0, 0, 0, 0b0100_0100]);
        let key_frame = obu(6, &[0b0001_0000, 1, 2]); // show_existing 0, frame_type 0 (KEY)
        let inter = obu(6, &[0b0010_0000, 3]); // frame_type 1 (INTER)
        let stream = [obu(2, &[]), seq.clone(), key_frame, obu(2, &[]), inter.clone(), obu(2, &[]), inter].concat();
        for chunk in [1, 2, 5, stream.len()] {
            let s = std::cell::RefCell::new(Obus::default());
            let (cfg, samples) = run(|c| s.borrow_mut().push(c), || s.borrow_mut().finish(), &stream, chunk);
            assert!(matches!(cfg.as_slice(), [Config::Av1 { seq: got }] if *got == seq), "chunk {chunk}");
            assert_eq!(samples.iter().map(|s| s.1).collect::<Vec<_>>(), [true, false, false], "chunk {chunk}");
            assert!(samples.iter().all(|(d, _)| (d[0] >> 3) & 0x0f != 2), "chunk {chunk}");
        }
        assert_eq!(av1_seq_fields(&seq), Some((0, 8, true)));
    }

    #[test]
    fn frames_going_in_carry_the_same_colour_tags_as_the_stream() {
        let s = Settings { codec: Codec::H264, bits: 8, rate: Rate::Bitrate(20_000), keyint: 30 };
        let codes = Codes { primaries: 9, transfer: 16, matrix: 9 };
        let args = ffmpeg_args(64, 64, FrameRate::new(30, 1), &s, &codes);
        let input = args.iter().position(|a| a == "-i").unwrap();
        let tags = |part: &[String]| {
            ["-color_range", "-colorspace", "-color_primaries", "-color_trc"].map(|t| part.windows(2).find(|p| p[0] == t).map(|p| p[1].clone()))
        };
        let (before, after) = args.split_at(input);
        assert_eq!(tags(before), tags(after));
        assert!(tags(before).iter().all(Option::is_some));
    }
}
