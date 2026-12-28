//! `LARP_MIP_BIAS`: a texture LOD bias added to the samplers the title makes
//! (`CreateSampler` and `CreateSamplerX`). Unset or empty: `stable` (below),
//! which adds zero to ordinary samplers at native resolution and sharpens
//! textures the upscalers would otherwise leave at the render size's mips.
//! `off` (or any value that is not a mode or a number): the title's own
//! bias. The independent anisotropy setting still applies.
//!
//! - `auto`: NVIDIA's advice for DLSS (Programming Guide 3.5, `DlssMipLevelBias
//!   = NativeBias + log2(render width / display width) - 1.0`): the title's
//!   bias plus `log2(ratio) - 1`, only while an upscaler (DLSS) is active
//!   (else nothing). At 720 to 1080, 1440, 2160: -1.585, -2.0, -2.585.
//! - `auto-soft`: `log2(ratio)` only (the guide's bound when `auto` flickers):
//!   -0.585, -1.0, -1.585.
//! - `stable`: `log2(ratio)` only while upscaling, and only on samplers whose
//!   own bias is not already negative (no stacking on a title bias; Tequila).
//! - a number (`-1.5`, `0.5`): that offset.
//!
//! The offset is added to the title's incoming `desc.MipLODBias` (so it stacks
//! on top of any in-game `manual_mip_bias` or title upscaler bias already
//! written into the descriptor) and the sum is clamped to the D3D12 range.
//! Kept as the title made them: comparison samplers, minimum and maximum
//! reduction samplers, samplers whose LOD range is flat (no mip filter, or
//! `min_lod >= max_lod`), and point samplers (point minification and
//! magnification, not anisotropic).
//!
//! Console samplers marked by a negative secondary bias already contain
//! upscaler compensation. Use their softened bias instead of stacking a
//! second automatic offset. Registered slots are rebuilt on scale changes
//! from their original words (larp-more-better v0.6.3, GPL-3.0-or-later).
//! Static samplers in root signatures are untouched. After 30 s or 256
//! samplers we log the incoming bias histogram and stop collecting stats.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The environment variable name.
pub(crate) const SWITCH: &str = "LARP_MIP_BIAS";

/// Samplers seen after which the summary is logged (or [`SUMMARY_AFTER`]).
const SUMMARY_SAMPLERS: u64 = 256;
const SUMMARY_AFTER: Duration = Duration::from_secs(30);
/// The most an offset can be (the D3D12 range's size).
const MAX_OFFSET: f32 = 16.0;

/// The scene's width over the display's width while DLSS is active, as f32
/// bits (`0`: upscaler off or unknown). Updated by `crate::dlss` via [`set_scale`].
static RENDER_RATIO: AtomicU32 = AtomicU32::new(0);
/// Set once the one-time histogram summary has been logged so steady-state
/// sampler creation never touches the stats mutex.
static SUMMARISED: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Off,
    Auto,
    AutoSoft,
    Stable,
    Offset(f32),
}

/// The mode a value names; anything unreadable is off.
pub(crate) fn parse(value: &str) -> Mode {
    let value = value.trim();
    if value.eq_ignore_ascii_case("auto") {
        return Mode::Auto;
    }
    if value.eq_ignore_ascii_case("auto-soft") {
        return Mode::AutoSoft;
    }
    if value.eq_ignore_ascii_case("stable") {
        return Mode::Stable;
    }
    match value.parse::<f32>() {
        Ok(v) if v.is_finite() => Mode::Offset(v.clamp(-MAX_OFFSET, MAX_OFFSET)),
        _ => Mode::Off,
    }
}

/// The mode when `LARP_MIP_BIAS` is unset or empty: Tequila's own
/// `log2(render/display)` that never stacks on a title bias, 0 at native.
pub(crate) const DEFAULT: Mode = Mode::Stable;

/// The mode a `LARP_MIP_BIAS` value configures: [`DEFAULT`] when unset or
/// empty, else what it names ([`parse`]; `off` and anything unreadable: off).
pub(crate) fn configured(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        None | Some("") => DEFAULT,
        Some(v) => parse(v),
    }
}

/// The mode configured by `LARP_MIP_BIAS` at startup.
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| configured(std::env::var(SWITCH).ok().as_deref()))
}

/// Pass `Some(render_width / display_width)` while an upscaler is active,
/// or `None` when off. Repeated reports from dispatch avoid the heap lock.
pub(crate) fn set_scale(ratio: Option<f32>) {
    let bits = ratio.filter(|r| r.is_finite() && *r > 0.0).map_or(0, f32::to_bits);
    if RENDER_RATIO.swap(bits, Relaxed) != bits && mode() != Mode::Off {
        crate::sampler::render_scale_changed();
    }
}

fn render_ratio() -> Option<f32> {
    let bits = RENDER_RATIO.load(Relaxed);
    (bits != 0).then(|| f32::from_bits(bits))
}

fn describe(mode: Mode) -> String {
    match mode {
        Mode::Off => "off, the title's own bias".into(),
        Mode::Auto => "auto, log2(render/display) - 1 with upscaler on, else 0".into(),
        Mode::AutoSoft => "auto-soft, log2(render/display) with upscaler on, else 0".into(),
        Mode::Stable => "stable, log2(render/display) while upscaling, on non-negative title biases".into(),
        Mode::Offset(v) => format!("offset {v:+.3}"),
    }
}

/// The offset to add for `mode`, given the scene's width over the display's
/// (`None`: upscaler off) and the sampler's own bias. Always finite.
pub(crate) fn offset(mode: Mode, ratio: Option<f32>, own: f32) -> f32 {
    let log = |ratio: Option<f32>| ratio.filter(|r| r.is_finite() && *r > 0.0).map(f32::log2);
    let v = match mode {
        Mode::Off => 0.0,
        Mode::Auto => log(ratio).map_or(0.0, |l| l - 1.0),
        Mode::AutoSoft => log(ratio).unwrap_or(0.0),
        // Below 1 only: DLAA and native output need no compensation.
        Mode::Stable if own.is_finite() && own >= 0.0 => log(ratio.filter(|&r| r < 1.0)).unwrap_or(0.0),
        Mode::Stable => 0.0,
        Mode::Offset(v) => v,
    };
    if v.is_finite() {
        v.clamp(-MAX_OFFSET, MAX_OFFSET)
    } else {
        0.0
    }
}

/// What became of one sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Changed,
    /// The offset was 0 or the sum clamped back to the same bias.
    Same,
    Comparison,
    Reduction,
    FlatLod,
    Point,
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later (#4160).
// D3D12 selects comparison sampling through Filter. A plain filter may carry
// an unused ComparisonFunc, including ALWAYS from CreateSamplerX.
fn keep_reason(desc: &D3D12_SAMPLER_DESC) -> Option<Verdict> {
    let filter = desc.Filter.0;
    match (filter >> 7) & 3 {
        1 => Some(Verdict::Comparison),
        2 | 3 => Some(Verdict::Reduction),
        _ if desc.MinLOD >= desc.MaxLOD => Some(Verdict::FlatLod),
        _ if filter & 0x40 == 0 && filter & 0x14 == 0 => Some(Verdict::Point),
        _ => None,
    }
}

/// Use the same filter classification for initial writes and live scale changes.
pub(crate) fn trackable(desc: &D3D12_SAMPLER_DESC) -> bool {
    desc.MinLOD < desc.MaxLOD && keep_reason(desc).is_none()
}

/// `desc` with `offset` added to its bias, or as it was when it is one of the
/// kinds kept.
fn apply(mut desc: D3D12_SAMPLER_DESC, offset: f32) -> (D3D12_SAMPLER_DESC, Verdict) {
    let verdict = if let Some(reason) = keep_reason(&desc) {
        reason
    } else if offset == 0.0 {
        Verdict::Same
    } else {
        let bias = if desc.MipLODBias.is_nan() { 0.0 } else { desc.MipLODBias };
        let new = (bias + offset).clamp(D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
        if new == desc.MipLODBias {
            Verdict::Same
        } else {
            desc.MipLODBias = new;
            Verdict::Changed
        }
    };
    (desc, verdict)
}

/// Bucket edges of the title's own biases (upper bounds, the last open).
const EDGES: [f32; 6] = [-1.0, -0.5, -0.01, 0.01, 0.5, 1.0];
const LABELS: [&str; 7] = ["<-1", "-1..-0.5", "-0.5..0", "0", "0..0.5", "0.5..1", ">1"];

#[derive(Default)]
struct Stats {
    first: Option<Instant>,
    announced: bool,
    summarised: bool,
    total: u64,
    buckets: [u64; 7],
    changed: u64,
    same: u64,
    kept: [u64; 4],
}

impl Stats {
    fn add(&mut self, own: f32, verdict: Verdict) {
        self.total += 1;
        let own = if own.is_nan() { 0.0 } else { own };
        self.buckets[EDGES.iter().position(|&e| own < e).unwrap_or(EDGES.len())] += 1;
        match verdict {
            Verdict::Changed => self.changed += 1,
            Verdict::Same => self.same += 1,
            Verdict::Comparison => self.kept[0] += 1,
            Verdict::Reduction => self.kept[1] += 1,
            Verdict::FlatLod => self.kept[2] += 1,
            Verdict::Point => self.kept[3] += 1,
        }
    }

    fn summary(&self) -> String {
        let hist = LABELS
            .iter()
            .zip(self.buckets)
            .map(|(l, n)| format!("{l}: {n}"))
            .collect::<Vec<_>>()
            .join(", ");
        format!(
            "LARP_MIP_BIAS: {} samplers; the title's own biases {hist}; changed {}, unchanged by the sum {}, kept: comparison {}, min/max {}, flat LOD range {}, point {}",
            self.total, self.changed, self.same, self.kept[0], self.kept[1], self.kept[2], self.kept[3]
        )
    }
}

fn stats() -> &'static Mutex<Stats> {
    static STATS: OnceLock<Mutex<Stats>> = OnceLock::new();
    STATS.get_or_init(Mutex::default)
}

pub(crate) fn adjust_console(words: &[u32; 27]) -> D3D12_SAMPLER_DESC {
    let desc = adjust_with(mode(), crate::sampler::console(words), crate::sampler::secondary(words));
    crate::sampler::one_tap(words, desc)
}

/// Native sampler descriptions have no secondary bias. Anisotropy is
/// independent of the mip bias switch.
pub(crate) fn adjust(desc: D3D12_SAMPLER_DESC) -> D3D12_SAMPLER_DESC {
    let desc = crate::sampler::promote(desc, crate::sampler::aniso16_enabled());
    adjust_with(mode(), desc, 0.0)
}

fn sampler_offset(mode: Mode, ratio: Option<f32>, own: f32, second: f32) -> f32 {
    match mode {
        Mode::Off => 0.0,
        Mode::Offset(_) => crate::sampler::softened(second, ratio) + offset(mode, ratio, own),
        _ if second < 0.0 => crate::sampler::softened(second, ratio),
        _ => second + offset(mode, ratio, own + second),
    }
}

fn adjust_with(mode: Mode, desc: D3D12_SAMPLER_DESC, second: f32) -> D3D12_SAMPLER_DESC {
    if mode == Mode::Off {
        return desc;
    }
    let ratio = render_ratio();
    let delta = sampler_offset(mode, ratio, desc.MipLODBias, second);
    let (out, verdict) = apply(desc, delta);
    if SUMMARISED.load(Relaxed) {
        return out;
    }
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    let first = *stats.first.get_or_insert_with(Instant::now);
    if !stats.announced {
        stats.announced = true;
        tracing::info!(
            "LARP_MIP_BIAS: {}; offset now {:+.3} (render/display {})",
            describe(mode),
            delta,
            ratio.map_or("n/a, upscaler off".to_string(), |r| format!("{r:.3}"))
        );
    }
    stats.add(desc.MipLODBias, verdict);
    if stats.total >= SUMMARY_SAMPLERS || first.elapsed() >= SUMMARY_AFTER {
        summarise(&mut stats);
    }
    out
}

fn summarise(stats: &mut Stats) {
    if stats.summarised {
        return;
    }
    stats.summarised = true;
    SUMMARISED.store(true, Relaxed);
    tracing::info!("{}", stats.summary());
}

/// From the periodic report: the summary [`SUMMARY_AFTER`] past the first
/// sampler even when the title makes no further one (it makes its samplers
/// at startup, so the check in [`adjust`] alone may never come).
pub(crate) fn report() {
    if SUMMARISED.load(Relaxed) {
        return;
    }
    let mut stats = stats().lock().unwrap_or_else(|e| e.into_inner());
    if stats.first.is_some_and(|first| first.elapsed() >= SUMMARY_AFTER) {
        summarise(&mut stats);
    }
}

#[cfg(test)]
mod tests;
