use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::super::tequila_perf::{
    FrameWarpInfo, HudMode, LimiterInfo, PerfSnapshot, VramInfo, compute_jitter_ms,
};
use super::super::{
    Band, CornerOutput, Panel, Place as OverlayPlace, Prepared, Row, Span, Tone,
    legacy_menu_forced, mark_shown, prepare_corner, prepare_corner_tequila,
};
use crate::console::Console;
use crate::hostmem::{self, NoPoolHint, Place, Pool};
use super::{BUSY, COPIED, Ordering, PRESENTS, Size, StallFilter, TOGGLES, frame_gen_value, toggles};

/// The panel's width in characters. The graph has a bar for each three
/// pixels of it before scaling ([`GRAPH`] frames).
const COLUMNS: u16 = 30;
const GRAPH: usize = COLUMNS as usize * 4;
/// How often the legacy monospace panel is made anew (4 Hz).
const REFRESH_LEGACY: Duration = Duration::from_millis(250);
/// How often the Tequila Glassmorphism HUD is painted anew (2 Hz: crisp
/// readability + minimal 1–2 MB/s background VRAM copy bandwidth).
const REFRESH_TEQUILA: Duration = Duration::from_millis(500);
/// The frames the rate and the time are of: the last second's.
const RATE_OVER_MS: f32 = 1000.0;
/// The frames the lows and the longest frame are of: the last minute's.
const LOWS_OVER_MS: f32 = 60_000.0;
/// The samples of the presents' count the presented rate is over (~1 s).
const PRESENT_SAMPLES_LEGACY: usize = 5;
const PRESENT_SAMPLES_TEQUILA: usize = 3;

#[inline]
fn refresh_interval() -> Duration {
    if legacy_menu_forced() {
        REFRESH_LEGACY
    } else {
        REFRESH_TEQUILA
    }
}

#[inline]
fn present_samples_cap() -> usize {
    if legacy_menu_forced() {
        PRESENT_SAMPLES_LEGACY
    } else {
        PRESENT_SAMPLES_TEQUILA
    }
}

/// What the panel is made from, kept while it shows.
pub(super) struct Sampler {
    /// The [`TOGGLES`] it was started at: shown again, it starts anew.
    toggles: u32,
    last: Instant,
    /// The last frames' times, milliseconds, oldest first.
    times: VecDeque<f32>,
    /// The times of the last [`LOWS_OVER_MS`] of frames, oldest first,
    /// and their sum.
    minute: VecDeque<f32>,
    minute_ms: f32,
    refreshed: Option<Instant>,
    /// The presents' count at the last refreshes, oldest first.
    presents: VecDeque<(Instant, u64)>,
    /// The last minute's gameplay frames for the lows ([`StallFilter`]),
    /// oldest first, and their sum.
    lows: VecDeque<f32>,
    lows_ms: f32,
    stalls: StallFilter,
    /// The host's draws so far at the last frame.
    drawn: u64,
}

impl Sampler {
    fn new(toggles: u32, now: Instant) -> Self {
        Self {
            toggles,
            last: now,
            times: VecDeque::with_capacity(GRAPH + 1),
            minute: VecDeque::new(),
            minute_ms: 0.0,
            refreshed: None,
            presents: VecDeque::with_capacity(PRESENT_SAMPLES_LEGACY + 1),
            lows: VecDeque::new(),
            lows_ms: 0.0,
            stalls: StallFilter::default(),
            drawn: crate::draw::drawn(),
        }
    }

    /// Notes a frame of `ms` with `draws` host draws for the lows.
    fn note_low(&mut self, now: Instant, ms: f32, draws: Option<u64>) {
        if !self.stalls.keep(now, ms, draws) {
            return;
        }
        self.lows.push_back(ms);
        self.lows_ms += ms;
        while self.lows.len() > 1 && self.lows_ms - self.lows[0] >= LOWS_OVER_MS {
            self.lows_ms -= self.lows.pop_front().unwrap_or(0.0);
        }
    }

    pub(super) fn switch_session(&mut self, toggles: u32) {
        self.toggles = toggles;
        // Force refresh on the very next present without discarding samples.
        let refresh = refresh_interval();
        self.refreshed = Some(self.last.checked_sub(refresh).unwrap_or(self.last));
    }

    /// Copies into previously used buffers when the worker has returned them.
    fn copy_from(&mut self, from: &Self) {
        self.toggles = from.toggles;
        self.last = from.last;
        self.minute_ms = from.minute_ms;
        self.refreshed = from.refreshed;
        self.times.clone_from(&from.times);
        self.minute.clone_from(&from.minute);
        self.presents.clone_from(&from.presents);
        self.lows.clone_from(&from.lows);
        self.lows_ms = from.lows_ms;
        self.stalls = from.stalls;
        self.drawn = from.drawn;
    }
}

static SAMPLER: Mutex<Option<Sampler>> = Mutex::new(None);

pub(super) fn lock() -> MutexGuard<'static, Option<Sampler>> {
    SAMPLER.lock().unwrap_or_else(|e| e.into_inner())
}

/// The latest work and last prepared upload for the current show of F9.
/// Rasterization, memory queries, and D3D12 allocation all run outside
/// this lock.
#[derive(Default)]
struct Work {
    session: u32,
    output: Option<CornerOutput>,
    pending: Option<Sampler>,
    spare: Option<Sampler>,
    drawn: Option<Prepared>,
    changed: bool,
}

static WORK: Mutex<Work> = Mutex::new(Work {
    session: 0,
    output: None,
    pending: None,
    spare: None,
    drawn: None,
    changed: false,
});
static WAKE: Condvar = Condvar::new();
static WORKER: OnceLock<bool> = OnceLock::new();

pub(in crate::presentation::overlay) fn off_present() -> bool {
    WORKER.get().copied().unwrap_or(false)
}

fn start_worker() -> bool {
    *WORKER.get_or_init(|| {
        match std::thread::Builder::new().name("larp-perf-overlay".into()).spawn(draw_panels) {
            Ok(_) => true,
            Err(error) => {
                tracing::warn!(%error, "performance overlay: falling back to drawing on present");
                false
            }
        }
    })
}

pub(in crate::presentation::overlay) fn drawn(output: CornerOutput) -> Option<Prepared> {
    let mut work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    if Size::of(work.session) == Size::Off {
        return None;
    }
    if work.output == Some(output) {
        return work.drawn.clone();
    }
    let previous_output = work.output.replace(output);
    work.changed = true;
    WAKE.notify_one();
    if previous_output.is_some_and(|old| old.only_white_changed(output)) {
        return work.drawn.clone();
    }
    let previous = work.drawn.take();
    drop(work);
    drop(previous);
    None
}

pub(super) fn clear() {
    let previous = {
        let mut work = WORK.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *work)
    };
    drop(previous);
}

fn stage(sampler: &Sampler) {
    let mut work = WORK.lock().unwrap_or_else(|e| e.into_inner());
    let new_session = work.session != sampler.toggles;
    work.session = sampler.toggles;
    let mut figures = work.pending.take().or_else(|| work.spare.take())
        .unwrap_or_else(|| Sampler::new(sampler.toggles, sampler.last));
    figures.copy_from(sampler);
    work.pending = Some(figures);
    work.changed = true;
    WAKE.notify_one();
    drop(work);
    if new_session {
        mark_shown(OverlayPlace::Corner);
    }
}

fn draw_panels() {
    let mut legacy_panel: Option<(u32, Panel)> = None;
    let mut tequila_snap: Option<(u32, PerfSnapshot)> = None;
    loop {
        let (session, output, figures) = {
            let work = WORK.lock().unwrap_or_else(|e| e.into_inner());
            let mut work = WAKE.wait_while(work, |work| !work.changed).unwrap_or_else(|e| e.into_inner());
            work.changed = false;
            (work.session, work.output, work.pending.take())
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let use_legacy = legacy_menu_forced();
            if let Some(figures) = &figures {
                if use_legacy {
                    legacy_panel = Some((session, figures.panel()));
                } else {
                    tequila_snap = Some((session, figures.snapshot()));
                }
            }
            let out = output?;
            if use_legacy {
                let (made_for, panel) = legacy_panel.as_ref()?;
                if *made_for != session {
                    return None;
                }
                prepare_corner(panel, out)
            } else {
                let (made_for, snap) = tequila_snap.as_ref()?;
                if *made_for != session {
                    return None;
                }
                prepare_corner_tequila(snap, out)
            }
        }));
        let ready = result.unwrap_or_else(|_| {
            tracing::warn!("performance overlay: drawing panicked");
            None
        });
        let previous = {
            let mut work = WORK.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(figures) = figures
                && work.spare.is_none()
            {
                work.spare = Some(figures);
            }
            // A larger panel can fail to fit at the same output size.
            // Clear the previous upload even when preparation returns None.
            if work.session == session && work.output == output {
                std::mem::replace(&mut work.drawn, ready)
            } else {
                ready
            }
        };
        drop(previous);
    }
}

/// One of the title's frames reached the host's present (on either
/// path). Hidden, this is a counter add and one atomic read.
pub(crate) fn frame() {
    super::super::advisor::frame();
    if Size::of(toggles()) == Size::Off {
        return;
    }
    let mut held = lock();
    let t = TOGGLES.load(Ordering::Acquire);
    if Size::of(t) == Size::Off {
        return;
    }
    let now = Instant::now();
    if held.as_ref().is_none_or(|s| s.toggles != t) {
        *held = Some(Sampler::new(t, now));
    }
    let s = held.as_mut().expect("made above");
    if s.refreshed.is_some() {
        let ms = now.duration_since(s.last).as_secs_f32() * 1000.0;
        s.times.push_back(ms);
        if s.times.len() > GRAPH {
            s.times.pop_front();
        }
        s.minute.push_back(ms);
        s.minute_ms += ms;
        while s.minute.len() > 1 && s.minute_ms - s.minute[0] >= LOWS_OVER_MS {
            s.minute_ms -= s.minute.pop_front().unwrap_or(0.0);
        }
        let drawn = crate::draw::drawn();
        let draws = drawn.checked_sub(s.drawn);
        s.drawn = drawn;
        s.note_low(now, ms, draws);
    } else {
        s.drawn = crate::draw::drawn();
    }
    s.last = now;
    if s.refreshed.is_some_and(|at| now.duration_since(at) < refresh_interval()) {
        return;
    }
    s.refreshed = Some(now);
    s.presents.push_back((now, PRESENTS.load(Ordering::Relaxed)));
    while s.presents.len() > present_samples_cap() {
        s.presents.pop_front();
    }
    if start_worker() {
        stage(s);
    } else {
        super::super::show_in_corner(s.panel());
    }
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span {
        column,
        text: text.into(),
        tone,
    }
}

/// A span that ends at the panel's right edge.
fn right(text: impl Into<String>, tone: Tone) -> Span {
    let text = text.into();
    span(COLUMNS.saturating_sub(text.chars().count() as u16), text, tone)
}

/// A row of a label at the left and its value at the right.
fn line(label: &str, value: impl Into<String>, tone: Tone) -> Row {
    Row {
        band: Band::Plain,
        spans: vec![span(0, label, Tone::Dim), right(value, tone)],
    }
}

/// A frame time as the rate it makes and itself, in the columns every
/// such row shares: "<rate> fps  <time> ms", the time with a decimal
/// under 100 ms.
fn rate_and_time(ms: f32) -> String {
    let time = if ms < 99.95 { format!("{ms:.1}") } else { format!("{ms:.0}") };
    format!("{:>3.0} fps {time:>6} ms", 1000.0 / ms.max(0.001))
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1u32 << 30)
}

fn vram_rows(used: u64, target: Option<u64>, budget: u64) -> [Row; 2] {
    let tone = if used > budget { Tone::Fixed } else { Tone::Value };
    let used = gb(used);
    let usage = match target.map(gb) {
        Some(target) => {
            let figure = |gb: f64| {
                if gb < 100.0 { format!("{gb:.1}") } else { format!("{gb:.0}") }
            };
            let used = figure(used);
            let target = figure(target);
            // A value just below 100 GB can round to five characters ("100.0").
            let label = if used.len() + target.len() > 8 { "tgt" } else { "target" };
            format!("used {used}  {label} {target} GB")
        }
        None => format!("used {used:.1} GB"),
    };
    [line("VRAM", usage, tone), line("DXGI budget", format!("{:.1} GB", gb(budget)), Tone::Value)]
}

/// A size as the pools' rows give it: GB with a decimal from 1 GB on,
/// else MB.
fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 { format!("{:.1} GB", gb(bytes)) } else { format!("{} MB", bytes >> 20) }
}

const NO_POOL_DETAIL: u64 = 512 << 20;

// Same breakdown as the card memory summary, using this refresh's account and
// PSO count so we don't acquire the allocator budget lock a second time.
fn pool_hint(account: &hostmem::Account, used: u64, budget: u64, pipelines: u64) -> Option<NoPoolHint> {
    (used.saturating_sub(account.total(Place::Card)) >= NO_POOL_DETAIL)
        .then(|| hostmem::nopool_hint(account, used, budget, pipelines))
}

fn top_contributor(hint: &NoPoolHint) -> String {
    let tags = &hint.breakdown;
    let (name, bytes) = hostmem::NO_POOL_KINDS
        .iter()
        .map(|&k| (k.name(), tags.bytes[k as usize], tags.counts[k as usize]))
        .filter(|&(_, bytes, _)| bytes > 0)
        .max_by_key(|&(_, bytes, count)| (bytes, count))
        .map(|(name, bytes, _)| (name, bytes))
        .unwrap_or(("unattributed", hint.unattributed_bytes.max(0) as u64));
    if bytes < 1 << 20 {
        format!("{name} <1MB")
    } else if bytes < 1 << 30 {
        format!("{name} {}MB", bytes >> 20)
    } else {
        format!("{name} {:.1}GB", gb(bytes))
    }
}

fn counter(n: u64) -> String {
    if n > 99_999 { "99999+".into() } else { n.to_string() }
}

// What a memory problem's block says besides it, for a report. Keep the
// advisor's own words and advice. Reclaim totals are historical, so they
// never contribute to the live VRAM stack or displace a pool.
fn memory_notes(info: &mut LimiterInfo, hint: Option<&NoPoolHint>, counts: [u64; 5]) {
    use std::fmt::Write;

    let [cycles, _, bytes, fallbacks, failures] = counts;
    if hint.is_none() && cycles == 0 {
        return;
    }
    info.headline.push_str("  ·  ");
    if let Some(hint) = hint {
        let tip = info.tip.get_or_insert_default();
        if !tip.is_empty() {
            tip.push_str("  ·  ");
        }
        let _ = write!(tip, "NoPool: {}", top_contributor(hint));
        // The pipelines tile always shows this count. Give recovery
        // priority in the headline once it has run.
        if cycles == 0 {
            let _ = write!(info.headline, "{} PSOs", hint.pipelines);
        }
    }
    if cycles > 0 {
        let _ = write!(info.headline, "WDDM {}x {}", counter(cycles), size(bytes));
        if failures > 0 {
            let _ = write!(info.headline, ", {} failed", counter(failures));
        } else if fallbacks > 0 {
            let _ = write!(info.headline, ", {} fallback", counter(fallbacks));
        } else {
            // Live sampling refreshes priorities without evicting. The
            // byte count covers the selected objects, not memory freed.
            info.headline.push_str(" processed");
        }
    }
}

fn reclaim_rows(rows: &mut Vec<Row>, [cycles, objects, bytes, fallbacks, failures]: [u64; 5]) {
    if cycles == 0 {
        return;
    }
    let pair = |a, b| format!("{} / {}", counter(a), counter(b));
    rows.push(line("WDDM updates", size(bytes), Tone::Value));
    rows.push(line("cycles / objs", pair(cycles, objects), Tone::Dim));
    if fallbacks > 0 || failures > 0 {
        rows.push(line("fallback/fail", pair(fallbacks, failures), Tone::Fixed));
    }
}

/// A pool's colour, harmonized with the VODKA launcher theme palette.
fn colour(pool: Pool) -> [u8; 3] {
    match pool {
        Pool::Streamed => [0xf9, 0x73, 0x16],   // Ember orange
        Pool::Textures => [0xfb, 0xbf, 0x24],   // Warm amber
        Pool::Copies => [0x4a, 0xde, 0x80],     // Ready green
        Pool::FedHeap => [0x38, 0xbd, 0xf8],    // Crisp sky
        Pool::Geometry => [0xc0, 0x84, 0xfc],   // Soft violet
        Pool::RayTracing => [0xf8, 0x71, 0x71], // Coral red
        Pool::Bind => [0x2d, 0xd4, 0xbf],       // Teal
        Pool::FrameGen => [0xf4, 0x72, 0xb6],   // Rose
        Pool::Sharpen => [0x86, 0xef, 0xac],    // Mint
        Pool::RayReconstruction => [0x81, 0x8c, 0xf8], // Periwinkle
        Pool::Upload => [0xa3, 0xe6, 0x35],     // Lime
        Pool::ReadBack => [0xd6, 0xb2, 0x8a],   // Sand
        Pool::Diagnostics => [0xa8, 0x9f, 0x96],// Warm stone
        Pool::AliasPool => [0xfd, 0xe0, 0x47],  // Bright gold
    }
}

/// A pool with less than this on the card has no row of its own.
const ROW_LEAST: u64 = 64 << 20;

/// The card's memory by the layer's pools, under the `VRAM` row: a bar
/// of the pools and the free space of the layer's heaps stacked,
/// largest first, and the memory no pool names after them, on a scale
/// whose whole width is the larger of `budget` and `used` (or of what
/// the pools hold), with a mark at the budget; then, largest first, a
/// row for each of these of [`ROW_LEAST`] or more, its name in its
/// colour and its size, with a bar of its share of the same scale
/// under it; the smaller ones, whatever they are, in one row.
fn memory(rows: &mut Vec<Row>, budget: u64, used: u64, pipelines: u64) {
    let free = super::super::free_rgb();
    let other = super::super::other_rgb();
    let unnamed_c = super::super::unnamed_rgb();
    let a = crate::hostmem::now();
    let mut parts: Vec<(&str, u64, [u8; 3])> =
        a.largest(Place::Card).into_iter().map(|(p, bytes)| (p.name(), bytes, colour(p))).collect();
    if a.free[Place::Card as usize] > 0 {
        parts.push(("heaps' free space", a.free[Place::Card as usize], free));
    }
    parts.sort_by_key(|&(_, bytes, _)| std::cmp::Reverse(bytes));
    let named = a.total(Place::Card);
    let unnamed = used.saturating_sub(named);
    let scale = budget.max(used).max(named).max(1);
    let share = |bytes: u64| (u128::from(bytes) * u128::from(u16::MAX) / u128::from(scale)) as u16;
    let meter = |parts: Vec<(u16, [u8; 3])>, mark: Option<u16>, thick: u8| Row {
        band: Band::Meter { parts, mark, thick },
        spans: Vec::new(),
    };
    let stacked = parts.iter().map(|&(_, bytes, c)| (share(bytes), c)).chain([(share(unnamed), unnamed_c)]).collect();
    rows.push(meter(stacked, Some(share(budget)), 4));
    if unnamed > 0 {
        let at = parts.iter().position(|p| p.1 < unnamed).unwrap_or(parts.len());
        parts.insert(at, ("named by no pool", unnamed, unnamed_c));
    }
    let small: u64 = parts.iter().filter(|p| p.1 < ROW_LEAST).map(|p| p.1).sum();
    parts.retain(|p| p.1 >= ROW_LEAST);
    if small > 0 {
        parts.push(("the smaller ones", small, other));
    }
    for (name, bytes, c) in parts {
        // The remainder's name in the panel's dim tone: its colour is
        // dimmer, as its bar's place is.
        let tone = if c == unnamed_c { Tone::Dim } else { Tone::Rgb(c) };
        let spans = vec![span(0, name, tone), right(size(bytes), Tone::Text)];
        rows.push(Row { band: Band::Plain, spans });
        rows.push(meter(vec![(share(bytes), c)], None, 2));
    }
    if let Some(hint) = pool_hint(&a, used, budget, pipelines) {
        rows.push(line("NoPool", top_contributor(&hint), Tone::Value));
    }
}

impl Sampler {
    fn panel(&self) -> Panel {
        // The title's frames: the last second's rate, large, and its
        // frame time; after the rate, in brackets, what the swap chain
        // was given while frame generation runs.
        let each = crate::dlssfg::generated_each();
        let backend = if crate::dlssfg::running() { "DLSS" } else { "FG" };
        let shown = match (self.presents.front(), self.presents.back()) {
            (Some(&(t0, c0)), Some(&(t1, c1))) if each > 0 && t1 > t0 => {
                Some((c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64())
            }
            _ => None,
        };
        let (mut n, mut sum) = (0u32, 0.0f32);
        // At high frame rates the graph covers less than one second.
        for &ms in self.minute.iter().rev() {
            if sum >= RATE_OVER_MS {
                break;
            }
            (n, sum) = (n + 1, sum + ms);
        }
        let longest = self.times.iter().copied().fold(0.0f32, f32::max);
        let title_rate = if n > 0 { f64::from(n) * 1000.0 / f64::from(sum) } else { 0.0 };
        if n > 0 && sum > 0.0 {
            let fps = (n as f32 * 1000.0 / sum).to_bits();
            let ms = (sum / n as f32).to_bits();
            super::LATEST_RATE.store((u64::from(fps) << 32) | u64::from(ms), Ordering::Relaxed);
        }
        let mut head = Vec::new();
        if n > 0 {
            let rate = format!("{:.0}", n as f32 * 1000.0 / sum);
            let mut after = rate.chars().count() as u16 * 2 + 1;
            head.push(span(0, rate, Tone::Heading));
            if let Some(shown) = shown {
                let shown = format!("({shown:.0})");
                let width = shown.chars().count() as u16;
                head.push(span(after, shown, Tone::Rgb(super::super::ok_rgb())));
                after += width + 1;
            }
            head.push(span(after, "fps", Tone::Dim));
            head.push(right(format!("{:.1} ms", sum / n as f32), Tone::Value));
        } else {
            head.push(span(0, "-", Tone::Dim));
            head.push(span(3, "fps", Tone::Dim));
        }
        let mut rows = vec![Row { band: Band::Head, spans: head }];
        if let Some([rw, rh, ow, oh]) = crate::dlss::dispatch_sizes() {
            rows.push(line("Render", format!("{rw}x{rh} > {ow}x{oh}"), Tone::Value));
        }
        let limiter = super::super::advisor::panel_diagnosis();
        if Size::of(self.toggles) == Size::Simple {
            if let Some([one, _, _]) = super::frame_lows(self.lows.iter().copied()) {
                rows.push(line("1% low", rate_and_time(one), Tone::Value));
            } else {
                rows.push(line("1% low", "-", Tone::Dim));
            }
            // The simple panel stays small: only a memory problem.
            if let Some(d) = limiter.filter(|d| d.is_memory()) {
                limiter_rows(&mut rows, &d);
            }
            return Panel { columns: COLUMNS, rows };
        }
        // The frames' times, a bar each, the top of the graph the
        // longest (at least 33.3 ms, a frame at 30 fps); one more than
        // half again as long as the median is a hitch.
        let mut sorted: Vec<f32> = self.times.iter().copied().collect();
        sorted.sort_by(f32::total_cmp);
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        let top = longest.max(1000.0 / 30.0);
        let bars = self
            .times
            .iter()
            .map(|&ms| {
                let tone = if ms > 1.5 * median { Tone::Fixed } else { Tone::Value };
                ((ms / top * 255.0).clamp(0.0, 255.0) as u8, tone)
            })
            .collect();
        rows.push(Row {
            band: Band::Bars(bars),
            spans: Vec::new(),
        });
        // The last minute's frames: the slowest hundredth and the
        // slowest thousandth of them, each as the mean of those
        // frames' times (at least one frame), and the longest.
        if let Some([one, tenth, longest]) = super::frame_lows(self.lows.iter().copied()) {
            rows.push(line("1% low", rate_and_time(one), Tone::Value));
            rows.push(line("0.1% low", rate_and_time(tenth), Tone::Value));
            rows.push(line("longest", rate_and_time(longest), Tone::Dim));
        } else {
            for label in ["1% low", "0.1% low", "longest"] {
                rows.push(line(label, "-", Tone::Dim));
            }
        }
        // Frame generation: what presents it, the multiplier it reaches
        // (presented over the title's rate, as measured) and the rate shown.
        if let Some(value) = shown.and_then(|shown| frame_gen_value(backend, shown, title_rate)) {
            rows.push(line("frame gen", value, Tone::Rgb(super::super::ok_rgb())));
        }
        if let Some(d) = limiter.filter(|d| d.is_problem()) {
            limiter_rows(&mut rows, &d);
        }
        // The card's last second, from the frame line.
        let [busy, copied] = [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
        if !busy.is_nan() {
            rows.push(line("GPU", format!("{busy:.0}%  {copied:.0} MB/frame"), Tone::Value));
        }
        // The processors: this process's share of all of them, and the
        // whole PC's (near 100% the PC is the limit, not the card).
        if let Some((own, pc, busiest)) = super::cpu_percent() {
            let tone = if pc >= 90.0 { Tone::Fixed } else { Tone::Value };
            rows.push(line("CPU", format!("{own:.0}%  PC {pc:.0}%"), tone));
            if let Some(busiest) = busiest {
                let tone = if busiest >= 90.0 { Tone::Fixed } else { Tone::Value };
                rows.push(line("busiest thread", format!("{busiest:.0}%"), tone));
            } else {
                rows.push(line("busiest thread", "-", Tone::Dim));
            }
        }
        // Memory: the process's private memory in the PC's physical
        // memory (`crate::host::private_resident`); the card's own memory in
        // use, the target the layer aims to stay under
        // (`crate::cardmem`) and the budget, then that memory by the
        // layer's pools ([`memory`]); and the PC's memory shared with
        // the card once it is used.
        rows.push(line("RAM", format!("{:.1} GB", gb(crate::host::private_resident())), Tone::Value));
        let [_, _, making, waiting] = crate::pipeline::host_counts();
        let ready = crate::pipeline::live_host_count();
        if let Some(g) = crate::host::host().and_then(|h| h.video_memory_groups()) {
            let target = crate::cardmem::figures().map(|f| f.target());
            rows.extend(vram_rows(g[0][1], target, g[0][0]));
            memory(&mut rows, g[0][0], g[0][1], ready);
            if g[1][1] >= 1 << 29 {
                let tone = if g[1][1] > g[1][0] { Tone::Fixed } else { Tone::Value };
                rows.push(line("shared", format!("{:.1} / {:.1} GB", gb(g[1][1]), gb(g[1][0])), tone));
            }
        }
        reclaim_rows(&mut rows, crate::residency::reclaim_counts());
        // Reflex 2 Frame Warp metrics (only shown in the expanded panel when enabled).
        if let Some(fw) = crate::framewarp::overlay_stats() {
            for (label, value, tone) in framewarp_rows(fw) {
                rows.push(line(label, value, tone));
            }
        }
        // Host pipelines retained for use; and, while any is being
        // made, those being made now and those queued behind them (the
        // queue's count holds both).
        rows.push(line("pipelines (PSOs)", ready.to_string(), Tone::Value));
        if waiting > 0 {
            rows.push(line("compiling", format!("{making} now, {} queued", waiting.saturating_sub(making)), Tone::Fixed));
        }
        Panel { columns: COLUMNS, rows }
    }

    /// Builds a structured Tequila F9 [`PerfSnapshot`] off-present on the
    /// `larp-perf-overlay` background worker thread using only lock-free
    /// atomics and OS telemetry queries.
    fn snapshot(&self) -> PerfSnapshot {
        let mode = match Size::of(self.toggles) {
            Size::Full => HudMode::Full,
            _ => HudMode::Simple,
        };

        // Headline 1-second rolling FPS & frame time.
        let (mut n, mut sum) = (0u32, 0.0f32);
        for &ms in self.minute.iter().rev() {
            if sum >= RATE_OVER_MS {
                break;
            }
            (n, sum) = (n + 1, sum + ms);
        }
        let (fps, frame_ms) = if n > 0 && sum > 0.0 {
            let f = n as f32 * 1000.0 / sum;
            let ms = sum / n as f32;
            super::LATEST_RATE.store((u64::from(f.to_bits()) << 32) | u64::from(ms.to_bits()), Ordering::Relaxed);
            (Some(f), Some(ms))
        } else {
            (None, None)
        };

        // Frame generation presented FPS & measured multiplier.
        let each = crate::dlssfg::generated_each();
        let fg_active = each > 0;
        let fg_backend = fg_active.then(|| if crate::dlssfg::running() { "DLSS" } else { "FG" }.to_owned());
        let fg_shown_fps = match (self.presents.front(), self.presents.back()) {
            (Some(&(t0, c0)), Some(&(t1, c1))) if fg_active && t1 > t0 => {
                let shown = (c1 - c0) as f64 / t1.duration_since(t0).as_secs_f64();
                (shown.is_finite() && shown > 0.0).then_some(shown as f32)
            }
            _ => None,
        };
        let fg_multiplier = match (fg_shown_fps, fps) {
            (Some(shown), Some(base)) if base > 0.0 => Some((shown / base).clamp(1.0, 9.9)),
            _ if each > 0 => Some((each + 1) as f32),
            _ => None,
        };

        let frame_times_ms: Vec<f32> = self.times.iter().copied().collect();
        let jitter_ms = compute_jitter_ms(&frame_times_ms);
        let (low_1pct_ms, low_01pct_ms, longest_ms) = match super::frame_lows(self.lows.iter().copied()) {
            Some([one, tenth, max]) => (Some(one), Some(tenth), Some(max)),
            None => (None, None, None),
        };

        // Resolution, upscaler, RT/RR/NR/HDR/Reflex config metadata.
        let (render_size, output_size) = match crate::dlss::dispatch_sizes() {
            Some([rw, rh, ow, oh]) => (Some((rw, rh)), Some((ow, oh))),
            None => (None, crate::dlss::output_size()),
        };
        let dlss = crate::dlss::on();
        let upscaler = dlss.then(|| "DLSS".to_owned());
        let upscaler_preset = if dlss { crate::dlss::active_preset() } else { None };
        let adv_sample = super::super::advisor::latest_sample();
        let ray_reconstruction = adv_sample.is_some_and(|s| s.ray_reconstruction)
            || (dlss && crate::rr::ready());
        let neural_rendering = adv_sample.is_some_and(|s| s.neural_rendering)
            || crate::dlss::nr::epoch() != 0;
        let account = crate::hostmem::now();
        let rt_active = account.pools[Pool::RayTracing as usize][Place::Card as usize] > 0;
        let hdr_active = crate::hdr::hdr_active();
        let reflex_label = if crate::reflex::presenting_frame() != 0
            || (crate::streamline::active() && each > 0)
        {
            Some("Reflex".to_owned())
        } else {
            None
        };
        let console_profile = match crate::console::current() {
            Console::SeriesX => "XSX",
            Console::SeriesS => "XSS",
        };

        let mut limiter = super::super::advisor::panel_diagnosis().and_then(|d| LimiterInfo::from_diagnosis(&d));

        // GPU busy & copy bus MB/frame.
        let [busy, copied] = [&BUSY, &COPIED].map(|v| f32::from_bits(v.load(Ordering::Relaxed)));
        let gpu_busy_pct = busy.is_finite().then_some(busy);
        let gpu_copied_mb = copied.is_finite().then_some(copied);

        // CPU game / whole PC / single busiest thread %.
        let (cpu_game_pct, cpu_pc_pct, cpu_busiest_pct) = match super::cpu_percent() {
            Some((own, pc, busiest)) => (Some(own), Some(pc), busiest),
            None => (None, None, None),
        };

        // RAM & VRAM.
        let (ram_used_gb, ram_free_gb) = if mode == HudMode::Full {
            (
                Some(gb(crate::host::private_resident()) as f32),
                crate::host::available_physical_ram().map(|b| gb(b) as f32),
            )
        } else {
            (None, None)
        };
        let vram = crate::host::host()
            .and_then(|h| h.video_memory_groups())
            .map(|g| {
                let target = crate::cardmem::figures().map(|f| f.target());
                let pools = if mode == HudMode::Full {
                    account.largest(Place::Card)
                } else {
                    Vec::new()
                };
                VramInfo::from_live(
                    g[0][1],
                    target,
                    g[0][0],
                    g[1][1],
                    g[1][0],
                    pools,
                    account.free[Place::Card as usize],
                    account.total(Place::Card),
                )
            });

        let [_, _, making, waiting] = crate::pipeline::host_counts();
        let ready = crate::pipeline::live_host_count();
        if mode == HudMode::Full
            && let Some(info) = limiter.as_mut().filter(|l| l.is_memory)
        {
            let hint = vram.as_ref().and_then(|v| pool_hint(&account, v.used_bytes, v.budget_bytes, ready));
            memory_notes(info, hint.as_ref(), crate::residency::reclaim_counts());
        }
        let framewarp = (mode == HudMode::Full)
            .then(|| crate::framewarp::overlay_stats().map(FrameWarpInfo::from_stats))
            .flatten();

        PerfSnapshot {
            mode,
            fps,
            frame_ms,
            jitter_ms,
            fg_shown_fps,
            fg_backend,
            fg_multiplier,
            frame_times_ms,
            low_1pct_ms,
            low_01pct_ms,
            longest_ms,
            render_size,
            output_size,
            upscaler,
            upscaler_preset,
            ray_reconstruction,
            neural_rendering,
            rt_active,
            hdr_active,
            reflex_label,
            console_profile,
            build_version: env!("CARGO_PKG_VERSION"),
            limiter,
            gpu_busy_pct,
            gpu_copied_mb,
            gpu_clock_mhz: None,
            gpu_power_w: None,
            gpu_temp_c: None,
            cpu_game_pct,
            cpu_pc_pct,
            cpu_busiest_pct,
            ram_used_gb,
            ram_free_gb,
            vram,
            pipelines_total: ready,
            pipelines_making: making,
            pipelines_queued: waiting.saturating_sub(making),
            framewarp,
        }
    }
}

/// What limits the frame rate (`super::super::advisor`): the figure,
/// and under it what helps.
fn limiter_rows(rows: &mut Vec<Row>, d: &super::super::advisor::Diagnosis) {
    rows.push(line("Limiter", d.short(), d.tone()));
    if let Some(tip) = d.tip() {
        rows.push(Row { band: Band::Plain, spans: vec![right(tip, Tone::Dim)] });
    }
}

/// Formats 1–3 compact Reflex 2 Frame Warp rows guaranteed to fit in [`COLUMNS`] (30).
/// A blocked or failed warp says why; only a mouse being learned says calibrating.
fn framewarp_rows(fw: crate::framewarp::OverlayStats) -> Vec<(&'static str, String, Tone)> {
    use crate::framewarp::WarpState;
    let mut out = Vec::with_capacity(3);
    let blocked = match fw.state {
        WarpState::MissingDll => Some(("no latewarp DLL", Tone::Fixed)),
        WarpState::NgxFailed => Some(("NGX failed", Tone::Fixed)),
        WarpState::BlockedByFg => Some(("off with FG (env)", Tone::Dim)),
        WarpState::FieldRefused => Some(("field refused", Tone::Fixed)),
        WarpState::Stretched => Some(("off: stretched", Tone::Dim)),
        WarpState::CalibratingMouse => Some(("calibrating mouse", Tone::Dim)),
        WarpState::Ready | WarpState::Active => None,
    };
    if let Some((text, tone)) = blocked {
        out.push(("frame warp", text.into(), tone));
        return out;
    }
    if fw.state == WarpState::Ready {
        out.push(("frame warp", "Reflex 2 ready".into(), Tone::Dim));
        return out;
    }
    out.push(("frame warp", "Reflex 2".into(), Tone::Rgb(super::super::ok_rgb())));
    out.push(("input age", format!("{:.1} ms", fw.age_ms), Tone::Value));
    let gpu_ms = fw.gpu_us as f64 / 1000.0;
    out.push(("warp gpu", format!("{gpu_ms:.2} ms  {:.1} deg", fw.warp_deg), Tone::Value));
    out
}

#[cfg(test)]
mod tests;
