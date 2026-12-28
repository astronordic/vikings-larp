// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! Frame pacing: the title sets a frame interval and waits for each frame
//! to begin. Ours is a clock started by the first interval set, ticking
//! once per interval; the token is the frame number. Each event kind
//! (origin, vblank, flip) happens once per tick, so two waits for the same
//! kind never end on the same tick: the title polls the origin
//! with "token on time-out" (starting its next frame at once) and is paced
//! by a blocking wait for the flip before each present.
//!
//! shortcut: event offsets are ignored (every event is at the tick); tie
//! the clock to presentation if a title paces by them.
//!
//! The coarse part of each wait sleeps on a thread-local high-resolution
//! waitable timer (`CreateWaitableTimerExW` with
//! `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`, Windows 10 1803+) instead of
//! `Sleep`'s system tick, then spins the (adaptive, `LARP_ADAPTIVE_SPIN`)
//! tail to the deadline; `LARP_UNFOCUSED_FPS` caps the rate while the
//! window is in the background. Both ported from `larp-more-better v0.6.3`
//! (GPL-3.0-or-later), on top of this tree's per-kind clocks and
//! `LARP_FLIP_REBASE`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use crate::object::{HRESULT, S_FALSE, S_OK, This};

pub mod mip_limits;

/// What a wait returns when its time is up first.
const TIMEOUT: HRESULT = S_FALSE;
/// The frame-origin event: the one that starts frames and makes tokens.
const ORIGIN: u32 = 0;
/// Make the frame's token even if the wait times out (the title starts the
/// frame early).
const TOKEN_ON_TIMEOUT: u32 = 2;
const SIXTIETH: Duration = Duration::from_micros(16_667);
const SPIN_MARGIN: Duration = Duration::from_micros(1500);
/// The adaptive margin never sheds below this: a sleep that overshoots by
/// less is still covered by the spin, so a quiet run that decays the margin
/// cannot turn the next ordinary timer jitter under load into a late flip.
const SPIN_FLOOR: Duration = Duration::from_micros(500);
static SPIN_US: [AtomicU64; LAST.len()] =
    [const { AtomicU64::new(SPIN_MARGIN.as_micros() as u64) }; LAST.len()];

fn next_spin_margin(margin: Duration, overshoot: Duration) -> Duration {
    // Cover a late wake immediately, then shed one eighth per clean sleep.
    overshoot
        .saturating_add(Duration::from_micros(100))
        .max(margin - margin / 8)
        .clamp(SPIN_FLOOR, Duration::from_millis(2))
}

fn default_on(asked: Option<&str>) -> bool {
    !asked.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|k| v.eq_ignore_ascii_case(k))
    })
}

/// Track each event kind's real sleep overshoot for the spin tail
/// (`LARP_ADAPTIVE_SPIN`, default on; `=0` keeps the fixed 1.5 ms spin).
/// Once was tied to `LARP_SMOOTH_FRAME_PACING`. Same wake time: a late
/// sleep grows the margin at once to cover it (up to 2 ms, more than the
/// fixed margin). Less spinning: after accurate sleeps it sheds to
/// [`SPIN_FLOOR`], handing up to 1 ms per wait of a fast core back to the
/// title's and the list translators' threads.
fn adaptive_spin() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| default_on(std::env::var("LARP_ADAPTIVE_SPIN").ok().as_deref()));
    *ON
}

/// Thread-local high-resolution waitable timer (`CreateWaitableTimerExW`
/// with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`). `None` where the system
/// refuses one, and [`sleep_coarse`] falls back to `std::thread::sleep`.
struct HighResTimer(windows_sys::Win32::Foundation::HANDLE);

impl HighResTimer {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, TIMER_ALL_ACCESS,
        };
        // SAFETY: creating an unnamed, auto-reset high-resolution waitable timer.
        let handle = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        if handle.is_null() {
            tracing::debug!("frame pacing: no high-resolution waitable timer; coarse waits use Sleep");
            None
        } else {
            Some(Self(handle))
        }
    }

    /// Blocks for `dur`; `false` if the timer could not be armed or waited.
    fn wait(&self, dur: Duration) -> bool {
        use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
        use windows_sys::Win32::System::Threading::{INFINITE, SetWaitableTimer, WaitForSingleObject};
        // A relative due time is negative, in 100-nanosecond units.
        let Ok(ticks) = i64::try_from(dur.as_nanos() / 100) else {
            return false;
        };
        if ticks <= 0 {
            return true;
        }
        let due = -ticks;
        // SAFETY: `self.0` is a live waitable timer owned by this thread.
        unsafe {
            if SetWaitableTimer(self.0, &due, 0, None, std::ptr::null(), 0) == 0 {
                return false;
            }
            WaitForSingleObject(self.0, INFINITE) == WAIT_OBJECT_0
        }
    }
}

impl Drop for HighResTimer {
    fn drop(&mut self) {
        // SAFETY: `self.0` was returned by `CreateWaitableTimerExW` and is non-null.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

thread_local! {
    /// `None`: not tried yet on this thread; `Some(None)`: refused.
    static WAIT_TIMER: RefCell<Option<Option<HighResTimer>>> = const { RefCell::new(None) };
}

/// Sleeps about `dur` on this thread's high-resolution waitable timer
/// (wake jitter ~0.3-0.6 ms instead of a whole system tick), falling back
/// to `std::thread::sleep`. The deadline-exact part is the caller's spin.
pub(crate) fn sleep_coarse(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    let waited = WAIT_TIMER.with(|cell| {
        let mut slot = cell.borrow_mut();
        slot.get_or_insert_with(HighResTimer::open).as_ref().is_some_and(|t| t.wait(dur))
    });
    if !waited {
        std::thread::sleep(dur);
    }
}

/// Sleeps `dur` with sub-50 us precision: [`sleep_coarse`] up to the last
/// `tail`, then a spin to the exact deadline. Returns at once on zero.
pub(crate) fn sleep_precise_tail(dur: Duration, tail: Duration) {
    if dur.is_zero() {
        return;
    }
    let deadline = Instant::now() + dur;
    let (coarse, _) = sleep_spin_split(dur, tail);
    sleep_coarse(coarse);
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

fn sleep_spin_split(wait: Duration, margin: Duration) -> (Duration, Duration) {
    let tail = wait.min(margin);
    (wait - tail, tail)
}

/// Keep the target fixed even if the thread was preempted after planning.
/// Return time blocked and lateness separately, including coarse overshoot.
fn wait_until(
    deadline: Instant,
    adaptive_us: Option<&AtomicU64>,
    mut now: impl FnMut() -> Instant,
    sleep: impl FnOnce(Duration),
) -> (Duration, Duration) {
    let start = now();
    if start >= deadline {
        return (Duration::ZERO, start.duration_since(deadline));
    }
    let margin = adaptive_us.map_or(SPIN_MARGIN, |us| {
        Duration::from_micros(us.load(Ordering::Relaxed))
    });
    let (coarse, _) = sleep_spin_split(deadline - start, margin);
    if !coarse.is_zero() {
        sleep(coarse);
        if let Some(us) = adaptive_us {
            let overshoot = now().duration_since(start).saturating_sub(coarse);
            let next = next_spin_margin(margin, overshoot);
            us.store(next.as_micros() as u64, Ordering::Relaxed);
        }
    }
    loop {
        let end = now();
        if end >= deadline {
            return (end - start, end - deadline);
        }
        std::hint::spin_loop();
    }
}

/// Rebase a clock's phase on a missed tick (`LARP_FLIP_REBASE`, default on;
/// `=0` keeps the boot-time grid). With the grid fixed, a frame that ends
/// past its tick returns at once but the next deadline is still the grid's
/// next point, however soon: a 45 ms spike at a 60 FPS cap shows as
/// 16.7 -> 45 -> 5 -> 16.7 ms, a second jolt after the first. Rebased, the
/// clock's origin moves to the late flip, so the next one comes a whole
/// interval after it: one step back to the cap and no short frame. Below the
/// cap every flip misses and returns at once either way (no latency added).
/// Only blocking waits rebase; a poll (time-out shorter than an interval)
/// and a time-out never move the clock.
fn flip_rebase() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| default_on(std::env::var("LARP_FLIP_REBASE").ok().as_deref()));
    *ON
}

/// Whether the presentation window has the focus (`crate::host`
/// `WM_ACTIVATE`, [`set_window_focused`]). Starts focused, so headless and
/// automated runs never throttle.
static WINDOW_FOCUSED: AtomicBool = AtomicBool::new(true);
/// The frame interval while unfocused, in microseconds (`LARP_UNFOCUSED_FPS`);
/// 0: no cap.
static UNFOCUSED_CAP_US: AtomicU64 = AtomicU64::new(0);
static UNFOCUSED_CAP_INIT: std::sync::Once = std::sync::Once::new();

fn fps_to_interval_us(fps: u32) -> u64 {
    let fps = u64::from(fps.max(1));
    (1_000_000 + fps / 2) / fps
}

/// `LARP_UNFOCUSED_FPS`: unset / empty / `0` / `off` / `false` / `no` ->
/// `None` (no cap, the default, so unfocused benchmarks never throttle);
/// `1..=1000` -> `Some(fps)`.
fn parse_unfocused_fps(raw: Option<&str>) -> Option<u32> {
    let s = raw?.trim();
    if s.is_empty() || ["0", "off", "false", "no"].iter().any(|w| s.eq_ignore_ascii_case(w)) {
        return None;
    }
    s.parse::<u32>().ok().filter(|v| (1..=1000).contains(v))
}

fn unfocused_cap_us() -> u64 {
    UNFOCUSED_CAP_INIT.call_once(|| {
        if let Some(fps) = parse_unfocused_fps(std::env::var("LARP_UNFOCUSED_FPS").ok().as_deref()) {
            let us = fps_to_interval_us(fps);
            UNFOCUSED_CAP_US.store(us, Ordering::Release);
            tracing::info!(fps, interval_us = us, "frame interval: unfocused FPS cap armed (LARP_UNFOCUSED_FPS)");
        }
    });
    UNFOCUSED_CAP_US.load(Ordering::Acquire)
}

/// The interval the clocks run at: `base`, or the unfocused cap's if the
/// window is unfocused and that is longer.
fn interval_for_focus(base: Duration, focused: bool, unfocused_cap_us: u64) -> Duration {
    if focused || unfocused_cap_us == 0 {
        base
    } else {
        base.max(Duration::from_micros(unfocused_cap_us))
    }
}

/// Whether frame waits are now held to the unfocused cap: they sleep
/// without a spin tail then, handing the CPU back.
pub(crate) fn unfocused_throttled() -> bool {
    !WINDOW_FOCUSED.load(Ordering::Relaxed) && unfocused_cap_us() != 0
}

/// The presentation window gained (`true`) or lost the focus
/// (`crate::host`'s `WM_ACTIVATE` / `WM_ACTIVATEAPP`).
pub(crate) fn set_window_focused(focused: bool) {
    if WINDOW_FOCUSED.swap(focused, Ordering::AcqRel) != focused && unfocused_cap_us() != 0 {
        clock().refocus();
    }
}

/// Whole-refresh VSync hold period in nanoseconds (0: off; adapted from
/// larp-more-better v0.6.3, GPL-3.0-or-later). Shortens the software clock
/// slightly under `k` display VBlanks so `Present(k, 0)` owns cadence without
/// fighting the software timer.
static VBLANK_HOLD_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn held_to_vblanks(interval: Duration) -> Duration {
    match VBLANK_HOLD_NS.load(Ordering::Acquire) {
        0 => interval,
        ns => interval.min(Duration::from_nanos(ns)),
    }
}

/// The active paced frame interval before any VBlank hold shortening.
pub(crate) fn paced_interval() -> Duration {
    let base = clock().base.unwrap_or(SIXTIETH);
    interval_for_focus(base, WINDOW_FOCUSED.load(Ordering::Relaxed), unfocused_cap_us())
}

/// Applies or clears the whole-refresh VSync hold period (`host::vblanks`).
pub(crate) fn hold_to_vblanks(period: Option<Duration>) {
    let ns = period.map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX).max(1));
    if VBLANK_HOLD_NS.load(Ordering::Acquire) != ns {
        let mut guard = clock();
        if VBLANK_HOLD_NS.swap(ns, Ordering::AcqRel) != ns {
            if guard.timer.is_some() {
                let base = guard.base.unwrap_or(SIXTIETH);
                guard.restart(base);
            }
            tracing::info!(hold_ns = ns, "frame interval: held just under the display's vblanks");
        }
    }
}

fn parse_catch_up(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn catch_up() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = parse_catch_up(std::env::var("LARP_FRAME_CATCH_UP").ok().as_deref());
        if enabled {
            tracing::info!("frame pacing: LARP_FRAME_CATCH_UP=1, short waits can take the latest missed tick");
        }
        enabled
    })
}

#[derive(Clone, Copy)]
struct Clock {
    start: Instant,
    interval: Duration,
    /// The tick number at `start` (ticks go on across interval changes).
    first: u64,
    earliest: Option<Instant>,
    /// Move `start` to a missed tick's deadline ([`flip_rebase`]).
    rebase: bool,
    /// An opted-in short poll may consume a missed tick once.
    catch_up: bool,
}

struct FrameWait {
    tick: u64,
    deadline: Instant,
    timed_out: bool,
    smooth: bool,
}

impl Clock {
    fn next_tick(&self, now: Instant, last: u64) -> Option<(u64, Instant, bool)> {
        let elapsed = now.saturating_duration_since(self.start).as_nanos();
        let interval = self.interval.as_nanos().max(1);
        let after = last.checked_add(1)?;
        let tick = self.first.checked_add(u64::try_from(elapsed / interval).ok()?)?.checked_add(1)?.max(after);
        let at = u128::from(tick - self.first).checked_mul(interval)?;
        let next = self.start.checked_add(Duration::from_nanos(u64::try_from(at).ok()?))?;
        Some((tick, next, tick > after))
    }

    fn plan(&mut self, now: Instant, last: u64, limit: Duration, smooth: bool, replay: bool) -> FrameWait {
        let expired = |tick, deadline| FrameWait { tick, deadline, timed_out: true, smooth: false };
        let Some((tick, next, missed)) = self.next_tick(now, last) else {
            return expired(last, now);
        };
        let Some(timeout) = now.checked_add(limit) else {
            return expired(last, now);
        };
        // Only full waits are synthetic. A replay can run many ticks ahead
        // of wall time, even beyond the caller's normal timeout.
        if replay && limit >= self.interval {
            return FrameWait { tick: tick - u64::from(missed), deadline: now, timed_out: false, smooth: false };
        }
        // A poll normally needs enough time for the next deadline, even
        // when late. Catch-up skips the backlog without rebasing a poll.
        if next > timeout && !(missed && self.catch_up) {
            return expired(tick, timeout);
        }
        let mut deadline = if missed { now } else { next };
        let smooth = smooth && limit >= self.interval;
        if smooth {
            // Recover at most a quarter interval per flip, without moving the clock's origin.
            deadline = deadline.max(self.earliest.unwrap_or(now).min(timeout));
            self.earliest = deadline.checked_add(self.interval - self.interval / 4);
        }
        let tick = tick - u64::from(missed);
        if missed && self.rebase && limit >= self.interval {
            // The next tick is a whole interval after this late one.
            self.start = deadline;
            self.first = tick;
        }
        FrameWait {
            tick,
            deadline,
            timed_out: false,
            smooth,
        }
    }
}

type Clocks = [Clock; LAST.len()];
// Stays opt-in (A/B: frametime regressions, README). It only binds when a flip
// would come less than 3/4 of an interval after the previous one: a frame that
// missed its tick by more than a quarter interval at the cap, or one shorter
// than 3/4 interval below it. Below the cap (e.g. 35-40 FPS with a 60 FPS
// interval) every flip misses and returns at once (`deadline = now`), so
// neither this nor the wait's precision touches frame-to-frame variance there:
// that comes from the frame's own CPU time (the submission's `thin_wait`).
static SMOOTH: LazyLock<bool> =
    LazyLock::new(|| std::env::var("LARP_SMOOTH_FRAME_PACING").as_deref() == Ok("1"));

// Change the cap and restart the clock under the same lock. A concurrent
// SetFrameIntervalX must not restore an interval chosen before an F10 edit.
#[derive(Default)]
struct FrameClock {
    /// One clock per event kind (Tequila: per-kind absolute deadlines).
    timer: Option<Clocks>,
    /// The interval the clocks were last restarted with, before the
    /// unfocused cap ([`interval_for_focus`]).
    base: Option<Duration>,
    configured_fps: Option<u32>,
    live: Option<(Duration, u64)>,
    mip_sample: Option<mip_limits::Sample>,
}

static CLOCK: Mutex<FrameClock> = Mutex::new(FrameClock {
    timer: None,
    base: None,
    configured_fps: None,
    live: None,
    mip_sample: None,
});
static FRAME: AtomicU64 = AtomicU64::new(0);

/// Remember the effective setting at boot without starting the title's clock.
pub fn configure_fps(fps: Option<u32>) {
    clock().configured_fps = fps;
}

/// Apply a live F10 cap immediately, including the title's commit window.
pub fn apply_live_fps(fps: Option<u32>) {
    clock().apply(fps, None, current());
}

/// Returning to the title's own value still needs the brief commit
/// protection, but must not leave a configured cap behind.
pub fn restore_title_fps(fps: Option<u32>) {
    clock().apply(None, fps, current());
}

impl FrameClock {
    fn apply(&mut self, configured: Option<u32>, title: Option<u32>, frame: u64) {
        self.configured_fps = configured;
        let Some(fps) = configured.or(title).filter(|&f| f > 0) else {
            self.live = None;
            return;
        };
        let us = (1_000_000u64 + u64::from(fps) / 2) / u64::from(fps);
        let interval = Duration::from_micros(us);
        // The title reads the previous value just before committing the
        // changed settings block. Absorb stale requests for four frames (#219).
        self.live = Some((interval, frame.saturating_add(4)));
        self.restart(interval);
        tracing::info!(fps, ?interval, "frame interval: applied live frame_rate setting");
    }

    fn restart(&mut self, base: Duration) {
        self.base = Some(base);
        let paced =
            interval_for_focus(base, WINDOW_FOCUSED.load(Ordering::Relaxed), unfocused_cap_us());
        let interval = held_to_vblanks(paced);
        // A new interval starts from now, after the last tick handed out.
        let first = LAST.iter().map(|t| t.load(Ordering::Relaxed)).max().unwrap_or(0);
        let clock = Clock {
            start: Instant::now(),
            interval,
            first,
            earliest: None,
            rebase: flip_rebase(),
            catch_up: catch_up(),
        };
        self.timer = Some([clock; LAST.len()]);
        crate::reflex::frame_limit(paced);
    }

    /// The focus or the unfocused cap changed: running clocks restart at the
    /// interval for it. Clocks not started yet start right at their first wait.
    fn refocus(&mut self) {
        if self.timer.is_some() {
            let base = self.base.unwrap_or(SIXTIETH);
            self.restart(base);
            tracing::info!(
                focused = WINDOW_FOCUSED.load(Ordering::Relaxed),
                interval = ?self.timer.as_ref().map(|t| t[0].interval),
                "frame interval: window focus changed"
            );
        }
    }

    fn effective_interval_us(&self, asked_us: u32, frame: u64) -> Duration {
        if let Some((interval, until)) = self.live && frame <= until {
            return interval;
        }
        // Adapted from @Anon0ne's #1073. Series S can request 60 Hz for a
        // configured 40 FPS at boot and on later display commits (#1023).
        match asked_us {
            16_667 if self.configured_fps == Some(40) => Duration::from_micros(25_000),
            0 => SIXTIETH,
            us => Duration::from_micros(u64::from(us)),
        }
    }
}

fn clock() -> std::sync::MutexGuard<'static, FrameClock> {
    CLOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Device method: a frame every `length` microseconds. The period is how
/// many intervals a frame may take to reach the display (pipeline depth),
/// not part of the rate.
pub(crate) extern "system" fn set_interval(
    _: This,
    _output: This,
    length: u32,
    _period: u32,
    _flags: u32,
) -> HRESULT {
    let interval = {
        let mut clock = clock();
        let interval = clock.effective_interval_us(length, current());
        clock.restart(interval);
        interval
    };
    tracing::info!(?interval, asked_us = length, "frame interval: asked by the title");
    S_OK
}

fn issues_token(kind: u32, hr: HRESULT, flags: u32) -> bool {
    kind == ORIGIN && (hr == S_OK || flags & TOKEN_ON_TIMEOUT != 0)
}

#[cfg(feature = "replay")]
fn unpaced() -> bool {
    static ACTIVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let active = std::env::var("LARP_REPLAY_UNPACED").as_deref() == Ok("1");
        if active {
            tracing::warn!("CPU diagnostic: bypassing blocking frame-event waits, title simulation unchanged");
        }
        active
    })
}

/// Device method: events are scheduled at every tick.
pub(crate) extern "system" fn schedule(
    _: This,
    _kind: u32,
    _offset: u32,
    _list: *const u8,
    _flags: u32,
) -> HRESULT {
    S_OK
}

/// Frames begun so far (frame waits that ended).
pub fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

/// Per event kind (origin, vblank, flip and later kinds): the last tick a
/// wait for it ended on.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Device method: blocks until the next tick (or the time-out); an origin
/// wait then hands out the new frame's token. Other events keep the token
/// the title passes. By default all event kinds share the same fixed cadence.
pub(crate) extern "system" fn wait(
    _: This,
    kind: u32,
    timeout_ms: u32,
    _list: *const u8,
    flags: u32,
    token: *mut u64,
) -> HRESULT {
    larp_tracy::title_thread_name("title: waits for frame events");
    let _zones = crate::submitzones::enter(crate::submitzones::Place::FrameWait);
    let origin = kind == ORIGIN;
    let index = (kind as usize).min(LAST.len() - 1);
    let last = &LAST[index];
    let limit = Duration::from_millis(u64::from(timeout_ms));
    let smooth = !origin && *SMOOTH;
    #[cfg(feature = "replay")]
    let replay = unpaced();
    #[cfg(not(feature = "replay"))]
    let replay = false;
    let (wait, poll, planned_at) = {
        let mut clocks = clock();
        let now = Instant::now();
        let FrameClock { timer, base, .. } = &mut *clocks;
        let clocks = timer.get_or_insert_with(|| {
            *base = Some(SIXTIETH);
            let interval = held_to_vblanks(interval_for_focus(
                SIXTIETH,
                WINDOW_FOCUSED.load(Ordering::Relaxed),
                unfocused_cap_us(),
            ));
            crate::reflex::frame_limit(interval);
            [Clock {
                start: now,
                interval,
                first: 0,
                earliest: None,
                rebase: flip_rebase(),
                catch_up: catch_up(),
            }; LAST.len()]
        });
        let event = &mut clocks[index];
        let wait = event.plan(now, last.load(Ordering::Relaxed), limit, smooth, replay);
        (wait, limit < event.interval, now)
    };
    let _timed = crate::framewaits::call(if poll {
        crate::framewaits::Call::EventPoll
    } else {
        crate::framewaits::Call::EventWait
    });
    let adaptive_us = (wait.smooth || adaptive_spin()).then_some(&SPIN_US[index]);
    let (blocked, _late) = if wait.deadline <= planned_at {
        (Duration::ZERO, Duration::ZERO)
    } else if unfocused_throttled() {
        // In the background: no spin tail, the CPU goes back to the system.
        let start = Instant::now();
        sleep_coarse(wait.deadline.saturating_duration_since(start));
        let end = Instant::now();
        (end - start, end.saturating_duration_since(wait.deadline))
    } else {
        wait_until(wait.deadline, adaptive_us, Instant::now, sleep_coarse)
    };
    let wait_us = blocked.as_micros() as u64;
    crate::framewaits::slept(wait_us);
    crate::reflex::note_wait(crate::host::HITCH_FRAME_WAIT, wait_us);
    crate::host::note_hitch_us(crate::host::HITCH_FRAME_WAIT, wait_us);
    let hr = if wait.timed_out {
        TIMEOUT
    } else {
        last.fetch_max(wait.tick, Ordering::Relaxed);
        S_OK
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::PaceWaits, 1);
        add(C::PaceUs, wait_us);
    }
    // A frame begun on a time-out takes no tick: its flip still does.
    if issues_token(kind, hr, flags) {
        // Tokens count frames (consecutive), not ticks.
        let frame = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
        // The title's frame as it begins one: the origin event's new token.
        larp_tracy::frame_mark_named!("title frame (origin event)");
        crate::sharpen::trim_disabled();
        crate::framewarp::WarpWork::trim_disabled();
        crate::host::tick();
        crate::cardmem::pressure_tick(frame);
        mip_limits::frame();
        crate::pieces::frame();
        crate::stall::start();
        // The frame is taken here; its submission is marked as beginning
        // after the flip's wait below, so the pacer's sleep is not counted
        // as the title's submission.
        crate::reflex::frame_origin();
        if !token.is_null() {
            // SAFETY: checked non-null; the title passes its token.
            unsafe { token.write(frame) };
        }
    } else if !origin && hr == S_OK {
        // The blocking wait before the present (the flip) has slept: the
        // frame's submission begins now, as Reflex is to count it.
        crate::reflex::submit_begin();
    }
    #[cfg(feature = "diagnostics")]
    tracing::trace!(
        kind,
        timeout_ms,
        flags,
        hr,
        tick = wait.tick,
        planned_us = wait.deadline.saturating_duration_since(planned_at).as_micros() as u64,
        blocked_us = wait_us,
        late_us = _late.as_micros() as u64,
        frame = current(),
        "frame wait: returned"
    );
    hr
}

/// Device method: no statistics are kept, so none are returned.
pub(crate) extern "system" fn statistics(
    _: This,
    _token: u64,
    _kinds: u32,
    count: *mut u32,
    _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: checked non-null.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(test)]
mod tests;
