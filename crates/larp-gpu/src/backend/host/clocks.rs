//! The card's clock, the presents that run ahead, and what the reports and frame threads hook in.

use super::*;

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
pub(super) static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
pub(super) static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued on either
/// host queue; how much of that while the thread that holds the submission
/// lock was working (the card idle behind us: preparing and copying back
/// are done with the card standing); how long that thread stood waiting for
/// the card; how long both host queues had something of ours to run with
/// neither standing at a wait for the other (the card could run both); and
/// per queue how long it stood at a wait for the other ([`card_clock_held`]).
///
/// Watch existing submission signals, including the private fences for
/// readbacks and frame generation. Helper uploads share the next mark.
pub(super) static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
pub(super) static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
pub(super) fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
pub(super) fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
pub(super) fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
pub(super) struct CardClock {
    /// The host's own fence per host queue ([`Host::fences`]), which a
    /// queue's wait for the other names.
    pub(super) host: [ID3D12Fence; 2],
    pub(super) state: Mutex<ClockState>,
    /// Per queue: a signal was sent.
    pub(super) sent: [std::sync::Condvar; 2],
    /// Per queue: a wait for the other queue was put on it.
    pub(super) waits: [std::sync::Condvar; 2],
}

/// A submission fence, or an independent readback or frame-generation fence.
#[derive(Clone, PartialEq)]
pub(super) enum ClockMark {
    Host(u64),
    Private(ID3D12Fence, u64),
}

impl ClockMark {
    pub(super) fn resolve<'a>(&'a self, host: &'a ID3D12Fence) -> (&'a ID3D12Fence, u64) {
        match self {
            Self::Host(value) => (host, *value),
            Self::Private(fence, value) => (fence, *value),
        }
    }
}

pub(super) struct ClockState {
    /// Latest existing fence point covering each queue's work.
    pub(super) sent: [ClockMark; 2],
    /// Per queue, since when the card has reached its last signal (`None`
    /// while something sent to it is not run).
    pub(super) idle: [Option<std::time::Instant>; 2],
    /// While both are idle: since when, and what [`worked`] said then.
    pub(super) none: Option<(std::time::Instant, u64)>,
    /// Per queue, the waits for the other queue put on it and not yet
    /// watched, oldest first: the signals sent on its fence before the
    /// wait, and the value of the other queue's host fence it waits for.
    pub(super) waits: [std::collections::VecDeque<(ClockMark, u64)>; 2],
    /// Per queue, while it stands at a wait for the other queue (what was
    /// sent to it before the wait has run, the other has not reached the
    /// wait's value): since when.
    pub(super) held: [Option<std::time::Instant>; 2],
    /// While both have something sent and not run and neither stands at a
    /// wait for the other: since when.
    pub(super) both: Option<std::time::Instant>,
}

impl ClockState {
    pub(super) fn new() -> Self {
        Self {
            sent: [const { ClockMark::Host(0) }; 2],
            idle: [Some(std::time::Instant::now()); 2],
            none: None,
            waits: Default::default(),
            held: [None; 2],
            both: None,
        }
    }

    pub(super) fn sent_at(&mut self, queue: usize, mark: ClockMark) {
        self.sent[queue] = mark;
        if self.idle[queue].take().is_some() {
            if let Some((since, worked_then)) = self.none.take() {
                CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
            }
            clock_both(self);
        }
    }
}

#[test]
pub(super) fn card_clock_uses_existing_queue_marks_including_skipped_group_signals() {
    let mut state = ClockState::new();
    for value in [3, 7, 8] {
        state.sent_at(0, ClockMark::Host(value));
        assert!(state.sent[0] == ClockMark::Host(value));
        assert!(state.sent[1] == ClockMark::Host(0));
        assert!(state.idle[0].is_none() && state.idle[1].is_some());
    }
}

/// After a change of a queue's idle or held time: starts or ends the
/// stretch in which both queues run something ([`ClockState::both`]).
pub(super) fn clock_both(state: &mut ClockState) {
    let on = (0..2).all(|q| state.idle[q].is_none() && state.held[q].is_none());
    if on {
        state.both.get_or_insert_with(std::time::Instant::now);
    } else if let Some(since) = state.both.take() {
        CARD_CLOCK_US[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The clock's second thread for host queue `queue`: for each wait for the
/// other queue put on it, in order, notes from when the queue stands at
/// the wait (what was sent before it has run) until the other queue has
/// reached the wait's value.
pub(super) fn card_clock_held(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let reached = |fence: &ID3D12Fence, value: u64| {
        // SAFETY: a plain query; the fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
    };
    let other = crate::queues::other(queue);
    loop {
        let (before, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(wait) = state.waits[queue].pop_front() {
                    break wait;
                }
                state = clock.waits[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
        };
        let (fence, mark) = before.resolve(&clock.host[queue]);
        reached(fence, mark);
        // SAFETY: a plain query.
        if unsafe { clock.host[other].GetCompletedValue() } >= value {
            continue;
        }
        {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held[queue] = Some(std::time::Instant::now());
            clock_both(&mut state);
        }
        reached(&clock.host[other], value);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(since) = state.held[queue].take() {
            CARD_CLOCK_US[4 + queue].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        clock_both(&mut state);
    }
}

// SAFETY: fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The event belongs exclusively to the waiting thread. A successful
/// registration must always consume its wake, even if the fence races
/// ahead immediately. Leave the normal removal/error path intact.
pub(super) fn arm_if_pending(fence: &ID3D12Fence, value: u64, event: HANDLE) -> windows::core::Result<bool> {
    // SAFETY: live fence and an auto-reset event kept until the wait ends.
    unsafe {
        let done = fence.GetCompletedValue();
        if done >= value && done != u64::MAX {
            return Ok(false);
        }
        fence.SetEventOnCompletion(value, event)?;
    }
    Ok(true)
}

/// The clock's thread for host queue `queue`: waits for the newest signal
/// sent to it and notes when the card got there with nothing newer behind
/// it.
pub(super) fn card_clock_watch(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let other = crate::queues::other(queue);
    let mut seen = ClockMark::Host(0);
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            while state.sent[queue] == seen {
                state = clock.sent[queue].wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.sent[queue].clone()
        };
        let (fence, value) = target.resolve(&clock.host[queue]);
        if let Ok(true) = arm_if_pending(fence, value, event) {
            // SAFETY: the observed fence remains live through the wait.
            unsafe { WaitForSingleObject(event, INFINITE) };
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sent[queue] == seen && state.idle[queue].is_none() {
            let now = std::time::Instant::now();
            state.idle[queue] = Some(now);
            clock_both(&mut state);
            if state.idle[other].is_some() {
                state.none = Some((now, worked()));
            }
        }
    }
}

/// Presents sent ahead ([`late`]), since the last frame-rate line: how many
/// earlier ones the card had not finished at each, how long the swap
/// chain's `Present` took, and how long after that call the present's own
/// flight landed (the card had copied the frame to the back buffer). For
/// the question of how far the title's frames run ahead of the picture.
#[derive(Default)]
pub(super) struct PresentsAhead {
    /// Presents in the air by the submission they flew as, and when their
    /// `Present` returned.
    pub(super) flying: std::collections::VecDeque<(u64, std::time::Instant)>,
    pub(super) presents: u64,
    /// Earlier presents in the air at a present: summed, the most.
    pub(super) air: (u64, u64),
    /// `Present` calls, microseconds: summed, the longest.
    pub(super) call: (u64, u64),
    /// From `Present` returning to the flight landing, microseconds:
    /// landings, summed, the longest.
    pub(super) land: (u64, u64, u64),
}

pub(super) static PRESENTS_AHEAD: Mutex<Option<PresentsAhead>> = Mutex::new(None);

pub(super) fn presents_ahead() -> std::sync::MutexGuard<'static, Option<PresentsAhead>> {
    PRESENTS_AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present sent ahead as submission `flown`, with `air` earlier ones not
/// finished, whose `Present` took `call`.
pub(super) fn present_ahead(flown: u64, air: u64, call: std::time::Duration) {
    let mut p = presents_ahead();
    let p = p.get_or_insert_with(PresentsAhead::default);
    let us = call.as_micros() as u64;
    p.presents += 1;
    p.air = (p.air.0 + air, p.air.1.max(air));
    p.call = (p.call.0 + us, p.call.1.max(us));
    p.flying.push_back((flown, std::time::Instant::now()));
}

/// Submissions up to `last` have landed: the presents among them.
pub(super) fn presents_landed(last: u64) {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    while let Some(&(flown, since)) = p.flying.front() {
        if flown > last {
            break;
        }
        p.flying.pop_front();
        let us = since.elapsed().as_micros() as u64;
        p.land = (p.land.0 + 1, p.land.1 + us, p.land.2.max(us));
    }
}

/// For the frame-rate line: [`PresentsAhead`].
pub(super) fn presents_ahead_line() {
    let paced_waits = PACED_WAITS.swap(0, Ordering::Relaxed);
    if paced_waits > 0 {
        tracing::debug!(
            paced_waits,
            "present pacer: waits capping non-Reflex presents in flight"
        );
    }
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    if p.presents == 0 {
        return;
    }
    let n = p.presents as f64;
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that call \
         to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        p.presents,
        p.air.0 as f64 / n,
        p.air.1,
        p.call.0 as f64 / n / 1000.0,
        p.call.1 as f64 / 1000.0,
        if p.land.0 == 0 { 0.0 } else { p.land.1 as f64 / p.land.0 as f64 / 1000.0 },
        p.land.2 as f64 / 1000.0,
        p.land.0,
    );
    (p.presents, p.air, p.call, p.land) = (0, (0, 0), (0, 0), (0, 0, 0));
}

pub(super) fn card_clock_enabled() -> bool {
    static FORCE: OnceLock<bool> = OnceLock::new();
    // The automatic advisor also consumes GPU busy samples without F9 open.
    cfg!(feature = "diagnostics")
        || *FORCE.get_or_init(|| std::env::var("LARP_CARD_CLOCK").is_ok_and(|v| v.trim() == "1"))
        || crate::overlay::advisor::mode() != crate::overlay::advisor::Mode::Off
        || crate::overlay::shown()
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time. Returns the card's busy share by this count, in percent.
pub(super) fn card_clock_line(frames: f64, ms: f64) -> f64 {
    let [idle, behind, stood, both, graphics, compute] =
        CARD_CLOCK_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    if !card_clock_enabled() {
        return f64::NAN;
    }
    let busy = if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 };
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms; both host queues had \
         something of ours to run, neither standing at a wait for the other, {both:.1} ms; standing at a wait for \
         the other queue: the graphics queue {graphics:.1} ms, the compute queue {compute:.1} ms",
        busy
    );
    busy
}

/// Of the preparing: title memory copies (microseconds, bytes), since the
/// last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of one run,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second list, for its prelude or its list
/// behind, made when it first needs one, [`HostList::prelude`]); and, in
/// diagnostics builds, the bytes the process's private memory grew by while
/// lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in one run, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in one run: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (around the making of lists).
#[cfg(feature = "diagnostics")]
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// The process's private memory that is in the PC's physical memory (the
/// performance panel's RAM row). The private bytes are not that on
/// Windows: they count every page committed, touched or not, and whatever
/// else the system charges to the process's commit. Windows reports the
/// private working set in the longer form of the counters
/// (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 on); a system that
/// fills only the short form leaves the field 0, or refuses the longer
/// one, and the private bytes stand in: an older Windows.
pub(crate) fn private_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PROCESS_MEMORY_COUNTERS_EX2`: `cb`, the page faults, six sizes
    /// (the working set's and the quotas'), `PagefileUsage`, its peak and
    /// `PrivateUsage`, `PrivateWorkingSetSize`, `SharedCommitUsage`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _before: [usize; 6],
        pagefile: usize,
        _between: [usize; 2],
        private_working_set: usize,
        _shared_commit: u64,
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: our own process; the structure begins as the short form does
    // and `cb` says its whole size, which is what the call may fill.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return c.private_working_set as u64;
    }
    // The short form, which every system fills.
    c = Counters { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: as above; the short form is the structure's beginning, up
    // to the peak of `PagefileUsage`.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.pagefile as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
pub(super) static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// What the runtime prints with the diagnostics report, after the GPU side's
/// lines (`larp-hle`: the storage module's counts, the settings
/// manager's update), in the order they were added.
pub(super) static ON_REPORT: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds to what the runtime prints with each diagnostics report.
pub fn on_report(report: fn()) {
    ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).push(report);
}

/// What the runtime prints with each report in every build, release too
/// (`larp-hle` gameinput's line).
pub(super) static ON_EVERY_REPORT: OnceLock<fn()> = OnceLock::new();

/// Sets what the runtime prints with each report, in every build.
pub fn on_every_report(report: fn()) {
    let _ = ON_EVERY_REPORT.set(report);
}

/// What each of the layer's threads that does a frame's work beside the
/// title's threads calls first (`larp-hle`'s placement: binds it where
/// the title's threads run).
pub(super) static ON_FRAME_THREAD: OnceLock<fn()> = OnceLock::new();

/// Sets what each of the layer's frame threads calls first.
pub fn on_frame_thread(start: fn()) {
    let _ = ON_FRAME_THREAD.set(start);
}

pub(super) static ON_BACKGROUND_THREAD: OnceLock<fn(bool)> = OnceLock::new();
pub(super) static FRAME_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// Scheduling and hitch counters adapted from recompdev/tequila v0.1.0
// (GPL-3.0). Keep the callbacks here so the GPU crate stays independent of HLE.
/// Sets what background worker threads call to bind (`true`) or unbind (`false`)
/// onto non-frame cores (E-cores on Intel hybrid CPUs).
pub fn on_background_thread(bind: fn(bool)) {
    let _ = ON_BACKGROUND_THREAD.set(bind);
}

/// Records the number of logical processors bound to title/frame threads.
pub fn set_frame_threads(count: usize) {
    FRAME_THREADS.store(count, Ordering::Relaxed);
}

/// Effective logical processor count for title/frame threads (`<=12T` guards use
/// this so 6P+8E hybrid CPUs pinned to 12 P-core threads get 6-core protections).
pub(crate) fn effective_frame_threads() -> usize {
    let bound = FRAME_THREADS.load(Ordering::Relaxed);
    if bound > 0 {
        bound
    } else {
        std::thread::available_parallelism().map_or(8, |n| n.get())
    }
}

/// Binds (`ecores_only = true`) or unbinds (`false`) the current background
/// worker thread onto non-frame cores (E-cores on Intel hybrid CPUs).
pub(crate) fn background_thread(ecores_only: bool) {
    if let Some(bind) = ON_BACKGROUND_THREAD.get() {
        bind(ecores_only);
    }
}

/// Opts the current thread out of Windows 11 EcoQoS execution-speed throttling.
pub(crate) fn disable_thread_power_throttling() {
    // SAFETY: plain call on our own thread; `state` outlives the call.
    unsafe {
        use windows::Win32::System::Threading::{
            GetCurrentThread, SetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
            THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE,
            ThreadPowerThrottling,
        };
        let state = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: 0,
        };
        let _ = SetThreadInformation(
            GetCurrentThread(),
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        );
    }
}

/// Per-frame microsecond breakdown slots for hitch diagnostics (`LARP_HITCH_MS`).
pub(crate) const HITCH_PRESENT: usize = 0;
pub(crate) const HITCH_DLSSFG: usize = 1;
pub(crate) const HITCH_PREP: usize = 2;
pub(crate) const HITCH_PRE_PREP: usize = 3;
pub(crate) const HITCH_GPU_WAIT: usize = 4;
pub(crate) const HITCH_THIN_WAIT: usize = 5;
pub(crate) const HITCH_REFLEX: usize = 6;
pub(crate) const HITCH_FRAME_WAIT: usize = 7;
pub(crate) const HITCH_HEAPFEED: usize = 8;
pub(crate) const HITCH_PSO_WAIT: usize = 9;
/// Waits for the system to bring a texture's memory to the card.
pub(crate) const HITCH_RESIDENCY: usize = 10;
/// Heaps made, by any thread: others' allocations wait for the system meanwhile.
pub(crate) const HITCH_HEAPS: usize = 11;
pub(super) static HITCH_US: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
pub(super) static HITCH_DRAWN_PREV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_hitch_us(slot: usize, us: u64) {
    if us > 0 && hitch_threshold_us() != 0 {
        HITCH_US[slot].fetch_add(us, Ordering::Relaxed);
    }
}

pub(super) fn hitch_threshold_us() -> u64 {
    static THRESH: OnceLock<u64> = OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("LARP_HITCH_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(65)
            .saturating_mul(1000)
    })
}
