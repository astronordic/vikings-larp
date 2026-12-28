//! The lighting phase recorded in parts by several threads.

use super::*;

pub(super) fn lighting_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_LIGHTING_BOOST").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Wake workers outside the queue mutex once every sentinel is queued.
pub(super) fn subrender_defer_wake_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| default_on_flag(std::env::var("LARP_SUBRENDER_DEFER_WAKE").ok().as_deref()))
}

pub(super) fn lighting_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_LIGHTING_SPLIT").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Adapted from VODKA v0.8.0, GPL-3.0-or-later: a request for no wait
/// (`LARP_LIGHTING_3WAY_SYNC=none`) disables the dependent split, since
/// running C concurrently with the pre-`0x47` writes is never safe.
pub(super) fn allow_three_way(sync: ThreeWaySync, toggle: Option<&str>) -> bool {
    sync != ThreeWaySync::None && !matches!(toggle.map(str::trim), Some("0" | "false" | "off" | "no"))
}

pub(super) fn lighting_split_3way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        lighting_split_enabled()
            && allow_three_way(lighting_3way_sync(), std::env::var("LARP_LIGHTING_SPLIT_3WAY").ok().as_deref())
    })
}

pub(super) fn lighting_split_4way_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        lighting_split_3way_enabled()
            && !matches!(
                std::env::var("LARP_LIGHTING_SPLIT_4WAY").ok().as_deref().map(str::trim),
                Some("0" | "false" | "off" | "no")
            )
    })
}

pub(super) fn rt_phase_boost_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_RT_PHASE_BOOST").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!("perf: critical-path priority boost for RT phase=78 (LARP_RT_PHASE_BOOST) on={on}");
        on
    })
}

// P11-B can start at A's entry, before A finishes its scene writes.
pub(super) fn parse_p11_split(value: Option<&str>) -> bool {
    matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

pub(super) fn p11_split_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_p11_split(std::env::var("LARP_P11_SPLIT").ok().as_deref()))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ThreeWaySync {
    None,
    Past46,
    Past47,
    Full,
}

pub(super) fn parse_three_way_sync(val: Option<&str>) -> ThreeWaySync {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("none" | "0" | "off") => ThreeWaySync::None,
        Some("past46" | "46") => ThreeWaySync::Past46,
        Some("past47" | "47") => ThreeWaySync::Past47,
        Some("full" | "all") => ThreeWaySync::Full,
        // Before Marker 0x47, Part A (A2 in four-way) calls 0x16c8250 at
        // 0x15b57e3. That thunk jumps to 0x16c8260, which writes 0x8769dc0,
        // 0x8769dc4 and 0x8769d2c. The call at 0x15b57f2 reads 0x8d422a0
        // and 0x8d422b0 before Part C writes them. Waiting for PAST_46
        // preserves that order while C can still overlap the rest of A and B.
        _ => ThreeWaySync::Past46,
    }
}

pub(super) fn lighting_3way_sync() -> ThreeWaySync {
    static MODE: OnceLock<ThreeWaySync> = OnceLock::new();
    *MODE.get_or_init(|| parse_three_way_sync(std::env::var("LARP_LIGHTING_3WAY_SYNC").ok().as_deref()))
}

pub(super) fn lighting_prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_LIGHTING_PROF").ok().as_deref().map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

// ============================================================================
// Parallel Split of Lighting Phase (`phase=1`, `0x15b4aa0`/`0x15b4ab0`) &
// Phase 11 (`phase=11`, `0x1258ad0`/`0x1258ae0`)
// ============================================================================
// Splits `0x15b4ab0` at exact RT-depth=0, crossing-branches=0 boundaries:
//   - Part A1 (`0x3e..0x15b511b`): depth copy + `UnlockRT`, jumps to Epilog
//     at `0x15b5120` and releases C when the task returns.
//   - Part A2 (`0x15b5120..0x48`): binds per-thread `gctx` globals, signals
//     `PAST_46` at `0x47`, `PAST_47` at `0x48`, `PART_A_DONE` at `0x49`, then
//     jumps to Epilog (`0x15b6d84`).
//   - Part B (`0x49..0x4b`): injected right after Part A/A2 in `run_phases`'s
//     ring so RAGE 9 allocates adjacent GPU command lists in exact submission
//     order with native `rage_tex_track` cross-list barrier resolution. Waits
//     for `PAST_46` before `49b` (`0x15b6207`, run only with a mirror on the
//     screen) and before it lights the reflection rays (`0x15b62eb`), signals
//     `PART_B_DONE` at `0x15b63b4`, and jumps to Epilog (or finishes
//     `0x4e..0x53` in 2-way mode).
//   - Part C (`0x15b63ab..0x53`): runs `LockRT(1)` + `0x4e..0x53` + Epilog.

#[repr(C, align(64))]
pub(super) struct RagePhase {
    pub(super) dep_sem: usize,  // +0x00
    pub(super) fn_ptr: usize,   // +0x08
    pub(super) this_ptr: usize, // +0x10
    pub(super) arg_u32: u32,    // +0x18
    pub(super) phase_id: u32,   // +0x1C
    pub(super) _pad: [u64; 4],  // +0x20..+0x40
}

#[repr(transparent)]
pub(super) struct StaticPhase(pub(super) UnsafeCell<RagePhase>);

// SAFETY: Written exclusively on the single Render thread inside `run_phases`
// before subrender workers are woken for the wave, and only after the previous
// split set has drained (`claim_split_set` on `LIGHT_IN_FLIGHT` /
// `P11_IN_FLIGHT`); read-only by workers while the set is in flight.
unsafe impl Sync for StaticPhase {}

impl StaticPhase {
    pub(super) const fn new(phase_id: u32) -> Self {
        Self(UnsafeCell::new(RagePhase {
            dep_sem: 0,
            fn_ptr: 0,
            this_ptr: 0,
            arg_u32: 0,
            phase_id,
            _pad: [0; 4],
        }))
    }

    #[inline]
    pub(super) fn addr(&self) -> usize {
        self.0.get() as usize
    }

    /// # Safety
    /// Must only be called on the Render thread after `claim_split_set`
    /// succeeded for this phase's group (no worker is executing it and it is
    /// not queued).
    #[inline]
    pub(super) unsafe fn write(&self, fn_ptr: usize, this_ptr: usize, arg_u32: u32, phase_id: u32) {
        // SAFETY: exclusive Render-thread access before wave dispatch.
        let p = unsafe { &mut *self.0.get() };
        p.dep_sem = 0;
        p.fn_ptr = fn_ptr;
        p.this_ptr = this_ptr;
        p.arg_u32 = arg_u32;
        p.phase_id = phase_id;
    }
}

pub(super) static PART_A2_PHASE: StaticPhase = StaticPhase::new(1);
pub(super) static PART_B_PHASE: StaticPhase = StaticPhase::new(1);
pub(super) static PART_C_PHASE: StaticPhase = StaticPhase::new(1);
pub(super) static P11_B_PHASE: StaticPhase = StaticPhase::new(0x0B);

/// The exact title `RagePhase` split this frame (Part A / A1 of lighting, Part
/// A of `phase=11`); 0 when none is pending. Set at injection, taken by the
/// worker that starts it (`take_split_source`), so a second instance of the
/// same phase function runs unsplit.
pub(super) static LIGHT_SRC_PHASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static P11_SRC_PHASE: AtomicUsize = AtomicUsize::new(0);
/// Tier of the lighting split set now in flight (2, 3 or 4 ways), set with it.
pub(super) static LIGHT_TIER: AtomicU8 = AtomicU8::new(0);

/// Parts of the current split set not yet finished (`lpt_exec_task` clears
/// each part's bit after its last signal). A new frame splits only once the
/// previous set has fully drained, so the static phases and the sync state
/// are never reused under a running part.
pub(super) static LIGHT_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
pub(super) static P11_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
pub(super) const LIGHT_PART_A: u32 = 1 << 0;
pub(super) const LIGHT_PART_A2: u32 = 1 << 1;
pub(super) const LIGHT_PART_B: u32 = 1 << 2;
pub(super) const LIGHT_PART_C: u32 = 1 << 3;
pub(super) const P11_PART_A: u32 = 1 << 0;
pub(super) const P11_PART_B: u32 = 1 << 1;
pub(super) static LIGHT_UNDRAINED_SKIPS: AtomicU64 = AtomicU64::new(0);
pub(super) static P11_UNDRAINED_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Marks the parts in `mask` in flight if the previous set has drained;
/// false (and nothing changed) while any part of it still runs or is queued.
#[inline]
pub(super) fn claim_split_set(in_flight: &AtomicU32, mask: u32) -> bool {
    in_flight.compare_exchange(0, mask, Ordering::AcqRel, Ordering::Acquire).is_ok()
}

/// Marks one part finished. Idempotent.
#[inline]
pub(super) fn release_split_part(in_flight: &AtomicU32, part: u32) {
    in_flight.fetch_and(!part, Ordering::Release);
}

#[inline]
pub(super) fn is_split_source(src: &AtomicUsize, phase: usize) -> bool {
    phase != 0 && src.load(Ordering::Acquire) == phase
}

/// Takes the frame's split source if `phase` is that exact instance: true at
/// most once per injection, never for another instance of the same function.
#[inline]
pub(super) fn take_split_source(src: &AtomicUsize, phase: usize) -> bool {
    // Ordinary tasks miss both sources. Avoid two locked cmpxchgs on
    // shared source addresses on every such task across all recorders.
    is_split_source(src, phase) && src.compare_exchange(phase, 0, Ordering::AcqRel, Ordering::Acquire).is_ok()
}

/// Logs (rate-limited) a frame that stayed unsplit because the previous
/// split set had not drained.
pub(super) fn note_undrained(group: &str, skips: &AtomicU64, in_flight: &AtomicU32) {
    let n = skips.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n >= 64 && n.is_power_of_two()) {
        tracing::warn!(
            "{group} split: previous split set not drained (parts in flight {:#x}); frame left unsplit (skips={n})",
            in_flight.load(Ordering::Acquire),
        );
    }
}

pub(super) static SPLIT_INSTALLED: AtomicBool = AtomicBool::new(false);
pub(super) static SPLIT_3WAY_INSTALLED: AtomicBool = AtomicBool::new(false);
pub(super) static SPLIT_4WAY_INSTALLED: AtomicBool = AtomicBool::new(false);
pub(super) static SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
pub(super) static SPLIT_3WAY_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
pub(super) static SPLIT_4WAY_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
pub(super) static P11_SPLIT_INSTALLED: AtomicBool = AtomicBool::new(false);
pub(super) static P11_SPLIT_ACTIVE_THIS_FRAME: AtomicBool = AtomicBool::new(false);
pub(super) static P11_EPOCH: AtomicU64 = AtomicU64::new(0);
pub(super) static P11_READY_FAST: AtomicBool = AtomicBool::new(true);
pub(super) static P11_SYNC: (Mutex<(u64, bool)>, Condvar) = (Mutex::new((0, true)), Condvar::new());
pub(super) static P11_PROF_FRAMES: AtomicU64 = AtomicU64::new(0);
pub(super) static P11_PROF_A_US: AtomicU64 = AtomicU64::new(0);
pub(super) static P11_PROF_B_US: AtomicU64 = AtomicU64::new(0);
pub(super) static SPLIT_EPOCH: AtomicU64 = AtomicU64::new(0);
// All marker writes and waiter registration share one mutex. The acquire
// snapshot lets the scheduler and already-released consumers skip the lock.
pub(super) const PAST_46: u8 = 1;
pub(super) const PAST_47: u8 = 2;
pub(super) const PART_A_DONE: u8 = 4;
pub(super) const PART_B_DONE: u8 = 8;
// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #245).
// A1 never publishes A2's marker or completion.
pub(super) const PART_A1_DONE: u8 = 16;
pub(super) static LIGHT_MARKERS: AtomicU8 = AtomicU8::new(u8::MAX);
pub(super) const WAITER_B: usize = 0;
pub(super) const WAITER_C: usize = 1;
pub(super) struct LightSync {
    pub(super) epoch: u64,
    pub(super) a1_claimed: bool,
    // One worker per role. A zero mask means it has no outstanding wait.
    pub(super) waiting: [u8; 2],
}
pub(super) static LIGHT_SYNC: Mutex<LightSync> = Mutex::new(LightSync { epoch: 0, a1_claimed: false, waiting: [0; 2] });
pub(super) static LIGHT_WAKE: [Condvar; 2] = [const { Condvar::new() }; 2];

pub(super) static ORIG_FREE_PHASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static TITLE_TLS_INDEX: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_MARKER_TARGET: AtomicUsize = AtomicUsize::new(0);
/// The lighting viewport setter `0x5003ee0` (`larp_light_vp` tail-jumps there).
#[unsafe(no_mangle)]
pub(super) static LIGHT_SET_VP_TARGET: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_5120_TARGET: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_63B4_TARGET: AtomicUsize = AtomicUsize::new(0);
// Where each jumped-to split stub resumes the title after it has made the
// call it stands in for (the patched call site + 5).
#[unsafe(no_mangle)]
pub(super) static LIGHT_3F_RESUME: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_5120_RESUME: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_49_RESUME: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static LIGHT_63B4_RESUME: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static P11_58_RESUME: AtomicUsize = AtomicUsize::new(0);
#[unsafe(no_mangle)]
pub(super) static P11_6D_RESUME: AtomicUsize = AtomicUsize::new(0);

// Lightweight optional profiler counters (`LARP_LIGHTING_PROF=1`)
pub(super) static LIGHT_PROF_FRAMES: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_A_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_A2_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_B_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_C_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_B_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_C_WAIT_US: AtomicU64 = AtomicU64::new(0);
// Part B's reflection passes (`light_at_62eb`): the frames, its waits before
// them, and how often it ran the setter of `REFLECTION_BLOCK` itself.
pub(super) static LIGHT_PROF_REFLECTION_FRAMES: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_REFLECTION_WAIT_US: AtomicU64 = AtomicU64::new(0);
pub(super) static LIGHT_PROF_REFLECTION_SETTERS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// 0 = normal/unsplit, 1 = Part A / A1, 2 = Part B, 3 = Part C, 4 = Part A2 (4-way)
    pub(super) static TLS_LIGHT_ROLE: Cell<u8> = const { Cell::new(0) };
    pub(super) static TLS_LIGHT_EPOCH: Cell<u64> = const { Cell::new(0) };
    /// Tier (2, 3 or 4 ways) of the split set this worker's part belongs to,
    /// fixed when the part starts so it never depends on frame-global flags.
    pub(super) static TLS_LIGHT_TIER: Cell<u8> = const { Cell::new(0) };
    /// 0 = normal/unsplit, 1 = P11 Part A (0x58..0x6c), 2 = P11 Part B (0x6d..0x6f)
    pub(super) static TLS_P11_ROLE: Cell<u8> = const { Cell::new(0) };
}

#[inline]
pub(super) fn lighting_split_installed() -> bool {
    SPLIT_INSTALLED.load(Ordering::Acquire)
}

#[inline]
pub(super) fn p11_split_installed() -> bool {
    P11_SPLIT_INSTALLED.load(Ordering::Acquire)
}

#[inline]
pub(super) fn light_prof_now_us() -> u64 {
    static T0: OnceLock<std::time::Instant> = OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

#[inline]
pub(super) unsafe fn read_tls_base() -> usize {
    let idx = TITLE_TLS_INDEX.load(Ordering::Relaxed);
    let table: *const usize;
    unsafe {
        std::arch::asm!("mov {}, gs:[0x58]", out(reg) table, options(nostack, readonly, preserves_flags));
        *table.add(idx)
    }
}

pub(super) fn light_sync_reset(wait_for_a1: bool) -> u64 {
    let mut g = LIGHT_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    g.epoch = g.epoch.wrapping_add(1);
    g.a1_claimed = false;
    LIGHT_MARKERS.store(if wait_for_a1 { 0 } else { PART_A1_DONE }, Ordering::Release);
    SPLIT_EPOCH.store(g.epoch, Ordering::Release);
    // Normally drained. Release stale waiters even when a new epoch
    // requires the same markers, without disturbing the new registration.
    for (need, wake) in g.waiting.iter_mut().zip(&LIGHT_WAKE) {
        if *need != 0 {
            *need = 0;
            wake.notify_all();
        }
    }
    g.epoch
}

pub(super) fn light_signal(markers: u8) {
    // Task exit repeats the last marker as a fallback for early returns.
    if LIGHT_MARKERS.load(Ordering::Acquire) & markers == markers {
        return;
    }
    let mut g = LIGHT_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    if g.epoch != TLS_LIGHT_EPOCH.with(Cell::get) {
        return;
    }
    let ready = LIGHT_MARKERS.load(Ordering::Relaxed) | markers;
    LIGHT_MARKERS.store(ready, Ordering::Release);
    for (need, wake) in g.waiting.iter_mut().zip(&LIGHT_WAKE) {
        if *need != 0 && ready & *need == *need {
            *need = 0;
            wake.notify_one();
        }
    }
}

/// A claimed four-way A1 owns the targets through its epilog. Part C
/// may time out only while nobody has started A1 in this epoch.
pub(super) fn light_claim_part_a1() {
    let mut g = LIGHT_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    if g.epoch == TLS_LIGHT_EPOCH.with(Cell::get) && LIGHT_MARKERS.load(Ordering::Relaxed) & PART_A1_DONE == 0 {
        g.a1_claimed = true;
    }
}

pub(super) fn light_signal_part_a1_done() {
    light_signal(PART_A1_DONE);
}

pub(super) fn light_signal_past_46() {
    light_signal(PAST_46);
}

pub(super) fn light_signal_past_47() {
    light_signal(PAST_46 | PAST_47);
}

pub(super) fn light_signal_part_a_done() {
    light_signal(PAST_46 | PAST_47 | PART_A_DONE);
}

pub(super) fn light_signal_part_b_done() {
    light_signal(PART_B_DONE);
}

pub(super) fn part_c_markers(mode: ThreeWaySync) -> u8 {
    match mode {
        ThreeWaySync::None => 0,
        ThreeWaySync::Past46 => PAST_46,
        ThreeWaySync::Past47 => PAST_47,
        ThreeWaySync::Full => PART_A_DONE | PART_B_DONE,
    }
}

pub(super) fn light_wait(role: usize, need: u8, timeout: Option<std::time::Duration>) {
    if LIGHT_MARKERS.load(Ordering::Acquire) & need == need {
        return;
    }
    let start = light_prof_now_us();
    let epoch = TLS_LIGHT_EPOCH.with(Cell::get);
    let mut g = LIGHT_SYNC.lock().unwrap_or_else(|e| e.into_inner());
    let waiting = |g: &mut LightSync| g.epoch == epoch && (LIGHT_MARKERS.load(Ordering::Relaxed) & need) != need;
    let mut timed_out = false;
    if waiting(&mut g) {
        g.waiting[role] = need;
        let wake = &LIGHT_WAKE[role];
        if let Some(timeout) = timeout {
            // A single deadline covers spurious wakes and every producer.
            (g, _) = wake.wait_timeout_while(g, timeout, waiting).unwrap_or_else(|e| e.into_inner());
            // Keep Tequila's deadline for missing producers, but never let
            // C lock a target while a claimed A1 is still using it. Narrow
            // the wake mask so A1's exit alone suffices after this deadline.
            if g.epoch == epoch && need & PART_A1_DONE != 0 && g.a1_claimed {
                while g.epoch == epoch && LIGHT_MARKERS.load(Ordering::Relaxed) & PART_A1_DONE == 0 {
                    g.waiting[role] = PART_A1_DONE;
                    g = wake.wait(g).unwrap_or_else(|e| e.into_inner());
                }
            }
        } else {
            g = wake.wait_while(g, waiting).unwrap_or_else(|e| e.into_inner());
        }
        if waiting(&mut g) {
            g.waiting[role] = 0;
            timed_out = true;
        }
    }
    drop(g);
    if timed_out {
        tracing::warn!(epoch, need, "lighting split: timed out waiting for Part C's producers");
    }
    let elapsed = light_prof_now_us().saturating_sub(start);
    let (blocked, total) = if role == WAITER_B {
        (&TLS_B_BLOCKED_US, &LIGHT_PROF_B_WAIT_US)
    } else {
        (&TLS_C_BLOCKED_US, &LIGHT_PROF_C_WAIT_US)
    };
    blocked.with(|wait| wait.set(wait.get().saturating_add(elapsed)));
    if lighting_prof_enabled() {
        total.fetch_add(elapsed, Ordering::Relaxed);
    }
}

pub(super) fn light_wait_past_46() {
    light_wait(WAITER_B, PAST_46, None);
}

pub(super) fn light_wait_part_c(mode: ThreeWaySync, timeout: Option<std::time::Duration>) {
    // Even sync=none only opts out of the A2/B markers. A1 owns the
    // shadow mask and has its own opt-out, sampled at split injection.
    light_wait(WAITER_C, PART_A1_DONE | part_c_markers(mode), timeout);
}

pub(super) fn part_c_mirrors_ready(mode: ThreeWaySync) -> bool {
    let need = PART_A1_DONE | PAST_46 | part_c_markers(mode);
    LIGHT_MARKERS.load(Ordering::Acquire) & need == need
        && SPLIT_EPOCH.load(Ordering::Acquire) == TLS_LIGHT_EPOCH.with(Cell::get)
}

pub(super) fn light_wait_at_4e(role: u8) {
    if role == 2 {
        light_wait(WAITER_B, PART_A_DONE, None);
    }
}

pub(super) static PART_A2_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static PART_B_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static PART_C_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static P11_B_CALLS: AtomicU64 = AtomicU64::new(0);

/// Entry point of the injected Part A2 `RagePhase` (4-way lighting): invokes
/// `0x15b4ab0` directly so Prolog runs on Part A2's worker thread and
/// `larp_light_at_3f` redirects to `0x15b5120` (after depth copy + `UnlockRT`).
#[inline(never)]
pub(super) extern "system" fn lighting_part_a2_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_A2_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x015B_4AB0` is the byte-verified lighting body entry.
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected Part B `RagePhase`: invokes `0x15b4ab0` directly
/// so Prolog runs on Part B's worker thread and `larp_light_at_3f` redirects to
/// `0x15b5c3c` (`Marker 0x49`). Distinct static counter prevents `/OPT:ICF`
/// folding with `lighting_part_c_entry`.
#[inline(never)]
pub(super) extern "system" fn lighting_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x015B_4AB0` is the byte-verified lighting body entry.
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected Part C `RagePhase`: invokes `0x15b4ab0` directly
/// so Prolog runs on Part C's worker thread and `larp_light_at_3f` redirects to
/// `0x15b63ab` (`LockRT(1)` + `Marker 0x4e..0x53`).
#[inline(never)]
pub(super) extern "system" fn lighting_part_c_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    PART_C_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x015B_4AB0` is the byte-verified lighting body entry.
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x015B_4AB0) };
    body(this_ptr, arg_u32)
}

/// Entry point of the injected `phase=11` Part B `RagePhase`: invokes `0x1258ae0`
/// directly so Prolog runs on Part B's worker thread and `larp_p11_at_58`
/// redirects to `0x12590b2` (`Marker 0x6d..0x6f` + Epilog).
#[inline(never)]
pub(super) extern "system" fn p11_part_b_entry(this_ptr: usize, arg_u32: u32) -> u64 {
    P11_B_CALLS.fetch_add(1, Ordering::Relaxed);
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x0125_8AE0` is the byte-verified P11 body entry.
    let body: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(base + 0x0125_8AE0) };
    body(this_ptr, arg_u32)
}

/// Detour of `0x4ea5b20(mgr, phase)` (returns a completed `RagePhase` to the
/// title's intrusive free list). Prevents our static injected phases from ever
/// entering the title's pool while still clearing `tls[0x10e8] = 0`.
pub(super) extern "system" fn safe_free_phase(mgr: usize, phase: usize) -> u64 {
    if phase == PART_A2_PHASE.addr()
        || phase == PART_B_PHASE.addr()
        || phase == PART_C_PHASE.addr()
        || phase == P11_B_PHASE.addr()
    {
        // SAFETY: matches byte-verified `0x4ea5b43: mov qword ptr [rax + 0x10e8], 0`.
        unsafe {
            let tls = read_tls_base();
            *((tls + 0x10E8) as *mut usize) = 0;
        }
        return 0;
    }
    // SAFETY: original trampoline stored by `larp_loader::detour`.
    let orig: extern "system" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(ORIG_FREE_PHASE.load(Ordering::Acquire)) };
    orig(mgr, phase)
}

/// Scans `run_phases(list)`'s 128-entry ring buffer and inserts Lighting split
/// phases (`PART_A2_PHASE`, `PART_B_PHASE`, `PART_C_PHASE`) immediately after
/// `phase=1` (`0x15b4aa0`, `dep_sem == 0`, parallel flag set).
/// Returns `(split_active, three_way_active, four_way_active)`.
pub(super) fn inject_lighting_split(list: usize, base: usize) -> (bool, bool, bool) {
    if list == 0 || !lighting_split_enabled() {
        return (false, false, false);
    }
    let want_3way = SPLIT_3WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_3way_enabled();
    let want_4way = want_3way && SPLIT_4WAY_INSTALLED.load(Ordering::Acquire) && lighting_split_4way_enabled();
    let add_n = if want_4way { 3usize } else if want_3way { 2usize } else { 1usize };
    // SAFETY: called on the single Render thread at entry of `run_phases(list)`
    // before `run_phases` pops from the ring buffer.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + add_n > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return (false, false, false);
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 4) as *const u32) == 0x8000_0000 {
            return (false, false, false);
        }

        let target_fn = base + 0x015B_4AA0;
        let part_a2_addr = PART_A2_PHASE.addr();
        let part_b_addr = PART_B_PHASE.addr();
        let part_c_addr = PART_C_PHASE.addr();
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == part_a2_addr || phase == part_b_addr || phase == part_c_addr {
                continue;
            }
            let dep_sem = (phase as *const usize).read();
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if dep_sem == 0 && fn_ptr == target_fn && phase_id == 1 {
                found_j = Some(j);
                break;
            }
        }
        let Some(lj) = found_j else {
            return (false, false, false);
        };

        // `#125`: snapshot A2's `dil` here on the Render thread, while the
        // title's lighting state is live and before any part runs. A null
        // lighting-state pointer drops this frame to 3-way.
        let a2_dil = if want_4way { lighting_dil_snapshot((base + 0x08FD_C570) as *const usize) } else { None };
        let want_4way = a2_dil.is_some();
        let add_n = if want_4way { 3usize } else if want_3way { 2usize } else { 1usize };

        // The previous frame's parts must have finished before the static
        // phases and the sync state are reused; otherwise this frame runs unsplit.
        let mask = LIGHT_PART_A
            | LIGHT_PART_B
            | if want_3way { LIGHT_PART_C } else { 0 }
            | if want_4way { LIGHT_PART_A2 } else { 0 };
        if !claim_split_set(&LIGHT_IN_FLIGHT, mask) {
            note_undrained("lighting", &LIGHT_UNDRAINED_SKIPS, &LIGHT_IN_FLIGHT);
            return (false, false, false);
        }

        let src_phase = entries.add((read_idx + 1 + lj) % 128).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();

        LIGHT_TIER.store(if want_4way { 4 } else if want_3way { 3 } else { 2 }, Ordering::Relaxed);
        light_sync_reset(want_4way && c_after_a1_enabled());
        // Only this exact instance becomes Part A (`lpt_exec_task`).
        LIGHT_SRC_PHASE.store(src_phase, Ordering::Release);

        if let Some(dil) = a2_dil {
            PART_A2_DIL.store(dil, Ordering::Release);
            PART_A2_PHASE.write(lighting_part_a2_entry as *const () as usize, src_this, src_arg, 1);
        }
        PART_B_PHASE.write(lighting_part_b_entry as *const () as usize, src_this, src_arg, 1);
        if want_3way {
            PART_C_PHASE.write(lighting_part_c_entry as *const () as usize, src_this, src_arg, 1);
        }

        for j in (lj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + add_n) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        if want_4way {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_a2_addr);
            entries.add((read_idx + 1 + lj + 2) % 128).write(part_b_addr);
            entries.add((read_idx + 1 + lj + 3) % 128).write(part_c_addr);
        } else {
            entries.add((read_idx + 1 + lj + 1) % 128).write(part_b_addr);
            if want_3way {
                entries.add((read_idx + 1 + lj + 2) % 128).write(part_c_addr);
            }
        }
        write_ptr.write(((write_idx + add_n) % 128) as u32);
        count_ptr.write((count + add_n) as u32);

        (true, want_3way, want_4way)
    }
}

pub(super) fn p11_sync_reset(already_ready: bool) {
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.0 = g.0.wrapping_add(1);
    g.1 = already_ready;
    P11_EPOCH.store(g.0, Ordering::Release);
    P11_READY_FAST.store(already_ready, Ordering::Release);
    // A waiter of an older epoch (none once the set has drained) must see it.
    P11_SYNC.1.notify_all();
}

pub(super) fn p11_signal_ready() {
    if P11_READY_FAST.load(Ordering::Acquire) {
        return;
    }
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    g.1 = true;
    P11_READY_FAST.store(true, Ordering::Release);
    // Only the injected Part B can wait for this epoch.
    P11_SYNC.1.notify_one();
}

pub(super) fn p11_wait_ready() {
    if P11_READY_FAST.load(Ordering::Acquire) {
        return;
    }
    let my_epoch = P11_EPOCH.load(Ordering::Acquire);
    let mut g = P11_SYNC.0.lock().unwrap_or_else(|e| e.into_inner());
    while g.0 == my_epoch && !g.1 {
        g = P11_SYNC.1.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Scans `run_phases(list)`'s 128-entry ring buffer and inserts `P11_B_PHASE`
/// immediately after `phase=11` (`0x1258ad0`, parallel flag set) so RAGE 9
/// submits `P11-A` (`0x58..0x6c`) and `P11-B` (`0x6d..0x6f`) as adjacent GPU
/// command lists with native `rage_tex_track` barriers. When `phase=11` has a
/// non-null `dep_sem`, `P11-A` keeps it and signals `P11_READY` immediately
/// upon passing the semaphore wait (`lpt_exec_task` entry), while `P11-B`
/// waits on `P11_READY` if `dep_sem` wasn't already signaled.
pub(super) fn inject_p11_split(list: usize, base: usize, enabled: bool) -> bool {
    if list == 0 || !enabled {
        return false;
    }
    // SAFETY: called on the single Render thread at entry of `run_phases(list)`.
    unsafe {
        let entries = (list + 0x50) as *mut usize;
        let write_ptr = (list + 0x450) as *mut u32;
        let read_idx = *((list + 0x454) as *const u32) as usize;
        let count_ptr = (list + 0x458) as *mut u32;
        let write_idx = write_ptr.read() as usize;
        let count = count_ptr.read() as usize;

        if count < 4 || count + 1 > 121 || (read_idx + count) % 128 != write_idx % 128 {
            return false;
        }
        let flags = *((list + 0x530) as *const usize);
        if flags == 0 || *((flags + 0x0B * 4) as *const u32) == 0x8000_0000 {
            return false;
        }

        let target_fn = base + 0x0125_8AD0;
        let p11_b_addr = P11_B_PHASE.addr();
        let mut found_j: Option<usize> = None;
        for j in 0..count {
            let slot = (read_idx + 1 + j) % 128;
            let phase = entries.add(slot).read();
            if phase == 0 || phase == p11_b_addr {
                continue;
            }
            let fn_ptr = ((phase + 0x08) as *const usize).read();
            let phase_id = ((phase + 0x1C) as *const u32).read();
            if fn_ptr == target_fn && phase_id == 0x0B {
                found_j = Some(j);
                break;
            }
        }
        let Some(pj) = found_j else {
            return false;
        };

        // The previous frame's P11 parts must have finished before
        // `P11_B_PHASE` and `P11_SYNC` are reused; otherwise run unsplit.
        if !claim_split_set(&P11_IN_FLIGHT, P11_PART_A | P11_PART_B) {
            note_undrained("phase=11", &P11_UNDRAINED_SKIPS, &P11_IN_FLIGHT);
            return false;
        }

        let src_phase = entries.add((read_idx + 1 + pj) % 128).read();
        let src_dep_sem = (src_phase as *const usize).read();
        let src_this = ((src_phase + 0x10) as *const usize).read();
        let src_arg = ((src_phase + 0x18) as *const u32).read();
        let already_ready = if src_dep_sem == 0 {
            true
        } else {
            (*(src_dep_sem as *const AtomicI32)).load(Ordering::Acquire) < 0
        };

        p11_sync_reset(already_ready);
        // Only this exact instance becomes P11 Part A (`lpt_exec_task`).
        P11_SRC_PHASE.store(src_phase, Ordering::Release);
        P11_B_PHASE.write(p11_part_b_entry as *const () as usize, src_this, src_arg, 0x0B);

        for j in (pj + 1..count).rev() {
            let from = (read_idx + 1 + j) % 128;
            let to = (read_idx + 1 + j + 1) % 128;
            entries.add(to).write(entries.add(from).read());
        }
        entries.add((read_idx + 1 + pj + 1) % 128).write(p11_b_addr);
        write_ptr.write(((write_idx + 1) % 128) as u32);
        count_ptr.write((count + 1) as u32);
        true
    }
}

/// Binds a static global CBV (`base + cbv_rva`) into `gctx + 0x5540` under the
/// engine's global var ID at `base + id_rva`, matching `0x3574440` / `0x1d9c50`.
#[inline]
pub(super) unsafe fn bind_static_cbv(base: usize, gctx: usize, id_rva: usize, cbv_rva: usize) {
    // `gctx + 0x5540` holds 8-byte CBV pointers up to `gctx + 0x70C0` (`0x1B80 / 8 = 880` slots).
    const MAX_GLOBAL_CBV_SLOTS: usize = (0x70C0 - 0x5540) / 8;
    unsafe {
        let id = *((base + id_rva) as *const u16) as u32;
        let slot = (id >> 2) as usize;
        if id == 0 || slot >= MAX_GLOBAL_CBV_SLOTS {
            return;
        }
        let cbv = (base + cbv_rva) as u64;
        let cell = (gctx + 0x5540 + slot * 8) as *mut u64;
        if cell.read() != cbv {
            cell.write(cbv);
            let dirty = (gctx + 0x20) as *mut u64;
            dirty.write(dirty.read() | (0x1000u64 << (id & 3)));
            let notify: extern "system" fn(usize, u32, u32) = std::mem::transmute(base + 0x04DA_8E20);
            notify(gctx, id, 0);
            *((gctx + 0x70C0 + slot * 2) as *mut u16) = 0;
        }
    }
}

// Adapted from VODKA v0.8.0, GPL-3.0-or-later (#3051).
// Unlike Phase 11, lighting uses one mutable grcViewport at this + 0x780.
// Matrix updates (0x4e3d5c0) and jitter changes (0x4fa0510) can overlap
// another part's upload (0x4fa2d00), even with a Full wait at 0x15b63b4.
pub(super) const LIGHT_VIEWPORT_SIZE: usize = 0x730;
#[repr(align(64))]
pub(super) struct LightViewport(pub(super) UnsafeCell<[u8; LIGHT_VIEWPORT_SIZE]>);

// SAFETY: one worker per role, with the same lifetime as the static phases.
// LIGHT_IN_FLIGHT prevents reuse until all parts have exited the title.
unsafe impl Sync for LightViewport {}
pub(super) static LIGHT_VIEWPORTS: [LightViewport; 4] = [const { LightViewport(UnsafeCell::new([0; LIGHT_VIEWPORT_SIZE])) }; 4];

/// Called by `larp_light_vp` (`0x15b4b3a: call 0x5003ee0`, the lighting
/// viewport setter). A split part (`role` 1..=4) gets its own aligned copy of
/// the phase's viewport; an unsplit frame (`role == 0`) passes through.
pub(super) extern "C" fn on_light_vp(original: usize) -> usize {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if original == 0 || !(1..=4).contains(&role) {
        return 0;
    }
    let dst = LIGHT_VIEWPORTS[usize::from(role - 1)].0.get().cast::<u8>();
    // SAFETY: every split part redirects before installing the viewport.
    // The source stays read-only and the role owns its aligned copy.
    unsafe { std::ptr::copy_nonoverlapping(original as *const u8, dst, LIGHT_VIEWPORT_SIZE) };
    dst as usize
}

/// Part A2's `dil` predicate, published by the Render thread per injected
/// 4-way set (see `lighting_dil_snapshot`).
pub(super) static PART_A2_DIL: AtomicBool = AtomicBool::new(false);

/// Evaluates retail `1.0.2.1` (`0x15b4dd8..0x15b4e09`) Part A2 boolean
/// `dil = (*(u64*)(p + 0x248) != 0) && (*(u32*)(p + 0x8) != 0)` from the
/// lighting-state pointer cell at `base + 0x08FD_C570`. Returns `None` when the
/// pointer is null (lighting state not live), in which case 4-way must not be
/// injected and the frame falls back to 3-way.
///
/// Taken on the Render thread before the 4-way fan-out (`#125`): A2 can run
/// before A1 and concurrently with the title mutating this object, so it must
/// not read it from the worker. Ported from larp-more-better
/// (GPL-3.0-or-later) `lighting_dil_snapshot`.
#[inline]
pub(super) unsafe fn lighting_dil_snapshot(ptr_slot: *const usize) -> Option<bool> {
    // SAFETY: caller guarantees `ptr_slot` points to the readable `0x08fd_c570`
    // pointer cell (or a test fixture with the same layout); the title
    // initializes the object before it queues lighting and tears it down after
    // the render phases drain. These are aligned retail fields.
    unsafe {
        let p = ptr_slot.read_volatile();
        if p == 0 {
            return None;
        }
        let shadow_state = ((p + 0x248) as *const u64).read_volatile();
        let lights = ((p + 0x008) as *const u32).read_volatile();
        Some(shadow_state != 0 && lights != 0)
    }
}

/// Matches retail `0x4addf0` (`EndRenderTargets`): clears `gctx + 0x1237c`
/// from 1 to 0 when active so P11 Part A does not leak an open render-target
/// state flag on its worker context when jumping to epilog at Marker `0x6d`.
#[inline]
pub(super) unsafe fn clear_p11_rt_active_flag(gctx: usize) {
    if gctx == 0 {
        return;
    }
    // SAFETY: caller passes a live worker `gctx` (or test buffer >= `0x1237d`).
    unsafe {
        let flag = (gctx + 0x1237C) as *mut u8;
        if flag.read() == 1 {
            flag.write(0);
        }
    }
}

/// Called by `larp_light_at_3f` (`0x15b4b71`). For Part A2 (`role == 4`),
/// Part B (`role == 2`), or Part C (`role == 3`), binds the pure per-thread
/// `gctx` deferred lighting globals (zero draws), writes the exact `rdi`
/// value the target block expects to `out_rdi`, and returns the target jump address.
pub(super) extern "C" fn on_light_at_3f(this_ptr: usize, out_rdi: *mut usize) -> usize {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role != 2 && role != 3 && role != 4 {
        return 0;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: called on Part A2/B/C's subrender worker after Prolog initialized TLS
    // and `gctx`; these helpers are verified pure per-thread `gctx` bindings
    // with zero draws and zero shared global writes.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        // Depth copy (`0x11018c0`) is executed by Part A1 on GPU before Part A2/B/C submits.
        *((tls + 0x973) as *mut u8) = 1;
        *((tls + 0x974) as *mut u32) = 0;
        if role != 4 {
            // Stochastic RT Reflections per-thread TLS state set by Part A2 (`0x15b5723` ->
            // `0x358f5a0(0)` and `0x15b5728` -> `0x3598ef0`) and read by Part B & C.
            *((tls + 0x9A0) as *mut u32) = 0;
            *((tls + 0x9A4) as *mut u8) = 1;
            *((tls + 0x9A5) as *mut u8) = 0;
        }

        let bind_gbuffers: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        if role != 4 {
            let bind_depth_srv: extern "system" fn() = std::mem::transmute(base + 0x050C_CB70);
            let bind_cbv_1: extern "system" fn() = std::mem::transmute(base + 0x001D_9C50);
            let bind_cbv_2: extern "system" fn() = std::mem::transmute(base + 0x001D_9CF0);
            let bind_gi_cbv: extern "system" fn() = std::mem::transmute(base + 0x0357_4440);
            bind_depth_srv();
            bind_cbv_1();
            bind_cbv_2();
            bind_gi_cbv();
        }
        // Part A2 (`0x15b5120..0x15b59ea`) tests `dil` computed in Part A1
        // (`0x15b4dd8..0x15b4e09`) three times before `0x15b59ed: mov rdi, rbx`.
        // Part B and Part C sit after `0x15b59ed` and expect `rdi == rbx` (`this_ptr`).
        // A2's value is the Render thread's pre-fan-out snapshot (`#125`).
        let target_rdi = if role == 4 {
            usize::from(PART_A2_DIL.load(Ordering::Acquire))
        } else {
            this_ptr
        };
        out_rdi.write(target_rdi);
    }
    match role {
        4 => base + 0x015B_5120,
        3 => base + 0x015B_63AB,
        _ => base + 0x015B_5C3C,
    }
}

/// Called by `larp_light_at_5120` (`0x15b5120: call 0x50ccb70`, right after
/// depth copy + `UnlockRT(0x4fa7ab0)`, at exact RT-depth=0, crossing=0).
/// In 4-way split mode, Part A1 (`role == 1`) jumps directly to Epilog.
pub(super) extern "C" fn on_light_at_5120() -> usize {
    if TLS_LIGHT_TIER.with(Cell::get) != 4 {
        return 0;
    }
    if TLS_LIGHT_ROLE.with(Cell::get) == 1 {
        // The exec wrapper releases C after the epilog has returned.
        return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
    }
    0
}

/// Called by `larp_light_at_49` (`0x15b5c66`). For Part A (`role == 1` in 2/3-way)
/// or Part A2 (`role == 4` in 4-way), signals `PART_A_DONE` and returns Epilog.
pub(super) extern "C" fn on_light_at_49() -> usize {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role != 1 && role != 4 {
        return 0;
    }
    light_signal_part_a_done();
    LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84
}

/// Called by `larp_p11_at_58` (`0x1258b62: call 0x369a50`, Marker `0x58`).
/// For P11 Part B (`role == 2`), binds the per-worker viewport (`0x5003ee0`)
/// and depth/color global (`0x50cc3c0(0)`), then jumps to `0x12590b2` (`0x6d`).
pub(super) extern "C" fn on_p11_at_58(this_ptr: usize) -> usize {
    if TLS_P11_ROLE.with(Cell::get) != 2 {
        return 0;
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: called on P11 Part B's worker after Prolog set `r15 = tls+0x12a8`,
    // `rsi = gctx`, `rdi = this_ptr`. Replays the exact per-worker viewport and
    // global binding active at `0x12590b2`.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        let worker_idx = *((tls + 0x1294) as *const u8) as usize;
        let vp_ptr = this_ptr + 0x7C0 + worker_idx * 0x730;
        let set_vp: extern "system" fn(usize) = std::mem::transmute(base + 0x0500_3EE0);
        let bind_g0: extern "system" fn(u32) = std::mem::transmute(base + 0x050C_C3C0);
        let bind_gbuffers: extern "system" fn(usize) = std::mem::transmute(base + 0x050D_0D10);
        let bind_depth_srv: extern "system" fn() = std::mem::transmute(base + 0x050C_CB70);
        let bind_cbv_1: extern "system" fn() = std::mem::transmute(base + 0x001D_9C50);
        let bind_cbv_2: extern "system" fn() = std::mem::transmute(base + 0x001D_9CF0);
        let bind_gi_cbv: extern "system" fn() = std::mem::transmute(base + 0x0357_4440);
        if gctx != 0 {
            bind_gbuffers(gctx);
            bind_static_cbv(base, gctx, 0x0876_A790, 0x0876_A750);
            bind_static_cbv(base, gctx, 0x0876_F2E0, 0x0876_F2A0);
        }
        set_vp(vp_ptr);
        bind_g0(0);
        bind_depth_srv();
        bind_cbv_1();
        bind_cbv_2();
        bind_gi_cbv();
        if gctx != 0 {
            let scene_uav: extern "system" fn() -> usize = std::mem::transmute(base + 0x0542_5710);
            let track: TrackScene = std::mem::transmute(base + 0x04DB_CE00);
            let limit = *((base + 0x0A94_3AB8) as *const u16);
            p11_track_scene_uav(gctx, scene_uav(), limit, track);
        }
    }
    base + 0x0125_90B2
}

pub(super) type TrackScene = extern "system" fn(usize, u8, usize, *const u8, u16);

/// The sky dispatch at 0x1185f13 writes scene colour without tracking it.
/// Its preceding UAV request (0x93d998) ends up on A's list. Repeat the
/// title's request at 0x1259248 on B so the list fixup cannot move the
/// later UAV-to-RT transition ahead of the sky. Adapted from VODKA v0.8.0,
/// GPL-3.0-or-later (Phase 11 Part B).
///
/// # Safety
/// B's list is open, gctx is its context, and view is null or the live
/// scene UAV. The byte-checked tracker consumes the range during this call.
pub(super) unsafe fn p11_track_scene_uav(gctx: usize, view: usize, limit: u16, track: TrackScene) {
    if view == 0 {
        return;
    }
    // SAFETY: the view, texture and context layouts are checked at
    // 0x1259248..0x1259295 before the Phase 11 hooks can be installed.
    unsafe {
        let tex = *((view + 8) as *const usize);
        if tex == 0 || (*((tex + 0x12) as *const u16)).wrapping_sub(1) >= limit {
            return;
        }
        let mut range = 0u64;
        let bytes = (&raw mut range).cast::<u8>();
        std::ptr::copy_nonoverlapping((view + 0x12) as *const u8, bytes, 6);
        *((gctx + 0x121A4) as *mut u8) = 1;
        track(gctx, 1, tex, bytes, 0x105);
    }
}

/// Called by `larp_p11_at_6d` (`0x12590ba: call 0x369a50`, Marker `0x6d`).
/// For P11 Part A (`role == 1`), closes the render-target active flag set at
/// `0x1258f70` (`EndRenderTargets`, `0x4addf0`), then resumes at the
/// `0x200f610` call before the epilog ([`P11_CLEANUP`]): it flushes the
/// worker batch and clears the viewport and TLS state (`0x12b8`, `0x972`)
/// even when B runs on another worker. Adapted from VODKA v0.8.0,
/// GPL-3.0-or-later.
pub(super) extern "C" fn on_p11_at_6d() -> usize {
    if TLS_P11_ROLE.with(Cell::get) == 1 {
        // SAFETY: P11 Part A runs on a subrender worker with live TLS and `gctx`.
        unsafe {
            let tls = read_tls_base();
            let gctx = *((tls + 0x12A8) as *const usize);
            clear_p11_rt_active_flag(gctx);
        }
        return LPT_BASE.load(Ordering::Relaxed) + P11_CLEANUP;
    }
    0
}

/// Called by `larp_light_at_63b4` (`0x15b63b4: call 0x52d22e0`, right before
/// `LockRT(1)` + `Marker 0x4e..0x53`, at exact RT-depth=0).
/// - In 3/4-way split mode, Part B (`role == 2`) signals `PART_B_DONE` and jumps
///   directly to Epilog (`0x15b6d84`).
/// - Part C (`role == 3`) waits for A1 in four-way and the configured sync point before calling
///   `0x52d22e0` (`LockRT(1)`) and executing `0x4e..0x53`.
pub(super) extern "C" fn on_light_at_63b4() -> usize {
    let tier = TLS_LIGHT_TIER.with(Cell::get);
    if tier < 3 {
        return 0;
    }
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role == 2 {
        light_signal_part_b_done();
        return LPT_BASE.load(Ordering::Relaxed) + 0x015B_6D84;
    }
    if role == 3 {
        let mode = lighting_3way_sync();
        light_wait_part_c(mode, (tier == 4).then_some(std::time::Duration::from_secs(1)));
        // A/A2 owns the mirror globals until the handoff. A timeout or
        // stale waiter must not read them while setup is still in progress.
        if part_c_mirrors_ready(mode) {
            let base = LPT_BASE.load(Ordering::Relaxed);
            let exact = mirror_weights_for_worker();
            // SAFETY: Part C's prolog installed this worker's TLS and gctx.
            unsafe {
                let gctx = *((read_tls_base() + 0x12A8) as *const usize);
                if gctx != 0 {
                    if let Some(weights) = exact {
                        bind_mirror_weights(weights);
                    }
                    rebind_deferred_mirror_cbvs(base, gctx, exact.map(|w| w.id));
                }
            }
        }
    }
    0
}

/// Replaces `0x15b58ae: call 0x369a50` (`Marker 0x47`). Part A / A2 signals `PAST_46`.
pub(super) extern "system" fn light_at_47(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role == 1 || role == 4 {
        light_signal_past_46();
    }
    // SAFETY: `LIGHT_MARKER_TARGET` points to `base + 0x0036_9A50`.
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

/// Replaces `0x15b5c14: call 0x369a50` (`Marker 0x48`). Part A / A2 signals `PAST_47`.
pub(super) extern "system" fn light_at_48(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role == 1 || role == 4 {
        light_signal_past_47();
    }
    // SAFETY: `LIGHT_MARKER_TARGET` points to `base + 0x0036_9A50`.
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

// Adapted from VODKA v0.8.0, GPL-3.0-or-later (#3543).
// The mirror setup at 0x15b5532 uploads the temporal filter weights to
// A's (four-way: A2's) context. The resolve at 0x15b621b runs on B.
// Carry just the constants across the existing past-46 handoff. The upload
// allocation and descriptor belong to their worker and cannot be shared.
pub(super) const MIRROR_BYTES: usize = 48;
pub(super) type UploadConstants = extern "system" fn(usize, u32, *const u8, usize) -> usize;
pub(super) type NotifyConstants = extern "system" fn(usize, u32, usize);

#[derive(Clone, Copy)]
pub(super) struct MirrorWeights {
    pub(super) epoch: u64,
    pub(super) id: u32,
    pub(super) bytes: [u8; MIRROR_BYTES],
}

pub(super) static MIRROR_WEIGHTS: Mutex<Option<MirrorWeights>> = Mutex::new(None);

impl MirrorWeights {
    pub(super) fn capture(role: u8, epoch: u64, id: u32, data: &[u8]) -> Option<Self> {
        // Same global CBV array as bind_static_cbv. Only A/A2 run this setup.
        if !matches!(role, 1 | 4) || id == 0 || (id >> 2) >= (0x70C0 - 0x5540) / 8 {
            return None;
        }
        Some(Self { epoch, id, bytes: data.try_into().ok()? })
    }

    pub(super) fn for_epoch(snapshot: Option<Self>, epoch: u64) -> Option<Self> {
        snapshot.filter(|w| w.epoch == epoch)
    }

    /// SAFETY: gctx is the consuming worker's active context. The two functions must implement
    /// the title's upload and notification ABI checked at 0x25e851b..0x25e854a.
    pub(super) unsafe fn bind(&self, gctx: usize, upload: UploadConstants, notify: NotifyConstants) {
        let slot = (self.id >> 2) as usize;
        let data = upload(gctx, self.id, self.bytes.as_ptr(), MIRROR_BYTES);
        notify(gctx, self.id, data);
        // SAFETY: same global id and context layout as the original upload.
        unsafe { ((gctx + 0x70C0 + slot * 2) as *mut u16).write(0) };
    }
}

pub(super) fn record_mirror_weights(role: u8, id: u32, data: &[u8]) {
    if let Some(weights) = MirrorWeights::capture(role, TLS_LIGHT_EPOCH.with(Cell::get), id, data) {
        *MIRROR_WEIGHTS.lock().unwrap_or_else(|e| e.into_inner()) = Some(weights);
    }
}

/// Replaces `0x25e852e: call 0x4e3d460` (the mirror weights upload): a
/// split part A / A2 keeps an exact copy of the 48 bytes for B and C.
pub(super) extern "system" fn light_mirror_weights(ctx: usize, id: u32, src: *const u8, len: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: the original call and its stack source are checked before installation.
    let upload: UploadConstants = unsafe { std::mem::transmute(base + MIRROR_UPLOAD.rva) };
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role != 0 && len == MIRROR_BYTES && !src.is_null() {
        // SAFETY: the checked caller initializes the entire block at rsp + 0x20.
        let data = unsafe { std::slice::from_raw_parts(src, len) };
        record_mirror_weights(role, id, data);
    }
    upload(ctx, id, src, len)
}

/// B and C may arrive in either order. Each uploads the same snapshot
/// into its own context after its producer wait.
pub(super) fn mirror_weights_for_worker() -> Option<MirrorWeights> {
    match TLS_LIGHT_ROLE.with(Cell::get) {
        2 => light_wait_past_46(),
        3 => {} // on_light_at_63b4 already waited for Part C's producers.
        _ => return None,
    }
    let epoch = TLS_LIGHT_EPOCH.with(Cell::get);
    MirrorWeights::for_epoch(*MIRROR_WEIGHTS.lock().unwrap_or_else(|e| e.into_inner()), epoch)
}

pub(super) fn bind_mirror_weights(weights: MirrorWeights) {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: called on B or C's worker with live TLS after the producer wait.
    unsafe {
        let gctx = *((read_tls_base() + 0x12A8) as *const usize);
        if gctx != 0 {
            let upload: UploadConstants = std::mem::transmute(base + MIRROR_UPLOAD.rva);
            let notify: NotifyConstants = std::mem::transmute(base + MIRROR_NOTIFY.rva);
            weights.bind(gctx, upload, notify);
        }
    }
}

/// Replaces `0x15b6207: call 0x3298510` (`49b`). Part B waits for `PAST_46`
/// before `0x25eed00` could touch ping-pong history `0x076b9000`, and binds
/// the exact mirror filter weights A / A2 uploaded to its own context
/// (`#3543`). After `49b`, Part B rebinds the deferred mirror UAV + CBVs on
/// its own `gctx` (`#22`): `49b` leaves them bound only where Part A recorded
/// them. A CBV the exact copy already bound is not recomputed.
pub(super) extern "system" fn light_at_49b(a: usize, b: usize, c: usize, d: usize) -> u64 {
    let part_b = TLS_LIGHT_ROLE.with(Cell::get) == 2;
    let exact = mirror_weights_for_worker();
    if let Some(weights) = exact {
        bind_mirror_weights(weights);
    }
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x0329_8510` is the byte-verified `49b` target.
    let f: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(base + 0x0329_8510) };
    let result = f(a, b, c, d);
    if part_b {
        // SAFETY: Part B's subrender worker with live TLS and `gctx`.
        unsafe { rebind_deferred_mirror_state(base, exact.map(|w| w.id)) };
    }
    result
}

/// The global block of the reflection passes (bound through `0x52d22b0`).
pub(crate) const REFLECTION_BLOCK: usize = 0x2F;

/// `LARP_LIGHTING_REFLECTION_SYNC` (default on; `0`/`off`/`false`/`no`: Part B
/// lights the reflection rays without waiting for Part A / A2).
pub(super) fn reflection_sync_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on(std::env::var("LARP_LIGHTING_REFLECTION_SYNC").ok().as_deref()))
}

/// This thread's bind of [`REFLECTION_BLOCK`] runs the block's setter: counted
/// for Part B, where it must not happen (`light_at_62eb`).
pub(crate) fn note_reflection_setter() {
    if TLS_LIGHT_ROLE.with(Cell::get) == 2 && lighting_prof_enabled() {
        LIGHT_PROF_REFLECTION_SETTERS.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn light_wait_at_62eb(sync: bool) {
    if sync && TLS_LIGHT_ROLE.with(Cell::get) == 2 {
        light_wait_past_46();
    }
}

// Adapted from VODKA v0.9.0 (7de8424a4), GPL-3.0-or-later.
/// Replaces `0x15b62eb: call 0x359a320`, which lights the reflection rays (no
/// arguments, its result is not used). Part B waits for `PAST_46` first.
///
/// A frame's first bind of a global block runs the block's setter on the
/// binding thread's context, and the one of `0x2F` binds the scene's G-buffer
/// and depth there (`0x41cbc6`, `0x41cbd0`). Unsplit, that bind is Part A's
/// (`0x358f643`, from `0x15b5723`). Part B binds the block halfway through
/// this pass (`0x359519c`). Where it came first, the rest of the pass ran with
/// the views the setter had left: a reflected sky about three times too bright
/// for a frame (VODKA #5123), seen as flickering windows and glass at night.
/// The wait at `49b` does not cover it, because `0x15b61f4` jumps past that
/// call when no mirror is on the screen.
pub(super) extern "system" fn light_at_62eb() -> u64 {
    let blocked = TLS_B_BLOCKED_US.with(Cell::get);
    light_wait_at_62eb(reflection_sync_enabled());
    let waited = TLS_B_BLOCKED_US.with(Cell::get).saturating_sub(blocked);
    // SAFETY: `base + 0x0359_A320` is the byte-verified target of this call.
    let f: extern "system" fn() -> u64 = unsafe { std::mem::transmute(LPT_BASE.load(Ordering::Relaxed) + 0x0359_A320) };
    let result = f();
    if TLS_LIGHT_ROLE.with(Cell::get) == 2 && lighting_prof_enabled() {
        LIGHT_PROF_REFLECTION_WAIT_US.fetch_add(waited, Ordering::Relaxed);
        if (LIGHT_PROF_REFLECTION_FRAMES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(120) {
            let wait_ms = LIGHT_PROF_REFLECTION_WAIT_US.swap(0, Ordering::Relaxed) as f64 / 120_000.0;
            let setters = LIGHT_PROF_REFLECTION_SETTERS.swap(0, Ordering::Relaxed);
            tracing::info!("LIGHTING_REFLECTION_PROF (120fr): partB wait={wait_ms:.3}ms, ran the block's setter {setters} times (0 is right)");
        }
    }
    result
}

/// 16-byte aligned constant-buffer payload, as the title's CBV upload expects.
#[repr(C, align(16))]
pub(super) struct DeferredMirrorConstants<T>(pub(super) T);

/// Mirror flags CBV (`id = *(u16*)(base + 0x0765_8A00)`): one `u32` padded to a float4.
pub(super) fn deferred_mirror_flags(value: u32) -> DeferredMirrorConstants<[u32; 4]> {
    DeferredMirrorConstants([value, 0, 0, 0])
}

/// Mirror blend CBV (`id = *(u16*)(base + 0x0765_8A02)`): five weights, then
/// the two temporal decay terms `exp(-dt / tau)` and `exp(dt / (tau * -0.5))`.
/// `get_tau` is called twice, as retail does.
pub(super) fn deferred_mirror_blend(
    [s0, s1, s2, s3, s6]: [f32; 5],
    dt: f32,
    mut get_tau: impl FnMut() -> f32,
    expf: impl Fn(f32) -> f32,
) -> DeferredMirrorConstants<[f32; 12]> {
    let s4 = expf(-dt / get_tau());
    let s5 = expf(dt / (get_tau() * -0.5));
    DeferredMirrorConstants([s0, s1, s2, s3, s6, 0.0, 0.0, 0.0, s4, s5, 0.0, 0.0])
}

/// Rebinds the deferred mirror UAV (`0x0202_E7D0(gctx, 0)`) and both mirror
/// CBVs onto the calling worker's `gctx` (Part B). Ported from
/// larp-more-better (GPL-3.0-or-later) `rebind_deferred_mirror_state`.
/// `exact` is a CBV id Part B already bound from A's exact bytes.
pub(super) unsafe fn rebind_deferred_mirror_state(base: usize, exact: Option<u32>) {
    // SAFETY: called on a subrender worker with live TLS; the UAV binder is a
    // pure per-`gctx` binding at a byte-verified address.
    unsafe {
        let tls = read_tls_base();
        let gctx = *((tls + 0x12A8) as *const usize);
        if gctx == 0 {
            return;
        }
        let bind_uav: extern "system" fn(usize, u8) = std::mem::transmute(base + 0x0202_E7D0);
        bind_uav(gctx, 0);
        rebind_deferred_mirror_cbvs(base, gctx, exact);
    }
}

/// Uploads + binds the deferred mirror flags (`0x0765_8A00` / `0x0765_8974`)
/// and blend (`0x0765_8A02`) CBVs on `gctx`. Ported from larp-more-better
/// (GPL-3.0-or-later) `rebind_deferred_mirror_cbvs`. Skips the CBV `exact`
/// names (already bound from Part A's exact bytes, `#3543`).
pub(super) unsafe fn rebind_deferred_mirror_cbvs(base: usize, gctx: usize, exact: Option<u32>) {
    // SAFETY: byte-verified retail CBV upload/notify helpers and globals; all
    // writes go to the caller's own `gctx`.
    unsafe {
        let upload_cbv: UploadConstants = std::mem::transmute(base + MIRROR_UPLOAD.rva);
        let notify_cbv: NotifyConstants = std::mem::transmute(base + MIRROR_NOTIFY.rva);
        let bind_cbv = |id: u16, data: *const u8, len: usize| {
            let dst = upload_cbv(gctx, u32::from(id), data, len);
            notify_cbv(gctx, u32::from(id), dst);
            *((gctx + 0x70C0 + usize::from(id >> 2) * 2) as *mut u16) = 0;
        };

        let id0 = *((base + 0x0765_8A00) as *const u16);
        if id0 != 0 && exact != Some(u32::from(id0)) {
            let flags = deferred_mirror_flags(*((base + 0x0765_8974) as *const u32));
            bind_cbv(id0, flags.0.as_ptr().cast(), size_of_val(&flags));
        }

        let id2 = *((base + 0x0765_8A02) as *const u16);
        if id2 != 0 && exact != Some(u32::from(id2)) {
            let get_weights: extern "system" fn() -> *const f32 = std::mem::transmute(base + 0x025E_85C0);
            let get_tau: extern "system" fn() -> f32 = std::mem::transmute(base + 0x025E_6980);
            let title_expf: extern "system" fn(f32) -> f32 = std::mem::transmute(base + 0x05F4_0780);
            let weights = get_weights().cast::<[f32; 5]>();
            let dt = *((base + 0x0A94_3794) as *const f32);
            let blend = deferred_mirror_blend(*weights, dt, || get_tau(), |x| title_expf(x));
            bind_cbv(id2, blend.0.as_ptr().cast(), size_of_val(&blend));
        }
    }
}

/// Replaces `0x15b644a: call 0x369a50` (`Marker 0x4e`). In 2-way mode, Part B
/// waits for `PART_A_DONE`; in 3/4-way mode, Part C syncs at `0x15b63b4` via
/// `LARP_LIGHTING_3WAY_SYNC` (default `past46`).
pub(super) extern "system" fn light_at_4e(ctx: usize, marker_id: u32) -> u64 {
    let role = TLS_LIGHT_ROLE.with(Cell::get);
    if role == 2 || role == 3 {
        light_wait_at_4e(role);
    }
    // SAFETY: `LIGHT_MARKER_TARGET` points to `base + 0x0036_9A50`.
    let f: extern "system" fn(usize, u32) -> u64 = unsafe { std::mem::transmute(LIGHT_MARKER_TARGET.load(Ordering::Relaxed)) };
    f(ctx, marker_id)
}

unsafe extern "C" {
    pub(super) fn larp_light_vp();
    pub(super) fn larp_light_at_3f();
    pub(super) fn larp_light_at_5120();
    pub(super) fn larp_light_at_49();
    pub(super) fn larp_light_at_63b4();
    pub(super) fn larp_p11_at_58();
    pub(super) fn larp_p11_at_6d();
}

// Adapted from VODKA v0.8.0, GPL-3.0-or-later (#3051).
// The viewport stub replaces a call. Its return address shifts the saved
// viewport from [rsp+0x98] to [rsp+0xa0]. Pass the same copy to the setter
// and to later reloads. Tail-jump so the original setter returns to the title.
std::arch::global_asm!(
    "
    .globl larp_light_vp
larp_light_vp:
    push rcx
    sub rsp, 0x20
    call {on_vp}
    add rsp, 0x20
    pop rcx
    test rax, rax
    jz 1f
    mov rcx, rax
    mov [rsp + 0xa0], rax
1:
    jmp qword ptr [rip + {set_vp_target}]
    ",
    on_vp = sym on_light_vp,
    set_vp_target = sym LIGHT_SET_VP_TARGET,
);

// The six split stubs are entered by a `jmp` written over a title `call`
// (`install_sites`, `SiteHook::Jump`), so no return address is pushed on
// either the stack or a CET shadow stack. Each stub keeps the call's
// integer and float argument registers, asks its Rust helper (a normal
// `call` that returns with `ret`) where to go, and then either jumps into
// the title (a split part's redirect: the stack is exactly as it was at the
// call site) or makes the original call itself, at the call site's stack
// pointer so the callee sees the same frame, and jumps back to the
// instruction after the patched call. Every `call` here is matched by its
// `ret`, so a shadow stack stays balanced on every path.
//
// Stack: the title's call site has rsp 16-aligned; four pushes keep it so,
// and `sub rsp, 0x60` reserves the 32-byte shadow space plus xmm0..xmm3.
std::arch::global_asm!(
    "
    .globl larp_light_at_3f
larp_light_at_3f:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x70
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    mov rcx, rbx
    lea rdx, [rsp + 0x60]
    call {on_3f}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    mov r10, [rsp + 0x60]
    add rsp, 0x70
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {marker_target}]
    jmp qword ptr [rip + {resume_3f}]
1:
    mov rdi, r10
    jmp rax

    .globl larp_light_at_5120
larp_light_at_5120:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x60
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    call {on_5120}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    add rsp, 0x60
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {target_5120}]
    jmp qword ptr [rip + {resume_5120}]
1:
    jmp rax

    .globl larp_light_at_49
larp_light_at_49:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x60
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    call {on_49}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    add rsp, 0x60
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {marker_target}]
    jmp qword ptr [rip + {resume_49}]
1:
    jmp rax

    .globl larp_light_at_63b4
larp_light_at_63b4:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x60
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    call {on_63b4}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    add rsp, 0x60
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {target_63b4}]
    jmp qword ptr [rip + {resume_63b4}]
1:
    jmp rax

    .globl larp_p11_at_58
larp_p11_at_58:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x60
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    mov rcx, rdi
    call {on_p11_58}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    add rsp, 0x60
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {marker_target}]
    jmp qword ptr [rip + {resume_p11_58}]
1:
    jmp rax

    .globl larp_p11_at_6d
larp_p11_at_6d:
    push rcx
    push rdx
    push r8
    push r9
    sub rsp, 0x60
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    call {on_p11_6d}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    add rsp, 0x60
    pop r9
    pop r8
    pop rdx
    pop rcx
    test rax, rax
    jnz 1f
    call qword ptr [rip + {marker_target}]
    jmp qword ptr [rip + {resume_p11_6d}]
1:
    jmp rax
    ",
    on_3f = sym on_light_at_3f,
    on_5120 = sym on_light_at_5120,
    on_49 = sym on_light_at_49,
    on_63b4 = sym on_light_at_63b4,
    on_p11_58 = sym on_p11_at_58,
    on_p11_6d = sym on_p11_at_6d,
    marker_target = sym LIGHT_MARKER_TARGET,
    target_5120 = sym LIGHT_5120_TARGET,
    target_63b4 = sym LIGHT_63B4_TARGET,
    resume_3f = sym LIGHT_3F_RESUME,
    resume_5120 = sym LIGHT_5120_RESUME,
    resume_49 = sym LIGHT_49_RESUME,
    resume_63b4 = sym LIGHT_63B4_RESUME,
    resume_p11_58 = sym P11_58_RESUME,
    resume_p11_6d = sym P11_6D_RESUME,
);
