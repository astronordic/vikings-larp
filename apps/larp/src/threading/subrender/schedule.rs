//! The order phases are recorded in, and when workers are woken.

use super::*;

/// `LARP_LPT_HOIST_DEP` as parsed once, shared by the wave reorder
/// (`lpt_lock_and_wake`) and the dynamic worker pop (`lpt_worker_lock_and_pick`).
pub(super) fn hoist_dep_cfg() -> (bool, usize, &'static str) {
    static DEP_CFG: OnceLock<(bool, usize, &'static str)> = OnceLock::new();
    *DEP_CFG.get_or_init(|| parse_hoist_dep_mode(std::env::var("LARP_LPT_HOIST_DEP").ok().as_deref()))
}

/// Whether a ready phase may be moved ahead of FIFO order: a phase with a
/// dependency semaphore only when dependency hoisting is allowed.
#[inline]
pub(super) fn dep_hoistable(ready: bool, has_dep_sem: bool, allow_dep: bool) -> bool {
    ready && (!has_dep_sem || allow_dep)
}

pub(super) static LPT_BASE: AtomicUsize = AtomicUsize::new(0);
pub(super) static LPT_PENDING_LEN: AtomicUsize = AtomicUsize::new(0);
pub(super) static LPT_PENDING_EVENTS: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
/// The first events of `LPT_PENDING_EVENTS` that `lpt_wake_wave` held back
/// for `lpt_wave_wait`. Not pending any more: the sentinel loop's later
/// locks find no wave to order.
pub(super) static LPT_DEFERRED_LEN: AtomicUsize = AtomicUsize::new(0);
/// `lpt_wave_wait` is placed, so a held wake is always made before a wait.
pub(super) static DEFER_WAKE_READY: AtomicBool = AtomicBool::new(false);
pub(super) static DEFERRED_WAVES: AtomicU64 = AtomicU64::new(0);
pub(super) static DEFER_WAKE_FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// Lock-free EMA duration table (microseconds) for dynamic full-wave LPT.
/// Slots `0..499` = mixed `(pid, fn_rva)` (or `pid & 0x7F` when `LARP_LPT_DYNAMIC_POP=0`);
/// `500..506` = split sub-phases.
pub(super) const EMA_LIGHT_A: usize = 500;
pub(super) const EMA_LIGHT_A2: usize = 501;
pub(super) const EMA_LIGHT_B: usize = 502;
pub(super) const EMA_LIGHT_C: usize = 503;
pub(super) const EMA_P11_A: usize = 504;
pub(super) const EMA_P11_B: usize = 505;
pub(super) const LPT_HEAVY_US: u32 = 1_200;
/// A dynamic hoist must beat the ring head and weigh at least this much.
pub(super) const DYN_HEAVY_US: u32 = 3_000;
/// EMA moves smaller than this (microseconds) do not bump `WEIGHT_REVISION`.
pub(super) const WEIGHT_REVISION_MIN_SHIFT_US: u32 = 100;
pub(super) const LPT_EMA_CLAMP_US: u32 = 50_000;
pub(super) static LPT_EMA_US: [AtomicU32; 512] = [const { AtomicU32::new(0) }; 512];

pub(super) static LPT_WAVE_POPS: AtomicU32 = AtomicU32::new(0);
// Completions update these outside queue_mutex. Keep those writes off the
// queue owner's pop/segment cache lines and off each other's line.
#[repr(align(64))]
pub(super) struct CacheLine<T>(pub(super) T);
pub(super) static ACTIVE_DYN_HOISTED: CacheLine<AtomicU32> = CacheLine(AtomicU32::new(0));
// Diagnostic counters are serialized by queue_mutex. Stop updating all
// three after the last report, including on the worker pop path.
pub(super) const LAST_DEP_REPORT: u32 = 2000;
pub(super) static DEP_LOG_N: AtomicU32 = AtomicU32::new(0);
pub(super) static DYN_HOIST_COUNT: AtomicU64 = AtomicU64::new(0);
pub(super) static DYN_UNREADY_SKIP: AtomicU64 = AtomicU64::new(0);

pub(super) static INITIAL_HOISTS: AtomicU32 = AtomicU32::new(0);
pub(super) static WAVE_WORKERS: AtomicU32 = AtomicU32::new(8);
pub(super) static WAVE_FIFO_RESERVE: AtomicU32 = AtomicU32::new(FIFO_RESERVE_DEFAULT);
pub(super) static LPT_THREADS: AtomicU32 = AtomicU32::new(BUILT as u32);
pub(super) static CREDIT_HOOKS_READY: AtomicBool = AtomicBool::new(false);
pub(super) static WEIGHT_REVISION: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));
pub(super) static SEGMENT_BOUND: AtomicU64 = AtomicU64::new(0);
pub(super) const EMA_WRITE_DONE: u64 = 1 << 16;

/// A switch that is on unless explicitly opted out (`0`/`off`/`false`/`no`).
pub(super) fn parse_default_on(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// O(1) `SEGMENT_BOUND` fast path in the worker pop (`LARP_SUBRENDER_FAST_POP`,
/// default on; `0`/`off` scans the whole segment on every pop).
pub(super) fn fast_pop_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    CREDIT_HOOKS_READY.load(Ordering::Relaxed)
        && *ENABLED.get_or_init(|| {
            let on = parse_default_on(std::env::var("LARP_SUBRENDER_FAST_POP").ok().as_deref());
            tracing::info!("perf: O(1) segment-bound subrender pop (LARP_SUBRENDER_FAST_POP) on={on}");
            on
        })
}

/// Orders four-way Part A2 ahead of Part B (`LARP_SUBRENDER_A2_FIRST`,
/// default on). B (~7.5 ms) outweighs A2 (~6 ms), so weight order alone
/// pops B first and parks its worker on `LIGHT_SYNC` until A2 reaches
/// Marker 0x46; producer-first keeps every lighting worker busy.
pub(super) fn a2_first_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_default_on(std::env::var("LARP_SUBRENDER_A2_FIRST").ok().as_deref());
        tracing::info!("perf: four-way lighting A2-before-B producer ordering (LARP_SUBRENDER_A2_FIRST) on={on}");
        on
    })
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #245).
// Heavy-first scheduling can leave the short A1 behind C. Start it early
// so C rarely has to park while A1 finishes the tiled sun-shadow mask.
pub(super) fn a1_first_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on(std::env::var("LARP_SUBRENDER_A1_FIRST").ok().as_deref()))
}

pub(super) fn c_after_a1_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_default_on(std::env::var("LARP_LIGHTING_4WAY_C_AFTER_A1").ok().as_deref()))
}

/// The three-way producer is the exact Part A instance, until a worker takes it.
/// In four-way frames A2 owns the same signal and optionally precedes B too.
pub(super) struct LightingOrder {
    pub(super) producer: usize,
    pub(super) a1: Option<usize>,
    pub(super) before_b: bool,
    pub(super) before_c: bool,
}

impl LightingOrder {
    /// The ordering still owed this frame: a consumer whose wait the producer
    /// has already released (B on `PAST_46`, C on its `LARP_LIGHTING_3WAY_SYNC`
    /// condition) no longer needs it. Once both are released and A1 has
    /// been claimed, the remaining phases can take the O(1) fast pop again.
    pub(super) fn current(split_3way: bool, split_4way: bool) -> Option<Self> {
        if !split_3way && !split_4way {
            return None;
        }
        let sync = lighting_3way_sync();
        let ready = LIGHT_MARKERS.load(Ordering::Acquire);
        let c = part_c_markers(sync);
        Self::new(
            split_3way, split_4way, LIGHT_SRC_PHASE.load(Ordering::Acquire),
            a2_first_enabled(), split_4way && a1_first_enabled(), sync,
        )?.pending(ready & PAST_46 != 0, ready & c == c)
    }

    /// Drops the constraints whose consumer can no longer block: `b_released`
    /// once `PAST_46` is signaled, `c_released` once Part C's sync condition
    /// holds. Both flags are reset (`light_sync_reset`) before the split
    /// flags of the frame they belong to are published.
    pub(super) fn pending(self, b_released: bool, c_released: bool) -> Option<Self> {
        let before_b = self.before_b && !b_released;
        let before_c = self.before_c && !c_released;
        (before_b || before_c || self.a1.is_some()).then_some(Self { before_b, before_c, ..self })
    }

    pub(super) fn new(
        split_3way: bool,
        split_4way: bool,
        source: usize,
        a2_first: bool,
        a1_first: bool,
        sync: ThreeWaySync,
    ) -> Option<Self> {
        let producer = if split_4way { PART_A2_PHASE.addr() } else { source };
        let a1 = (split_4way && a1_first && source != 0).then_some(source);
        let before_b = split_4way && a2_first;
        let before_c = split_3way && sync != ThreeWaySync::None;
        (producer != 0 && (before_b || before_c)).then_some(Self { producer, a1, before_b, before_c })
    }

    pub(super) fn is_consumer(&self, phase: usize) -> bool {
        (self.before_b && phase == PART_B_PHASE.addr()) || (self.before_c && phase == PART_C_PHASE.addr())
    }

    pub(super) fn order_wave(&self, out: &mut [usize], ready: impl Iterator<Item = (usize, usize)>) {
        let (mut producer, mut b, mut c) = (None, None, None);
        for (task, phase) in ready {
            if phase == self.producer {
                producer = Some(task);
            } else if self.before_b && phase == PART_B_PHASE.addr() {
                b = Some(task);
            } else if self.before_c && phase == PART_C_PHASE.addr() {
                c = Some(task);
            }
        }
        if let Some(producer) = producer {
            for consumer in [b, c].into_iter().flatten() {
                order_lighting_producer(out, producer, consumer);
            }
        }
    }

    // Called only with a hoist credit. A consumer's weight can justify a
    // hoist, but its ready producer gets that slot, even if it weighs less.
    // Nor is C started ahead of an A1 still queued, at the head or at `a1_j`.
    pub(super) fn worker_pick(
        &self,
        ready_head: Option<usize>,
        best_phase: usize,
        pick: usize,
        producer_j: Option<usize>,
        a1_j: Option<usize>,
    ) -> usize {
        let pick = self.producer_pick(ready_head, best_phase, pick, producer_j);
        let c = PART_C_PHASE.addr();
        let picks_c = if pick == 0 { ready_head == Some(c) } else { best_phase == c && Some(pick) != producer_j };
        let a1_at = if self.a1.is_some() && ready_head == self.a1 { Some(0) } else { a1_j };
        match a1_at {
            Some(j) if picks_c => j,
            _ => pick,
        }
    }

    pub(super) fn producer_pick(&self, ready_head: Option<usize>, best_phase: usize, pick: usize, producer_j: Option<usize>) -> usize {
        if let Some(j) = producer_j
            && ready_head.is_some_and(|phase| self.is_consumer(phase))
        {
            return j;
        }
        if pick != 0 && self.is_consumer(best_phase) {
            if ready_head == Some(self.producer) {
                return 0;
            }
            return producer_j.unwrap_or(pick);
        }
        pick
    }
}

pub(super) fn order_lighting_producer(tasks: &mut [usize], producer: usize, consumer: usize) {
    let producer_at = tasks.iter().position(|&task| task == producer);
    let consumer_at = tasks.iter().position(|&task| task == consumer);
    if let (Some(producer_at), Some(consumer_at)) = (producer_at, consumer_at)
        && consumer_at < producer_at
    {
        tasks.swap(consumer_at, producer_at);
    }
}

/// Strict-FIFO workers kept out of hoisting outside the cases below.
pub(super) const FIFO_RESERVE_DEFAULT: u32 = 2;

/// Strict-FIFO workers a wave keeps (`LARP_SUBRENDER_FIFO_RESERVE`): `auto`
/// (default) keeps one when the wave has 5 workers (async compute
/// `LARP_SUBRENDER_WORKERS=auto`) or while a lighting split set is in flight
/// on 4..=6 workers, so all four lighting parts (A1, A2, B, C) can launch at
/// once instead of Part C waiting behind FIFO. `2`/`legacy` always keeps two.
///
/// One FIFO worker stays cycle-safe: hoisted phases are ready (an unready
/// phase weighs 0 and is never hoisted, P11 B only once `P11_READY`), and the
/// only hoisted phases that can still block, lighting B and C, have their
/// producer ordered ahead of them (`LightingOrder`), so every hoisted phase
/// finishes and the FIFO worker drains the title's own dependency order.
pub(super) fn fifo_reserve(workers: u32, lighting_in_flight: bool, legacy: bool) -> u32 {
    if !legacy && (workers == 5 || (lighting_in_flight && (4..=6).contains(&workers))) {
        1
    } else {
        FIFO_RESERVE_DEFAULT
    }
}

pub(super) fn fifo_reserve_legacy() -> bool {
    static LEGACY: OnceLock<bool> = OnceLock::new();
    *LEGACY.get_or_init(|| {
        let legacy = parse_fifo_reserve_legacy(std::env::var("LARP_SUBRENDER_FIFO_RESERVE").ok().as_deref());
        tracing::info!("perf: subrender FIFO reserve (LARP_SUBRENDER_FIFO_RESERVE) legacy_two={legacy}");
        legacy
    })
}

pub(super) fn parse_fifo_reserve_legacy(val: Option<&str>) -> bool {
    matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("2" | "legacy" | "0" | "off" | "false" | "no")
    )
}

pub(super) fn hoist_room(workers: u32, reserve: u32, active: u32) -> usize {
    workers.saturating_sub(reserve.max(1)).saturating_sub(active) as usize
}

pub(super) fn wave_workers(pending: usize, threads: u32) -> u32 {
    pending.min(threads as usize).min(8) as u32
}

#[allow(clippy::too_many_arguments)]
pub(super) fn begin_wave_credits(
    active: &AtomicU32,
    initial: &AtomicU32,
    wave_workers_slot: &AtomicU32,
    wave_reserve_slot: &AtomicU32,
    previous_pops: u32,
    workers: u32,
    reserve: u32,
    credit_tracking: bool,
) -> (usize, usize) {
    wave_workers_slot.store(workers, Ordering::Relaxed);
    wave_reserve_slot.store(reserve, Ordering::Relaxed);
    if !credit_tracking {
        initial.store(0, Ordering::Relaxed);
        active.store(0, Ordering::Release);
        return (0, 0);
    }
    let carried = initial.load(Ordering::Relaxed).saturating_sub(previous_pops);
    initial.store(carried, Ordering::Relaxed);
    (hoist_room(workers, reserve, active.load(Ordering::Acquire)), carried as usize)
}

pub(super) fn initial_hoist_limit(mode: LptMode, cap_hoist: usize, room: usize) -> usize {
    match mode {
        LptMode::Off => 0,
        LptMode::TopN(n) => n.min(room),
        LptMode::Dynamic | LptMode::All => cap_hoist.min(room),
    }
}

pub(super) fn grant_initial_credits(active: &AtomicU32, initial: &AtomicU32, hoisted: u32, credit_tracking: bool) {
    if credit_tracking && hoisted > 0 {
        // Only the queue owner changes the initial count, under queue_mutex.
        initial.store(initial.load(Ordering::Relaxed) + hoisted, Ordering::Relaxed);
        active.fetch_add(hoisted, Ordering::AcqRel);
    }
}

pub(super) fn release_credit(active: &AtomicU32) {
    let mut current = active.load(Ordering::Acquire);
    while current > 0 {
        match active.compare_exchange_weak(current, current - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(next) => current = next,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PopCredit {
    InheritInitial,
    Fifo,
    MayHoist,
}

pub(super) fn pop_credit(pop_idx: u32, initial: u32, workers: u32, reserve: u32, active: u32, count: usize) -> PopCredit {
    if pop_idx < initial {
        PopCredit::InheritInitial
    } else if count <= 1 || count > 120 || pop_idx < workers || hoist_room(workers, reserve, active) == 0 {
        PopCredit::Fifo
    } else {
        PopCredit::MayHoist
    }
}

/// Track the best runnable tail task separately from everything left behind.
/// A blocked task can become ready without changing the EMA revision.
#[derive(Default)]
pub(super) struct TailPick {
    pub(super) index: usize,
    pub(super) phase: usize,
    pub(super) weight: u32,
    pub(super) rest: u32,
}

impl TailPick {
    #[inline]
    pub(super) fn consider(&mut self, index: usize, phase: usize, hoistable: bool, weight: u32) {
        let retained = if hoistable && weight > self.weight {
            self.index = index;
            self.phase = phase;
            std::mem::replace(&mut self.weight, weight)
        } else {
            weight
        };
        self.rest = self.rest.max(retained);
    }

    #[inline]
    pub(super) fn remaining_bound(&self, picked: usize, head_weight: u32) -> u32 {
        // A rotation leaves the old head in the ring. A lighting override
        // may also leave the winner there, so keep both in that case.
        if picked == 0 {
            self.rest.max(self.weight)
        } else if picked == self.index {
            self.rest.max(head_weight)
        } else {
            self.rest.max(self.weight).max(head_weight)
        }
    }
}

pub(super) fn segment_prefix_bound(cached: u64, wave: u64, head: usize) -> Option<u32> {
    if cached == 0 || cached >> 30 != wave {
        return None;
    }
    let start = (cached >> 23) as usize & 127;
    let end = (cached >> 16) as usize & 127;
    let distance = |slot: usize| slot.wrapping_sub(start) & 127;
    (distance(head) < distance(end)).then_some((cached & 0xffff) as u32)
}

/// Read each slot once under the queue lock. Check for the segment boundary
/// before skipping credits so a pinned prefix can never cross a sentinel.
#[inline]
pub(super) fn unpinned_wave(count: usize, carried: usize, read: impl FnMut(usize) -> usize) -> impl Iterator<Item = usize> {
    (0..count).map(read).take_while(|&ptr| ptr != 0).skip(carried)
}

/// Orders a wave slice of `(task_ptr, weight_us, fifo_index)` into `out`
/// according to `mode` and hoist `limit`, returning the number of hoisted tasks
/// placed ahead of the FIFO remainder.
///
/// Unready/dependent phases must be passed with `weight_us == 0` so they are
/// never hoisted ahead of their producers. Equal weights always break ties by
/// original FIFO index.
pub(super) fn lpt_schedule_wave(tasks: &[(usize, u32, u8)], mode: LptMode, limit: usize, out: &mut [usize]) -> usize {
    let count = tasks.len();
    debug_assert!(count <= 128 && out.len() >= count);
    let threshold = match mode {
        LptMode::Off => u32::MAX,
        LptMode::TopN(_) => 1,
        LptMode::Dynamic | LptMode::All => LPT_HEAVY_US,
    };
    // Under the title's queue mutex. Keep just the winning indices (normally
    // four), not a sorted copy of every ready phase. Insert after ties.
    let limit = if mode == LptMode::Off { 0 } else { limit.min(count) };
    let mut winners = [0u8; 128];
    let mut n = 0;
    if limit != 0 {
        for (j, &(_, weight, _)) in tasks.iter().enumerate() {
            if weight < threshold || (n == limit && weight <= tasks[winners[n - 1] as usize].1) {
                continue;
            }
            n = (n + 1).min(limit);
            let mut at = n - 1;
            while at > 0 && tasks[winners[at - 1] as usize].1 < weight {
                winners[at] = winners[at - 1];
                at -= 1;
            }
            winners[at] = j as u8;
        }
    }
    // Already ordered waves (including all-light waves) only need a copy.
    // Their winning prefix still consumes the same hoist credits.
    if winners[..n].iter().enumerate().all(|(j, &winner)| j == winner as usize) {
        for (dst, task) in out.iter_mut().zip(tasks) {
            *dst = task.0;
        }
        return n;
    }
    let mut chosen = 0u128;
    for (dst, &j) in out.iter_mut().zip(&winners[..n]) {
        *dst = tasks[j as usize].0;
        chosen |= 1u128 << j;
    }
    let mut rest = n;
    for (j, task) in tasks.iter().enumerate() {
        if chosen & (1u128 << j) == 0 {
            out[rest] = task.0;
            rest += 1;
        }
    }
    n
}

/// Orders one wave into `out` and returns how many of its
/// first entries are hoists: the heaviest ready tasks within `limit`
/// ([`lpt_schedule_wave`]), then the lighting producers before their
/// consumers. `phases` has each task's phase.
///
/// Part C waits for Part A1's exit, so a ready A1 is the wave's first pop.
/// It gets there as the first of the hoists, inside `limit`: the other
/// winners share what is left, and no task leaves FIFO order without a
/// credit. With no hoist to give, A1 keeps its place, which injection put
/// ahead of C's.
///
/// A producer that takes its hoisted consumer's place leaves the consumer
/// in its own, ahead of tasks queued before the consumer. So the entries
/// behind the hoists are put back in FIFO order, which has every producer
/// before its consumers: the workers without a credit get strict FIFO.
pub(super) fn lpt_order_wave(
    tasks: &mut [(usize, u32, u8)],
    phases: &[usize],
    order: Option<&LightingOrder>,
    mode: LptMode,
    limit: usize,
    out: &mut [usize],
) -> usize {
    if let Some(a1) = order.and_then(|order| order.a1)
        && let Some(j) = phases.iter().position(|&phase| phase == a1)
        && tasks[j].1 != 0
    {
        // Above every measured weight (the EMA is clamped to 50 ms).
        tasks[j].1 = u32::MAX;
    }
    let hoisted = lpt_schedule_wave(tasks, mode, limit, out);
    if let Some(order) = order {
        let ready = tasks.iter().zip(phases).filter(|(task, _)| task.1 != 0).map(|(&(task, _, _), &phase)| (task, phase));
        order.order_wave(out, ready);
        let (hoists, rest) = out.split_at_mut(hoisted);
        let unhoisted = tasks.iter().map(|task| task.0).filter(|task| !hoists.contains(task));
        // A wave's tasks are distinct records, so the two run out together.
        for (slot, task) in rest.iter_mut().zip(unhoisted) {
            *slot = task;
        }
    }
    hoisted
}

thread_local! {
    pub(super) static TLS_DYN_HOISTED: Cell<bool> = const { Cell::new(false) };
    pub(super) static TLS_B_BLOCKED_US: Cell<u64> = const { Cell::new(0) };
    pub(super) static TLS_C_BLOCKED_US: Cell<u64> = const { Cell::new(0) };
}

pub(super) fn lpt_dynamic_pop_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_LPT_DYNAMIC_POP").ok().as_deref().map(str::trim),
            Some("0" | "false" | "off" | "no")
        );
        tracing::info!("perf: dynamic ready-aware subrender pop + collision-free EMA (LARP_LPT_DYNAMIC_POP) on={on}");
        on
    })
}

/// Track a sudden heavy phase on its next occurrence. Only accelerate
/// upward steps of at least 2x and 1.2 ms. Keep the 7/8 filter for
/// ordinary jitter, decay and clipped samples. A long deschedule or a
/// pipeline wait is wall time, not evidence of twice the recording work.
/// Cold start (`old == 0`) seeds directly with the clamped sample.
#[inline]
pub(super) fn ema_blend(old: u32, dt_us: u32) -> u32 {
    let clamped = dt_us.min(LPT_EMA_CLAMP_US);
    if old == 0 {
        clamped
    } else if dt_us <= LPT_EMA_CLAMP_US && clamped >= DYN_HEAVY_US && clamped.saturating_sub(old) >= old.max(LPT_HEAVY_US) {
        old.midpoint(clamped)
    } else {
        ((old as u64 * 7 + clamped as u64) >> 3) as u32
    }
}

/// Whether an EMA move from `old` to `next` must invalidate cached segment
/// bounds (`WEIGHT_REVISION`): a shift of at least
/// [`WEIGHT_REVISION_MIN_SHIFT_US`], or any move across a hoist threshold
/// (`LPT_HEAVY_US`, `DYN_HEAVY_US`) so heavy/light classification is never stale.
#[inline]
pub(super) fn weight_shift_matters(old: u32, next: u32) -> bool {
    let crosses = |at: u32| (old < at) != (next < at);
    next.abs_diff(old) >= WEIGHT_REVISION_MIN_SHIFT_US || crosses(LPT_HEAVY_US) || crosses(DYN_HEAVY_US)
}

/// Folds a phase's duration into its EMA slot. Only meaningful moves
/// ([`weight_shift_matters`]) pay the two `WEIGHT_REVISION` RMWs (a global
/// cacheline every worker reads under `queue_mutex`); smaller ones store the
/// new weight quietly. A cached `SEGMENT_BOUND` can then lag a weight by
/// under 100 us for the rest of its wave (it is cleared every wave), which
/// never changes a heavy/light decision; an unchanged weight writes nothing.
#[inline]
pub(super) fn lpt_ema_update(slot: usize, dt_us: u32) {
    let cell = &LPT_EMA_US[slot & 0x1FF];
    let old = cell.load(Ordering::Relaxed);
    let next = ema_blend(old, dt_us);
    if next == old {
        return;
    }
    let bump = fast_pop_enabled() && weight_shift_matters(old, next);
    if bump {
        WEIGHT_REVISION.0.fetch_add(1, Ordering::AcqRel);
    }
    cell.store(next, Ordering::Relaxed);
    if bump {
        WEIGHT_REVISION.0.fetch_add(EMA_WRITE_DONE - 1, Ordering::Release);
    }
}

#[inline]
pub(super) fn lpt_ema_slot(kind: PhaseSeedKind, fn_rva: usize, pid: u32) -> usize {
    match kind {
        PhaseSeedKind::LightA => EMA_LIGHT_A,
        PhaseSeedKind::LightA2 => EMA_LIGHT_A2,
        PhaseSeedKind::LightB => EMA_LIGHT_B,
        PhaseSeedKind::LightC => EMA_LIGHT_C,
        PhaseSeedKind::P11A => EMA_P11_A,
        PhaseSeedKind::P11B => EMA_P11_B,
        PhaseSeedKind::Normal if lpt_dynamic_pop_enabled() => {
            let h = ((pid as usize).wrapping_mul(0x9E37_79B9) ^ (fn_rva >> 4).wrapping_mul(0x85EB_CA6B)) >> 4;
            h % 499
        }
        PhaseSeedKind::Normal => (pid as usize) & 0x7F,
    }
}

/// Empirical open-world CPU weights (units of ~0.1 ms, used as frame-0 seed
/// before live EMA populates) for ready parallel phases.
#[inline]
pub(super) fn lpt_phase_weight(pid: u32, fn_rva: usize) -> u16 {
    match fn_rva {
        0x015b_4aa0 => 230, // pid=1  lighting
        0x0125_8ad0 => 100, // pid=11 scene/water/SSR (~9.96 ms unsplit)
        0x00f0_8d20 => 95,  // pid=76 (~9.48 ms)
        0x0111_c540 => match pid {
            25 => 92, // pid=25 (~9.17 ms)
            24 => 62, // pid=24 (~6.19 ms)
            _ => 37,  // pid=23 (~3.66 ms)
        },
        0x0093_cd10 => 79,  // pid=78 (~7.90 ms)
        0x00dc_0120 => 59,  // pid=69 (~5.93 ms)
        0x00fd_2d80 => 57,  // pid=67 (~5.73 ms)
        0x0047_df60 => if pid == 84 { 55 } else { 25 },
        0x004a_db60 => 41,  // pid=15 postfx (~4.13 ms)
        0x0135_3d40 => 36,  // pid=65 (~3.62 ms)
        0x00d3_ac60 => 34,  // pid=36 (~3.43 ms)
        0x00c0_2530 => 30,  // pid=58
        0x0130_4dd0 => 28,  // pid=14
        0x011c_e190 => 25,  // pid=74
        0x0107_cbb0 => 24,  // pid=18
        0x0115_44b0 => 22,  // pid=13
        0x0122_d9c0 => 20,  // pid=42
        0x00d0_1b10 => 19,  // pid=81
        0x0065_7280 => 14,  // pid=21 paraboloid shadows
        _ => 0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PhaseSeedKind {
    /// The exact `phase=1` instance split this frame (Part A / A1).
    LightA,
    LightA2,
    LightB,
    LightC,
    /// The exact `phase=11` instance split this frame (P11 Part A).
    P11A,
    P11B,
    Normal,
}

/// Resolves a phase's scheduling weight in microseconds: prefers live EMA when
/// non-zero, otherwise falls back to cold-start empirical seed weights.
#[inline]
pub(super) fn lpt_resolve_weight(
    ema: u32,
    kind: PhaseSeedKind,
    split_3way: bool,
    split_4way: bool,
    p11_split: bool,
    pid: u32,
    fn_rva: usize,
) -> u32 {
    if ema > 0 {
        return ema;
    }
    match kind {
        PhaseSeedKind::LightA if split_4way => 5_000,
        PhaseSeedKind::LightA if split_3way => 11_000,
        PhaseSeedKind::LightA2 => 6_000,
        PhaseSeedKind::LightB => if split_3way { 7_500 } else { 22_500 },
        PhaseSeedKind::LightC => 5_500,
        PhaseSeedKind::P11A if p11_split => 4_800,
        PhaseSeedKind::P11B => 5_200,
        // A duplicate instance of a split phase's function is weighed unsplit.
        PhaseSeedKind::LightA | PhaseSeedKind::P11A | PhaseSeedKind::Normal => {
            u32::from(lpt_phase_weight(pid, fn_rva)) * 100
        }
    }
}

/// A split P11 A releases B on entry, after passing the title semaphore.
/// Once A becomes runnable, account for the longer of the two parallel
/// parts until B is released. Never hoist a blocked A or add their times.
#[inline]
pub(super) fn p11_producer_weight(a: u32, b: u32, released: bool) -> u32 {
    if released { a } else { a.max(b) }
}

#[inline]
pub(super) fn recording_weight(kind: PhaseSeedKind, use_ema: bool, pid: u32, fn_rva: usize) -> u32 {
    let ema = if use_ema {
        LPT_EMA_US[lpt_ema_slot(kind, fn_rva, pid)].load(Ordering::Relaxed)
    } else {
        0
    };
    let weight = if ema != 0 {
        ema
    } else {
        lpt_resolve_weight(
            0,
            kind,
            SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire),
            SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire),
            P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire),
            pid,
            fn_rva,
        )
    };
    if kind != PhaseSeedKind::P11A {
        return weight;
    }
    let b = if use_ema { LPT_EMA_US[EMA_P11_B].load(Ordering::Relaxed) } else { 0 };
    let b = lpt_resolve_weight(b, PhaseSeedKind::P11B, false, false, true, pid, fn_rva);
    p11_producer_weight(weight, b, P11_READY_FAST.load(Ordering::Acquire))
}

#[inline]
pub(super) fn phase_seed_kind(phase: usize) -> PhaseSeedKind {
    if phase == PART_A2_PHASE.addr() {
        PhaseSeedKind::LightA2
    } else if phase == PART_B_PHASE.addr() {
        PhaseSeedKind::LightB
    } else if phase == PART_C_PHASE.addr() {
        PhaseSeedKind::LightC
    } else if phase == P11_B_PHASE.addr() {
        PhaseSeedKind::P11B
    } else if is_split_source(&LIGHT_SRC_PHASE, phase) {
        PhaseSeedKind::LightA
    } else if is_split_source(&P11_SRC_PHASE, phase) {
        PhaseSeedKind::P11A
    } else {
        PhaseSeedKind::Normal
    }
}

/// Retires the first `len` buffered wakes and makes each of them, once.
pub(super) fn take_wakes(len: &AtomicUsize, events: &[AtomicUsize], mut wake: impl FnMut(usize)) -> usize {
    // Only Render consumes this prefix. Resetting the length already
    // retired it, and the next push overwrites the slot.
    let n = len.swap(0, Ordering::AcqRel).min(events.len());
    for slot in &events[..n] {
        let ev = slot.load(Ordering::Relaxed);
        if ev != 0 {
            wake(ev);
        }
    }
    n
}

/// Holds a wave's buffered wakes back: they are no longer pending, and
/// stay buffered until `deferred` is taken.
pub(super) fn defer_wakes(pending: &AtomicUsize, deferred: &AtomicUsize) -> usize {
    let n = pending.swap(0, Ordering::AcqRel);
    deferred.store(n, Ordering::Release);
    n
}

/// Whether a wave's wakes can be held until its sentinels are queued: one
/// buffered wake for each worker the title woke, a consistent ring, and
/// room in it for a sentinel for every one of them (the workers sleep until
/// then, so nothing is popped meanwhile and the loop never finds it full).
pub(super) fn may_defer_wake(pending: usize, workers: usize, count: usize, read_idx: usize, write_idx: usize) -> bool {
    pending != 0
        && pending <= LPT_PENDING_EVENTS.len()
        && pending == workers
        && read_idx < QUEUE_RING_LEN
        && write_idx < QUEUE_RING_LEN
        && count <= QUEUE_RING_LEN - workers
        && (read_idx + count) % QUEUE_RING_LEN == write_idx
}

pub(super) fn lpt_flush_wakes(len: &AtomicUsize) -> usize {
    let base = LPT_BASE.load(Ordering::Acquire);
    take_wakes(len, &LPT_PENDING_EVENTS, |event| {
        if base != 0 {
            // SAFETY: `base + 0x5930` is the title's `SetEvent` wrapper; only
            // written and flushed on the Render thread inside `run_phases`.
            let set_event: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x5930) };
            set_event(event);
        }
    })
}

#[inline]
pub(super) fn lpt_flush_pending_wakes() {
    if LPT_PENDING_LEN.load(Ordering::Relaxed) != 0 {
        lpt_flush_wakes(&LPT_PENDING_LEN);
    }
}

/// Makes the wakes `lpt_wake_wave` held back, if any.
#[inline]
pub(super) fn lpt_flush_deferred_wakes() {
    if LPT_DEFERRED_LEN.load(Ordering::Relaxed) == 0 || lpt_flush_wakes(&LPT_DEFERRED_LEN) == 0 {
        return;
    }
    let n = DEFERRED_WAVES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || (n >= 4096 && n.is_power_of_two()) {
        tracing::info!(
            "subrender wake: workers woken after the wave's sentinels (waves={n} fallbacks={})",
            DEFER_WAKE_FALLBACKS.load(Ordering::Relaxed),
        );
    }
}

/// Under the queue mutex, move a complete wave to the completion wait.
/// If its sentinels may not fit, retain the first-sentinel unlock path
/// so workers can start draining the queue immediately.
pub(super) fn lpt_wake_wave(base: usize, pending: usize) {
    if DEFER_WAKE_READY.load(Ordering::Relaxed) {
        // SAFETY: the title's queue words, read under its queue mutex; the
        // workers' count is the render thread's own.
        let (workers, count, read_idx, write_idx) = unsafe {
            (
                ((base + WAVE_WORKERS_RVA) as *const u32).read_volatile() as usize,
                ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize,
                ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize,
                ((base + 0x9C3_BE48) as *const u32).read_volatile() as usize,
            )
        };
        if may_defer_wake(pending, workers, count, read_idx, write_idx) {
            defer_wakes(&LPT_PENDING_LEN, &LPT_DEFERRED_LEN);
            return;
        }
        let n = DEFER_WAKE_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
        if n == 1 || (n >= 64 && n.is_power_of_two()) {
            tracing::warn!(
                "subrender wake: not deferred, using the first sentinel (pending={pending} workers={workers} count={count} read={read_idx} write={write_idx} fallbacks={n})"
            );
        }
    }
    WakeAfterUnlock::current().at_lock(lpt_flush_pending_wakes);
}

/// Replaces `0x43c3d58: call 0x1784d0`, the render thread's wait for the
/// done event of a wave's task: the first thing it waits for after the
/// sentinel loop, whose every path ends here with the queue mutex left.
/// Makes the wakes `lpt_wake_wave` held back, then waits as the title does.
pub(super) extern "system" fn lpt_wave_wait(event: usize) -> usize {
    lpt_flush_deferred_wakes();
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x1784d0` is the byte-verified wait the call named.
    let wait: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + WAVE_WAIT_RVA) };
    wait(event)
}

/// Replaces `0x43c407a: call 0x5930` (`SetEvent(worker[i].start_event)` on the
/// first parallel task of a batch). Defers worker wakeups until all parallel
/// tasks of the batch have been pushed into the ring queue.
pub(super) extern "system" fn lpt_defer_wake(event: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    if lpt_mode() == LptMode::Off || base == 0 {
        // SAFETY: `base + 0x5930` is the title's `SetEvent` wrapper.
        let set_event: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x5930) };
        return set_event(event);
    }
    // Never overwrite a previous wave before it has been woken.
    lpt_flush_deferred_wakes();
    let idx = LPT_PENDING_LEN.load(Ordering::Relaxed);
    if idx < 16 {
        LPT_PENDING_EVENTS[idx].store(event, Ordering::Relaxed);
        LPT_PENDING_LEN.store(idx + 1, Ordering::Release);
        1
    } else {
        // SAFETY: `base + 0x5930` is the title's `SetEvent` wrapper.
        let set_event: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + 0x5930) };
        set_event(event)
    }
}

/// Replaces `0x43c3b41: call 0x4e9b640` (`lock(queue_mutex)` at the start of
/// the NULL-sentinel flush loop). While holding the queue mutex (before any
/// worker has popped a task), reorders the queued parallel batch in-place
/// (without changing the GPU submission array order) and wakes the deferred
/// worker `start_event`s or leaves them for `lpt_wave_wait`.
pub(super) extern "system" fn lpt_lock_and_wake(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x4e9b640` is the queue mutex lock function.
    let lock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + QUEUE_LOCK_RVA) };
    let res = lock_fn(mutex);

    let pending = LPT_PENDING_LEN.load(Ordering::Acquire);
    if pending == 0 || base == 0 {
        return res;
    }
    // This counter is touched only under the same title queue mutex.
    let previous_pops = LPT_WAVE_POPS.load(Ordering::Relaxed);
    LPT_WAVE_POPS.store(0, Ordering::Relaxed);
    let credit_tracking = CREDIT_HOOKS_READY.load(Ordering::Relaxed);
    let fast = fast_pop_enabled() && lpt_dynamic_pop_enabled();
    let workers = wave_workers(pending, LPT_THREADS.load(Ordering::Relaxed));
    let reserve = fifo_reserve(workers, LIGHT_IN_FLIGHT.load(Ordering::Acquire) != 0, fifo_reserve_legacy());
    let (room, carried) = begin_wave_credits(
        &ACTIVE_DYN_HOISTED.0,
        &INITIAL_HOISTS,
        &WAVE_WORKERS,
        &WAVE_FIFO_RESERVE,
        previous_pops,
        workers,
        reserve,
        credit_tracking,
    );
    if fast {
        SEGMENT_BOUND.store(0, Ordering::Relaxed);
    }

    let split_3way = SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    let split_4way = SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
    let order = LightingOrder::current(split_3way, split_4way);
    let mode = lpt_mode();
    if mode != LptMode::Off && room > 0 {
        // SAFETY: we exclusively hold `queue_mutex` and workers have not yet been woken.
        unsafe {
            let ring = (base + 0x9C3_BA30) as *mut usize;
            let write_idx = ((base + 0x9C3_BE48) as *const u32).read_volatile() as usize;
            let read_idx = ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize;
            let count = ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize;

            if count > 1 && count <= 120 && (read_idx + count) % 128 == write_idx % 128 {
                let wave = unpinned_wave(count, carried, |j| ring.add((read_idx + 1 + j) & 127).read());
                // Only initialize the live prefix, usually a handful of entries.
                let mut scratch = [std::mem::MaybeUninit::uninit(); 128];
                let mut count = 0;
                let use_ema = matches!(mode, LptMode::Dynamic | LptMode::All);
                let (allow_dep, cap_hoist, dep_mode_name) = hoist_dep_cfg();
                let limit = initial_hoist_limit(mode, cap_hoist, room);
                let p11_split = P11_SPLIT_ACTIVE_THIS_FRAME.load(Ordering::Acquire);
                let mut dep_total = 0u32;
                let mut dep_neg = 0u32;
                let mut dep_zero = 0u32;
                let mut dep_pos = 0u32;
                let mut phases = [0usize; 128];
                for ptr in wave {
                    let weight: u32 = {
                        let phase = (ptr as *const usize).read();
                        phases[count] = phase;
                        if phase != 0 {
                            let dep_sem = (phase as *const usize).read();
                            let is_ready = if dep_sem == 0 {
                                true
                            } else {
                                dep_total += 1;
                                let sem_val = (*(dep_sem as *const AtomicI32)).load(Ordering::Acquire);
                                if sem_val < 0 {
                                    dep_neg += 1;
                                    allow_dep
                                } else if sem_val == 0 {
                                    dep_zero += 1;
                                    false
                                } else {
                                    dep_pos += 1;
                                    false
                                }
                            };
                            if is_ready {
                                let fn_ptr = ((phase + 0x08) as *const usize).read();
                                let pid = ((phase + 0x1C) as *const u32).read();
                                if phase == P11_B_PHASE.addr() && !P11_READY_FAST.load(Ordering::Acquire) {
                                    0
                                } else {
                                    let fn_rva = fn_ptr.wrapping_sub(base);
                                    let kind = phase_seed_kind(phase);
                                    recording_weight(kind, use_ema, pid, fn_rva)
                                }
                            } else {
                                0
                            }
                        } else {
                            0
                        }
                    };
                    scratch[count].write((ptr, weight, count as u8));
                    count += 1;
                }
                // SAFETY: count advances only after writing each consecutive slot.
                let tasks = scratch[..count].assume_init_mut();
                let reports = DEP_LOG_N.load(Ordering::Relaxed);
                if dep_total > 0 && reports < LAST_DEP_REPORT {
                    let n = reports + 1;
                    DEP_LOG_N.store(n, Ordering::Relaxed);
                    if matches!(n, 1 | 5 | 200 | LAST_DEP_REPORT) {
                        tracing::info!(
                            "subrender LPT dep_sem stats (wave {n}): count={count} dep_total={dep_total} neg={dep_neg} zero={dep_zero} pos={dep_pos} ready={dep_neg} p11_split={p11_split} mode={dep_mode_name} dyn_hoists={} unready_skips={}",
                            DYN_HOIST_COUNT.load(Ordering::Relaxed),
                            DYN_UNREADY_SKIP.load(Ordering::Relaxed),
                        );
                    }
                }

                let mut out: [usize; 128] = [0; 128];
                let initial = lpt_order_wave(tasks, &phases[..count], order.as_ref(), mode, limit, &mut out[..count]);
                grant_initial_credits(&ACTIVE_DYN_HOISTED.0, &INITIAL_HOISTS, initial as u32, credit_tracking);

                for j in 0..count {
                    if out[j] != tasks[j].0 {
                        ring.add((read_idx + 1 + carried + j) & 127).write(out[j]);
                    }
                }
            }
        }
    }

    lpt_wake_wave(base, pending);
    res
}

/// The unlock sites of the flush loop are hooked (`LARP_SUBRENDER_UNLOCK_WAKE`).
pub(super) static UNLOCK_WAKE_READY: AtomicBool = AtomicBool::new(false);

/// `LARP_SUBRENDER_UNLOCK_WAKE` (default on; `0`/`off`/`false`/`no` keeps
/// the wakes under `queue_mutex`): the deferred worker wakes fire after the
/// flush loop releases `queue_mutex` instead of while it still holds it,
/// where every woken worker first queued on that lock (from larp-more-better
/// v0.6.3, GPL-3.0-or-later).
pub(super) fn unlock_wake_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| default_on_flag(std::env::var("LARP_SUBRENDER_UNLOCK_WAKE").ok().as_deref()))
}

pub(crate) fn default_on_flag(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| ["0", "false", "off", "no"].iter().any(|o| v.eq_ignore_ascii_case(o)))
}

/// Where the fallback wakes of a wave fire: at the lock (the unlock hooks
/// are not in place) or at the unlock (`lpt_unlock_and_wake`). Exactly one
/// of the two drains each wave.
#[derive(Clone, Copy)]
pub(super) struct WakeAfterUnlock(pub(super) bool);

impl WakeAfterUnlock {
    pub(super) fn current() -> Self {
        Self(UNLOCK_WAKE_READY.load(Ordering::Acquire))
    }

    pub(super) fn at_lock(self, flush: impl FnOnce()) {
        if !self.0 {
            flush();
        }
    }
}

pub(super) fn release_then_flush<R>(release: impl FnOnce() -> R, flush: impl FnOnce()) -> R {
    let res = release();
    flush();
    res
}

/// Replaces `0x43c3b96` / `0x43c3c08: call 0x4e9b630` (`unlock(queue_mutex)`
/// at the end of the flush loop): the unlock, then the wakes deferred by
/// `lpt_defer_wake` (none pending is a no-op).
pub(super) extern "system" fn lpt_unlock_and_wake(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x4e9b630` is the queue mutex unlock function, called
    // from the site it was called from with its own argument.
    let unlock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + QUEUE_UNLOCK_RVA) };
    release_then_flush(|| unlock_fn(mutex), lpt_flush_pending_wakes)
}

/// Computes the ready status, whether it may be hoisted (`LARP_LPT_HOIST_DEP`
/// honored: with `off` a phase with a dependency semaphore is never hoisted),
/// and the EMA/seed weight (microseconds) for a queued phase object.
///
/// # Safety
/// `phase` is 0 or a live `RagePhase` whose `dep_sem` is 0 or a live semaphore.
#[inline]
pub(super) unsafe fn lpt_eval_phase(phase: usize, base: usize, use_ema: bool, weigh_blocked: bool, allow_dep: bool) -> (bool, bool, u32) {
    unsafe {
        if phase == 0 {
            return (true, true, 0);
        }
        let dep_sem = (phase as *const usize).read();
        let ready = (if dep_sem == 0 {
            true
        } else {
            (*(dep_sem as *const AtomicI32)).load(Ordering::Acquire) < 0
        }) && (phase != P11_B_PHASE.addr() || P11_READY_FAST.load(Ordering::Acquire));
        let hoistable = dep_hoistable(ready, dep_sem != 0, allow_dep);
        if !ready && !weigh_blocked {
            return (false, false, 0);
        }
        let fn_ptr = ((phase + 0x08) as *const usize).read();
        let pid = ((phase + 0x1C) as *const u32).read();
        let fn_rva = fn_ptr.wrapping_sub(base);
        let kind = phase_seed_kind(phase);
        let w = recording_weight(kind, use_ema, pid, fn_rva);
        (ready, hoistable, w)
    }
}

/// Replaces `0x43c42ac: call 0x4e9b640` (`lock(queue_mutex)` in the subrender worker pop loop).
/// While holding `queue_mutex`, if a heavy phase whose `dep_sem` was still unready at wave start
/// (e.g. RT BVH `phase=78`, `phase=67/69/76`, `phase=11`) has now become ready (`*dep_sem < 0`),
/// rotates it to the ring head so this worker pops it immediately instead of leaving it stranded
/// at the tail of FIFO. Keeps the wave's FIFO reserve (`fifo_reserve`: 2, or 1 on
/// 5-worker / lighting waves) draining strict FIFO (`hoist_room > 0`) and never
/// swaps across a NULL wave sentinel.
pub(super) extern "system" fn lpt_worker_lock_and_pick(mutex: usize) -> usize {
    let base = LPT_BASE.load(Ordering::Relaxed);
    // SAFETY: `base + 0x4e9b640` is the queue mutex lock function.
    let lock_fn: extern "system" fn(usize) -> usize = unsafe { std::mem::transmute(base + QUEUE_LOCK_RVA) };
    let res = lock_fn(mutex);

    if base == 0 || lpt_mode() == LptMode::Off || !CREDIT_HOOKS_READY.load(Ordering::Relaxed) {
        return res;
    }

    // SAFETY: we exclusively hold `queue_mutex` right before `0x43c42b1` pops `ring[(read_idx + 1) % 128]`.
    unsafe {
        let count = ((base + 0x9C3_BE50) as *const u32).read_volatile() as usize;
        if count == 0 {
            return res;
        }
        let read_idx = ((base + 0x9C3_BE4C) as *const u32).read_volatile() as usize;
        let ring = (base + 0x9C3_BA30) as *mut usize;
        let slot0 = (read_idx + 1) & 127;
        let head_ptr = ring.add(slot0).read();
        if head_ptr == 0 {
            return res;
        }

        let pop_idx = LPT_WAVE_POPS.load(Ordering::Relaxed);
        LPT_WAVE_POPS.store(pop_idx.wrapping_add(1), Ordering::Relaxed);
        match pop_credit(
            pop_idx,
            INITIAL_HOISTS.load(Ordering::Relaxed),
            WAVE_WORKERS.load(Ordering::Relaxed),
            WAVE_FIFO_RESERVE.load(Ordering::Relaxed),
            ACTIVE_DYN_HOISTED.0.load(Ordering::Acquire),
            count,
        ) {
            PopCredit::InheritInitial => {
                TLS_DYN_HOISTED.with(|c| c.set(true));
                return res;
            }
            PopCredit::Fifo => return res,
            PopCredit::MayHoist if !lpt_dynamic_pop_enabled() => return res,
            PopCredit::MayHoist => {}
        }

        let fast = fast_pop_enabled();
        let use_ema = matches!(lpt_mode(), LptMode::Dynamic | LptMode::All);
        let (allow_dep, _, _) = hoist_dep_cfg();
        let head_phase = (head_ptr as *const usize).read();
        let revision = WEIGHT_REVISION.0.load(Ordering::Acquire);
        // The head runs next either way: its real readiness decides whether
        // it is skipped, not whether it could itself have been hoisted.
        let (head_ready, _, head_w) = lpt_eval_phase(head_phase, base, use_ema, fast, allow_dep);
        let order = LightingOrder::current(
            SPLIT_3WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire),
            SPLIT_4WAY_ACTIVE_THIS_FRAME.load(Ordering::Acquire),
        );
        let write_idx = ((base + 0x9C3_BE48) as *const u32).read_volatile() as u64 & 127;
        let stamp = (revision / EMA_WRITE_DONE) << 7 | write_idx;
        let stable_bound = fast && revision.is_multiple_of(EMA_WRITE_DONE) && stamp < (1 << 34);
        if stable_bound
            && head_ready
            && order.is_none()
            && let Some(bound) = segment_prefix_bound(SEGMENT_BOUND.load(Ordering::Relaxed), stamp, slot0)
            && (bound < DYN_HEAVY_US || bound <= head_w)
            && revision == WEIGHT_REVISION.0.load(Ordering::Acquire)
        {
            return res;
        }

        let mut tail = TailPick::default();
        let mut segment_end = (slot0 + count) & 127;
        let mut producer_j = None;
        let mut a1_j = None;
        for j in 1..count {
            let ptr = ring.add((read_idx + 1 + j) & 127).read();
            if ptr == 0 {
                segment_end = (slot0 + j) & 127;
                break;
            }
            let phase = (ptr as *const usize).read();
            let (_, hoistable, w) = lpt_eval_phase(phase, base, use_ema, fast, allow_dep);
            tail.consider(j, phase, hoistable, w);
            if hoistable && order.as_ref().is_some_and(|order| phase == order.producer) {
                producer_j = Some(j);
            }
            if hoistable && order.as_ref().is_some_and(|order| order.a1 == Some(phase)) {
                a1_j = Some(j);
            }
        }
        let mut best_j = tail.index;
        if head_ready && (tail.weight < DYN_HEAVY_US || tail.weight <= head_w) {
            best_j = 0;
        }
        if let Some(order) = order {
            best_j = order.worker_pick(head_ready.then_some(head_phase), tail.phase, best_j, producer_j, a1_j);
        }
        if stable_bound
            && revision == WEIGHT_REVISION.0.load(Ordering::Acquire)
            && let Ok(bound) = u16::try_from(tail.remaining_bound(best_j, head_w))
        {
            // A later pop must still be inside the same scanned segment.
            let packed = stamp << 30 | (slot0 as u64) << 23 | (segment_end as u64) << 16 | u64::from(bound);
            SEGMENT_BOUND.store(packed, Ordering::Relaxed);
        }

        if best_j > 0 {
            let best_ptr = ring.add((read_idx + 1 + best_j) & 127).read();
            // Rotate ring[0..=best_j] right by 1 so all remaining tasks preserve exact FIFO order.
            for k in (1..=best_j).rev() {
                let src = (read_idx + 1 + k - 1) & 127;
                let dst = (read_idx + 1 + k) & 127;
                ring.add(dst).write(ring.add(src).read());
            }
            ring.add(slot0).write(best_ptr);
            ACTIVE_DYN_HOISTED.0.fetch_add(1, Ordering::AcqRel);
            TLS_DYN_HOISTED.with(|c| c.set(true));
            if DEP_LOG_N.load(Ordering::Relaxed) < LAST_DEP_REPORT {
                let counter = if head_ready { &DYN_HOIST_COUNT } else { &DYN_UNREADY_SKIP };
                counter.store(counter.load(Ordering::Relaxed).wrapping_add(1), Ordering::Relaxed);
            }
        }
    }
    res
}
