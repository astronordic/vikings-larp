//! The pass over the view heap that makes the slots a draw may read.

use super::*;

impl Drop for PassRun<'_> {
    fn drop(&mut self) {
        // Still set here only where the pass unwound, or for a turn found
        // done under the lock (0 already).
        if self.gate.current.swap(0, Ordering::SeqCst) != 0 {
            wake_heap_pass_helpers();
        }
        if self.claimed {
            self.gate.claimed.store(0, Ordering::Release);
        }
    }
}

impl PassRun<'_> {
    pub(super) fn finish(self) {
        self.gate.completed.store(self.stamp, Ordering::SeqCst);
        self.gate.current.store(0, Ordering::SeqCst);
        wake_heap_pass_helpers();
    }
}

/// Threads in [`HeapPassPool::help`].
pub(super) static HEAP_PASS_HELPERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// No pass runs any more: who waits for a share of it goes on. (With nobody
/// there the pool is not asked for, so none is made for it.)
pub(super) fn wake_heap_pass_helpers() {
    if HEAP_PASS_HELPERS.load(Ordering::SeqCst) != 0 {
        heap_pass_pool().helpers_look();
    }
}

pub(super) static HEAP_PASS: HeapPassGate = HeapPassGate::new();
/// Heap passes owed instead of waited for, and the settles at list close
/// that had to wait (with their microseconds).
pub(crate) static HEAP_PASS_OWED: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_PASS_SETTLE_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_PASS_SETTLE_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of those settles, the ones that did a share of the pass meanwhile.
pub(crate) static HEAP_PASS_HELPED: AtomicU64 = AtomicU64::new(0);

/// `LARP_HEAP_PASS_HELP` (default on; `0`/`off`/`false` only waits): a list
/// part that must wait for another's heap pass before it closes works on the
/// pass until it is done ([`HeapPassPool::help`]). Up to seven recording
/// threads stood still for the 17 to 84 ms of a pass over many slots.
pub(super) fn heap_pass_help() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_HEAP_PASS_HELP"))
}

/// `LARP_HEAP_PASS_DEFER_WAIT` (default on; `0`/`off`/`false` waits for a
/// running pass at the bind, as before).
pub(super) fn defer_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_HEAP_PASS_DEFER_WAIT"))
}

#[cfg(test)]
pub(super) mod heap_pass_tests {
    use super::{HeapPassGate, Ordering, PassRun, PassTurn};
    use std::sync::Barrier;

    fn start(gate: &HeapPassGate, stamp: u64) -> PassRun<'_> {
        let PassTurn::Run(pass) = gate.turn(stamp, true) else { panic!("pass already complete") };
        pass
    }

    #[test]
    fn atomic_heap_pass_claim_expires_on_finish_and_abandonment() {
        let gate = HeapPassGate::new();
        for finish in [false, true] {
            let PassTurn::Run(owner) = gate.turn(42, false) else { panic!("missing owner") };
            if crate::perf_flags::heap_pass_claim() {
                assert_eq!(gate.claimed.load(Ordering::Acquire), 42);
            }
            assert!(matches!(gate.turn(42, false), PassTurn::Owed));
            if finish { owner.finish() } else { drop(owner) }
            assert_eq!(gate.claimed.load(Ordering::Acquire), 0);
        }
        assert!(matches!(gate.turn(42, false), PassTurn::Done));
    }

    #[test]
    fn a_running_pass_is_owed_not_waited_for() {
        let gate = HeapPassGate::new();
        let owner = start(&gate, 1);
        assert!(matches!(gate.turn(1, false), PassTurn::Owed));
        assert_eq!(gate.completed.load(Ordering::Acquire), 0);
        owner.finish();
    }

    #[test]
    fn settle_waits_until_the_running_pass_finishes() {
        let gate = HeapPassGate::new();
        let ready = Barrier::new(2);
        std::thread::scope(|scope| {
            let owner = start(&gate, 7);
            let waiter = scope.spawn(|| {
                assert!(matches!(gate.turn(7, false), PassTurn::Owed));
                ready.wait();
                assert!(matches!(gate.turn(7, true), PassTurn::Done));
                assert_eq!(gate.completed.load(Ordering::Acquire), 7);
            });
            ready.wait();
            assert!(!waiter.is_finished());
            owner.finish();
        });
    }

    #[test]
    fn settle_runs_the_pass_an_unwound_owner_left() {
        let gate = HeapPassGate::new();
        let result = std::panic::catch_unwind(|| {
            let _owner = start(&gate, 5);
            assert!(matches!(gate.turn(5, false), PassTurn::Owed));
            panic!("owner unwound");
        });
        assert!(result.is_err());
        assert!(gate.running.is_poisoned());
        start(&gate, 5).finish();
        assert!(matches!(gate.turn(5, true), PassTurn::Done));
    }

    #[test]
    fn a_finished_stamp_is_never_run_again() {
        let gate = HeapPassGate::new();
        start(&gate, 7).finish();
        let _owner = start(&gate, 8);
        for stamp in 0..=7 {
            for wait in [false, true] {
                assert!(matches!(gate.turn(stamp, wait), PassTurn::Done));
            }
        }
    }

    #[test]
    fn an_older_running_pass_leaves_the_newer_stamp_to_the_settler() {
        let gate = HeapPassGate::new();
        let owner = start(&gate, 3);
        assert!(matches!(gate.turn(4, false), PassTurn::Owed));
        assert_eq!(gate.current.load(Ordering::Acquire), 3);
        owner.finish();
        // Nobody runs the newer one: the settler must see that at once.
        assert_eq!(gate.current.load(Ordering::Acquire), 0);
        start(&gate, 4).finish();
        assert_eq!(gate.completed.load(Ordering::Acquire), 4);
        drop(start(&gate, 5));
        assert_eq!(gate.current.load(Ordering::Acquire), 0);
    }

    #[test]
    fn an_unfinished_pass_is_not_published_on_drop() {
        let gate = HeapPassGate::new();
        drop(start(&gate, 1));
        let PassTurn::Run(pass) = gate.turn(1, false) else { panic!("unfinished stamp lost") };
        pass.finish();
        assert_eq!(gate.completed.load(Ordering::Acquire), 1);
    }

    #[test]
    fn eight_recorders_run_each_stamp_once() {
        use std::sync::atomic::AtomicUsize;
        let gate = HeapPassGate::new();
        let runs: Vec<_> = (0..10_000).map(|_| AtomicUsize::new(0)).collect();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for (i, count) in runs.iter().enumerate() {
                        let stamp = i as u64 + 1;
                        let turn = match gate.turn(stamp, false) {
                            PassTurn::Owed => gate.turn(stamp, true),
                            other => other,
                        };
                        match turn {
                            PassTurn::Run(pass) => {
                                count.fetch_add(1, Ordering::Relaxed);
                                pass.finish();
                            }
                            PassTurn::Done => {}
                            PassTurn::Owed => panic!("unsettled debt"),
                        }
                        assert!(gate.completed.load(Ordering::Acquire) >= stamp);
                    }
                });
            }
        });
        assert!(runs.iter().all(|n| n.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn an_owing_state_resets_its_debt() {
        let mut state = Box::<super::State>::default();
        state.heap_pass_owed = 9;
        state.heap_pass_heap = 0x1234;
        state.clear();
        assert_eq!((state.heap_pass_owed, state.heap_pass_heap), (0, 0));
    }
}

/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
pub(super) const SWEEP_PASSES: usize = 16;

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies.
pub(super) static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    // A title heap made later at the same address must not be taken for
    // this one by a list's remembered tables ([`HeapTable::fast`]).
    HEAP_TABLES_EPOCH.fetch_add(1, Ordering::Release);
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// `LARP_OPT_FAST_HEAP_TABLES` (default on): [`State::heap_buffers`] and
/// [`State::view_shifts`] answer a list that asked about the same bound
/// heaps before without looking the heaps up. Adapted from
/// larp-more-better v0.6.1 (`draw.rs`, GPL-3.0-or-later).
/// Whether an env setting is one of the ways to turn a default-on gate off.
pub(super) fn setting_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
}

/// `LARP_FAST_HEAP_PASS` (default on; `0`, `off`, `false` or `no` turns it
/// off). Adapted from larp-more-better v0.6.3 (`draw.rs` `fast_heap_pass`,
/// GPL-3.0-or-later). On: [`State::heap_buffers_pass`] finds the slots a
/// change of host copies names through the bucketed watch index
/// ([`picks::WatchSlots::meeting`]) and leaves a slot whose view reads what
/// it read untouched ([`Picks::update`]). Off: every watch is tested against
/// the changes ([`picks::WatchSlots::meeting_linear`]) and every looked-at slot
/// is taken and put again, the pass of before, for comparison.
pub(super) fn fast_heap_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !setting_off(std::env::var("LARP_FAST_HEAP_PASS").ok().as_deref()))
}

/// Minimum named slot count before [`State::heap_buffers_pass`] fans out to
/// [`HeapPassPool`].
pub(super) const HEAP_PASS_MIN_PARALLEL: usize = 192;
/// Number of `slots` indices claimed per `fetch_add` by each thread.
pub(super) const HEAP_PASS_CHUNK: usize = 32;
/// Slots from which a pass keeps the three parts of [`Picks`] on three
/// threads: fewer take one thread less time than waking others does.
pub(super) const HEAP_PASS_KEEP_APART: usize = 4096;

pub(super) fn parse_parallel_heap_pass(value: Option<&str>) -> bool {
    !setting_off(value)
}

/// `LARP_PARALLEL_HEAP_PASS` (default on; `0`, `off`, `false` or `no` turns it
/// off back to serial).
pub(super) fn parallel_heap_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_parallel_heap_pass(std::env::var("LARP_PARALLEL_HEAP_PASS").ok().as_deref()))
}

pub(super) fn parse_heap_pass_trace_us(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0, |ms| (ms * 1000.0) as u64)
}

/// `LARP_HEAP_PASS_TRACE_MS` (default 0 / off): logs `heap_pass slow` when a
/// [`State::heap_buffers_pass`] takes at least this many milliseconds.
pub(super) fn heap_pass_trace_us() -> u64 {
    static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *US.get_or_init(|| parse_heap_pass_trace_us(std::env::var("LARP_HEAP_PASS_TRACE_MS").ok().as_deref()))
}

pub(super) fn log_slow_heap_pass(elapsed_us: u64, slots: usize, why: [u64; 5], all: bool, parallel: bool) {
    let trace_us = heap_pass_trace_us();
    if trace_us > 0 && elapsed_us >= trace_us {
        tracing::info!(
            ms = format_args!("{:.2}", elapsed_us as f64 / 1000.0),
            slots,
            written = why[0],
            released = why[1],
            changed = why[2],
            all,
            parallel,
            "heap_pass slow"
        );
    }
}

pub(super) fn heap_pass_worker_count() -> usize {
    let cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    (cpus / 3).clamp(3, 6)
}

#[derive(Clone, Copy)]
pub(super) struct PoolJob {
    pub(super) call: unsafe fn(*const ()),
    pub(super) data: *const (),
    pub(super) workers: usize,
}

// SAFETY: `HeapPassPool::map_chunks` builds `PoolJob` only from `F: Fn() + Sync`
// and waits until every active worker exits `call` (even on unwind) before
// returning and letting `data` go out of scope.
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

pub(super) struct DisjointMut<T>(pub(super) *mut T);

impl<T> DisjointMut<T> {
    #[inline]
    pub(super) fn ptr(&self) -> *mut T {
        self.0
    }
}

// SAFETY: `HeapPassPool::map_chunks` assigns disjoint `[start, end)` sub-ranges
// via `AtomicUsize::fetch_add` and joins all workers before releasing `&mut [T]`.
unsafe impl<T: Send> Send for DisjointMut<T> {}
unsafe impl<T: Send> Sync for DisjointMut<T> {}

pub(super) struct PoolState {
    pub(super) epoch: u64,
    pub(super) job: Option<PoolJob>,
    pub(super) active_workers: usize,
    pub(super) panicked: Option<Box<dyn std::any::Any + Send + 'static>>,
    #[cfg(test)]
    pub(super) stop: bool,
}

/// Persistent work-stealing thread pool used by [`State::heap_buffers_pass`].
pub(super) struct HeapPassPool {
    /// Serializes concurrent callers so at most one job occupies `state`.
    /// Lock order: `HEAP_PASS.running` -> `HEAP_PICKS` -> `dispatch` -> `state`.
    pub(super) dispatch: std::sync::Mutex<()>,
    pub(super) state: std::sync::Mutex<PoolState>,
    pub(super) work_cv: std::sync::Condvar,
    pub(super) done_cv: std::sync::Condvar,
    pub(super) workers: std::sync::atomic::AtomicUsize,
    /// Threads in [`HeapPassPool::help`] with no job to join yet.
    pub(super) helpers: std::sync::atomic::AtomicUsize,
}

impl HeapPassPool {
    pub(super) fn new(requested: usize) -> std::sync::Arc<Self> {
        let pool = std::sync::Arc::new(Self {
            dispatch: std::sync::Mutex::new(()),
            state: std::sync::Mutex::new(PoolState {
                epoch: 0,
                job: None,
                active_workers: 0,
                panicked: None,
                #[cfg(test)]
                stop: false,
            }),
            work_cv: std::sync::Condvar::new(),
            done_cv: std::sync::Condvar::new(),
            workers: std::sync::atomic::AtomicUsize::new(0),
            helpers: std::sync::atomic::AtomicUsize::new(0),
        });
        let mut spawned = 0usize;
        for id in 0..requested {
            let shared = std::sync::Arc::clone(&pool);
            let built = std::thread::Builder::new()
                .name(format!("larp-heap-pass-{spawned}"))
                .spawn(move || shared.worker_loop(spawned));
            if built.is_ok() {
                spawned += 1;
            } else {
                tracing::warn!(worker = id, "heap_pass: failed to spawn worker thread");
            }
        }
        pool.workers.store(spawned, Ordering::Release);
        pool
    }

    pub(super) fn worker_loop(&self, worker_id: usize) {
        {
            use windows_sys::Win32::System::Threading::{
                GetCurrentThread, SetThreadInformation, SetThreadPriority, ThreadPowerThrottling,
                THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_ABOVE_NORMAL,
            };
            // Keep parallel heap-pass workers off EcoQoS and above normal so a
            // preempted worker never stalls the owner and every closing list.
            unsafe {
                let thread = GetCurrentThread();
                let _ = SetThreadPriority(thread, THREAD_PRIORITY_ABOVE_NORMAL);
                let mut throttle = THREAD_POWER_THROTTLING_STATE {
                    Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
                    ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                    StateMask: 0,
                };
                let _ = SetThreadInformation(
                    thread,
                    ThreadPowerThrottling,
                    std::ptr::addr_of_mut!(throttle).cast(),
                    std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
                );
            }
        }
        let mut seen_epoch = 0u64;
        loop {
            let (epoch, job) = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    #[cfg(test)]
                    if state.stop {
                        return;
                    }
                    if state.epoch != seen_epoch && state.job.is_some() {
                        break;
                    }
                    state = self.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                let job = state.job.expect("checked Some above");
                (state.epoch, job)
            };
            seen_epoch = epoch;
            if worker_id >= job.workers {
                continue;
            }
            self.take_part(job);
        }
    }

    /// Runs `job` on this thread, which `active_workers` counts already.
    pub(super) fn take_part(&self, job: PoolJob) {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `job.data` remains valid until `active_workers` reaches 0
            // and `WaitGuard::drop` clears `state.job`.
            unsafe { (job.call)(job.data) };
        }));
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(payload) = result
            && state.panicked.is_none()
        {
            state.panicked = Some(payload);
        }
        state.active_workers -= 1;
        if state.active_workers == 0 {
            self.done_cv.notify_one();
        }
    }

    /// For a thread that can only wait for the pass another thread runs:
    /// joins its job, waiting for the job to start if it has not, until the
    /// job has no chunk left to give. False if `done` came first, or no job
    /// did within a few looks (a pass of few slots starts none; one given up
    /// tells nobody). The caller waits for the pass itself either way.
    pub(super) fn help(&self, done: impl Fn() -> bool) -> bool {
        const LOOKS: usize = 4;
        const LOOK: std::time::Duration = std::time::Duration::from_millis(5);
        let job = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.helpers.fetch_add(1, Ordering::SeqCst);
            HEAP_PASS_HELPERS.fetch_add(1, Ordering::SeqCst);
            let mut looks = 0;
            let job = loop {
                // Joined under the lock: `WaitGuard` clears the job only
                // under it and with nobody counted, so `data` is alive.
                if done() || looks == LOOKS {
                    break None;
                }
                if let Some(job) = state.job {
                    state.active_workers += 1;
                    break Some(job);
                }
                looks += 1;
                state = self.work_cv.wait_timeout(state, LOOK).unwrap_or_else(|e| e.into_inner()).0;
            };
            self.helpers.fetch_sub(1, Ordering::SeqCst);
            HEAP_PASS_HELPERS.fetch_sub(1, Ordering::SeqCst);
            job
        };
        let Some(job) = job else { return false };
        self.take_part(job);
        true
    }

    /// A pass is done: a thread that waits in [`HeapPassPool::help`] for its
    /// job looks again now.
    pub(super) fn helpers_look(&self) {
        if self.helpers.load(Ordering::SeqCst) != 0 {
            let _state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.work_cv.notify_all();
        }
    }

    /// Runs `work(idx, &mut ctx)` for every `idx` in `0..len` across the owner
    /// thread and up to `self.workers` pool workers, stealing chunks of
    /// `chunk_size` via `AtomicUsize::fetch_add` and writing each result into
    /// its disjoint slot `out[idx]`. Returns `true` when at least one worker
    /// participated.
    pub(super) fn map_chunks<T: Send, G>(
        &self,
        len: usize,
        chunk_size: usize,
        out: &mut [T],
        init: impl Fn() -> G + Sync,
        work: impl Fn(usize, &mut G) -> T + Sync,
    ) -> bool {
        assert!(len <= out.len());
        assert!(chunk_size > 0);
        if len == 0 {
            return false;
        }
        let workers = self.workers.load(Ordering::Acquire);
        let chunks = len.div_ceil(chunk_size);
        let use_workers = workers.min(chunks.saturating_sub(1));
        if use_workers == 0 {
            let mut ctx = init();
            for (i, dst) in out[..len].iter_mut().enumerate() {
                *dst = work(i, &mut ctx);
            }
            return false;
        }
        let _dispatch = self.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let base = DisjointMut(out.as_mut_ptr());
        let run_thread = || {
            let mut ctx = init();
            loop {
                let start = next.fetch_add(chunk_size, Ordering::Relaxed);
                if start >= len {
                    break;
                }
                let end = (start + chunk_size).min(len);
                // SAFETY: `fetch_add` assigns strictly disjoint `[start, end)`
                // ranges inside `0..len <= out.len()`, and `out` is not touched
                // again directly until `WaitGuard` observes `active_workers == 0`.
                let slice = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(start), end - start) };
                for (offset, dst) in slice.iter_mut().enumerate() {
                    *dst = work(start + offset, &mut ctx);
                }
            }
        };
        fn make_job<F: Fn() + Sync>(f: &F, workers: usize) -> PoolJob {
            unsafe fn call<F: Fn() + Sync>(data: *const ()) {
                // SAFETY: `WaitGuard` guarantees `data` stays alive until every
                // active worker finishes executing `call`.
                unsafe { (&*data.cast::<F>())() };
            }
            PoolJob { call: call::<F>, data: std::ptr::from_ref(f).cast::<()>(), workers }
        }
        struct WaitGuard<'a>(&'a HeapPassPool);
        impl Drop for WaitGuard<'_> {
            fn drop(&mut self) {
                let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
                while state.active_workers > 0 {
                    state = self.0.done_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                }
                state.job = None;
            }
        }
        let run_ref = &run_thread;
        let guard = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.panicked = None;
            state.active_workers = use_workers;
            state.job = Some(make_job(run_ref, use_workers));
            state.epoch = state.epoch.wrapping_add(1);
            self.work_cv.notify_all();
            WaitGuard(self)
        };
        let owner_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run_ref));
        drop(guard);
        let worker_panic = self.state.lock().unwrap_or_else(|e| e.into_inner()).panicked.take();
        if let Err(payload) = owner_result {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            std::panic::resume_unwind(payload);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn shutdown(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stop = true;
        self.work_cv.notify_all();
    }
}

pub(super) fn heap_pass_pool() -> &'static HeapPassPool {
    static POOL: std::sync::OnceLock<std::sync::Arc<HeapPassPool>> = std::sync::OnceLock::new();
    POOL.get_or_init(|| HeapPassPool::new(heap_pass_worker_count())).as_ref()
}

pub(super) fn resolve_heap_slot(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    handle: Option<u64>,
    view: Option<View>,
    watched: Option<crate::descriptor::host::WatchedBufferCopy>,
) -> Option<Picked<crate::shadow::Shadow>> {
    match (&view, handle) {
        (Some(view), Some(handle)) => {
            // The copy the slot shows (`buffer_copy`), not the one
            // the view's range alone would find.
            watched
                .or_else(|| crate::descriptor::host::buffer_copy_watched(view).ok().flatten())
                .map(|(found, watch)| {
                let copy = found.map(|(shadow, address, len)| {
                    #[cfg(feature = "diagnostics")]
                    if host.shows(index, &shadow.buffer) == Some(false) {
                        HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = (host, index);
                    (shadow.shared(), address, address + len)
                });
                Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
            })
        }
        _ => None,
    }
}

/// What a [`State::heap_buffers_pass`] makes ready.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeapPassScope {
    /// Every copy the heap's buffer views read (unwatched memory among
    /// them, refreshed every frame).
    Full,
    /// Only the copies of the slots named since the last pass: the catch-up
    /// of a list whose full pass was recorded ahead at Present
    /// (`LARP_HEAP_AHEAD=hybrid`), for what the title wrote after it.
    Delta,
}

/// Whether a held copy's read by the heap pass is noted
/// (`Shadow::note_owned_use`).
pub(super) fn heap_pass_needs_owned_use(shadow: &crate::shadow::Shadow) -> bool {
    cfg!(feature = "diagnostics") || shadow.fed() || shadow.has_uploaded()
}

/// `LARP_HEAP_HELD_SNAP` (default on; `0`, `off`, `false` or `no` turns it
/// off). Adapted from larp-more-better v0.6.3 (`draw.rs`
/// `heap_held_snap_enabled` / `Picks::held_snapshot`, GPL-3.0-or-later; its
/// list-side `HeapHeldSet` lives in `host.rs` and is not ported here): the
/// pass's copies sorted once per change of the span set into those a list
/// only holds (with whether their use is noted) and those it refreshes
/// ([`HeldSplit`]), a copy-on-write snapshot shared by every pass until the
/// set changes, instead of classifying 6,000+ copies at every pass.
pub(super) fn heap_held_snap_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !setting_off(std::env::var("LARP_HEAP_HELD_SNAP").ok().as_deref()))
}

/// What the heap pass does with one host copy of [`Picks::spans`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HoldKind {
    /// The list only holds it (`Shadow::only_held`); `note`: its use is
    /// noted after the batch (`Shadow::note_owned_use`).
    Held { note: bool },
    /// Brought up to date over its span.
    Refreshed,
}

/// The published spans of [`Picks`] sorted by [`HoldKind`] (`LARP_HEAP_HELD_SNAP`).
pub(super) struct HeldSplit<T> {
    /// Copies the list only holds, and whether their use is noted.
    pub(super) held: Vec<(std::sync::Arc<T>, u64, u64, bool)>,
    /// Copies brought up to date over `[from, to)`.
    pub(super) refreshed: Vec<(std::sync::Arc<T>, u64, u64)>,
}

impl<T> HeldSplit<T> {
    pub(super) fn of(spans: &[(std::sync::Arc<T>, u64, u64)], kind: impl Fn(&T) -> HoldKind) -> Self {
        let mut held = Vec::new();
        let mut refreshed = Vec::with_capacity(spans.len());
        for (copy, from, to) in spans {
            match kind(copy) {
                HoldKind::Held { note } => held.push((copy.clone(), *from, *to, note)),
                HoldKind::Refreshed => refreshed.push((copy.clone(), *from, *to)),
            }
        }
        Self { held, refreshed }
    }
}

pub(super) fn fast_heap_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_OPT_FAST_HEAP_TABLES"))
}

/// Moves on whenever a title descriptor heap goes ([`forget_heap`]).
pub(super) static HEAP_TABLES_EPOCH: AtomicU64 = AtomicU64::new(0);

/// What [`State::heap_buffers`] or [`State::view_shifts`] last answered a
/// list: its id, the title heaps bound then, the table's GPU address, and
/// the [`HEAP_TABLES_EPOCH`] then.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct HeapTable {
    pub(super) list: u64,
    pub(super) heaps: [usize; 2],
    pub(super) gpu: u64,
    pub(super) epoch: u64,
}

impl HeapTable {
    pub(super) fn new(list: u64, heaps: [usize; 2], gpu: u64) -> Self {
        Self { list, heaps, gpu, epoch: HEAP_TABLES_EPOCH.load(Ordering::Acquire) }
    }

    /// The table, if this list asked about these heaps and no heap went since.
    pub(super) fn fast(&self, list: u64, heaps: [usize; 2]) -> Option<u64> {
        self.fast_at(list, heaps, HEAP_TABLES_EPOCH.load(Ordering::Acquire), fast_heap_tables())
    }

    pub(super) fn fast_at(&self, list: u64, heaps: [usize; 2], epoch: u64, on: bool) -> Option<u64> {
        (on && self.gpu != 0 && self.list == list && self.heaps == heaps && self.epoch == epoch).then_some(self.gpu)
    }

    /// Whether this list already asked about the table at `gpu`.
    pub(super) fn asked(&self, list: u64, gpu: u64) -> bool {
        self.gpu == gpu && self.list == list
    }
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
pub(super) fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

/// `ranges` in order, those that meet joined.
pub(super) fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    // Reuse the change snapshot under the heap lock. Write each span
    // only when complete, always behind the next unread range.
    let Some(&(mut start, mut end)) = ranges.first() else {
        return ranges;
    };
    let mut kept = 0;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= end {
            end = end.max(to);
        } else {
            ranges[kept] = (start, end);
            kept += 1;
            (start, end) = (from, to);
        }
    }
    ranges[kept] = (start, end);
    ranges.truncate(kept + 1);
    ranges
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
pub(super) fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
pub(super) static DROPPED: AtomicU64 = AtomicU64::new(0);

/// A draw or dispatch the list layer drops before it reaches a [`State`] (an indirect mesh
/// dispatch, the y and z groups of a mesh dispatch): counted with the rest, so a frame missing
/// it never reads as complete (from BuildWatch).
pub(crate) fn note_dropped() {
    DROPPED.fetch_add(1, Ordering::Relaxed);
}

/// `LARP_CULL_TRACE`: a draw not run on the host, by whether its host
/// pipeline is made yet (a peek: it queues and waits for nothing).
#[inline]
pub(super) fn trace_dropped(pipeline: usize) {
    if crate::culltrace::on() {
        crate::culltrace::note(if crate::pipeline::peek_host_pipeline(pipeline as This).is_none() {
            crate::culltrace::Why::NoPipeline
        } else {
            crate::culltrace::Why::Other
        });
    }
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
pub(super) fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if FRAME_LEN.load(Ordering::Acquire) != 0
        && let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut()
    {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
pub(crate) fn dispatched() -> u64 {
    DRAW_COUNTERS.iter().map(|s| s.dispatched.load(Ordering::Relaxed)).sum()
}

/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
pub(super) fn root_view(list: &HostList, memo: &mut Memo, address: u64, size: u64) -> Lookup<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return Ok(crate::shadow::zeros());
    }
    let Some(shadow) = memo.find_ref(address, 1, Asker::RootCbv)? else {
        return Ok(None);
    };
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    // Who asks: with the engine's size, it is what the reader may read.
    let ask = if size != 0 { Ask::sized(Who::RootCbv, size) } else { Ask::sizeless(Who::RootCbv) };
    if gpu % 256 == 0 {
        shadow.refresh(list, address, len, ask);
        return Ok(Some(gpu));
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        shadow.refresh(list, address, len, ask);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            inc_card_constants(6);
            return Ok(Some(gpu));
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let Some((gpu, to)) = list.scratch(len) else {
        return Ok(None);
    };
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Ok(Some(gpu))
}

/// The user-data dword `USER_VIEW_BIAS` of the root view at `slot` of
/// `roots`: the bytes it begins past 16 in the host copy `find` gives for
/// its address (`State::root_uav`, `State::root_srv`), or in a block
/// of `blocks` the list handed out (on 16 bytes in title memory and in the
/// list's upload memory alike).
/// shortcut: found again here, not taken from the list's slot.
pub(super) fn view_bias(
    roots: &[Root],
    blocks: &[UploadBlock],
    slot: u8,
    bias_of: impl FnOnce(u64) -> Lookup<u32>,
) -> Result<u32, UploadUnavailable> {
    let Some(&Root::View(address, _)) = roots.get(usize::from(slot)) else {
        return Ok(0);
    };
    if blocks.iter().any(|b| b.start <= address && address - b.start < b.len) {
        return Ok((address & 15) as u32);
    }
    Ok(bias_of(address)?.unwrap_or(0))
}
