//! Draws and dispatches counted, and when the title drew its world.

use super::*;

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
pub(super) fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::peek_host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Cache-line-padded per-thread counter shards so concurrent `larp-list-*`
/// worker threads never ping-pong a shared cache line on every draw/dispatch.
pub(super) const DRAW_COUNTER_SHARDS: usize = 16;

#[repr(align(128))]
pub(super) struct DrawCounterShard {
    pub(super) drawn: AtomicU64,
    pub(super) dispatched: AtomicU64,
    #[cfg(feature = "diagnostics")]
    pub(super) failures: [[AtomicU64; 4]; 2],
}

impl DrawCounterShard {
    pub(super) const fn new() -> Self {
        Self {
            drawn: AtomicU64::new(0),
            dispatched: AtomicU64::new(0),
            #[cfg(feature = "diagnostics")]
            failures: [const { [const { AtomicU64::new(0) }; 4] }; 2],
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn failed(&self, path: PrepPath, step: PrepFailure) {
        self.failures[path as usize][step as usize].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) static DRAW_COUNTERS: [DrawCounterShard; DRAW_COUNTER_SHARDS] = [const { DrawCounterShard::new() }; DRAW_COUNTER_SHARDS];

#[inline]
pub(super) fn my_counter_shard() -> &'static DrawCounterShard {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static IDX: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    let idx = IDX.with(|c| {
        let mut v = c.get();
        if v == usize::MAX {
            v = NEXT.fetch_add(1, Ordering::Relaxed) & (DRAW_COUNTER_SHARDS - 1);
            c.set(v);
        }
        v
    });
    &DRAW_COUNTERS[idx]
}

#[inline]
pub(super) fn inc_drawn() {
    my_counter_shard().drawn.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn inc_dispatched() {
    my_counter_shard().dispatched.fetch_add(1, Ordering::Relaxed);
}

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAW_COUNTERS.iter().map(|s| s.drawn.load(Ordering::Relaxed)).sum()
}

/// The present thread classifies each frame once for capture and HDR.
/// Only the timestamp crosses to the settings thread. Zero means no world,
/// so a run starting at the epoch is stored as 1.
pub(super) struct WorldDraws {
    pub(super) last: AtomicU64,
    pub(super) since_ms: AtomicU64,
    pub(super) epoch: std::sync::OnceLock<std::time::Instant>,
}

impl WorldDraws {
    pub(super) const fn new() -> Self {
        Self {
            last: AtomicU64::new(0),
            since_ms: AtomicU64::new(0),
            epoch: std::sync::OnceLock::new(),
        }
    }

    pub(super) fn presented(&self, drawn: u64) -> bool {
        let frame_draws = drawn.saturating_sub(self.last.swap(drawn, Ordering::Relaxed));
        let world = frame_draws >= 500;
        if world != (self.since_ms.load(Ordering::Relaxed) != 0) {
            let stamp = if world {
                self.epoch.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1
            } else {
                0
            };
            self.since_ms.store(stamp, Ordering::Release);
        }
        world
    }

    pub(super) fn elapsed(&self) -> Option<std::time::Duration> {
        let start = self.since_ms.load(Ordering::Acquire).checked_sub(1)?;
        Some(self.epoch.get()?.elapsed().saturating_sub(std::time::Duration::from_millis(start)))
    }
}

pub(super) static WORLD: WorldDraws = WorldDraws::new();

/// Whether the latest present followed at least 500 host draws.
pub(crate) fn presented(drawn: u64) -> bool {
    crate::heapahead::kick();
    if matches!(transient_mode(), TransientMode::Probe) {
        static FRAMES: AtomicU64 = AtomicU64::new(0);
        if FRAMES.fetch_add(1, Ordering::Relaxed) % 120 == 119 {
            let hits = TRANSIENT_TABLE_HITS.swap(0, Ordering::Relaxed);
            let misses = TRANSIENT_TABLE_MISSES.swap(0, Ordering::Relaxed);
            let backoffs = TRANSIENT_TABLE_BACKOFFS.swap(0, Ordering::Relaxed);
            let rate = 100.0 * hits as f64 / (hits + misses).max(1) as f64;
            tracing::info!("transient tables: hits={hits} misses={misses} repeat={rate:.2}% backoffs={backoffs}");
        }
    }
    WORLD.presented(drawn)
}

/// How long the title has drawn its world continuously, excluding menus and loading.
pub fn world_drawn_for() -> Option<std::time::Duration> {
    WORLD.elapsed()
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
pub(super) static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
#[cfg(feature = "diagnostics")]
pub(super) static FRAME_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
pub(super) const FRAME_LIMIT: usize = 256;

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let traces = std::mem::take(&mut *frame);
    FRAME_LEN.store(0, Ordering::Release);
    traces
}

/// Count at the failed step, since a missing pipeline can finish before
/// note_drop checks it. These observations overlap the detailed reasons.
/// Skip/builder exits and list-level indirect rejections are not observed.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(super) enum PrepPath {
    Direct,
    Indirect,
}

#[cfg(feature = "diagnostics")]
pub(super) enum PrepFailure {
    Pipeline,
    Bind,
    Geometry,
    /// Direct graphics kind/rectangle rejection, or indirect checks before binding.
    Setup,
}

#[cfg(feature = "diagnostics")]
impl PrepPath {
    pub(super) fn take(self, shards: &[DrawCounterShard]) -> [u64; 4] {
        std::array::from_fn(|step| {
            shards.iter().map(|s| s.failures[self as usize][step].swap(0, Ordering::Relaxed)).sum()
        })
    }
}

/// Direct draws, mesh dispatches and dispatches counted as dropped since
/// the last call. The stage counters also observe indirect execution.
pub(crate) fn take_dropped() -> u64 {
    let dropped = DROPPED.swap(0, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let direct = PrepPath::Direct.take(&DRAW_COUNTERS);
        let indirect = PrepPath::Indirect.take(&DRAW_COUNTERS);
        if direct != [0; 4] || indirect != [0; 4] {
            let [direct_pipeline, direct_bind, direct_geometry, direct_setup] = direct;
            let [indirect_pipeline, indirect_bind, indirect_geometry, indirect_setup] = indirect;
            tracing::debug!(
                direct_pipeline, direct_bind, direct_geometry, direct_setup,
                indirect_pipeline, indirect_bind, indirect_geometry, indirect_setup,
                "draw preparation: observed failures this interval"
            );
        }
    }
    dropped
}

/// Draws and dispatches dropped since the last [`take_dropped`].
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// A root UAV's dynamic slot in a list, and the host copy it shows.
pub(super) type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
pub(super) static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
// Heap pass gate: ported from VODKA v0.7.7 976bcc1 ("defer heap-pass wait
// to list close"), GPL-3.0-or-later; Copyright (C) skuzadev and VODKA
// contributors.

/// A list may keep recording behind a running pass, but cannot close until
/// a pass at least as recent has published all its descriptor and refresh
/// work.
pub(crate) struct HeapPassGate {
    pub(super) claimed: AtomicU64,
    pub(super) completed: AtomicU64,
    pub(super) running: std::sync::Mutex<()>,
    /// The stamp of the pass that runs now, 0 while none does: a list part
    /// that owes one looks for work in it only then.
    pub(super) current: AtomicU64,
}

pub(crate) enum PassTurn<'a> {
    Done,
    Owed,
    Run(PassRun<'a>),
}

pub(crate) struct PassRun<'a> {
    pub(super) gate: &'a HeapPassGate,
    pub(super) stamp: u64,
    pub(super) claimed: bool,
    pub(super) _lock: std::sync::MutexGuard<'a, ()>,
}

impl HeapPassGate {
    pub(super) const fn new() -> Self {
        Self { claimed: AtomicU64::new(0), completed: AtomicU64::new(0), running: std::sync::Mutex::new(()), current: AtomicU64::new(0) }
    }

    /// Whose turn the pass of `stamp` is: done already, owed (another
    /// list part runs one and `wait` is false), or this caller's.
    pub(super) fn turn(&self, stamp: u64, wait: bool) -> PassTurn<'_> {
        if self.completed.load(Ordering::Acquire) >= stamp {
            return PassTurn::Done;
        }
        // #5664. Losing recorders need no lock, but still owe the pass
        // until completion. A waiter always checks under the serialization
        // lock, so it can recover an abandoned claim after an unwind.
        let claim = crate::perf_flags::heap_pass_claim();
        let claimed = claim && !wait;
        if claimed && (self.claimed.load(Ordering::Acquire) != 0
            || self.claimed.compare_exchange(0, stamp, Ordering::AcqRel, Ordering::Acquire).is_err())
        {
            return PassTurn::Owed;
        }
        let guard = if wait {
            self.running.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            match self.running.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    if claimed {
                        self.claimed.store(0, Ordering::Release);
                    }
                    return PassTurn::Owed;
                }
            }
        };
        // The waiter can win the mutex between the claim and try_lock.
        // Only the owner of a successful CAS may clear the claim.
        let claimed = claimed || (claim && self.claimed.compare_exchange(
            0, stamp, Ordering::AcqRel, Ordering::Relaxed,
        ).is_ok());
        let run = PassRun { gate: self, stamp, claimed, _lock: guard };
        if self.completed.load(Ordering::Relaxed) >= stamp {
            return PassTurn::Done;
        }
        self.current.store(stamp, Ordering::SeqCst);
        PassTurn::Run(run)
    }
}
