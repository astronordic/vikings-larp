//! List calls that only write down their arguments (`LARP_DEFER_LISTS=1`);
//! what they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title's render workers spend most of their time inside our
//! translation of its list calls. An xperf at a heavy spot (12/07,
//! larp-r4-720p): six recording threads about 55% busy each, 72% of their
//! time inside larp and the driver below it, 28% in the title's own code;
//! the title's submitting thread hands them a phase of work and waits for
//! all of them (66% of its time), so the frame is that loop, while the rest
//! of a 36-thread processor sits idle. On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a
//! list of ours ([`Recording::back`]) the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), many
//! lists at a time. A submission waits until its lists are translated
//! (`crate::queue` takes the lists of ours in their place).
//!
//! The design is ReVictory's thin lists (`victory_gpu::list::thin`), made
//! for larp's lists without its line of submissions: the title's submitting
//! thread waits at its submission, and translates the list itself if no
//! thread of ours has begun it.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the console's card looks at when the list runs (descriptor heaps,
//! tables, constants, upload memory, indirect arguments) must stay as it is
//! until the list has run. What D3D12 reads at the call is copied at the
//! call: the arrays and structures passed, and the render target, depth and
//! clear views, whose slots may be written again right after. What the
//! title's thread told us just before the call (a table it filled,
//! `crate::tablefill::noted`; a root view's size, `crate::rootsize`) is
//! taken at the call. A rewrite of a global block's table, once a frame,
//! excludes draws taking snapshots of that table until the rewrite ends
//! ([`drain`]). The rewrite puts a null entry there for a moment.
//!
//! A method not written down here still works: its function reaches the
//! list through `with_state` / `recording_host`, which wait until the stream so
//! far is translated and give it the list of ours ([`for_external`]).
//!
//! `LARP_DEFER_LISTS=auto`: lists are written down, and whether threads of
//! ours or the title's own translate them is tried and chosen while the
//! title runs ([`adapt`]).
//!
//! Size translators against the frame CPU pool and yield to streaming bursts.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads (384:
/// the best of 128, 384, 1024 and 4096 at a heavy spot).
const CHUNK: usize = 384;

fn chunk() -> usize {
    CHUNK
}

/// Translating threads with a lock of their own of each table ([`LOCKS`]);
/// more share the last.
const MOST_THREADS: usize = 32;

/// Whether list calls are only written down (opt-in `LARP_DEFER_LISTS=1`, with a
/// host device).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_DEFER_LISTS").ok().map(|v| v.trim().to_ascii_lowercase());
        let auto = asked.as_deref() == Some("auto");
        // Default OFF in Tequila 0.5: a warm-cache A/B on a 5800X3D + RTX 4070
        // (2026-12-19) went from 29.8 to 11.9 hitches/min (141 thin_wait to 0),
        // pacing d95 27.1 to 15.7 ms, CPU prep 9.34 to 7.47 ms, peak VRAM -512 MB,
        // average FPS 25.85 to 26.00 (light scenes lose ~13%). Opt in with
        // `LARP_DEFER_LISTS=1`/`on`, or `auto`.
        let enabled = matches!(asked.as_deref(), Some("1" | "on" | "true" | "yes" | "auto"));
        if !enabled {
            return false;
        }
        // Asked for but no host device yet: said, so a tester does not take a run without it
        // for one with it (jfm1894 on #3863; every caller today comes after the device).
        if crate::host::host().is_none() {
            tracing::warn!(asked = asked.as_deref(), "LARP_DEFER_LISTS asked for before the host device was made: off for this run");
            return false;
        }
        let _ = AUTO.set(auto);
        start();
        true
    })
}

mod adapt;
mod cores;
mod trace;
use trace::RecordingTrace;

/// `LARP_DEFER_LISTS=auto` ([`adapt`]).
static AUTO: OnceLock<bool> = OnceLock::new();
/// Whether threads of ours translate what is handed over now (always with
/// `LARP_DEFER_LISTS=1`; as [`adapt`] decides with `auto`).
static DEFERRING: AtomicBool = AtomicBool::new(true);
static ADAPT: Mutex<Option<adapt::Adapt>> = Mutex::new(None);

fn deferring() -> bool {
    DEFERRING.load(Relaxed)
}

/// A frame the title presented (`crate::host`'s meter): with
/// `LARP_DEFER_LISTS=auto`, tells [`adapt`], which may switch who translates.
pub(crate) fn frame(now: std::time::Instant) {
    if !AUTO.get().copied().unwrap_or(false) {
        return;
    }
    let mut adapt = held(&ADAPT);
    let adapt = adapt.get_or_insert_with(|| {
        tracing::info!("deferred lists (auto): trying threads of ours and the title's own in turn");
        adapt::Adapt::new(now)
    });
    let verdict = adapt.frame(now, crate::draw::drawn());
    DEFERRING.store(adapt.defer(), Relaxed);
    if let Some(v) = verdict {
        tracing::info!(
            ours = v.defer,
            pairs = v.pairs,
            ours_better_in = v.wins,
            score_ours_over_titles = format_args!("{:.3}", v.ratio),
            "deferred lists (auto): {} translate for the next {} s",
            if v.defer { "threads of ours" } else { "the title's threads" },
            adapt::HOLD.as_secs(),
        );
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls COM `IUnknown::AddRef` (vtable slot 1) on a non-null object pointer.
///
/// # Safety
/// `ptr` must be null or point to a live COM `Object` whose vtable slot 1 is `AddRef`.
#[inline]
unsafe fn com_add_ref(ptr: This) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: every console/host COM object starts with a vtable pointer whose
    // slot 1 is `extern "system" fn(This) -> u32` (`AddRef`).
    let vtable = unsafe { (*ptr).table() };
    let add_ref: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(1)) };
    add_ref(ptr);
}

/// Calls COM `IUnknown::Release` (vtable slot 2) on a non-null object pointer.
///
/// # Safety
/// `ptr` must match a prior [`com_add_ref`] call on a live COM `Object`.
#[inline]
unsafe fn com_release(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(2)) };
    release(ptr);
}

fn release_refs(refs: impl IntoIterator<Item = usize>) {
    for ptr in refs {
        // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
        unsafe { com_release(ptr as This) };
    }
}

static EMPTY_LISTS_ELIDED: AtomicU64 = AtomicU64::new(0);

/// Title lists closed with only pure state recorded, never translated.
pub(crate) fn empty_lists_elided() -> u64 {
    EMPTY_LISTS_ELIDED.load(Relaxed)
}

const RETAIN_SLOTS: usize = 32;

/// Non-owning membership index. Pins move to Inner at each handover and
/// cannot be released while the front is still open. Never evict a key:
/// a collision or overflow must not acquire a second pin.
#[derive(Default)]
struct Retained {
    slots: [usize; RETAIN_SLOTS],
    overflow: Option<Box<crate::host::FastSet<usize>>>,
    overflow_active: bool,
}

impl Retained {
    #[inline]
    fn insert(&mut self, addr: usize) -> bool {
        debug_assert_ne!(addr, 0);
        if self.overflow_active {
            return self.overflow.as_mut().expect("active overflow set").insert(addr);
        }
        let start = addr >> 5;
        for i in 0..RETAIN_SLOTS {
            let slot = &mut self.slots[(start + i) & (RETAIN_SLOTS - 1)];
            if *slot == addr {
                return false;
            }
            if *slot == 0 {
                *slot = addr;
                return true;
            }
        }
        let set = self.overflow.get_or_insert_with(|| Box::new(crate::host::FastSet::default()));
        set.clear();
        set.extend(self.slots);
        set.insert(addr);
        self.overflow_active = true;
        true
    }

    #[inline]
    fn clear(&mut self) {
        self.slots = [0; RETAIN_SLOTS];
        self.overflow_active = false;
        if let Some(set) = &mut self.overflow {
            set.clear();
            if set.capacity() > 512 {
                self.overflow = None;
            }
        }
    }
}

/// What a title list keeps: the recording being written and its words not
/// handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    /// COM objects (`Pipeline`, `Resource`, `Heap`, `Signature`, ...) referenced
    /// by `words` that have been `AddRef`d on the title thread and will move
    /// into [`Recording`]'s `inner.refs` at [`Self::hand_over`].
    refs: Vec<usize>,
    retained: Retained,
    /// Any command whose translation could be observed outside this list.
    has_work: bool,
    /// Even a state-only prefix can have external work recorded on its back.
    handed_any: bool,
    closed: bool,
    submitted: bool,
    /// Blocks [`allocate_upload`] handed out while nothing was recorded (the
    /// list closed): kept until the next reset, as without the deferral.
    unrecorded: Vec<Vec<u8>>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Pins a COM object pointer (`Pipeline`, `Resource`, `Heap`, `Signature`, ...)
    /// until this recording finishes translating or drops, preventing UAF on
    /// `larp-list-*` translator threads if the title frees the object early.
    #[inline]
    fn retain(&mut self, ptr: This) {
        if self.closed || self.recording.is_none() || ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        if !self.retained.insert(addr) {
            return;
        }
        // SAFETY: title is actively passing this COM pointer into a list call.
        unsafe { com_add_ref(ptr) };
        self.refs.push(addr);
    }

    fn clear_refs(&mut self) {
        self.retained.clear();
        release_refs(self.refs.drain(..));
        if self.refs.capacity() > 512 {
            self.refs = Vec::new();
        }
    }

    /// Lets go of the recording there is: one never submitted is not run
    /// any further (its calls are passed over).
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        // Only this unfinished chunk is still ours. Handed-off chunks move
        // out of self.words and their uploads belong to the translator.
        discard_uploads(&self.words);
        self.words.clear();
        self.clear_refs();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        if self.words.capacity() == 0 {
            self.words = take_word_buf();
        }
        let recording = Arc::new(Recording::new(kind));
        self.recording = Some(recording);
        self.unrecorded.clear();
        self.has_work = false;
        self.handed_any = false;
        self.closed = false;
        self.submitted = false;
        self.retain(pipeline);
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.has_work |= !is_pure_state_op(op);
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.has_work |= !is_pure_state_op(op);
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        // Closed fronts will not record again until `begin()`; leave them empty
        // instead of holding a warm 5 KiB chunk buffer idle on every closed list.
        let words = if self.closed {
            std::mem::take(&mut self.words)
        } else {
            self.handed_any = true;
            std::mem::replace(&mut self.words, take_word_buf())
        };
        let word_count = words.len() as u64;
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push(words);
            inner.advance_by(&recording.handed_words, word_count);
            inner.advance(&recording.handed);
            // Keep the front's allocation warm. Membership spans chunks,
            // including pins that are now owned by the translator.
            inner.refs.append(&mut self.refs);
            let newly_scheduled = !std::mem::replace(&mut inner.scheduled, true);
            if newly_scheduled && let Some(t) = inner.trace_mut() {
                t.queued = Some(std::time::Instant::now());
            }
            newly_scheduled
        };
        if !schedule {
            // A thread (of ours, or the title's) is on it and takes this
            // chunk too, in order.
            return;
        }
        // Not deferring: translated here, at once, as without the deferral
        // ([`adapt`]). Not while this thread rewrites a global table: the
        // translation would wait for the rewrite it is inside. A whole list
        // of a few commands, handed over only at its close, is translated
        // here too ([`close_inline`]): its translation costs less than the
        // wake of a thread of ours, and it is not left behind larger lists
        // in [`READY`] for the submitter to wait on.
        if translate_inline(deferring(), REWRITING.get(), stream_pressure)
            || close_inline(tiny_at_close(), REWRITING.get(), self.closed && !self.handed_any, word_count)
        {
            recording.run_guarded();
            return;
        }
        let (wake, inline) = {
            let mut ready = held(&READY);
            if !self.closed
                && !REWRITING.get()
                && !recording.required.load(Acquire)
                && backpressure_active(ready.idle, ready.queue.len(), backlog_limit())
            {
                (0, true)
            } else {
                if recording.required.load(Acquire) {
                    mark_required_gen();
                    ready.queue.push_front(recording.clone());
                } else {
                    ready.queue.push_back(recording.clone());
                }
                // One enqueue adds at most one wake, even if background
                // work has stacked up behind the streaming cap.
                let needed = ready.queue.len().min(ready.waking + 1);
                (ready.reserve_wakes(needed), false)
            }
        };
        if inline {
            BACKPRESSURE_INLINE.fetch_add(1, Relaxed);
            recording.run_guarded();
            return;
        }
        wake_workers(wake);
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        let Some(recording) = &self.recording else { return };
        // Empty state-only lists (VODKA v0.7.7 `b96831a` B5, GPL-3.0-or-later):
        // nothing recorded could be seen outside the list and no chunk left
        // the front, so no list of ours is made, translated, reset or closed;
        // [`submitted`] leaves the null back out. RESET can emit a timestamp
        // even before the first title command. Decide before appending
        // CLOSE, which could itself fill the chunk.
        if !self.has_work && !self.handed_any && !larp_tracy::ON && !crate::cardzones::times() {
            recording.mark_empty_done();
            give_back_to([std::mem::take(&mut self.words)], &WORDS);
            self.clear_refs();
            EMPTY_LISTS_ELIDED.fetch_add(1, Relaxed);
            return;
        }
        // Zero arguments. Hand over once, without taking a replacement buffer.
        self.words.push(CLOSE);
        self.hand_over();
        self.clear_refs();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Pool> = Mutex::new(Pool::new());

/// The most bytes of streams [`WORDS`] keeps: a stream is usually made with
/// `chunk() + 256` words (5 KiB), so 1,024 of them are 5 MiB. Without a
/// ceiling in bytes, 1,024 streams grown to `16 * CHUNK` words would be kept
/// for good (48 MiB).
const POOL_BYTES: usize = 8 << 20;

/// Streams kept to use again, at most 1,024 and [`POOL_BYTES`].
struct Pool {
    streams: Vec<Vec<u64>>,
    bytes: usize,
}

impl Pool {
    const fn new() -> Self {
        Pool { streams: Vec::new(), bytes: 0 }
    }

    fn take(&mut self) -> Option<Vec<u64>> {
        let s = self.streams.pop()?;
        self.bytes -= s.capacity() * 8;
        Some(s)
    }

    /// Move a stream into the pool only if it fits.
    fn keep(&mut self, s: &mut Vec<u64>) {
        let bytes = s.capacity() * 8;
        if self.streams.len() < 1024 && s.capacity() <= 16 * CHUNK && self.bytes + bytes <= POOL_BYTES {
            s.clear();
            self.bytes += bytes;
            self.streams.push(std::mem::take(s));
        }
    }
}

/// Thread-local word-buffer cache so recording & translator threads recycle
/// 384-word chunks without hitting the global `WORDS` mutex on every hand-over.
const TLS_WORDS_MAX: usize = 8;
const TLS_WORDS_BATCH: usize = 4;

thread_local! {
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_word_buf() -> Vec<u64> {
    if let Ok(Some(buf)) = TLS_WORDS.try_with(|c| c.borrow_mut().pop()) {
        return buf;
    }
    let mut pulled = [const { None }; TLS_WORDS_BATCH];
    let mut n = 0;
    {
        let mut pool = held(&WORDS);
        while n < TLS_WORDS_BATCH {
            if let Some(s) = pool.take() {
                pulled[n] = Some(s);
                n += 1;
            } else {
                break;
            }
        }
    }
    if n == 0 {
        return Vec::with_capacity(chunk() + 256);
    }
    let first = pulled[0].take().unwrap();
    if n > 1 {
        let _ = TLS_WORDS.try_with(|c| {
            let mut local = c.borrow_mut();
            for slot in &mut pulled[1..n] {
                if let Some(s) = slot.take() {
                    local.push(s);
                }
            }
        });
    }
    first
}

fn give_back(streams: Vec<Vec<u64>>) {
    give_back_to(streams, &WORDS);
}

fn give_back_to(mut streams: impl AsMut<[Vec<u64>]>, pool: &Mutex<Pool>) {
    let streams = streams.as_mut();
    if streams.is_empty() {
        return;
    }
    let mut streams = streams.iter_mut();
    let kept_local = TLS_WORDS.try_with(|c| {
        let mut local = c.borrow_mut();
        while local.len() < TLS_WORDS_MAX {
            let Some(s) = streams.next() else { break };
            if s.capacity() <= 16 * CHUNK {
                s.clear();
                local.push(std::mem::take(s));
            }
        }
    });
    if kept_local.is_ok() && streams.len() != 0 {
        let mut words = held(pool);
        // Rejected buffers stay in the caller's storage until after unlocking.
        for s in streams {
            words.keep(s);
        }
    }
}

/// Ready queue plus sleeping-worker count under one mutex so `hand_over()` and
/// `promote_pending()` skip `WakeConditionVariable` when every worker is busy
/// without any lost-wakeup window.
struct ReadyQueue {
    queue: VecDeque<Arc<Recording>>,
    idle: usize,
    // Workers already notified but still counted as idle until they
    // reacquire READY. Re-promoting the same work needs no extra wake.
    waking: usize,
    early_large: EarlyLarge,
}

/// Shared by all workers, so even concurrent picks alternate under READY.
#[derive(Clone, Copy)]
enum EarlyLarge {
    Off,
    Scan,
    Front,
}

impl ReadyQueue {
    const fn new() -> Self {
        Self { queue: VecDeque::new(), idle: 0, waking: 0, early_large: EarlyLarge::Off }
    }

    /// Adapted from @Anon0ne (#3164). Only inspect atomics here: workers
    /// can already hold a recording's inner lock when they try READY.
    fn pick(&mut self, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
        if submitting || !by_size || matches!(self.early_large, EarlyLarge::Off) {
            return take_ready_global(&mut self.queue, submitting, by_size);
        }
        if matches!(self.early_large, EarlyLarge::Front) || self.queue.len() < 2 {
            self.early_large = EarlyLarge::Scan;
            return self.queue.pop_front();
        }

        let mut best = 0;
        let mut front = 0;
        let mut largest = 0;
        for (i, r) in self.queue.iter().take(8).enumerate() {
            if r.required.load(Acquire) || r.waiters.load(Acquire) != 0 {
                return self.queue.pop_front();
            }
            let words = r.remaining_work();
            if i == 0 {
                front = words;
            } else if words >= 1536 && words / 2 >= front && words > largest && !r.abandoned.load(Acquire) {
                best = i;
                largest = words;
            }
        }
        if best == 0 {
            return self.queue.pop_front();
        }
        self.early_large = EarlyLarge::Front;
        self.queue.remove(best)
    }

    fn reserve_wakes(&mut self, needed: usize) -> usize {
        let new = needed.min(self.idle).saturating_sub(self.waking);
        self.waking += new;
        new
    }

    fn resumed(&mut self) {
        self.idle -= 1;
        // A timeout or spurious return can also take work. Consuming a
        // reservation then can only cause an extra notify, never lose one.
        self.waking = self.waking.saturating_sub(1);
    }
}

/// Recordings with words to translate, waiting for a thread.
static READY: Mutex<ReadyQueue> = Mutex::new(ReadyQueue::new());
static WORK: Condvar = Condvar::new();

// Each early large pick is followed by FIFO. When a blocking submission is waiting, a worker
// draining a non-required background list yields at the next quantum boundary
// (4 chunks by default) so required work never waits behind a full recording.
// `LARP_THIN_QUANTUM=N` (1..=64) sets the chunk count instead.
//
// The quantum is not a per-chunk `READY` lock: the check short-circuits unless
// a submission is waiting (`SUBMITTING != 0`) and the list being translated is
// background work (not `required`, no waiter), and even then it only
// `try_lock`s `READY` (never blocks) and scans a queue of at most a few dozen
// entries. Required lists, which are the submitter's critical path, never take
// this branch.
#[cfg(test)]
const WORKER_QUANTUM: usize = 4;

#[cfg(test)]
fn parse_quantum(asked: Option<&str>) -> usize {
    asked
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|n| (1..=64).contains(n))
        .unwrap_or(WORKER_QUANTUM)
}

fn quantum_override() -> Option<usize> {
    static OVERRIDE: OnceLock<Option<usize>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("LARP_THIN_QUANTUM")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|n| (1..=64).contains(n))
    })
}

/// Generation counters avoiding O(N) `take_required` scans of `READY` when no
/// `required` recording is queued. Every `required` transition or push bumps
/// `REQUIRED_GEN`; `take_required_global` advances `SEEN_REQUIRED_GEN` under
/// `READY` only after confirming zero `required` entries remain.
static REQUIRED_GEN: AtomicU64 = AtomicU64::new(0);
static SEEN_REQUIRED_GEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn mark_required_gen() {
    REQUIRED_GEN.fetch_add(1, AcqRel);
}

#[inline]
fn required_queued() -> bool {
    REQUIRED_GEN.load(Acquire) != SEEN_REQUIRED_GEN.load(Acquire)
}

/// Max queued recordings before an open-list chunk handover translates that
/// chunk inline on the recording thread instead of piling onto a saturated
/// `READY` queue (`LARP_THIN_BACKLOG`, default `(threads() * 4).max(32)`;
/// `0` disables inline backpressure).
fn backlog_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("LARP_THIN_BACKLOG")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .unwrap_or_else(|| (threads() * 4).max(32))
    })
}

#[inline]
fn backpressure_active(idle: usize, queued: usize, limit: usize) -> bool {
    limit != 0 && idle == 0 && queued >= limit
}

static BACKPRESSURE_INLINE: AtomicU64 = AtomicU64::new(0);
static SUBMITTING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn default_on_flag(asked: Option<&str>) -> bool {
    !asked.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

fn opt_in_flag(asked: Option<&str>) -> bool {
    asked.map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Pressure {
    Calm = 0,
    Active = 1,
    Critical = 2,
}

fn can_shed(logical: usize, physical: usize, background: usize) -> bool {
    background == 0 && (logical <= 12 || (1..=6).contains(&physical))
}

fn translate_inline(defer: bool, rewriting: bool, pressure: impl FnOnce() -> Pressure) -> bool {
    !rewriting && (!defer || pressure() == Pressure::Critical)
}

#[derive(Default)]
#[repr(align(64))]
struct StreamPressure {
    // Oldest queue timestamp in ms, urgent flag and depth (saturated at 16).
    reads: AtomicU64,
    detiles: AtomicUsize,
    // Low two bits are Pressure. Upper bits hold the step-down deadline.
    state: AtomicU64,
}

#[cfg(not(test))]
fn stream() -> &'static StreamPressure {
    static STREAM: StreamPressure = StreamPressure {
        reads: AtomicU64::new(0),
        detiles: AtomicUsize::new(0),
        state: AtomicU64::new(0),
    };
    &STREAM
}

// Queue tests run concurrently. Keep each producer's pressure local to its
// test and carry the same counter to any consumer that drops its marker.
#[cfg(test)]
fn stream() -> Arc<StreamPressure> {
    thread_local! {
        static STREAM: Arc<StreamPressure> = Arc::default();
    }
    STREAM.with(Arc::clone)
}

// Opt-in (default off): VIrage A/B on 6C/12T + 8 GB VRAM measured inline
// shedding + worker capping retaining ~400 MB extra RT/Bind VRAM and costing
// 3-4% city FPS, while default off delivers +7.15% fast-drive FPS and -41%
// severe hitches from the rest of the #1896 fixes.
fn stream_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| opt_in_flag(std::env::var("LARP_THIN_STREAM_YIELD").ok().as_deref()))
}

fn stream_ms(at: std::time::Instant) -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    at.saturating_duration_since(*START.get_or_init(|| at)).as_millis() as u64
}

impl StreamPressure {
    fn publish(&self, waiting: usize, oldest: u64, urgent: bool) {
        let reads = if waiting == 0 { 0 } else {
            (oldest << 6) | (u64::from(urgent) << 5) | waiting.min(16) as u64
        };
        self.reads.store(reads, Release);
    }

    // Re-evaluate on reads as well as writes: a staging stall ages even when
    // no worker is running, and an empty queue has no later event to clear it.
    fn sample(&self, now: u64, enabled: bool, shed: bool) -> Pressure {
        if !enabled || !shed {
            return Pressure::Calm;
        }
        let mut old = self.state.load(Acquire);
        loop {
            let reads = self.reads.load(Acquire);
            let waiting = reads & 31;
            let urgent = reads & 32 != 0;
            let age = if waiting != 0 { now.saturating_sub(reads >> 6) } else { 0 };
            let detiles = self.detiles.load(Acquire);
            let critical = age >= 40 || waiting >= 16 || urgent && age >= 15 || detiles >= 24;
            let active = waiting >= 4 || age >= 12 || detiles >= 8;
            let quiet = waiting < 2 && age < 8 && detiles < 4;
            let deadline = old >> 2;
            let (level, until) = if critical {
                (Pressure::Critical, 0)
            } else if old & 3 == 2 && (age >= 15 || waiting >= 4 || detiles >= 4) {
                (Pressure::Critical, 0)
            } else if old & 3 == 2 && (deadline == 0 || now < deadline) {
                (Pressure::Critical, if deadline == 0 { now + 200 } else { deadline })
            } else if active || old != 0 && !quiet {
                (Pressure::Active, 0)
            } else if old != 0 {
                let end = match (old & 3, deadline) {
                    (2, t) => t + 150,
                    (_, 0) => now + 150,
                    (_, t) => t,
                };
                if now < end { (Pressure::Active, end) } else { (Pressure::Calm, 0) }
            } else {
                (Pressure::Calm, 0)
            };
            let new = (until << 2) | level as u64;
            if new == old {
                return level;
            }
            match self.state.compare_exchange_weak(old, new, AcqRel, Acquire) {
                Ok(_) => return level,
                Err(actual) => old = actual,
            }
        }
    }

    #[inline]
    fn pressure(&self) -> Pressure {
        if self.state.load(Acquire) == 0 && self.reads.load(Acquire) == 0 && self.detiles.load(Acquire) < 8 {
            return Pressure::Calm;
        }
        // Gate all three consumers together: admission, chunk yields and
        // boost limits. Check the placement hint even if it arrived late.
        let (physical, background) = TOPOLOGY.get().copied().unwrap_or_default();
        let shed = can_shed(frame_threads(), physical, background);
        self.sample(stream_ms(std::time::Instant::now()), stream_enabled(), shed)
    }
}

#[inline]
fn stream_pressure() -> Pressure {
    stream().pressure()
}

/// Called with the DirectStorage scheduler locked. Never acquire READY or
/// initialize the device here. Keep the timestamp so queue age keeps advancing.
/// Returns the same feature switch for the reader's urgent boost.
pub fn update_dstorage_pressure(waiting: usize, oldest: Option<std::time::Instant>, urgent: bool) -> bool {
    let enabled = stream_enabled();
    if enabled {
        let bus = stream();
        bus.publish(waiting, oldest.map_or(0, stream_ms), urgent);
        bus.pressure();
    }
    enabled
}

/// A zero-sized queue entry marker. Dequeue and queue destruction both
/// release the count. Failed or inline submissions never acquire it.
pub(crate) struct DetileQueued {
    #[cfg(test)]
    bus: Arc<StreamPressure>,
}

impl DetileQueued {
    pub(crate) fn new() -> Self {
        let bus = stream();
        if stream_enabled() && matches!(bus.detiles.fetch_add(1, AcqRel), 0 | 3 | 7 | 23) {
            bus.pressure();
        }
        Self {
            #[cfg(test)]
            bus,
        }
    }
}

impl Drop for DetileQueued {
    fn drop(&mut self) {
        #[cfg(test)]
        let bus = &self.bus;
        #[cfg(not(test))]
        let bus = stream();
        if stream_enabled() && matches!(bus.detiles.fetch_sub(1, AcqRel), 1 | 4 | 8 | 24) {
            bus.pressure();
        }
    }
}

/// `LARP_THIN_EARLY_PRIORITY` (default on; `0`/`off`/`false`/`no` turns it
/// off). Off since "Restore Tequila 0.2 smoothness defaults" (7a6c7134); back
/// on with [`largest_first`]: a fast drive in 0.5 test5 went from 52 hitches
/// over 65 ms in ~1 min 45 s to 2 in ~55 s, 99th percentile from 84-133 ms
/// to 30-40 ms (2026-12-19, i5-14600KF; RAM headroom also differed).
fn early_priority() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_EARLY_PRIORITY").ok().as_deref()))
}

/// `LARP_THIN_WAIT_HELP` (default on; `0`/`off`/`false`/`no` turns it off):
/// a submission that has to wait for its lists' translation marks them
/// `required` while it waits ([`Closed::urgent`]), as `LARP_THIN_EARLY_PRIORITY`
/// does before closing them: busy threads of ours give a background list
/// back at their next quantum ([`handoff`]) and take the submission's
/// queued ones, in parallel with the submitter's own steals, instead of the
/// submitter translating the whole queued batch alone; and a list it waits
/// for is never handed back to [`READY`] behind later frames' lists. Lists
/// of at most [`TINY_WORDS`] words are translated where they close
/// ([`close_inline`]).
fn wait_help() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = default_on_flag(std::env::var("LARP_THIN_WAIT_HELP").ok().as_deref());
        tracing::info!(on, "perf: submissions' waited-for lists jump ahead of later lists (LARP_THIN_WAIT_HELP)");
        on
    })
}

/// The most words a whole list (one chunk, its CLOSE included) has for
/// [`close_inline`] to translate it on the thread that closes it: a few
/// commands (a barrier and a copy, a clear), less work than a thread's wake.
const TINY_WORDS: u64 = 64;

/// [`close_inline`]'s switch: [`wait_help`] (tests never make lists of ours
/// on a device).
fn tiny_at_close() -> bool {
    !cfg!(test) && wait_help()
}

/// Whether a chunk of `words` words, handed over by a front that closes and
/// had handed none over before (`whole`), is translated at once where it is
/// handed over rather than queued for a thread of ours. Never while this
/// thread rewrites a global table ([`translate_inline`]).
fn close_inline(on: bool, rewriting: bool, whole: bool, words: u64) -> bool {
    on && !rewriting && whole && words <= TINY_WORDS
}

struct Submission;

impl Submission {
    fn begin() -> Self {
        SUBMITTING.fetch_add(1, AcqRel);
        Self
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        SUBMITTING.fetch_sub(1, Release);
    }
}

// Copy and compute signals can unblock another queue. Preserve FIFO ties
// (and FIFO within each class when the size heuristic is disabled).
fn work_key(r: &Recording, by_size: bool) -> (bool, u64) {
    (r.kind != 0, if by_size { r.remaining_work() } else { 0 })
}

fn take_required(ready: &mut VecDeque<Arc<Recording>>, by_size: bool) -> Option<Arc<Recording>> {
    let (index, _) = ready.iter().enumerate()
        .filter(|(_, r)| r.required.load(Acquire))
        .min_by_key(|(_, r)| std::cmp::Reverse(work_key(r, by_size)))?;
    ready.remove(index)
}

fn take_required_with_gen(
    ready: &mut VecDeque<Arc<Recording>>,
    by_size: bool,
    req_gen: &AtomicU64,
    seen_gen: &AtomicU64,
) -> Option<Arc<Recording>> {
    let epoch = req_gen.load(Acquire);
    if epoch == seen_gen.load(Relaxed) {
        return None;
    }
    let found = take_required(ready, by_size);
    if found.is_none() {
        seen_gen.store(epoch, Release);
    }
    found
}

fn take_required_global(ready: &mut VecDeque<Arc<Recording>>, by_size: bool) -> Option<Arc<Recording>> {
    take_required_with_gen(ready, by_size, &REQUIRED_GEN, &SEEN_REQUIRED_GEN)
}

#[cfg(test)]
fn take_ready(ready: &mut VecDeque<Arc<Recording>>, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
    if submitting && let Some(required) = take_required(ready, by_size) {
        return Some(required);
    }
    ready.pop_front()
}

fn take_ready_global(ready: &mut VecDeque<Arc<Recording>>, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
    if submitting && let Some(required) = take_required_global(ready, by_size) {
        return Some(required);
    }
    ready.pop_front()
}

// Called with the current recording's inner lock, before taking its next
// chunk. The old owner stops translating it here. The new owner will see
// scheduled=true, the published back list and the remaining chunks in order.
fn handoff(
    ready: &mut VecDeque<Arc<Recording>>,
    current: &Arc<Recording>,
    by_size: bool,
) -> Option<Arc<Recording>> {
    if current.required.load(Acquire) || current.waiters.load(Acquire) != 0 {
        return None;
    }
    let next = take_required(ready, by_size)?;
    ready.push_back(current.clone());
    Some(next)
}

/// Translator priority policy (`LARP_THIN_PRIORITY`):
/// - `Demand` (default / `demand` / `auto`): steady-state `NORMAL` (0) so idle or
///   background list translation never preempts title job/recording threads on busy
///   6C/8C/hybrid CPUs (#2091), with instant priority inheritance to `ABOVE_NORMAL` (+1)
///   only while translating a `required` recording for a blocked submission (or a
///   recording a waiter is actively blocked on).
/// - `Normal` (`0` / `normal` / `off`): strictly `NORMAL` (0) at all times.
/// - `NormalUnthrottled` (`normal-unthrottled`): normal priority with the default power request.
/// - `AboveNormal` (`1` / `on` / `above` / `always`): `ABOVE_NORMAL` (+1) for all chunks within the streaming cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorityMode {
    Normal,
    NormalUnthrottled,
    Demand,
    AboveNormal,
}

impl PriorityMode {
    fn parse(asked: Option<&str>) -> Self {
        match asked.map(str::trim) {
            Some("0" | "normal" | "off" | "NORMAL" | "OFF") => Self::Normal,
            Some(
                "1" | "on" | "true" | "above" | "above_normal" | "always" | "ON" | "TRUE" | "ABOVE" | "ABOVE_NORMAL"
                | "ALWAYS",
            ) => Self::AboveNormal,
            Some(s) if s.eq_ignore_ascii_case("normal-unthrottled") => Self::NormalUnthrottled,
            None => Self::Demand,
            _ => Self::Demand,
        }
    }

    fn disable_throttling(self) -> bool {
        self != Self::Normal
    }

    fn peak_priority(self) -> i32 {
        match self {
            Self::Normal | Self::NormalUnthrottled => 0,
            Self::Demand | Self::AboveNormal => 1,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::NormalUnthrottled => "normal-unthrottled",
            Self::Demand => "demand_above_normal",
            Self::AboveNormal => "above_normal",
        }
    }
}

fn priority_mode() -> PriorityMode {
    static MODE: OnceLock<PriorityMode> = OnceLock::new();
    *MODE.get_or_init(|| PriorityMode::parse(std::env::var("LARP_THIN_PRIORITY").ok().as_deref()))
}

#[inline]
pub(crate) fn pack_owner(slot: usize, epoch: u64) -> u64 {
    if slot >= 255 { return 0; }
    ((slot as u64) + 1) | (epoch << 8)
}

#[inline]
pub(crate) fn unpack_owner(packed: u64) -> Option<(usize, u64)> {
    let tag = (packed & 0xff) as usize;
    if tag == 0 {
        return None;
    }
    Some((tag - 1, packed >> 8))
}

fn duplicate_current_thread_handle() -> usize {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, THREAD_SET_INFORMATION};
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: pseudo-handles refer to the current process/thread. The slot
    // owns the duplicate until the worker registration drops.
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(
            proc,
            GetCurrentThread(),
            proc,
            &raw mut handle,
            THREAD_SET_INFORMATION,
            0,
            0,
        )
    };
    if ok != 0 {
        return handle as usize;
    }
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(proc, GetCurrentThread(), proc, &raw mut handle, 0, 0, DUPLICATE_SAME_ACCESS)
    };
    if ok != 0 { handle as usize } else { 0 }
}

fn set_thread_priority_os(handle: usize, is_self: bool, above_normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
    let level = if above_normal { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
    set_thread_level_os(handle, is_self, level)
}

fn set_tail_priority_os(handle: usize, raise: bool) -> bool {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST};
    let level = if raise { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_ABOVE_NORMAL };
    // The submitter raises a live duplicate. Only the worker restores itself.
    set_thread_level_os(handle, !raise, level)
}

fn set_thread_level_os(handle: usize, is_self: bool, level: i32) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let target: HANDLE = if handle != 0 {
        handle as HANDLE
    } else if is_self {
        // SAFETY: pseudo-handle used synchronously on the calling thread.
        unsafe { GetCurrentThread() }
    } else {
        return false;
    };
    // SAFETY: `target` is either this thread's pseudo-handle or a live worker handle.
    unsafe { SetThreadPriority(target, level) != 0 }
}

pub(crate) struct WorkerRegistration<'a>(&'a WorkerSlot);

impl Drop for WorkerRegistration<'_> {
    fn drop(&mut self) {
        // Serialize removal with external SetThreadPriority calls. No stale
        // waiter can reach a closed (possibly recycled) handle.
        let handle = std::mem::take(&mut held(&self.0.ctrl).handle);
        if handle != 0 {
            // SAFETY: this is the unique duplicate removed from the slot.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle as _) };
        }
    }
}

struct WorkerCtrl {
    handle: usize,
    boosted: bool,
}

/// Per-worker priority-inheritance slot.
///
/// `epoch` is even while the worker is between recordings and odd while it is
/// translating one. External callers (`submitted()`, `Recording::wait()`) can
/// safely raise a preempted worker mid-chunk by matching its active odd `epoch`,
/// using Dekker `SeqCst` ordering so a finishing worker cannot miss the boost.
#[repr(align(64))]
pub(crate) struct WorkerSlot {
    epoch: AtomicU64,
    boosted: AtomicBool,
    ctrl: Mutex<WorkerCtrl>,
}

impl WorkerSlot {
    pub(crate) const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            boosted: AtomicBool::new(false),
            ctrl: Mutex::new(WorkerCtrl { handle: 0, boosted: false }),
        }
    }

    pub(crate) fn register_current_thread(&self) -> WorkerRegistration<'_> {
        let mut ctrl = held(&self.ctrl);
        debug_assert_eq!(ctrl.handle, 0);
        ctrl.handle = duplicate_current_thread_handle();
        WorkerRegistration(self)
    }

    #[inline]
    pub(crate) fn is_boosted(&self) -> bool {
        // After end_recording(), even the gate before dropping READY must
        // participate in the booster's SeqCst ordering.
        self.boosted.load(SeqCst)
    }

    // A requested compile starts at NORMAL. An earlier waiter may already
    // have raised it while the worker was leaving the queue lock.
    pub(crate) fn if_unboosted(&self, run: impl FnOnce()) {
        let ctrl = held(&self.ctrl);
        if !ctrl.boosted {
            run();
        }
    }

    pub(crate) fn begin_recording(&self) -> u64 {
        self.epoch.fetch_add(1, SeqCst) + 1
    }

    pub(crate) fn end_recording(&self) {
        self.epoch.fetch_add(1, SeqCst);
    }

    fn boost_if_epoch(&self, ep: u64, is_self: bool, blocked: bool) -> bool {
        self.boost_if_epoch_with(ep, is_self, |handle, own, above| {
            let limit = boost_limit(stream_pressure(), blocked);
            reserve_boost(&BOOSTED_WORKERS, limit, || set_thread_priority_os(handle, own, above))
        })
    }

    pub(crate) fn boost_if_epoch_with(
        &self,
        ep: u64,
        is_self: bool,
        set_prio: impl FnOnce(usize, bool, bool) -> bool,
    ) -> bool {
        if ep & 1 == 0 || self.epoch.load(Acquire) != ep || self.boosted.load(Acquire) {
            return false;
        }
        let mut ctrl = held(&self.ctrl);
        if ctrl.boosted || self.epoch.load(SeqCst) != ep {
            return false;
        }
        // Publish `boosted` before re-checking `epoch` (Dekker ordering): if
        // the worker finishes `ep` after this point, its subsequent `ensure_normal`
        // observes the boost and attempts to restore NORMAL once this lock drops.
        self.boosted.store(true, SeqCst);
        if self.epoch.load(SeqCst) != ep {
            self.boosted.store(false, Release);
            return false;
        }
        if set_prio(ctrl.handle, is_self, true) {
            ctrl.boosted = true;
            true
        } else {
            self.boosted.store(false, Release);
            false
        }
    }

    /// The worker is about to sleep: it keeps its raised priority, which costs
    /// nothing while it sleeps, and gives up its place among the running
    /// raised workers (`count`). Whether it had one; [`Self::woken`] then
    /// takes it back. No OS call.
    ///
    /// Called between recordings, so no new raise can begin. One under way has
    /// published `boosted` already and is waited for at `ctrl`.
    fn sleeps_raised(&self, count: &AtomicUsize) -> bool {
        if !self.is_boosted() || !held(&self.ctrl).boosted {
            return false;
        }
        count.fetch_sub(1, AcqRel);
        true
    }

    /// Counted again without asking for room: the thread is raised and runs.
    /// With too many, the first chunk boundary lowers one
    /// ([`Self::demote_excess`]).
    fn woken(&self, count: &AtomicUsize) {
        count.fetch_add(1, AcqRel);
    }

    fn ensure_normal(&self) -> bool {
        self.ensure_normal_with(|handle, own, above| {
            if !set_thread_priority_os(handle, own, above) {
                return false;
            }
            BOOSTED_WORKERS.fetch_sub(1, AcqRel);
            true
        })
    }

    fn demote_excess(&self, count: &AtomicUsize, limit: usize, set_prio: impl FnMut(usize, bool, bool) -> bool) {
        // Claim the reduction before entering the OS. A failed restore still
        // owns its boost, including when both handle attempts failed.
        if claim_excess(count, limit) && !self.ensure_normal_with(set_prio) {
            count.fetch_add(1, AcqRel);
        }
    }

    pub(crate) fn ensure_normal_with(&self, mut set_prio: impl FnMut(usize, bool, bool) -> bool) -> bool {
        if !self.is_boosted() {
            return false;
        }
        let mut ctrl = held(&self.ctrl);
        if !ctrl.boosted {
            self.boosted.store(false, Release);
            return false;
        }
        // Only this worker restores its own priority. A zero handle selects
        // GetCurrentThread, also used directly when duplication failed.
        let restored =
            set_prio(ctrl.handle, true, false) || (ctrl.handle != 0 && set_prio(0, true, false));
        if !restored {
            // Keep the boost recorded for a later work cycle. The idle path
            // must still park even if the OS keeps rejecting both handles.
            drop(ctrl);
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!("could not restore worker priority")
            });
            return false;
        }
        ctrl.boosted = false;
        self.boosted.store(false, Release);
        true
    }
}

static WORKER_SLOTS: [WorkerSlot; MOST_THREADS] = [const { WorkerSlot::new() }; MOST_THREADS];

/// A narrower experiment than @VGLALALA's #3604: one existing demand
/// donation may go from +1 to +2 after a full 5 ms submission timeout on
/// the same owner. No speculative, inline, compile or always-raised worker
/// gains a donation. The ordinary streaming budget can still demote it.
#[derive(Default)]
struct TailBoost {
    owner: AtomicU64,
    writers: AtomicUsize,
}

/// A global table rewrite may hold lanes which a translator needs at a
/// draw. Exclude new upgrades until the writer has released those lanes.
struct TailWriter<'a>(&'a TailBoost);

impl Drop for TailWriter<'_> {
    fn drop(&mut self) {
        self.0.writers.fetch_sub(1, Release);
    }
}

fn tail_boost() -> Option<&'static TailBoost> {
    static TAIL: OnceLock<Option<TailBoost>> = OnceLock::new();
    TAIL.get_or_init(|| {
        let asked = std::env::var("LARP_THIN_TAIL_BOOST").ok();
        TailBoost::requested(asked.as_deref(), priority_mode()).then(TailBoost::default)
    }).as_ref()
}

/// Tequila rechecks takeovers every 2 ms. Accumulate only uninterrupted
/// timed-out waits on the same owner before granting the 5 ms tail boost.
#[derive(Default)]
struct TailWait {
    owner: u64,
    waited: std::time::Duration,
}

impl TailWait {
    fn timeout(&self, token: u64) -> std::time::Duration {
        use std::time::Duration;
        if token != 0 && self.owner == token && self.waited == Duration::from_millis(4) {
            Duration::from_millis(1)
        } else {
            Duration::from_millis(2)
        }
    }

    fn elapsed(&mut self, token: u64, timeout: std::time::Duration, outcome: WaitOutcome) -> bool {
        if token == 0 || outcome != WaitOutcome::TimedOut {
            *self = Self::default();
            return false;
        }
        if token != self.owner {
            self.owner = token;
            self.waited = std::time::Duration::ZERO;
        }
        self.waited += timeout;
        self.waited >= std::time::Duration::from_millis(5)
    }
}

impl TailBoost {
    fn requested(asked: Option<&str>, mode: PriorityMode) -> bool {
        mode == PriorityMode::Demand && default_on_flag(asked)
    }

    fn writer(&self) -> TailWriter<'_> {
        self.writers.fetch_add(1, SeqCst);
        TailWriter(self)
    }

    // Paired with the upgrade's publication and writer check below. A
    // rewrite either prevents the +2 or matches it before taking any lane.
    fn writer_needs_highest(&self) -> bool {
        self.owner.load(SeqCst) != 0
    }

    fn timed_out(
        &self, rec: &Recording, token: u64, slots: &[WorkerSlot],
        set: impl FnOnce(usize, bool) -> bool,
    ) -> bool {
        let Some((slot, epoch)) = unpack_owner(token) else { return false };
        let Some(worker) = slots.get(slot) else { return false };
        if epoch & 1 == 0 || self.owner.load(Relaxed) != 0 || self.writers.load(Relaxed) != 0
            || !rec.required.load(Acquire)
        {
            return false;
        }
        // Never wait for a worker to give up its priority lock on this path.
        let Ok(ctrl) = worker.ctrl.try_lock() else { return false };
        if !ctrl.boosted || ctrl.handle == 0 || rec.owner.load(Acquire) != token
            || rec.done()
            || self.owner.compare_exchange(0, token, SeqCst, Relaxed).is_err()
        {
            return false;
        }
        // As in boost_if_epoch_with: publish before the epoch check. Either
        // the owner has already ended or its finish sees us and takes ctrl
        // before it can start a successor, hand off, or park at +1.
        if worker.epoch.load(SeqCst) != epoch || self.writers.load(SeqCst) != 0 || !set(ctrl.handle, true) {
            self.owner.store(0, Release);
            return false;
        }
        true
    }

    /// Called after end_recording on the worker. If the streaming budget
    /// already brought it to NORMAL there is nothing to restore. Never
    /// adjust BOOSTED_WORKERS for the +1 <-> +2 transition.
    fn finish(
        &self, worker: &WorkerSlot, token: u64, mut set: impl FnMut(usize, bool) -> bool,
        normal: impl FnOnce() -> bool,
    ) {
        if self.owner.load(SeqCst) != token {
            return;
        }
        let ctrl = held(&worker.ctrl);
        if self.owner.load(Acquire) != token {
            return; // a failed or stale donation
        }
        let restored = !ctrl.boosted || set(ctrl.handle, false) || set(0, false);
        drop(ctrl);
        // Try the ordinary NORMAL restore (including its budget accounting)
        // if both +1 calls failed. If even that fails, leave the permit
        // occupied: never promote a second worker on top of a stuck boost.
        if restored || normal() {
            self.owner.store(0, Release);
        }
    }
}

struct OwnerGuard<'a> {
    owner: &'a AtomicU64,
    worker: &'a WorkerSlot,
    token: u64,
}

impl Drop for OwnerGuard<'_> {
    fn drop(&mut self) {
        // Handoff or rescheduling can publish a successor before we unwind.
        let _ = self.owner.compare_exchange(self.token, 0, Release, Relaxed);
        self.worker.end_recording();
        if let Some(tail) = tail_boost() {
            tail.finish(self.worker, self.token, set_tail_priority_os, || self.worker.ensure_normal());
        }
    }
}

static BOOSTED_WORKERS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

fn claim_excess(count: &AtomicUsize, limit: usize) -> bool {
    count.fetch_update(AcqRel, Acquire, |n| (n > limit).then(|| n - 1)).is_ok()
}

// One admission spans any number of handoffs. A pressure yield returns
// the admission under READY so the next worker sees the reduced count.
struct ActiveWorker {
    slot: usize,
    counted: bool,
}

impl ActiveWorker {
    fn admit(slot: usize) -> Self {
        ACTIVE_WORKERS.fetch_add(1, AcqRel);
        Self { slot, counted: true }
    }

    fn yield_excess(&mut self, limit: usize) -> bool {
        if self.counted && claim_excess(&ACTIVE_WORKERS, limit) {
            self.counted = false;
            return true;
        }
        false
    }
}

impl Drop for ActiveWorker {
    fn drop(&mut self) {
        if self.counted {
            ACTIVE_WORKERS.fetch_sub(1, Release);
        }
    }
}

fn background_limit(n: usize, pressure: Pressure) -> usize {
    if pressure == Pressure::Calm { n } else { (n / 2).clamp(1, 3) }
}

fn boost_cap(logical: usize, n: usize, pressure: Pressure) -> usize {
    if pressure == Pressure::Calm { n } else {
        (logical / 2).saturating_sub(1).clamp(1, n)
    }
}

fn frame_threads() -> usize {
    static LOGICAL: OnceLock<usize> = OnceLock::new();
    *LOGICAL.get_or_init(crate::host::effective_frame_threads)
}

fn boost_limit(pressure: Pressure, blocked: bool) -> usize {
    if pressure == Pressure::Calm {
        return threads();
    }
    let logical = frame_threads();
    // Reserve one donation for the list the submitter actually sleeps on.
    boost_cap(logical, threads(), pressure) - usize::from(!blocked)
}

fn reserve_boost(count: &AtomicUsize, limit: usize, apply: impl FnOnce() -> bool) -> bool {
    if count.fetch_update(AcqRel, Acquire, |n| (n < limit).then_some(n + 1)).is_err() {
        return false;
    }
    if apply() {
        return true;
    }
    count.fetch_sub(1, AcqRel);
    false
}

fn should_demote(required: bool, waiting: bool) -> bool {
    !required && !waiting
}

/// [`should_demote`], but with `LARP_THIN_PRIORITY_HOLD` not while a list a
/// submission waits for is still queued: this worker takes it at its next
/// chunk boundary and would be raised again at once.
fn demotion_due(required: bool, waiting: bool, hold: bool, urgent: impl FnOnce() -> bool) -> bool {
    should_demote(required, waiting) && !(hold && urgent())
}

/// Whether a blocked submission's list still waits for a worker.
fn urgent_queued() -> bool {
    SUBMITTING.load(Acquire) != 0 && required_queued() && held(&READY).queue.iter().any(|r| r.required.load(Acquire))
}

/// `LARP_THIN_PRIORITY_HOLD` (default on): a raised translator is not lowered
/// where that only hurts. On a busy processor the OS takes a thread off its
/// core the moment it is lowered, so:
/// - not between taking a recording and publishing its owner: a submission
///   that needs the recording could not raise the worker again and would wait
///   behind the title's threads for it;
/// - not just before sleeping: the worker would stay runnable but neither
///   asleep nor at work, and a submission would count and wake one too few;
/// - not while urgent work is queued ([`demotion_due`]).
///
/// It is lowered once it has background work in hand, where it can be raised
/// again. `0` lowers at each of these points, as before.
fn priority_hold() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_PRIORITY_HOLD").ok().as_deref()))
}

fn boost_owner(rec: &Recording, blocked: bool) {
    if priority_mode().peak_priority() == 0 {
        return;
    }
    let packed = rec.owner.load(Acquire);
    if let Some((slot, ep)) = unpack_owner(packed) {
        WORKER_SLOTS[slot].boost_if_epoch(ep, false, blocked);
    }
}

/// Notify only the additional workers reserved under [`READY`]. A broadcast
/// would make the rest re-lock the queue, find nothing and park again.
fn wake_workers(wake_count: usize) {
    wake_with(wake_count, || WORK.notify_one());
}

fn wake_with(wake_count: usize, mut notify_one: impl FnMut()) {
    for _ in 0..wake_count {
        notify_one();
    }
}

/// Optional per-submission wall times. Worker activity can overlap every
/// interval. This cannot by itself attribute time to the GPU or driver.
fn trace_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("LARP_THIN_TRACE_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1_000)
    })
}


/// Maximum cached back-lists per host list type (`[0]` direct, `[1]` compute):
/// `backs_most() * 2 <= 384` total so idle lists never hoard
/// much `Pool::Bind` / allocator VRAM. At 48 an ADS burst (180-225 lists a
/// frame) dropped the lists past 48 at the frame's end and made them again
/// next frame: `CreateCommandList` + `CreateCommandAllocator` on the
/// translating threads in the middle of the burst. Released overflow can
/// still return through the host idle pool.
fn backs_most() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| (std::thread::available_parallelism().map_or(16, |n| n.get()) * 12).clamp(48, 192))
}

/// A cached back-list plus the oversized indirect scratch bytes it counts
/// against [`BackPool::indirect`].
struct BackEntry {
    ptr: usize,
    indirect_excess: u64,
}

/// Cap on oversized (> `INDIRECT_HOT_MIN`) indirect scratch bytes kept inside
/// [`BACKS`] per list type, keeping `BACKS` from bypassing `list.rs`'s
/// `IDLE_INDIRECT_CAP` (8 MiB/type on standard GPUs, 4 MiB/type on tight
/// budgets, `0` disables when `LARP_IDLE_INDIRECT_CAP_MB=0`).
fn backs_indirect_cap() -> u64 {
    super::idle_indirect_cap() / 4
}

fn over_backs_indirect_cap(retained: u64, bytes: u64, cap: u64) -> bool {
    super::over_indirect_cap(retained, bytes, cap)
}

/// Lists of ours no recording uses, split by host command list type:
/// `[0]` direct, `[1]` compute (`kind == 2`).
static BACKS: [BackPool; 2] = [const { BackPool::new() }; 2];

// One submitter can return a whole frame while eight workers are taking
// lists. Spread returns across lanes, but let every thread drain every lane
// before going to the driver. No thread-local lists or extra capacity.
const BACK_LANES: usize = 8;

#[repr(align(64))]
struct BackLane {
    entries: Mutex<Vec<BackEntry>>,
    len: AtomicUsize,
}

struct BackPool {
    lanes: [BackLane; BACK_LANES],
    indirect: AtomicU64,
}

impl BackPool {
    const fn new() -> Self {
        Self {
            lanes: [const { BackLane { entries: Mutex::new(Vec::new()), len: AtomicUsize::new(0) } }; BACK_LANES],
            indirect: AtomicU64::new(0),
        }
    }

    // Only oversized scratch competes for shared headroom. Reserve it
    // before publication so neither a host lock nor Release runs in a lane.
    fn reserve_indirect(&self, bytes: u64, cap: u64) -> bool {
        self.indirect.fetch_update(Relaxed, Relaxed, |held| {
            (!over_backs_indirect_cap(held, bytes, cap)).then(|| held + bytes)
        }).is_ok()
    }

    fn unreserve(&self, bytes: u64) {
        if bytes != 0 {
            self.indirect.fetch_sub(bytes, Relaxed);
        }
    }

    fn put(&self, entry: BackEntry, limit: usize) -> bool {
        thread_local! {
            static NEXT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let first = NEXT.get();
        for offset in 0..BACK_LANES {
            let i = (first + offset) % BACK_LANES;
            let lane = &self.lanes[i];
            let capacity = limit / BACK_LANES + usize::from(i < limit % BACK_LANES);
            if lane.len.load(Relaxed) >= capacity {
                continue;
            }
            let mut entries = held(&lane.entries);
            if entries.len() < capacity {
                entries.push(entry);
                lane.len.store(entries.len(), Relaxed);
                NEXT.set((i + 1) % BACK_LANES);
                return true;
            }
        }
        self.unreserve(entry.indirect_excess);
        false
    }

    fn take(&self, first: usize) -> Option<usize> {
        for offset in 0..BACK_LANES {
            let lane = &self.lanes[(first + offset) % BACK_LANES];
            if lane.len.load(Relaxed) == 0 {
                continue;
            }
            let mut entries = held(&lane.entries);
            if let Some(entry) = entries.pop() {
                lane.len.store(entries.len(), Relaxed);
                drop(entries);
                self.unreserve(entry.indirect_excess);
                return Some(entry.ptr);
            }
        }
        None
    }
}

const TAKEOVER_NONE: u8 = 0;
const TAKEOVER_SLOW: u8 = 1;
const TAKEOVER_TAIL: u8 = 2;

/// A title list's calls, handed over in chunks, and the list of ours they
/// are made on.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end, elided, or discarded before starting.
    done: AtomicBool,
    /// Set before submission closes this recording. A reset gets a fresh one.
    required: AtomicBool,
    /// Number of threads currently waiting on [`Self::moved`]; avoids calling
    /// `Condvar::notify_all()` on every chunk when no submitter is waiting.
    waiters: std::sync::atomic::AtomicU32,
    /// Owned until the last Arc drops. Only the scheduled translator
    /// publishes it, before any chunk can complete or change hands.
    back_ptr: AtomicUsize,
    /// Told when chunks are translated and when it is done.
    moved: Condvar,
    abandoned: AtomicBool,
    /// Chunks handed over, and translated.
    handed: AtomicU64,
    translated: AtomicU64,
    /// Command words handed over, and translated (finer-grained LPT estimate).
    handed_words: AtomicU64,
    translated_words: AtomicU64,
    /// Packed `(slot + 1) | (epoch << 8)` of the worker currently translating
    /// this recording (0 when none), for instant priority inheritance.
    owner: AtomicU64,
    /// A submitter sleeping on this recording asks for it
    /// (`LARP_THIN_TAKEOVER`): `TAKEOVER_NONE`, `TAKEOVER_SLOW` (give up on a
    /// slower core or under `Always`), or `TAKEOVER_TAIL` (single-list serial
    /// tail requested by a fast-core submitter).
    takeover: std::sync::atomic::AtomicU8,
    /// A thread of ours translates it on one of a hybrid host's slower
    /// cores, or gave it up to a submitter ([`Inner::yielded`]) and nobody
    /// has taken it yet: the submitter asks for it before one on a fast core
    /// ([`takeover_target`]).
    running_slow: AtomicBool,
}

#[derive(Default)]
struct Inner {
    trace: Option<Arc<RecordingTrace>>,
    /// Keep translated chunks in front of the pending ones. Commands can
    /// name places in their buffers until CLOSE.
    chunks: Vec<Vec<u64>>,
    finished: usize,
    /// COM objects (`This`) pinned via `AddRef` for the duration of this
    /// recording; released after `CLOSE` finishes translating or on `Drop`.
    refs: Vec<usize>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// External calls need intermediate progress. Submitters only need CLOSE.
    /// Registered and checked under the same lock as the translated count.
    progress_waiters: usize,
    /// That list was closed by the stream.
    closed: bool,
    /// Its thread of ours gave it up to the submitter that asked for it
    /// ([`Recording::takeover`]). It stays `scheduled` (no one else queues
    /// it); whoever clears this translates the rest.
    yielded: bool,
}

impl Inner {
    // Only a completed recording can have a reader. Keep its snapshot stable
    // even if a stream unexpectedly has more work after CLOSE.
    fn trace_mut(&mut self) -> Option<&mut RecordingTrace> {
        self.trace.as_mut().map(Arc::make_mut)
    }

    fn needs_wake(&self, closed: bool, waiters: &std::sync::atomic::AtomicU32) -> bool {
        self.progress_waiters != 0 || (closed && waiters.load(Acquire) != 0)
    }

    /// Only advance these counters under the recording lock. With writers
    /// serialized, a release store publishes the new count to waiters.
    fn advance(&mut self, count: &AtomicU64) {
        self.advance_by(count, 1);
    }

    fn advance_by(&mut self, count: &AtomicU64, delta: u64) {
        count.store(count.load(Relaxed).wrapping_add(delta), Release);
    }

    fn has_pending(&self) -> bool {
        self.finished < self.chunks.len()
    }

    /// Chunks handed over and not yet taken to translate.
    fn pending_chunks(&self) -> usize {
        self.chunks.len().saturating_sub(self.finished)
    }

    /// Takes a recording its thread gave up ([`Self::yielded`]); the caller
    /// translates the rest.
    fn take_yielded(&mut self) -> bool {
        std::mem::take(&mut self.yielded)
    }

    /// The one scheduled translator takes a chunk out while the front can
    /// append more. Moving the Vec leaves the command words at the same address.
    fn next_chunk(&mut self) -> Option<Vec<u64>> {
        self.chunks.get_mut(self.finished).map(std::mem::take)
    }

    fn finish_chunk(&mut self, words: Vec<u64>) {
        debug_assert!(self.chunks[self.finished].is_empty());
        self.chunks[self.finished] = words;
        self.finished += 1;
    }

    fn take_finished(&mut self) -> Vec<Vec<u64>> {
        let mut chunks = std::mem::take(&mut self.chunks);
        let finished = std::mem::take(&mut self.finished);
        // CLOSE normally ends the stream. Leave any later chunks queued.
        if finished < chunks.len() {
            self.chunks = chunks.split_off(finished);
        }
        chunks
    }

    fn take_all(&mut self) -> Vec<Vec<u64>> {
        let mut chunks = std::mem::take(&mut self.chunks);
        let finished = std::mem::take(&mut self.finished);
        if finished < chunks.len() {
            // As before, return pending buffers before translated ones. A
            // panicking translator has already dropped its in-flight buffer.
            chunks.rotate_left(finished);
            if chunks[0].is_empty() {
                chunks.remove(0);
            }
        }
        chunks
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaitOutcome {
    Notified,
    TimedOut,
    // The waking thread claimed the yielded recording under the wait lock.
    Takeover,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::new(Inner {
                trace: (trace_us() != 0).then(Arc::<RecordingTrace>::default),
                ..Inner::default()
            }),
            done: AtomicBool::new(false),
            required: AtomicBool::new(false),
            waiters: std::sync::atomic::AtomicU32::new(0),
            back_ptr: AtomicUsize::new(0),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            handed_words: AtomicU64::new(0),
            translated_words: AtomicU64::new(0),
            owner: AtomicU64::new(0),
            takeover: std::sync::atomic::AtomicU8::new(TAKEOVER_NONE),
            running_slow: AtomicBool::new(false),
        }
    }

    /// Remaining untranslated work for LPT (`largest_first`) scheduling:
    /// prefers exact command word count when populated, falling back to chunk count.
    #[inline]
    fn remaining_work(&self) -> u64 {
        let words = self.handed_words.load(Relaxed).saturating_sub(self.translated_words.load(Relaxed));
        if words != 0 {
            words
        } else {
            self.handed.load(Relaxed).saturating_sub(self.translated.load(Relaxed))
        }
    }

    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    // Monotonic for this recording. Pre-mark, close and urgent can all
    // visit it, but only the first submitter needs to dirty the cache line.
    fn mark_required(&self) -> bool {
        !self.required.load(Acquire) && !self.required.swap(true, AcqRel)
    }

    /// No chunk escaped the front. A null back is omitted by submitted().
    fn mark_empty_done(&self) {
        let mut inner = held(&self.inner);
        debug_assert!(!inner.scheduled && self.back().is_null() && inner.chunks.is_empty());
        inner.closed = true;
        self.done.store(true, Release);
        let wake = inner.needs_wake(true, &self.waiters);
        drop(inner);
        if wake {
            self.moved.notify_all();
        }
    }

    /// The list of ours it went to (null: none yet).
    fn back(&self) -> This {
        self.back_ptr.load(Acquire) as This
    }

    /// Takes it out of [`READY`] if no thread has taken it yet: the caller
    /// translates it ([`Self::run`]).
    fn claim(self: &Arc<Self>) -> bool {
        let mut ready = held(&READY);
        match ready.queue.iter().position(|r| Arc::ptr_eq(r, self)) {
            Some(i) => {
                ready.queue.remove(i);
                true
            }
            None => false,
        }
    }

    /// Waits until the chunks handed over so far are translated (and with
    /// `whole`, until it is done); translates it here if no thread of ours
    /// has taken it.
    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        loop {
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            if self.claim() {
                self.run_guarded();
                continue;
            }
            boost_owner(self, true);
            let mut inner = held(&self.inner);
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            // Its thread gave it up to a submitter that has not taken it yet.
            if inner.take_yielded() {
                drop(inner);
                self.run_guarded();
                continue;
            }
            // A claim can race the worker that takes the next chunk.
            if self.wait_for_change(inner, whole, std::time::Duration::from_millis(2)) == WaitOutcome::Takeover {
                self.run_guarded();
            }
        }
    }

    fn wait_for_change(
        &self,
        mut inner: std::sync::MutexGuard<'_, Inner>,
        whole: bool,
        timeout: std::time::Duration,
    ) -> WaitOutcome {
        if !whole {
            inner.progress_waiters += 1;
        }
        self.waiters.fetch_add(1, AcqRel);
        // Publish the waiter before donating so the next chunk cannot
        // mistake this for a completed external call and immediately demote.
        boost_owner(self, true);
        let (mut inner, result) = self.moved.wait_timeout(inner, timeout).unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_sub(1, Release);
        if !whole {
            inner.progress_waiters -= 1;
        }
        // Claim immediately while holding the lock reacquired by the condvar.
        // In particular, don't rescan READY or the batch before resuming it.
        if inner.take_yielded() {
            WaitOutcome::Takeover
        } else if result.timed_out() {
            WaitOutcome::TimedOut
        } else {
            WaitOutcome::Notified
        }
    }

    fn run_guarded(self: &Arc<Self>) {
        // An inline caller must finish its work before returning.
        let _ = self.run_slice(None);
    }

    fn run_slice(self: &Arc<Self>, active: Option<&mut ActiveWorker>) -> Option<Arc<Self>> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_inner(active.is_some(), active)))
            .unwrap_or_else(|_| crate::host::fail(format_args!("a thread that translates lists panicked")))
    }

    #[cfg(test)]
    fn run(self: &Arc<Self>, worker: bool) -> Option<Arc<Self>> {
        self.run_inner(worker, None)
    }

    /// Translates what there is. Combines recording the previous chunk's
    /// completion with taking the next chunk under a single `self.inner` lock.
    #[inline(never)] // as `translate`
    fn run_inner(self: &Arc<Self>, worker: bool, mut active: Option<&mut ActiveWorker>) -> Option<Arc<Self>> {
        let mut back = self.back();
        if back.is_null() && self.abandoned.load(Acquire) {
            // The front left before the first translator arrived. No further
            // append or submission is possible, and there is no host to close.
            // Retire the queued words without a CreateCommandList or RESET.
            let mut inner = held(&self.inner);
            debug_assert_eq!(inner.finished, 0);
            let chunks = inner.take_all();
            let refs = std::mem::take(&mut inner.refs);
            inner.scheduled = false;
            self.translated_words.store(self.handed_words.load(Relaxed), Release);
            self.translated.store(self.handed.load(Relaxed), Release);
            self.done.store(true, Release);
            let wake = inner.needs_wake(true, &self.waiters);
            drop(inner);
            if wake {
                self.moved.notify_all();
            }
            for chunk in &chunks {
                discard_uploads(chunk);
            }
            give_back(chunks);
            release_refs(refs);
            return None;
        }
        let slot = active.as_ref().map(|worker| worker.slot);
        let mode = priority_mode();
        let demand_prio = slot.is_some() && mode == PriorityMode::Demand;
        let active_epoch = slot.map(|s| (s, WORKER_SLOTS[s].begin_recording()));
        let _owner_guard = active_epoch.map(|(s, ep)| {
            let token = pack_owner(s, ep);
            self.owner.store(token, Release);
            OwnerGuard {
                owner: &self.owner,
                worker: &WORKER_SLOTS[s],
                token,
            }
        });
        if demand_prio
            && let Some((s, ep)) = active_epoch
            && self.required.load(Acquire)
            && SUBMITTING.load(Acquire) != 0
        {
            WORKER_SLOTS[s].boost_if_epoch(ep, true, false);
        }

        // A thread of ours marks where it runs (a submitter that asks for a
        // list prefers one on a slower core); an inline caller is where the
        // submitter is, so marks none.
        // Clear this mark before releasing ownership under inner/READY.
        // A guard dropped after unlocking could clear a successor's mark.
        let mut slow = worker && on_slow_core();
        self.running_slow.store(slow, Release);

        let by_size = largest_first();
        let mut completed = 0usize;
        let mut prev: Option<(Vec<u64>, bool)> = None;
        let mut tracing = false;
        let mut timing = None;
        loop {
            // Check migration once per boundary outside the front's lock.
            if worker && let Some((_, false)) = &prev {
                let now_slow = on_slow_core();
                if slow != now_slow {
                    slow = now_slow;
                    self.running_slow.store(slow, Release);
                }
            }
            let (chunk, wake_done) = {
                let mut inner = held(&self.inner);
                if let Some((done_chunk, closed)) = prev.take() {
                    if let Some(t) = inner.trace_mut() && let Some(sample) = timing.take() {
                        t.chunk(sample);
                    }
                    let done_words = done_chunk.len() as u64;
                    inner.finish_chunk(done_chunk);
                    inner.advance_by(&self.translated_words, done_words);
                    inner.advance(&self.translated);
                    // Waking a submitter for each chunk makes it rescan a
                    // batch that is still running. handoff() still checks
                    // every waiter, including those waiting for CLOSE.
                    let wake = inner.needs_wake(closed, &self.waiters);
                    if closed {
                        inner.closed = true;
                        let kept = inner.take_finished();
                        let next_chunk = inner.next_chunk();
                        let refs = if next_chunk.is_none() {
                            self.running_slow.store(false, Release);
                            inner.scheduled = false;
                            std::mem::take(&mut inner.refs)
                        } else {
                            Vec::new()
                        };
                        self.done.store(true, Release);
                        drop(inner);
                        // Completion has already been published. A sleeping
                        // submitter need not wait for recycling or COM cleanup.
                        if wake {
                            self.moved.notify_all();
                        }
                        give_back(kept);
                        if !refs.is_empty() {
                            release_refs(refs);
                        }
                        (next_chunk?, false)
                    } else {
                        completed += 1;
                        // When a burst starts mid-recording, return excess
                        // background work at a chunk boundary. Keep scheduled
                        // set and never surrender a recording with a waiter.
                        if let Some(active) = active.as_deref_mut()
                            && !wake && inner.has_pending() && !self.required.load(Acquire)
                            && self.waiters.load(Acquire) == 0 && SUBMITTING.load(Acquire) == 0
                        {
                            let limit = background_limit(threads(), stream_pressure());
                            if ACTIVE_WORKERS.load(Acquire) > limit
                                && let Ok(mut ready) = READY.try_lock()
                                && active.yield_excess(limit)
                            {
                                self.running_slow.store(false, Release);
                                ready.queue.push_back(self.clone());
                                return None;
                            }
                        }
                        if worker
                            && SUBMITTING.load(Acquire) != 0
                            && completed.is_multiple_of(quantum_override().unwrap_or(1))
                            && !self.required.load(Acquire)
                            && inner.has_pending()
                            && !wake
                            && required_queued()
                            && let Ok(mut ready) = READY.try_lock()
                            && let Some(next) = handoff(&mut ready.queue, self, by_size)
                        {
                            // Exchange one active recording for one queued one.
                            // The number of runnable jobs has not changed.
                            self.running_slow.store(false, Release);
                            if let Some(t) = inner.trace_mut() {
                                t.queued = Some(std::time::Instant::now());
                                t.handoffs += 1;
                            }
                            return Some(next);
                        }
                        // A submitter sleeps on this list and asks for it: yield
                        // on a slow core, under `Always`, or for a fast-core
                        // submitter's single-list serial tail.
                        let takeover_req = self.takeover.load(Acquire);
                        if worker
                            && takeover_req != TAKEOVER_NONE
                            && inner.pending_chunks() >= TAKEOVER_MIN_CHUNKS
                            && give_takeover_for(takeover_req, slow)
                        {
                            inner.yielded = true;
                            // Given up and not taken yet: the submitter looks
                            // for it first.
                            self.running_slow.store(true, Release);
                            if let Some(t) = inner.trace_mut() {
                                t.queued = Some(std::time::Instant::now());
                                t.handoffs += 1;
                            }
                            drop(inner);
                            self.moved.notify_all();
                            return None;
                        }
                        let next_chunk = inner.next_chunk();
                        if next_chunk.is_none() {
                            self.running_slow.store(false, Release);
                            inner.scheduled = false;
                            drop(inner);
                            if wake {
                                self.moved.notify_all();
                            }
                            return None;
                        }
                        (next_chunk.unwrap(), wake)
                    }
                } else {
                    let Some(chunk) = inner.next_chunk() else {
                        self.running_slow.store(false, Release);
                        inner.scheduled = false;
                        let wake = self.waiters.load(Acquire) != 0;
                        drop(inner);
                        if wake {
                            self.moved.notify_all();
                        }
                        return None;
                    };
                    if let Some(t) = inner.trace_mut() {
                        tracing = true;
                        t.resume(std::time::Instant::now());
                    }
                    (chunk, false)
                }
            };
            if wake_done {
                self.moved.notify_all();
            }
            // Allocate/pop the host back-list off `self.inner` so recording and
            // submitting threads never stall behind `BACKS` or `CreateCommandList`.
            if back.is_null() {
                back = back_list(self.kind);
                self.back_ptr.store(back as usize, Release);
            }
            if mode.peak_priority() > 0 && let Some((s, ep)) = active_epoch {
                let slot = &WORKER_SLOTS[s];
                let required = self.required.load(Acquire);
                let waiting = self.waiters.load(Acquire) != 0;
                if slot.is_boosted() {
                    if demand_prio && demotion_due(required, waiting, priority_hold(), urgent_queued) {
                        slot.ensure_normal();
                    } else {
                        let limit = boost_limit(stream_pressure(), waiting);
                        slot.demote_excess(&BOOSTED_WORKERS, limit, set_thread_priority_os);
                    }
                } else if mode == PriorityMode::AboveNormal || waiting || required && SUBMITTING.load(Acquire) != 0 {
                    slot.boost_if_epoch(ep, true, waiting);
                }
            }
            // (A global table is read under [`reading`], at each draw.)
            let start = tracing.then(trace::Start::now);
            let (calls, closed) = translate(back, &chunk, &self.abandoned);
            if let Some(start) = start {
                timing = Some(start.finish(calls, closed, worker));
            }
            prev = Some((chunk, closed));
        }
    }
}

/// Releases GPU scratch, `Pool::Bind` constant slabs, command allocator
/// leases, and queued uploads on an abandoned (unsubmitted) back-list before
/// it re-enters [`BACKS`] or drops.
fn release_abandoned_back(back: This) {
    // SAFETY: caller owns `back` exclusively.
    let list = unsafe { super::recording(back) };
    if list.taken {
        return;
    }
    list.discard_hudless();
    list.uploads.clear();
    if list.uploads.capacity() > 64 {
        list.uploads = Vec::new();
    }
    list.earlier.clear();
    list.gate.clear();
    list.pins.clear();
    list.borrowed = false;
    list.worked = false;
    list.syncs = 0;
    list.state.clear();
    if let Some(host) = list.host.as_ref() {
        host.release();
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        let back = *self.back_ptr.get_mut() as This;
        if !back.is_null() {
            let abandoned = *self.abandoned.get_mut();
            if abandoned {
                // FG inputs are keyed by the back. An elided next recording
                // may leave it pooled indefinitely before the next RESET.
                crate::dlssfg::discard_recording(back);
                // SAFETY: the last owner has exclusive access to the back.
                unsafe { super::recording(back) }.discard_hudless();
            }
            if !inner.closed {
                super::close(back);
            }
            if abandoned || !inner.closed {
                release_abandoned_back(back);
            }
            // SAFETY: the last Arc owns the box allocated by back_list.
            unsafe { recycle_back(back) };
        }
        // A partial recording can still refer to its words while close flushes it.
        for chunk in &inner.chunks[inner.finished..] {
            discard_uploads(chunk);
        }
        give_back(inner.take_all());
        release_refs(std::mem::take(&mut inner.refs));
    }
}

/// # Safety
/// Takes exclusive ownership of a closed back allocated by [`back_list`].
unsafe fn recycle_back(back: This) {
    // SAFETY: the recording has no more owners or queue borrows.
    let list = unsafe { super::recording(back) };
    // A detach pins the old hosts until reset or final release. Don't
    // strand their leases in the pool or charge their cleanup to RESET.
    list.pins.clear();
    list.borrowed = false;
    if let Some(host) = &list.host {
        // Classify once by the actual host. A failed creation has no host
        // and must never occupy a slot that no future lookup can use.
        let pool = &BACKS[usize::from(host.compute)];
        let released = Arc::strong_count(host) == 1 && host.released();
        let mut excess = 0;
        if released {
            let bytes = host.indirect_bytes();
            if bytes > super::INDIRECT_HOT_MIN {
                if pool.reserve_indirect(bytes, backs_indirect_cap()) {
                    excess = bytes;
                } else if let Some((buf, freed)) = host.take_oversized_indirect(super::INDIRECT_HOT_MIN) {
                    drop(buf);
                    super::INDIRECT_SHED.fetch_add(freed, Relaxed);
                }
            }
        }
        let entry = BackEntry { ptr: back as usize, indirect_excess: excess };
        if pool.put(entry, backs_most()) {
            return;
        }
        if released {
            // On overflow let HostLease return this spare to super::IDLE.
            host.ran.store(true, Relaxed);
        }
    }
    // SAFETY: no pool accepted this box.
    unsafe { drop(Box::from_raw(back as *mut List)) };
}

/// A closed back, opened by its stream's first call (RESET).
fn back_list(kind: u32) -> This {
    let pool = &BACKS[usize::from(compute_for(kind))];
    if let Some(ptr) = pool.take(SHARD.get()) {
        // SAFETY: pop transfers exclusive ownership of a matching host type.
        unsafe { (*(ptr as *mut List)).kind = kind };
        return ptr as This;
    }
    Box::into_raw(super::back_list_boxed(kind)).cast_const().cast()
}

thread_local! {
    /// This thread is one of ours that translates.
    static TRANSLATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn cores_mode() -> cores::CoresMode {
    static MODE: OnceLock<cores::CoresMode> = OnceLock::new();
    *MODE.get_or_init(|| cores::CoresMode::parse(std::env::var("LARP_THIN_CORES").ok().as_deref()))
}

/// Whether the translators are bound beside the title's threads
/// (`LARP_THIN_CORES=all|fast|auto`, [`cores::CoresMode`]). `auto` (the
/// default) binds them on hybrid hosts with a bound pool of at least 24 fast
/// processors (12+ P-cores with HT), leaving 8P/6P pools free on all cores
/// with [`TakeoverMode::Auto`] rescuing slow E-core lists and serial tails.
fn fast_cores_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let available = std::thread::available_parallelism().map_or(8, |n| n.get());
        let pool = crate::host::effective_frame_threads();
        let bound = (pool < available).then_some(pool);
        let hybrid = cores::classes().is_some_and(|c| c.hybrid());
        cores_mode().fast(hybrid, bound)
    })
}

fn takeover_mode() -> cores::TakeoverMode {
    static MODE: OnceLock<cores::TakeoverMode> = OnceLock::new();
    *MODE.get_or_init(|| cores::TakeoverMode::parse(std::env::var("LARP_THIN_TAKEOVER").ok().as_deref()))
}

/// Pending chunks a list must still have for its thread to give it to a
/// waiting submitter: fewer finish sooner where they are than the wake and
/// cache warm-up of a switch costs.
const TAKEOVER_MIN_CHUNKS: usize = 3;

/// Whether a submitter asks for a list a thread of ours translates on a
/// slower core before the first of the batch (`LARP_THIN_TAKEOVER_SLOW`, on
/// unless `0`, `off`, `false` or `no`).
fn takeover_slow_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_THIN_TAKEOVER_SLOW")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// The recording a submitter asks for among `pending` (in batch order, the
/// first the largest). The one `asked` for last while it is still on a
/// slower core or given up (moving away from it would strand it unasked);
/// else the first on a slower core or given up
/// ([`Recording::running_slow`]): its tail is the batch's slowest, and on a
/// fast core it is not worth the switch; else `asked` while not done (no
/// churn); else the first.
fn takeover_target<'a>(pending: &'a [Arc<Recording>], asked: Option<&'a Arc<Recording>>) -> &'a Arc<Recording> {
    let asked = asked.filter(|a| !a.done());
    if let Some(a) = asked
        && a.running_slow.load(Acquire)
    {
        return a;
    }
    pending
        .iter()
        .find(|r| r.running_slow.load(Acquire))
        .or(asked)
        .unwrap_or(&pending[0])
}

#[cfg(test)]
thread_local! {
    /// Tests decide where the calling thread runs.
    static SLOW_CORE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn on_slow_core() -> bool {
    #[cfg(test)]
    if let Some(slow) = SLOW_CORE.get() {
        return slow;
    }
    cores::on_slow_core()
}

/// Whether this submitter, about to sleep on a list a thread of ours
/// translates, asks for it instead ([`cores::TakeoverMode::ask`]).
fn ask_takeover() -> bool {
    let mode = takeover_mode();
    #[cfg(test)]
    if SLOW_CORE.get().is_some() {
        return mode.ask(true, on_slow_core());
    }
    mode.ask(hybrid_host(), on_slow_core())
}

fn hybrid_host() -> bool {
    static HYBRID: OnceLock<bool> = OnceLock::new();
    *HYBRID.get_or_init(|| cores::classes().is_some_and(|c| c.hybrid()))
}

/// On a host whose cores are all alike (a 9800X3D) `auto` never moves a list
/// for speed, but a submitter left with one list to wait for (the batch's
/// serial tail) still asks for it: it would otherwise sleep in condvar waits
/// while that list's thread (often descheduled behind the title's busiest
/// threads) finishes it. The thread gives it up at its next chunk and is free
/// for the next frame's lists; the submitter runs the rest inline to the end,
/// so a list moves at most once (no ping-pong). `LARP_THIN_TAKEOVER=0` keeps
/// it off.
fn alike_cores_tail(mode: cores::TakeoverMode, hybrid: bool, pending: usize) -> bool {
    mode == cores::TakeoverMode::Auto && !hybrid && pending == 1
}

/// Whether a thread of ours asked for its list gives it up
/// ([`cores::TakeoverMode::give`], or for a fast-core submitter's single-list
/// serial tail via [`TAKEOVER_TAIL`]).
fn give_takeover_for(req: u8, slow: bool) -> bool {
    let mode = takeover_mode();
    // (Tests decide the cores; the host's kind is left out of them.)
    if cfg!(test) {
        return mode.give(slow);
    }
    mode.give(slow) || (req == TAKEOVER_TAIL && mode.give_tail())
}

static TOPOLOGY: OnceLock<(usize, usize)> = OnceLock::new();

/// Called by thread placement before the first title list.
pub fn set_stream_topology(physical: usize, background: usize) {
    let _ = TOPOLOGY.set((physical, background));
}

fn threads_for(logical: usize, _physical: usize, explicit: Option<usize>) -> usize {
    if let Some(n) = explicit.filter(|&n| n != 0) {
        n.min(MOST_THREADS)
    } else {
        (logical / 2).clamp(2, 8)
    }
}

fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let explicit = std::env::var("LARP_THIN_THREADS").ok().and_then(|s| s.trim().parse().ok());
        threads_for(crate::host::effective_frame_threads(), TOPOLOGY.get().map_or(0, |t| t.0), explicit)
    })
}

#[cfg(test)]
fn priority_for(asked: Option<&str>) -> i32 {
    PriorityMode::parse(asked).peak_priority()
}

pub(super) fn priority() -> i32 {
    priority_mode().peak_priority()
}

fn early_large_enabled(by_size: bool, asked: Option<&str>) -> bool {
    by_size && default_on_flag(asked)
}

fn start() {
    let n = threads();
    let prio_mode = priority_mode();
    let fast_cores = fast_cores_enabled();
    let by_size = largest_first();
    let early_large = early_large_enabled(by_size, std::env::var("LARP_THIN_EARLY_LARGE").ok().as_deref());
    if early_large {
        held(&READY).early_large = EarlyLarge::Scan;
    }
    for i in 0..n {
        let worker = move || {
            TRANSLATOR.set(true);
            let slot = i.min(MOST_THREADS - 1);
            SHARD.set(slot);
            if fast_cores {
                crate::host::frame_thread();
            }
            if prio_mode.disable_throttling() {
                crate::host::disable_thread_power_throttling();
            }
            let _registration = (prio_mode.peak_priority() > 0)
                .then(|| WORKER_SLOTS[slot].register_current_thread());
            let hold = priority_hold();
            loop {
                let mut asleep_raised = false;
                let (mut recording, mut active) = {
                    let mut ready = held(&READY);
                    let mut tried_restore = false;
                    loop {
                        let submitting = SUBMITTING.load(Acquire) != 0;
                        let capped = !ready.queue.is_empty() && !submitting
                            && ACTIVE_WORKERS.load(Acquire) >= background_limit(n, stream_pressure());
                        if !capped && let Some(r) = ready.pick(submitting, by_size) {
                            // Admissions are serialized by READY. Count calm work too so a
                            // pressure transition sees already-running background slices.
                            break (r, ActiveWorker::admit(slot));
                        }
                        // Release the running boost credit before parking.
                        // Recheck READY after dropping its lock, even on failure.
                        if !tried_restore && prio_mode.peak_priority() > 0 && WORKER_SLOTS[slot].is_boosted() {
                            drop(ready);
                            if hold {
                                asleep_raised = WORKER_SLOTS[slot].sleeps_raised(&BOOSTED_WORKERS);
                            } else {
                                WORKER_SLOTS[slot].ensure_normal();
                            }
                            tried_restore = true;
                            ready = held(&READY);
                            continue;
                        }
                        ready.idle += 1;
                        ready = if capped {
                            // Hysteresis can expire without another producer event.
                            WORK.wait_timeout(ready, std::time::Duration::from_millis(20))
                                .unwrap_or_else(|e| e.into_inner()).0
                        } else {
                            WORK.wait(ready).unwrap_or_else(|e| e.into_inner())
                        };
                        ready.resumed();
                    }
                };
                if asleep_raised {
                    WORKER_SLOTS[slot].woken(&BOOSTED_WORKERS);
                }
                loop {
                    // With hold, run_inner lowers priority after publishing the owner.
                    if !hold
                        && prio_mode == PriorityMode::Demand
                        && WORKER_SLOTS[slot].is_boosted()
                        && (!recording.required.load(Acquire) || SUBMITTING.load(Acquire) == 0)
                    {
                        WORKER_SLOTS[slot].ensure_normal();
                    }
                    match recording.run_slice(Some(&mut active)) {
                        Some(next) => recording = next,
                        None => break,
                    }
                }
            }
        };
        // A draw can make the pipeline it needs on this thread (make_here).
        let thread = crate::pipeline::worker_builder().name(format!("larp-list-{i}"));
        if let Err(e) = thread.spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: a thread less to translate them");
        }
    }
    tracing::info!(
        threads = n,
        early_priority = early_priority(),
        largest_first = by_size,
        early_large,
        priority_hold = priority_hold(),
        tail_boost = tail_boost().is_some(),
        priority = prio_mode.label(),
        disable_throttling = prio_mode.disable_throttling(),
        cores = if fast_cores { "fast" } else { "all" },
        cores_mode = cores_mode().label(),
        hybrid = cores::classes().is_some_and(|c| c.hybrid()),
        takeover = takeover_mode().label(),
        quantum = quantum_override().unwrap_or(1),
        backlog_limit = backlog_limit(),
        "deferred lists: list calls are written down and translated by threads of ours (LARP_DEFER_LISTS=1, or auto: as tried)"
    );
}

/// The front of a title list whose calls are written down.
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: only open-list recording methods call this. The title gives
    // one thread exclusive recording access until close. All submission
    // paths (including the priority pass) use locked_front instead.
    unsafe { (*this.cast_mut().cast::<List>()).thin.get_mut() }.unwrap_or_else(|e| e.into_inner())
}

fn locked_front<'a>(this: This) -> MutexGuard<'a, Front> {
    // SAFETY: a live front. Serialize only this list's handoff, and release
    // the guard before waiting for translation or touching another front.
    held(unsafe { &(*this.cast::<List>()).thin })
}

/// Whether `this` is a title list whose calls are written down.
pub(crate) fn is_front(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: an object whose first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// The list of ours to use for `this` now, for a call made outside the
/// stream (a method not written down, an upscaler's or a ray tracing
/// build's recording): what was handed over before is translated first, so
/// the call takes its place in order. `this` itself if it is not a title
/// list written down; null if it has no recording.
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let recording = {
        let mut front = locked_front(this);
        front.hand_over();
        front.recording.clone()
    };
    let Some(recording) = recording else { return std::ptr::null() };
    let _wait = larp_tracy::zone!("list: translated up to a call made outside it");
    recording.wait(false);
    recording.back()
}

/// The list a submission of `this` will name in its place ([`submitted`]):
/// the list of ours of its recording so far (no wait), else `this`.
pub(crate) fn submitted_as(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    match &locked_front(this).recording {
        Some(recording) => recording.back(),
        None => this,
    }
}

/// `LARP_THIN_LARGEST_FIRST` (default on, as in Tequila 0.2/0.3; `0`/`off`/
/// `false`/`no` turns it off). See [`early_priority`].
fn largest_first() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_LARGEST_FIRST").ok().as_deref()))
}

/// `LARP_BURST_PROMOTE` (default on; `0`/`off`/`false`/`no` turns it off):
/// a submission of at least [`BURST_MIN`] pending lists promotes them with
/// one pass over [`READY`] instead of a scan of it per list
/// ([`promote_burst`]). Adapted from VODKA v0.7.7 `f226c2b` (#2737,
/// GPL-3.0-or-later).
fn burst_promote() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = default_on_flag(std::env::var("LARP_BURST_PROMOTE").ok().as_deref());
        tracing::info!(on, "perf: one-pass promotion of a burst of pending translations (LARP_BURST_PROMOTE)");
        on
    })
}

/// The fewest pending lists [`promote_burst`] takes: below it, the scan per
/// list is as quick as building the ranks.
const BURST_MIN: usize = 16;

// Adapted from Tequila v0.2.0. Only reorder translation work, never the
// submission slots. Cache each key once as workers advance during the sort.
fn promote_pending(
    pending: &mut [Arc<Recording>],
    queue: &Mutex<ReadyQueue>,
    by_size: bool,
) -> (Option<Arc<Recording>>, usize) {
    sort_pending(pending, by_size);
    if pending.len() >= BURST_MIN && burst_promote() {
        return promote_burst(pending, queue);
    }
    let mut promoted = smallvec::SmallVec::<[Arc<Recording>; 8]>::new();
    let mut ready = held(queue);
    if ready.queue.is_empty() {
        return (None, 0);
    }
    for rec in pending {
        if !rec.done()
            && let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, rec))
            && let Some(r) = ready.queue.remove(pos)
        {
            promoted.push(r);
        }
    }
    let mut ordered = promoted.into_iter();
    let first = ordered.next();
    let remaining = ordered.len();
    for r in ordered.rev() {
        ready.queue.push_front(r);
    }
    let wake = ready.reserve_wakes(remaining);
    (first, wake)
}

/// The order a submission's pending recordings are promoted and waited for
/// in: copies and compute ahead of graphics (and with `by_size` the most
/// work first), equal ones in submission order.
fn sort_pending(pending: &mut [Arc<Recording>], by_size: bool) {
    if pending.len() > 1 && (by_size || pending.iter().any(|r| r.kind != 0)) {
        pending.sort_by_cached_key(|r| std::cmp::Reverse(work_key(r, by_size)));
    }
}

/// [`promote_pending`]'s promotion of `pending` (in promotion order) in one
/// pass over `queue`: each still-queued, unfinished recording is taken out
/// once, by the first place it has in `pending`; the first is returned to
/// the submitter, the rest go to the front of the queue in order, and the
/// queue's other entries keep theirs. The same result as the scan per list.
fn promote_burst(pending: &[Arc<Recording>], queue: &Mutex<ReadyQueue>) -> (Option<Arc<Recording>>, usize) {
    let ranks = PendingRanks::of(pending);
    let mut slots = vec![None; pending.len()];
    let mut ready = held(queue);
    let moved = move_ranked(&mut ready.queue, &ranks, &mut slots);
    if moved == 0 {
        return (None, 0);
    }
    (ready.queue.pop_front(), ready.reserve_wakes(moved - 1))
}

// Scatter the queued Arcs into preallocated rank slots and push them back
// in order. No sorting, Arc churn or allocation while holding READY.
fn move_ranked(
    queue: &mut VecDeque<Arc<Recording>>,
    ranks: &PendingRanks,
    slots: &mut [Option<Arc<Recording>>],
) -> usize {
    for _ in 0..queue.len() {
        let Some(rec) = queue.pop_front() else { break };
        if let Some(rank) = ranks.rank(&rec)
            && !rec.done()
            && slots[rank].is_none()
        {
            slots[rank] = Some(rec);
        } else {
            queue.push_back(rec);
        }
    }
    let mut moved = 0;
    for rec in slots.iter_mut().rev().filter_map(Option::take) {
        queue.push_front(rec);
        moved += 1;
    }
    moved
}

/// The places of a submission's pending recordings in their order (the
/// order [`promote_pending`] left them in), by pointer: looked up for each
/// entry of [`READY`] by [`claim_ranked`]. A few are looked through; more
/// are put in a map, made before `READY` is taken.
enum PendingRanks {
    Few(smallvec::SmallVec<[usize; PENDING_FEW]>),
    Many(crate::host::FastMap<usize, usize>),
}

/// Most pending recordings [`PendingRanks`] looks through without a map.
const PENDING_FEW: usize = 8;

impl PendingRanks {
    fn of(pending: &[Arc<Recording>]) -> Self {
        Self::of_keys(pending.iter().map(|r| Arc::as_ptr(r) as usize), pending.len())
    }

    fn of_keys(keys: impl Iterator<Item = usize>, len: usize) -> Self {
        if len <= PENDING_FEW {
            return Self::Few(keys.collect());
        }
        let mut map = crate::host::FastMap::default();
        map.reserve(len);
        for (rank, key) in keys.enumerate() {
            // A recording named twice ranks by its first place.
            map.entry(key).or_insert(rank);
        }
        Self::Many(map)
    }

    fn rank_of(&self, key: usize) -> Option<usize> {
        match self {
            Self::Few(keys) => keys.iter().position(|&k| k == key),
            Self::Many(map) => map.get(&key).copied(),
        }
    }

    fn rank(&self, rec: &Arc<Recording>) -> Option<usize> {
        self.rank_of(Arc::as_ptr(rec) as usize)
    }
}

/// Takes out of `queue`, in one pass, the entry that ranks first (`rank`:
/// its place among the submitter's pending lists, `None`: not one of them):
/// the same entry a scan of the queue per pending list in their order finds,
/// with the queue's lock held for one pass instead of one per list. The
/// other entries keep their order.
fn claim_ranked<T>(queue: &mut VecDeque<T>, rank: impl Fn(&T) -> Option<usize>) -> Option<T> {
    let mut best: Option<(usize, usize)> = None;
    for (pos, entry) in queue.iter().enumerate() {
        if let Some(r) = rank(entry)
            && best.is_none_or(|(b, _)| r < b)
        {
            best = Some((r, pos));
            if r == 0 {
                break;
            }
        }
    }
    queue.remove(best?.1)
}

/// Whether the submitter scans [`READY`] for its pending lists again after
/// a wait on one of them: after a timeout (a claim can race a worker), or
/// when any of them may have been put back there. A `required` list never is
/// ([`handoff`] and the excess yield in [`Recording::run_inner`] keep it), so
/// with the whole batch required a wake for a completion skips the lock.
fn recheck_ready(notified: bool, pending: &[Arc<Recording>]) -> bool {
    !notified || pending.iter().any(|r| !r.done() && !r.required.load(Acquire))
}

/// The lists of ours for the title lists of a submission, in order, each
/// translated to its end (lists not written down as they are): [`close`]
/// and [`Closed::wait`] on the calling thread. The title's thread is inside
/// the submission, so the fronts keep their recordings (and the lists of
/// ours) until it returns: only [`Translated`]'s lists are handed back.
pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    close(lists, true).wait().lists
}

/// [`Closed::wait`]'s lists of ours, in submission order, with the
/// recordings they were made for.
///
/// A recording's last reference gives its list of ours back to [`BACKS`]
/// for the next recording ([`Recording`]'s drop). The title may reset a
/// submitted list as soon as its `ExecuteCommandLists` returns, so with the
/// wait on `larp-submit-ahead` (`LARP_SUBMIT_AHEAD_WAIT=worker`) the front
/// often no longer holds the recording when the wait ends: the wait's own
/// references were the last, and dropping them there let a translating
/// thread take the list of ours (and RESET the host list still on it) while
/// `crate::queue::run_written` detached and submitted it, which failed the
/// host list's `Close` (E_FAIL, "a command recorded into it was invalid") on
/// the first frame. Held here, they go only once the caller is done with the
/// lists (after it detached their host lists).
pub(crate) struct Translated {
    lists: Vec<This>,
    _kept: Vec<Option<Arc<Recording>>>,
}

impl std::ops::Deref for Translated {
    type Target = [This];

    fn deref(&self) -> &[This] {
        &self.lists
    }
}

/// A submission's title lists, closed and marked submitted on the title's
/// thread ([`close`]), their translation not yet waited for
/// ([`Closed::wait`]). The wait can run on another thread
/// (`LARP_SUBMIT_AHEAD_WAIT=worker`, `crate::queue::run_written`): it holds
/// the recordings (and so their lists of ours) until it is done.
pub(crate) struct Closed {
    t0: std::time::Instant,
    closed_us: u64,
    lists: usize,
    /// The lists as given, a null for each recording ([`Self::slots`]).
    out: Vec<This>,
    slots: Vec<Option<Arc<Recording>>>,
    /// The recordings not done when they were closed.
    pending: Vec<Arc<Recording>>,
    /// [`SUBMITTING`] while the submission is waited for.
    priority: Option<Submission>,
    /// The wait runs on the thread that closed them: the title's.
    here: bool,
    /// [`Self::urgent`] put every queued one of `pending` at the front of
    /// [`READY`], in [`work_key`] order: [`Self::wait`] does not promote
    /// them a second time.
    promoted: bool,
}

// SAFETY: the title's lists in `out` are only passed through, and the
// recordings are shared with threads of ours already. `Submission` is a count.
unsafe impl Send for Closed {}

/// Closes the lists of a submission (as written down), in order: the first
/// half of [`submitted`]. `here`: the caller waits for them itself.
///
/// Batch-aware submission drain (VODKA v0.7.3): marks the entire batch
/// `required` upfront so workers immediately preempt background/next-frame lists
/// and inherit `ABOVE_NORMAL` priority on demand, promotes still-queued recordings
/// largest-first to the front of [`READY`], wakes idle workers, and lets the
/// submitting thread steal & translate queued work before waiting on in-flight lists.
pub(crate) fn close(lists: &[This], here: bool) -> Closed {
    let thin_t0 = std::time::Instant::now();
    let prioritize = early_priority();
    let mut priority = None;
    let mut out = Vec::with_capacity(lists.len());
    let mut slots: Vec<Option<Arc<Recording>>> = Vec::with_capacity(lists.len());
    let mut pending: Vec<Arc<Recording>> = Vec::new();
    // Pre-mark every incomplete recording in this batch before closing any list
    // so workers waking or hitting a chunk boundary immediately see the full
    // batch (including large recordings near the end of `lists`).
    if prioritize && lists.len() > 1 {
        let mut marked_any = false;
        for &l in lists {
            if is_front(l)
                && let Some(r) = &locked_front(l).recording
                && !r.done()
            {
                priority.get_or_insert_with(Submission::begin);
                marked_any |= r.mark_required();
            }
        }
        if marked_any {
            mark_required_gen();
        }
    }
    for &l in lists {
        if !is_front(l) {
            out.push(l);
            slots.push(None);
            continue;
        }
        let mut front = locked_front(l);
        // Workers may take work while this loop closes the rest of the batch.
        if prioritize && let Some(r) = &front.recording && !r.done() {
            priority.get_or_insert_with(Submission::begin);
            if r.mark_required() {
                mark_required_gen();
            }
        }
        front.close();
        front.submitted = true;
        if let Some(recording) = front.recording.clone() {
            if !recording.done() {
                pending.push(recording.clone());
            }
            out.push(std::ptr::null());
            slots.push(Some(recording));
        }
    }
    let mut closed = Closed {
        t0: thin_t0,
        closed_us: 0,
        lists: lists.len(),
        out,
        slots,
        pending,
        priority,
        here,
        promoted: false,
    };
    if wait_help() {
        closed.urgent();
    }
    closed.closed_us = thin_t0.elapsed().as_micros() as u64;
    if !here {
        // What the title's thread spent on the submission ([`Closed::wait`]
        // runs elsewhere).
        crate::host::note_hitch_us(crate::host::HITCH_THIN_WAIT, closed.closed_us);
    }
    closed
}

impl Closed {
    /// The title's lists submitted.
    pub(crate) fn lists(&self) -> usize {
        self.lists
    }

    /// Marks the recordings still to translate `required`, counts the
    /// submission in [`SUBMITTING`] until waited for ([`wait_help`]), moves
    /// still-queued ones to the front of [`READY`] in `work_key` order, and
    /// wakes idle workers immediately — even when [`early_priority`] already
    /// set `required` during [`close`].
    fn urgent(&mut self) {
        self.pending.retain(|r| !r.done());
        if self.pending.is_empty() {
            return;
        }
        let mut marked = false;
        for rec in &self.pending {
            marked |= rec.mark_required();
        }
        if marked {
            mark_required_gen();
        }
        self.priority.get_or_insert_with(Submission::begin);
        if priority_mode() == PriorityMode::Demand {
            for rec in &self.pending {
                boost_owner(rec, false);
            }
        }
        // The order [`promote_pending`] would put them in (copies and
        // compute first), so the wait claims from the front as it would.
        sort_pending(&mut self.pending, largest_first());
        let wake = {
            let mut ready = held(&READY);
            if ready.queue.is_empty() {
                0
            } else if self.pending.len() == 1 {
                let target = &self.pending[0];
                if let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, target))
                    && let Some(r) = ready.queue.remove(pos)
                {
                    ready.queue.push_front(r);
                    ready.reserve_wakes(usize::from(!self.here))
                } else {
                    0
                }
            } else {
                drop(ready);
                let ranks = PendingRanks::of(&self.pending);
                let mut slots = smallvec::SmallVec::<[Option<Arc<Recording>>; PENDING_FEW]>::new();
                slots.resize_with(self.pending.len(), || None);
                let mut ready = held(&READY);
                let moved = move_ranked(&mut ready.queue, &ranks, &mut slots);
                // The waiter takes one itself.
                ready.reserve_wakes(moved.saturating_sub(usize::from(self.here)))
            }
        };
        self.promoted = true;
        wake_workers(wake);
    }

    /// The lists of ours for the submission's title lists, in order, each
    /// translated to its end: the second half of [`submitted`], on whichever
    /// thread waits (the title's, or `larp-submit-ahead`'s).
    pub(crate) fn wait(self) -> Translated {
        let Closed { t0: thin_t0, closed_us, lists, mut out, mut slots, mut pending, priority, here, promoted } = self;
        let wait_t0 = std::time::Instant::now();
        let threshold = trace_us();
        let by_size = largest_first();
        let demand_boost = priority_mode() == PriorityMode::Demand;
        let mut inline_us = 0u64;
        let mut sleep_us = 0u64;
        let mut inline_lists = 0usize;
        let mut waits = 0usize;
        let mut takeovers = 0usize;
        let mut tail_boosts = 0usize;
        let mut tail_wait = TailWait::default();
        pending.retain(|r| !r.done());
        let incomplete = pending.len();
        if !pending.is_empty() {
            // Immediately elevate any worker already translating an in-flight
            // recording from this batch so it runs in parallel with our inline work.
            if demand_boost {
                for rec in &pending {
                    boost_owner(rec, false);
                }
            }
            let mut run_inline = |rec: Arc<Recording>| {
                let start = (threshold != 0).then(std::time::Instant::now);
                rec.run_guarded();
                if let Some(start) = start {
                    inline_us += start.elapsed().as_micros() as u64;
                    inline_lists += 1;
                }
            };
            // Claim the first (largest) queued recording and leave the rest at the
            // front of `READY` for workers, waking any idle workers immediately.
            // Already at the front, in order, with workers woken ([`Self::urgent`],
            // `LARP_THIN_WAIT_HELP`): the loop's first look claims the first, so
            // `READY` is not taken and walked again for the same promotion.
            if !promoted {
                let (first, wake) = promote_pending(&mut pending, &READY, by_size);
                wake_workers(wake);
                if let Some(rec) = first {
                    run_inline(rec);
                }
            }
            // Ranked once: `pending` only loses finished recordings below, so
            // the others keep their order, and a finished one is never queued
            // ([`Recording::run_inner`] unschedules it at CLOSE).
            let ranks = PendingRanks::of(&pending);
            // Drain all remaining incomplete recordings: prefer stealing any
            // queued item in this batch over sleeping on an in-flight item.
            let mut check_ready = true;
            let asks = ask_takeover();
            // On alike cores only the serial tail is asked for; `pending` only
            // shrinks, so once on this stays on (no stale `asked`).
            let mode = takeover_mode();
            let alike = !cfg!(test) && !hybrid_host();
            // The recording asked for last (`takeover` set on it).
            let mut asked: Option<Arc<Recording>> = None;
            loop {
                pending.retain(|r| !r.done());
                if pending.is_empty() {
                    break;
                }
                let tail_fast = !cfg!(test)
                    && mode == cores::TakeoverMode::Auto
                    && pending.len() == 1
                    && !on_slow_core();
                let take_over = asks || tail_fast || (alike && alike_cores_tail(mode, false, pending.len()));
                let want_req = if tail_fast { TAKEOVER_TAIL } else { TAKEOVER_SLOW };
                if check_ready {
                    // The ranks are made before `READY` is taken, and the queue is
                    // looked through once under it ([`claim_ranked`]), not once per
                    // pending list: at 18-25k draws a frame a submission has many
                    // lists pending while every translating thread takes `READY`
                    // at its chunk boundaries.
                    let claimed = claim_ranked(&mut held(&READY).queue, |r| ranks.rank(r));
                    if let Some(rec) = claimed {
                        run_inline(rec);
                        continue;
                    }
                    // All remaining recordings are closed and actively running on
                    // workers (none can be re-queued while `required` or with
                    // `SUBMITTING == 0`); skip re-locking `READY` unless a wait times out.
                    check_ready = false;
                }
                if demand_boost {
                    for rec in &pending {
                        boost_owner(rec, false);
                    }
                }
                // All remaining recordings are actively running on `larp-list-*`
                // threads; wait on the first (largest) one. Its serial tail is the
                // submission's critical path: rather than sleep while a thread of
                // ours translates it on a slower core, ask for it, and translate
                // the rest here once that thread gives it up at its next chunk
                // (`LARP_THIN_TAKEOVER`). Only this one is asked for, so the others
                // keep running in parallel on their threads. One translated on a
                // slower core (or already given up) is asked for before the first
                // when that runs on a fast core ([`takeover_target`],
                // `LARP_THIN_TAKEOVER_SLOW=0` keeps the first).
                let target = if take_over && takeover_slow_first() {
                    takeover_target(&pending, asked.as_ref()).clone()
                } else {
                    pending[0].clone()
                };
                if take_over {
                    // Asked for one before: no longer, unless it was given up
                    // meanwhile (its thread looks under its lock), then it is
                    // taken here.
                    if let Some(old) = asked.take_if(|a| !Arc::ptr_eq(a, &target)) {
                        old.takeover.store(TAKEOVER_NONE, Release);
                        if !old.done() && held(&old.inner).take_yielded() {
                            takeovers += 1;
                            run_inline(old);
                            continue;
                        }
                    }
                    if target.takeover.load(Relaxed) != want_req {
                        target.takeover.store(want_req, Release);
                    }
                    asked = Some(target.clone());
                }
                let mut inner = held(&target.inner);
                if inner.take_yielded() {
                    drop(inner);
                    takeovers += 1;
                    run_inline(target);
                    continue;
                }
                if !target.done() {
                    let start = (threshold != 0).then(std::time::Instant::now);
                    let tail = tail_boost();
                    let token = tail.map_or(0, |_| target.owner.load(Acquire));
                    let timeout = tail_wait.timeout(token);
                    let outcome = target.wait_for_change(inner, true, timeout);
                    if let Some(tail) = tail
                        && tail_wait.elapsed(token, timeout, outcome)
                        && tail.timed_out(&target, token, &WORKER_SLOTS, set_tail_priority_os)
                    {
                        tail_boosts += 1;
                    }
                    if let Some(start) = start {
                        sleep_us += start.elapsed().as_micros() as u64;
                        waits += 1;
                    }
                    if outcome == WaitOutcome::Takeover {
                        takeovers += 1;
                        run_inline(target);
                        continue;
                    }
                    // A pending list not marked `required` (early priority off)
                    // can be handed back to `READY` at a chunk boundary
                    // (`handoff`, `yield_excess`): look there again at once
                    // rather than after the next 2 ms timeout.
                    if recheck_ready(outcome == WaitOutcome::Notified, &pending) {
                        check_ready = true;
                    }
                }
            }
        }
        drop(priority);
        let last_done = if threshold != 0 && thin_t0.elapsed().as_micros() >= u128::from(threshold) {
            trace::last_done(&slots, thin_t0)
        } else {
            None
        };
        // Resolve placeholders in submission order in the original output buffer.
        // Only a missing translated list removes a slot, so written never passes i.
        let mut written = 0;
        // Keep the original slots alive through detach. Only a missing
        // back drops its reference here, as before.
        for (i, slot) in slots.iter_mut().enumerate() {
            let list = match slot {
                None => out[i],
                Some(recording) => {
                    let back = recording.back();
                    if back.is_null() {
                        *slot = None;
                        continue;
                    }
                    back
                }
            };
            out[written] = list;
            written += 1;
        }
        out.truncate(written);
        let total_us = thin_t0.elapsed().as_micros() as u64;
        if here {
            crate::host::note_hitch_us(crate::host::HITCH_THIN_WAIT, total_us);
        }
        if threshold != 0 && total_us >= threshold {
            // Away from the title's thread: from the close, the time it was
            // queued for the waiting thread included.
            let queued_us = ((wait_t0 - thin_t0).as_micros() as u64).saturating_sub(closed_us);
            tracing::info!(
                total_us, closed_us, queued_us, inline_us, sleep_us, inline_lists, waits, takeovers, incomplete,
                tail_boosts = (tail_boosts != 0).then_some(tail_boosts),
                lists, here,
                other_us = total_us.saturating_sub(closed_us + queued_us + inline_us + sleep_us),
                "deferred lists: submission time on the calling thread"
            );
            if let Some(t) = last_done {
                t.report(thin_t0);
            }
        }
        Translated { lists: out, _kept: slots }
    }
}

/// Before the title rewrites a global block's table (once a frame): while the
/// returned guard lives, each persistent table this thread writes is kept from
/// the draws being translated, from its first write on ([`table_writing`]).
/// The caller lets one rewrite run at a time (the front end's lock): a rewrite
/// takes tables' locks in the order it writes them. (Waiting first for
/// everything handed over to be translated cost the title's threads ~119 ms a
/// frame at a heavy spot.)
pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

/// The title's persistent tables: 62 global blocks, two frame halves each. A
/// set of them is a `u128`; more tables would share locks.
const TABLES: usize = 128;

/// Per persistent table, a lock per translating thread (and one for the
/// others), each on its own cache line: a draw being translated reads a table
/// under its thread's ([`reading`]); a rewrite takes them all. With one lock
/// for all tables every draw stayed out of any rewrite: in a trace of a heavy
/// spot, seven or eight of eight translating threads stood at it a quarter of
/// the time a submission waited for them. A draw holds one table's lock at a
/// time and waits for no other, so a rewrite may take them in any order.
#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] = [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

/// The locks a table has in use: one for each translating thread and one for
/// the others.
fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    /// This thread's lock of each table.
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    /// A rewrite is under way on this thread (what it hands over then goes to
    /// threads of ours, whatever [`adapt`] says), the tables it has locked,
    /// and their locks.
    static REWRITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static REWRITE_PREV_PRIO: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A rewrite of a global table under way on this thread (not `Send`: the locks
/// it takes are the thread's).
pub(crate) struct Rewriting {
    _thread: std::marker::PhantomData<*const ()>,
    // Dropped after Rewriting::drop releases every lane and restores priority.
    _tail: Option<TailWriter<'static>>,
}

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(true);
        Rewriting { _thread: std::marker::PhantomData, _tail: tail_boost().map(TailBoost::writer) }
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        REWRITING.set(false);
        HELD.with_borrow_mut(Vec::clear);
        // Lanes first, then the tables' ownership: a rewrite waiting for one
        // finds its lanes free once it owns it.
        let me = rewriter_cell();
        let mut locked = LOCKED.replace(0);
        while locked != 0 {
            let table = locked.trailing_zeros() as usize;
            locked &= locked - 1;
            let _ = OWNER[table].compare_exchange(me, std::ptr::null_mut(), AcqRel, Relaxed);
        }
        if let Some(previous) = REWRITE_PREV_PRIO.take() {
            set_rewrite_priority(previous);
        }
    }
}

fn set_rewrite_priority(level: i32) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    #[cfg(test)]
    HELD.with_borrow(|held| assert!(held.is_empty(), "priority changed while holding table locks"));
    // SAFETY: the rewrite and its non-Send guard run on this same thread.
    unsafe { SetThreadPriority(GetCurrentThread(), level) != 0 }
}

fn elevate_writer() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
    };
    let level = if tail_boost().is_some_and(TailBoost::writer_needs_highest) {
        THREAD_PRIORITY_HIGHEST
    } else {
        THREAD_PRIORITY_ABOVE_NORMAL
    };
    // SAFETY: synchronous query on this thread. The error sentinel is i32::MAX.
    let before = unsafe { GetThreadPriority(GetCurrentThread()) };
    if before < level && set_rewrite_priority(level) {
        REWRITE_PREV_PRIO.set(Some(before));
    }
}

/// Whether this thread is rewriting a global table.
pub(crate) fn rewriting() -> bool {
    REWRITING.get()
}

/// Persistent table `i` is about to be written on this thread: in a rewrite,
/// no draw reads it until the rewrite ends.
pub(crate) fn table_writing(i: u32) {
    if i as usize >= TABLES {
        // Tables past the locks' count share them (more waiting, no lock missed): said once.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(table = i, locks = TABLES, "deferred lists: a table past the lock count; it shares a lock"));
    }
    let table = i as usize % TABLES;
    if !REWRITING.get() || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    if LOCKED.get() == 0 && priority_mode().peak_priority() > 0 {
        elevate_writer();
    }
    // Marked either way: a table given up is not asked for again.
    let owned = own_table(table);
    LOCKED.set(LOCKED.get() | 1 << table);
    if !owned {
        return;
    }
    HELD.with_borrow_mut(|held| {
        let shards = &LOCKS[table][..lanes()];
        // Grow before taking the first lane so allocation never stalls
        // readers behind a partially acquired table.
        held.reserve(shards.len());
        held.extend(shards.iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
}

/// Per persistent table, the rewrite that holds its locks: that thread's
/// [`rewriter_cell`], or null.
///
/// Rewrites of different global blocks may run at once (the front end's
/// sharded bind lock, `LARP_LOCK_SHARD`), and a rewrite takes tables in the
/// order it writes them, so two rewrites can each want a table the other
/// holds. A rewrite waits for a table's owner only while that owner does not
/// (through the owners it waits for) wait for this rewrite; where it would,
/// the waiting rewrite goes on without that table's lock, as the title itself
/// does (no wait cycle ever forms, [`own_table`]). Draws hold one table's lane
/// at a time and wait for no other lock, so an owner always gets its lanes.
static OWNER: [std::sync::atomic::AtomicPtr<AtomicUsize>; TABLES] =
    [const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; TABLES];

/// Rewrites that went on without a table's lock to break a wait cycle.
static OWNER_GAVE_UP: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// What this thread's rewrite waits for: a table + 1, or 0. Leaked once
    /// per rewriting thread so that other rewrites can follow it.
    static REWRITER: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
}

fn rewriter_cell() -> *mut AtomicUsize {
    REWRITER.with(|c| std::ptr::from_ref::<AtomicUsize>(c).cast_mut())
}

/// Whether the owners `table` waits on lead back to `me` (a wait cycle).
fn waits_on(table: usize, me: *mut AtomicUsize) -> bool {
    let mut table = table;
    // A chain visits each table at most once unless it cycles elsewhere.
    for _ in 0..=TABLES {
        let owner = OWNER[table].load(SeqCst);
        if owner.is_null() {
            return false;
        }
        if owner == me {
            return true;
        }
        // SAFETY: cells are leaked, never freed.
        let waiting = unsafe { &*owner }.load(SeqCst);
        if waiting == 0 {
            return false;
        }
        table = waiting - 1;
    }
    false
}

/// Makes this thread's rewrite the owner of `table`, waiting for another
/// owner's rewrite to end, unless that one waits (through others) for this
/// one: then `false`, and this rewrite writes the table unlocked. A cycle is
/// stable (each in it waits), so one of its rewrites sees it and goes on; a
/// chain seen once may be torn (an owner ending and waiting anew between
/// reads), so it must be seen twice, a yield apart.
fn own_table(table: usize) -> bool {
    let me = rewriter_cell();
    // SAFETY: this thread's leaked cell.
    let cell = unsafe { &*me };
    let mut round = 0u32;
    let mut seen = false;
    loop {
        match OWNER[table].compare_exchange(std::ptr::null_mut(), me, SeqCst, SeqCst) {
            Ok(_) => {
                cell.store(0, SeqCst);
                return true;
            }
            Err(owner) if owner == me => {
                cell.store(0, SeqCst);
                return true;
            }
            Err(_) => {}
        }
        cell.store(table + 1, SeqCst);
        if waits_on(table, me) {
            if seen {
                cell.store(0, SeqCst);
                let gave_up = OWNER_GAVE_UP.fetch_add(1, Relaxed) + 1;
                if gave_up.is_power_of_two() {
                    tracing::debug!(table, gave_up, "deferred lists: two rewrites wanted each other's table; one went on without its lock");
                }
                return false;
            }
            seen = true;
            std::thread::yield_now();
            continue;
        }
        seen = false;
        round = round.wrapping_add(1);
        if round <= 64 {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// Protect a draw's snapshot of table `i` and its write count. Descriptor
/// construction can proceed from those words after releasing this guard.
pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// The words of a call.

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
    /// Retain any COM object pointer carried by this argument.
    #[inline]
    fn retain(self, _front: &mut Front) {}
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64);
impl Word for This {
    #[inline]
    fn word(self) -> u64 {
        self as u64
    }
    #[inline]
    fn unword(w: u64) -> Self {
        w as This
    }
    #[inline]
    fn retain(self, front: &mut Front) {
        front.retain(self);
    }
}
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title
/// calls, and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        fn plain_name(op: u64) -> &'static str {
            match op {
                $(n if n == Plain::$op as u64 => stringify!($op),)*
                _ => "UNKNOWN",
            }
        }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let f = front(this);
            $(Word::retain($a, f);)*
            f.put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; made on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
// after(19) .. after(21): UAV clears and discards, recorded where the list has them (not in this line:
// its list table leaves those methods unimplemented, so they are not written down).

/// Only translation that can be discarded with a fresh, unshared back.
/// RESET's initial pipeline is just stored. SET_PIPELINE logs first use,
/// TOPOLOGY can warn once, TABLE can populate persistent layouts and TARGETS
/// can publish G-buffer bindings. Keep all of those and unknown opcodes.
#[inline]
const fn is_pure_state_op(op: u64) -> bool {
    matches!(
        op,
        RESET | CLOSE | VIEWPORTS | SCISSORS | BLEND_FACTOR | HEAPS | COMPUTE_CONSTANTS
            | GRAPHICS_CONSTANTS | INDEX_BUFFER | VERTEX_BUFFERS | ROOT_VIEW
    ) || op == Plain::COMPUTE_CONSTANT as u64
        || op == Plain::GRAPHICS_CONSTANT as u64
        // Capture, quad counters and CBV writer tracking run at translation
        // under diagnostics. ROOT_VIEW already took its size on the front.
        || (!cfg!(feature = "diagnostics")
            && (op == Plain::STENCIL_REF as u64
                || op == Plain::DEPTH_BOUNDS as u64
                || op == Plain::QUAD_MASK as u64
                || op == Plain::COMPUTE_VIEW as u64
                || op == Plain::GRAPHICS_VIEW as u64))
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A render target or depth view's record: as large as `RtvRecord` (the
/// title's view slots are 128 bytes apart).
const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a view slot the title passes (larger than a record).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            )
        };
    }
    words
}

// ---------------------------------------------------------------------------
// The methods that write their calls down.

extern "system" fn list_close(this: This) -> HRESULT {
    locked_front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    locked_front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

/// A block handed out by [`allocate_upload`]: ours until the list of ours
/// takes it (its stream's `UPLOAD`).
struct Upload {
    block: Vec<u8>,
    place: u64,
    size: u64,
    #[cfg(test)]
    _lifetime: Option<Arc<()>>,
}

/// As [`super::allocate_upload`]: the block is made now (the title writes
/// it at once); the list of ours keeps it and its state is told its range
/// in order.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut f = locked_front(this);
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        // Not null: without the deferral a block is handed out whatever the
        // list's state, and the title reads through what it is given.
        f.unrecorded.push(block);
        return place;
    }
    // (Moving the vector keeps its heap block where it is.)
    let upload = Box::new(Upload {
        block,
        place: place as u64,
        size,
        #[cfg(test)]
        _lifetime: None,
    });
    f.put(UPLOAD, &[Box::into_raw(upload) as u64]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: the title passes `count` barriers.
        let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in slice {
            f.retain(b.first);
            if b.kind == 1 {
                f.retain(b.second as This);
            }
        }
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

/// `D3D12_BARRIER_GROUP` as the title builds it (`crate::barriers`): its
/// records' size by kind (global, texture, buffer).
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);
fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}
/// The most groups and records a call has (as `crate::barriers` reads them).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

/// The groups and their records copied: `(count, carried)`, then per group
/// its kind and count, then the records. Not carried (a group of a kind
/// unknown, too many): null groups, which `crate::barriers` takes as a full
/// barrier.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: the title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        gs.iter().all(|g| {
            group_record_size(g.kind).is_some() && (g.count == 0 || (!g.records.is_null() && g.count <= MOST_RECORDS))
        })
    };
    if !carried {
        front(this).put(BARRIER_GROUPS, &[u64::from(count), 0]);
        return;
    }
    // SAFETY: as above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let f = front(this);
    let mut args: smallvec::SmallVec<[u64; 10]> = smallvec::SmallVec::with_capacity(2 + gs.len());
    args.push(u64::from(count));
    args.push(1);
    let mut blobs: smallvec::SmallVec<[&[u8]; 8]> = smallvec::SmallVec::with_capacity(gs.len());
    for g in gs {
        args.push(u64::from(g.kind) | u64::from(g.count) << 32);
        let size = group_record_size(g.kind).unwrap_or(0);
        let bytes = bytes_of(g.records, size * g.count as usize);
        // Retain every `ID3D12Resource*` referenced by texture (offset 24, stride 64)
        // or buffer (offset 16, stride 40) barrier records.
        let res_off = match g.kind {
            1 => Some(24usize),
            2 => Some(16usize),
            _ => None,
        };
        if let Some(off) = res_off
            && size >= off + size_of::<usize>()
        {
            for rec in bytes.chunks_exact(size) {
                let raw = usize::from_ne_bytes(rec[off..off + size_of::<usize>()].try_into().unwrap());
                f.retain(raw as This);
            }
        }
        blobs.push(bytes);
    }
    f.put_with(BARRIER_GROUPS, &args, &blobs);
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if count > 0 {
        // SAFETY: the title passes `count` descriptor heap pointers.
        for &heap in unsafe { std::slice::from_raw_parts(items, count as usize) } {
            f.retain(heap);
        }
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

/// A table bound: with the layout of the fill this thread made just before
/// (`crate::tablefill::noted`, taken now: it is this thread's).
fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    front(this).put(
        TABLE,
        &[u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32, handle, noted.unwrap_or(0)],
    );
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

/// A root shader resource or unordered access view: with the size the
/// engine's setter stored on this thread (`crate::rootsize`, taken now).
fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    front(this).put(ROOT_VIEW, &[u64::from(compute) | u64::from(slot) << 32, address, size]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views 128 bytes apart.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let f = front(this);
    // SAFETY: checked non-null; the title passes copy locations.
    unsafe {
        f.retain((*dst).resource);
        f.retain((*src).resource);
    }
    let boxed = !source_box.is_null();
    f.put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// The calls made of the words.

/// Only for unconsumed words. Translation itself takes ownership of each
/// UPLOAD, so finished chunks must never be passed here.
fn discard_uploads(stream: &[u64]) {
    for (op, args) in commands(stream) {
        if op == UPLOAD {
            // SAFETY: allocate_upload records each owned box exactly once.
            unsafe { drop(Box::from_raw(args[0] as *mut Upload)) };
        }
    }
}

/// Both translation and abandonment must skip complete payloads, including
/// inline data that happens to look like an upload command.
#[inline]
fn commands(mut stream: &[u64]) -> impl Iterator<Item = (u64, &[u64])> {
    std::iter::from_fn(move || {
        let (&header, rest) = stream.split_first()?;
        let (args, next) = rest.split_at(((header >> 16) as usize).min(rest.len()));
        stream = next;
        Some((header & 0xffff, args))
    })
}

#[inline(always)]
fn word(w: &[u64], i: usize) -> u64 {
    w.get(i).copied().unwrap_or(0)
}

/// Typed slice of `count` values packed into `w[from..]` (alignment <= 8).
#[inline]
fn at_slice<T>(w: &[u64], from: usize, count: usize) -> &[T] {
    debug_assert!(align_of::<T>() <= align_of::<u64>());
    if count == 0 || from >= w.len() {
        return &[];
    }
    let avail_bytes = (w.len() - from) * size_of::<u64>();
    let Some(need_bytes) = count.checked_mul(size_of::<T>()) else {
        return &[];
    };
    if need_bytes > avail_bytes {
        return &[];
    }
    // SAFETY: `w[from..]` is 8-byte aligned and holds at least `need_bytes` bytes.
    unsafe { std::slice::from_raw_parts(w[from..].as_ptr().cast::<T>(), count) }
}

fn op_name(op: u64) -> &'static str {
    match op {
        RESET => "RESET",
        CLOSE => "CLOSE",
        UPLOAD => "UPLOAD",
        BARRIER => "BARRIER",
        BARRIER_GROUPS => "BARRIER_GROUPS",
        VIEWPORTS => "VIEWPORTS",
        SCISSORS => "SCISSORS",
        BLEND_FACTOR => "BLEND_FACTOR",
        HEAPS => "HEAPS",
        COMPUTE_CONSTANTS => "COMPUTE_CONSTANTS",
        GRAPHICS_CONSTANTS => "GRAPHICS_CONSTANTS",
        INDEX_BUFFER => "INDEX_BUFFER",
        VERTEX_BUFFERS => "VERTEX_BUFFERS",
        TARGETS => "TARGETS",
        CLEAR_RTV => "CLEAR_RTV",
        CLEAR_DSV => "CLEAR_DSV",
        COPY_TEXTURE => "COPY_TEXTURE",
        TABLE => "TABLE",
        ROOT_VIEW => "ROOT_VIEW",
        _ => plain_name(op),
    }
}

/// Makes the calls of a stream on `list`: how many, and whether the last
/// one closed it. A recording let go of passes its calls over (all but
/// its reset and close, and the upload blocks it took).
// Kept out of its one caller: with training data the compiler can merge all of
// this into the worker thread's closure and copy its loop without end. Adapted
// from Vodka Continued 5e4013d0 (ClemEsBot1, GPL-3.0-or-later).
#[inline(never)]
fn translate(list: This, stream: &[u64], abandoned: &AtomicBool) -> (u64, bool) {
    let (mut calls, mut closed) = (0u64, false);
    let mut counts = ChunkCounts::default();
    let mut skip = abandoned.load(Acquire);
    let trace_op_us = trace_us().min(4_000);
    let trace_ops = trace_op_us > 0;
    // Helper re-borrows `back` freshly per opcode so cold `super::*` calls
    // (such as `RESET`, `WAIT_*`, `WRITE*`, `CLOSE`) never alias an active recording borrow.
    let back_mut = || -> &mut Recorded {
        // SAFETY: `list` is always a non-thin back `List` owned exclusively by this translator.
        unsafe { super::recording(list) }
    };
    for (op, w) in commands(stream) {
        calls += 1;
        if calls % 64 == 0 {
            skip = abandoned.load(Acquire);
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let Upload { block, place, size, .. } = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            let back = back_mut();
            back.uploads.push(block);
            if back.host.is_some() && !skip {
                back.state.upload_block(place, size);
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        let op_t0 = trace_ops.then(std::time::Instant::now);
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            op if op == Plain::SET_PIPELINE as u64 => {
                let _zone = larp_tracy::zone_fine!("list: set pipeline");
                let pipeline = word(w, 0) as This;
                crate::pipeline::bound(pipeline);
                super::with_back_state(back_mut(), |_, s| s.set_pipeline(pipeline));
            }
            TABLE => {
                let _zone = larp_tracy::zone_fine!("list: table");
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                super::with_back_state(back_mut(), |_, s| s.set_table_noted(compute, slot, handle, layout));
            }
            ROOT_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                super::with_back_state(back_mut(), |_, s| s.set_view(compute, slot, address, size));
            }
            op if op == Plain::GRAPHICS_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(false, slot, address, false);
                super::with_back_state(back_mut(), |_, s| s.set_view(false, slot, address, 0));
            }
            op if op == Plain::COMPUTE_VIEW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(true, slot, address, false);
                super::with_back_state(back_mut(), |_, s| s.set_view(true, slot, address, 0));
            }
            op if op == Plain::GRAPHICS_CONSTANT as u64 => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back_mut(), |_, s| s.set_constants(false, slot, &[value], offset));
            }
            op if op == Plain::COMPUTE_CONSTANT as u64 => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back_mut(), |_, s| s.set_constants(true, slot, &[value], offset));
            }
            GRAPHICS_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(back_mut(), |_, s| s.set_constants(false, slot, values, offset));
            }
            COMPUTE_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(back_mut(), |_, s| s.set_constants(true, slot, values, offset));
            }
            op if op == Plain::DRAW_INDEXED as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (indices, instances, first, base, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as i32,
                    word(w, 4) as u32,
                );
                super::with_back_state(back_mut(), |host, s| {
                    s.draw_indexed(host, indices, instances, first, base, first_instance)
                });
            }
            op if op == Plain::DRAW as u64 => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (vertices, instances, first, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                super::with_back_state(back_mut(), |host, s| {
                    s.draw(host, vertices, instances, first, first_instance)
                });
            }
            op if op == Plain::DISPATCH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                counts.dispatches += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back_mut(), |host, s| s.dispatch(host, x, y, z, false));
            }
            op if op == Plain::DISPATCH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                counts.dispatches += 1;
                let (x, y, z, flags) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                #[cfg(feature = "diagnostics")]
                super::note_dispatch_x_flags(flags);
                let threads = flags & super::USE_THREAD_DIMENSIONS != 0;
                super::with_back_state(back_mut(), |host, s| s.dispatch(host, x, y, z, threads));
            }
            op if op == Plain::DISPATCH_MESH as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                if y * z != 1 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)")
                    });
                }
                super::with_back_state(back_mut(), |host, s| s.dispatch_mesh(host, x));
            }
            op if op == Plain::DISPATCH_MESH_X as u64 => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, indirect) = (word(w, 0) as u32, word(w, 2));
                if indirect != 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
                } else {
                    super::with_back_state(back_mut(), |host, s| s.dispatch_mesh(host, x));
                }
            }
            op if op == Plain::EXECUTE_INDIRECT as u64 => {
                counts.draws += 1;
                super::execute_indirect_back(
                    back_mut(),
                    word(w, 0) as This,
                    word(w, 1) as u32,
                    word(w, 2) as This,
                    word(w, 3),
                    word(w, 4) as This,
                    word(w, 5),
                );
            }
            VERTEX_BUFFERS => {
                let _zone = larp_tracy::zone_fine!("list: vertex buffers");
                let (start, count) = (w[0] as u32, (w[0] >> 32) as u32);
                if w[1] == 0 {
                    super::with_back_state(back_mut(), |_, s| s.clear_vertex_buffers(start, count));
                } else {
                    let views = at_slice::<VertexView>(w, 2, count as usize);
                    super::with_back_state(back_mut(), |_, s| s.set_vertex_buffers(start, views));
                }
            }
            INDEX_BUFFER => {
                let _zone = larp_tracy::zone_fine!("list: index buffer");
                let view = at_slice::<IndexView>(w, 1, n).first();
                super::with_back_state(back_mut(), |_, s| s.set_index_buffer(view));
            }
            op if op == Plain::TOPOLOGY as u64 => {
                let topology = word(w, 0) as u32;
                super::with_back_state(back_mut(), |host, s| s.set_topology(host, topology));
            }
            VIEWPORTS => {
                let items = at_slice::<D3D12_VIEWPORT>(w, 1, n);
                super::with_back_state(back_mut(), |host, s| s.set_viewports(host, items));
            }
            SCISSORS => {
                let items = at_slice::<RECT>(w, 1, n);
                super::with_back_state(back_mut(), |host, s| s.set_scissors(host, items));
            }
            op if op == Plain::STENCIL_REF as u64 => {
                let reference = word(w, 0) as u32;
                super::with_back_state(back_mut(), |host, s| s.set_stencil_ref(host, reference));
            }
            BLEND_FACTOR => {
                let factor = at_slice::<[f32; 4]>(w, 1, n).first();
                super::with_back_state(back_mut(), |host, s| s.set_blend_factor(host, factor));
            }
            op if op == Plain::DEPTH_BOUNDS as u64 => {
                let (min, max) = (f32::unword(word(w, 0)), f32::unword(word(w, 1)));
                super::with_back_state(back_mut(), |host, s| s.set_depth_bounds(host, min, max));
            }
            op if op == Plain::QUAD_MASK as u64 => {
                let mask = word(w, 0);
                super::with_back_state(back_mut(), |_, s| s.set_quad_mask(mask));
            }
            HEAPS => {
                let items = at_slice::<This>(w, 1, n);
                super::with_back_state(back_mut(), |_, s| s.set_heaps(items));
            }
            TARGETS => {
                let _zone = larp_tracy::zone_fine!("list: targets");
                let count = n.min(8);
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(count) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(count) } else { 0 };
                super::with_back_state(back_mut(), |host, s| s.set_targets(host, &handles[..count], depth));
            }
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
            CLOSE => {
                super::close(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => {
                let carried = w.get(1) == Some(&1);
                if !carried {
                    super::barrier_groups(list, n as u32, std::ptr::null());
                    continue;
                }
                let mut groups: smallvec::SmallVec<[Group; 8]> = smallvec::SmallVec::with_capacity(n);
                let mut from = 2 + n;
                for k in 0..n {
                    let head = w[2 + k];
                    let (kind, count) = (head as u32, (head >> 32) as u32);
                    let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                    groups.push(Group { kind, count, records: at(w, from, bytes) });
                    from += bytes.div_ceil(8);
                }
                super::barrier_groups(list, n as u32, groups.as_ptr().cast());
            }
            CLEAR_RTV => {
                super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {
                let _ = run_plain(op, list, w);
            }
        }
        if let Some(t0) = op_t0 {
            let us = t0.elapsed().as_micros() as u64;
            if us >= trace_op_us {
                tracing::info!(
                    op,
                    name = op_name(op),
                    call = calls,
                    n,
                    ms = format_args!("{:.2}", us as f64 / 1000.0),
                    "thin_op slow"
                );
            }
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others
/// with the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    // (Kept as they are, written here so the table says so: they do not
    // touch the list.)
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod scheduler_tests;

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn the_pool_keeps_at_most_its_bytes() {
        let mut pool = Pool::new();
        // 1,024 streams grown to the most a stream may be kept at: 48 MiB
        // without the ceiling.
        for _ in 0..1024 {
            pool.keep(&mut Vec::with_capacity(16 * CHUNK));
        }
        assert!(pool.bytes <= POOL_BYTES, "{} bytes kept", pool.bytes);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        // Bigger than a stream is kept at: freed.
        let before = pool.streams.len();
        let mut pool2 = Pool::new();
        pool2.keep(&mut Vec::with_capacity(16 * CHUNK + 1));
        assert!(pool2.streams.is_empty() && pool2.bytes == 0);
        // Taking gives the bytes back, and room for another.
        let mut s = pool.take().expect("a stream kept");
        assert!(s.is_empty());
        assert_eq!(pool.streams.len(), before - 1);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        pool.keep(&mut s);
        assert_eq!(pool.streams.len(), before);
        assert!(pool.bytes <= POOL_BYTES);
    }

    #[test]
    fn only_accepted_streams_transfer_their_storage() {
        let mut pool = Pool::new();
        let mut oversized = vec![7; 16 * CHUNK + 1];
        pool.keep(&mut oversized);
        assert_eq!(oversized.len(), 16 * CHUNK + 1);

        let mut reused = vec![9; CHUNK];
        let storage = reused.as_ptr();
        pool.keep(&mut reused);
        assert_eq!(reused.capacity(), 0);
        let buffer = pool.take().unwrap();
        assert_eq!(buffer.as_ptr(), storage);
        assert!(buffer.is_empty());
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn streams_fill_local_slots_before_the_shared_pool_and_skip_oversized_buffers() {
        std::thread::spawn(|| {
            let mut streams = vec![vec![1; 16 * CHUNK + 1], vec![2; CHUNK]];
            let first = streams[1].as_ptr();
            streams.extend((1..TLS_WORDS_MAX).map(|_| vec![3; CHUNK]));
            let shared = Mutex::new(Pool::new());
            let a = vec![4; CHUNK];
            let b = vec![5; 2 * CHUNK];
            let storage = [a.as_ptr(), b.as_ptr()];
            let bytes = (a.capacity() + b.capacity()) * 8;
            streams.extend([a, vec![6; 16 * CHUNK + 1], b]);

            give_back_to(streams, &shared);
            TLS_WORDS.with_borrow(|local| {
                assert_eq!(local.len(), TLS_WORDS_MAX);
                assert_eq!(local[0].as_ptr(), first);
                assert!(local.iter().all(Vec::is_empty));
            });
            let mut pool = shared.into_inner().unwrap();
            assert_eq!(pool.streams.len(), 2);
            assert_eq!(pool.bytes, bytes);
            for ptr in storage.into_iter().rev() {
                let stream = pool.take().unwrap();
                assert!(stream.is_empty());
                assert_eq!(stream.as_ptr(), ptr);
            }
            assert_eq!(pool.bytes, 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn streams_of_the_usual_size_are_kept_as_before() {
        let mut pool = Pool::new();
        for _ in 0..2000 {
            pool.keep(&mut Vec::with_capacity(chunk() + 256));
        }
        // The count, not the bytes, is what stops them (5 MiB < 8 MiB).
        assert_eq!(pool.streams.len(), 1024);
        let mut extra = vec![42; CHUNK];
        pool.keep(&mut extra);
        assert_eq!(extra.len(), CHUNK);
        assert!(pool.bytes <= POOL_BYTES);
        while pool.take().is_some() {}
        assert_eq!(pool.bytes, 0);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    /// Methods of the list table that a list written down may keep as they
    /// are: they do not touch the list's host side, or only for PIX (a
    /// front list has no host list, so its markers are logged only).
    fn kept_as_is() -> [*const (); 6] {
        [
            super::super::list_query as *const (),
            super::super::list_release as *const (),
            object::parent_device as *const (),
            super::super::list_type as *const (),
            super::super::ignored_state as *const (),
            super::super::driver_hint as *const (),
        ]
    }

    /// Every method the list table implements is written down by a list
    /// whose calls are written down, or is one of [`kept_as_is`]: a method
    /// added to the table later and not written down would reach the front
    /// list, which has no host list, and its call would be lost.
    #[test]
    fn every_implemented_list_method_is_written_down_or_kept_on_purpose() {
        let missing = object::d3d12_object(object::missing_table::<LIST, 160>());
        let kept = kept_as_is();
        for newer in [false, true] {
            let plain = super::super::list_table(newer);
            let thin = table(newer);
            for slot in 0..160 {
                if plain[slot] == missing[slot] {
                    assert_eq!(thin[slot], missing[slot], "slot {slot} (newer {newer}) is new in the thin table only");
                    continue;
                }
                if kept.contains(&plain[slot]) {
                    continue;
                }
                assert_ne!(
                    thin[slot], plain[slot],
                    "slot {slot} (newer {newer}): implemented by the list table but not written down (thin::MINE)"
                );
            }
        }
    }
}

#[cfg(test)]
mod elision_tests;

#[cfg(test)]
mod chunk_tests {
    use super::*;

    #[test]
    fn appending_during_translation_preserves_order_and_word_addresses() {
        let mut inner = Inner::default();
        inner.chunks.push(vec![0]);
        let first = inner.next_chunk().unwrap();
        let words = first.as_ptr();
        for i in 1..=128 {
            inner.chunks.push(vec![i]);
        }
        inner.finish_chunk(first);
        for i in 1..=128 {
            let next = inner.next_chunk().unwrap();
            assert_eq!(next, [i]);
            inner.finish_chunk(next);
        }
        assert!(inner.next_chunk().is_none());
        let slots = inner.chunks.as_ptr();
        let kept = inner.take_finished();
        assert_eq!(kept.as_ptr(), slots);
        assert_eq!(kept.len(), 129);
        assert_eq!(kept[0].as_ptr(), words);
        assert_eq!(kept[128], [128]);
        assert!(inner.chunks.is_empty());
        assert_eq!(inner.finished, 0);
    }

    #[test]
    fn close_recycles_only_the_completed_prefix() {
        let mut inner = Inner::default();
        inner.chunks.extend([vec![1], vec![2], vec![3]]);
        let first = inner.next_chunk().unwrap();
        inner.finish_chunk(first);
        assert_eq!(inner.take_finished(), [vec![1]]);
        let second = inner.next_chunk().unwrap();
        assert_eq!(second, [2]);
        inner.finish_chunk(second);
        inner.chunks.push(vec![4]);
        assert_eq!(inner.take_all(), [vec![3], vec![4], vec![2]]);
    }

    #[test]
    fn drop_skips_the_slot_of_a_lost_chunk() {
        let mut inner = Inner::default();
        inner.chunks.extend([vec![1], vec![2], vec![3]]);
        let first = inner.next_chunk().unwrap();
        inner.finish_chunk(first);
        drop(inner.next_chunk().unwrap());
        assert_eq!(inner.take_all(), [vec![3], vec![1]]);
    }

    #[test]
    fn hand_over_counts_nonempty_chunks_across_a_pause() {
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        let recording = front.recording.clone().unwrap();
        // Reserve the job here so no global worker races either drain.
        held(&recording.inner).scheduled = true;
        let words = front.words.as_ptr();
        front.hand_over();
        front.hand_over();
        assert_eq!(recording.handed.load(Acquire), 1);
        assert!(recording.run(true).is_none());
        assert_eq!(recording.translated.load(Acquire), 1);
        assert!(!recording.done());
        {
            let mut inner = held(&recording.inner);
            assert!(!inner.scheduled && !inner.has_pending());
            assert_eq!(inner.finished, 1);
            assert_eq!(inner.chunks[0].as_ptr(), words);
            assert_eq!(inner.chunks[0][0] & 0xffff, RESET);
            inner.scheduled = true;
        }
        front.close();
        front.close();
        assert_eq!(recording.handed.load(Acquire), 2);
        assert_eq!(recording.translated.load(Acquire), 1);
        assert!(recording.run(false).is_none());
        assert_eq!(recording.translated.load(Acquire), 2);
        assert!(recording.done());
        let inner = held(&recording.inner);
        assert!(inner.closed && !inner.scheduled);
        assert!(inner.chunks.is_empty());
        assert_eq!(inner.finished, 0);
    }
}

#[cfg(test)]
mod table_lock_tests;

#[cfg(test)]
mod upload_tests;

#[cfg(test)]
mod wait_claim_tests {
    use super::{PENDING_FEW, PendingRanks, claim_ranked};
    use std::collections::VecDeque;

    /// What the scan per pending list found: for each in order, its first
    /// place in the queue.
    fn per_list(queue: &mut VecDeque<usize>, pending: &[usize]) -> Option<usize> {
        for p in pending {
            if let Some(pos) = queue.iter().position(|q| q == p) {
                return queue.remove(pos);
            }
        }
        None
    }

    #[test]
    fn one_pass_claim_takes_what_the_scan_per_list_took() {
        for len in [0, 1, 3, PENDING_FEW, PENDING_FEW + 1, 40] {
            for seed in 0..64usize {
                let pending: Vec<usize> = (0..len).map(|i| (i * 7 + seed * 13) % 97 + 1).collect();
                let mut queue: VecDeque<usize> = (0..30).map(|i| (i * 31 + seed * 5) % 101 + 1).collect();
                let mut expected = queue.clone();
                let ranks = PendingRanks::of_keys(pending.iter().copied(), pending.len());
                assert!(matches!(ranks, PendingRanks::Few(_)) == (len <= PENDING_FEW));
                let got = claim_ranked(&mut queue, |&q| ranks.rank_of(q));
                assert_eq!(got, per_list(&mut expected, &pending), "len {len} seed {seed}");
                assert_eq!(queue, expected, "the rest keep their order");
            }
        }
    }

    #[test]
    fn a_pending_list_named_twice_ranks_by_its_first_place() {
        let pending: Vec<usize> = (1..=PENDING_FEW + 4).chain([3]).collect();
        let ranks = PendingRanks::of_keys(pending.iter().copied(), pending.len());
        assert_eq!(ranks.rank_of(3), Some(2));
        let mut queue: VecDeque<usize> = [50, 9, 3, 2, 60].into_iter().collect();
        assert_eq!(claim_ranked(&mut queue, |&q| ranks.rank_of(q)), Some(2));
        assert_eq!(queue, [50, 9, 3, 60]);
        assert_eq!(claim_ranked(&mut queue, |&q| ranks.rank_of(q)), Some(3));
        assert_eq!(claim_ranked(&mut queue, |&q| ranks.rank_of(q)), Some(9));
        assert_eq!(claim_ranked(&mut queue, |&q| ranks.rank_of(q)), None);
        assert_eq!(queue, [50, 60]);
    }
}
