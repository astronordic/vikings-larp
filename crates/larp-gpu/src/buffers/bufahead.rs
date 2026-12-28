// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! `LARP_BUFFER_AHEAD=0|report|1` (default `1` ON; `0`/`off` disables).
//!
//! A buffer's host copy is normally created lazily on its first draw-time
//! fetch (`crate::shadow::find` / `found`), which can stall recording threads.
//! Small taken-buffer write closes call [`written`]. Descriptor writers can
//! also pass a view's address and length to that hook. The low-priority
//! `larp-bufahead` worker rechecks registrations in `crate::shadow::precreate`
//! before allocating. Work is bounded per frame (`LARP_BUFFER_AHEAD_FRAME_MB`,
//! `LARP_BUFFER_AHEAD_FRAME_N`) and by idle budget (`LARP_BUFFER_AHEAD_IDLE_MB`).
//! Ranges with nothing left to make do not wake it (`LARP_BUFFER_AHEAD_SKIP_MADE`).

use std::cell::Cell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};

use crate::shadow::Shadow;

/// 0 off (`0`/`off`), 1 report, 2 on (`1`, default ON).
fn mode() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| {
        let v = std::env::var("LARP_BUFFER_AHEAD").unwrap_or_default();
        let m = match v.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => 0,
            "report" => 1,
            "" | "1" | "on" | "true" | "yes" => 2,
            other => {
                tracing::warn!(value = other, "LARP_BUFFER_AHEAD: 0, report, or 1; anything else is off");
                0
            }
        };
        if m != 0 {
            tracing::info!(
                "LARP_BUFFER_AHEAD={}: buffer writes tracked for background host copy creation (frame cap {} MB / {}, idle cap {} MB)",
                if m == 2 { "1" } else { "report" },
                frame_mb(),
                frame_n(),
                idle_mb()
            );
        }
        m
    })
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != 0
}

fn env_u64(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}
const DEFAULT_FRAME_MB: u64 = 64;
const DEFAULT_FRAME_N: u64 = 128;
const DEFAULT_IDLE_MB: u64 = 128;

fn frame_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_MB", DEFAULT_FRAME_MB))
}
fn frame_n() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_FRAME_N", DEFAULT_FRAME_N))
}
fn idle_mb() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| env_u64("LARP_BUFFER_AHEAD_IDLE_MB", DEFAULT_IDLE_MB))
}

/// `LARP_BUFFER_AHEAD_SKIP_MADE` (default on; `0` hands every range, as
/// before): a range the worker could make nothing for is not handed to it.
fn skip_made() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::perf_flags::flag_on_default_on(std::env::var("LARP_BUFFER_AHEAD_SKIP_MADE").ok().as_deref())
    })
}

const REHAND_MS: u64 = 2_000;
const MOST_NOTED: usize = 32_768;
const NOTED_SHARDS: usize = 64;
const SHARD_MOST_NOTED: usize = MOST_NOTED / NOTED_SHARDS;
const MOST_QUEUED: usize = 16_384;
const WORKER_BATCH: usize = 64;
const AGE_FRAMES: u64 = 300;
const RECENT_SLOTS: usize = 8_192;
const RECENT_HASH_MASK: u64 = (1u64 << 48) - 1;
const RECENT_SEC_MOD: u64 = 0xffff;

#[derive(Clone, Copy)]
enum C {
    Handed,
    HandedMb,
    QueueDrops,
    NotedCleared,
    Made,
    MadeBytes,
    MadeNs,
    FoundMade,
    FoundNs,
    NoCopy,
    SkipFrame,
    SkipIdle,
    Used,
    NeverAged,
    NeverLetGo,
}
const N: usize = C::NeverLetGo as usize + 1;
static CN: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static MADE_LONGEST: AtomicU64 = AtomicU64::new(0);

#[inline]
fn add(c: C, n: u64) {
    CN[c as usize].fetch_add(n, Relaxed);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Queued,
    Made(usize),
    Found(usize),
    NoCopy,
    Skipped,
}

#[derive(Clone, Copy)]
struct Note {
    end: u64,
    first: Instant,
    state: State,
}

#[repr(align(64))]
struct NotedShard(Mutex<BTreeMap<u64, Note>>);

struct NotedTable([NotedShard; NOTED_SHARDS]);

impl NotedTable {
    const fn new() -> Self {
        Self([const { NotedShard(Mutex::new(BTreeMap::new())) }; NOTED_SHARDS])
    }

    #[inline]
    fn shard_ix(address: u64) -> usize {
        ((address >> 4) ^ (address >> 16) ^ (address >> 28)) as usize & (NOTED_SHARDS - 1)
    }

    #[inline]
    fn shard(&self, address: u64) -> &Mutex<BTreeMap<u64, Note>> {
        &self.0[Self::shard_ix(address)].0
    }

    /// Returns `(inserted, shard_cleared)`.
    fn note(&self, address: u64, end: u64, now: Instant, missing: bool) -> (bool, bool) {
        let mut noted = self.shard(address).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = noted.get(&address)
            && n.end == end
            && (!missing || n.state == State::Queued)
            && now.saturating_duration_since(n.first) < Duration::from_millis(REHAND_MS)
        {
            return (false, false);
        }
        // Avoid freeing an entire tree while other writers wait. Reusing
        // an address in a full shard does not need another entry.
        let retired = (noted.len() >= SHARD_MOST_NOTED && !noted.contains_key(&address))
            .then(|| std::mem::take(&mut *noted));
        noted.insert(
            address,
            Note {
                end,
                first: now,
                state: State::Queued,
            },
        );
        drop(noted);
        (true, retired.is_some())
    }

    /// A delayed completion (including a frame retry) must not mark a
    /// newer hint for this address as completed and defeat deduplication.
    fn set_state(&self, hint: Hint, state: State) {
        let (address, len, first) = hint;
        if let Some(n) = self.shard(address).lock().unwrap_or_else(|e| e.into_inner()).get_mut(&address)
            && n.first == first && n.end == address + len
        {
            n.state = state;
        }
    }

    #[cfg(test)]
    fn covering(&self, address: u64) -> Option<(u64, u64, Instant, State)> {
        // Search the exact start's shard first, including predecessors on
        // a miss. A subrange lookup need only lock each shard once.
        let first = Self::shard_ix(address);
        let mut best: Option<(u64, u64, Instant, State)> = None;
        for index in (first..self.0.len()).chain(0..first) {
            let candidate = self.0[index]
                .0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .range(..=address)
                .rev()
                .take(64)
                .find(|(_, n)| n.end > address)
                .map(|(&start, n)| (start, n.end, n.first, n.state));
            if let Some(c) = candidate
                && best.is_none_or(|b| c.0 > b.0)
            {
                if c.0 == address {
                    return Some(c);
                }
                best = Some(c);
            }
        }
        best
    }
}

/// Lock-free direct-mapped same-second duplicate filter in front of [`NOTED`].
/// Every entry holds `(sec16 << 48) | hash48` with `sec16` in `1..=0xffff`,
/// strictly narrower than [`REHAND_MS`] (2,000 ms) so hot descriptor rewrites
/// fast-reject with a single `Relaxed` load and zero mutex traffic.
struct RecentFilter {
    start: OnceLock<Instant>,
    slots: [AtomicU64; RECENT_SLOTS],
}

impl RecentFilter {
    const fn new() -> Self {
        Self {
            start: OnceLock::new(),
            slots: [const { AtomicU64::new(0) }; RECENT_SLOTS],
        }
    }

    #[inline]
    fn packed(&self, address: u64, end: u64, now: Instant) -> (usize, u64) {
        let mut z = address ^ end.rotate_left(29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let slot = ((z >> 48) as usize) & (RECENT_SLOTS - 1);
        let tag = z & RECENT_HASH_MASK;
        let origin = *self.start.get_or_init(|| now);
        let sec = now.saturating_duration_since(origin).as_secs();
        let word = (((sec % RECENT_SEC_MOD) + 1) << 48) | tag;
        (slot, word)
    }

    #[inline]
    fn seen(&self, slot: usize, word: u64) -> bool {
        self.slots[slot].load(Relaxed) == word
    }

    #[inline]
    fn remember(&self, slot: usize, word: u64) {
        if self.slots[slot].load(Relaxed) != word {
            self.slots[slot].store(word, Relaxed);
        }
    }
}

static NOTED: NotedTable = NotedTable::new();
static RECENT: RecentFilter = RecentFilter::new();

struct Ahead {
    copy: Weak<Shadow>,
    frame: u64,
}
// Only the worker touches this list. Ordinary
// consumers refund the charge directly through the copy's one-shot bit.
static AHEAD: Mutex<VecDeque<Ahead>> = Mutex::new(VecDeque::new());
static IDLE_BYTES: AtomicU64 = AtomicU64::new(0);

// Many recording threads, one worker. A full channel drops the hint
// without waiting. The ordinary draw-time lookup remains authoritative.
type Hint = (u64, u64, Instant);
static QUEUE: OnceLock<Option<mpsc::SyncSender<Hint>>> = OnceLock::new();

thread_local! {
    static CREATED: Cell<bool> = const { Cell::new(false) };
}

#[inline]
pub(crate) fn creating(len: u64) {
    IDLE_BYTES.fetch_add(len.next_multiple_of(1 << 16), Relaxed);
    CREATED.set(true);
}

#[inline(never)]
pub(crate) fn written(address: u64, len: u64) {
    hand(address, len, false);
}

/// The table just proved this taken buffer still needs a copy. A completed
/// hint for a prior allocation at the same address must not suppress it.
pub(crate) fn taken_missing(address: u64, len: u64) {
    hand(address, len, true);
}

/// Whether the worker can make nothing for title memory at `address`,
/// whatever is registered there: the fed graphics heap has one copy for all
/// of it, and a piece (`crate::pieces`) is a part of a buffer that stands,
/// found by its address and never in the table of title buffers.
fn never_made(address: u64, len: u64) -> bool {
    crate::heapfeed::holds(address, len) || crate::pieces::holds(address, len)
}

fn hand(address: u64, len: u64, missing: bool) {
    let mode = mode();
    if mode == 0 || address == 0 || len == 0 {
        return;
    }
    let Some(end) = address.checked_add(len) else {
        return;
    };
    // The title hands the graphics heap's memory out anew every frame, and
    // every streamed buffer is a new piece: the filters below do not know
    // these ranges.
    let skip = !missing && skip_made();
    if skip && never_made(address, len) {
        return;
    }
    let now = Instant::now();
    let (slot, recent_word) = RECENT.packed(address, end, now);
    if !missing && RECENT.seen(slot, recent_word) {
        return;
    }
    // The worker would only find this copy again, at the price of a wake-up.
    if skip && crate::shadow::has_copy(address, end) {
        RECENT.remember(slot, recent_word);
        return;
    }
    let (inserted, cleared) = NOTED.note(address, end, now, missing && mode == 2);
    if cleared {
        add(C::NotedCleared, 1);
    }
    RECENT.remember(slot, recent_word);
    if !inserted {
        return;
    }
    add(C::Handed, 1);
    add(C::HandedMb, len);
    if mode != 2 {
        return;
    }
    let hint = (address, len, now);
    if QUEUE.get_or_init(start_worker).as_ref().is_none_or(|q| q.try_send(hint).is_err()) {
        add(C::QueueDrops, 1);
        NOTED.set_state(hint, State::Skipped);
    }
}

fn start_worker() -> Option<mpsc::SyncSender<Hint>> {
    let (tx, rx) = mpsc::sync_channel(MOST_QUEUED);
    let spawned = std::thread::Builder::new().name("larp-bufahead".into()).spawn(move || worker(rx));
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "LARP_BUFFER_AHEAD: worker failed to start");
        return None;
    }
    Some(tx)
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    fn GetCurrentThread() -> *mut std::ffi::c_void;
}

fn remaining(limit_mb: u64, used: u64) -> u64 {
    limit_mb.saturating_mul(1 << 20).saturating_sub(used)
}

type Hints = VecDeque<Hint>;

// Fresh hints take precedence. Carry at most one batch across one frame
// boundary so a saturated burst cannot build up seconds of stale work.
fn refill(batch: &mut Hints, q: &mpsc::Receiver<Hint>, retry: &mut Hints, next_frame: bool) {
    batch.extend(q.try_iter().take(WORKER_BATCH - batch.len()));
    if next_frame {
        batch.extend(retry.drain(..retry.len().min(WORKER_BATCH - batch.len())));
    }
}

fn worker(q: mpsc::Receiver<Hint>) {
    // THREAD_PRIORITY_BELOW_NORMAL: stay below recording threads.
    // SAFETY: current thread pseudo handle.
    unsafe { SetThreadPriority(GetCurrentThread(), -1) };
    let mut frame = u64::MAX;
    let mut last_pruned = 0;
    let (mut frame_bytes, mut frame_count) = (0u64, 0u64);
    let mut batch = Hints::with_capacity(2 * WORKER_BATCH);
    let mut retried = 0;
    let mut retry = Hints::with_capacity(WORKER_BATCH);
    let mut retry_since = Instant::now();
    let count_cap = frame_n();
    let byte_cap = frame_mb();
    let idle_cap = idle_mb();
    loop {
        if batch.is_empty() {
            if retry.is_empty() {
                let Ok(hint) = q.recv() else { return };
                batch.push_back(hint);
            } else {
                while crate::frame::current() == frame && retry_since.elapsed() < Duration::from_millis(50) {
                    match q.recv_timeout(Duration::from_millis(2)) {
                        Ok(hint) => {
                            batch.push_back(hint);
                            break;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return,
                    }
                }
            }
            let next = crate::frame::current() != frame;
            let pending = retry.len();
            refill(&mut batch, &q, &mut retry, next);
            retried = pending - retry.len();
            if next || batch.is_empty() {
                for hint in retry.drain(..) {
                    add(C::SkipFrame, 1);
                    NOTED.set_state(hint, State::Skipped);
                }
            }
        }
        let Some(hint @ (address, len, _)) = batch.pop_front() else { continue };
        let is_retry = batch.len() < retried;
        retried -= usize::from(is_retry);
        let now_frame = crate::frame::current();
        if now_frame != frame {
            // A boundary can also fall in the middle of a detached batch.
            retried += retry.len();
            batch.append(&mut retry);
            (frame, frame_bytes, frame_count) = (now_frame, 0, 0);
            age(now_frame, &mut last_pruned);
        }
        let frame_room = remaining(byte_cap, frame_bytes);
        let idle_room = remaining(idle_cap, IDLE_BYTES.load(Relaxed));
        if len > frame_room || frame_count >= count_cap {
            if !is_retry && count_cap != 0 && len <= remaining(byte_cap, 0) && retry.len() < WORKER_BATCH {
                if retry.is_empty() {
                    retry_since = Instant::now();
                }
                retry.push_back(hint);
                continue;
            }
            add(C::SkipFrame, 1);
            NOTED.set_state(hint, State::Skipped);
            continue;
        }
        if len > idle_room {
            add(C::SkipIdle, 1);
            NOTED.set_state(hint, State::Skipped);
            continue;
        }
        let began = Instant::now();
        CREATED.set(false);
        let copy = crate::shadow::precreate(address, len, frame_room.min(idle_room));
        let made = CREATED.get();
        let ns = began.elapsed().as_nanos() as u64;
        let Some(copy) = copy else {
            add(C::NoCopy, 1);
            NOTED.set_state(hint, State::NoCopy);
            continue;
        };
        let id = Arc::as_ptr(&copy) as usize;
        if made {
            let len = copy.span().1.next_multiple_of(1 << 16);
            add(C::Made, 1);
            add(C::MadeBytes, len);
            add(C::MadeNs, ns);
            MADE_LONGEST.fetch_max(ns, Relaxed);
            frame_count += 1;
            frame_bytes = frame_bytes.saturating_add(len);
            if copy.is_prefetched() {
                AHEAD.lock().unwrap_or_else(|e| e.into_inner()).push_back(Ahead {
                    copy: Arc::downgrade(&copy), frame: now_frame,
                });
            }
            NOTED.set_state(hint, State::Made(id));
        } else {
            add(C::FoundMade, 1);
            add(C::FoundNs, ns);
            NOTED.set_state(hint, State::Found(id));
        }
    }
}

// Only the worker appends, in frame order. Expire the due prefix each
// frame, and only occasionally visit younger entries to drop stale Weak
// handles. Consumption and final drop refund the idle budget immediately.
fn expired(created: u64, frame: u64) -> bool {
    frame.saturating_sub(created) > AGE_FRAMES
}

fn age(frame: u64, last_pruned: &mut u64) {
    let mut g = AHEAD.lock().unwrap_or_else(|e| e.into_inner());
    if IDLE_BYTES.load(Relaxed) == 0 {
        g.clear();
        *last_pruned = frame;
        return;
    }
    while g.front().is_some_and(|a| expired(a.frame, frame)) {
        let a = g.pop_front().unwrap();
        if let Some(copy) = a.copy.upgrade() && copy.take_prefetch() {
            refund(copy.span().1, C::NeverAged);
        }
    }
    if frame.saturating_sub(*last_pruned) >= 16 {
        g.retain(|a| a.copy.upgrade().is_some_and(|copy| copy.is_prefetched()));
        *last_pruned = frame;
    }
}

// Exactly one of consume, expiration and final drop owns the charge.
#[inline]
fn refund(len: u64, reason: C) {
    IDLE_BYTES.fetch_sub(len.next_multiple_of(1 << 16), Relaxed);
    add(reason, 1);
}

pub(crate) fn used(len: u64) {
    refund(len, C::Used);
}

pub(crate) fn discarded(len: u64) {
    refund(len, C::NeverLetGo);
}

#[cfg(test)]
mod tests;
