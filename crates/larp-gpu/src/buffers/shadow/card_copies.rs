//! Copies in the card's memory: which exist, and what of them is out of date.

use super::*;

impl Drop for Card {
    fn drop(&mut self) {
        if *self.has_sent.get_mut() {
            CARD_ACTIVE_SENT.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Small title buffers' copies (under [`CARD_LEAST`]), alive
/// (they stay in the PC's memory). Then per frame line (taken): 1/2 copies
/// asked for (bound, or brought up to date) in the card's memory and in
/// the PC's only.
pub(crate) static SMALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame line, why `Shadow::merge_under_writes` asked for
/// a settle: the copy not write-watched, the journal could not say what
/// the title wrote, no snapshot, more changed runs than a submission
/// takes for copies in the card's memory.
pub(crate) static MERGE_SETTLES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The host copies of big title buffers are in the card's own memory
/// (since one run showed it holds: the BVH skinning list went from 50.5 to
/// 4.5 ms on the card).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of one run, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card:
/// the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// A title buffer of [`CARD_LEAST`] bytes or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back_with`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
///
/// The smallest title buffer whose copy goes to the card's memory, in
/// bytes. One run's gameplay has ten title buffers of 16 MiB or more, 494
/// MB, and 1,650 MB of the card's budget free. From 1 MiB up and 1,024 MB
/// in all ([`CARD_MOST`]; it was 16 and 512): the shader writes of the
/// smaller buffers are then found by the card's hashes too, and with that
/// the first room's walls were drawn in every run.
pub(super) const CARD_LEAST: u64 = 1 << 20;
/// The most bytes of copies in the card's memory (their "before" twins not
/// counted: a copy shaders write takes its size twice).
pub(super) const CARD_MOST: u64 = 1024 << 20;

/// Bytes alive of copies' card sides, and of their "before" twins.
pub(super) static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The copies in the card's memory.
pub(super) static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());
/// Lock-free fast-path hints for [`card_dirty`] (LarpCity #5646): avoids
/// locking `CARDED` and every card's `dirty`/`sent` mutexes on submissions
/// where no carded copy changed and none holds unmerged sent ranges.
pub(super) static CARD_ANY_DIRTY: AtomicBool = AtomicBool::new(false);
pub(super) static CARD_ACTIVE_SENT: AtomicUsize = AtomicUsize::new(0);
// Sent-only sweeps cannot remove anything until the relay advances
// beyond the watermark already pruned. A new dirty range always wins.
pub(super) static CARD_PRUNE_AT: AtomicU64 = AtomicU64::new(0);

pub(super) type CleanSpans = crate::host::FastMap<(usize, usize), (bool, u64, u64)>;
pub(super) const CLEAN_LIMIT: usize = 8192;

pub(super) fn remember_clean(spans: &mut CleanSpans, key: (usize, usize), entry: (bool, u64, u64)) {
    if spans.len() >= CLEAN_LIMIT && !spans.contains_key(&key) {
        // Many ranges share a submission's asking. Keep exactly half even
        // if all timestamps tie, without sorting or rebuilding the map.
        let mut asks: Vec<_> = spans.values().map(|v| v.1).collect();
        let half = asks.len() / 2;
        let cutoff = *asks.select_nth_unstable(half).1;
        let mut ties = half - asks[..half].iter().filter(|&&ask| ask < cutoff).count();
        spans.retain(|_, entry| {
            if entry.1 == cutoff && ties > 0 {
                ties -= 1;
                false
            } else {
                entry.1 >= cutoff
            }
        });
    }
    spans.insert(key, entry);
}

pub(super) fn clean_hit(
    cache: &Mutex<CleanSpans>,
    key: (usize, usize),
    check: impl FnOnce(bool, u64, u64) -> Option<u64>,
) -> bool {
    let saved = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key).copied();
    let Some((guarded, asked, epoch)) = saved else { return false };
    let Some(current) = check(guarded, asked, epoch) else { return false };
    if current != epoch {
        let mut spans = cache.lock().unwrap_or_else(|e| e.into_inner());
        // Never pair a concurrent refresh's timestamp with our older epoch.
        if let Some(entry) = spans.get_mut(&key) && Some(*entry) == saved {
            entry.2 = current;
        }
    }
    true
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
thread_local! {
    pub(super) static WATCH_SCRATCH: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
    pub(super) static MARKS_SCRATCH: std::cell::Cell<Vec<(usize, u64)>> = const { std::cell::Cell::new(Vec::new()) };
    pub(super) static SUBS_SCRATCH: std::cell::Cell<Vec<cold_skip::Subpage>> = const { std::cell::Cell::new(Vec::new()) };
    #[cfg(feature = "diagnostics")]
    pub(super) static OBJECT_BYTES: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    pub(super) static MERGE_BYTES: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
    pub(super) static MERGE_RUNS: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
}

pub(super) type ScratchKey<T> = &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>;

/// Take the list out of TLS while reading title memory. Re-entry gets an
/// independent empty list. Return it even on unwind, keeping at most
/// [`crate::host::KEEP_BYTES`] bytes per list on this thread.
pub(super) struct Scratch<T: 'static> {
    pub(super) list: Vec<T>,
    pub(super) home: ScratchKey<T>,
}

impl<T> Scratch<T> {
    pub(super) fn take(home: ScratchKey<T>) -> Self {
        // During thread teardown the TLS slot may already be gone.
        let list = home.try_with(std::cell::Cell::take).unwrap_or_default();
        debug_assert!(list.is_empty());
        Self { list, home }
    }
}

impl<T> std::ops::Deref for Scratch<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}

impl<T> std::ops::DerefMut for Scratch<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.list
    }
}

impl<T> Drop for Scratch<T> {
    fn drop(&mut self) {
        use crate::host::Reuse;
        let mut list = std::mem::take(&mut self.list);
        list.reuse();
        let _ = self.home.try_with(|home| home.set(list));
    }
}

pub(super) struct RefreshScratch {
    pub(super) marks: Scratch<(usize, u64)>,
    pub(super) written: Scratch<(usize, u64)>,
    pub(super) subs: Scratch<cold_skip::Subpage>,
}

impl RefreshScratch {
    pub(super) fn snapshot(&mut self, skip: bool, cache: bool, subpages: bool) -> crate::watch::Snapshot<'_> {
        crate::watch::Snapshot {
            written: &mut self.written,
            marks: skip.then_some(&mut self.marks),
            subs: (subpages && crate::watch::dirty4k()).then_some(&mut self.subs),
            cache,
        }
    }
}

pub(super) fn with_refresh_scratch<R>(run: impl FnOnce(&mut RefreshScratch) -> R) -> R {
    run(&mut RefreshScratch {
        marks: Scratch::take(&MARKS_SCRATCH),
        written: Scratch::take(&WATCH_SCRATCH),
        subs: Scratch::take(&SUBS_SCRATCH),
    })
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: the size is at least [`CARD_LEAST`]
/// and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
/// Whether optional VRAM copy placement (`card_for`, `window_mapped_for`) is
/// allowed at the current streaming pressure level.
pub(super) fn pressure_allows_card_alloc(pressure_level: u32) -> bool {
    pressure_level == 0
}

pub(super) fn card_for(size: u64, spilled: &mut bool) -> Option<ID3D12Resource> {
    let (least, most) = (CARD_LEAST, CARD_MOST);
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while VRAM pressure is calm, the card has room by the layer's budget
    // (`crate::cardmem::may_place`), and [`CARD_MOST`] at most.
    if !pressure_allows_card_alloc(crate::cardmem::pressure_level()) || !crate::cardmem::may_place(size) {
        *spilled = true;
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        *spilled = true;
        return None;
    }
    let buffer = host.uav_buffer(crate::hostmem::Pool::Copies, size);
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies are buffers in
/// the card's memory that the CPU maps (a GPU upload heap: write-combined
/// over the large BAR): 4,096 MB.
///
/// Windows hold what draws and dispatches read from the title's own
/// allocator (root views, vertices, indices, views of memory): one run had
/// 1,452 of them alive, 5,976 MB, every one in the PC's memory, so every
/// such read crossed the bus (the walks' page directory, in that memory,
/// cost the walks 71 ms a frame against 12 in the card's). A mapped window
/// is one buffer: the refresh copies title memory into it as before, the
/// stores going over the bus as the card's copies do now ("sent up"), and
/// shaders read it in the card's memory. Nothing is staged, hashed or sent.
///
/// What it needs is that the CPU never reads the copy: the refresh writes
/// it, and the paths that read a copy are those for shader writes (the
/// snapshot before a submission, the compare and copy-back after), which
/// windows do not take (that run: "0.0 MB compared in 0 ranges of windows outside
/// buffers"; counted on the memory line if one does: it works, slowly),
/// and diagnostics.
///
/// A window is mapped while the bytes are under this number and the card
/// has room by the layer's budget, as for title buffers (`card_for`).
pub(super) const WINDOW_MAPPED_MOST: u64 = 4096 << 20;

/// Mapped windows ([`WINDOW_MAPPED_MOST`]): bytes alive, windows made,
/// windows left in the PC's memory for room, and declarations of shader
/// writes to them (each makes the CPU read the copy over the bus).
pub(crate) static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes the CPU read from copies mapped in the card's memory (`data` of a
/// copy with `mapped`, write-combined over the bus) since the last
/// frame-rate line, by caller: a snapshot of a declared range (0), the
/// compare of the relay's landing and of a waited-for submission (1,
/// `find_all`), unused (2), the relay's merge (3), diagnostics (4:
/// `cpu_side`).
pub(crate) static MAPPED_READ: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Counts `bytes` read by the CPU from a mapped copy, for `caller` of
/// [`MAPPED_READ`].
pub(super) fn mapped_read(caller: usize, bytes: usize) {
    MAPPED_READ[caller].fetch_add(bytes as u64, Ordering::Relaxed);
}

/// What can lose or spoil bytes shaders wrote between their submission
/// and its landing, counted since the last frame-rate line (each also said
/// in a warning, the first few times):
///
/// 0. a declared range released (no longer closed to refreshes, its
///    snapshot free to be given back or taken again) by a landing flight
///    while another flight still in the air declared it too
///    (`crate::host`'s landing);
/// 1. a range a landing flight would have released twice, once as a range
///    its shaders write and once as a range its card copies write (it is
///    released once);
/// 2. a snapshot given back with parts still noted for
///    [`take_snapshots`] (they would be copied into memory handed to
///    another copy, and the range compared with nothing);
/// 3. unused;
/// 4. a landing's compare or merge of a declared range of a copy in the
///    PC's memory that found no snapshot: what shaders wrote there is not
///    put back;
/// 5. pieces a landing's merge left because title memory was not there
///    (for a copy in the card's memory: its CPU side took the card's bytes
///    and title memory did not);
/// 6. snapshot parts taken by [`take_snapshots`] (for scale);
/// 7. 4 KiB pieces of our writes into title memory
///    (`crate::host::write_mapped`) that failed: a page not there, or one
///    guarded again between its opening and the write
///    (`crate::watch::our_write`).
pub(crate) static RACE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts one of [`RACE`]'s kinds and, the first eight times of each,
/// says it with `what`.
pub(crate) fn race(kind: usize, what: impl FnOnce() -> String) {
    let n = RACE[kind].fetch_add(1, Ordering::Relaxed);
    static SAID: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    if kind != 6 && SAID[kind].fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::warn!(kind, count = n + 1, "shader-written bytes at risk: {}", what());
    }
}

/// A buffer of `size` bytes in the card's memory that the CPU maps, for a
/// window, if it is to be there ([`WINDOW_MAPPED_MOST`]).
pub(super) fn window_mapped_for(size: u64, spilled: &mut bool) -> Option<(ID3D12Resource, *mut u8)> {
    let host = host()?;
    let room = pressure_allows_card_alloc(crate::cardmem::pressure_level()) && crate::cardmem::may_place(size);
    if !room || MAPPED[0].fetch_add(size, Ordering::Relaxed) + size > WINDOW_MAPPED_MOST {
        if room {
            MAPPED[0].fetch_sub(size, Ordering::Relaxed);
        }
        MAPPED[2].fetch_add(1, Ordering::Relaxed);
        *spilled = size >= CARD_LEAST && crate::cardmem::placeline::enabled() && host.card_mapped_supported();
        return None;
    }
    let made = host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, size, true);
    if made.is_none() {
        MAPPED[0].fetch_sub(size, Ordering::Relaxed);
    } else {
        MAPPED[1].fetch_add(1, Ordering::Relaxed);
    }
    made
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
///
/// Drains one card's `dirty` ranges into `sent`, prunes `sent` entries up to
/// `fetched`, and updates the lock-free `has_dirty` / `has_sent` /
/// `active_sent` hints (LarpCity #5646). Caller must serialize per-card
/// calls (e.g. under `CARDED`).
pub(super) fn take_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    sent: &Mutex<Vec<(usize, usize, u64)>>,
    has_sent: &AtomicBool,
    active_sent: &AtomicUsize,
    fetched: u64,
    sent_as: u64,
) -> Vec<(usize, usize)> {
    let dirty_hint = has_dirty.load(Ordering::Acquire);
    let sent_hint = has_sent.load(Ordering::Acquire);
    if !dirty_hint && !sent_hint {
        return Vec::new();
    }
    // Only a transfer needs both locks. A writer racing a sent-only
    // sweep will publish both dirty hints for the next sweep.
    let mut dirty_guard = dirty_hint.then(|| dirty.lock().unwrap_or_else(|e| e.into_inner()));
    let ranges = dirty_guard.as_mut().map_or_else(Vec::new, |dirty| {
        has_dirty.store(false, Ordering::Release);
        std::mem::take(&mut **dirty)
    });
    let mut sent_guard = sent.lock().unwrap_or_else(|e| e.into_inner());
    sent_guard.retain(|s| s.2 > fetched);
    sent_guard.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
    let now_sent = !sent_guard.is_empty();
    if now_sent != sent_hint {
        has_sent.store(now_sent, Ordering::Release);
        if now_sent {
            active_sent.fetch_add(1, Ordering::AcqRel);
        } else {
            active_sent.fetch_sub(1, Ordering::AcqRel);
        }
    }
    ranges
}

/// Notes `[from, to)` in a card's `dirty` (joined with the last range where
/// they touch), then sets the card's and the global lock-free hints, both
/// under `dirty`'s lock: a sweep that clears `any_dirty` before this store
/// finds it set again at the next one ([`card_sweep_due`], LarpCity #5646).
pub(super) fn mark_card_dirty(
    dirty: &Mutex<Vec<(usize, usize)>>,
    has_dirty: &AtomicBool,
    any_dirty: &AtomicBool,
    from: usize,
    to: usize,
) {
    let mut dirty = dirty.lock().unwrap_or_else(|e| e.into_inner());
    append_dirty(&mut dirty, from, to);
    has_dirty.store(true, Ordering::Release);
    any_dirty.store(true, Ordering::Release);
}

// Descending writes can bridge earlier runs. Only fold a touching
// tail, so this remains amortized constant time even out of order.
pub(super) fn append_dirty(dirty: &mut Vec<(usize, usize)>, mut from: usize, mut to: usize) {
    while let Some(&(a, b)) = dirty.last() {
        if a > to || b < from {
            break;
        }
        from = from.min(a);
        to = to.max(b);
        dirty.pop();
    }
    dirty.push((from, to));
}

/// Whether a [`card_dirty`] sweep may find anything: a range marked, or
/// sent ranges not yet merged. `any_dirty` is cleared before the sweep: a
/// range marked after this is either taken by the sweep or sets the hint
/// again for the next one.
pub(super) fn card_sweep_due(any_dirty: &AtomicBool, active_sent: &AtomicUsize) -> bool {
    if !card_sweep_pending(any_dirty, active_sent) {
        return false;
    }
    any_dirty.swap(false, Ordering::AcqRel);
    true
}

/// [`card_sweep_due`]'s test alone, the hint left as it is: false means a
/// sweep now finds nothing and changes nothing. A range marked after the
/// test is the next sweep's, as one marked just after a sweep would be.
pub(super) fn card_sweep_pending(any_dirty: &AtomicBool, active_sent: &AtomicUsize) -> bool {
    any_dirty.load(Ordering::Acquire) || active_sent.load(Ordering::Acquire) != 0
}

/// Whether [`card_dirty`] may find anything now, read without taking the
/// hint: lets a submission with nothing else for the card skip the work
/// it does only ahead of such a sweep ([`crate::host`]'s `card_before`).
pub(crate) fn card_dirty_pending() -> bool {
    CARD_ANY_DIRTY.load(Ordering::Acquire)
        || (CARD_ACTIVE_SENT.load(Ordering::Acquire) != 0
            && RELAY_FETCHED.load(Ordering::Acquire) >= CARD_PRUNE_AT.load(Ordering::Acquire))
}

pub(super) fn next_prune(fetched: u64, sent_as: u64, added: bool) -> u64 {
    // New sends are appended *after* pruning. Without the relay their
    // stamp is zero and the very next sweep must still remove them.
    if added && sent_as <= fetched { fetched } else { fetched.saturating_add(1) }
}

pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    if !card_dirty_pending() || !card_sweep_due(&CARD_ANY_DIRTY, &CARD_ACTIVE_SENT) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                take_card_dirty(
                    &c.dirty,
                    &c.has_dirty,
                    &c.sent,
                    &c.has_sent,
                    &CARD_ACTIVE_SENT,
                    fetched,
                    sent_as,
                )
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
        true
    });
    CARD_PRUNE_AT.store(next_prune(fetched, sent_as, !out.is_empty()), Ordering::Release);
    drop(carded);
    // Sorting no longer needs the registry or either per-card lock.
    for (_, ranges) in &mut out {
        if ranges.len() > 1 {
            *ranges = joined(std::mem::take(ranges));
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
pub(super) fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
pub(super) fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Pending`]).
pub(super) static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    // A previous unwind must never carry stale mapping addresses forward.
    SNAPS.with_borrow_mut(Vec::clear);
    PREPARED.store(number, Ordering::Relaxed);
}

/// The number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
pub(super) static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// One record per exact declaration. A submission can declare it many
/// times but releases it once. The submit lock orders submission numbers,
/// while the relay can release older flights between any two declarations.
pub(super) struct FlightCount {
    pub(super) last: u64,
    pub(super) count: u32,
    pub(super) closed: bool,
}

pub(super) type Span = (usize, usize);

/// The ordered list and its counts change together under one per-copy
/// lock. Only shader declarations need snapshot coverage. A card copy
/// (`closing`) excludes refreshes too, but contributes no snapshot bytes.
#[derive(Default)]
pub(super) struct Pending {
    pub(super) list: Vec<Span>,
    pub(super) flights: crate::host::FastMap<Span, FlightCount>,
    /// Sorted union of shader declarations on a host copy.
    pub(super) covered: Vec<Span>,
    /// Stable allocation in Shadow::before until the last release.
    pub(super) snapshot: usize,
    pub(super) last_noted: u64,
}

#[inline]
pub(super) fn page_mask((from, to): Span) -> u64 {
    if from >= to {
        return 0;
    }
    let first = from / PAGE;
    let distance = (to - 1) / PAGE - first;
    (u64::MAX >> 63usize.saturating_sub(distance)).rotate_left(first as u32)
}

impl Pending {
    /// True for a new declaration, including promotion of a closed host
    /// range. Even a duplicate must count the first use by a new flight.
    pub(super) fn declare(&mut self, range: Span, number: u64, closed: bool, card: bool) -> bool {
        use std::collections::hash_map::Entry;
        match self.flights.entry(range) {
            Entry::Occupied(mut entry) => {
                let f = entry.get_mut();
                if f.last != number {
                    f.count += 1;
                    f.last = number;
                }
                // Keep card-side closures out of merge_under_writes.
                if closed || card || !f.closed {
                    return false;
                }
                f.closed = false;
            }
            Entry::Vacant(entry) => {
                entry.insert(FlightCount { last: number, count: 1, closed });
                self.list.push(range);
            }
        }
        true
    }

    /// Emit just the holes in the old union, then splice in the merged
    /// interval. Sequential appends and contained views touch only one
    /// interval. No temporary list, even when a view bridges many holes.
    pub(super) fn cover(&mut self, (from, to): Span, mut note: impl FnMut(Span)) {
        let spans = &mut self.covered;
        if spans.last().is_none_or(|r| r.1 < from) {
            spans.push((from, to));
            note((from, to));
            return;
        }
        let first = spans.partition_point(|r| r.1 < from);
        let (mut at, mut end) = (from, first);
        while let Some(&(lo, hi)) = spans.get(end) {
            if lo > to {
                break;
            }
            if at < lo {
                note((at, lo));
            }
            at = at.max(hi);
            end += 1;
        }
        if at < to {
            note((at, to));
        }
        if first == end {
            spans.insert(first, (from, to));
        } else {
            spans[first] = (from.min(spans[first].0), to.max(at));
            if end > first + 1 {
                spans.drain(first + 1..end);
            }
        }
    }

    /// The host has already deduplicated one landing's declarations.
    /// Rebuild coverage only on partial retirement, when a surviving
    /// declaration may still cover part of a released range.
    pub(super) fn done(&mut self, ranges: &[Span]) -> Option<u64> {
        for range in ranges {
            if let std::collections::hash_map::Entry::Occupied(mut entry) = self.flights.entry(*range) {
                entry.get_mut().count -= 1;
                if entry.get().count == 0 {
                    entry.remove();
                }
            }
        }
        if self.flights.len() == self.list.len() {
            return None;
        }
        if self.flights.is_empty() {
            self.list.clear();
            self.covered.clear();
            return Some(0);
        }
        let mut pages = 0;
        let rebuild = !self.covered.is_empty();
        self.covered.clear();
        self.list.retain(|range| {
            let Some(f) = self.flights.get(range) else { return false };
            pages |= page_mask(*range);
            if rebuild && !f.closed {
                self.covered.push(*range);
            }
            true
        });
        if rebuild {
            self.covered = joined(std::mem::take(&mut self.covered));
        }
        Some(pages)
    }
}
