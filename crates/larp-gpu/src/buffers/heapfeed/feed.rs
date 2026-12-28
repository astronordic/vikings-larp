//! The writes waiting to go up, and what is counted of them.

use super::*;

pub(super) static FEED: Mutex<Feed> = Mutex::new(Feed {
    heap: None,
    before_fill: 0,
    direct: 0,
    known: known::Known::new(),
    unchanged: Vec::new(),
    staged: Vec::new(),
    queued: Vec::new(),
    pending_small: Vec::new(),
    protected_prefix: 0,
    pending_min_at: u64::MAX,
    pending_max_end: 0,
    pending_stripes: direct::Held::new(),
    replayed: direct::Held::new(),
    coalesced_blocks: Vec::new(),
    scratch: Vec::new(),
    block_buf: Vec::new(),
    staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
    cards_own: Vec::new(),
    #[cfg(feature = "diagnostics")]
    regions: Vec::new(),
    #[cfg(feature = "diagnostics")]
    model: None,
    #[cfg(feature = "diagnostics")]
    follow: Follow::new(),
});

/// The transient pool's title range `[from, to)` ([`transient_pool`]).
pub(super) static TRANSIENT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's transient pool is `[range.0, range.1)` of title memory: the
/// check leaves it out ([`flipped`]).
pub fn transient_pool(range: (usize, usize)) {
    TRANSIENT[0].store(range.0 as u64, Ordering::Relaxed);
    TRANSIENT[1].store(range.1 as u64, Ordering::Relaxed);
}

/// `LARP_HEAP_CHECK=1` (diagnostics builds): the check of what went up
/// against title memory, at each flip and at each list's submission.
#[cfg(feature = "diagnostics")]
pub(crate) fn check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_HEAP_CHECK").is_some_and(|v| v == "1"))
}

pub(super) fn feed() -> std::sync::MutexGuard<'static, Feed> {
    FEED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Releases idle upload arenas of the feed and of its shards ([`shards`]).
/// Each lock is let go before its arenas are, and one that is busy leaves the
/// others to be trimmed: the feed's is busy at most submissions.
/// Adapted from Vodka Continued 0e10bed0 (Ibn-batutta) and its VODKA 0.9.1
/// base 6f7d9d7b (skuzadev), GPL-3.0-or-later.
pub(crate) fn trim_uploads(finished: u64, now: u64) {
    keep::sweep();
    let mut released = trim_unlocked(&FEED, |feed| feed.staging.trim(finished, now));
    for shard in shards() {
        released.extend(trim_unlocked(shard, |shard| shard.staging.trim(finished, now)));
    }
    released.extend(trim_unlocked(&SUBMIT_COALESCE, |sc| sc.staging.trim(finished, now)));
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
    }
    for arena in released {
        // SAFETY: a plain query of a live buffer.
        let bytes = unsafe { arena.GetDesc() }.Width;
        crate::heaps::release_later(arena, bytes);
    }
}

/// What `trim` takes out of `pool`, nothing where somebody holds it now:
/// handed over with the pool unlocked again, for the caller to let go.
pub(super) fn trim_unlocked<P, B>(pool: &Mutex<P>, trim: impl FnOnce(&mut P) -> Vec<B>) -> Vec<B> {
    pool.try_lock().map(|mut held| trim(&mut held)).unwrap_or_default()
}

#[cfg(test)]
pub(super) mod trim_tests {
    use super::trim_unlocked;
    use std::sync::{Arc, Mutex, Weak};

    /// An arena that fails its test if it is let go while its pool is locked.
    struct Arena(Weak<Mutex<Vec<Arena>>>);

    impl Drop for Arena {
        fn drop(&mut self) {
            if let Some(pool) = self.0.upgrade() {
                assert!(pool.try_lock().is_ok(), "an arena was released under its pool's lock");
            }
        }
    }

    #[test]
    fn trimmed_arenas_are_handed_over_with_their_pool_unlocked() {
        let pool = Arc::new(Mutex::new(Vec::new()));
        for _ in 0..3 {
            let arena = Arena(Arc::downgrade(&pool));
            pool.lock().unwrap().push(arena);
        }
        let released = trim_unlocked(&pool, std::mem::take);
        assert_eq!(released.len(), 3);
        drop(released);
    }

    #[test]
    fn a_busy_pool_is_left_alone_and_does_not_hide_the_others() {
        let pools = [0, 1, 2].map(|id| Mutex::new(vec![id]));
        let busy = pools[0].lock().unwrap();
        let released: Vec<_> = pools.iter().flat_map(|pool| trim_unlocked(pool, std::mem::take)).collect();
        assert_eq!(released, [1, 2]);
        assert_eq!(*busy, [0]);
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
pub(super) static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

// fill publishes the end last. Seeing a nonzero end must precede reading
// the base used to convert a title address to a GPU buffer offset.
#[inline]
pub(super) fn published_range(range: &[AtomicU64; 2]) -> (usize, usize) {
    let end = range[1].load(Ordering::Acquire);
    if end == 0 {
        return (0, 0);
    }
    (range[0].load(Ordering::Relaxed) as usize, end as usize)
}

/// Whether copies are queued (asked at every submission).
pub(super) static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
pub(super) static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
pub(super) const REFUSED: usize = 2 * EVENTS;
pub(super) const DROPPED: usize = 2 * EVENTS + 2;
pub(super) const FAULTED: usize = 2 * EVENTS + 4;
#[cfg(feature = "diagnostics")]
pub(super) const HELD_US: usize = 2 * EVENTS + 5;

/// Keep clock reads and the timing counter out of both hot lock paths
/// unless diagnostics are built in.
pub(super) struct FeedTimer(#[cfg(feature = "diagnostics")] pub(super) std::time::Instant);

impl FeedTimer {
    pub(super) fn start() -> Self {
        Self(
            #[cfg(feature = "diagnostics")]
            std::time::Instant::now(),
        )
    }

    pub(super) fn finish(self) {
        #[cfg(feature = "diagnostics")]
        count(HELD_US, self.0.elapsed().as_micros() as u64);
    }
}

/// This thread's share of [`COUNTS`] not yet added to it
/// (`LARP_HEAPFEED_FAST`), and the counts since it last was.
pub(super) struct LocalCounts {
    pub(super) counts: [std::cell::Cell<u64>; 2 * EVENTS + 6],
    pub(super) adds: std::cell::Cell<u32>,
}

thread_local! {
    pub(super) static LOCAL_COUNTS: LocalCounts = const {
        LocalCounts {
            counts: [const { std::cell::Cell::new(0) }; 2 * EVENTS + 6],
            adds: std::cell::Cell::new(0),
        }
    };
}

/// Counts a thread keeps before it adds them to [`COUNTS`].
pub(super) const LOCAL_COUNT_FLUSH: u32 = 256;

/// Adds `n` to [`COUNTS`]`[at]`. With `LARP_HEAPFEED_FAST` (default on,
/// adapted from larp-more-better v0.6.3, GPL-3.0-or-later) into this
/// thread's [`LOCAL_COUNTS`], added to the shared line every
/// [`LOCAL_COUNT_FLUSH`] counts and at the frame line: the subrender
/// workers no longer bounce one cache line of counters between them at each
/// lock hold timed or range refused.
pub(super) fn count(at: usize, n: u64) {
    if !crate::perf_flags::heapfeed_fast() {
        COUNTS[at].fetch_add(n, Ordering::Relaxed);
        return;
    }
    // A thread being torn down counts straight into the shared line.
    if LOCAL_COUNTS
        .try_with(|local| {
            let c = &local.counts[at];
            c.set(c.get().wrapping_add(n));
            let adds = local.adds.get() + 1;
            if adds >= LOCAL_COUNT_FLUSH {
                flush_local_counts(local);
            } else {
                local.adds.set(adds);
            }
        })
        .is_err()
    {
        COUNTS[at].fetch_add(n, Ordering::Relaxed);
    }
}

/// Adds this thread's [`LocalCounts`] to [`COUNTS`].
pub(super) fn flush_local_counts(local: &LocalCounts) {
    local.adds.set(0);
    for (total, mine) in COUNTS.iter().zip(&local.counts) {
        let v = mine.replace(0);
        if v != 0 {
            total.fetch_add(v, Ordering::Relaxed);
        }
    }
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
pub(super) static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
pub(super) fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
pub(super) fn take(src: usize, dst: *mut u8, len: usize) {
    if len >= 8192 && fastcopy::on() && len >= fastcopy::min_bytes() && fastcopy::shared().has_helpers() {
        let landed = fastcopy::copy(src, dst, len);
        #[cfg(feature = "diagnostics")]
        fastcopy::tally(landed.as_ref().is_some_and(|l| l.helped), len);
        if let Some(landed) = landed {
            let _ = landed.helped;
            if !landed.faulted.contains(&true) {
                return;
            }
            // A single unreadable page invalidates the entire original range.
            // The helpers are joined before retrying or zeroing that range.
            return take_faulted(src, dst, len);
        }
    }
    if crate::safecopy::copy_known(src as *const u8, dst, len) {
        return;
    }
    take_faulted(src, dst, len);
}

#[cold]
pub(super) fn take_faulted(src: usize, dst: *mut u8, len: usize) {
    count(FAULTED, 1);
    // SAFETY: `dst` is a private staging range or an exclusively owned
    // mapped destination of `len` bytes. Zero-initialize before forming
    // `&mut [u8]` so callers may pass uninitialized scratch capacity.
    unsafe {
        std::ptr::write_bytes(dst, 0, len);
        let into = std::slice::from_raw_parts_mut(dst, len);
        if !crate::host::read_title(src as *const u8, into) {
            into.fill(0);
            crate::shadow::unreadable(src as u64, len as u64);
        }
    }
}

/// Appends `len` bytes of title memory at `src` into `scratch` without
/// zero-filling the newly reserved tail first, returning the start offset.
#[inline]
pub(super) fn append_taken(scratch: &mut Vec<u8>, src: usize, len: usize) -> usize {
    let off = scratch.len();
    scratch.reserve(len);
    // SAFETY: `reserve(len)` guarantees at least `len` spare bytes at `off`,
    // and `take` always initializes all `len` bytes before `set_len`.
    unsafe {
        let dst = scratch.as_mut_ptr().add(off);
        take(src, dst, len);
        scratch.set_len(off + len);
    }
    off
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len, prev_pieces)` without introducing any gap.
#[inline]
pub(super) fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    prev_pieces: u32,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
        && prev_pieces < u32::MAX
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl Feed {
    pub(super) fn reset_pending_bounds(&mut self) {
        self.protected_prefix = 0;
        self.pending_min_at = u64::MAX;
        self.pending_max_end = 0;
        self.pending_stripes.clear();
    }

    pub(super) fn recompute_pending_bounds(&mut self) {
        self.reset_pending_bounds();
        // Compaction can change the offsets. Fail closed on retries.
        self.protected_prefix = self.scratch.len();
        for w in &self.pending_small {
            self.pending_min_at = self.pending_min_at.min(w.at);
            self.pending_max_end = self.pending_max_end.max(w.at + u64::from(w.len));
            if self.direct != 0 {
                self.pending_stripes.hold(w.at as usize, (w.at + u64::from(w.len)) as usize);
            }
        }
    }

    /// Flushes `pending_small` into `self.queued` as coalesced sequential
    /// upload-staging writes. Returns `Err(want)` if upload staging needs a new
    /// buffer; remaining blocks stay in `pending_small` to resume on retry.
    pub(super) fn flush_pending(&mut self, made: &mut Option<Made>) -> Result<(), Want> {
        if self.pending_small.is_empty() {
            return Ok(());
        }
        let Some(heap) = &self.heap else {
            self.pending_small.clear();
            self.reset_pending_bounds();
            self.scratch.clear();
            return Ok(());
        };
        let heap_start = heap.start;
        let heap_end = heap.end;
        let check_active = {
            #[cfg(feature = "diagnostics")]
            {
                self.model.is_some()
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                false
            }
        };
        // Keep gap bridging disabled while `cards_own` is empty (before the first
        // frame-heap flip registers GPU-written heaps 4 & 5) or when LARP_HEAP_CHECK=1
        // is active, so CPU-side gap reads can never overwrite GPU-owned ranges.
        // On a mapped heap only bridge bytes known from the exact fill
        // and preceding announcements. Never reread a gap from the title.
        let mapped = self.direct != 0 && parallel_direct();
        let max_gap = if self.cards_own.is_empty() || check_active {
            0
        } else {
            coalesce_gap()
        };
        let mut writes = std::mem::take(&mut self.pending_small);
        let mut blocks = std::mem::take(&mut self.coalesced_blocks);
        plan_spans(
            &mut writes,
            heap_start,
            &self.cards_own,
            max_gap,
            MAX_SPAN_BYTES,
            MAX_BRIDGED_GAP_BYTES,
            &mut blocks,
            |a, b| !mapped || self.known.covers(a, b),
        );
        for block in &blocks {
            let block_len = (block.end - block.start) as usize;
            let piece = match keep::cut_from(&mut self.staging, block_len as u64, made) {
                Ok(p) => p,
                Err(want) => {
                    // Keep remaining un-flushed writes in `pending_small` so
                    // retrying after `want.make()` emits them in exact order.
                    retain_unflushed_writes(&mut writes, block.first, block.start);
                    compact_pending_writes(&mut writes, &mut self.scratch);
                    self.pending_small = writes;
                    self.recompute_pending_bounds();
                    blocks.clear();
                    self.coalesced_blocks = blocks;
                    return Err(want);
                }
            };
            let data = piece.data;
            let group = &mut writes[block.first..block.first + block.count];
            if mapped && block.bridged {
                // A gap can contain a previous direct writer whose bytes
                // were captured under FEED but are still streaming to WC.
                // Join it before publishing DMA, which can start before
                // cut() waits for the epoch. FEED excludes new writers.
                let at = block.start as usize;
                let pieces = smallvec::smallvec![(heap_start + at, (self.direct + at) as *mut u8, block_len)];
                drop(direct_order(heap_start, heap_end, &pieces));
            }
            if !block.has_overlap && !(mapped && block.bridged) {
                // Non-overlapping writes are already sorted by `w.at`: stream
                // strictly sequentially into write-combined upload memory.
                let mut cursor = block.start;
                for w in group.iter() {
                    if w.at > cursor {
                        let gap_len = (w.at - cursor) as usize;
                        let dst_off = (cursor - block.start) as usize;
                        // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                        // written sequentially left-to-right.
                        debug_assert!(!mapped);
                        take(heap_start + cursor as usize, unsafe { data.add(dst_off) }, gap_len);
                    }
                    let dst_off = (w.at - block.start) as usize;
                    let len = w.len as usize;
                    // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                    // written sequentially left-to-right.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.scratch.as_ptr().add(w.scratch_off as usize), data.add(dst_off), len);
                    }
                    cursor = w.at + u64::from(w.len);
                }
            } else {
                assemble_block(block.start, block.end, group, &self.scratch, &mut self.block_buf, |gap_at, dst| {
                    if mapped {
                        self.known.copy(gap_at as usize, dst);
                    } else {
                        take(heap_start + gap_at as usize, dst.as_mut_ptr(), dst.len());
                    }
                });
                // SAFETY: `data` is mapped upload memory of `block_len` bytes,
                // written sequentially in one burst.
                unsafe {
                    std::ptr::copy_nonoverlapping(self.block_buf.as_ptr(), data, block_len);
                }
            }
            self.push_queued(piece, block.start, block_len as u64);
        }
        writes.clear();
        if writes.capacity() > 65536 {
            writes.shrink_to(65536);
        }
        self.pending_small = writes;
        self.reset_pending_bounds();
        blocks.clear();
        if blocks.capacity() > 65536 {
            blocks.shrink_to(65536);
        }
        self.coalesced_blocks = blocks;
        self.scratch.clear();
        if self.scratch.capacity() > SCRATCH_CAP {
            self.scratch.shrink_to(SCRATCH_CAP / 2);
        }
        if self.block_buf.capacity() > MAX_SPAN_BYTES as usize {
            self.block_buf.clear();
            self.block_buf.shrink_to(65536);
        }
        Ok(())
    }

    /// Appends a queued copy, coalescing with the previous entry when both
    /// come from the same staging arena and touch contiguously in both upload
    /// offset and card-buffer destination.
    pub(super) fn push_queued(&mut self, piece: Piece, at: u64, len: u64) {
        // An appended piece may cross into a new stripe. Mark every
        // piece, even if it won't get its own queue entry.
        if self.direct != 0 {
            direct::queued(at as usize, (at + len) as usize);
        }
        let room = if piece.arena.is_some() { len.next_multiple_of(16) } else { len };
        let seq = next_seq();
        if merge_if_next(&mut self.queued, seq, |q| &mut q.seq, |prev| prev.extend_cut(&piece, at, len, room)) {
            return;
        }
        let Piece { buffer, offset, data, arena } = piece;
        let was_empty = self.queued.is_empty();
        let source = Upload::Direct { buffer, data: data as usize };
        self.queued.push(Queued { seq, source, offset, arena, at, len, pieces: 1, room });
        if was_empty {
            QUEUED.store(true, Ordering::Release);
        }
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this one section of the feed's lock. `made`: upload
    /// memory made for this range's [`Want`] with the lock let go, taken
    /// first; what of it is not used stays there for the caller to drop
    /// with the lock let go. `Err`: the range needs upload memory not yet
    /// made, and nothing was taken or queued.
    pub(super) fn queue(&mut self, start: usize, from: usize, to: usize, made: &mut Option<Made>, open_cut: bool) -> Result<(), Want> {
        let byte_len = to - from;
        debug_assert!(byte_len > 0);
        // Buffer even whole transient pages when just the current cut
        // remains. Under backlog still combine touching and overlapping
        // pages, without forcing out unrelated snapshots. Eligibility
        // for CPU replay is checked again under FEED at drain.
        if coalesce_on() && (byte_len <= small_max()
            || (byte_len <= MAX_SPAN_BYTES as usize && self.direct != 0 && parallel_direct()
                && ((open_cut && direct::cut_now() <= direct::finished().saturating_add(1))
                    || (self.scratch.len() + byte_len <= SCRATCH_CAP && joins_pending(
                        &self.pending_small, &self.pending_stripes, self.pending_min_at,
                        self.pending_max_end, from - start, to - start,
                    )))))
        {
            if self.scratch.len() + byte_len > SCRATCH_CAP {
                self.flush_pending(made)?;
            }
            let scratch_off = append_taken(&mut self.scratch, from, byte_len);
            #[cfg(feature = "diagnostics")]
            if let Some(model) = &mut self.model {
                model[from - start..to - start].copy_from_slice(&self.scratch[scratch_off..scratch_off + byte_len]);
            }
            let at = (from - start) as u64;
            if self.direct != 0 && parallel_direct() {
                if byte_len <= known::SMALL {
                    let same = self.known.replace(from - start, &self.scratch[scratch_off..]);
                    if same && !self.cards_own.is_empty() {
                        // The current value may itself be queued. Keep
                        // that ordering and the reader exclusion of the
                        // omitted copy, even across the first drain.
                        self.scratch.truncate(scratch_off);
                        direct::queued(from - start, to - start);
                        self.unchanged.push((at, byte_len as u64));
                        QUEUED.store(true, Ordering::Release);
                        return Ok(());
                    }
                } else {
                    self.known.invalidate(from - start, byte_len);
                }
            }
            // Reserve on capture, including the entire last stripe. A direct
            // candidate can now leave this scratch batch intact until drain.
            if self.direct != 0 && page_recovery() {
                direct::queued(from - start, to - start);
            }
            self.pending_min_at = self.pending_min_at.min(at);
            self.pending_max_end = self.pending_max_end.max(at + byte_len as u64);
            if self.direct != 0 {
                self.pending_stripes.hold(from - start, to - start);
            }
            if open_cut {
                self.protected_prefix = self.scratch.len();
            }
            self.pending_small.push(SmallWrite {
                at,
                scratch_off: scratch_off as u32,
                len: byte_len as u32,
            });
            if self.pending_small.len() == 1 {
                QUEUED.store(true, Ordering::Release);
            }
            return Ok(());
        }
        // Preserve strict chronological ordering only when the direct large
        // write overlaps or lies within a bridgeable gap of buffered writes.
        let rel_from = (from - start) as u64;
        let rel_to = (to - start) as u64;
        // A mapped flush never reads over this upload. Its pages become
        // unknown below before another flush can plan a bridge.
        let pad = if self.cards_own.is_empty() || (self.direct != 0 && parallel_direct()) {
            0
        } else {
            coalesce_gap()
        };
        if !self.pending_small.is_empty()
            && pending_conflicts(
                &self.pending_small,
                self.pending_min_at,
                self.pending_max_end,
                rel_from,
                rel_to,
                pad,
            )
        {
            self.flush_pending(made)?;
        }
        let at = rel_from;
        let len = byte_len as u64;
        let extend = self.queued.last_mut().and_then(|last| {
            let Upload::Direct { data, .. } = last.source else { return None };
            let offset = extend_staged(last.at, &mut last.len, last.room, at, len, direct::queued)?;
            Some((data + offset as usize) as *mut u8)
        });
        let data = if let Some(data) = extend {
            data
        } else {
            let piece = keep::cut_from(&mut self.staging, len, made)?;
            let data = piece.data;
            self.push_queued(piece, at, len);
            data
        };
        self.known.invalidate(from - start, byte_len);
        // With the check: take into the model first, then upload memory.
        // A queued snapshot remains private until send takes the feed lock.
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `data` is mapped upload memory of `to - from` bytes,
            // apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), data, to - from) };
            return Ok(());
        }
        take(from, data, to - from);
        Ok(())
    }

    /// `LARP_HEAP_DIRECT`: title bytes `[from, to)` of the heap to be written
    /// in place into the card buffer, where [`direct::may`] allows it. The
    /// decision and the stripes' marks are made in this section of the
    /// feed's lock, in order with the copies queued around it. Only
    /// the non-sharded path comes here. The bytes
    /// themselves are written by the caller once the lock is let go
    /// (`later`, counted in [`direct::writing`] so a cut waits for them).
    /// With the check they are written here, through the model. False: not
    /// taken (always, with the switch off); the caller queues the range.
    pub(super) fn put_direct(
        &mut self,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
        later: &mut InPlace,
    ) -> Result<bool, Want> {
        if self.direct == 0 {
            return Ok(false);
        }
        if page_recovery() {
            // In parallel mode gap bridging is disabled and every buffered
            // destination already has a COPY mark. A disjoint announcement
            // need not turn a temporary conflict into a staged GPU upload.
            if !self.pending_small.is_empty() && !parallel_direct() {
                self.flush_pending(made)?;
            }
        } else if parallel_direct() {
            // Keep the cached scratch whole until the drain. A candidate in
            // a stripe the scratch holds is queued behind it, as the
            // scratch's flush would have marked that stripe pending; one in
            // no such stripe shares no byte with it. A later flush may
            // bridge it only from an exact snapshot of this same write.
            if self.pending_stripes.holds(from - start, to - start) {
                direct::held_back(from - start, to - start);
                return Ok(false);
            }
        } else {
            self.flush_pending(made)?;
        }
        if !direct::may(from - start, to - start) {
            return Ok(false);
        }
        let dst = (self.direct + (from - start)) as *mut u8;
        direct::wrote(from - start, to - start);
        // With the check: take into the model first, then the card buffer
        // (write-combined: not read back).
        #[cfg(feature = "diagnostics")]
        if let Some(model) = &mut self.model {
            let beside = &mut model[from - start..to - start];
            take(from, beside.as_mut_ptr(), to - from);
            // SAFETY: `dst` maps `to - from` bytes of the card buffer (the
            // heap's range lies in it), apart from the model.
            unsafe { std::ptr::copy_nonoverlapping(beside.as_ptr(), dst, to - from) };
            return Ok(true);
        }
        later.push((from, dst, to - from));
        Ok(true)
    }
}
