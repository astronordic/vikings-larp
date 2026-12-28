//! Writes queued per thread, joined at a submission.

use super::*;

/// Cache-line-isolated counter for cross-shard copy ordering so hot `SEQ`
/// increments do not false-share with `QUEUED`, `RANGE` or `GENERATION`.
#[repr(align(64))]
pub(super) struct AlignedU64(pub(super) AtomicU64);

/// The order of every copy queued, across the feed and its shards.
pub(super) static SEQ: AlignedU64 = AlignedU64(AtomicU64::new(0));
pub(super) static PROTECTED_SEQ: AtomicU64 = AtomicU64::new(0);

/// Taken before the copy's bytes are read: whoever gets a later number then
/// also sees what was written to title memory ahead of every earlier one.
#[inline]
pub(super) fn next_seq() -> u64 {
    SEQ.0.fetch_add(1, Ordering::AcqRel)
}

/// Merges a copy numbered `seq` into `queue`'s last copy (`merge`, which
/// changes it only when it returns true) when no copy anywhere was numbered
/// in between. Advance to the tail so the next consecutive cut can join too.
#[inline]
pub(super) fn merge_if_next<T>(queue: &mut [T], seq: u64, tail: impl Fn(&mut T) -> &mut u64, merge: impl FnOnce(&mut T) -> bool) -> bool {
    if let Some(prev) = queue.last_mut()
        && tail(prev).checked_add(1) == Some(seq)
        && merge(prev)
    {
        *tail(prev) = seq;
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// Shards (larpcity/larp#3859). Each title thread announces through one shard
// of its own choosing (round robin at its first announcement): a lock, upload
// memory and a queue of its own, so title job threads announcing thousands of
// ranges a frame do not all contend on one global lock, and copies happen
// outside the shard lock.
// ---------------------------------------------------------------------------
pub(super) const SHARDS_MADE: usize = 8;

/// Shards made with `LARP_HEAPFEED_SHARD_INFLIGHT` (default on, adapted
/// from larp-more-better v0.6.3, GPL-3.0-or-later): each with its own
/// cache-line-padded writers-in-flight counter ([`SHARD_WRITING`]), so the
/// title's 5–8 subrender workers plus the layer's own announcing threads
/// (heap ahead, texture events, the submission thread) each get a shard and
/// counter of their own instead of two threads sharing one line (round
/// robin over 8 put the 9th announcing thread on the 1st's).
pub(super) const SHARDS_WIDE: usize = 16;

/// How many shards the feed makes: [`SHARDS_WIDE`], or [`SHARDS_MADE`] with
/// `LARP_HEAPFEED_SHARD_INFLIGHT=0`.
pub(super) fn shards_made() -> usize {
    shard_count(crate::perf_flags::heapfeed_shard_inflight())
}

pub(super) fn shard_count(wide: bool) -> usize {
    if wide { SHARDS_WIDE } else { SHARDS_MADE }.min(MAX_SHARDS)
}

pub(super) struct Shard {
    pub(super) staging: Staging,
    pub(super) queued: Vec<Queued>,
    /// Small announcements (`<= small_max()`) snapshotted into cached RAM under
    /// this shard's uncontended lock, then coalesced across all shards at
    /// `send()` time into a handful of large sequential `CopyBufferRegion`s.
    pub(super) pending_small: Vec<ShardedSmallWrite>,
    pub(super) scratch: Vec<u8>,
    pub(super) pending_min_at: u64,
    pub(super) pending_max_end: u64,
    /// [`COUNTS`] of this shard's announcements, counted under its lock
    /// and folded into the frame line ([`line`]).
    pub(super) counts: [u64; 2 * EVENTS + 6],
}

/// Submitter-side coalescer for sharded small writes (`written_sharded`).
/// Lives behind its own mutex so coalescing, gap bridging, and upload-staging
/// bursts run completely outside `FEED` and all 8 `Shard` locks.
pub(super) struct SubmitCoalescer {
    pub(super) staging: Staging,
    pub(super) writes: Vec<ShardedSmallWrite>,
    pub(super) overlap_writes: Vec<ShardedSmallWrite>,
    pub(super) scratch_pool: Vec<Vec<u8>>,
    // Swap the metadata alongside the bytes. Grow/merge the submission's
    // flat array only after all recording workers have their locks back.
    pub(super) write_pool: Vec<Vec<ShardedSmallWrite>>,
    pub(super) blocks: Vec<CoalescedBlock>,
    pub(super) block_buf: Vec<u8>,
    pub(super) skip_ranges: Vec<(usize, usize)>,
    pub(super) conflict_seqs: Vec<u64>,
    pub(super) queued_spans: Vec<(u64, u64, u64)>,
    pub(super) cards_own_gen: u64,
    pub(super) cards_own: Option<Arc<Vec<(usize, usize)>>>,
    pub(super) lost: Vec<(u64, u64)>,
    pub(super) replay_held: direct::Held,
}

pub(super) static SUBMIT_COALESCE: Mutex<SubmitCoalescer> = Mutex::new(SubmitCoalescer {
    staging: Staging::new("upload memory of the fed graphics heap (coalesced)", uploads_made),
    writes: Vec::new(),
    overlap_writes: Vec::new(),
    scratch_pool: Vec::new(),
    write_pool: Vec::new(),
    blocks: Vec::new(),
    block_buf: Vec::new(),
    skip_ranges: Vec::new(),
    conflict_seqs: Vec::new(),
    queued_spans: Vec::new(),
    cards_own_gen: 0,
    cards_own: None,
    lost: Vec::new(),
    replay_held: direct::Held::new(),
});

/// Small writes a take could not stage ([`SubmitCoalescer::lost`]) join the
/// `writes` of this one, `scratch` being the pool's entry `index`. Their bytes
/// are taken from title memory again, under numbers of now: the snapshots may
/// be older than a copy of the same bytes that did go up, while title memory
/// is never older than any. What the card owns by now is left out. Widens
/// the bounds of `writes`.
pub(super) fn retake(
    lost: &mut Vec<(u64, u64)>,
    heap_start: usize,
    cards_own: &[(usize, usize)],
    index: usize,
    scratch: &mut Vec<u8>,
    writes: &mut Vec<ShardedSmallWrite>,
    bounds: &mut (u64, u64),
) {
    for (at, len) in lost.drain(..) {
        let from = heap_start + at as usize;
        for (mut from, to) in outside(from, from + len as usize, cards_own) {
            while from < to {
                let len = (to - from).min(SMALL_MAX);
                let (seq, at) = (next_seq(), (from - heap_start) as u64);
                let scratch_off = append_taken(scratch, from, len) as u32;
                writes.push(ShardedSmallWrite { at, seq, scratch_off, len: len as u16, shard: index as u8 });
                *bounds = (bounds.0.min(at), bounds.1.max(at + len as u64));
                from += len;
            }
        }
    }
}

/// Only copies near this take's small writes can obstruct a bridged gap.
/// Include overlapping writes and the bounds widened by retries. When no
/// copy meets that window, borrow the already sorted card ranges directly.
pub(super) fn build_skip_ranges<'a>(
    cards_own: &'a [(usize, usize)],
    heap_start: usize,
    queued: &[Queued],
    extra: &[ShardedSmallWrite],
    bounds: (u64, u64),
    max_gap: u64,
    out: &'a mut Vec<(usize, usize)>,
) -> &'a [(usize, usize)] {
    out.clear();
    if max_gap == 0 || (queued.is_empty() && extra.is_empty()) {
        return cards_own;
    }
    let lo = bounds.0.saturating_sub(max_gap);
    let hi = bounds.1.saturating_add(max_gap);
    let spans = queued.iter().map(|q| (q.at, q.len))
        .chain(extra.iter().map(|w| (w.at, u64::from(w.len))));
    for (at, len) in spans {
        if at >= hi || at.saturating_add(len) <= lo {
            continue;
        }
        let a = heap_start.saturating_add(at as usize);
        let b = a.saturating_add(len as usize);
        if a < b {
            out.push((a, b));
        }
    }
    if out.is_empty() {
        return cards_own;
    }
    out.extend_from_slice(cards_own);
    out.sort_unstable();
    let mut write = 0usize;
    for read in 1..out.len() {
        let (a, b) = out[read];
        if a <= out[write].1 {
            out[write].1 = out[write].1.max(b);
        } else {
            write += 1;
            out[write] = (a, b);
        }
    }
    out.truncate(write + 1);
    out
}

/// Each queued copy is (start, exclusive end, sequence number). Keep the
/// actual queue in capture order and sort only the intersecting spans.
/// Partitions `writes` in-place into:
/// - `writes` (clean): small writes strictly disjoint from every large write in
///   `queued` AND from every write moved to `overlap_out`. These commute with
///   everything and coalesce in one pass with full `COALESCE_GAP` (using
///   `build_skip_ranges` to avoid bridging across `queued` or `overlap_out`).
/// - `overlap_out`: the rare small writes that literally overlap a large write
///   in `queued` (or another write in `overlap_out`), with the conflicting large
///   writes' sorted `seq` boundaries written to `conflict_seqs`.
/// Returns true only when the sweep sorted the clean writes by (at, seq).
pub(super) fn partition_overlapping_small_writes(
    queued: impl Iterator<Item = (u64, u64, u64)>,
    writes: &mut Vec<ShardedSmallWrite>,
    small_min: u64,
    small_max: u64,
    overlap_out: &mut Vec<ShardedSmallWrite>,
    conflict_seqs: &mut Vec<u64>,
    spans: &mut Vec<(u64, u64, u64)>,
) -> bool {
    overlap_out.clear();
    conflict_seqs.clear();
    spans.clear();
    if writes.is_empty() {
        return false;
    }
    for (lo, hi, seq) in queued {
        if lo < small_max && hi > small_min {
            spans.push((lo, hi, seq));
        }
    }
    if spans.is_empty() {
        return false;
    }
    // A lone queued copy in a hole is cheaper to reject with one scan.
    if let &[(lo, hi, _)] = spans.as_slice()
        && !writes.iter().any(|w| w.at + u64::from(w.len) > lo && w.at < hi)
    {
        return false;
    }
    // All copies cover the whole batch: no address sorting or copying needed.
    if spans.iter().all(|&(lo, hi, _)| lo <= small_min && hi >= small_max) {
        conflict_seqs.extend(spans.iter().map(|s| s.2));
        conflict_seqs.sort_unstable();
        conflict_seqs.dedup();
        std::mem::swap(writes, overlap_out);
        return false;
    }
    writes.sort_unstable_by_key(|w| (w.at, w.seq));
    spans.sort_unstable_by_key(|s| s.0);
    let mut queued = spans.iter().peekable();
    let mut covered_to = 0;
    let mut clean = 0;
    let mut i = 0;
    while i < writes.len() {
        // Strict overlaps form a continuous component. Touching endpoints
        // alone must not move the next write into a different epoch.
        let first = i;
        let start = writes[i].at;
        let mut end = start + u64::from(writes[i].len);
        i += 1;
        while i < writes.len() && writes[i].at < end {
            end = end.max(writes[i].at + u64::from(writes[i].len));
            i += 1;
        }
        // A queued copy can meet many components. Record it once and
        // carry only the farthest end forward to the next component.
        while let Some(&(_, hi, seq)) = queued.next_if(|s| s.0 < end) {
            if hi > start {
                conflict_seqs.push(seq);
                covered_to = covered_to.max(hi);
            }
        }
        if start < covered_to {
            overlap_out.extend_from_slice(&writes[first..i]);
        } else if queued.peek().is_none() {
            // No remaining copy reaches this component or the sorted tail.
            if clean != first {
                writes.copy_within(first.., clean);
            }
            clean += writes.len() - first;
            break;
        } else {
            if clean != first {
                writes.copy_within(first..i, clean);
            }
            clean += i - first;
        }
    }
    writes.truncate(clean);
    conflict_seqs.sort_unstable();
    conflict_seqs.dedup();
    true
}

/// Split windows are consecutive and share a complete group. Cache the
/// newest snapshot, not its index, because replay can reorder the group.
#[derive(Default)]
pub(super) struct GroupSequence {
    pub(super) first: usize,
    pub(super) count: usize,
    pub(super) latest: ShardedSmallWrite,
}

impl GroupSequence {
    pub(super) fn latest(&mut self, first: usize, group: &[ShardedSmallWrite]) -> ShardedSmallWrite {
        if let [only] = group {
            return *only;
        }
        if self.first != first || self.count != group.len() {
            self.first = first;
            self.count = group.len();
            self.latest = *group.iter().max_by_key(|w| w.seq).expect("nonempty coalesced group");
        }
        self.latest
    }

    // Tequila v0.2.0 (#669). When the newest write covers this entire
    // window, copy from the shard directly and leave block_buf untouched.
    pub(super) fn overlap_bytes<'a>(
        &mut self,
        block: &CoalescedBlock,
        group: &mut [ShardedSmallWrite],
        scratches: &'a [Vec<u8>],
        block_buf: &mut [u8],
        read_gap: impl FnMut(u64, &mut [u8]),
    ) -> (u64, Option<&'a [u8]>) {
        let latest = self.latest(block.first, group);
        if latest.at <= block.start && latest.at + u64::from(latest.len) >= block.end {
            let off = latest.scratch_off as usize + (block.start - latest.at) as usize;
            let len = (block.end - block.start) as usize;
            return (latest.seq, Some(&scratches[usize::from(latest.shard)][off..off + len]));
        }
        assemble_block_with(
            block.start,
            block.end,
            group,
            block_buf,
            |w| shard_bytes(scratches, w),
            read_gap,
        );
        (latest.seq, None)
    }
}

/// The full-coverage path can swap the clean and overlapping vectors.
/// Apply the same retention limit whichever vector received the burst.
pub(super) fn clear_submit_batch<T>(batch: &mut Vec<T>) {
    batch.clear();
    if batch.capacity() > 65_536 {
        batch.shrink_to(65_536);
    }
}

pub(super) struct ChunkCut<'a> {
    pub(super) index: usize,
    pub(super) offset: u64,
    pub(super) arena: Option<usize>,
    pub(super) data: &'a mut [std::mem::MaybeUninit<u8>],
}

pub(super) trait ChunkStaging {
    fn cut(&mut self, bytes: usize) -> Option<ChunkCut<'_>>;
    fn taken(&mut self, arena: Option<usize>, number: u64);
}

pub(super) struct SubmitUploads<'a> {
    pub(super) staging: &'a mut Staging,
    pub(super) made: &'a mut Option<Made>,
    pub(super) chunks: &'a mut Vec<Piece>,
}

impl ChunkStaging for SubmitUploads<'_> {
    fn cut(&mut self, bytes: usize) -> Option<ChunkCut<'_>> {
        let piece = loop {
            match keep::cut_from(self.staging, bytes as u64, self.made) {
                Ok(piece) => break piece,
                Err(want) => {
                    drop(self.made.take());
                    *self.made = Some(want.make()?);
                }
            }
        };
        let index = self.chunks.len();
        let Piece { offset, data, arena, .. } = piece;
        self.chunks.push(piece);
        // SAFETY: this fresh cut is exclusively writable for the duration
        // of the borrow. Its mapping may contain uninitialized padding.
        let data = unsafe { std::slice::from_raw_parts_mut(data.cast(), bytes) };
        Some(ChunkCut { index, offset, arena, data })
    }

    fn taken(&mut self, arena: Option<usize>, number: u64) {
        self.staging.taken(arena, number);
    }
}

pub(super) fn shard_bytes<'a>(scratches: &'a [Vec<u8>], w: &ShardedSmallWrite) -> &'a [u8] {
    &scratches[usize::from(w.shard)][w.scratch_off as usize..][..usize::from(w.len)]
}

/// Write each byte once, in address order. A gap is still a guarded read
/// of title memory, and the newest sequence can be at any address.
pub(super) fn stage_disjoint(
    start: u64,
    group: &[ShardedSmallWrite],
    scratches: &[Vec<u8>],
    heap_start: usize,
    dst: &mut [std::mem::MaybeUninit<u8>],
) -> u64 {
    let mut seq = 0;
    let mut cursor = 0;
    for w in group {
        seq = seq.max(w.seq);
        let at = (w.at - start) as usize;
        debug_assert!(at >= cursor);
        if at > cursor {
            let gap = &mut dst[cursor..at];
            take(heap_start + start as usize + cursor, gap.as_mut_ptr().cast(), gap.len());
        }
        let src = shard_bytes(scratches, w);
        cursor = at + src.len();
        dst[at..cursor].write_copy_of_slice(src);
    }
    debug_assert_eq!(cursor, dst.len());
    seq
}

/// Coalesces one conflict-free epoch. Stream disjoint writes left to right
/// into write-combined staging. Only overlapping writes need ordered replay
/// in ordinary memory. GPU copies exclude alignment padding.
/// Returns the ranges `(at, len)` of the writes that had no upload memory,
/// without the gaps between them: they do not go up.
#[allow(clippy::too_many_arguments)]
pub(super) fn flush_sharded_batch(
    writes: &mut [ShardedSmallWrite],
    sorted: bool,
    scratches: &[Vec<u8>],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    number: u64,
    staging: &mut impl ChunkStaging,
    blocks: &mut Vec<CoalescedBlock>,
    block_buf: &mut Vec<u8>,
    queued: &mut Vec<Queued>,
) -> Vec<(u64, u64)> {
    if sorted {
        plan_sorted(writes, heap_start, cards_own, max_gap, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, blocks, |_, _| true);
    } else {
        coalesce_spans_into(writes, heap_start, cards_own, max_gap, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, blocks);
    }
    let mut sequence = GroupSequence::default();
    let mut remaining = blocks.as_slice();
    while !remaining.is_empty() {
        let mut bytes = 0;
        let mut count = 0;
        for block in remaining {
            let padded = ((block.end - block.start) as usize).next_multiple_of(16);
            if bytes + padded > CHUNK_BUDGET {
                break;
            }
            bytes += padded;
            count += 1;
        }
        // Coalescing splits even long overlap chains at MAX_SPAN_BYTES.
        debug_assert!(count > 0);
        let (chunk, rest) = remaining.split_at(count);
        let Some(ChunkCut { index, offset, arena, data }) = staging.cut(bytes) else {
            no_upload_memory();
            let mut lost: Vec<(u64, u64)> = Vec::new();
            for block in remaining {
                for w in &writes[block.first..block.first + block.count] {
                    // The blocks of a long overlap chain share their writes.
                    let (from, to) = (w.at.max(block.start), (w.at + u64::from(w.len)).min(block.end));
                    match lost.last_mut() {
                        _ if from >= to => {}
                        Some((at, len)) if from <= *at + *len => *len = (*len).max(to - *at),
                        _ => lost.push((from, to - from)),
                    }
                }
            }
            return lost;
        };
        remaining = rest;
        let mut rel = 0;
        for block in chunk {
            let len = (block.end - block.start) as usize;
            let dst = &mut data[rel..rel + len];
            let group = &mut writes[block.first..block.first + block.count];
            let seq = if !block.has_overlap {
                stage_disjoint(block.start, group, scratches, heap_start, dst)
            } else {
                if block_buf.len() < len {
                    // Keep the high-water length across epochs without
                    // growing geometrically past the retention cap.
                    block_buf.reserve_exact(CHUNK_BUDGET - block_buf.len());
                    block_buf.resize(len, 0);
                }
                let scratch = &mut block_buf[..len];
                let (seq, snapshot) = sequence.overlap_bytes(block, group, scratches, scratch, |at, gap| {
                    take(heap_start + at as usize, gap.as_mut_ptr(), gap.len());
                });
                dst.write_copy_of_slice(snapshot.unwrap_or(scratch));
                seq
            };
            let room = len.next_multiple_of(16);
            queued.push(Queued {
                seq,
                source: Upload::Chunk(index),
                offset: offset + rel as u64,
                arena,
                at: block.start,
                len: len as u64,
                pieces: u32::from(rel == 0),
                room: room as u64,
            });
            rel += room;
        }
        debug_assert_eq!(rel, bytes);
        staging.taken(arena, number);
    }
    blocks.clear();
    Vec::new()
}

/// Writers of a shard still taking bytes, by the parity of their generation.
#[repr(align(128))]
pub(super) struct ShardWriting(pub(super) [std::sync::atomic::AtomicUsize; 2]);

pub(super) static SHARD_WRITING: [ShardWriting; MAX_SHARDS] =
    [const { ShardWriting([const { std::sync::atomic::AtomicUsize::new(0) }; 2]) }; MAX_SHARDS];
pub(super) const MAX_SHARDS: usize = 32;

/// Whether [`CARDS_OWN`] holds any range: when not, an announcement skips it.
pub(super) static CARDS_OWN_ANY: AtomicBool = AtomicBool::new(false);

pub(super) fn shards() -> &'static [Mutex<Shard>] {
    static SHARDS: OnceLock<Box<[Mutex<Shard>]>> = OnceLock::new();
    SHARDS.get_or_init(|| {
        let n = shards_made();
        tracing::info!(shards = n, "the fed graphics heap: announcements through shards of their own");
        (0..n).map(|_| Mutex::new(Shard::new())).collect()
    })
}

impl Shard {
    pub(super) fn new() -> Self {
        Self {
            staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
            queued: Vec::new(),
            pending_small: Vec::new(),
            scratch: Vec::new(),
            pending_min_at: u64::MAX,
            pending_max_end: 0,
            counts: [0; 2 * EVENTS + 6],
        }
    }

    /// Snapshot and number a small write under the same shard lock. If
    /// scratch is full the caller stages it without dropping that lock.
    #[inline]
    pub(super) fn snapshot(&mut self, index: usize, start: usize, from: usize, len: usize, event: Event) -> bool {
        self.snapshot_with(index, start, from, len, event, |scratch| append_taken(scratch, from, len))
    }

    /// [`Shard::snapshot`] with the read of the title's bytes given: it appends
    /// `len` bytes to the scratch and returns where they begin.
    #[inline]
    pub(super) fn snapshot_with(
        &mut self,
        index: usize,
        start: usize,
        from: usize,
        len: usize,
        event: Event,
        append: impl FnOnce(&mut Vec<u8>) -> usize,
    ) -> bool {
        debug_assert!(len <= MID_MAX);
        if self.scratch.len() + len > SHARD_SCRATCH_CAP {
            return false;
        }
        // Numbered before the bytes are read, as large copies are: one that
        // reads bytes from before another thread's write has the lower number.
        let seq = next_seq();
        let scratch_off = append(&mut self.scratch);
        debug_assert_eq!(scratch_off + len, self.scratch.len());
        let at = (from - start) as u64;
        self.pending_min_at = self.pending_min_at.min(at);
        self.pending_max_end = self.pending_max_end.max(at + len as u64);
        let snapshot = ShardedSmallWrite {
            at,
            seq,
            scratch_off: scratch_off as u32,
            len: len as u16,
            shard: index as u8,
        };
        // Never pack an open-cut prefix with a later, replayable suffix.
        if direct::in_use() {
            self.pending_small.push(snapshot);
        } else {
            push_snapshot(&mut self.pending_small, snapshot, small_max());
        }
        self.counts[2 * event as usize] += 1;
        self.counts[2 * event as usize + 1] += len as u64;
        true
    }

    pub(super) fn stage(&mut self, start: usize, from: usize, bytes: usize, event: Event, made: &mut Option<Made>) -> Result<Pending, Want> {
        let (at, len) = ((from - start) as u64, bytes as u64);
        let piece = keep::cut_from(&mut self.staging, len, made)?;
        let room = if piece.arena.is_some() { len.next_multiple_of(16) } else { len };
        let seq = next_seq();
        let merged = merge_if_next(&mut self.queued, seq, |q| &mut q.seq,
            |prev| prev.extend_cut(&piece, at, len, room));
        let Piece { buffer, offset, data, arena } = piece;
        if !merged {
            let source = Upload::Direct { buffer, data: data as usize };
            self.queued.push(Queued { seq, source, offset, arena, at, len, pieces: 1, room });
        }
        self.counts[2 * event as usize] += 1;
        self.counts[2 * event as usize + 1] += len;
        Ok(Pending { src: from, dst: data, len: bytes })
    }
}

/// This thread's shard, and its index.
pub(super) fn my_shard(shards: &'static [Mutex<Shard>]) -> (usize, &'static Mutex<Shard>) {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
    }
    let i = MINE.with(|m| {
        if m.get() == usize::MAX {
            m.set(NEXT.fetch_add(1, Ordering::Relaxed));
        }
        m.get()
    });
    let i = i % shards.len();
    (i, &shards[i])
}

/// The card's own ranges as last told ([`cards_own`]), read without the feed's lock.
pub(super) static CARDS_OWN: std::sync::RwLock<Option<Arc<Vec<(usize, usize)>>>> = std::sync::RwLock::new(None);

/// Moved each time [`CARDS_OWN`] changes (after it is written).
pub(super) static CARDS_OWN_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `f` given [`CARDS_OWN`] as this thread last took it, refreshed when
/// [`CARDS_OWN_GEN`] has moved.
pub(super) fn cards_own_mine<R>(f: impl FnOnce(Option<&[(usize, usize)]>) -> R) -> R {
    thread_local! {
        static MINE: std::cell::RefCell<(u64, Option<Arc<Vec<(usize, usize)>>>)> = const { std::cell::RefCell::new((0, None)) };
    }
    let generation = CARDS_OWN_GEN.load(Ordering::Acquire);
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        if m.0 != generation {
            m.1 = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner()).clone();
            m.0 = generation;
        }
        f(m.1.as_deref().map(Vec::as_slice))
    })
}

/// `[from, to)` without the card's own ranges as they are now, where it holds
/// any of them.
pub(super) fn own_split(from: usize, to: usize) -> Option<OutsidePieces> {
    if !CARDS_OWN_ANY.load(Ordering::Acquire) {
        return None;
    }
    cards_own_mine(|own| {
        let own = own?;
        let i = own.partition_point(|&(_, b)| b <= from);
        own.get(i).is_some_and(|&(a, _)| a < to).then(|| outside(from, to, &own[i..]))
    })
}

/// An announcement held `bytes` of the card's own ranges, which are refused.
pub(super) fn count_refused(bytes: usize) {
    if bytes > 0 {
        count(REFUSED, 1);
        count(REFUSED + 1, bytes as u64);
    }
}

/// [`written`] through this thread's shard, the heap made (`[start, stop)`
/// already loaded from `RANGE` by [`written`], `stop != 0`):
/// false when the shards are off (the caller goes the feed's way).
pub(super) fn written_sharded(address: usize, end: usize, start: usize, stop: usize, event: Event) -> bool {
    // Set before the range was published, and for good.
    let in_place = direct::in_use();
    if !outside_lock() || (in_place && !direct::sharded()) || shards().is_empty() {
        return false;
    }
    let shards = shards();
    #[cfg(feature = "diagnostics")]
    if check_on() {
        return false;
    }
    let (from, to) = (address.max(start), end.min(stop));
    if from >= to {
        return true;
    }
    let (index, shard) = my_shard(shards);
    let limit = if coalesce_on() { small_max() } else { 0 };
    if in_place {
        count_refused(written_in_place(shard, index, start, (from, to), event, limit));
        return true;
    }
    // Refresh the remaining range under the shard lock after every
    // allocation and every unlocked batch. Avoid holding it over copies.
    let mut at = from;
    let mut made = None;
    let mut refused = 0;
    while at < to {
        let mut pending = smallvec::SmallVec::<[Pending; 4]>::new();
        let mut want = None;
        let writer = {
            let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
            let split = own_split(at, to);
            let single = [(at, to)];
            let pieces = split.as_deref().unwrap_or(&single);
            for &(a, b) in pieces {
                refused += a - at;
                at = a;
                let len = b - a;
                if len > limit || !s.snapshot(index, start, a, len, event) {
                    match s.stage(start, a, len, event, &mut made) {
                        Ok(p) => pending.push(p),
                        Err(w) => {
                            want = Some(w);
                            break;
                        }
                    }
                }
                at = b;
                if pending.len() == 4 {
                    break;
                }
            }
            if want.is_none() && pending.len() < 4 {
                refused += to - at;
                at = to;
            }
            if !pieces.is_empty() {
                publish_queued();
            }
            (!pending.is_empty()).then(|| register_writer(&SHARD_WRITING[index].0))
        };
        if let Some(writer) = writer {
            take_pending(&pending, writer);
        }
        drop(made.take());
        if let Some(w) = want {
            made = w.make();
            if made.is_none() {
                missed(at, to);
                break;
            }
        }
    }
    count_refused(refused);
    true
}

/// What came of one try to put a range on the card ([`put_outside`]).
pub(super) enum Put<W> {
    Done,
    /// Upload memory has to be made first, and nothing was taken.
    Want(W),
    /// The card's own ranges are others now, and nothing was taken.
    OwnMoved,
}

/// Puts `[at, to)` on the card but for the card's own ranges, and returns how
/// many bytes those held. `first`: the first range of `[at, to)` outside them
/// and the [`CARDS_OWN_GEN`] it was worked out at; `put`: one try at all of
/// it. Asked anew before each try, since the ranges may have moved while
/// upload memory was made (`make`, no lock held) or a lock was waited for.
pub(super) fn put_outside<W, M>(
    (mut at, to): (usize, usize),
    mut first: impl FnMut(usize, usize) -> (u64, Option<(usize, usize)>),
    mut put: impl FnMut((usize, usize), u64, &mut Option<M>) -> Put<W>,
    mut make: impl FnMut(W) -> Option<M>,
) -> usize {
    let (mut made, mut refused) = (None, 0);
    while at < to {
        let (own, piece) = first(at, to);
        let Some((a, b)) = piece else {
            return refused + to - at;
        };
        match put((a, b), own, &mut made) {
            Put::Done => {
                refused += a - at;
                at = b;
            }
            Put::OwnMoved => {}
            Put::Want(want) => {
                drop(made.take());
                made = make(want);
                if made.is_none() {
                    missed(at, to);
                    return refused;
                }
            }
        }
    }
    refused
}

/// `LARP_HEAP_DIRECT`: the announced `range` but for the card's own ranges,
/// whose bytes in it are returned. Each range between those goes into the card
/// buffer in place, or as one copy through this thread's shard where a stripe
/// of it may not be written now ([`direct`]). The stripes' locks are never held
/// while upload memory is made, nor while a large copy's bytes are taken:
/// those may be newer than its number says, never older.
///
/// The card's own ranges are looked at again where the range is decided, in
/// the writers' epoch or under the shard's lock. A writer that still finds them
/// as they were is ahead of the cut or the take of every submission made
/// since they moved, so its bytes land before what the card writes there.
pub(super) fn written_in_place(
    shard: &Mutex<Shard>,
    index: usize,
    start: usize,
    range: (usize, usize),
    event: Event,
    limit: usize,
) -> usize {
    let first = |at, to| {
        let own = CARDS_OWN_GEN.load(Ordering::Acquire);
        (own, own_split(at, to).map_or(Some((at, to)), |split| split.first().copied()))
    };
    let put = |(a, b): (usize, usize), own, made: &mut Option<Made>| {
        let len = b - a;
        let moved = || CARDS_OWN_GEN.load(Ordering::Acquire) != own;
        let mut staged = None;
        let put = direct::place(
            index,
            (a - start, b - start),
            |dst| {
                if moved() {
                    return Put::OwnMoved;
                }
                take(a, dst, len);
                Put::Done
            },
            |stripes| {
                let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
                if moved() {
                    return Put::OwnMoved;
                }
                if len > limit || !s.snapshot(index, start, a, len, event) {
                    match s.stage(start, a, len, event, made) {
                        Ok(pending) => staged = Some((pending, register_writer(&SHARD_WRITING[index].0))),
                        Err(want) => return Put::Want(want),
                    }
                }
                // Moved only with every shard held: the take that gets this copy.
                let generation = GENERATION.load(Ordering::Relaxed);
                stripes.queue(generation);
                publish_queued();
                Put::Done
            },
        );
        if let Some((pending, writer)) = staged {
            take_pending(&[pending], writer);
        }
        put
    };
    put_outside(range, first, put, Want::make)
}
