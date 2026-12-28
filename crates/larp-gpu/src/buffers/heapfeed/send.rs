//! The heap's writes sent to the card.

use super::*;

/// How the copies of the sends since the last line lie in the card buffer
/// ([`lie`]): sends, their copies; of the copies, sorted by where they go
/// in their send and each held against the furthest byte those before it
/// reach, those that begin before it, at it (and of these, those whose
/// upload piece also begins where that copy's ends), within [`LIE_NEAR`]
/// bytes behind it and those bytes, within [`LIE_CLOSE`] and those bytes,
/// and further.
pub(super) static LIE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
pub(super) const LIE_NEAR: u64 = 64;
pub(super) const LIE_CLOSE: u64 = 4096;

/// Counts how the copies of one send lie in the card buffer ([`LIE`]), for
/// what fewer and larger copies could be: copies that touch are one copy
/// if their upload pieces touch as well; copies with a gap between are one
/// only by a copy that writes the gap too.
pub(super) fn lie(queued: &[Queued], chunks: &[Piece]) {
    let mut order: Vec<&Queued> = queued.iter().collect();
    order.sort_unstable_by_key(|q| q.at);
    let mut counts = [0u64; 10];
    (counts[0], counts[1]) = (1, order.len() as u64);
    // The copy before that reaches furthest.
    let mut reach: Option<&Queued> = None;
    for q in order {
        if let Some(r) = reach {
            let end = r.at + r.len;
            match q.at.checked_sub(end) {
                None => counts[2] += 1,
                Some(0) => {
                    counts[3] += 1;
                    counts[4] += u64::from(
                        q.offset == r.offset + r.len && q.source.buffer(chunks) == r.source.buffer(chunks),
                    );
                }
                Some(gap) if gap <= LIE_NEAR => (counts[5], counts[6]) = (counts[5] + 1, counts[6] + gap),
                Some(gap) if gap <= LIE_CLOSE => (counts[7], counts[8]) = (counts[7] + 1, counts[8] + gap),
                Some(_) => counts[9] += 1,
            }
            if q.at + q.len <= end {
                continue;
            }
        }
        reach = Some(q);
    }
    for (sum, n) in LIE.iter().zip(counts) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
}

/// Behind [`line`], where sends were counted ([`lie`]).
pub(super) fn lie_line(frames: f64) {
    let c = LIE.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    if c[0] == 0.0 {
        return;
    }
    tracing::info!(
        "the fed graphics heap's copies by where they lie (LARP_CARD_TIMES), per frame: {:.1} sends of {:.1} copies; sorted by where they go in their send, each against the furthest byte those before it reach: {:.1} begin          before it, {:.1} at it ({:.1} of them with their upload pieces touching too), {:.1} within {LIE_NEAR} bytes          behind it ({:.0} bytes between), {:.1} within {LIE_CLOSE} ({:.1} KB between), {:.1} further; the first of          each send and those further make {:.1} blocks",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        c[5],
        c[6],
        c[7],
        c[8] / 1e3,
        c[9],
        c[0] + c[9],
    );
}

/// Whether copies wait for a submission ([`send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// Invokes `on_taken(arena)` once per original staging cut represented by
/// `queued` (accounting for coalesced [`Queued::pieces`]).
pub(super) fn take_queued_pieces<T>(
    queued: &[T],
    mut arena_and_pieces: impl FnMut(&T) -> (Option<usize>, u32),
    mut on_taken: impl FnMut(Option<usize>),
) {
    for q in queued {
        let (arena, pieces) = arena_and_pieces(q);
        for _ in 0..pieces {
            on_taken(arena);
        }
    }
}

/// The initial direct verdict is still counted by direct::line. Count
/// recovered snapshots separately, without counting an announcement twice.
pub(super) static RECOVERED: AtomicU64 = AtomicU64::new(0);
pub(super) static RECOVERED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static BUSY_DRAINS: AtomicU64 = AtomicU64::new(0);
pub(super) static UNCHANGED: AtomicU64 = AtomicU64::new(0);

// Only refine destinations within the *current* submission, once all
// earlier readers have retired. Never use these smaller pages to infer
// which bytes a shader in flight can read: DIRECT stays at 64 KiB. (COPY
// marks the bytes a queued copy writes, so its 4 KiB pages guess nothing.)
pub(super) const RECOVERY_PAGE: usize = 4096;

pub(super) fn destination_pages(at: u64, len: u64) -> std::ops::Range<usize> {
    at as usize / RECOVERY_PAGE..((at + len) as usize).div_ceil(RECOVERY_PAGE)
}

pub(super) fn mark_staged(staged: &mut [u64], queued: &[Queued], number: u64) {
    for q in queued {
        staged[destination_pages(q.at, q.len)].fill(number);
    }
}

/// Graphics, compute and copy must all be complete. D3D12 reports
/// u64::MAX on device removal. Unsignalled work has no usable proof.
pub(crate) fn heap_idle(unsignalled: bool, mut fences: impl Iterator<Item = (u64, u64)>) -> bool {
    !unsignalled && (0..3).all(|_| {
        fences.next().is_some_and(|(target, done)| done != u64::MAX && done >= target)
    })
}

/// Replay in capture order (also restored by compact_pending_writes on
/// allocation failure). An older staged write might overwrite a CPU store.
/// Propagate that exclusion through crossing writes so a later overlap
/// cannot pass an earlier rejected snapshot, even across the two drains.
pub(super) fn recover_snapshots(
    pending: &mut Vec<SmallWrite>,
    staged: &mut [u64],
    number: u64,
    mut eligible: impl FnMut(SmallWrite) -> bool,
    mut replay: impl FnMut(SmallWrite),
) -> usize {
    let before = pending.len();
    pending.retain(|&w| {
        let covered = &mut staged[destination_pages(w.at, u64::from(w.len))];
        if covered.contains(&number) || !eligible(w) {
            covered.fill(number);
            true
        } else {
            replay(w);
            false
        }
    });
    before - pending.len()
}

/// Rebuild Held in capture order. Only the staged middle can overwrite a
/// later CPU store. Keeping one interval per input avoids fragmentation
/// and preserves the original scratch offsets across allocation retries.
pub(super) fn recover_lines(
    pending: &mut Vec<SmallWrite>,
    held: &mut direct::Held,
    mut conflicts: impl FnMut(SmallWrite, &direct::Held) -> Option<std::ops::Range<usize>>,
    mut replay: impl FnMut(SmallWrite),
) -> usize {
    held.clear();
    let mut recovered = 0;
    pending.retain_mut(|w| {
        let from = w.at as usize;
        let to = from + w.len as usize;
        let Some(busy) = conflicts(*w, held) else {
            replay(*w);
            recovered += 1;
            return false;
        };
        debug_assert!(from <= busy.start && busy.start < busy.end && busy.end <= to);
        if busy.start > from || busy.end < to {
            let part = |a: usize, b: usize| SmallWrite {
                at: a as u64, len: (b - a) as u32, scratch_off: w.scratch_off + (a - from) as u32,
            };
            if from < busy.start { replay(part(from, busy.start)); }
            if busy.end < to { replay(part(busy.end, to)); }
            *w = part(busy.start, busy.end);
            recovered += 1;
        }
        held.hold(busy.start, busy.end);
        true
    });
    recovered
}

impl Feed {
    /// At a drain only, with both the submission lock and FEED held. A flight
    /// that blocked the original announcement may have completed while the
    /// title recorded more draws. Never wait for it or treat execute as done.
    /// No global FINISHED or epoch is advanced by this optimization.
    pub(super) fn recover_direct(&mut self, number: u64, idle: bool) {
        if self.direct == 0 || self.pending_small.is_empty() || !parallel_direct() || direct::post_cut() {
            return;
        }
        // The opt-in driver idle check has its own page reservations.
        // Ordinary scratch only holds lines in pending_stripes, leaving
        // COPY available for detecting staged destinations at either drain.
        let (finished, protected) = if page_recovery() {
            if !idle {
                BUSY_DRAINS.fetch_add(1, Ordering::Relaxed);
                return;
            }
            mark_staged(&mut self.staged, &self.queued, number);
            (None, 0)
        } else {
            let (finished, protected) = direct::replay_window(self.protected_prefix);
            if protected >= self.scratch.len() {
                BUSY_DRAINS.fetch_add(1, Ordering::Relaxed);
                return;
            }
            (Some(finished), protected)
        };
        let heap = self.heap.as_ref().expect("mapped heap");
        let eligible = |w: SmallWrite| {
            let from = heap.start + w.at as usize;
            w.scratch_off as usize >= protected && !intersects_sorted(from, from + w.len as usize, &self.cards_own)
        };
        // While FEED is held no new direct writer can enter a stripe.
        // A burst of adjacent draws need only synchronize with its older
        // CPU writers once, even if it contains thousands of snapshots.
        let mut synced = 0..0;
        let mut bytes = 0;
        let replay = |w: SmallWrite| {
            bytes += u64::from(w.len);
            let len = w.len as usize;
            let at = w.at as usize;
            let dst = (self.direct + at) as *mut u8;
            let src = &self.scratch[w.scratch_off as usize..][..len];
            if at < synced.start || at + len > synced.end {
                let pieces = smallvec::smallvec![(heap.start + at, dst, len)];
                drop(direct_order(heap.start, heap.end, &pieces));
                synced = at / DIRECT_STRIPE * DIRECT_STRIPE..(at + len).next_multiple_of(DIRECT_STRIPE);
            }
            // SAFETY: this snapshot was clipped to the mapped heap at
            // capture. Open-cut snapshots require full retirement. Other
            // snapshots must pass the same in-place check as a new write
            // here, including both drains' staged destinations.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, len) };
            // Ordinary recovery checks COPY on each verdict. Publish its
            // stores together so one does not block its own successors.
            // Opt-in recovery uses separate page reservations instead.
            if finished.is_some() {
                self.replayed.hold(at, at + len);
            } else {
                direct::sent(std::iter::once((w.at, u64::from(w.len))), number);
            }
        };
        let recovered = if let Some(done) = finished {
            recover_lines(&mut self.pending_small, &mut self.pending_stripes, |w, held| {
                let from = w.at as usize;
                let to = from + w.len as usize;
                if eligible(w) { direct::conflicts(from, to, done, held) } else { Some(from..to) }
            }, replay)
        } else {
            recover_snapshots(&mut self.pending_small, &mut self.staged, number, eligible, replay)
        };
        if recovered == 0 && finished.is_some_and(|done| done < direct::cut_now()) {
            BUSY_DRAINS.fetch_add(1, Ordering::Relaxed);
        }
        if recovered != 0 {
            if let Some(done) = finished {
                self.replayed.publish_replays(number, done);
            }
            // As in mapped_fill, drain WC stores before releasing FEED.
            std::sync::atomic::fence(Ordering::SeqCst);
            RECOVERED.fetch_add(recovered as u64, Ordering::Relaxed);
            RECOVERED_BYTES.fetch_add(bytes, Ordering::Relaxed);
            if self.pending_small.is_empty() {
                self.scratch.clear();
                self.reset_pending_bounds();
            } else {
                self.recompute_pending_bounds();
            }
        }
    }
}

/// Sends the queued heap bytes ahead of submission `number`. Staging cuts
/// remain alive until that submission finishes on its own queue.
pub(crate) fn send(number: u64, idle: impl FnOnce() -> bool, send: impl FnOnce(&[CopyUp<&ID3D12Resource>])) {
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    // No submission can advance while the caller holds the submission
    // lock. Query the driver without holding FEED or blocking writers.
    let recover = page_recovery();
    let idle = direct::in_use() && parallel_direct() && heap_recover_enabled() && direct::probe(number, idle);
    thread_local! {
        static SPARE: std::cell::RefCell<Vec<Queued>> = const { std::cell::RefCell::new(Vec::new()) };
        static CHUNKS: std::cell::RefCell<Vec<Piece>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mut queued = SPARE.take();
    let mut made = None;
    let (mut guard, held) = loop {
        let mut guard = feed();
        let held = FeedTimer::start();
        guard.recover_direct(number, idle);
        let Err(want) = guard.flush_pending(&mut made) else {
            break (guard, held);
        };
        drop(guard);
        held.finish();
        drop(made.take());
        match want.make() {
            Some(upload) => made = Some(upload),
            None => {
                no_upload_memory();
                // Leave the unflushed writes buffered for the next drain.
                let guard = feed();
                break (guard, FeedTimer::start());
            }
        }
    };
    let mut sc = SUBMIT_COALESCE.lock().unwrap_or_else(|e| e.into_inner());
    QUEUED.store(!guard.pending_small.is_empty(), Ordering::Release);
    std::mem::swap(&mut queued, &mut guard.queued);
    take_queued_pieces(&queued, |q| (q.arena, q.pieces), |arena| guard.staging.taken(arena, number));
    let sharded_direct = guard.direct != 0 && direct::sharded();
    let (writers, small_min, small_max, sort_queued) = if fast_feed() && guard.direct != 0 && !sharded_direct {
        debug_assert!(sc.writes.is_empty());
        (BatchWriters::default(), u64::MAX, 0, false)
    } else {
        take_all(number, &mut queued, &mut sc)
    };
    if guard.direct != 0 && !sharded_direct {
        // A queued copy may be newer than a direct write already decided
        // under FEED. Wait before handing its bytes to the copy queue.
        direct::wait_locked_writes();
        if recover {
            mark_staged(&mut guard.staged, &queued, number);
        }
        direct::sent(queued.iter().map(|q| (q.at, q.len)), number);
        if !guard.unchanged.is_empty() {
            UNCHANGED.fetch_add(guard.unchanged.len() as u64, Ordering::Relaxed);
            direct::sent(guard.unchanged.drain(..), number);
        }
        if recover {
            // An allocation failure can leave a newer scratch write sharing
            // a stripe with a successfully taken prefix. Restore its reservation.
            for w in &guard.pending_small {
                direct::queued(w.at as usize, w.at as usize + w.len as usize);
            }
        }
    }
    let heap_info = (!queued.is_empty() || small_min < small_max || !sc.lost.is_empty()).then(|| {
        let heap = guard.heap.as_ref().expect("queued copies have a fed heap");
        (heap.start, heap.shadow.buffer.clone())
    });
    drop(guard);
    held.finish();
    let Some((heap_start, buffer)) = heap_info else {
        drop(sc);
        drop(made);
        writers_done(writers);
        SPARE.set(queued);
        return;
    };
    let mut chunks = CHUNKS.take();
    let retried = if sharded_direct { sc.lost.clone() } else { Vec::new() };
    if fast_feed() && small_min < small_max {
        let SubmitCoalescer { write_pool, writes, .. } = &mut *sc;
        collect_snapshots(write_pool, writes);
    }
    // Partitioning sorts its own conflict boundaries. Defer ordering the
    // large copies until we know whether to include the overlapping epochs.
    let mut order_len = if sort_queued { queued.len() } else { 0 };
    if !sc.writes.is_empty() || !sc.lost.is_empty() {
        let own_gen = CARDS_OWN_GEN.load(Ordering::Acquire);
        if sc.cards_own_gen != own_gen {
            sc.cards_own = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner()).clone();
            sc.cards_own_gen = own_gen;
        }
        let SubmitCoalescer {
            staging,
            writes,
            overlap_writes,
            scratch_pool,
            blocks,
            block_buf,
            skip_ranges,
            conflict_seqs,
            queued_spans,
            cards_own,
            replay_held,
            lost,
            ..
        } = &mut *sc;
        let mut uploads = SubmitUploads { staging, made: &mut made, chunks: &mut chunks };
        let cards_own_slice: &[(usize, usize)] = cards_own.as_deref().map_or(&[], Vec::as_slice);
        // Unlike the locked feed, shards have no verified snapshot of
        // a gap. A live title read could overwrite a later in-place write.
        let max_gap = if sharded_direct || cards_own_slice.is_empty() { 0 } else { coalesce_gap() };
        let mut bounds = (small_min, small_max);
        if !lost.is_empty() {
            // Behind the shards' own entries of the pool.
            scratch_pool.resize_with(shards().len() + 1, Vec::new);
            let scratch = &mut scratch_pool[shards().len()];
            retake(lost, heap_start, cards_own_slice, shards().len(), scratch, writes, &mut bounds);
        }
        let mut clean_sorted = partition_overlapping_small_writes(
            queued.iter().map(|q| (q.at, q.at.saturating_add(q.len), q.seq)),
            writes,
            bounds.0,
            bounds.1,
            overlap_writes,
            conflict_seqs,
            queued_spans,
        );
        clear_submit_batch(queued_spans);
        if sharded_direct && !writes.is_empty() && !direct::post_cut() {
            // Only the clean partition can replay. The rest must stay in
            // sequence around the large copies, including the first fill.
            writes.sort_unstable_by_key(|w| w.seq);
            clean_sorted = false;
            let (done, protected) = direct::replay_window(PROTECTED_SEQ.load(Ordering::Acquire) as usize);
            replay_held.clear();
            writes.retain_mut(|w| {
                let from = w.at as usize;
                let to = from + usize::from(w.len);
                let busy = if w.seq < protected as u64 || intersects_sorted(heap_start + from, heap_start + to, cards_own_slice) {
                    Some(from..to)
                } else {
                    direct::replay_sharded(from, shard_bytes(scratch_pool, w), replay_held, done, number, writers.generation)
                };
                let kept = busy.as_ref().map_or(0, |r| r.len());
                if kept < to - from {
                    RECOVERED.fetch_add(1, Ordering::Relaxed);
                    RECOVERED_BYTES.fetch_add((to - from - kept) as u64, Ordering::Relaxed);
                }
                let Some(range) = busy else { return false };
                replay_held.hold(range.start, range.end);
                w.scratch_off += (range.start - from) as u32;
                w.at = range.start as u64;
                w.len = kept as u16;
                true
            });
        }
        if !writes.is_empty() {
            let barriers = build_skip_ranges(
                cards_own_slice, heap_start, &queued, overlap_writes, bounds, max_gap, skip_ranges,
            );
            *lost = flush_sharded_batch(
                writes,
                clean_sorted,
                scratch_pool,
                heap_start,
                barriers,
                max_gap,
                number,
                &mut uploads,
                blocks,
                block_buf,
                &mut queued,
            );
        }
        if !overlap_writes.is_empty() {
            // Only the rare small writes that literally overlap a large write
            // are epoch-partitioned around conflicting `q.seq`s with `max_gap = 0`.
            overlap_writes.sort_unstable_by_key(|w| w.seq);
            let mut cursor = 0usize;
            for &boundary in conflict_seqs.iter() {
                let split = cursor + overlap_writes[cursor..].partition_point(|w| w.seq < boundary);
                if split > cursor {
                    lost.extend(flush_sharded_batch(
                        &mut overlap_writes[cursor..split],
                        false,
                        scratch_pool,
                        heap_start,
                        cards_own_slice,
                        0,
                        number,
                        &mut uploads,
                        blocks,
                        block_buf,
                        &mut queued,
                    ));
                }
                cursor = split;
            }
            if cursor < overlap_writes.len() {
                lost.extend(flush_sharded_batch(
                    &mut overlap_writes[cursor..],
                    false,
                    scratch_pool,
                    heap_start,
                    cards_own_slice,
                    0,
                    number,
                    &mut uploads,
                    blocks,
                    block_buf,
                    &mut queued,
                ));
            }
            order_len = queued.len();
        }
        clear_submit_batch(overlap_writes);
        clear_submit_batch(writes);
        for buf in scratch_pool.iter_mut() {
            buf.clear();
            if buf.capacity() > SHARD_SCRATCH_CAP {
                buf.shrink_to(SHARD_SCRATCH_CAP / 2);
            }
        }
        if block_buf.capacity() > CHUNK_BUDGET {
            block_buf.clear();
            block_buf.shrink_to(CHUNK_BUDGET);
        }
        clear_submit_batch(blocks);
        clear_submit_batch(skip_ranges);
        clear_submit_batch(conflict_seqs);
    }
    if sharded_direct {
        direct::finish_sharded(queued.iter().map(|q| (q.at, q.len)), &sc.lost, &retried, number, writers.generation);
    }
    if !sc.lost.is_empty() {
        QUEUED.store(true, Ordering::Release);
    }
    drop(sc);
    drop(made);
    if order_len > 1 {
        queued[..order_len].sort_unstable_by_key(|q| q.seq);
    }
    writers_done(writers);
    if queued.is_empty() {
        CHUNKS.set(chunks);
        SPARE.set(queued);
        return;
    }
    if crate::cardzones::times() {
        lie(&queued, &chunks);
    }
    const STACK_COPIES: usize = 128;
    if queued.len() <= STACK_COPIES {
        const { assert!(!std::mem::needs_drop::<CopyUp<&ID3D12Resource>>()); }
        let mut stack = [const { std::mem::MaybeUninit::<CopyUp<&ID3D12Resource>>::uninit() }; STACK_COPIES];
        for (dst, q) in stack.iter_mut().zip(queued.iter()) {
            dst.write(CopyUp {
                class: CopyClass::Heap,
                to: &buffer,
                from: q.source.buffer(&chunks),
                offset: q.offset,
                at: q.at,
                len: q.len,
            });
        }
        // SAFETY: the first `queued.len()` entries were just initialized, and
        // `CopyUp<&ID3D12Resource>` has no drop glue.
        let copies = unsafe {
            std::slice::from_raw_parts(stack.as_ptr().cast::<CopyUp<&ID3D12Resource>>(), queued.len())
        };
        send(copies);
    } else {
        let copies: Vec<_> = queued
            .iter()
            .map(|q| CopyUp {
                class: CopyClass::Heap,
                to: &buffer,
                from: q.source.buffer(&chunks),
                offset: q.offset,
                at: q.at,
                len: q.len,
            })
            .collect();
        send(&copies);
    }
    // A buffer of its own is kept until this submission has finished (its
    // queue ran behind the copy); an arena's piece by its arena.
    for q in queued.drain(..) {
        if q.arena.is_none() && q.pieces > 0 && let Upload::Direct { buffer, data } = q.source {
            debug_assert_eq!(q.offset, 0);
            if let Some(buffer) = keep::keep(buffer, data as *mut u8, number) {
                crate::host::retire(buffer);
            }
        }
    }
    for chunk in chunks.drain(..) {
        if chunk.arena.is_none() && let Some(buffer) = keep::keep(chunk.buffer, chunk.data, number) {
            crate::host::retire(buffer);
        }
    }
    CHUNKS.set(chunks);
    SPARE.set(queued);
}
