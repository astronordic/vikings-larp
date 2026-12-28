//! Copy batches: which spans go up together and the barriers around them.

use super::*;

impl<R: std::borrow::Borrow<ID3D12Resource>> CopyUp<R> {
    pub(super) fn upload(&self) -> copy_stream::Upload {
        copy_stream::Upload {
            to: self.to.borrow().as_raw() as usize,
            from: self.from.borrow().as_raw() as usize,
            at: self.at,
            offset: self.offset,
            len: self.len,
            class: self.class as usize,
        }
    }
}

/// Share one copy list across preparation phases for disjoint destinations.
/// Each drain resolves its own overlaps. Flush before a later drain of the
/// same class can overwrite earlier bytes.
pub(super) struct CopyBatch<L = Small> {
    pub(super) open: Option<L>,
    pub(super) counts: [u64; 2 * COPY_CLASSES],
    // Only writes since the last global COPY_DEST barrier can require
    // another phase boundary. Counts span the entire native list.
    pub(super) unordered: u8,
    pub(super) needs_tiles_wait: bool,
}

impl<L> CopyBatch<L> {
    pub(super) fn new() -> Self {
        Self { open: None, counts: [0; 2 * COPY_CLASSES], unordered: 0, needs_tiles_wait: false }
    }

    pub(super) fn record_with(
        &mut self,
        n: usize,
        upload: impl Fn(usize) -> copy_stream::Upload,
        behind_tiles: bool,
        open: impl FnOnce() -> L,
        mut emit: impl FnMut(&mut L, usize, u64, u64, u64) -> CopyClass,
    ) {
        let plan = copy_stream::prepare(n, &upload);
        if plan.is_empty() {
            return;
        }
        let list = self.open.get_or_insert_with(open);
        self.needs_tiles_wait |= behind_tiles;
        crate::submitzones::host(|| {
            plan.emit(upload, |index, at, offset, len| {
                let class = emit(list, index, at, offset, len);
                self.unordered |= 1 << class as usize;
                self.counts[2 * class as usize] += 1;
                self.counts[2 * class as usize + 1] += len;
            });
        });
    }

    pub(super) fn pending_bytes(&self) -> u64 {
        self.counts.iter().skip(1).step_by(2).sum()
    }

    pub(super) fn flush_early(&self) -> bool {
        self.pending_bytes() >= 256 * 1024
    }

    pub(super) fn contains(&self, class: CopyClass) -> bool {
        self.unordered & (1 << class as usize) != 0
    }

    pub(super) fn ordered(&mut self) {
        self.unordered = 0;
    }

    pub(super) fn flush_with(&mut self, send: impl FnOnce(L, bool, [u64; 2 * COPY_CLASSES])) {
        if let Some(list) = self.open.take() {
            self.ordered();
            send(list, std::mem::take(&mut self.needs_tiles_wait), std::mem::take(&mut self.counts));
        }
    }
}

impl CopyBatch {
    pub(super) fn record<R: std::borrow::Borrow<ID3D12Resource>>(&mut self, host: &Host, copies: &[CopyUp<R>], behind_tiles: bool) {
        let _zone = larp_tracy::zone!("copy_send");
        self.record_with(
            copies.len(),
            |i| copies[i].upload(),
            behind_tiles,
            || host.copy_list().unwrap_or_else(|| fail(format_args!("no list for the copy queue"))),
            |(_, list), i, at, offset, len| {
                let copy = &copies[i];
                // SAFETY: the caller keeps both buffers until this submission
                // finishes. The list stays open until the phase is flushed.
                unsafe { list.CopyBufferRegion(copy.to.borrow(), at, copy.from.borrow(), offset, len) };
                copy.class
            },
        );
    }

    pub(super) fn publish(&mut self, host: &Host, number: u64) {
        self.flush(host, number);
        host.signal_copies();
    }

    /// Puts what is recorded from here behind what the batch holds: separate
    /// drains may write the same bytes. With `LARP_OPT_COPY_BATCH` (default
    /// on; adapted from larp-more-better v0.6.3, GPL-3.0-or-later) and a
    /// host that takes enhanced barriers on its copy queue
    /// ([`copy_queue_barriers`]), a COPY_DEST to COPY_DEST global barrier in
    /// the open list: one list and one `ExecuteCommandLists` for the
    /// submission's drains instead of one per drain. Else the batch is sent
    /// ([`CopyBatch::flush`]), as before.
    pub(super) fn phase(&mut self, host: &Host, number: u64) {
        if crate::perf_flags::opt_copy_batch()
            && copy_queue_barriers()
            && let Some((_, list)) = &self.open
            && let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>()
        {
            // SAFETY: the batch's open copy list, on its own lease.
            unsafe { list7.Barrier(&[copy_phase_barrier_group(&COPY_PHASE_BARRIER)]) };
            self.ordered();
            COPY_PHASES_JOINED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        self.flush(host, number);
    }

    pub(super) fn flush(&mut self, host: &Host, number: u64) {
        self.flush_with(|(lease, list), behind_tiles, counts| {
            // Include mappings made by both sparse and poolheap in one wait.
            if behind_tiles {
                host.copies_behind_tiles();
            }
            // These copies may write bytes a submission's own call wrote.
            host.copies_behind_uploads();
            // SAFETY: one open copy list on its own lease, retained below.
            let sent = unsafe {
                crate::submitzones::host(|| -> windows::core::Result<()> {
                    list.Close()?;
                    crate::residency::execute_ungated(&host.copy_queue, &[Some((*list).clone())]);
                    Ok(())
                })
            };
            if let Err(e) = sent {
                fail(format_args!("copies could not be sent on the copy queue ({e})"));
            }
            keep_copy(number, (lease, list));
            for (counter, count) in COPY_COUNTS.iter().zip(counts) {
                if count != 0 {
                    counter.fetch_add(count, Ordering::Relaxed);
                }
            }
            COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
            COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
        });
    }
}

/// The barrier between two drains of one copy batch ([`CopyBatch::phase`]):
/// every copy before it has written before any copy after it writes.
pub(super) const COPY_PHASE_BARRIER: D3D12_GLOBAL_BARRIER = D3D12_GLOBAL_BARRIER {
    SyncBefore: D3D12_BARRIER_SYNC_COPY,
    SyncAfter: D3D12_BARRIER_SYNC_COPY,
    AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
    AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
};

pub(super) fn copy_phase_barrier_group(global: &D3D12_GLOBAL_BARRIER) -> D3D12_BARRIER_GROUP {
    D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: global },
    }
}

/// Since the start: drains of a copy batch joined behind a barrier in its
/// open list instead of a list of their own ([`CopyBatch::phase`]).
pub(super) static COPY_PHASES_JOINED: AtomicU64 = AtomicU64::new(0);

/// Whether the copy queue takes enhanced global barriers between drains
/// (`LARP_COPY_ENHANCED_BARRIER`, default on).
pub(super) fn copy_queue_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = copy_barriers_for(std::env::var("LARP_COPY_ENHANCED_BARRIER").ok().as_deref());
        tracing::info!(on, "copy queue: drains of one batch behind a barrier in one list (LARP_COPY_ENHANCED_BARRIER)");
        on
    })
}

pub(super) fn copy_barriers_for(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// One upload's surviving destination bytes, `[from, to)`.
#[derive(Clone, Copy)]
pub(super) struct CopySpan {
    pub(super) copy: usize,
    pub(super) from: u64,
    pub(super) to: u64,
}

/// Find the last upload to each destination byte. The input gives the
/// destination buffer, offset and length in upload order. Sources are
/// immutable staging memory and destinations are separate, non-aliasing
/// buffers. The resulting copies write disjoint ranges in destination order.
pub(super) fn copy_spans(places: impl ExactSizeIterator<Item = (usize, u64, u64)>) -> Vec<CopySpan> {
    // Only the resulting spans escape the planner. Reuse the sort and
    // overlap scratch across the two drains and subsequent submissions.
    thread_local! {
        static STARTS: std::cell::RefCell<Vec<(usize, u64, usize, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        static ACTIVE: std::cell::RefCell<std::collections::BinaryHeap<(usize, u64)>> =
            const { std::cell::RefCell::new(std::collections::BinaryHeap::new()) };
    }
    let mut starts = STARTS.take();
    starts.clear();
    starts.reserve(places.len());
    starts.extend(places.enumerate().filter_map(|(index, (buffer, at, len))| {
        (len != 0).then_some((buffer, at, index, at.checked_add(len).expect("copy range within buffer")))
    }));
    starts.sort_unstable();
    let mut spans: Vec<CopySpan> = Vec::with_capacity(starts.len());
    let mut active = ACTIVE.take();
    for buffer in starts.chunk_by(|a, b| a.0 == b.0) {
        if buffer.windows(2).all(|pair| pair[0].3 <= pair[1].1) {
            spans.extend(buffer.iter().map(|&(_, from, copy, to)| CopySpan { copy, from, to }));
            continue;
        }
        let mut next = buffer.iter().peekable();
        let mut at = buffer[0].1;
        loop {
            while let Some(&&(_, from, index, end)) = next.peek() {
                if from > at {
                    break;
                }
                active.push((index, end));
                next.next();
            }
            while active.peek().is_some_and(|&(_, end)| end <= at) {
                active.pop();
            }
            let chosen = active.peek().copied();
            let boundary = next.peek().map(|s| s.1);
            let Some((copy, end)) = chosen else {
                let Some(from) = boundary else { break };
                at = from;
                continue;
            };
            let to = boundary.map_or(end, |from| from.min(end));
            if let Some(last) = spans.last_mut()
                && last.copy == copy && last.to == at
            {
                last.to = to;
            } else {
                spans.push(CopySpan { copy, from: at, to });
            }
            at = to;
        }
    }
    debug_assert!(active.is_empty());
    // Don't retain unbounded scratch after an unusually large loading burst.
    if starts.capacity() <= 65536 {
        STARTS.set(starts);
    }
    if active.capacity() <= 65536 {
        ACTIVE.set(active);
    }
    spans
}

#[cfg(test)]
pub(super) mod copy_span_tests {
    use super::{CopyBatch, CopyClass, copy_spans, copy_stream};

    #[test]
    fn copy_batch_defers_small_uploads_but_publishes_large_early_dma() {
        for (bytes, expected) in [(256 * 1024 - 1, 1), (256 * 1024, 2)] {
            let mut batch = CopyBatch::new();
            let mut sends = 0;
            for (class, len) in [(CopyClass::Pieces, bytes), (CopyClass::Heap, 8)] {
                batch.record_with(1, |_| copy_stream::Upload {
                    to: class as usize, from: 7, at: 0, offset: 0, len, class: class as usize,
                }, class == CopyClass::Pieces, || (), |_, _, _, _, _| class);
                if class == CopyClass::Pieces {
                    assert_eq!(batch.pending_bytes(), bytes);
                    if batch.flush_early() {
                        batch.flush_with(|_, tiled, _| { assert!(tiled); sends += 1; });
                    }
                }
            }
            batch.flush_with(|_, tiled, _| {
                assert_eq!(tiled, expected == 1);
                sends += 1;
            });
            assert_eq!(sends, expected);
            assert_eq!(batch.pending_bytes(), 0);
        }
    }

    #[test]
    fn one_global_barrier_orders_all_earlier_drains_without_losing_counts() {
        let mut batch = CopyBatch::new();
        let record = |b: &mut CopyBatch<()>, class: CopyClass| {
            b.record_with(1, |_| copy_stream::Upload {
                to: class as usize, from: 8, at: 0, offset: 0, len: 32, class: class as usize,
            }, class == CopyClass::Taken, || (), |_, _, _, _, _| class);
        };
        record(&mut batch, CopyClass::Heap);
        record(&mut batch, CopyClass::Taken);
        assert!(batch.contains(CopyClass::Taken));
        batch.ordered();
        record(&mut batch, CopyClass::Taken);
        assert!(!batch.contains(CopyClass::Heap));
        record(&mut batch, CopyClass::Heap);
        assert!(batch.contains(CopyClass::Heap));
        assert!(batch.contains(CopyClass::Taken));
        batch.flush_with(|_, tiles, counts| {
            assert!(tiles);
            assert_eq!(counts, [2, 64, 0, 0, 2, 64, 0, 0]);
        });
        assert!(!batch.contains(CopyClass::Heap));
        assert!(!batch.contains(CopyClass::Taken));
    }

    #[test]
    fn copy_batch_opens_once_per_nonempty_phase_and_unions_tile_waits() {
        let mut batch = CopyBatch::new();
        let opens = std::cell::Cell::new(0);
        let record = |batch: &mut CopyBatch<Vec<(usize, u64, u64, u64)>>, class: CopyClass, tiled, spans: &[(u64, u64)]| {
            batch.record_with(
                spans.len(),
                |i| copy_stream::Upload {
                    to: class as usize,
                    from: i + 10,
                    at: spans[i].0,
                    offset: 0,
                    len: spans[i].1,
                    class: class as usize,
                },
                tiled,
                || {
                    opens.set(opens.get() + 1);
                    Vec::new()
                },
                |list, i, at, offset, len| {
                    list.push((i, at, offset, len));
                    class
                },
            );
        };
        record(&mut batch, CopyClass::Pieces, true, &[]);
        record(&mut batch, CopyClass::Taken, true, &[(0, 0)]);
        batch.flush_with(|_, _, _| panic!("empty batch"));
        assert_eq!(opens.get(), 0);
        record(&mut batch, CopyClass::Heap, false, &[(0, 12), (4, 4)]);
        assert!(!batch.needs_tiles_wait);
        record(&mut batch, CopyClass::Pieces, true, &[(0, 6)]);
        record(&mut batch, CopyClass::Object, true, &[(0, 5)]);
        record(&mut batch, CopyClass::Taken, false, &[(0, 7)]);
        assert_eq!(opens.get(), 1);
        let mut sends = 0;
        batch.flush_with(|list, wait, counts| {
            assert!(wait);
            assert_eq!(list.len(), 6);
            assert_eq!(&list[..3], &[(0, 0, 0, 4), (1, 4, 0, 4), (0, 8, 8, 4)]);
            assert_eq!(counts, [3, 12, 1, 5, 1, 7, 1, 6]);
            sends += 1;
        });
        batch.flush_with(|_, _, _| panic!("phase already flushed"));
        record(&mut batch, CopyClass::Heap, false, &[(2, 9)]);
        batch.flush_with(|list, wait, counts| {
            assert!(!wait);
            assert_eq!(list, [(0, 2, 0, 9)]);
            assert_eq!(counts, [1, 9, 0, 0, 0, 0, 0, 0]);
            sends += 1;
        });
        assert_eq!((opens.get(), sends), (2, 2));
    }

    #[test]
    fn batches_match_uploads_applied_in_order() {
        // Nested overwrites, a covered upload, a partial overwrite, an
        // adjacent range, a gap and an independent destination.
        let uploads = [(0, 0, 12), (0, 3, 2), (1, 3, 2), (0, 2, 5), (0, 9, 6), (0, 15, 1), (0, 18, 2), (1, 5, 0)];
        let mut expected = [[None; 24]; 2];
        for (index, &(buffer, at, len)) in uploads.iter().enumerate() {
            for offset in 0..len {
                expected[buffer][(at + offset) as usize] = Some((index, offset));
            }
        }
        let mut actual = [[None; 24]; 2];
        for span in copy_spans(uploads.into_iter()) {
            let (buffer, at, len) = uploads[span.copy];
            assert!(at <= span.from && span.from < span.to && span.to <= at + len);
            for pos in span.from..span.to {
                assert!(actual[buffer][pos as usize].replace((span.copy, pos - at)).is_none());
            }
        }
        assert_eq!(actual, expected);
        assert!(copy_spans([(0, 0, 0)].into_iter()).is_empty());
    }
}

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say, and at info
/// beside the card's time by what ran (`LARP_CARD_TIMES`): which class still
/// goes to the copy queue is what its waits are read against.
pub(crate) fn copy_line(frames: f64) {
    let shown = crate::cardzones::times();
    macro_rules! say {
        ($($line:tt)*) => {
            if shown { tracing::info!($($line)*) } else { tracing::debug!($($line)*) }
        };
    }
    if let Some(line) = upload_prelude::line(frames) {
        say!("{line}");
    }
    let c: [u64; 2 * COPY_CLASSES + 2] = std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let joined = COPY_PHASES_JOINED.swap(0, Ordering::Relaxed);
    if c.iter().all(|&v| v == 0) && waits == [0; 4] && joined == 0 {
        return;
    }
    static SAID: OnceLock<bool> = OnceLock::new();
    if *SAID.get_or_init(|| std::env::var_os("LARP_FRAME_REPORTS").is_some_and(|v| v == "1")) {
        let [behind, told, watched, us] = waits.map(|v| v as f64 / frames);
        tracing::info!("copies ahead|{behind:.2}|{told:.2}|{watched:.2}|{us:.1}");
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w] = [CopyClass::Heap, CopyClass::Object, CopyClass::Taken, CopyClass::Pieces].map(class);
    say!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}); {:.1} lists, {:.1} fence \
         signals, {:.1} drains joined behind a barrier (LARP_OPT_COPY_BATCH); host submissions put behind it \
         {:.1}, of them {:.1} it had not reached and {:.1} that watched the copies land ({:.0} us)",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(joined),
        n(waits[0]),
        n(waits[1]),
        n(waits[2]),
        n(waits[3]),
    );
}
