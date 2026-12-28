//! Writers in flight, and waiting for them.

use super::*;

#[inline]
pub(super) fn publish_queued() {
    if !QUEUED.load(Ordering::Relaxed) {
        QUEUED.store(true, Ordering::Release);
    }
}

/// Every shard's large-write queue and small-write scratch, taken for submission
/// `number` with all shards held briefly and released immediately. Returns
/// the old generation's writers, the small-write envelope, and whether
/// multiple queues need ordering after releasing the feed lock.
pub(super) fn take_all(number: u64, feed_queued: &mut Vec<Queued>, sc: &mut SubmitCoalescer) -> (BatchWriters, u64, u64, bool) {
    let fast = fast_feed();
    let shards = shards();
    let mut writers = BatchWriters::default();
    if fast && sc.write_pool.len() < shards.len() {
        sc.write_pool.resize_with(shards.len(), Vec::new);
    }
    if sc.scratch_pool.len() < shards.len() {
        sc.scratch_pool.resize_with(shards.len(), Vec::new);
    }
    sc.writes.clear();
    let mut small_min = u64::MAX;
    let mut small_max = 0u64;
    let mut sources = usize::from(!feed_queued.is_empty());
    {
        let mut held: [Option<std::sync::MutexGuard<'static, Shard>>; MAX_SHARDS] =
            [const { None }; MAX_SHARDS];
        for (slot, shard) in held.iter_mut().zip(shards.iter()) {
            *slot = Some(shard.lock().unwrap_or_else(|e| e.into_inner()));
        }
        writers.generation = next_generation();
        let extra: usize = held[..shards.len()]
            .iter()
            .flatten()
            .map(|s| s.queued.len())
            .sum();
        if extra != 0 {
            feed_queued.reserve(extra);
        }
        for (idx, slot) in held[..shards.len()].iter_mut().enumerate() {
            let Some(guard) = slot.as_mut() else {
                continue;
            };
            let Shard {
                staging,
                queued,
                pending_small,
                scratch,
                pending_min_at,
                pending_max_end,
                ..
            } = &mut **guard;
            if !queued.is_empty() {
                // Every unlocked upload registers under this shard lock
                // and publishes its queue entry before releasing the lock.
                writers.shards |= 1 << idx;
                take_queued_pieces(queued, |x| (x.arena, x.pieces), |arena| staging.taken(arena, number));
                feed_queued.extend(queued.drain(..));
                if queued.capacity() > 4096 {
                    queued.shrink_to(4096);
                }
                sources += 1;
            }
            if !pending_small.is_empty() {
                std::mem::swap(scratch, &mut sc.scratch_pool[idx]);
                scratch.clear();
                if fast {
                    std::mem::swap(pending_small, &mut sc.write_pool[idx]);
                } else {
                    sc.writes.append(pending_small);
                }
                small_min = small_min.min(*pending_min_at);
                small_max = small_max.max(*pending_max_end);
                *pending_min_at = u64::MAX;
                *pending_max_end = 0;
            }
            // Generation already advanced with ALL locks held. A new
            // announcement here belongs to the next submission.
            if fast {
                *slot = None;
            }
        }
    }
    (writers, small_min, small_max, sources > 1)
}

/// The cut owns these vectors. Flatten outside FEED and the shard locks.
/// With one contributing worker the vector is already the whole batch.
pub(super) fn collect_snapshots(pool: &mut [Vec<ShardedSmallWrite>], out: &mut Vec<ShardedSmallWrite>) {
    debug_assert!(out.is_empty());
    let mut active = pool.iter_mut().filter(|v| !v.is_empty());
    let Some(first) = active.next() else { return };
    let Some(second) = active.next() else {
        std::mem::swap(first, out);
        clear_submit_batch(first);
        return;
    };
    out.reserve(first.len() + second.len() + active.map(|v| v.len()).sum::<usize>());
    for writes in pool {
        out.append(writes);
        clear_submit_batch(writes);
    }
}

/// The feed's queue (`into`) with the shards' queues merged in, in [`SEQ`] order.
#[cfg(test)]
pub(super) fn merge_in_seq<T>(into: &mut Vec<T>, queues: impl IntoIterator<Item = Vec<T>>, seq: impl Fn(&T) -> u64) {
    let mut sources = usize::from(!into.is_empty());
    for q in queues {
        if !q.is_empty() {
            sources += 1;
            into.extend(q);
        }
    }
    if sources > 1 {
        into.sort_unstable_by_key(|x| seq(x));
    }
}

/// A range queued under a shard's lock whose bytes are copied with the lock released.
pub(super) struct Pending {
    pub(super) src: usize,
    pub(super) dst: *mut u8,
    pub(super) len: usize,
}

/// Called under the publishing shard's lock, before the submitter can
/// take any of this batch's queue entries.
pub(super) fn register_writer(writing: &[AtomicUsize; 2]) -> &AtomicUsize {
    let writer = &writing[GENERATION.load(Ordering::Relaxed) & 1];
    lend::begin(writer);
    writer.fetch_add(1, Ordering::AcqRel);
    writer
}

pub(super) fn take_pending(pending: &[Pending], writer: &AtomicUsize) {
    for p in pending {
        take(p.src, p.dst, p.len);
    }
    WRITER_WAITERS.finish(writer, crate::fence::wake_address);
}

/// Whether announcements use the 8-shard unlocked-copy path: `LARP_OPT_FEED_UNLOCKED`,
/// on by default; set `=0` to fall back to the single-lock feed coalescer.
pub(super) fn outside_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_OPT_FEED_UNLOCKED")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("the fed graphics heap: bytes taken under the feed's lock (LARP_OPT_FEED_UNLOCKED=0), no shards");
        }
        on
    })
}

/// The queue's generation: moved on by each submission that takes the queue.
pub(super) static GENERATION: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Writers still taking bytes, by the parity of their generation.
pub(super) static WRITING: [std::sync::atomic::AtomicUsize; 2] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

pub(super) fn next_generation() -> usize {
    GENERATION.fetch_add(1, Ordering::Relaxed) & 1
}

/// Only submissions past the bounded spin register here.
pub(super) struct WriterWaiters(pub(super) AtomicUsize);

pub(super) static WRITER_WAITERS: WriterWaiters = WriterWaiters(AtomicUsize::new(0));

impl WriterWaiters {
    pub(super) fn finish(&self, writing: &AtomicUsize, wake: impl FnOnce(*const std::ffi::c_void)) {
        self.finish_all(writing, 1, wake);
    }

    /// `n` writers at once.
    pub(super) fn finish_all(&self, writing: &AtomicUsize, n: usize, wake: impl FnOnce(*const std::ffi::c_void)) {
        // Pair with the registration and recheck below. Either the final writer
        // sees a waiter, or the waiter sees the completed copy before sleeping.
        if writing.fetch_sub(n, Ordering::SeqCst) == n && self.0.load(Ordering::SeqCst) != 0 {
            wake(writing.as_ptr().cast());
        }
        lend::end();
    }

    pub(super) fn wait(&self, writing: &AtomicUsize) {
        self.sleep(writing, lend::on());
    }

    /// Asleep until no writer is left in `writing`. With `lends`, those
    /// still in it run ahead of whatever keeps them off a processor
    /// ([`lend`]).
    pub(super) fn sleep(&self, writing: &AtomicUsize, lends: bool) {
        self.0.fetch_add(1, Ordering::SeqCst);
        let mut lent = lend::Lent::default();
        loop {
            let count = writing.load(Ordering::SeqCst);
            if count == 0 {
                break;
            }
            if lends {
                // Each time: a writer may have counted itself since, to find
                // that the epoch is over.
                lent.lend(writing);
            }
            // SAFETY: Both values are live, aligned and the same width for this
            // call. Keep the old 1 ms backoff if address waits are unavailable.
            unsafe {
                crate::fence::wait_on_address(
                    writing.as_ptr().cast(),
                    std::ptr::from_ref(&count).cast(),
                    size_of::<usize>(),
                    1,
                );
            }
        }
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
pub(super) struct BatchWriters {
    pub(super) generation: usize,
    pub(super) shards: u32,
}

impl BatchWriters {
    /// Once the cut releases the shards no new writer can enter the old
    /// generation. Host submissions serialize cuts, so each acquire of
    /// zero is final. Small writes were copied under the shard mutex.
    pub(super) fn wait(&self, counters: &[ShardWriting], waiters: &WriterWaiters) -> Option<std::time::Instant> {
        let mut mask = self.shards;
        let mut since = None;
        while mask != 0 {
            let index = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let writing = &counters[index].0[self.generation];
            if writing.load(Ordering::Acquire) != 0 {
                for _ in 0..64 {
                    std::hint::spin_loop();
                    if writing.load(Ordering::Acquire) == 0 {
                        break;
                    }
                }
                // Park on this writer instead of repeatedly yielding the
                // high-priority submit thread and polling all eight shards.
                if writing.load(Ordering::Acquire) != 0 {
                    since.get_or_insert_with(std::time::Instant::now);
                    waiters.wait(writing);
                }
            }
        }
        since
    }
}

/// With locks released, publish no copy until every source is complete.
pub(super) fn writers_done(writers: BatchWriters) {
    let since = if fast_feed() {
        writers.wait(&SHARD_WRITING, &WRITER_WAITERS)
    } else {
        wait_all_writers(writers.generation)
    };
    if let Some(since) = since {
        let elapsed = since.elapsed();
        waited(elapsed);
        waited_long(elapsed);
    }
}

pub(super) fn wait_all_writers(generation: usize) -> Option<std::time::Instant> {
    let active_shards = &SHARD_WRITING[..shards_made()];
    let mut spins = 0u32;
    let busy = || {
        WRITING[generation].load(Ordering::Acquire) != 0
            || active_shards.iter().any(|w| w.0[generation].load(Ordering::Acquire) != 0)
    };
    let mut since = None;
    // With a priority to lend, no yields first (`direct::wait_counted`).
    let yields = if lend::on() { 0 } else { 256 };
    while busy() {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
            continue;
        }
        since.get_or_insert_with(std::time::Instant::now);
        if spins < 64 + yields {
            std::thread::yield_now();
        } else {
            // Block so a lower-priority writer can finish (#266). Recheck
            // all active shards once the selected counter drains.
            if let Some(writing) = std::iter::once(&WRITING[generation])
                .chain(active_shards.iter().map(|w| &w.0[generation]))
                .find(|w| w.load(Ordering::Acquire) != 0)
            {
                WRITER_WAITERS.wait(writing);
            }
        }
    }
    since
}

pub(super) const LONG_WAIT: std::time::Duration = std::time::Duration::from_millis(2);

pub(super) fn waited_long(waited: std::time::Duration) {
    if waited < LONG_WAIT {
        return;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            waited_ms = waited.as_secs_f64() * 1e3,
            "the fed graphics heap: a submission waited for title threads still copying (said once; \
             LARP_OPT_FEED_UNLOCKED=0 takes the bytes under the lock instead, with no wait)"
        );
    });
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once). Its writes stay queued for the next submission, or the
/// heap is not fed.
pub(super) fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// Announced ranges `[from, to)` whose bytes did not go up ([`missed`]),
/// until the next flip announces them again ([`again`]).
pub(super) static MISSED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Whether [`MISSED`] was told of a range since the last flip took it.
pub(super) static ANY_MISSED: AtomicBool = AtomicBool::new(false);

/// `LARP_HEAP_MISSED_AGAIN` (on unless `0`, `off`, `false` or `no`): a range
/// whose bytes did not go up is announced again ([`MISSED`]). Read once.
pub(super) fn missed_again() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_HEAP_MISSED_AGAIN"))
}

/// No upload memory could be made for the announced `[from, to)`: its bytes
/// did not go up. The title announces much of the heap once, a material's
/// constants and an object's records when it writes them, so without
/// another try the card would keep the old bytes until the title loads the
/// object again. Counted, and said at 1, 2, 4, 8 ... Called with no lock held.
#[cold]
pub(super) fn missed(from: usize, to: usize) {
    static TIMES: AtomicU64 = AtomicU64::new(0);
    let n = TIMES.fetch_add(1, Ordering::Relaxed) + 1;
    let again = missed_again();
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            at = format_args!("{from:#x}"),
            len = to - from,
            again,
            "the fed graphics heap: no upload memory; an announced range did not go up (said at 1, 2, 4, 8 ...; again: at the next flip)"
        );
    }
    if again {
        MISSED.lock().unwrap_or_else(|e| e.into_inner()).push((from, to));
        ANY_MISSED.store(true, Ordering::Release);
    }
}

/// Announces the ranges of [`MISSED`] again. Title memory is never older
/// than the bytes that were missed, and what the title is still writing
/// there it announces itself when it is done.
pub(super) fn again() {
    if !ANY_MISSED.swap(false, Ordering::AcqRel) {
        return;
    }
    let ranges = std::mem::take(&mut *MISSED.lock().unwrap_or_else(|e| e.into_inner()));
    let left = until_missed(crate::copyback::joined(ranges), |from, to| {
        written(from, to - from, Event::Flip);
        ANY_MISSED.load(Ordering::Acquire)
    });
    if !left.is_empty() {
        MISSED.lock().unwrap_or_else(|e| e.into_inner()).extend(left);
    }
}

/// `announce` over `ranges` until it answers that a range was missed: there
/// is no memory still, and that range is noted. Returns those behind it.
pub(super) fn until_missed(ranges: Vec<(usize, usize)>, mut announce: impl FnMut(usize, usize) -> bool) -> Vec<(usize, usize)> {
    let mut ranges = ranges.into_iter();
    for (from, to) in ranges.by_ref() {
        if announce(from, to) {
            break;
        }
    }
    ranges.collect()
}

/// First fill adapted from ka1qux/clancy-larp 25f21397. The caller owns
/// the only reference until publication. Snapshot without holding FEED,
/// then validate under FEED before publishing. A concurrent announcement
/// either invalidates this snapshot or sees the published heap.
pub(super) fn mapped_fill(shadow: &mut Arc<Shadow>, start: usize, len: usize) -> Option<(u64, known::Known)> {
    let dst = Arc::get_mut(shadow)?.fed_mapping()?;
    #[cfg(feature = "diagnostics")]
    if check_on() {
        return None; // The queued fill also initializes the diagnostic model.
    }
    let version = {
        let feed = feed();
        if feed.heap.is_some() || direct::post_cut() {
            return None;
        }
        feed.before_fill
    };
    let mut known = known::Known::new();
    if parallel_direct() && coalesce_on() {
        // One bounded CPU window, no additional read of title memory.
        // On a fault retry the original *whole* range as take() requires.
        let mut window = vec![0u8; len.min(1 << 20)];
        let mut at = 0;
        while at < len {
            let n = window.len().min(len - at);
            if !crate::safecopy::copy_known((start + at) as *const u8, window.as_mut_ptr(), n) {
                known = known::Known::new();
                take(start, dst, len);
                break;
            }
            known.seed(&window[..n]);
            // SAFETY: this is a private mapping of len bytes, apart from window.
            unsafe { std::ptr::copy_nonoverlapping(window.as_ptr(), dst.add(at), n) };
            at += n;
        }
    } else {
        take(start, dst, len);
    }
    // No submission can reference this private buffer. Drain the WC
    // stores once before publishing it, without entering a shared epoch.
    std::sync::atomic::fence(Ordering::SeqCst);
    Some((version, known))
}
