//! Large copies shared out among worker threads.

use super::*;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
pub(super) const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
pub(super) fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
pub(super) fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// The unit shader writes are looked for and put back in.
pub(super) const PIECE: usize = 64 << 10;

#[cfg(test)]
pub(super) type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`] / [`wide_for_each`]: pending batches in FIFO
/// order, and the condvar that wakes sleeping workers.
pub(super) struct Workers {
    pub(super) batches: Mutex<std::collections::VecDeque<Arc<dyn WideTask>>>,
    pub(super) more: std::sync::Condvar,
}

/// Type-erased batch whose items are claimed by the caller and the worker pool.
pub(super) trait WideTask: Send + Sync {
    /// Drains available chunks, stopping between chunks once `stop_when` is zero.
    fn run(&self, stop_when: Option<&AtomicUsize>) -> usize;
    /// True once all items have been claimed, even if some are still running.
    fn exhausted(&self) -> bool;
}

pub(super) type JobPanic = Box<dyn std::any::Any + Send>;

/// Stores jobs directly, claiming up to four at a time without a per-item lock.
pub(super) struct WideBatch<T, F> {
    pub(super) items: Box<[std::cell::UnsafeCell<Option<T>>]>,
    pub(super) work: F,
    pub(super) next: AtomicUsize,
    pub(super) remaining: AtomicUsize,
    pub(super) done: (Mutex<bool>, std::sync::Condvar),
    pub(super) panic: Mutex<Option<JobPanic>>,
}

// SAFETY: Each atomic claim returns a unique range, so only its owning thread
// accesses those cells. The items are Send and the work closure is Sync.
unsafe impl<T: Send, F: Sync> Sync for WideBatch<T, F> {}

impl<T: Send, F: Fn(T) + Sync> WideBatch<T, F> {
    pub(super) fn new(items: Vec<T>, work: F) -> Self {
        let len = items.len();
        Self {
            items: items.into_iter().map(|item| std::cell::UnsafeCell::new(Some(item))).collect(),
            work,
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(len),
            done: (Mutex::new(false), std::sync::Condvar::new()),
            panic: Mutex::new(None),
        }
    }

    pub(super) fn finish_chunk(&self, len: usize) {
        if self.remaining.fetch_sub(len, Ordering::AcqRel) == len {
            let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
            *done = true;
            self.done.1.notify_all();
        }
    }

    pub(super) fn wait_done(&self) {
        if self.remaining.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut done = self.done.0.lock().unwrap_or_else(|e| e.into_inner());
        let _noted = crate::stall::doing(crate::stall::Doing::WideWait, self.remaining.load(Ordering::Relaxed) as u64);
        while !*done {
            done = self.done.1.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn record_panic(&self, panic: JobPanic) {
        let mut first = self.panic.lock().unwrap_or_else(|e| e.into_inner());
        if first.is_none() {
            *first = Some(panic);
        }
    }
}

impl<T: Send + 'static, F: Fn(T) + Send + Sync + 'static> WideTask for WideBatch<T, F> {
    fn run(&self, stop_when: Option<&AtomicUsize>) -> usize {
        let total = self.items.len();
        let chunk = (total / 16).clamp(1, 4);
        let mut ran = 0;
        while !stop_when.is_some_and(|left| left.load(Ordering::Acquire) == 0) {
            let start = self.next.fetch_add(chunk, Ordering::Relaxed);
            if start >= total {
                break;
            }
            let end = (start + chunk).min(total);
            for slot in &self.items[start..end] {
                // SAFETY: The atomic cursor reserves this chunk for this thread.
                let item = unsafe { (*slot.get()).take() }.expect("unclaimed item");
                let _zone = larp_tracy::zone!("refresh job");
                if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(item))) {
                    self.record_panic(panic);
                }
            }
            let len = end - start;
            self.finish_chunk(len);
            ran += len;
        }
        ran
    }

    fn exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.items.len()
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// This thread's calls of [`wide`] are counted apart ([`wide_behind`]).
    pub(super) static WIDE_BEHIND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The calling thread's calls of [`wide`] are counted apart from the
/// submitting side's ([`WIDE_POOL`]: the thread that lands flights).
pub(crate) fn wide_behind() {
    #[cfg(feature = "diagnostics")]
    WIDE_BEHIND.with(|b| b.set(true));
}

/// Since the last frame-rate line, of [`wide`] calls of more than one job:
/// calls of the submitting side and their wall time (microseconds), the
/// time those callers waited for the kept threads after their own jobs;
/// the same for calls from behind ([`wide_behind`]); jobs of another call
/// run by a caller.
#[cfg(feature = "diagnostics")]
pub(super) static WIDE_POOL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`WIDE_POOL`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_stats() -> [u64; 7] {
    std::array::from_fn(|i| WIDE_POOL[i].swap(0, Ordering::Relaxed))
}

/// Peeks the first non-exhausted batch in `batches`, popping any exhausted head
/// batches in O(1) amortized time.
pub(super) fn peek_batch(
    batches: &mut std::collections::VecDeque<Arc<dyn WideTask>>,
) -> Option<Arc<dyn WideTask>> {
    while batches.front().is_some_and(|b| b.exhausted()) {
        batches.pop_front();
    }
    batches.front().cloned()
}

pub(super) fn wide_worker_count() -> usize {
    static COUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *COUNT.get_or_init(|| (crate::host::effective_frame_threads() / 4).clamp(2, 6))
}

/// Frame threads at most at which the wide workers are left to the OS
/// instead of bound with the frame threads ([`pin_wide_workers`]).
pub(super) const WIDE_PIN_OVER: usize = 16;

/// Whether the wide workers are bound to the frame threads' cores: only on a
/// machine with more than [`WIDE_PIN_OVER`] of them. On fewer (8P+8E, 8C/16T)
/// they would take the cores `subrender` and `Host::submit` run on, so the
/// OS places them anywhere, E-cores too. `LARP_WIDE_PIN` (`1`/`0`, `on`/
/// `off`, ...) says it for the run.
pub(super) fn pin_wide_workers(frame_threads: usize, asked: Option<&str>) -> bool {
    match asked.map(|v| v.trim().to_ascii_lowercase()) {
        Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes") => true,
        Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no") => false,
        _ => frame_threads > WIDE_PIN_OVER,
    }
}

pub(super) fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        batches: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
    });
    STARTED.call_once(|| {
        let n = wide_worker_count();
        let pin = pin_wide_workers(
            crate::host::effective_frame_threads(),
            std::env::var("LARP_WIDE_PIN").ok().as_deref(),
        );
        for i in 0..n {
            let _ = std::thread::Builder::new().name(format!("larp-wide-{i}")).spawn(move || {
                if pin {
                    crate::host::frame_thread();
                }
                let workers = WORKERS.get().expect("made above");
                loop {
                    let batch = {
                        let mut batches = workers.batches.lock().unwrap_or_else(|e| e.into_inner());
                        let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                        loop {
                            if let Some(batch) = peek_batch(&mut batches) {
                                break batch;
                            }
                            batches = workers.more.wait(batches).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    batch.run(None);
                }
            });
        }
    });
    workers
}

/// Runs `work` over each item in `items` on the kept threads and on this one,
/// returning once all items have finished. The caller resumes the first
/// job panic once the batch has completed.
pub(crate) fn wide_for_each<T: Send + 'static, F: Fn(T) + Send + Sync + 'static>(
    items: Vec<T>,
    work: F,
) {
    let price = Work::refreshes(items.len(), 0);
    wide_priced(wide_small::on(), price, items, work);
}

pub(super) fn wide_priced<T: Send + 'static, F: Fn(T) + Send + Sync + 'static>(
    small: bool, price: Work, items: Vec<T>, work: F,
) {
    let _zone = larp_tracy::zone!("refreshes spread over threads");
    let wide_small::Plan::Wake(wake) = wide_small::plan(small, price, items.len(), wide_worker_count()) else {
        // Preserve the chunked pool's finish-all-before-unwind contract.
        let mut first = None;
        for item in items {
            if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(item))) {
                first.get_or_insert(panic);
            }
        }
        if let Some(panic) = first {
            std::panic::resume_unwind(panic);
        }
        return;
    };
    #[cfg(feature = "diagnostics")]
    let behind = WIDE_BEHIND.with(|b| b.get());
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();

    let workers = workers();
    let batch = Arc::new(WideBatch::new(items, work));
    let task: Arc<dyn WideTask> = batch.clone();
    // Take the first FIFO head before waking helpers. Avoid a second trip
    // through the queue mutex just as every woken worker competes for it.
    let mut next = {
        let mut batches = workers.batches.lock().unwrap_or_else(|e| e.into_inner());
        batches.push_back(task.clone());
        peek_batch(&mut batches)
    };
    if !small || wake == wide_worker_count() {
        workers.more.notify_all();
    } else {
        for _ in 0..wake {
            workers.more.notify_one();
        }
    }

    while let Some(head) = next {
        let foreign = !Arc::ptr_eq(&head, &task);
        let _ran = head.run(foreign.then_some(&batch.remaining));
        #[cfg(feature = "diagnostics")]
        if foreign && _ran > 0 {
            WIDE_POOL[6].fetch_add(_ran as u64, Ordering::Relaxed);
        }
        // run(None) has claimed all available chunks of our own batch.
        if !foreign || batch.remaining.load(Ordering::Acquire) == 0 {
            break;
        }
        next = peek_batch(&mut workers.batches.lock().unwrap_or_else(|e| e.into_inner()));
    }

    #[cfg(feature = "diagnostics")]
    let ran = started.elapsed();
    batch.wait_done();
    #[cfg(feature = "diagnostics")]
    {
        let at = if behind { 3 } else { 0 };
        WIDE_POOL[at].fetch_add(1, Ordering::Relaxed);
        WIDE_POOL[at + 1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        WIDE_POOL[at + 2].fetch_add(started.elapsed().saturating_sub(ran).as_micros() as u64, Ordering::Relaxed);
    }
    if let Some(panic) = batch.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
        std::panic::resume_unwind(panic);
    }
}

/// One single-writer slot per job. Pass the Arc in each item, not in the
/// closure: exhausted batches can linger in the FIFO after all items finish.
pub(crate) fn wide_map<T, R, F>(items: Vec<T>, work: F) -> Vec<R>
where
    T: Send + 'static,
    R: Send + Sync + 'static,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    if items.len() < 2 {
        return items.into_iter().map(work).collect();
    }
    let slots = Arc::new(Vec::from_iter((0..items.len()).map(|_| std::sync::OnceLock::new())));
    let jobs: Vec<_> = items.into_iter().enumerate().map(|(i, item)| (i, item, slots.clone())).collect();
    // These are already grouped scans (roughly one MiB each), unlike
    // refresh calls where each item is just one buffer.
    let price = Work::bytes(slots.len(), slots.len().saturating_mul(WIDE_JOB));
    wide_priced(wide_small::on(), price, jobs, move |(i, item, slots)| {
        assert!(slots[i].set(work(item)).is_ok());
    });
    Arc::into_inner(slots).expect("all items finished").into_iter()
        .map(|slot| slot.into_inner().expect("job completed"))
        .collect()
}

/// Runs `jobs` through the same chunked pool as typed batches.
#[cfg(test)]
pub(super) fn wide(jobs: Vec<Job>) {
    wide_with(wide_small::on(), Work::refreshes(jobs.len(), 0), jobs);
}

#[cfg(test)]
pub(super) fn wide_with(small: bool, price: Work, jobs: Vec<Job>) {
    wide_priced(small, price, jobs, |job| job());
}

/// About this many bytes to a piece of work for [`wide`].
pub(super) const WIDE_JOB: usize = 1 << 20;

// Host::submit runs both run_deferred (including copy_on_card) and
// take_snapshots on the same thread under the submission lock. Only the
// detached, disjoint copy jobs are handed to wide workers.
pub(super) type SnapshotJob = (usize, usize, usize);
thread_local! {
    pub(super) static SNAPS: std::cell::RefCell<Vec<SnapshotJob>> = const { std::cell::RefCell::new(Vec::new()) };
}
pub(super) static SNAP_TAKEN: AtomicU64 = AtomicU64::new(0);

/// When a submission's refreshes are done and before its lists go to the
/// card: takes the snapshots [`Shadow::writing`] noted.
pub(crate) fn take_snapshots() {
    use crate::host::Reuse;
    let _zone = larp_tracy::zone!("snapshots of ranges shaders may write");
    let mut snaps = SNAPS.take();
    if snaps.is_empty() {
        SNAPS.set(snaps);
        return;
    }
    RACE[6].fetch_add(snaps.len() as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), 9);
    #[cfg(feature = "diagnostics")]
    SNAP_STATS[8].fetch_add(1, Ordering::Relaxed);
    let bytes = snaps.iter().map(|s| s.2).sum();
    let copy = |(src, dst, len): SnapshotJob| {
        // SAFETY: disjoint host mapping and snapshot ranges. Both stay
        // live until this submission has run and landed.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    };
    if bytes < COPY_FANOUT_MIN {
        snaps.iter().copied().for_each(copy);
    } else {
        let price = Work::bytes(snaps.len(), bytes);
        wide_priced(wide_small::on(), price, copy_groups(&snaps), move |group| {
            group.into_iter().for_each(copy);
        });
    }
    SNAP_TAKEN.store(PREPARED.load(Ordering::Relaxed), Ordering::Release);
    snaps.reuse();
    SNAPS.set(snaps);
}

/// Diagnostics, since the last frame-rate line: refreshes around declared
/// ranges ([`Shadow::update`]) and the gaps they refreshed.
#[cfg(feature = "diagnostics")]
pub(super) static GAPS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`GAPS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn gaps_stats() -> [u64; 2] {
    std::array::from_fn(|i| GAPS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics, since the last frame-rate line, of [`Shadow::writing`]:
/// calls (0), declared ranges they found in the copy (1), microseconds
/// waiting for the lock of `pending` (2), formerly flights (3, now included in 2), of
/// `before` (4), (5 unused); snapshot buffers made (6) and
/// the microseconds that took (7); [`take_snapshots`] calls (8) and their
/// microseconds (9); bytes noted for snapshots (10); flights' counted
/// ranges the calls found (11); calls that found the snapshot's memory
/// without `before`'s lock (12).
#[cfg(feature = "diagnostics")]
pub(super) static SNAP_STATS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// [`SNAP_STATS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn snap_stats() -> [u64; 13] {
    std::array::from_fn(|i| SNAP_STATS[i].swap(0, Ordering::Relaxed))
}

/// Diagnostics: adds the microseconds since its start to [`SNAP_STATS`]'s
/// slot when dropped.
#[cfg(feature = "diagnostics")]
pub(super) struct Timed(pub(super) std::time::Instant, pub(super) usize);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        SNAP_STATS[self.1].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `m` locked; with diagnostics, the time spent waiting for it (only when
/// it was held) counted in [`SNAP_STATS`]'s slot `slot`.
pub(super) fn locked<T>(m: &Mutex<T>, slot: usize) -> std::sync::MutexGuard<'_, T> {
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[slot].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            let _ = slot;
            g
        }
    }
}

/// Bursts under this many bytes stay one group: one thread copies them
/// faster than waking the wide pool would.
pub(super) const COPY_FANOUT_MIN: usize = 512 << 10;

/// Split medium bursts across the same worker count as the wide pool.
pub(super) fn copy_target(total: usize, workers: usize) -> usize {
    if total < COPY_FANOUT_MIN { WIDE_JOB } else { (total / workers).clamp(64 << 10, WIDE_JOB) }
}

pub(super) fn copy_groups(copies: &[SnapshotJob]) -> Vec<Vec<SnapshotJob>> {
    static DYNAMIC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let target = if *DYNAMIC.get_or_init(|| crate::optimization("LARP_SHADOW_DYNAMIC_COPY")) {
        copy_target(copies.iter().map(|c| c.2).sum(), wide_worker_count())
    } else {
        WIDE_JOB
    };
    let mut groups: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    for &(src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (target - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= target {
                groups.push(std::mem::take(&mut group));
                bytes = 0;
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    groups
}
