//! Textures made ahead by worker threads.

use super::*;

/// A storage request into `into` ended, `ok` or failed (`larp_hle`
/// dstorage, on the worker, before the status entry after it is written).
/// If that lies in a transient buffer, the bytes it names are landed; the
/// buffer whose every byte has then landed is detiled here and its uploads
/// queued, and the changes this completes are completed here. The request's
/// hold on the buffer's memory goes at the end.
pub fn landed(into: Destination, ok: bool) {
    let Destination::Buffer(hold) = into else { return };
    if hold.len == 0 {
        return;
    }
    // The buffer, once all its bytes have landed, with what its change
    // needs for the detiling (or, a read for the check, the found texture).
    enum Work {
        Change { id: u64, shape: Arc<Shape>, hosted: Arc<Hosted>, new: (u32, u32), cpu: bool, image: Image, origin: (Kind, bool) },
        Check(Box<Check>, Image),
    }
    // Copy the description while locked, then build shifted layouts alongside detiling.
    type Image = Option<([u32; 14], u32)>;
    let mut pending = None;
    let complete = with_mips(|m| {
        // The hold keeps the memory, so no other buffer starts at its
        // address: the entry there, if any, is the hold's buffer. None: every
        // byte of it had landed before, all this request's among them.
        let start = hold.memory.at as usize;
        let (from, len) = (hold.from, hold.len);
        let std::collections::btree_map::Entry::Occupied(mut entry) = m.buffers.entry(start) else {
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of a buffer at {start:#x} landed after all its bytes had")
            });
            return None;
        };
        let b = entry.get_mut();
        let size = b.memory.len;
        if from + len > size {
            // (Not by `destination`, which refuses it: its bytes are not
            // counted.)
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!("a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} runs past it")
            });
            return None;
        }
        // A complete first request leaves the table now. Avoid allocating
        // a coverage tree only to destroy it in the same critical section.
        let (added, twice) = if b.covered == 0 && len == size {
            (len, false)
        } else {
            cover(&mut b.landed, from, from + len)
        };
        b.covered += added;
        b.failed |= !ok;
        if twice {
            let handle = b.handle;
            premise(OUTSIDE, || {
                format!(
                    "a request of {len:#x} bytes at {from:#x} of handle {handle:#x}'s buffer of {size:#x} brings bytes \
                     that had landed (requests that overlap): counted once"
                )
            });
        }
        if b.covered < size {
            return None;
        }
        let mut b = entry.remove();
        BUFFERS.fetch_sub(1, Relaxed);
        let handle = b.handle;
        if b.failed {
            premise(UNLANDED, || format!("a read into handle {handle:#x}'s buffer failed: its levels are not uploaded"));
        }
        // A read for the check alone: compared whether the handle lives or
        // not, with no change to wait for it.
        if let Some(check) = b.check.take() {
            if b.failed {
                return None;
            }
            let image = (check.shifted && check.first > 0).then_some((check.key, check.first));
            return Some((b, Work::Check(check, image)));
        }
        let Ok(r) = record_in(&mut m.slots, handle) else { return None };
        let id = b.change?;
        let cpu = r.range.cpu_read;
        let origin = (r.range.kind, r.range.shifted);
        let pos = r.changes.iter().position(|c| c.id == id)?;
        let c = &r.changes[pos];
        if let (Some(shape), Some(hosted), false) = (c.shape.clone(), c.hosted.clone(), b.failed) {
            let image = (r.range.shifted && c.first > 0).then_some((r.key, c.first));
            let new = read_levels(r, c, &shape, b.offset, b.memory.len);
            return Some((b, Work::Change { id, shape, hosted, new, cpu, image, origin }));
        }
        // (Nothing to detile: the change goes on without it.)
        r.changes[pos].open -= 1;
        pending = advance_ready(&mut m.store, handle, r);
        None
    });
    confirm_allocations(pending);
    let Some((b, work)) = complete else { return };
    let handle = b.handle;
    let shifted_image = |image: Image| image.and_then(|(key, first)| {
        let layout = shifted_layout(&key, first);
        if layout.is_none() {
            premise(PLACE, || {
                format!(
                    "the layout library knows no console layout of handle {handle:#x}'s description shifted to level \
                     {first}: its read is detiled by the full one"
                )
            });
        }
        layout.map(|layout| (layout, first))
    });
    // SAFETY: every byte of it has landed.
    let bytes = unsafe { b.memory.bytes() };
    let (id, d, shape, new, origin) = match work {
        Work::Check(check, image) => {
            let image = shifted_image(image);
            let d = detile(&check.shape, &check.hosted, check.new, b.offset, bytes, false, image.as_ref(), DETILED_BYTES, true, false);
            // (Its upload is not queued: the found texture stays as it is.)
            compare(&check, handle, &d.hashes);
            return;
        }
        Work::Change { id, shape, hosted, new, cpu, image, origin } => {
            let image = shifted_image(image);
            let d = detile(&shape, &hosted, new, b.offset, bytes, cpu, image.as_ref(), DETILED_BYTES, kept_check(), true);
            trace::uploaded(d.upload_bytes);
            if d.upload.is_some() || !d.gpu.is_empty() {
                precreate_or_made_ahead(&hosted);
            }
            (id, d, shape, new, origin)
        }
    };
    if d.misplaced {
        let (offset, size) = (b.offset, b.memory.len);
        premise(PLACE, || {
            format!(
                "a read {offset:#x}+{size:#x} of handle {handle:#x} does not hold whole the levels {}..{} it brings where \
                 the layout puts them (size {:#x}, slice size {:#x}, {} slices, {:?}, thick {}, {} samples): what it \
                 does not hold whole is not uploaded",
                new.0,
                new.1,
                shape.layout().size,
                shape.layout().slice_size,
                shape.layout().slices,
                shape.layout().desc.dimension,
                shape.layout().thick,
                shape.layout().desc.samples,
            )
        });
    }
    // The buffer goes here, its bytes in upload memory: the map's reference
    // to its memory with it, which the memory outlives while a request still
    // holds it.
    drop(b);
    let mut pending = None;
    with_mips(|m| {
        let Ok(r) = record_in(&mut m.slots, handle) else { return };
        // Queued under the handles' lock, before a completion it allows
        // (one take of the queue's lock for the buffer's ops).
        if d.upload.is_some() || !d.gpu.is_empty() {
            // With pacing disabled every drain sends everything. Avoid
            // visibility probes and a parallel vector of required indices.
            let required = pace_budget() != 0 && !optional_upgrade(r.shown.as_ref(), new.0);
            queue(d.upload.into_iter().chain(d.gpu), required);
        }
        for (slice, image) in d.cpu {
            r.cpu_slices.insert(slice, image);
        }
        if r.range.cpu_read && r.cpu_image.is_none() {
            r.cpu_image = cpu_image_of(r, &shape);
        }
        let Some(c) = r.changes.iter_mut().find(|c| c.id == id) else { return };
        record_pieces(c, new, shape.layout().slices, d.done);
        c.hashes.extend(d.hashes.into_iter().map(|(piece, hash)| (piece, (hash, origin.0, origin.1))));
        c.open -= 1;
        pending = advance_ready(&mut m.store, handle, r);
    });
    confirm_allocations(pending);
}

/// Help the drain resolve large bursts without waiting for a single
/// worker to create every texture. The drain visits ops front to back,
/// so the helpers work from the back. Hosted::texture uses a OnceLock.
/// The drain still resolves every reference and owns the command order.
/// Adapted from larpcity/larp#5698, including VODKA's GPU detile ops.
pub(crate) fn prepare_burst(ops: &[Op]) {
    let min_batch = burst_min();
    if ops.len() < min_batch {
        return;
    }
    let mut seen = crate::host::FastSet::default();
    let mut pending = Vec::new();
    let mut note = |h: &Arc<Hosted>| {
        if h.made().is_none() && !h.unmade() && seen.insert(Arc::as_ptr(h) as usize) {
            pending.push(h.clone());
        }
    };
    for op in ops.iter().rev() {
        match op {
            Op::Copy { from, into, .. } => {
                note(into);
                note(from);
            }
            Op::GpuUpload { into, .. } | Op::Upload { into, .. } => note(into),
            Op::Shows { hosted, .. } => note(hosted),
        }
    }
    if pending.len() < min_batch {
        return;
    }

    // One bounded queue per helper. On a small CPU, a full queue or a
    // failed thread start, normal inline resolution covers the remainder.
    static HELPERS: OnceLock<Vec<Ahead<Vec<Arc<Hosted>>>>> = OnceLock::new();
    let helpers = HELPERS.get_or_init(|| {
        let cpus = crate::host::effective_frame_threads();
        (0..burst_workers(cpus))
            .filter_map(|_| Ahead::start("larp-mips-burst", 1, |batch: Vec<Arc<Hosted>>| {
                for h in batch {
                    let _ = h.texture(crate::texevents::Maker::Drain);
                }
            }))
            .collect()
    });
    let share = pending.len().div_ceil(helpers.len() + 1);
    for (helper, chunk) in helpers.iter().zip(pending.chunks(share)) {
        let _ = helper.give(chunk.to_vec());
    }
}

/// Legacy threshold selected by the off switch.
pub(super) const BURST_MIN_BEFORE: usize = 64;
/// Small bursts too (a scope zoom promotes a few distant textures per
/// drain): with fewer than this the drain made each inline on
/// `larp-submit-ahead`. Was 24.
pub(super) const BURST_MIN: usize = 4;
pub(super) const BURST_MIN_SMALL: usize = 8;

/// [`prepare_burst`]'s least batch (`LARP_MIPS_BURST_MIN`: a count, at
/// least 2; `0`/`off`: 64 again, with at most 3 helpers).
pub(super) fn burst_min() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        let asked = std::env::var("LARP_MIPS_BURST_MIN").ok();
        let min = burst_min_of(asked.as_deref(), crate::host::effective_frame_threads());
        tracing::info!(min, "perf: mip handle textures made beside the drain from bursts of (LARP_MIPS_BURST_MIN)");
        min
    })
}

pub(super) fn burst_min_of(asked: Option<&str>, frame_lps: usize) -> usize {
    match asked.map(str::trim) {
        None | Some("") => if frame_lps <= 12 { BURST_MIN_SMALL } else { BURST_MIN },
        Some(v) if v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => BURST_MIN_BEFORE,
        Some(v) => v.parse::<usize>().map_or(if frame_lps <= 12 { BURST_MIN_SMALL } else { BURST_MIN }, |n| n.max(2)),
    }
}

pub(super) fn burst_workers(cpus: usize) -> usize {
    burst_workers_for(cpus, burst_min() != BURST_MIN_BEFORE)
}

/// Leave room for gameplay and the drain on the actual frame CPU set.
pub(super) fn burst_workers_for(cpus: usize, wide: bool) -> usize {
    let most = if cpus <= 16 { 2 } else if wide { 4 } else { 3 };
    (cpus / 2).saturating_sub(1).min(most)
}

#[test]
pub(super) fn burst_workers_leave_capacity_for_gameplay_and_the_drain() {
    for wide in [false, true] {
        assert_eq!(burst_workers_for(1, wide), 0);
        assert_eq!(burst_workers_for(2, wide), 0);
        assert_eq!(burst_workers_for(4, wide), 1);
        assert_eq!(burst_workers_for(6, wide), 2);
        assert_eq!(burst_workers_for(12, wide), 2);
        assert_eq!(burst_workers_for(14, wide), 2);
        assert_eq!(burst_workers_for(16, wide), 2);
    }
    assert_eq!(burst_workers_for(17, false), 3);
    assert_eq!(burst_workers_for(64, false), 3);
    assert_eq!(burst_workers_for(17, true), 4);
    assert_eq!(burst_workers_for(24, true), 4);
    assert_eq!(burst_workers_for(64, true), 4);
}

#[test]
pub(super) fn burst_min_scales_with_frame_parallelism_and_switches_back_to_64() {
    assert_eq!(BURST_MIN, 4);
    assert_eq!(BURST_MIN_SMALL, 8);
    assert_eq!(burst_min_of(Some("24"), 12), 24);
    assert_eq!(burst_min_of(None, 12), BURST_MIN_SMALL);
    assert_eq!(burst_min_of(Some(" "), 12), BURST_MIN_SMALL);
    assert_eq!(burst_min_of(Some("0"), 12), BURST_MIN_BEFORE);
    assert_eq!(burst_min_of(Some("OFF "), 12), BURST_MIN_BEFORE);
    assert_eq!(burst_min_of(Some("16"), 12), 16);
    assert_eq!(burst_min_of(Some("1"), 12), 2);
    assert_eq!(burst_min_of(Some("junk"), 12), BURST_MIN_SMALL);
}

pub(super) enum TextureJob {
    Early(Arc<Hosted>),
    Confirm(Allocation),
    #[cfg(test)]
    Hold(mpsc::Receiver<()>),
}

// The hardware fixture pauses creation before issuing a drop. A single
// blocking job would now leave the other consumers free to confirm it.
#[cfg(test)]
pub(super) static CREATION_HOLD: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);

impl WorkQueue<TextureJob> {
    pub(super) fn give(&self, job: TextureJob) -> Given {
        #[cfg(test)]
        if let TextureJob::Hold(release) = job {
            *CREATION_HOLD.lock().unwrap_or_else(|e| e.into_inner()) = Some(release);
            return Given::Queued;
        }
        self.try_push(job).map_or_else(|(why, _)| why, |_| Given::Queued)
    }
}

pub(super) fn texture_maker() -> Option<&'static WorkQueue<TextureJob>> {
    static MAKER: OnceLock<Option<Workers<TextureJob>>> = OnceLock::new();
    MAKER.get_or_init(|| {
        Workers::start("larp-mips-textures", EARLY_MOST as usize, |job| {
            #[cfg(test)]
            {
                let mut hold = CREATION_HOLD.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(release) = hold.take() {
                    let _ = release.recv_timeout(std::time::Duration::from_secs(5));
                }
            }
            match job {
                #[cfg(test)]
                TextureJob::Hold(_) => unreachable!("hold installed by give"),
                TextureJob::Early(hosted) => make_early(hosted),
                TextureJob::Confirm(job) => {
                    // Check the handle generation, change and Hosted identity
                    // before allocation. resume checks again under the write lock.
                    if with_mips_read(|m| m.is_some_and(|m| record_ref(m, job.handle).is_ok_and(|r| job.reserved(r)))) {
                        confirm_allocations(Some(job));
                    }
                }
            }
        })
    }).as_ref().map(|workers| workers.queue.as_ref())
}

/// Has `hosted`'s host texture made ahead of the drain that records its
/// upload (`Host::mips_send`), on the creation pool.
pub(super) fn made_ahead(hosted: &Arc<Hosted>) {
    if hosted.made().is_some() || hosted.unmade() || !hosted.give_early() {
        return;
    }
    let given = texture_maker().map_or(Given::Stopped, |maker| maker.give(TextureJob::Early(hosted.clone())));
    if given != Given::Queued {
        add(if given == Given::Full { EARLY_FULL } else { EARLY_NO_THREAD }, 1);
        hosted.not_given_early();
    }
}

/// After a detile with an upload: with `LARP_MIPS_PRECREATE=1`, makes
/// `hosted`'s host texture right here on the detiling
/// worker, no locks held, so `Host::mips_send` finds it made even when the
/// creation pool is full or held back ([`EARLY_MOST`]); a texture being
/// made early is waited for, one made early is taken. Off: queued on the
/// creation pool ([`made_ahead`]) as before.
/// Adapted from LMB (larp-more-better) v0.6.3 `crates/larp-gpu/src/mips.rs`
/// (GPL-3.0-or-later).
pub(super) fn precreate_or_made_ahead(hosted: &Arc<Hosted>) {
    if !mips_precreate() {
        made_ahead(hosted);
    } else if hosted.made().is_none() && !hosted.unmade() {
        let _ = hosted.texture(crate::texevents::Maker::Thread);
    }
}

/// `LARP_MIPS_PRECREATE` (read once; default off; explicit `1` enables it): [`precreate_or_made_ahead`].
/// Adapted from LMB (larp-more-better) v0.6.3 (GPL-3.0-or-later).
pub(super) fn mips_precreate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = precreate_of(std::env::var("LARP_MIPS_PRECREATE").ok().as_deref());
        tracing::info!(on, "perf: mip handle textures made on the detiling worker (LARP_MIPS_PRECREATE)");
        on
    })
}

pub(super) fn precreate_of(asked: Option<&str>) -> bool {
    asked.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

#[test]
pub(super) fn mips_precreate_requires_explicit_opt_in() {
    assert!(!precreate_of(None));
    assert!(!precreate_of(Some("")));
    assert!(precreate_of(Some("1")));
    assert!(precreate_of(Some("true")));
    assert!(precreate_of(Some(" on ")));
    assert!(!precreate_of(Some("0")));
    assert!(!precreate_of(Some(" false ")));
    assert!(!precreate_of(Some("OFF")));
    assert!(!precreate_of(Some("no")));
}

pub(super) fn make_early(hosted: Arc<Hosted>) {
    use crate::texevents::MadeEarly;
    if Arc::strong_count(&hosted) <= 1 {
        add(EARLY_UNHELD, 1);
        hosted.early_dealt_with();
        return;
    }
    // Reserve before sampling the undrained count. Otherwise every worker
    // could see the same last free slot. Release only after make_early has
    // published the count, including on refusal or unwind.
    static MAKING: AtomicU64 = AtomicU64::new(0);
    struct Making;
    impl Drop for Making {
        fn drop(&mut self) {
            MAKING.fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
    let making = MAKING.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
    let _making = Making;
    if crate::texevents::early_undrained().0 + making > EARLY_MOST {
        add(EARLY_HELD_BACK, 1);
        hosted.not_given_early();
        return;
    }
    let made = hosted.make_early();
    add(
        match made {
            MadeEarly::Made => EARLY_MADE,
            MadeEarly::NotMade => EARLY_NOT_MADE,
            MadeEarly::Already => EARLY_ALREADY,
        },
        1,
    );
    hosted.early_dealt_with();
}

pub(super) const EARLY_MOST: u64 = 512;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Given {
    Queued,
    Full,
    Stopped,
}

/// Keep the three streaming stages to two workers each on <=16 frame LPS so
/// texture/detile/event pools do not oversubscribe 8 physical cores.
pub(crate) fn pool_workers(logical: usize) -> usize {
    if logical <= 16 { 2 } else if logical < 24 { 3 } else { 4 }
}

pub(super) struct WorkQueue<T> {
    pub(super) capacity: usize,
    pub(super) state: Mutex<QueueState<T>>,
    pub(super) ready: Condvar,
}

pub(super) struct QueueState<T> {
    pub(super) jobs: VecDeque<(T, crate::list::DetileQueued)>,
    pub(super) closed: bool,
}

impl<T> WorkQueue<T> {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            state: Mutex::new(QueueState { jobs: VecDeque::new(), closed: false }),
            ready: Condvar::new(),
        }
    }

    // Producers may hold the handle lock. Never wait for capacity: return
    // the job so mandatory work can run inline after that lock is released.
    pub(super) fn try_push(&self, job: T) -> Result<(), (Given, T)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return Err((Given::Stopped, job));
        }
        if state.jobs.len() >= self.capacity {
            return Err((Given::Full, job));
        }
        state.jobs.push_back((job, crate::list::DetileQueued::new()));
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    pub(super) fn pop(&self) -> Option<T> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = self.ready.wait_while(state, |s| s.jobs.is_empty() && !s.closed)
            .unwrap_or_else(|e| e.into_inner());
        state.jobs.pop_front().map(|(job, _)| job)
    }

    pub(super) fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
        self.ready.notify_all();
    }
}

/// Only producers own this handle. Dropping it lets all consumers finish
/// already accepted work and exit, even when parked on an empty queue.
pub(super) struct Workers<T> {
    pub(super) queue: Arc<WorkQueue<T>>,
}

impl<T> Drop for Workers<T> {
    fn drop(&mut self) {
        self.queue.close();
    }
}

impl<T: Send + 'static> Workers<T> {
    pub(super) fn start(name: &'static str, capacity: usize, work: fn(T)) -> Option<Self> {
        let logical = crate::host::effective_frame_threads();
        let queue = Arc::new(WorkQueue::new(capacity));
        let mut started = false;
        for i in 0..pool_workers(logical) {
            let jobs = queue.clone();
            let label = format!("{name}-{i}");
            let builder = std::thread::Builder::new().name(label.clone());
            let run = move || {
                crate::texevents::start_texture_worker(&label);
                while let Some(job) = jobs.pop() {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(job))).is_err() {
                        add(EARLY_PANICKED, 1);
                        tracing::error!("{label}: work panicked, continuing with next job");
                    }
                }
            };
            match builder.spawn(run) {
                Ok(_) => started = true,
                Err(error) => tracing::warn!(%error, i, "{name}: worker unavailable"),
            }
        }
        started.then_some(Self { queue })
    }
}

#[cfg(test)]
pub(super) mod work_queue_tests {
    use super::*;
    use std::sync::Barrier;
    use std::time::Duration;

    #[test]
    fn pool_sizing_caps_small_and_large_hosts() {
        for n in [1, 4, 8, 10, 12, 14, 16] {
            assert_eq!(pool_workers(n), 2);
        }
        assert_eq!(pool_workers(18), 3);
        assert_eq!(pool_workers(24), 4);
        assert_eq!(pool_workers(64), 4);
    }

    #[test]
    fn full_queue_returns_job_and_shutdown_drains_in_order() {
        let q = WorkQueue::new(2);
        q.try_push(10).unwrap();
        q.try_push(20).unwrap();
        assert_eq!(q.try_push(30), Err((Given::Full, 30)));
        assert_eq!(q.pop(), Some(10));
        q.try_push(30).unwrap();
        q.close();
        assert_eq!(q.try_push(40), Err((Given::Stopped, 40)));
        assert_eq!(q.pop(), Some(20));
        assert_eq!(q.pop(), Some(30));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn dropping_producer_wakes_all_idle_consumers() {
        let workers = Workers { queue: Arc::new(WorkQueue::<usize>::new(1)) };
        let (done, completed) = mpsc::channel();
        let start = Arc::new(Barrier::new(5));
        let mut threads = Vec::new();
        for _ in 0..4 {
            let (q, start, done) = (workers.queue.clone(), start.clone(), done.clone());
            threads.push(std::thread::spawn(move || {
                start.wait();
                done.send(q.pop()).unwrap();
            }));
        }
        start.wait();
        drop(workers);
        for _ in 0..4 {
            assert_eq!(completed.recv_timeout(Duration::from_secs(5)), Ok(None));
        }
        for thread in threads {
            thread.join().unwrap();
        }
    }

    #[test]
    fn workers_can_run_two_jobs_before_either_finishes() {
        type Job = (mpsc::Sender<std::thread::ThreadId>, mpsc::Receiver<()>);
        let workers = Workers::start("test-mips", 2, |(started, release): Job| {
            started.send(std::thread::current().id()).unwrap();
            let _ = release.recv_timeout(Duration::from_secs(5));
        }).unwrap();
        let (started, active) = mpsc::channel();
        let (first, wait_first) = mpsc::channel();
        let (second, wait_second) = mpsc::channel();
        workers.queue.try_push((started.clone(), wait_first)).unwrap();
        workers.queue.try_push((started, wait_second)).unwrap();
        let a = active.recv_timeout(Duration::from_secs(3)).unwrap();
        let b = active.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_ne!(a, b);
        first.send(()).unwrap();
        second.send(()).unwrap();
    }

    #[test]
    fn multiple_producers_and_consumers_deliver_each_job_once() {
        const N: usize = 1024;
        let q = Arc::new(WorkQueue::new(7));
        let mut consumers = Vec::new();
        for _ in 0..3 {
            let q = q.clone();
            consumers.push(std::thread::spawn(move || {
                std::iter::from_fn(|| q.pop()).collect::<Vec<_>>()
            }));
        }
        std::thread::scope(|scope| {
            for producer in 0..4 {
                let q = q.clone();
                scope.spawn(move || {
                    for i in 0..N {
                        let id = producer * N + i;
                        while let Err((why, returned)) = q.try_push(id) {
                            assert_eq!((why, returned), (Given::Full, id));
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });
        q.close();
        let mut got: Vec<_> = consumers.into_iter().flat_map(|h| h.join().unwrap()).collect();
        got.sort_unstable();
        assert_eq!(got, (0..4 * N).collect::<Vec<_>>());
    }
}

pub(super) struct Ahead<T> {
    pub(super) to: mpsc::SyncSender<T>,
    pub(super) name: &'static str,
    pub(super) stop_said: std::sync::atomic::AtomicBool,
}

impl<T: Send + 'static> Ahead<T> {
    pub(super) fn start(name: &'static str, most: usize, work: impl Fn(T) + Send + 'static) -> Option<Ahead<T>> {
        let (to, from) = mpsc::sync_channel::<T>(most);
        let run = move || {
            larp_tracy::thread_name(name);
            let mut panics = 0u64;
            while let Ok(thing) = from.recv() {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(thing))).is_err() {
                    panics += 1;
                    if panics == 1 {
                        tracing::error!("{name}: its work panicked; it goes on with the next (said once; counted)");
                    }
                    add(EARLY_PANICKED, 1);
                }
            }
        };
        match std::thread::Builder::new().name(name.into()).spawn(run) {
            Ok(_) => Some(Ahead { to, name, stop_said: Default::default() }),
            Err(e) => {
                tracing::warn!(error = %e, "{name}: no thread of its own: its work is left undone");
                None
            }
        }
    }

    pub(super) fn give(&self, thing: T) -> Given {
        match self.to.try_send(thing) {
            Ok(()) => Given::Queued,
            Err(mpsc::TrySendError::Full(_)) => Given::Full,
            Err(mpsc::TrySendError::Disconnected(_)) => {
                if !self.stop_said.swap(true, Relaxed) {
                    let name = self.name;
                    tracing::error!("{name}: its thread stopped: its work is left undone from here on (said once)");
                }
                Given::Stopped
            }
        }
    }
}

/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
pub(super) const PLACEMENT: u64 = 512;

/// What a buffer's detiling made.
pub(super) struct Detiled {
    pub(super) upload: Option<Op>,
    pub(super) gpu: Vec<Op>,
    pub(super) upload_bytes: u64,
    /// The upload memory's mapping, from the start of its buffer (the
    /// footprints' offsets are from there): null with no upload.
    pub(super) base: *const u8,
    /// The pieces detiled, (level, slice).
    pub(super) done: Vec<(u32, u32)>,
    /// A level the change brings lies partly in the buffer, or none whole.
    pub(super) misplaced: bool,
    /// Level 0's slices as plain images, for [`cpu_image`].
    pub(super) cpu: Vec<(u32, Vec<u8>)>,
    /// Asked for ([`kept_check`]): a hash of each piece detiled, (level,
    /// slice).
    pub(super) hashes: Vec<((u32, u32), u64)>,
}

/// A hash of a piece detiled into upload memory at `data` (its footprint's
/// offset from there): the bytes of its rows, not the rows' padding.
///
/// # Safety
/// `data` holds the footprint.
pub(super) unsafe fn piece_hash(data: *const u8, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT, rows: u32, row_bytes: u64) -> u64 {
    let mut h = blake3::Hasher::new();
    let (rows, pitch) = (rows as usize, f.Footprint.RowPitch as usize);
    for row in 0..f.Footprint.Depth as usize * rows {
        // SAFETY: the caller's.
        h.update(unsafe { std::slice::from_raw_parts(data.add(f.Offset as usize + row * pitch), row_bytes as usize) });
    }
    let bytes = h.finalize();
    u64::from_le_bytes(bytes.as_bytes()[..8].try_into().expect("eight bytes"))
}

/// The console layout of the description `key` shifted to start at level
/// `first`, as the title shifts it (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC6C6: the width and the height shifted right by `first`, `first`
/// levels fewer).
pub(super) fn shifted_layout(key: &[u32; 14], first: u32) -> Option<larp_formats::texture::Layout> {
    let mut k = *key;
    let width = ((u64::from(k[5]) << 32) | u64::from(k[4])) >> (first & 0x3F);
    k[4] = width as u32;
    k[5] = (width >> 32) as u32;
    k[6] >>= first & 0x1F;
    let levels = ((k[7] >> 16) as u16).wrapping_sub(first as u16);
    k[7] = (k[7] & 0xFFFF) | (u32::from(levels) << 16);
    crate::resource::placed_layout(&k)
}
