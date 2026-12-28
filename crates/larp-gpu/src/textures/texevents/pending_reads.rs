//! Reads of title memory for uploads, on worker threads.

use super::*;

/// An upload waiting for a drain.
pub(super) struct Pending {
    pub(super) late: Arc<Late>,
    /// The frame its event came in.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
}

/// A queued upload's bytes. The title leaves the memory a view names as it
/// is from the view's write to the memory's release (on the console the GPU
/// reads it there at every draw), so the bytes need not be read inside the
/// title's call: the texture thread reads and detiles them ([`read_late`]),
/// or the drain that reaches the upload first. A release of the memory
/// marks the upload ([`release`], before the memory goes): a read that ends
/// after the mark is thrown away, and none starts.
pub(super) struct Late {
    pub(super) hosted: Arc<Hosted>,
    pub(super) shape: Arc<Shape>,
    pub(super) address: u64,
    pub(super) read_by: ReadBy,
    pub(super) state: Mutex<Bytes>,
    /// Both readers must finish this event before advancing in queue order.
    pub(super) settled: Condvar,
    /// Only a blocked head registers a wake. The upload queue owns the
    /// event through settlement. Never keep its worker alive through it.
    pub(super) deferred: OnceLock<std::sync::Weak<Shard>>,
    /// The drain that read it had no upload memory for it: a later drain reads
    /// it again ([`Queue::take_uploads`]). The title does not write the view
    /// again for it, so a copy left out would never come.
    pub(super) short: AtomicBool,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Late {}
// SAFETY: as above.
unsafe impl Sync for Late {}

pub(super) enum ReadBy {
    Either,
    /// `ours` can run before the write. Only the drain may read its result.
    DrainOnly,
}

pub(super) enum ReadTurn<'a> {
    Drain,
    Worker,
    Defer(&'a Arc<Shard>),
}

/// A worker owns this charge until publication. Keep it outside the
/// unwinding read so cancellation and panic follow the same refund path.
pub(super) struct UploadCharge {
    pub(super) bytes: u64,
    pub(super) epoch: u64,
}

pub(super) enum Bytes {
    /// Not read yet.
    Waiting,
    /// One reader owns this event.
    Reading,
    /// Released while reading. The reader still owns its turn until it exits.
    Cancelled,
    /// In upload memory (the buffer and the offset in it; none: they could
    /// not be detiled, no copy), with the bytes counted against [`upload_bound`].
    Read(Option<(ID3D12Resource, u64)>, u64),
    /// Their memory was released first: no copy, only the move to the
    /// shader-read state.
    Dropped,
}

impl Bytes {
    pub(super) fn pending(&self) -> bool {
        matches!(self, Self::Waiting | Self::Reading | Self::Cancelled)
    }

    pub(super) fn cancel(&mut self, retired: &mut Vec<ID3D12Resource>) -> Option<u64> {
        let bytes = match self {
            Self::Dropped | Self::Cancelled => return None,
            Self::Read(upload, bytes) => {
                if let Some((buffer, _)) = upload.take() {
                    retired.push(buffer);
                }
                *bytes
            }
            Self::Waiting => 0,
            Self::Reading => {
                *self = Self::Cancelled;
                return Some(0);
            }
        };
        *self = Self::Dropped;
        Some(bytes)
    }
}

// Initialized with the reader pool, never from inside an event lock.
pub(super) static REPORT_READ_WAITS: OnceLock<bool> = OnceLock::new();

impl Late {
    pub(super) fn new(hosted: Arc<Hosted>, shape: Arc<Shape>, address: u64, read_by: ReadBy) -> Arc<Late> {
        Arc::new(Late {
            hosted,
            shape,
            address,
            read_by,
            state: Mutex::new(Bytes::Waiting),
            settled: Condvar::new(),
            deferred: OnceLock::new(),
            short: AtomicBool::new(false),
        })
    }

    /// The same upload once more, for a later drain alone. (An event of its
    /// own: this one's turn among the workers' reads is over.)
    pub(super) fn again(&self) -> Arc<Late> {
        Late::new(self.hosted.clone(), self.shape.clone(), self.address, ReadBy::DrainOnly)
    }

    pub(super) fn state(&self) -> std::sync::MutexGuard<'_, Bytes> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn read_with(&self, by_drain: bool, read: impl FnOnce(&mut Option<UploadCharge>) -> Bytes) {
        self.read_turn(if by_drain { ReadTurn::Drain } else { ReadTurn::Worker }, read);
    }

    // Register under the state lock, before the drain/release can settle
    // this head. A wake queued before the worker records the address is
    // safe: only that same worker can consume it, on its next turn.
    pub(super) fn defer(&self, shard: &Arc<Shard>) {
        self.deferred.get_or_init(|| Arc::downgrade(shard));
    }

    pub(super) fn resume_address(&self) {
        if let Some(shard) = self.deferred.get().and_then(std::sync::Weak::upgrade) {
            shard.resume(self.address);
        }
    }

    // One warning per long drain wait, even on spurious wakes. Reporting
    // takes no event lock. A timeout is never permission to consume bytes:
    // only the reader may leave Reading/Cancelled, including during logging.
    #[cold]
    pub(super) fn wait_for_worker<'a>(
        &'a self,
        state: std::sync::MutexGuard<'a, Bytes>,
        after: std::time::Duration,
        warn: impl FnOnce(bool),
    ) -> std::sync::MutexGuard<'a, Bytes> {
        let busy = |s: &mut Bytes| matches!(s, Bytes::Reading | Bytes::Cancelled);
        let (state, timeout) = self.settled.wait_timeout_while(state, after, busy)
            .unwrap_or_else(|e| e.into_inner());
        if !timeout.timed_out() || !matches!(*state, Bytes::Reading | Bytes::Cancelled) {
            return state;
        }
        let cancelled = matches!(*state, Bytes::Cancelled);
        drop(state);
        warn(cancelled);
        self.settled.wait_while(self.state(), busy).unwrap_or_else(|e| e.into_inner())
    }

    // Both queues follow registry order per address. False leaves just
    // this address to the drain. A blocking reader waits with only the
    // event mutex, never the shard, registry or upload queue.
    pub(super) fn read_turn(&self, turn: ReadTurn<'_>, read: impl FnOnce(&mut Option<UploadCharge>) -> Bytes) -> bool {
        let by_drain = matches!(turn, ReadTurn::Drain);
        {
            let mut state = self.state();
            // A drain-only event holds the worker's place even before its
            // read starts. The drain always reaches it before later uploads.
            let wait_for_drain = !by_drain && matches!(self.read_by, ReadBy::DrainOnly);
            while matches!(*state, Bytes::Reading | Bytes::Cancelled)
                || (wait_for_drain && matches!(*state, Bytes::Waiting))
            {
                if let ReadTurn::Defer(shard) = turn {
                    self.defer(shard);
                    return false;
                }
                state = if by_drain && REPORT_READ_WAITS.get() == Some(&true) {
                    self.wait_for_worker(state, std::time::Duration::from_secs(2), |cancelled| {
                        tracing::warn!(
                            address = format_args!("{:#x}", self.address),
                            level = self.shape.base,
                            cancelled,
                            "texture events: drain still waiting for a texture worker after 2 s"
                        );
                    })
                } else {
                    self.settled.wait(state).unwrap_or_else(|e| e.into_inner())
                };
            }
            if !matches!(*state, Bytes::Waiting) {
                return true;
            }
            *state = Bytes::Reading;
        }

        // Keep Reading visible through all metadata updates. A panic on
        // either path must also release the other reader.
        let mut charge = None;
        let (mut next, panic) = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read(&mut charge))) {
            Ok(next) => (next, None),
            Err(error) => (Bytes::Waiting, Some(error)),
        };
        // take() cannot advance the epoch while this read is pending.
        // Sample before locking state to preserve QUEUE -> state ordering.
        #[cfg(debug_assertions)]
        let publication_epoch = charge.as_ref().map(|_| with_queue(|q| q.bytes_epoch));
        let mut state = self.state();
        if let Some(charge) = charge {
            if let Bytes::Read(_, counted) = &mut next
                && matches!(*state, Bytes::Reading)
            {
                // Transfer to the published event under the same lock as
                // discard(). Release or take now owns the accounted bytes.
                #[cfg(debug_assertions)]
                debug_assert_eq!(publication_epoch, Some(charge.epoch));
                *counted = charge.bytes;
            } else {
                // Reading/Cancelled remains reader-owned until settlement.
                // Never acquire QUEUE under state. Recheck for a concurrent
                // cancellation after the refund, before waking either reader.
                drop(state);
                with_queue(|q| q.refund(charge));
                state = self.state();
            }
        }
        let cancelled = matches!(*state, Bytes::Cancelled);
        let dropped = if cancelled {
            *state = Bytes::Dropped;
            Some(next)
        } else {
            *state = next;
            None
        };
        let done = !state.pending();
        self.settled.notify_all();
        drop(state);
        drop(dropped);
        if by_drain {
            if done {
                self.resume_address();
            }
            if let Some(error) = panic {
                std::panic::resume_unwind(error);
            }
            return done;
        }
        if panic.is_some() {
            tracing::warn!("texture events: reader panicked, leaving unread bytes to the drain");
        }
        if done {
            return true;
        }
        // A worker over the upload bound hands this read back to the drain.
        // A later, smaller upload must not overtake it.
        let mut state = self.state();
        while state.pending() {
            if let ReadTurn::Defer(shard) = turn {
                self.defer(shard);
                return false;
            }
            state = self.settled.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        true
    }

    // Only Waiting -> Dropped unblocks an address here. A cancelled
    // reader still owns its turn. Read was already settled, so neither
    // release nor take may send a second wake for a now different head.
    pub(super) fn discard(&self, retired: &mut Vec<ID3D12Resource>) -> Option<u64> {
        let mut state = self.state();
        let resume = matches!(*state, Bytes::Waiting);
        let freed = state.cancel(retired)?;
        drop(state);
        self.settled.notify_all();
        if resume {
            self.resume_address();
        }
        Some(freed)
    }
}

/// How long the drains ask the host for no new upload memory after it refused
/// them some: it would refuse the next upload too, while the submission waits.
/// What fits the memory there is goes on.
pub(super) const SHORT_MS: u64 = 100;
/// The end of that time ([`arena_tick`]); 0: none was refused yet.
pub(super) static SHORT_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Whether the host refused a drain upload memory less than [`SHORT_MS`] ago.
pub(super) fn short_of_memory() -> bool {
    let until = SHORT_UNTIL.load(Relaxed);
    until != 0 && arena_tick(std::time::Instant::now()) < until
}

/// Reads and detiles `late`'s bytes unless done or of no use any more.
/// `by_drain`: a drain reads what the texture thread has not reached; the
/// texture thread leaves an upload over the upload bound to the drain.
pub(super) fn read_late(late: &Late, by_drain: bool) {
    late.read_with(by_drain, |charge| read_bytes(late, by_drain, charge));
}

pub(super) fn read_bytes(late: &Late, by_drain: bool, charge: &mut Option<UploadCharge>) -> Bytes {
    let _zone = larp_tracy::zone!("texture events: detile");
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // The host texture, if no slot needed it yet: here, on the texture
    // thread, for nearly every one. One the host has no memory for has no
    // copy, and its entry leaves: its views read null.
    if late.hosted.texture(if by_drain { Maker::Drain } else { Maker::Thread }).is_none() {
        if matches!(*late.state(), Bytes::Reading) {
            add(REFUSED, 1);
            let gone = with_registry(|r| {
                let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
                if its {
                    r.unplace(late.address);
                }
                its
            });
            if gone {
                told(late.address);
            }
        }
        return Bytes::Read(None, 0);
    }
    if !matches!(*late.state(), Bytes::Reading) {
        add(READ_RELEASED, 1);
        return Bytes::Dropped;
    }
    let footprints = late.shape.footprints(&late.hosted.desc);
    let bound = upload_bound();
    let may_make = !(by_drain && short_of_memory());
    let memory = footprints.and_then(|f| {
        upload_then_if(
            f.total,
            may_make,
            |q| q.may_upload(late, by_drain, f.total, bound),
            |q, cut| {
                if !by_drain {
                    *charge = Some(q.charge(f.total));
                }
                cut
            },
        )
    });
    let (Some(f), Some((buffer, offset, at))) = (footprints, memory) else {
        // No upload memory: the drain's turn, and after it a later drain's.
        // (Not for one released meanwhile, for which none was asked.)
        if by_drain
            && let Some(f) = footprints
            && matches!(*late.state(), Bytes::Reading)
        {
            late.short.store(true, Relaxed);
            if may_make {
                SHORT_UNTIL.store(arena_tick(std::time::Instant::now()) + SHORT_MS, Relaxed);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        bytes = f.total,
                        "texture events: no upload memory for a placed texture; it is copied at a later submission \
                         (said once)"
                    );
                });
            }
        }
        return if by_drain { Bytes::Read(None, 0) } else { Bytes::Waiting };
    };
    let mut hash = None;
    let reader = if by_drain { Reader::Drain } else { Reader::Thread };
    let (detiled, _missing) = with_runs(late.address, late.shape.size, &late.shape.runs, reader, |tiled| {
        if check_on() {
            hash = Some(hash_runs(tiled, &late.shape.runs));
        }
        crate::texture::detile_into(&late.shape.layout, tiled, at, &f.parts)
    });
    if !matches!(*late.state(), Bytes::Reading) {
        // Released while it was read: the bytes may be anything.
        add(READ_RELEASED, 1);
        return Bytes::Dropped;
    }
    #[cfg(feature = "diagnostics")]
    add(if by_drain { DRAIN_READ_US } else { LATE_US }, began.elapsed().as_micros() as u64);
    if !detiled {
        add(NOT_DETILED, 1);
        return Bytes::Read(None, 0);
    }
    add(if by_drain { BYTES_AT_DRAIN } else { BYTES_AT_EVENT }, f.total);
    if by_drain {
        add(DEFERRED, 1);
    }
    let before = late.hosted.read_for_copy(late.address, &late.shape, _missing);
    if filled_on() {
        filled_read(late, before);
    }
    // (Bytes not there are counted in diagnostics builds only.)
    if hash.is_some() || _missing > 0 {
        with_registry(|r| {
            if let Some(e) = r.entries.get_mut(&late.address)
                && Arc::ptr_eq(&e.hosted, &late.hosted)
            {
                if hash.is_some() {
                    e.hash = hash;
                }
                #[cfg(feature = "diagnostics")]
                {
                    let serial = e.serial;
                    not_there(r, (late.address, serial), &late.shape, _missing, by_drain, crate::frame::current());
                }
            }
        });
    }
    Bytes::Read(Some((buffer, offset)), 0)
}

pub(super) type QueuedRead = (Arc<Late>, crate::list::DetileQueued);

pub(super) enum ShardWork {
    Read(QueuedRead),
    Resume(u64),
    #[cfg(test)]
    Stop,
}

// Producers enqueue under the registry lock, in the drain's order.
// The shard lock is a leaf: never inspect an event or read under it.
#[derive(Default)]
pub(super) struct Shard {
    pub(super) waiting: Mutex<VecDeque<ShardWork>>,
    pub(super) ready: Condvar,
}

impl Shard {
    pub(super) fn push(&self, late: Arc<Late>) {
        let queued = (late, crate::list::DetileQueued::new());
        lock(&self.waiting).push_back(ShardWork::Read(queued));
        self.ready.notify_one();
    }

    // External settlement is the only wake for a blocked address. Queue
    // the address itself so neither incoming work nor a wake has to scan
    // other heads. The same mutex protects the predicate and the wait.
    pub(super) fn resume(&self, address: u64) {
        lock(&self.waiting).push_front(ShardWork::Resume(address));
        self.ready.notify_one();
    }

    pub(super) fn next(&self) -> ShardWork {
        let mut waiting = lock(&self.waiting);
        loop {
            if let Some(item) = waiting.pop_front() {
                return item;
            }
            waiting = self.ready.wait(waiting).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub(super) fn pop(&self) -> Arc<Late> {
        let ShardWork::Read((late, _)) = self.next() else {
            unreachable!("a sequential shard never defers an address");
        };
        late
    }

    pub(super) fn run_deferred(self: &Arc<Self>, mut read: impl FnMut(&Late, &mut Option<UploadCharge>) -> Bytes) {
        // A key means the head is still owned by the drain. Only its
        // followers live here and keep their queue-pressure markers until
        // actually dequeued. The upload queue still owns every event.
        let mut blocked = HashMap::<u64, VecDeque<QueuedRead>>::new();
        let mut try_read = |(late, queued): QueuedRead| {
            drop(queued);
            late.read_turn(ReadTurn::Defer(self), |charge| read(&late, charge))
        };
        'work: loop {
            match self.next() {
                ShardWork::Read(item) => {
                    let address = item.0.address;
                    if let Some(followers) = blocked.get_mut(&address) {
                        followers.push_back(item);
                    } else if !try_read(item) {
                        blocked.insert(address, VecDeque::new());
                    }
                }
                ShardWork::Resume(address) => {
                    let Some(followers) = blocked.get_mut(&address) else {
                        debug_assert!(false, "only a blocked head may resume its address");
                        continue;
                    };
                    while let Some(item) = followers.pop_front() {
                        if !try_read(item) {
                            continue 'work;
                        }
                    }
                    blocked.remove(&address);
                }
                #[cfg(test)]
                ShardWork::Stop => return,
            }
        }
    }

    pub(super) fn run(self: &Arc<Self>, defer_blocked: bool) {
        if defer_blocked {
            self.run_deferred(|late, charge| read_bytes(late, false, charge));
        } else {
            loop {
                read_late(&self.pop(), false);
            }
        }
    }
}

/// New Windows threads start at NORMAL. Keep that priority and only apply
/// the optional E-core affinity. A failed placement must not strand work.
pub(crate) fn start_texture_worker(name: &str) {
    if std::panic::catch_unwind(|| {
        larp_tracy::thread_name(name);
        crate::host::background_thread(true);
    }).is_err() {
        tracing::warn!("{name}: background worker setup panicked, continuing");
    }
}

pub(super) fn texture_threads(logical: usize, setting: Option<&str>) -> usize {
    setting
        .and_then(|s| s.trim().parse().ok())
        .filter(|n| (1..=8).contains(n))
        .unwrap_or_else(|| crate::mips::pool_workers(logical))
}

pub(super) fn shard_index(address: u64, count: usize) -> usize {
    ((address >> 12) ^ (address >> 24)) as usize % count
}

/// Route only over successful starts. With no readers the drain still
/// owns every pending upload and reads it inline.
pub(super) fn texture_shards() -> &'static [Arc<Shard>] {
    static POOL: OnceLock<Vec<Arc<Shard>>> = OnceLock::new();
    POOL.get_or_init(|| {
        let logical = crate::host::effective_frame_threads();
        let count = texture_threads(logical, std::env::var("LARP_TEXEVENT_THREADS").ok().as_deref());
        static DEFER: OnceLock<bool> = OnceLock::new();
        let defer_blocked = crate::perf_flags::env_bool_default_off(
            &DEFER,
            "LARP_TEXEVENTS_DEFER_BLOCKED",
            "defer blocked texture addresses independently",
        );
        crate::perf_flags::env_bool_default_off(
            &REPORT_READ_WAITS,
            "LARP_TEXEVENTS_WAIT_LOG",
            "report long texture drain waits",
        );
        let mut shards = Vec::with_capacity(count);
        for i in 0..count {
            let shard = Arc::new(Shard::default());
            let reader = shard.clone();
            let name = format!("larp-textures-{i}");
            let builder = std::thread::Builder::new().name(name.clone());
            let run = move || {
                start_texture_worker(&name);
                reader.run(defer_blocked);
            };
            match builder.spawn(run) {
                Ok(_) => shards.push(shard),
                Err(error) => tracing::warn!(%error, i, "texture events: reader unavailable"),
            }
        }
        shards
    })
}

pub(super) struct Arena {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: *mut u8,
    pub(super) used: u64,
}
