//! The steps a submission owes: copies, holds and what runs after its signal.

use super::*;

/// What made a copy or fill step (`Step::Copy`, `Step::Fill`), for the
/// steps' counts (`crate::safecopy::steps_line`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    /// The title's buffer-region copy (`list.rs`, `copy_buffer_region`).
    CopyRegion,
    /// The title's copy of a whole buffer (`list.rs`, `copy_resource`).
    CopyResource,
    /// A constant buffer view in a descriptor table (`draw.rs`).
    FillTable,
    /// A root constant buffer view not on 256 bytes (`draw.rs`,
    /// `root_view`).
    FillRoot,
    /// A block the list handed out to the title (`draw.rs`,
    /// `upload_view`).
    FillUpload,
    /// A texture copy's source footprint in a buffer (`list.rs`).
    FillFootprint,
}

impl StepFrom {
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 6;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ALL: [StepFrom; Self::N] =
        [Self::CopyRegion, Self::CopyResource, Self::FillTable, Self::FillRoot, Self::FillUpload, Self::FillFootprint];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
        }
    }
}

/// One piece of submission-time work, in recorded order.
pub(super) enum Step {
    /// A copy into title memory (destination, source, bytes, what made
    /// it): the title's buffer copies, which later refreshes must see.
    Copy(usize, usize, usize, StepFrom),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, what made it).
    Fill(usize, usize, usize, StepFrom),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes. With who asked (diagnostics, `crate::askwhy`).
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead ([`late`]) take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize, Ask),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
pub(super) struct Deferred {
    /// Destination, source, bytes.
    pub(super) copies: Vec<Step>,
    /// Sorted union of this recording's Step::GpuWrite ranges. Promoted
    /// bindings can check these without scanning every refresh and fill.
    pub(super) gpu_writes: Vec<(usize, usize)>,
    pub(super) uploads: Vec<ID3D12Resource>,
    /// Upload buffers of the bucket sizes of [`UPLOAD_POOL`]
    /// (`LARP_UPLOAD_POOL`): each with its mapping and bytes, given to the
    /// pool when the list is reset (its last submission has run).
    pub(super) pool_uploads: Vec<(ID3D12Resource, usize, u64)>,
    /// The bytes of `uploads` and `pool_uploads` (counted in [`ALIVE`]
    /// while they are held).
    pub(super) upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    pub(super) kept: Vec<windows::core::IUnknown>,
    /// The buffers and textures among them. The title may have let go of one
    /// since, and then the list's hold is the last.
    pub(super) kept_resources: Vec<ID3D12Resource>,
    /// The objects of both, by interface pointer: each is kept once
    /// however often the list's commands name it.
    pub(super) kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    pub(super) copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    pub(super) held: Vec<Box<dyn std::any::Any + Send>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    pub(super) refreshed: FastSet<(usize, usize, usize)>,
    /// Table constants filled into the list's scratch memory since its last
    /// step that writes title memory (`LARP_CONSTANTS_ONCE`,
    /// [`HostList::table_constants_once`]): `(title address, bytes)` to the
    /// scratch buffer (its interface pointer, held by the list until its
    /// reset) and offset the bytes are filled at.
    pub(super) table_constants: FastMap<(usize, usize), (usize, u64)>,
    /// Textures the list has used ([`HostList::first_use`]).
    pub(super) textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    pub(super) backs: Vec<(ID3D12Resource, usize, crate::resource::ReadbackRows)>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    pub(super) wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, counted once it has run.
    pub(super) texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    pub(super) readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    pub(super) readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    pub(super) budget_zeroed: bool,
    /// The state of [`HostList::card_budget`] in this recording
    /// (`crate::bubbles::STATE_*`): a primed recording leaves it `COMMON`
    /// until a clamp charges it, so its close never transitions from a
    /// state the buffer is not in.
    pub(super) budget_state: u8,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    pub(super) indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    pub(super) open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    pub(super) at_close: crate::fillclose::AtClose,
    /// Diagnostics: the constants the list reads in the heap view, and
    /// their bytes at its submission (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(super) heap_constants: crate::constcheck::Held,
    /// Diagnostics, with the fed heap's check: the ranges of the fed heap
    /// the list's binds read, compared at its submission with what went up
    /// (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(super) fed_reads: crate::heapfeed::Reads,
    /// The list ends at a bottom-of-pipe value write that a queue may wait
    /// for (`crate::list`'s cut at such a write): its submission signals
    /// the host queue's fence right behind it ([`Host::submit`]).
    pub(super) ends_at_write: bool,
    /// What its close found of `copies`' refreshes and shader writes
    /// (`LARP_HOST_OFFLOCK_PREP`), boxed: most lists never make one.
    pub(super) span_prep: Option<Box<SpanPrep>>,
    /// Work run once the list's submission has signalled its queue's
    /// fence, given that fence value ([`HostList::after_signal`]).
    pub(super) after_signal: Vec<AfterSignal>,
}

/// A queue's fence value: work that reached it has completed on the GPU.
/// Adapted from larp-more-better v0.8.1 (Beer, GPL-3.0-or-later).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct QueueFence {
    pub(crate) queue: usize,
    pub(crate) value: u64,
}

impl QueueFence {
    /// Whether `completed` (the queue's completed fence value) reached it;
    /// a lost device (`u64::MAX`) reaches nothing.
    pub(crate) fn reached(self, completed: impl FnOnce(usize) -> u64) -> bool {
        let done = completed(self.queue);
        done != u64::MAX && done >= self.value
    }

    /// Whether the GPU has completed the work behind it.
    pub(crate) fn is_complete(self) -> bool {
        self.reached(capture_completed)
    }
}

/// Work a list's submission runs after its signal.
pub(crate) type AfterSignal = Box<dyn FnOnce(QueueFence) + Send>;

/// The completed fence value of `queue` (0 before the host exists).
pub(crate) fn capture_completed(queue: usize) -> u64 {
    host().map_or(0, |h| unsafe { h.fences[queue].GetCompletedValue() })
}

/// Higher retention cap for the three `Deferred` containers populated by
/// `heap_buffers_pass` (~6,000 copies, which exceeds `KEEP_BYTES` and would
/// otherwise free and reallocate every frame).
pub(super) const BATCH_KEEP_BYTES: usize = 768 << 10;
/// Upper bound on adaptive pre-reservation hints learned by
/// [`HostList::defer_refresh_batch`].
pub(super) const DEFERRED_BATCH_HINT_CAP: usize = 16_384;
pub(super) static DEFERRED_BATCH_COPIES_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) static DEFERRED_BATCH_HELD_HINT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(super) fn reserve_deferred_batch(deferred: &mut Deferred, copies_hint: usize, held_hint: usize) {
    if copies_hint > 0 {
        if deferred.copies.capacity() < copies_hint {
            deferred.copies.reserve(copies_hint.saturating_sub(deferred.copies.len()));
        }
        if deferred.refreshed.capacity() < copies_hint {
            deferred.refreshed.reserve(copies_hint.saturating_sub(deferred.refreshed.len()));
        }
    }
    if held_hint > 0 && deferred.copies_held.capacity() < held_hint {
        deferred.copies_held.reserve(held_hint.saturating_sub(deferred.copies_held.len()));
    }
}

#[inline]
pub(super) fn note_deferred_batch_hints(copies_delta: usize, held_delta: usize) {
    let copies_target = copies_delta.min(DEFERRED_BATCH_HINT_CAP);
    if copies_target > DEFERRED_BATCH_COPIES_HINT.load(Ordering::Relaxed) {
        DEFERRED_BATCH_COPIES_HINT.fetch_max(copies_target, Ordering::Relaxed);
    }
    let held_target = held_delta.min(DEFERRED_BATCH_HINT_CAP);
    if held_target > DEFERRED_BATCH_HELD_HINT.load(Ordering::Relaxed) {
        DEFERRED_BATCH_HELD_HINT.fetch_max(held_target, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn reuse_capped_vec<T>(v: &mut Vec<T>, cap_bytes: usize) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > cap_bytes {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

#[inline]
pub(super) fn reuse_capped_map<K, V, S: Default>(m: &mut std::collections::HashMap<K, V, S>, cap_bytes: usize) {
    if m.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > cap_bytes {
        *m = std::collections::HashMap::default();
    } else {
        m.clear();
    }
}

#[inline]
pub(super) fn reuse_capped_set<K, S: Default>(s: &mut std::collections::HashSet<K, S>, cap_bytes: usize) {
    if s.capacity().saturating_mul(std::mem::size_of::<K>()) > cap_bytes {
        *s = std::collections::HashSet::default();
    } else {
        s.clear();
    }
}

/// Batched handle for deferring multiple buffer refreshes / owned holds under one
/// [`HostList::deferred`] lock acquisition.
pub(crate) struct DeferredRefreshBatch<'a> {
    pub(super) deferred: &'a mut Deferred,
    pub(super) held_lately: &'a HeldLately,
}

impl DeferredRefreshBatch<'_> {
    #[inline]
    pub(crate) fn refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, len: u64, ask: Ask) {
        let len = len.min(shadow.left(address)) as usize;
        let address = address as usize;
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if self.deferred.refreshed.insert(key) {
            self.deferred.copies.push(Step::Refresh(shadow.clone(), address, len, ask));
        }
    }

    #[inline]
    pub(crate) fn hold_plain(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let lately = &self.held_lately[held_lately_set(copy)];
        if lately.contains(copy) {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::COPIES_HELD_AGAIN, 1);
            return;
        }
        let first = match self.deferred.copies_held.entry(copy) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(shadow.clone());
                true
            }
            std::collections::hash_map::Entry::Occupied(_) => false,
        };
        lately.remember(copy);
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        let _ = first;
    }
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    pub(super) fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// As [`Deferred::hold_upload`], for a buffer of a bucket of
    /// [`UPLOAD_POOL`] mapped at `mapped`: given to the pool at the reset.
    pub(super) fn hold_pooled_upload(&mut self, buffer: ID3D12Resource, mapped: usize, cap: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(cap, Ordering::Relaxed);
        self.upload_bytes += cap;
        self.pool_uploads.push((buffer, mapped, cap));
    }
}

/// `LARP_UPLOAD_POOL` (default on, `crate::perf_flags::upload_pool`;
/// adapted from larp-more-better v0.6.3's Loom C60, GPL-3.0-or-later): the
/// lists' upload buffers ([`HostList::upload`]) of 64 KiB to 32 MiB, in
/// power-of-two buckets, are kept when the list is reset (its submissions
/// have run, so the card reads them no more) and taken by the next list
/// that asks for that bucket, instead of one buffer made and released per
/// copy (a run made 42,607 upload buffers, 77.9 GB, in five minutes).
/// At most [`UPLOAD_POOL_PER_BUCKET`] a bucket and [`UPLOAD_POOL_CAP_BYTES`]
/// in all are kept; one left in the pool [`UPLOAD_POOL_IDLE`] is let go.
/// A buffer under 64 KiB takes a bucket of 64 KiB: a committed buffer takes
/// that much of the card's address space anyway.
pub(super) const UPLOAD_POOL_MIN: u64 = 64 << 10;
pub(super) const UPLOAD_POOL_MAX: u64 = 32 << 20;
pub(super) const UPLOAD_POOL_BUCKETS: usize = 10;
pub(super) const UPLOAD_POOL_CAP_BYTES: u64 = 128 << 20;
pub(super) const UPLOAD_POOL_PER_BUCKET: usize = 16;
pub(super) const UPLOAD_POOL_IDLE: std::time::Duration = std::time::Duration::from_secs(10);

const _: () = assert!(UPLOAD_POOL_MIN << (UPLOAD_POOL_BUCKETS - 1) == UPLOAD_POOL_MAX);

/// A buffer in an [`UploadPool`]: its mapping, its bytes, and when it came
/// in.
pub(super) struct PoolEntry<T> {
    pub(super) buffer: T,
    pub(super) mapped: usize,
    pub(super) cap: u64,
    pub(super) returned: std::time::Instant,
}

/// An upload buffer in [`UPLOAD_POOL`].
pub(super) struct PooledBuffer(pub(super) ID3D12Resource);

// SAFETY: D3D12 resources are free-threaded; the mapping kept beside it
// lives as long as the buffer, and only the list that takes it writes it.
unsafe impl Send for PooledBuffer {}

/// Buffers kept by bucket ([`upload_bucket`]), oldest first in each.
pub(super) struct UploadPool<T> {
    pub(super) buckets: [Mutex<Vec<PoolEntry<T>>>; UPLOAD_POOL_BUCKETS],
    /// The bytes of the buffers in the pool.
    pub(super) bytes: AtomicU64,
    /// Since the start: buffers taken from the pool, made for a bucket
    /// (none in the pool), given to it, and let go by it (idle or past its
    /// bounds).
    pub(super) stats: [AtomicU64; 4],
}

impl<T> UploadPool<T> {
    pub(super) const fn new() -> Self {
        Self {
            buckets: [const { Mutex::new(Vec::new()) }; UPLOAD_POOL_BUCKETS],
            bytes: AtomicU64::new(0),
            stats: [const { AtomicU64::new(0) }; 4],
        }
    }

    /// The newest buffer of bucket `index`, if any; buffers left there past
    /// [`UPLOAD_POOL_IDLE`] at `now` are let go on the way (dropped with the
    /// bucket's lock let go).
    pub(super) fn take(&self, index: usize, now: std::time::Instant) -> Option<PoolEntry<T>> {
        let (taken, idle) = {
            let mut bucket = self.buckets[index].lock().unwrap_or_else(|e| e.into_inner());
            let taken = bucket.pop();
            let stale = bucket.partition_point(|e| now.saturating_duration_since(e.returned) > UPLOAD_POOL_IDLE);
            (taken, bucket.drain(..stale).collect::<Vec<_>>())
        };
        let gone: u64 = idle.iter().chain(taken.iter()).map(|e| e.cap).sum();
        self.bytes.fetch_sub(gone, Ordering::Relaxed);
        if !idle.is_empty() {
            self.stats[3].fetch_add(idle.len() as u64, Ordering::Relaxed);
        }
        drop(idle);
        if taken.is_some() {
            self.stats[0].fetch_add(1, Ordering::Relaxed);
        }
        taken
    }

    /// Gives `buffer` (bucket bytes `cap`, mapped at `mapped`) to the pool
    /// unless the pool is full or it is no bucket's: then it comes back, for
    /// the caller to drop.
    pub(super) fn give(&self, buffer: T, mapped: usize, cap: u64, now: std::time::Instant) -> Option<T> {
        let Some((index, bucket_cap)) = upload_bucket(cap) else { return Some(buffer) };
        if bucket_cap != cap || mapped == 0 {
            return Some(buffer);
        }
        let mut bucket = self.buckets[index].lock().unwrap_or_else(|e| e.into_inner());
        // (Buckets given to at once may pass the bound by a buffer each.)
        if bucket.len() >= UPLOAD_POOL_PER_BUCKET || self.bytes.load(Ordering::Relaxed) + cap > UPLOAD_POOL_CAP_BYTES {
            self.stats[3].fetch_add(1, Ordering::Relaxed);
            return Some(buffer);
        }
        self.bytes.fetch_add(cap, Ordering::Relaxed);
        bucket.push(PoolEntry { buffer, mapped, cap, returned: now });
        self.stats[2].fetch_add(1, Ordering::Relaxed);
        None
    }
}

/// The lists' pooled upload buffers (`LARP_UPLOAD_POOL`).
pub(super) static UPLOAD_POOL: UploadPool<PooledBuffer> = UploadPool::new();

/// The bucket of an [`UploadPool`] a buffer of `size` bytes takes, and the
/// bucket's bytes; `None` for 0 bytes or more than 32 MiB.
pub(super) fn upload_bucket(size: u64) -> Option<(usize, u64)> {
    if size == 0 || size > UPLOAD_POOL_MAX {
        return None;
    }
    let cap = size.max(UPLOAD_POOL_MIN).next_power_of_two();
    let index = (cap.trailing_zeros() - UPLOAD_POOL_MIN.trailing_zeros()) as usize;
    (index < UPLOAD_POOL_BUCKETS).then_some((index, cap))
}

/// Gives a list's pooled uploads back at its reset ([`Deferred::clear`]).
pub(super) fn give_pool_uploads(uploads: &mut Vec<(ID3D12Resource, usize, u64)>) {
    if uploads.is_empty() {
        return;
    }
    let now = std::time::Instant::now();
    // Those the pool refuses are released together, after its locks.
    let refused = uploads
        .drain(..)
        .filter_map(|(buffer, mapped, cap)| Some((UPLOAD_POOL.give(PooledBuffer(buffer), mapped, cap, now)?, cap)))
        .collect();
    crate::renderopt::hand_over(refused);
}

/// Whether `object` is held by the interface of a buffer or a texture.
pub(super) fn is_resource<T: Interface>(_: &T) -> bool {
    T::IID == ID3D12Resource::IID
}

/// A buffer or texture on its way to the reaper ([`Deferred::hand_over_resources`]).
pub(super) struct LastHold(#[expect(dead_code, reason = "only dropped")] pub(super) ID3D12Resource);

// SAFETY: D3D12 resources are free-threaded, and it is only dropped.
unsafe impl Send for LastHold {}

impl Deferred {
    /// The buffers and textures nothing but this recording holds any more go
    /// to the reaper, and so do its upload buffers of no bucket: freeing them
    /// here held the thread that reset the list for up to 46 ms.
    pub(super) fn hand_over_resources(&mut self) {
        // (Their bytes are taken off by [`Deferred::clear`].)
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        let last = self.kept_resources.extract_if(.., |r| references(r) == 1);
        let last = self.uploads.drain(..).chain(last).map(|r| {
            // SAFETY: a live resource.
            let desc = unsafe { r.GetDesc() };
            let texels = desc.Width * u64::from(desc.Height) * u64::from(desc.DepthOrArraySize);
            (LastHold(r), if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { desc.Width } else { 4 * texels })
        });
        crate::renderopt::hand_over(last.collect());
    }

    /// The title buffers' copies nothing but this recording holds any more
    /// go to the reaper; its other references to copies are dropped here.
    /// Freeing the card memory of a burst of them on the thread that resets
    /// the list held the frame for 30 to 45 ms.
    pub(super) fn hand_over_copies(&mut self) {
        // A count of 1 is this reference. Two lists letting go at once can
        // both see 2, and the later one then frees the copy itself.
        let mut last = Vec::new();
        let mut let_go = |copy: std::sync::Arc<crate::shadow::Shadow>| {
            if std::sync::Arc::strong_count(&copy) == 1 {
                let bytes = copy.held_bytes();
                last.push((copy, bytes));
            }
        };
        for step in self.copies.drain(..) {
            match step {
                Step::Refresh(copy, ..) | Step::GpuWrite(copy, ..) | Step::Exact(copy, ..) => let_go(copy),
                other => drop(other),
            }
        }
        self.copies_held.drain().for_each(|(_, copy)| let_go(copy));
        crate::renderopt::hand_over(last);
    }

    pub(super) fn note_gpu_write(&mut self, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address >= end {
            return;
        }
        let ranges = &mut self.gpu_writes;
        let first = ranges.partition_point(|&(_, b)| b < address);
        let after = first + ranges[first..].partition_point(|&(a, _)| a <= end);
        if first == after {
            ranges.insert(first, (address, end));
        } else {
            ranges[first] = (address.min(ranges[first].0), end.max(ranges[after - 1].1));
            ranges.drain(first + 1..after);
        }
    }

    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    pub(super) fn clear(&mut self) {
        let Deferred {
            copies,
            gpu_writes,
            uploads,
            pool_uploads,
            upload_bytes,
            kept,
            kept_resources,
            kept_ids,
            copies_held,
            held,
            refreshed,
            table_constants,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            budget_zeroed,
            budget_state,
            indirect_used,
            open_uses,
            at_close,
            #[cfg(feature = "diagnostics")]
            heap_constants,
            #[cfg(feature = "diagnostics")]
            fed_reads,
            ends_at_write,
            span_prep,
            after_signal,
        } = self;
        ALIVE[6].fetch_sub((uploads.len() + pool_uploads.len()) as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
        // (Emptied by `hand_over_copies`, as `uploads` by
        // `hand_over_resources`, where this was called from.)
        reuse_capped_vec(copies, BATCH_KEEP_BYTES);
        gpu_writes.reuse();
        uploads.reuse();
        // Only after the list's last submission has run (`HostList::clear`).
        give_pool_uploads(pool_uploads);
        *upload_bytes = 0;
        kept.reuse();
        kept_resources.reuse();
        kept_ids.reuse();
        reuse_capped_map(copies_held, BATCH_KEEP_BYTES);
        held.reuse();
        reuse_capped_set(refreshed, BATCH_KEEP_BYTES);
        table_constants.reuse();
        textures.reuse();
        writes.reuse();
        backs.reuse();
        wrote.reuse();
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *budget_zeroed = false;
        *budget_state = crate::bubbles::STATE_COMMON;
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
        #[cfg(feature = "diagnostics")]
        heap_constants.reuse();
        #[cfg(feature = "diagnostics")]
        fed_reads.reuse();
        *ends_at_write = false;
        if let Some(prep) = span_prep {
            prep.clear();
        }
        after_signal.clear();
    }
}

/// Reset has exclusive use of the closed list. Empty the pointer cache
/// under the lock, then drop arbitrary holds off-lock before restoring
/// container capacity for the next recording.
pub(super) fn clear_deferred(field: &Mutex<Deferred>, held_lately: &HeldLately) {
    let _zone = larp_tracy::zone!("list: what a recording held let go");
    let mut retired = {
        let mut deferred = field.lock().unwrap_or_else(|e| e.into_inner());
        if !deferred.copies_held.is_empty() {
            for set in held_lately {
                for held in &set.0 {
                    held.store(0, Ordering::Relaxed);
                }
            }
        }
        std::mem::take(&mut *deferred)
    };
    retired.hand_over_copies();
    retired.hand_over_resources();
    retired.clear();
    std::mem::swap(&mut *field.lock().unwrap_or_else(|e| e.into_inner()), &mut retired);
}

/// Clear a completed list's vector holds without releasing resources under
/// their field mutex. Empty vectors stay put; capacity returns if still empty.
pub(super) fn clear_mutex_vec<T>(field: &Mutex<Vec<T>>) {
    let mut holds = {
        let mut slot = field.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_empty() {
            return;
        }
        std::mem::take(&mut *slot)
    };
    holds.clear();
    let mut slot = field.lock().unwrap_or_else(|e| e.into_inner());
    if slot.capacity() == 0 {
        *slot = holds;
    }
}

/// Clear a completed list's map holds without releasing resources under
/// their field mutex. Empty maps stay put; capacity returns if still empty.
pub(super) fn clear_mutex_map<K, V, S: Default>(field: &Mutex<std::collections::HashMap<K, V, S>>) {
    let mut holds = {
        let mut slot = field.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_empty() {
            return;
        }
        std::mem::take(&mut *slot)
    };
    holds.clear();
    let mut slot = field.lock().unwrap_or_else(|e| e.into_inner());
    if slot.capacity() == 0 {
        *slot = holds;
    }
}

/// Split sends pass the same guard from group to group. Field drop order
/// releases the submission lock first, including on early returns, before
/// dropping retired shadows or finished scatter upload buffers.
pub(super) struct SubmissionGuard<'a, S = crate::shadow::Shadow> {
    pub(super) marks: std::sync::MutexGuard<'a, [u64; 2]>,
    pub(super) shadows: Vec<std::sync::Arc<S>>,
    pub(super) scatter: IdleScatter,
}

impl<'a, S> SubmissionGuard<'a, S> {
    pub(super) fn lock(submitted: &'a Mutex<[u64; 2]>) -> Self {
        Self {
            marks: submitted.lock().unwrap_or_else(|e| e.into_inner()),
            shadows: Vec::new(),
            scatter: IdleScatter::default(),
        }
    }
}

impl<S> std::ops::Deref for SubmissionGuard<'_, S> {
    type Target = [u64; 2];
    fn deref(&self) -> &Self::Target { &self.marks }
}

impl<S> std::ops::DerefMut for SubmissionGuard<'_, S> {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.marks }
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`].
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub((self.uploads.len() + self.pool_uploads.len()) as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}
