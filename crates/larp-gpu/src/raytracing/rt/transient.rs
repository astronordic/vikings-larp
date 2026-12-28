//! Buffers a build needs for a moment, kept for the next one.

use super::*;

#[track_caller]
pub(super) fn buffer_in(
    size: u64, state: D3D12_RESOURCE_STATES, what: &'static str, kind: crate::heaps::Kind,
) -> Option<ID3D12Resource> {
    let host = host()?;
    // A piece of a heap of ours (`crate::heaps`): a build writes its
    // structure and uses its scratch as it likes, and the decoded inputs and
    // instance arrays are written before the build reads them.
    if let Some(made) = crate::heaps::buffer(
        &host.device,
        kind,
        crate::hostmem::Pool::RayTracing,
        size.max(256).next_multiple_of(256),
        state,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    ) {
        crate::host::note_buffer(what, &made, size);
        return Some(made);
    }
    committed(size, state, what)
}

#[track_caller]
pub(super) fn committed(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str) -> Option<ID3D12Resource> {
    let host = host()?;
    crate::made::at(what, size);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(256).next_multiple_of(256),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    let _driver = larp_tracy::zone!("driver: a structure's buffer made");
    // SAFETY: plain creation of a buffer.
    let r = unsafe {
        host.device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)
    };
    match r {
        Ok(()) => made.inspect(|b| {
            crate::hostmem::committed(crate::hostmem::Pool::RayTracing, &heap, b);
            crate::host::note_buffer(what, b, size);
        }),
        Err(e) => {
            C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, size, "host ray tracing: no buffer");
            None
        }
    }
}

// ---- pooled transient buffers (`LARP_RT_TRANSIENT_POOL`) ----
//
// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later): the decoded inputs,
// instance arrays and private scratch of a build call were a fresh buffer each
// call. They now come from two small bounded pools and go back to them when the
// list that used them releases its holds (after its last submission ran), so a
// steady frame makes no buffers here at all.

/// A transient UAV buffer from [`take_transient_uav`]. Held by the list that
/// writes it (`HostList::hold`); dropping it returns the buffer to its pool,
/// or releases it when the pool is full or the buffer is not poolable.
pub(super) struct PooledUav {
    pub(super) resource: Option<ID3D12Resource>,
    pub(super) cap: u64,
    /// Inputs a build reads as shader resources (decoded inputs, instance
    /// arrays) and scratch are pooled apart. Either decays to common after
    /// every execution and is promoted again by its next use.
    pub(super) srv: bool,
    pub(super) poolable: bool,
}

// SAFETY: D3D12 resources are free-threaded; a buffer is only handed out
// again after the list holding it is released.
unsafe impl Send for PooledUav {}

impl PooledUav {
    #[inline]
    pub(super) fn resource(&self) -> &ID3D12Resource {
        self.resource.as_ref().expect("a pooled buffer is live until dropped")
    }
}

impl std::ops::Deref for PooledUav {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        self.resource()
    }
}

/// An idle buffer in a transient pool, with its rounded capacity and the
/// frame it went idle in ([`take_stale`]).
pub(super) struct SpareUav<T> {
    pub(super) resource: T,
    pub(super) cap: u64,
    pub(super) since: u64,
}

/// Bound on idle buffers per pool, and on their bytes.
pub(super) const TRANSIENT_SPARES_MAX: usize = 32;
pub(super) const TRANSIENT_SPARES_MAX_BYTES: u64 = 64 << 20;
/// Buffers over this many bytes are never pooled: a rare giant batch should
/// not pin its memory.
pub(super) const TRANSIENT_POOLED_MOST: u64 = 32 << 20;
/// Idle buffers no build took again in this many frames (five seconds at 60)
/// are let go: a streaming burst's buffers do not stay pinned in ray tracing's
/// card memory through the steady frames after it, which reuse theirs every
/// frame and so never age.
pub(super) const TRANSIENT_IDLE_FRAMES: u64 = 300;

/// Idle buffers and their total bytes.
pub(super) type TransientSpares<T> = Mutex<(Vec<SpareUav<T>>, u64)>;
pub(super) static TRANSIENT_SRV_SPARES: TransientSpares<ID3D12Resource> = Mutex::new((Vec::new(), 0));
pub(super) static TRANSIENT_UAV_SPARES: TransientSpares<ID3D12Resource> = Mutex::new((Vec::new(), 0));

pub(super) fn transient_spares(srv: bool) -> &'static TransientSpares<ID3D12Resource> {
    if srv { &TRANSIENT_SRV_SPARES } else { &TRANSIENT_UAV_SPARES }
}

/// The smallest idle buffer of at least `need` bytes, and not over four times
/// that (a small ask does not take a big buffer from a big one), out of `pool`.
pub(super) fn take_spare<T>(pool: &TransientSpares<T>, need: u64) -> Option<SpareUav<T>> {
    let most = need.saturating_mul(4).max(256 << 10);
    let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
    let i = g
        .0
        .iter()
        .enumerate()
        .filter(|(_, s)| (need..=most).contains(&s.cap))
        .min_by_key(|(_, s)| s.cap)
        .map(|(i, _)| i)?;
    let s = g.0.swap_remove(i);
    g.1 = g.1.saturating_sub(s.cap);
    Some(s)
}

/// Puts `spare` back into `pool`, or gives it back to be released (with no
/// lock held) when the pool is at its bound: [`TRANSIENT_SPARES_MAX`] buffers
/// and `limit` bytes ([`transient_limit`]).
pub(super) fn give_spare<T>(pool: &TransientSpares<T>, spare: SpareUav<T>, limit: u64) -> Option<T> {
    let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
    if g.0.len() < TRANSIENT_SPARES_MAX && spare.cap <= limit.saturating_sub(g.1) {
        g.1 += spare.cap;
        g.0.push(spare);
        None
    } else {
        Some(spare.resource)
    }
}

/// The buffers of `pool` idle for over `idle` frames at frame `now`, taken
/// out of it (to be released with no lock held).
pub(super) fn take_stale<T>(pool: &TransientSpares<T>, now: u64, idle: u64) -> Vec<T> {
    let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
    let stale: Vec<SpareUav<T>> = g.0.extract_if(.., |s| now.saturating_sub(s.since) > idle).collect();
    g.1 = g.1.saturating_sub(stale.iter().map(|s| s.cap).sum());
    stale.into_iter().map(|s| s.resource).collect()
}

/// The frame the transient pools were last aged in ([`trim_transients`]).
pub(super) static TRANSIENT_AGED: AtomicU64 = AtomicU64::new(0);

/// The capacity a new pooled buffer is made with for `need` bytes: a power
/// of two of at least 64 KiB, so near sizes share buffers; `None` over what
/// the pools may hold now (`limit`, [`transient_limit`]).
pub(super) fn transient_cap(need: u64, limit: u64) -> Option<u64> {
    (need <= TRANSIENT_POOLED_MOST.min(limit)).then(|| need.next_power_of_two().max(64 << 10))
}

/// The idle bytes each transient pool may keep: none under streaming
/// pressure or once the card's use reaches its target less the streaming
/// reserve, a quarter of the bound on cards under 10 GiB ([`tight_vram`]),
/// else [`TRANSIENT_SPARES_MAX_BYTES`]. A zero budget gives no signal.
/// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
pub(super) fn transient_limit(tight: bool, pressure: u32, figures: Option<crate::cardmem::Figures>) -> u64 {
    let near_target = figures
        .filter(|f| f.budget != 0)
        .is_some_and(|f| f.used.saturating_add(f.reserve()) >= f.target());
    if pressure != 0 || near_target {
        0
    } else if tight {
        TRANSIENT_SPARES_MAX_BYTES / 4
    } else {
        TRANSIENT_SPARES_MAX_BYTES
    }
}

/// [`transient_limit`] as last sampled by [`trim_transients`]: read by a
/// returning buffer ([`PooledUav`]'s drop) with no lock taken.
pub(super) static TRANSIENT_LIMIT: AtomicU64 = AtomicU64::new(TRANSIENT_SPARES_MAX_BYTES);

/// Samples [`transient_limit`] (before any pool lock is taken) and, where it
/// is zero, lets every idle transient buffer go once the GPU is past it;
/// else, once a frame, those idle over [`TRANSIENT_IDLE_FRAMES`].
pub(super) fn trim_transients() -> u64 {
    let limit = transient_limit(tight_vram(), crate::cardmem::pressure_level(), crate::cardmem::figures());
    TRANSIENT_LIMIT.store(limit, Ordering::Relaxed);
    if limit == 0 {
        let (idle, _) = drain_transient_spares();
        retire_release_many(idle);
    } else {
        let now = crate::frame::current();
        if TRANSIENT_AGED.swap(now, Ordering::Relaxed) != now {
            let mut stale = take_stale(&TRANSIENT_SRV_SPARES, now, TRANSIENT_IDLE_FRAMES);
            stale.extend(take_stale(&TRANSIENT_UAV_SPARES, now, TRANSIENT_IDLE_FRAMES));
            if !stale.is_empty() {
                retire_release_many(stale);
            }
        }
    }
    limit
}

impl Drop for PooledUav {
    fn drop(&mut self) {
        let Some(resource) = self.resource.take() else { return };
        let excess = if self.poolable {
            let limit = TRANSIENT_LIMIT.load(Ordering::Relaxed);
            let spare = SpareUav { resource, cap: self.cap, since: crate::frame::current() };
            give_spare(transient_spares(self.srv), spare, limit)
        } else {
            Some(resource)
        };
        if let Some(resource) = excess {
            // The recording has released the buffer. Offer one-shot and
            // excess buffers after unlocking, at D3D12 allocation granularity.
            crate::heaps::release_later(resource, self.cap.next_multiple_of(64 << 10));
        }
    }
}

/// A transient buffer of at least `size` bytes for decoded inputs or instance
/// arrays (`srv`, made in common) or build scratch (made in unordered access). With `LARP_RT_TRANSIENT_POOL` off (or a
/// buffer too large to pool) a fresh buffer, as before.
pub(super) fn take_transient_uav(size: u64, srv: bool, what: &'static str) -> Option<PooledUav> {
    let need = size.max(256).next_multiple_of(256);
    let fresh = |bytes| {
        let resource = buffer(bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, what)?;
        Some(PooledUav { resource: Some(resource), cap: bytes, srv, poolable: false })
    };
    if !crate::perf_flags::rt_transient_pool() {
        return fresh(need);
    }
    // Under pressure the pools are emptied and a buffer is one-shot.
    let limit = trim_transients();
    if let Some(s) = take_spare(transient_spares(srv), need) {
        TRANSIENT_REUSED.fetch_add(1, Ordering::Relaxed);
        return Some(PooledUav { resource: Some(s.resource), cap: s.cap, srv, poolable: true });
    }
    let Some(cap) = transient_cap(need, limit) else { return fresh(need) };
    // Inputs are made in common: buffers decay there after every execution,
    // so every use of a pooled input buffer, the first too, starts from the
    // same state and is promoted by its first write. Scratch stays in
    // unordered access as the build requires (and is promoted after decay).
    let initial = if srv { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
    match buffer(cap, initial, what) {
        Some(resource) => Some(PooledUav { resource: Some(resource), cap, srv, poolable: true }),
        // A rounded allocation may fail where the exact one fits.
        None => fresh(need),
    }
}

/// Transient buffers handed out again from a pool, for the report.
pub(super) static TRANSIENT_REUSED: AtomicU64 = AtomicU64::new(0);

/// Empties both transient pools: (buffers, bytes) let go.
pub(super) fn drain_transient_spares() -> (Vec<ID3D12Resource>, u64) {
    let mut released = Vec::new();
    let mut bytes = 0u64;
    for pool in [&TRANSIENT_SRV_SPARES, &TRANSIENT_UAV_SPARES] {
        let drained = {
            let mut g = pool.lock().unwrap_or_else(|e| e.into_inner());
            bytes = bytes.saturating_add(g.1);
            g.1 = 0;
            std::mem::take(&mut g.0)
        };
        released.extend(drained.into_iter().map(|s| s.resource));
    }
    (released, bytes)
}

/// A build call's private scratch: from the shared scratch ring, or a pooled
/// transient buffer. Held by the list through its last submission.
pub(super) enum ScratchLease {
    Shared(Arc<ID3D12Resource>),
    Pooled(PooledUav),
}

impl std::ops::Deref for ScratchLease {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        match self {
            Self::Shared(r) => r,
            Self::Pooled(p) => p,
        }
    }
}

// ---- counts ----

pub(super) static TIER: AtomicU64 = AtomicU64::new(0);

pub(super) const C_BUILDS: usize = 0;
pub(super) const C_UPDATES: usize = 1;
pub(super) const C_REHYDRATES: usize = 2;
pub(super) const C_COPIES: usize = 3;
pub(super) const C_UPDATE_WITHOUT: usize = 4;
pub(super) const C_TOPS: usize = 5;
pub(super) const C_FREED: usize = 6;
pub(super) const C_FREED_OTHER: usize = 7;
pub(super) const C_COPY_WITHOUT: usize = 8;
pub(super) const C_NO_MEMORY: usize = 9;
pub(super) const C_NO_LIST: usize = 10;
pub(super) const C_IN_PLACE: usize = 11;
pub(super) const C_DECODED: usize = 12;
/// Geometries of vertex format 16 decoded, and their vertices.
pub(super) const C_POSITIONS: usize = 13;
pub(super) const C_POSITION_VERTICES: usize = 14;
/// Decoder dispatches saved by sharing the preceding result in the same call.
#[cfg(feature = "diagnostics")]
pub(super) static DECODES_REUSED: AtomicU64 = AtomicU64::new(0);
/// The title's build, rehydrate and copy calls.
pub(super) const C_CALL_BUILDS: usize = 15;
pub(super) const C_CALL_REHYDRATES: usize = 16;
pub(super) const C_CALL_COPIES: usize = 17;
/// Copies in the compacting mode made as host compactions, and their bytes before
/// and after; such copies made as clones because the source was built without
/// ALLOW_COMPACTION, or because its compacted size was not read back yet; copies of a mode
/// other than clone and compact (made as clones).
pub(super) const C_COMPACTED: usize = 18;
pub(super) const C_COMPACTED_FROM: usize = 19;
pub(super) const C_COMPACTED_TO: usize = 20;
pub(super) const C_COMPACT_UNFLAGGED: usize = 21;
pub(super) const C_COMPACT_UNREAD: usize = 22;
pub(super) const C_COPY_OTHER_MODE: usize = 23;
/// The title's post-build asks for a compacted size, the ones given (copied into
/// its destination), the ones of a structure built without ALLOW_COMPACTION, the ones whose
/// destination has no copy the title reads back (none, the GPU's own memory, a buffer
/// object's upload); asks of another info type.
pub(super) const C_POST_ASKED: usize = 24;
pub(super) const C_POST_GIVEN: usize = 25;
pub(super) const C_POST_UNFLAGGED: usize = 26;
pub(super) const C_POST_NO_COPY: usize = 27;
pub(super) const C_POST_OTHER_TYPE: usize = 28;
/// Compacted-size asks of a structure built with ALLOW_COMPACTION whose call's
/// post-build buffer could not be made.
pub(super) const C_POST_NO_BUFFER: usize = 29;
/// Geometry transforms put in lists' upload memory at the title's call ([`place_transforms`]).
pub(super) const C_TRANSFORMS: usize = 30;
/// The title's prebuilds answered with the host's sizes, of a bottom level and of a top level;
/// answered by the console library (no host ray tracing); given a stream description.
pub(super) const C_PREBUILD_BOTTOM: usize = 31;
pub(super) const C_PREBUILD_TOP: usize = 32;
pub(super) const C_PREBUILD_CONSOLE: usize = 33;
pub(super) const C_PREBUILD_STREAM: usize = 34;
/// Structures ended with the streamed memory their title address lies in ([`released`]), and
/// of them those that lay in no [`Slab`] (made by no rehydrate: none is expected there);
/// rehydrates at an address where a structure stands ([`rehydrated`]); instances of a top-level
/// build naming a structure ended with its memory (diagnostics builds, [`count_instances`]);
/// [`Slab`]s made and released.
pub(super) const C_ENDED_WITH_MEMORY: usize = 35;
pub(super) const C_ENDED_UNLEASED: usize = 36;
pub(super) const C_REHYDRATE_OVER: usize = 37;
#[cfg(feature = "diagnostics")]
pub(super) const C_NAMED_ENDED: usize = 38;
#[cfg(feature = "diagnostics")]
pub(super) static FOREIGN_MISSES: AtomicU64 = AtomicU64::new(0);
pub(super) const C_SLABS_MADE: usize = 39;
pub(super) const C_SLABS_RELEASED: usize = 40;
/// The title's structure memory ([`block`], [`freed`]): blocks made as host buffers,
/// released at the title's free, made by the title's own function (no buffer could be made);
/// builds and copies refused because the host's size is larger than the range the title gave
/// them, and because their address is in no range the title handed out of a block of ours;
/// frees of an address that is neither a range the arena handed out nor a block; buffers kept
/// aside for meeting streamed memory's range.
pub(super) const C_BLOCKS_MADE: usize = 41;
pub(super) const C_BLOCKS_RELEASED: usize = 42;
pub(super) const C_BLOCKS_TITLE: usize = 43;
pub(super) const C_LARGER: usize = 44;
pub(super) const C_UNPLACED: usize = 45;
pub(super) const C_FREED_NEITHER: usize = 46;
pub(super) const C_ASIDE: usize = 47;
/// Builds refused for their scratch ([`title_scratch`]): the description names none, the
/// address is in no memory the card owns, the range is smaller than the host's need, the host
/// address is not on 256 bytes.
pub(super) const C_SCRATCH_NONE: usize = 48;
pub(super) const C_SCRATCH_NOT_OWNED: usize = 49;
pub(super) const C_SCRATCH_SHORT: usize = 50;
pub(super) const C_SCRATCH_UNALIGNED: usize = 51;
/// Updates of a structure whose update before left another compacted size than its full
/// build's ([`Structure::resized`]).
#[cfg(feature = "diagnostics")]
pub(super) const C_UPDATE_RESIZED: usize = 52;
/// Refusals of a build by [`Refusal`], from here; then prebuilds answered 0, by [`Refusal`],
/// from [`C_PREBUILD_ZERO`].
pub(super) const C_REFUSED: usize = 53;
/// Structure buffers made before streamed memory's range was reserved that meet it
/// ([`window_opened`]; a total, not a count since the last report).
pub(super) static MET_AT_OPEN: AtomicU64 = AtomicU64::new(0);
pub(super) const C_PREBUILD_ZERO: usize = C_REFUSED + Refusal::ALL.len();
/// Recordings of builds ([`record_jobs`]) holding a top level: the title's
/// top-level builds a frame are spread over these, each behind its own wait
/// for the title's prior shading ([`prepare_builds`]).
pub(super) const C_TOP_BATCHES: usize = C_PREBUILD_ZERO + Refusal::ALL.len();
/// Ordering barriers between the builds of one recording ([`BuildBatch`]).
pub(super) const C_BUILD_BARRIERS: usize = C_TOP_BATCHES + 1;
/// Prebuilt compaction copies recorded ahead of top-level builds ([`compact_prebuilt`]).
pub(super) const C_PREBUILT_COPIES: usize = C_BUILD_BARRIERS + 1;
pub(super) const C_LATE_ROWS: usize = C_PREBUILT_COPIES + 1;
pub(super) const C_UNRESOLVED_ROWS: usize = C_LATE_ROWS + 1;
pub(super) const C_COMPACT_UNSTABLE: usize = C_UNRESOLVED_ROWS + 1;
/// Builds refused because a title copy from their destination is still pinned
/// ([`CopyAccess::write`]).
pub(super) const C_BUILD_PINNED: usize = C_COMPACT_UNSTABLE + 1;
pub(super) static C: [AtomicU64; C_BUILD_PINNED + 1] = [const { AtomicU64::new(0) }; C_BUILD_PINNED + 1];

/// Per program of the site table (`larp_shader::emit::sites::program`): its structure
/// views bound to a host top level, to the empty one, its dispatches dropped before the host
/// side was ready, and its dispatches bound with its walks.
pub(super) const P_BOUND_HOST: usize = 0;
pub(super) const P_BOUND_EMPTY: usize = 1;
pub(super) const P_DROPPED: usize = 2;
pub(super) const P_WALKS_BOUND: usize = 3;
pub(super) static P: [[AtomicU64; 4]; larp_shader::emit::sites::PROGRAMS] =
    [const { [const { AtomicU64::new(0) }; 4] }; larp_shader::emit::sites::PROGRAMS];
