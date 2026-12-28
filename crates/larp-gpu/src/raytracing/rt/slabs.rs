//! The memory structures are cut from.

use super::*;

/// The host GPU address of the top level a structure view names, for a translated query
/// (`draw.rs`): the mapped host structure, or our empty one unless an
/// unbuilt dispatch is skipped ([`drop_unbuilt`]). The structure is kept alive with
/// what it holds until `list` is reset. `None` before [`Ready`] is made: the dispatch is
/// dropped. Counted for the program `hash` (as logs name it), whose structure view `view`
/// (its slot: `sites::view_slot` for a program of the table, the `k` a replacement's
/// declaration gives otherwise) this is.
///
/// Beside it, from the same look-up, the address of that top level's instance array
/// ([`SLOT_INSTANCES`]): for the empty top level, or one with no instances, the pool's start
/// (a top level with no instances has no hit, so it is not read).
pub(crate) fn structure(list: &HostList, title: Option<u64>, hash: &str, view: u32) -> Option<(u64, u64)> {
    #[cfg(feature = "diagnostics")]
    if let (Some(t), Some(k)) = (title, u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program)) {
        with(&BOUND_TOPS, |m| m.insert((k, view), t));
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = view;
    let ready = made();
    let Some(ready) = ready else {
        count(hash, P_DROPPED);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                "host ray tracing: a program translated with ray queries is dispatched before the host side is ready \
                 (no builder call yet, the builder not hooked, or the tier refused): its dispatches are dropped until it is"
            );
        });
        return None;
    };
    list.note_rt_read();
    let pool = ready.copies.gpu;
    if let Some(title) = title {
        let held = readers(title);
        if let Some(s) = held.first() {
            let binding = (s.gpu, pool + s.range.as_ref().map_or(0, |r| r.at));
            for g in held {
                keep_generation(list, g);
            }
            count(hash, P_BOUND_HOST);
            return Some(binding);
        }
    }
    // A top level in the title's structure memory whose first build has not been recorded
    // yet: the dispatch is dropped until it has been, not bound to the empty one (SousaTrashBin
    // 747eec1). With a warm driver cache the title's first builds are recorded before the first
    // dispatches that trace them. With a cold cache (the driver making pipelines as they are
    // first used) the builds are recorded seconds later, and a program that traces the empty
    // top level there never ends: 3592426e3e9142d8 (Primary_GatherVBuffer_WithFar), the first
    // world frames after a driver cache rebuild, device removed 0x887A0006. A view of an
    // address outside that memory still gets the empty one. `LARP_DROP_UNBUILT_RT=0` binds the
    // empty one as before.
    if drop_unbuilt()
        && let Some(t) = title.filter(|&t| t != 0 && in_structure_memory(t))
    {
        count(hash, P_DROPPED);
        dropped_unbuilt(hash, t, "a top level in the title's structure memory not built yet");
        return None;
    }
    list.keep(&ready.empty);
    count(hash, P_BOUND_EMPTY);
    Some((ready.empty_gpu, pool))
}

/// Whether `at` lies in a block of the title's structure memory ([`Block`], named by its card
/// address): a top level the title allocated, built or not.
pub(super) fn in_structure_memory(at: u64) -> bool {
    let b = blocks();
    b.by_gpu.range(..=at).next_back().is_some_and(|(&gpu, block)| at - gpu < block.width)
}

/// Whether a dispatch over a top level still waiting for its first build is
/// dropped (`LARP_DROP_UNBUILT_RT`, default off: it traces an empty one).
pub(super) fn drop_unbuilt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| drop_unbuilt_for(std::env::var("LARP_DROP_UNBUILT_RT").ok().as_deref()))
}

pub(super) fn drop_unbuilt_for(asked: Option<&str>) -> bool {
    asked.is_some_and(|v| ["1", "on", "true"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

#[test]
pub(super) fn unbuilt_rt_guard_is_off_unless_asked_for() {
    for off in [None, Some(" OFF "), Some("0"), Some("invalid")] {
        assert!(!drop_unbuilt_for(off));
    }
    assert!(drop_unbuilt_for(Some("1")));
    assert!(drop_unbuilt_for(Some(" ON ")));
}

/// A dispatch of the program `hash` dropped by [`drop_unbuilt`]'s rule: said once per program.
pub(super) fn dropped_unbuilt(hash: &str, title: u64, why: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(
            hash,
            title = format_args!("{title:#x}"),
            why,
            "host ray tracing: a dispatch over structures nothing has built is dropped (LARP_DROP_UNBUILT_RT=0 runs it)"
        );
    }
}

// ---- the prebuilt structures' buffers ----

/// A card under 10 GiB of its own memory (the small-card cutoff of `crate::heaps`), by the
/// adapter's physical size so the slab geometry never changes in a run. Zero (unknown) is
/// not tight. Adapted from VODKA v0.8.0, GPL-3.0-or-later.
pub(super) fn tight_vram() -> bool {
    static TIGHT: OnceLock<bool> = OnceLock::new();
    *TIGHT.get_or_init(|| host().is_some_and(|h| tight_vram_for(h.adapter_memory())))
}

pub(super) fn tight_vram_for(dedicated: u64) -> bool {
    dedicated != 0 && dedicated < 10 << 30
}

/// The size of a [`Slab`]. Structures are ranges of it on 256 bytes, so a structure costs its
/// own bytes and not the 64 KiB a buffer of its own is placed on; one slab is one piece of a heap of
/// `crate::heaps` (made and released without the kernel's allocation). Under 10 GiB
/// ([`tight_vram`]) half a fixed tile heap, two to one heap ([`slab_heap_kind`]), so a slab
/// drains and goes back sooner; else a whole one. Adapted from VODKA v0.8.0, GPL-3.0-or-later.
pub(super) fn slab_size(tight: bool) -> u64 {
    if tight { crate::heaps::FIXED_TILE_HEAP / 2 } else { crate::heaps::FIXED_TILE_HEAP }
}

/// A structure over this many bytes of a `regular` slab has a slab of its own, of its size:
/// one over half a slab would leave the rest of it to smaller ones only (as `crate::pieces`
/// gives a piece over half a large buffer a buffer of its own).
pub(super) fn slab_own(regular: u64) -> u64 {
    regular / 2
}

/// The heap kind a slab buffer of `size` is placed in: a regular slab, tight ones too, in ray
/// tracing's fixed tile heaps (`LARP_RT_SLAB_HEAPS=0` keeps the ordinary card heaps).
pub(super) fn slab_heap_kind(size: u64, own: bool) -> Option<crate::heaps::Kind> {
    let regular = !own && size == slab_size(tight_vram());
    crate::heaps::rt_slab_kind(if regular { crate::heaps::FIXED_TILE_HEAP } else { size }, own)
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
pub(super) const OVERSIZED_SPARE_CAP: usize = 4;
pub(super) const OVERSIZED_SPARE_BYTES: u64 = 32 << 20;

/// Match the small-card cutoff in heaps. Zero means unknown dedicated memory.
pub(super) fn oversized_spare_cap_for(dedicated: u64) -> usize {
    if tight_vram_for(dedicated) { 0 } else { OVERSIZED_SPARE_CAP }
}

pub(super) fn oversized_spare_fits(kept: impl ExactSizeIterator<Item = u64>, count_cap: usize, len: u64) -> bool {
    kept.len() < count_cap && len <= OVERSIZED_SPARE_BYTES.saturating_sub(kept.sum())
}

/// Best-fit index into an oversized spare list for `len` (within 2x capacity to avoid waste).
pub(super) fn pick_oversized_spare<T>(spares: &[T], len: u64, cap_of: impl Fn(&T) -> u64) -> Option<usize> {
    let max_cap = len.saturating_mul(2);
    spares
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            let cap = cap_of(s);
            (cap >= len && cap <= max_cap).then_some((i, cap))
        })
        .min_by_key(|&(_, cap)| cap)
        .map(|(i, _)| i)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum SlabPool {
    Staging,
    Compact,
}

/// A buffer of the layer's in the structures' state that prebuilt structures lie in, several to
/// it, each in a range on 256 bytes (D3D12's alignment of a structure's address) ([`Lease`]).
pub(super) struct Slab {
    pub(super) resource: ID3D12Resource,
    pub(super) gpu: u64,
    pub(super) len: u64,
    pub(super) free: Runs,
    /// Dedicated slabs never share their unused tail. Only staging slabs
    /// can return to the oversized pool.
    pub(super) dedicated: Option<SlabPool>,
    /// Keep compact destinations out of the full-size source slabs they
    /// will outlive. An empty shared spare can serve either pool again.
    pub(super) pool: SlabPool,
    pub(super) idle_since: u64,
    /// Bytes leased.
    pub(super) used: u64,
}

/// The slabs by the order they were made in, which is the order a range is looked for in: the
/// oldest fill first, and the newest are the first to empty and go.
pub(super) struct Slabs {
    pub(super) by_id: BTreeMap<u64, Slab>,
    pub(super) next: u64,
    /// Leases alive and their bytes, for the report.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) leases: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) leased: u64,
    pub(super) title: u64,
    /// Emptied shared slabs kept to be leased from again (`LARP_RT_SPARE_SLABS`),
    /// newest last: a streaming burst that frees and then makes prebuilt
    /// structures reuses them instead of making a buffer each.
    pub(super) spares: Vec<Slab>,
    pub(super) oversized_spares: Vec<Slab>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slabs {}

pub(super) static SLABS: Mutex<Slabs> = Mutex::new(Slabs {
    by_id: BTreeMap::new(),
    next: 0,
    leases: 0,
    leased: 0,
    title: 0,
    spares: Vec::new(),
    oversized_spares: Vec::new(),
});

/// Emptied shared slabs kept at most (`LARP_RT_SPARE_SLABS`, default 4, at
/// most 32, `0` keeps none). Adapted from larp-more-better v0.6.3
/// (GPL-3.0-or-later).
pub(super) fn spare_slabs() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| parse_spare_slabs(std::env::var("LARP_RT_SPARE_SLABS").ok().as_deref()))
}

pub(super) const SPARE_SLABS_DEFAULT: usize = 4;

pub(super) fn parse_spare_slabs(raw: Option<&str>) -> usize {
    match raw.map(str::trim) {
        Some("off" | "false" | "no") => 0,
        raw => raw.and_then(|v| v.parse::<usize>().ok()).map_or(SPARE_SLABS_DEFAULT, |n| n.min(32)),
    }
}

impl Slabs {
    pub(super) fn take_stale(&mut self, now: u64) -> Vec<Slab> {
        let stale = |b: &mut Slab| now.saturating_sub(b.idle_since) > TRANSIENT_IDLE_FRAMES;
        let mut out: Vec<_> = self.spares.extract_if(.., stale).collect();
        out.extend(self.oversized_spares.extract_if(.., stale));
        out
    }

    pub(super) fn take_spare(&mut self, dedicated: Option<SlabPool>, len: u64) -> Option<Slab> {
        match dedicated {
            None => self.spares.pop(),
            Some(SlabPool::Compact) => None,
            Some(SlabPool::Staging) => {
                let i = pick_oversized_spare(&self.oversized_spares, len, |b| b.len)?;
                Some(self.oversized_spares.swap_remove(i))
            }
        }
    }

    /// Keep shared and oversized staging spares separate. An oversized
    /// compacted structure always gets an exact-size dedicated allocation.
    pub(super) fn keep_spare(&mut self, mut slab: Slab, most: usize) -> Option<Slab> {
        if slab.used != 0 || crate::pager::meets_window(slab.gpu, slab.len) {
            return Some(slab);
        }
        slab.idle_since = crate::frame::current();
        if slab.dedicated.is_none() && self.spares.len() < most {
            self.spares.push(slab);
        } else if slab.dedicated == Some(SlabPool::Staging)
            && oversized_spare_fits(
                self.oversized_spares.iter().map(|b| b.len),
                made().map_or(OVERSIZED_SPARE_CAP, |r| r.oversized_spare_cap).min(most),
                slab.len,
            )
        {
            self.oversized_spares.push(slab);
        } else {
            return Some(slab);
        }
        None
    }

    pub(super) fn drain_spares(&mut self) -> Vec<Slab> {
        let mut out = std::mem::take(&mut self.spares);
        out.append(&mut self.oversized_spares);
        out
    }

    /// First fit in age order within a lifetime class. Avoid searching
    /// fragmented run maps that lack even the aggregate space.
    pub(super) fn find_room(&mut self, pool: SlabPool, len: u64) -> Option<(u64, u64)> {
        self.by_id.iter_mut()
            .filter(|(_, b)| b.pool == pool && b.dedicated.is_none() && b.len - b.used >= len)
            .find_map(|(&id, b)| b.free.take(len).map(|at| (id, at)))
    }

    /// Charge a successful reservation while the same guard owns its free list.
    pub(super) fn charge(&mut self, (id, at): (u64, u64), len: u64, title: bool) -> Lease {
        let b = self.by_id.get_mut(&id).expect("reserved slab");
        b.used += len;
        self.leases += 1;
        self.leased += len;
        if title {
            self.title += len;
        }
        Lease { slab: id, title, at, len, resource: b.resource.clone(), gpu: b.gpu + at }
    }

    /// Drain a short run of warm compaction requests under one lock. Stop
    /// before growth, a dedicated allocation or a spare remap.
    pub(super) fn compact_run(
        &mut self,
        requests: &[(u64, u64, u64, bool)],
        taken: &mut Vec<(u64, u64, u64, Arc<Lease>)>,
        shared_max: u64,
    ) {
        for &(name, build, size, title) in requests.iter().take(16) {
            let Some(len) = size.max(1).checked_next_multiple_of(256).filter(|&n| n <= shared_max) else { break };
            let Some(room) = self.find_room(SlabPool::Compact, len) else { break };
            taken.push((name, build, size, Arc::new(self.charge(room, len, title))));
        }
    }
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
/// One host retirement tag for the whole batch. These are RT buffers only,
/// never raw render/depth targets. Preserve the host's bounded reaper handoff
/// after the fence, including when a sweep captures this retirement.
pub(super) fn retire_release_many(buffers: Vec<ID3D12Resource>) {
    struct RetiredBuffers(Vec<ID3D12Resource>);

    impl Drop for RetiredBuffers {
        fn drop(&mut self) {
            if crate::renderopt::release_held() || crate::renderopt::bounded_reap() {
                let items = self.0.drain(..).map(|resource| {
                    // SAFETY: the batch still owns the retiring resource.
                    let desc = unsafe { resource.GetDesc() };
                    crate::renderopt::Reaped::new(resource, &desc)
                }).collect();
                crate::renderopt::reap(items);
            }
        }
    }

    if !buffers.is_empty() {
        crate::host::retire(RetiredBuffers(buffers));
    }
}

pub(super) fn retire_spares(slabs: Vec<Slab>, mut buffers: Vec<ID3D12Resource>) {
    if !slabs.is_empty() {
        C[C_SLABS_RELEASED].fetch_add(slabs.len() as u64, Ordering::Relaxed);
        buffers.extend(slabs.into_iter().map(|b| b.resource));
    }
    retire_release_many(buffers);
}

/// Retires every spare slab, every idle transient buffer
/// ([`take_transient_uav`]) and every build scratch no recording holds
/// ([`recording_scratch`]) now: the number of buffers let go. For memory
/// pressure (`crate::cardmem` spills); the periodic sweep calls it only while
/// the card's use is near its target ([`trim_live_tables`]).
pub(crate) fn trim_spare_slabs() -> usize {
    let slabs = slabs().drain_spares();
    let (mut transient, bytes) = drain_transient_spares();
    let (scratch, scratch_bytes) = drain_idle_scratch(&SCRATCH_POOL);
    let scratch_count = scratch.len();
    transient.extend(scratch);
    let n = slabs.len() + transient.len();
    if n != 0 {
        tracing::debug!(
            slabs = slabs.len(),
            transient = transient.len() - scratch_count,
            transient_mb = bytes >> 20,
            scratch = scratch_count,
            scratch_mb = scratch_bytes >> 20,
            "host ray tracing: spare slabs, idle transient buffers and idle build scratch let go"
        );
    }
    retire_spares(slabs, transient);
    n
}

/// The card's use is at or past its target less the streaming reserve.
pub(super) fn card_memory_tight() -> bool {
    crate::cardmem::figures().is_some_and(|f| f.used.saturating_add(f.reserve()) >= f.target())
}

pub(super) fn slabs() -> std::sync::MutexGuard<'static, Slabs> {
    SLABS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A structure's range of a [`Slab`]: its bytes are free again when its last holder drops it.
/// The holders are the structure and every top level built while the structure was alive
/// ([`Holds`]), with the lists that built or bound such a top level until their reset. So a
/// range is another structure's only once no top level that could name the first stands or is
/// in a list not yet run: when the title takes a resource's memory back relative to the last
/// top level that named its structure was not read in the title, so the layer does not rest on
/// it (the positions' copies are held the same way, [`Range`]).
///
/// A slab whose last range is given back leaves [`SLABS`] and its buffer is let go once the
/// submissions in flight have run (`crate::host::retire`).
pub(super) struct Lease {
    pub(super) slab: u64,
    /// A fallback for a title allocation. Keep this classification across compaction.
    pub(super) title: bool,
    pub(super) at: u64,
    pub(super) len: u64,
    pub(super) resource: ID3D12Resource,
    /// The range's card address.
    pub(super) gpu: u64,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Lease {}

impl Lease {
    /// A range for a structure of `size` bytes: in the first slab with room, else in a new one;
    /// over [`slab_own`] bytes, a slab of its own. `None` when no buffer could be made (counted).
    pub(super) fn take(size: u64, title: bool) -> Option<Lease> {
        Self::take_in(SlabPool::Staging, size, title)
    }

    pub(super) fn take_in(pool: SlabPool, size: u64, title: bool) -> Option<Lease> {
        Self::take_with(pool, size, title, |whole, own| {
            let (resource, _) = structure_buffer(whole, "ray tracing prebuilt structures", Backing::Slab { own })?;
            crate::host::name(&resource, || "host ray tracing: prebuilt structures".into());
            Some(resource)
        })
    }

    pub(super) fn take_with(
        pool: SlabPool,
        size: u64,
        title: bool,
        make: impl FnOnce(u64, bool) -> Option<ID3D12Resource>,
    ) -> Option<Lease> {
        let len = size.max(1).checked_next_multiple_of(256)?;
        let regular = slab_size(tight_vram());
        let dedicated = (len > slab_own(regular)).then_some(pool);
        let mut s = slabs();
        let shared = |s: &mut Slabs| if dedicated.is_none() { s.find_room(pool, len) } else { None };
        let mut found = shared(&mut s);
        let mut unused = None;
        if found.is_none() {
            let mut spare = s.take_spare(dedicated, len);
            if spare.is_none() {
                // Heap growth and the driver can block or trigger a trim.
                // Recheck after acquiring SLABS again: another recorder may
                // have opened a slab, even if this allocation failed.
                drop(s);
                let whole = if dedicated.is_some() { len } else { regular };
                spare = make(whole, dedicated.is_some()).map(|resource| {
                    // SAFETY: a live buffer.
                    let gpu = unsafe { resource.GetGPUVirtualAddress() };
                    C[C_SLABS_MADE].fetch_add(1, Ordering::Relaxed);
                    Slab { resource, gpu, len: whole, free: Runs::new(whole), dedicated, pool, idle_since: 0, used: 0 }
                });
                s = slabs();
                found = shared(&mut s);
                if found.is_none() && spare.is_none() {
                    spare = s.take_spare(dedicated, len);
                    // Lifetime separation is a packing preference. Never
                    // refuse a build when the other pool still has room.
                    if spare.is_none() && dedicated.is_none() {
                        let other = match pool {
                            SlabPool::Compact => SlabPool::Staging,
                            SlabPool::Staging => SlabPool::Compact,
                        };
                        found = s.find_room(other, len);
                    }
                }
            }
            if found.is_some() {
                unused = spare.and_then(|b| s.keep_spare(b, spare_slabs()));
            } else {
                let mut slab = spare?;
                slab.pool = pool;
                // A reused dedicated buffer can be larger than the lease.
                // Reserve its entire range so small leases cannot use the tail.
                let room = if dedicated.is_some() { slab.len } else { len };
                let Some(at) = slab.free.take(room) else {
                    drop(s);
                    crate::host::retire(slab.resource);
                    return None;
                };
                let id = s.next;
                s.next += 1;
                s.by_id.insert(id, slab);
                found = Some((id, at));
            }
        }
        let lease = s.charge(found?, len, title);
        drop(s);
        if let Some(b) = unused {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire(b.resource);
        }
        Some(lease)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let emptied = {
            let mut s = slabs();
            s.leases -= 1;
            s.leased -= self.len;
            if self.title {
                s.title -= self.len;
            }
            match s.by_id.get_mut(&self.slab) {
                Some(b) => {
                    let room = if b.dedicated.is_some() { b.len } else { self.len };
                    b.free.give(self.at, room);
                    b.used -= self.len;
                    if b.used == 0 {
                        // A range is leased again at once within a slab
                        // (its holders are gone): so is a whole spare one.
                        let most = spare_slabs();
                        s.by_id.remove(&self.slab).and_then(|b| s.keep_spare(b, most))
                    } else {
                        None
                    }
                }
                None => None,
            }
        };
        if let Some(b) = emptied {
            C[C_SLABS_RELEASED].fetch_add(1, Ordering::Relaxed);
            crate::host::retire(b.resource);
        }
    }
}

/// The slabs now: (leases, their bytes, slabs, their bytes, slabs of one structure each).
#[cfg(feature = "diagnostics")]
pub(super) fn slab_counts() -> (u64, u64, usize, u64, usize) {
    let s = slabs();
    let own = s.by_id.values().filter(|b| b.dedicated.is_some()).count();
    (s.leases, s.leased, s.by_id.len(), s.by_id.values().map(|b| b.len).sum(), own)
}

pub(super) static POSITIONS_USED: AtomicU64 = AtomicU64::new(0);
pub(super) static WHOLE_POSITIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static WHOLE_BLOCKS: AtomicU64 = AtomicU64::new(0);
pub(super) static LIVE_TABLES: AtomicU64 = AtomicU64::new(0);
pub(super) static TRANSIENT: AtomicU64 = AtomicU64::new(0);
pub(super) static COMPACTED: AtomicU64 = AtomicU64::new(0);
pub(super) static COMPACTED_FROM: AtomicU64 = AtomicU64::new(0);
pub(super) static COMPACTED_TO: AtomicU64 = AtomicU64::new(0);
pub(super) static ABANDONED: AtomicU64 = AtomicU64::new(0);

/// Count one allocation or one recording, including cancellation and replay.
pub(super) struct CountedBytes(pub(super) &'static AtomicU64, pub(super) u64);

impl CountedBytes {
    pub(super) fn new(counter: &'static AtomicU64, bytes: u64) -> Self {
        counter.fetch_add(bytes, Ordering::Relaxed);
        Self(counter, bytes)
    }
}

impl Drop for CountedBytes {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::Relaxed);
    }
}

/// Current backing and leased bytes, plus cumulative prebuilt copy results.
pub(crate) struct RtMemory {
    pub slabs: u64,
    pub leased: u64,
    pub slab_count: usize,
    pub own_slabs: usize,
    pub title_in_slabs: u64,
    /// Whole (not reserved) positions pool bytes. Reserved spans are in
    /// the sparse summary (`crate::sparse::counts`, which resets its
    /// map counters, so it is not sampled here).
    pub positions_held: u64,
    pub positions_used: u64,
    /// Whole (not reserved) structure block bytes, as above.
    pub blocks_held: u64,
    pub transient: u64,
    pub live_tables: u64,
    /// Title COMPACT requests forced to clone since the last RT report.
    /// Includes pending/replayable writers, not a queue depth.
    pub compact_unread: u64,
    pub compacted: u64,
    pub compacted_from: u64,
    pub compacted_to: u64,
    pub compactions_abandoned: u64,
}

pub(crate) fn memory() -> RtMemory {
    let s = slabs();
    let get = |v: &AtomicU64| v.load(Ordering::Relaxed);
    RtMemory {
        slabs: s.by_id.values().map(|b| b.len).sum(),
        leased: s.leased,
        slab_count: s.by_id.len(),
        own_slabs: s.by_id.values().filter(|b| b.dedicated.is_some()).count(),
        title_in_slabs: s.title,
        positions_held: get(&WHOLE_POSITIONS),
        positions_used: get(&POSITIONS_USED),
        blocks_held: get(&WHOLE_BLOCKS),
        transient: get(&TRANSIENT),
        live_tables: get(&LIVE_TABLES),
        compact_unread: get(&C[C_COMPACT_UNREAD]),
        compacted: get(&COMPACTED),
        compacted_from: get(&COMPACTED_FROM),
        compacted_to: get(&COMPACTED_TO),
        compactions_abandoned: get(&ABANDONED),
    }
}

// ---- the title's structure memory ----
//
// Lock order: the title's arena lock (taken inside its size and owns entries, `crate::bvh`)
// is never taken while a lock of this module is held; [`BLOCKS`] is taken alone, or before
// [`MAP`]'s ([`range_at`] lets it go first; [`freed`] takes them one after the other); the
// slabs' lock ([`SLABS`]) is held while a structure buffer is made, which takes no other lock
// of this module. A structure dropped under [`MAP`]'s lock gives its range back ([`SLABS`], the
// positions' pool): those are taken after [`MAP`]'s there and never before it. The reserved
// buffers' lock (`crate::sparse`) comes after every lock of this module: a span is taken or
// dropped under any of them or none (a record, a range, what a top level holds or a heap slot
// shows dropped under its lock; [`placed`] takes one with [`BLOCKS`] let go), and that module
// takes none of this one's.

/// A block of structure memory the title asked for (`xmem_alloc_wc_256_or_break`): a host
/// buffer in the structures' state, named by its card address ([`BLOCKS`]). It is a reserved
/// buffer ([`Sparse`], chunks of [`BLOCK_CHUNK`]) mapped where structures lie ([`placed`]):
/// the title sizes the arena's block for all it may hold and a top level's for its capacity,
/// not its instance count, and a structure in it is named by its address there. Where a
/// reserved buffer cannot be made the block is made whole.
pub(super) struct Block {
    pub(super) resource: ID3D12Resource,
    /// The reserved buffer it is; `None` for a block made whole.
    pub(super) sparse: Option<Arc<Sparse>>,
    /// The size the title asked for.
    pub(super) len: u64,
    /// The buffer's bytes (the size on D3D12's or a heap piece's step, or on a reserved
    /// buffer's chunk).
    pub(super) width: u64,
    /// The title's arena lies over it (seen when a build or copy was given a range of it).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) arena: bool,
    pub(super) whole: Option<CountedBytes>,
}

/// The blocks alive by card address, and addresses and sizes of blocks the title's own function made
/// where no buffer could be made (title memory: no structure is built there, and their free is
/// the title's).
pub(super) struct Blocks {
    pub(super) by_gpu: BTreeMap<u64, Block>,
    pub(super) title: BTreeMap<u64, u64>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Blocks {}

pub(super) static BLOCKS: Mutex<Blocks> = Mutex::new(Blocks { by_gpu: BTreeMap::new(), title: BTreeMap::new() });

pub(super) fn blocks() -> std::sync::MutexGuard<'static, Blocks> {
    BLOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Buffers made one after another that met streamed memory's range, at most, before the
/// making is given up (a block or slab then has no buffer).
pub(super) const ASIDE_MOST: usize = 16;

pub(super) enum Backing {
    Block,
    Slab { own: bool },
}

/// A device-local buffer of `size` bytes in the structures' state (`what` it is for, as
/// [`buffer`] logs it) whose card range does not meet the address range of streamed memory
/// (`crate::pager::meets_window`): one that does is kept aside until another is made, then
/// released (never named by anything, it goes at once), so that the next is not the same
/// range again. A structure in such a buffer is named by its card address, a prebuilt one by
/// its address in streamed memory: so no name is both, and the title's window test on a top
/// level's view address (`xmem_bvh_tlas_srv_init_q`, which rebases an address inside window
/// A) is never true. With `Backing::Block`, a reserved buffer ([`Sparse`], chunks of
/// [`BLOCK_CHUNK`]; its card range is its whole size, and one set aside costs no memory) where
/// one can be made, else a whole one. `None` when no buffer could be made, or every one tried
/// met the range.
pub(super) fn structure_buffer(size: u64, what: &'static str, backing: Backing) -> Option<(ID3D12Resource, Option<Arc<Sparse>>)> {
    const STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    let mut aside = Vec::new();
    loop {
        let sparse = match backing {
            Backing::Block => Sparse::new(size, BLOCK_CHUNK, STATE, Class::Structures),
            Backing::Slab { .. } => None,
        };
        let made = match sparse {
            Some(s) => {
                crate::host::note_buffer(what, s.resource(), size);
                (s.resource().clone(), Some(s))
            }
            None => {
                let kind = match backing {
                    Backing::Block => {
                        crate::sparse::whole(Class::Structures);
                        Some(crate::heaps::Kind::Card)
                    }
                    Backing::Slab { own } => slab_heap_kind(size, own),
                };
                let resource = match kind {
                    Some(kind) => buffer_in(size, STATE, what, kind)?,
                    None => committed(size, STATE, what)?,
                };
                (resource, None)
            }
        };
        // SAFETY: a live buffer.
        let (gpu, width) = unsafe { (made.0.GetGPUVirtualAddress(), made.0.GetDesc().Width) };
        if !crate::pager::meets_window(gpu, width) {
            return Some(made);
        }
        C[C_ASIDE].fetch_add(1, Ordering::Relaxed);
        if aside.len() >= ASIDE_MOST {
            tracing::warn!(
                tries = ASIDE_MOST + 1,
                size,
                "host ray tracing: every structure buffer made met streamed memory's address range; none is made"
            );
            return None;
        }
        aside.push(made);
    }
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a host buffer of `size` bytes in the
/// structures' state ([`structure_buffer`]), and its card address, the name the title uses for
/// the block from now on. The title's own function (`title`) makes it without host ray tracing
/// ([`ready`]), and where no buffer could be made: rather than a null the title breaks on,
/// title memory, in which every build is then refused as in no block of ours (counted, said
/// once), and whose free is the title's.
pub(crate) fn block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    if ready().is_none() {
        return title(size);
    }
    let Some((resource, sparse)) = structure_buffer(size, "ray tracing structure memory", Backing::Block) else {
        C[C_BLOCKS_TITLE].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                size,
                "host ray tracing: no buffer for a block of the title's structure memory; the title's function makes it \
                 in title memory, and no structure is built in it"
            );
        });
        let at = title(size);
        if at != 0 {
            blocks().title.insert(at, size);
        }
        return at;
    };
    crate::host::name(&resource, || format!("host ray tracing: structure memory, {size} bytes"));
    // SAFETY: a live buffer.
    let (gpu, width) = unsafe { (resource.GetGPUVirtualAddress(), resource.GetDesc().Width) };
    let whole = sparse.is_none().then(|| CountedBytes::new(&WHOLE_BLOCKS, width));
    blocks().by_gpu.insert(gpu, Block { resource, sparse, len: size, width, arena: false, whole });
    C[C_BLOCKS_MADE].fetch_add(1, Ordering::Relaxed);
    tracing::trace!(at = format_args!("{gpu:#x}"), size, "host ray tracing: a block of the title's structure memory made");
    gpu
}

/// In place of `xmem_free_bvh(at)`: what the title gives back. True: the title's own function
/// runs after (it gives the address to the arena or the write-combined heap).
///
/// - A range the title's arena handed out (its owns entry, then its size entry not 0): the
///   record there ends, and the arena has the range back by the title's own free.
/// - A block of ours: the records in it end and its buffer is released once the submissions in
///   flight have run (`crate::host::retire`; a list or top level holding it keeps it until
///   then). The arena's block has the address of the first range the arena can hand out: the
///   arena's size entry tells them apart, 0 for its base when nothing is handed out there,
///   which is so whenever the title frees the block (at a re-creation after everything was
///   evicted, while the old arena is current; at the device's end, with the arena gone).
/// - A block the title's function made (no buffer): the title's.
/// - Anything else (no caller was found to pass one: a prebuilt entry's +0x20 is freed only
///   when the write-combined heap owns it, `xmem_bvh_deferred_free_list_flush_q`): counted,
///   its record (if any) ends, and the title's function does what it does with it.
///
/// Without host ray tracing nothing here was made, and the title's function runs.
pub(crate) fn freed(at: u64) -> bool {
    if at == 0 {
        return true;
    }
    if made().is_none() {
        SLOTS.release(at, 1);
        return true;
    }
    // The title's arena first: its entries take a lock of the title's.
    if let Some(len @ 1..) = crate::bvh::arena_range(at) {
        SLOTS.release(at, len);
        end_at(at);
        arrays_end(at, 1);
        return true;
    }
    let (block, title) = {
        let mut b = blocks();
        match b.by_gpu.remove(&at) {
            Some(block) => (Some(block), None),
            None => (None, b.title.remove(&at)),
        }
    };
    SLOTS.release(at, block.as_ref().map(|b| b.len).or(title).unwrap_or(1));
    if let Some(block) = block {
        for (name, s) in gone_range(at, at.saturating_add(block.len.saturating_sub(1))) {
            crate::rtmiss::note(name, "ended with its block; bytes", block.len);
            ended(name, Some(s));
        }
        arrays_end(at, block.len);
        C[C_BLOCKS_RELEASED].fetch_add(1, Ordering::Relaxed);
        // (a reserved block's memory goes once no span of it is left either)
        crate::host::retire((block.resource, block.sparse, block.whole));
        return false;
    }
    if title.is_none() {
        C[C_FREED_NEITHER].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: the title frees structure memory at an address that is neither a range its arena \
                 handed out nor a block; the title's function frees it (the first 8 are said)"
            );
        }
        end_at(at);
        arrays_end(at, 1);
    }
    true
}

/// The block a structure the title allocated at `dest` lies in, and the size of the range the
/// title gave it: the arena's size entry for an address in the arena's block (0 for one it did
/// not hand out), the block's size for a block's own address, else 0; with the block's
/// reserved buffer and `dest`'s offset in it. `None`: in no block of ours. Calls the arena's
/// entries, which take a lock of the title's: with no lock of the layer held.
#[allow(clippy::type_complexity)]
pub(super) fn range_at(dest: u64) -> Option<(ID3D12Resource, u64, Option<(Arc<Sparse>, u64)>)> {
    let arena = crate::bvh::arena_range(dest);
    let mut b = blocks();
    let (&base, block) = b.by_gpu.range_mut(..=dest).next_back()?;
    if dest >= base + block.len {
        return None;
    }
    let range = if let Some(handed) = arena {
        block.arena = true;
        handed
    } else if dest == base {
        block.len
    } else {
        0
    };
    Some((block.resource.clone(), range, block.sparse.clone().map(|s| (s, dest - base))))
}

pub(super) enum Placement {
    Block {
        resource: ID3D12Resource,
        span: Option<Arc<Span>>,
        // A committed arena block can contain many structures. Only the
        // title's allocation belongs to this one. A sparse span can be smaller.
        capacity: u64,
    },
    Slab,
}

pub(super) fn needs_blas_slab(top: bool, range: u64, need: u64) -> bool {
    !top && range != 0 && need > range
}
