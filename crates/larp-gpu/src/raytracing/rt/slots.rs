//! View slots that show a structure.

use super::*;

/// Recheck the actual write after resolving an update against the current
/// structure map. A source can disappear or change between placement and
/// recording, even when the destination is in a committed block.
pub(super) fn build_write_size(flags: u32, full: u64, standing: Option<u64>, capacity: u64) -> Option<u64> {
    let size = if flags & PERFORM_UPDATE != 0 { standing? } else { full };
    (size <= capacity).then_some(size)
}

#[cfg(test)]
#[test]
pub(super) fn oversized_blas_uses_slab_only_for_a_valid_short_allocation() {
    // Copy and subsequent update in issue 158 use the same title address and size.
    assert!(needs_blas_slab(false, 39_168, 62_848));
    assert!(!needs_blas_slab(false, 62_848, 62_848));
    assert!(!needs_blas_slab(false, 0, 62_848));
    assert!(!needs_blas_slab(true, 39_168, 62_848));
}

/// Select backing for a valid title allocation. Reserved blocks need their tiles mapped
/// before recording. A BLAS can use a slab because TLAS instance translation resolves its
/// title address. A TLAS still needs to fit at its title address.
pub(super) fn placed(dest: u64, need: u64, top: bool, what: &'static str) -> Option<Placement> {
    let refuse = |why: Option<usize>| {
        if let Some(why) = why {
            C[why].fetch_add(1, Ordering::Relaxed);
        }
        discard(dest);
        None
    };
    if let Some(placement) = opt::kept_place(dest, need, top) {
        return Some(placement);
    }
    match range_at(dest) {
        None | Some((_, 0, _)) => refuse(Some(C_UNPLACED)),
        // TLAS instance translation already maps every BLAS name to its host GPU address.
        // Keep the title's valid allocation as the name and store oversized BLAS bytes in a slab.
        Some((_, range, _)) if needs_blas_slab(top, range, need) => Some(Placement::Slab),
        Some((_, range, _)) if need > range => {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{dest:#x}"),
                    host = need,
                    range,
                    what,
                    "host ray tracing: a structure's host size is larger than the range the title gave it; refused \
                     (the first 8 are said)"
                );
            }
            refuse(Some(C_LARGER))
        }
        Some((resource, capacity, None)) => Some(Placement::Block { resource, span: None, capacity }),
        Some((resource, _, Some((sparse, at)))) => match sparse.span(at, need) {
            Some(span) => Some(Placement::Block { resource, span: Some(Arc::new(span)), capacity: need }),
            None => refuse(None),
        },
    }
}

/// Streamed memory's range `[base, base + len)` was reserved (`crate::pager::open`): a
/// structure buffer made before it, whose card range meets it, is counted and said (none is
/// expected: the title makes its structure memory after its pager's).
pub(crate) fn window_opened(base: u64, len: u64) {
    let meets = |gpu: u64, width: u64| gpu < base + len && base < gpu + width;
    let blocks = blocks().by_gpu.iter().filter(|(g, b)| meets(**g, b.width)).count();
    let (active, gone) = {
        let mut s = slabs();
        let active = s.by_id.values().filter(|b| meets(b.gpu, b.len)).count();
        let mut gone: Vec<_> = s.spares.extract_if(.., |b| meets(b.gpu, b.len)).collect();
        gone.extend(s.oversized_spares.extract_if(.., |b| meets(b.gpu, b.len)));
        (active, gone)
    };
    let n = (blocks + active + gone.len()) as u64;
    retire_spares(gone, Vec::new());
    if n > 0 {
        MET_AT_OPEN.fetch_add(n, Ordering::Relaxed);
        tracing::warn!(
            n,
            "host ray tracing: structure buffers made before streamed memory's range was reserved meet it"
        );
    }
}

/// The blocks alive: (the arena's: blocks, bytes; the others': blocks, bytes).
#[cfg(feature = "diagnostics")]
pub(super) fn block_counts() -> (u64, u64, u64, u64) {
    let b = blocks();
    let (arena, other): (Vec<&Block>, Vec<&Block>) = b.by_gpu.values().partition(|b| b.arena);
    let bytes = |v: &[&Block]| v.iter().map(|b| b.width).sum::<u64>();
    (arena.len() as u64, bytes(&arena), other.len() as u64, bytes(&other))
}

// ---- heap slots ----
//
// A descriptor can keep the same GPU VA through many builds. Publish its
// complete owner only at retirement, for first builds, rebuilds and copies.
// Adapted from VGLALALA/vodka-rdna 9cd83d07 and VODKA #1568.

#[derive(Clone)]
pub(super) struct Shown {
    pub(super) resource: ID3D12Resource,
    pub(super) gpu: u64,
    // None for the process-lifetime empty TLAS.
    pub(super) generation: Option<Arc<Generation>>,
}

/// The slots, by the title slot's handle: the title address of the top level its view names,
/// and what it shows (`None`: awaiting first initialization or a remake after eviction).
#[derive(Default)]
pub(super) struct Slots {
    pub(super) by_handle: HashMap<u64, (u64, Option<Shown>)>,
    /// By title address, the last generation published by a completed submission.
    pub(super) built: HashMap<u64, Shown>,
}

impl Slots {
    /// Same VA is insufficient: a rebuild can switch the BLAS holds
    /// without moving the TLAS. An uninitialized view is not an empty TLAS.
    pub(super) fn shows(&self, handle: u64, title: u64, next: &Shown) -> bool {
        self.by_handle.get(&handle).is_some_and(|(name, now)| {
            *name == title && now.as_ref().is_some_and(|s| {
                s.gpu == next.gpu && s.resource == next.resource
                    && match (&s.generation, &next.generation) {
                        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                        (None, None) => true,
                        _ => false,
                    }
            })
        })
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Slots {}

pub(super) static HEAP_SLOTS: Mutex<Option<Slots>> = Mutex::new(None);

pub(super) fn heap_slots() -> std::sync::MutexGuard<'static, Option<Slots>> {
    HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Changes of [`HEAP_SLOTS`]: bumped under its lock by every taker that may
/// change a slot ([`heap_slots_mut`]), so a snapshot taken under the lock
/// with the count read beside it stands while the count is unchanged.
pub(super) static SLOTS_EPOCH: AtomicU64 = AtomicU64::new(0);

/// [`heap_slots`] for a change: the lock, with [`SLOTS_EPOCH`] bumped.
pub(super) fn heap_slots_mut() -> std::sync::MutexGuard<'static, Option<Slots>> {
    let guard = heap_slots();
    SLOTS_EPOCH.fetch_add(1, Ordering::Relaxed);
    guard
}

/// Counts: remakes retired (at a build's submission), remakes run (when it finished), slots made
/// while the host side was not ready, dispatches of programs that read heap structures, those
/// dispatched while no slot showed a structure.
pub(super) const H_RETIRED: usize = 0;
pub(super) const H_RUN: usize = 1;
pub(super) const H_UNREADY: usize = 2;
pub(super) const H_DISPATCHES: usize = 3;
pub(super) const H_NONE_SHOWN: usize = 4;
pub(super) static H: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Makes the host slot at `at` for the title slot `handle`, which holds a structure view of the
/// top level at `title`: a structure view of the newest top level built there, else of our empty
/// one. What the slot keeps; `None` before [`Ready`] is made (the slot is made null, and made
/// again at the first bind of a program that reads it).
pub(crate) fn show(handle: u64, title: u64, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    let mut guard = heap_slots();
    let s = guard.get_or_insert_with(Slots::default);
    let shown = s.built.get(&title).cloned().or_else(|| {
        made().map(|r| Shown {
            resource: r.empty.clone(),
            gpu: r.empty_gpu,
            generation: None,
        })
    });
    let Some(shown) = shown else {
        H[H_UNREADY].fetch_add(1, Ordering::Relaxed);
        SLOTS_EPOCH.fetch_add(1, Ordering::Relaxed);
        let old = s.by_handle.insert(handle, (title, None));
        drop(guard);
        if let Some((_, Some(old))) = old {
            crate::host::retire(old);
        }
        return None;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: shown.gpu },
        },
    };
    let host = host()?;
    let write = || {
        // SAFETY: descriptor::host holds the destination slot's writer
        // lock. Even a repeated view must initialize the supplied CPU slot.
        unsafe { host.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at) };
    };
    let (resource, old) = if s.shows(handle, title, &shown) {
        // No registry mutation, epoch churn or retirement on a remirror.
        drop(guard);
        write();
        (shown.resource, None)
    } else {
        // A retarget and the corresponding ownership change must remain
        // indivisible to slot_owners and to fenced Remake callbacks.
        write();
        SLOTS_EPOCH.fetch_add(1, Ordering::Relaxed);
        let resource = shown.resource.clone();
        let old = s.by_handle.insert(handle, (title, Some(shown)));
        drop(guard);
        (resource, old)
    };
    crate::shows::wrote(at, None, "as a structure's view");
    // What it showed before goes once the submissions running now have finished.
    if let Some((_, Some(old))) = old {
        crate::host::retire(old);
    }
    Some(resource)
}

/// A single fenced publication path for a new descriptor and an in-place
/// ownership swap. Check both identities *before* touching any slot, with
/// MAP held until the entire swap has finished. Descriptor calls re-enter
/// show(), so they must happen after releasing both locks.
pub(super) struct Remake {
    pub(super) dest: u64,
    pub(super) generation: Arc<Generation>,
    pub(super) submission: u64,
}

impl Drop for Remake {
    fn drop(&mut self) {
        let mut old = Vec::new();
        let mut handles = Vec::new();
        {
            let mut map = map();
            let Some(v) = map.as_mut().and_then(|m| m.get_mut(&self.dest)) else { return };
            let g = &self.generation;
            if !v.publish(g, self.submission) {
                return;
            }
            let mut guard = heap_slots_mut();
            let slots = guard.get_or_insert_with(Slots::default);
            let shown = Shown { resource: g.resource.clone(), gpu: g.gpu, generation: Some(g.clone()) };
            for (&h, (title, now)) in &mut slots.by_handle {
                if *title != self.dest {
                    continue;
                }
                if now.as_ref().is_some_and(|s| s.gpu == g.gpu) {
                    old.extend(now.replace(shown.clone()));
                } else {
                    handles.push((h, *title));
                }
            }
            old.extend(slots.built.insert(self.dest, shown));
        }
        H[H_RUN].fetch_add(1, Ordering::Relaxed);
        if !old.is_empty() {
            crate::host::retire(old);
        }
        refresh_handles(handles);
    }
}

/// Only touch handles that still name this title. A title rewrite can race
/// the descriptor lookup, so revalidate the registry before removing a slot.
pub(super) fn refresh_handles(handles: Vec<(u64, u64)>) {
    let mut stale = Vec::new();
    for (h, title) in handles {
        if crate::descriptor::structure_view_at(h) == Some(title) {
            crate::descriptor::remake(h, crate::descriptor::host::By::Write);
        } else {
            stale.push((h, title));
        }
    }
    remove_stale(&stale);
}

pub(super) fn remove_stale(stale: &[(u64, u64)]) {
    if stale.is_empty() {
        return;
    }
    let mut old = Vec::new();
    if let Some(s) = heap_slots_mut().as_mut() {
        for &(h, title) in stale {
            if s.by_handle.get(&h).is_some_and(|(t, _)| *t == title)
                && let Some((_, Some(shown))) = s.by_handle.remove(&h)
            {
                old.push(shown);
            }
        }
    }
    if !old.is_empty() {
        crate::host::retire(old);
    }
}

/// What a heap slot shows, as a dispatch keeps it: its generation (which owns the resource),
/// or the resource alone (the process-lifetime empty top level).
pub(super) enum SlotNow {
    Generation(Arc<Generation>),
    Resource(ID3D12Resource),
}

/// A heap slot as [`heap_structures`] reads it once under [`HEAP_SLOTS`].
pub(super) struct SlotSeen {
    pub(super) handle: u64,
    pub(super) title: u64,
    pub(super) now: Option<SlotNow>,
}

/// A dispatch's read of [`HEAP_SLOTS`].
pub(super) type SlotsSeen = smallvec::SmallVec<[SlotSeen; 16]>;

/// What every slot of `slots` shows now (the caller holds [`HEAP_SLOTS`]).
pub(super) fn read_slots(slots: Option<&Slots>) -> SlotsSeen {
    slots
        .map(|s| {
            s.by_handle
                .iter()
                .map(|(&handle, (title, now))| SlotSeen {
                    handle,
                    title: *title,
                    now: now.as_ref().map(|n| match &n.generation {
                        Some(g) => SlotNow::Generation(g.clone()),
                        None => SlotNow::Resource(n.resource.clone()),
                    }),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The slots, read under one lock of [`HEAP_SLOTS`], with [`SLOTS_EPOCH`] then.
pub(super) fn slots_snapshot() -> (SlotsSeen, u64) {
    let guard = heap_slots();
    let epoch = SLOTS_EPOCH.load(Ordering::Relaxed);
    (read_slots(guard.as_ref()), epoch)
}

/// The final pass of [`heap_structures`]: under MAP (read) and then [`HEAP_SLOTS`], each once,
/// `slots` (read at `epoch`) is read again if a slot changed since ([`SLOTS_EPOCH`] moved: a
/// concurrent [`show`] installed or retargeted one, a remake published), so what the dispatch
/// keeps and the titles whose readers it keeps are the registry's as this pass sees it; then
/// every distinct title's readers ([`readers_into`]) are appended to `held`. What the slots
/// showed before a read again is returned, to be dropped by the caller with no lock held.
pub(super) fn slot_owners(
    slots: &mut SlotsSeen,
    epoch: u64,
    held: &mut smallvec::SmallVec<[Arc<Generation>; 16]>,
) -> SlotsSeen {
    let guard = map_read();
    let heap = heap_slots();
    let retired = if SLOTS_EPOCH.load(Ordering::Relaxed) == epoch {
        SlotsSeen::new()
    } else {
        std::mem::replace(slots, read_slots(heap.as_ref()))
    };
    if let Some(m) = guard.as_ref() {
        let mut titles = Titles::default();
        for slot in slots.iter() {
            titles.insert(slot.title);
        }
        let built = heap.as_ref().map(|h| &h.built);
        for title in titles.iter() {
            if let Some(s) = m.get(&title).filter(|s| s.top) {
                let g = built.and_then(|b| b.get(&title)).and_then(|shown| shown.generation.as_ref());
                readers_into(s, g, held);
            }
        }
    }
    retired
}

/// At a bind of a program that picks structures from the view heap (`shader_replace`, a
/// `.views` file's `heap` line) on `list`: the slots made before the host side was ready are
/// made, and the list keeps what every slot shows and the structure at its title address now
/// (an in-place rebuild changes what a top level holds). False before [`Ready`] is made: the
/// dispatch is dropped (counted for `hash`).
pub(crate) fn heap_structures(list: &HostList, hash: &str) -> bool {
    if made().is_none() {
        count(hash, P_DROPPED);
        return false;
    }
    list.note_rt_read();
    H[H_DISPATCHES].fetch_add(1, Ordering::Relaxed);
    // One lock for the slots: what each shows, and the epoch it was read at.
    let (mut slots, mut epoch) = slots_snapshot();
    // A slot the title wrote with another view since is let go of here. The title writes
    // its descriptor records in its own memory (and copies them whole), so this is asked of
    // the records on every dispatch: no write of theirs reaches this module.
    let mut stale: smallvec::SmallVec<[(u64, u64); 4]> = smallvec::SmallVec::new();
    let mut unmade: Vec<(u64, u64)> = Vec::new();
    for slot in &slots {
        if crate::descriptor::structure_view_at(slot.handle) != Some(slot.title) {
            stale.push((slot.handle, slot.title));
        } else if slot.now.is_none() {
            unmade.push((slot.handle, slot.title));
        }
    }
    if !stale.is_empty() || !unmade.is_empty() {
        // The cold path: slots let go of or made again, then read again if
        // anything changed them since the snapshot.
        remove_stale(&stale);
        if !unmade.is_empty() {
            refresh_handles(unmade);
        }
        if SLOTS_EPOCH.load(Ordering::Relaxed) != epoch {
            (slots, epoch) = slots_snapshot();
        }
    }
    // MAP once, then HEAP_SLOTS once: the slots checked against the epoch
    // again (on every path), and every distinct title's readers. What they
    // give is kept, and what a read again replaced dropped, after both are
    // let go of.
    let mut held: smallvec::SmallVec<[Arc<Generation>; 16]> = smallvec::SmallVec::new();
    let retired = slot_owners(&mut slots, epoch, &mut held);
    drop(retired);
    let shown = slots.iter().filter(|slot| slot.now.is_some()).count();
    for slot in slots {
        match slot.now {
            Some(SlotNow::Generation(g)) => keep_generation(list, g),
            Some(SlotNow::Resource(r)) => list.keep(&r),
            None => {}
        }
    }
    for g in held {
        keep_generation(list, g);
    }
    if shown == 0 {
        H[H_NONE_SHOWN].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                hash,
                "host ray tracing: a program that picks structures from the view heap is dispatched while no heap slot \
                 shows a structure: a slot its records name holds no structure view of the layer's"
            );
        });
    }
    true
}

/// The slots showing a host top level and the empty one, and the [`H`] counts.
#[cfg(feature = "diagnostics")]
pub(super) fn heap_counts() -> [u64; 7] {
    let (mut host, mut empty) = (0u64, 0u64);
    let empty_gpu = made().map(|r| r.empty_gpu);
    if let Some(s) = heap_slots().as_ref() {
        for (_, now) in s.by_handle.values() {
            match now {
                Some(n) if Some(n.gpu) == empty_gpu => empty += 1,
                Some(_) => host += 1,
                None => {}
            }
        }
    }
    let h = |i: usize| H[i].load(Ordering::Relaxed);
    [host, empty, h(H_RETIRED), h(H_RUN), h(H_UNREADY), h(H_DISPATCHES), h(H_NONE_SHOWN)]
}

/// The pool's address ([`SLOT_POOL`]); `None` before [`Ready`] is made.
pub(crate) fn pool() -> Option<u64> {
    opt::pool_asked();
    Some(made()?.copies.gpu)
}

/// The host address of the sites' counters (`larp_shader::emit::sites::SLOT_RT_COUNTS`).
pub(crate) fn counters() -> Option<u64> {
    made().map(|r| r.counts_gpu)
}

/// A listed program bound with its walks (its translation without queries).
pub(crate) fn walks_bound(hash: &str) {
    count(hash, P_WALKS_BOUND);
    if opt::said_here(opt::SAID_BOUND, hash) {
        return;
    }
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|h| h == hash) {
        said.push(hash.to_owned());
        tracing::warn!(hash, "host ray tracing: a program with query sites runs with its walks (its translation says why)");
    }
}

/// A program that reads title memory by address and traces no host structure is bound for a
/// dispatch: one of the title's programs with a node test that is neither in the site table
/// nor replaced, whose walks read title memory where nothing
/// builds a structure. The first of each program is said once; diagnostics builds count the
/// dispatches by program for the report.
///
/// False: the dispatch is dropped ([`drop_unbuilt`]). Its walks read node memory that no
/// build ever writes in the console's layout (the host builds its own structures, and under
/// `LARP_RT=off` nothing builds at all). Its effect is lost either way: what it would have
/// traced is not there.
pub(crate) fn walks_unbuilt(hash: &str) -> bool {
    let run = !drop_unbuilt();
    if !cfg!(feature = "diagnostics") && opt::said_here(opt::SAID_UNBUILT, hash) {
        return run;
    }
    if !run {
        dropped_unbuilt(hash, 0, "its walks of the console's structures, which nothing builds");
    } else {
        static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.iter().any(|h| h == hash) {
            said.push(hash.to_owned());
            tracing::warn!(
                hash,
                "host ray tracing: a program runs with its walks of the console's structures, which nothing builds"
            );
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let mut u = UNBUILT.lock().unwrap_or_else(|e| e.into_inner());
        match u.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1 += 1,
            None => u.push((hash.to_owned(), 1)),
        }
    }
    run
}

/// [`walks_unbuilt`]'s dispatches since the last report: program, count.
#[cfg(feature = "diagnostics")]
pub(super) static UNBUILT: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());

// ---- the hooks ----

/// Reads a `T` of title memory (VEH-guarded in-place copy first to avoid
/// `ReadProcessMemory` kernel transitions in hot RT build jobs).
#[inline]
pub(super) fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes; `copy_known` is VEH-guarded.
    if crate::perf_flags::rt_fast_read()
        && crate::safecopy::copy_known(at as *const u8, (&raw mut v).cast::<u8>(), size_of::<T>())
    {
        return Some(v);
    }
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_into(at as *const u8, bytes).then_some(v)
}

/// One structure of a call, as the host builds it.
pub(super) struct Job {
    pub(super) dest: u64,
    pub(super) top: bool,
    pub(super) flags: u32,
    pub(super) count: u32,
    /// Bottom level: the geometry descriptions (host addresses).
    pub(super) geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// Bottom level: packed index buffers to decode (geometry, source, triangles, corner swap, ib bytes).
    pub(super) decodes: Vec<(usize, (u64, u64), u32, bool, u32)>,
    /// Bottom level: quantised positions (vertex format 16) to decode (geometry, source of the
    /// header and vertices, vertices, stride).
    pub(super) positions: Vec<(usize, (u64, u64), u32, u32)>,
    /// Bottom level: each geometry's 3x4 transform (geometry, title address, its 48 bytes as
    /// read at the call), put in the list's upload memory where the build reads it
    /// ([`place_transforms`]). The title writes a transform only where it makes the record
    /// that holds it (`rt_MakeBvhRecord_Prebuild`, `rt_make_blob_bvh_record`,
    /// `rt_bvh_record_copy`), before it hands the record to the call, in memory of the
    /// coherent heap no object holds; nothing on the GPU but the builder reads it.
    pub(super) transforms: Vec<(usize, u64, [u32; 12])>,
    /// Top level: the title's instance array (host address, its bias from 16 bytes).
    pub(super) instances: Option<(u64, u32)>,
    /// Top level: the title address of its instance array (0: none), read for
    /// the instances' active set of a refit ([`instance_activity`]).
    pub(super) instance_at: u64,
    /// Top level: its instance array's range ([`instance_array`]).
    pub(super) array: Option<Arc<Range>>,
    /// The host's sizes of the structure, built in full ([`size_job`]).
    pub(super) info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO,
    /// The same layout signature is used at placement and when recording.
    pub(super) geom_sig: u64,
    /// Rehydrates and oversized bottom levels use a slab. Other builds
    /// retain the exact range checked by [`placed`] until recording.
    pub(super) placement: Placement,
    /// Decided atomically with the write claim, before taking a snapshot.
    pub(super) reuse_slab: bool,
    /// A build's: its range of the title's scratch buffer, the host address and the bytes
    /// ([`title_scratch`]). `None` for rehydrates and for full builds of the
    /// layer's making in a short range, which use the layer's own packed scratch.
    pub(super) scratch: Option<(u64, u64)>,
    /// Resource validated alongside the title GPU address, before any redirection.
    pub(super) scratch_buffer: Option<ID3D12Resource>,
    /// Where the title asks for the structure's compacted size (its post-build
    /// descriptions' destinations).
    pub(super) posts: Vec<u64>,
    /// Top level: the title's instance descriptions as read at the call, for the report.
    #[cfg(feature = "diagnostics")]
    pub(super) described: Vec<[u32; 16]>,
    /// Bottom level: where each geometry's triangles are in title memory, for the report.
    #[cfg(feature = "diagnostics")]
    pub(super) sources: Vec<Source>,
}
