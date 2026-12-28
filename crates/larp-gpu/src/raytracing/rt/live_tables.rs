//! The table of live structures the shaders walk.

use super::*;

/// One bucket's part of a [`Live`], the same for every list.
pub(super) struct LiveChunk {
    pub(super) table: Vec<u64>,
    pub(super) offsets: Vec<u32>,
    pub(super) holds: Arc<Holds>,
}

/// The kept parts. Lock order: [`MAP`] before this (marks are made under the
/// map's write lock, parts read under its read lock).
#[derive(Default)]
pub(super) struct LiveChunks {
    /// Whether `chunks` follow the map: when not, every bucket is made again.
    pub(super) primed: bool,
    pub(super) chunks: BTreeMap<u64, Arc<LiveChunk>>,
    /// Buckets changed since their part was made.
    pub(super) dirty: std::collections::BTreeSet<u64>,
    /// Buckets whose entries differ by list (a pending writer of a bottom
    /// level that differs from the submitted one): never kept, made for
    /// every call until they no longer differ.
    pub(super) volatile: std::collections::BTreeSet<u64>,
    /// Parts of buckets marked since, out of `chunks` at once (they may hold
    /// the leases and spans of structures that changed): dropped at the next
    /// point no lock is held ([`drop_evicted_parts`]).
    pub(super) evicted: Vec<Arc<LiveChunk>>,
}

impl LiveChunks {
    pub(super) const fn new() -> Self {
        Self {
            primed: false,
            chunks: BTreeMap::new(),
            dirty: std::collections::BTreeSet::new(),
            volatile: std::collections::BTreeSet::new(),
            evicted: Vec::new(),
        }
    }

    /// Marks the bucket of `at` changed.
    pub(super) fn mark(&mut self, at: u64) {
        if self.primed {
            let bucket = at >> LIVE_CHUNK_SHIFT;
            if self.dirty.insert(bucket) && let Some(old) = self.chunks.remove(&bucket) {
                self.evicted.push(old);
            }
        }
    }

    /// Forgets every part (made again from the map at the next use): the
    /// parts, to be dropped with no lock held.
    pub(super) fn reset(&mut self) -> Vec<Arc<LiveChunk>> {
        self.primed = false;
        self.dirty.clear();
        self.volatile.clear();
        let mut old = std::mem::take(&mut self.evicted);
        old.extend(std::mem::take(&mut self.chunks).into_values());
        old
    }

    /// The buckets to make again now: every one of `names` when not primed,
    /// else the dirty and the volatile ones, in order.
    pub(super) fn due(&mut self, names: impl Iterator<Item = u64>) -> Vec<u64> {
        if !self.primed {
            self.primed = true;
            self.dirty.clear();
            self.volatile.clear();
            let mut due: Vec<u64> = names.map(|n| n >> LIVE_CHUNK_SHIFT).collect();
            due.dedup();
            // Buckets whose parts are kept but hold no name now go too.
            due.extend(self.chunks.keys().copied());
            due.sort_unstable();
            due.dedup();
            return due;
        }
        // Both sets are already ordered. A pending writer may also have
        // dirtied its bucket since the last list-specific snapshot.
        let dirty = std::mem::take(&mut self.dirty);
        dirty.union(&self.volatile).copied().collect()
    }

    /// Keeps `part`, just made for `bucket`, if it is the same for every
    /// list. The part let go, if any, is pushed to `let_go`; a volatile part
    /// is returned for this call alone.
    pub(super) fn settle(&mut self, bucket: u64, part: LivePart, let_go: &mut Vec<Arc<LiveChunk>>) -> Option<LivePart> {
        if part.scoped {
            self.volatile.insert(bucket);
            let_go.extend(self.chunks.remove(&bucket));
            return Some(part);
        }
        self.volatile.remove(&bucket);
        let old = if part.offsets.is_empty() {
            self.chunks.remove(&bucket)
        } else {
            let LivePart { table, offsets, holds, .. } = part;
            self.chunks.insert(bucket, Arc::new(LiveChunk { table, offsets, holds: Arc::new(holds) }))
        };
        let_go.extend(old);
        None
    }
}

pub(super) static LIVE_CHUNKS: Mutex<LiveChunks> = Mutex::new(LiveChunks::new());

pub(super) fn live_chunks() -> std::sync::MutexGuard<'static, LiveChunks> {
    LIVE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Marks the bucket of `at` changed (under [`MAP`]'s write lock).
pub(super) fn mark_live_dirty(at: u64) {
    if !crate::perf_flags::rt_live_chunked() {
        return;
    }
    live_chunks().mark(at);
}

/// Drops the parts evicted by marks. Never under [`MAP`]'s lock (a part can
/// hold the last reference to a lease or a span): called by the functions
/// that marked, once they let the map go.
pub(super) fn drop_evicted_parts() {
    if !crate::perf_flags::rt_live_chunked() {
        return;
    }
    let old = remove_obsolete_live_chunks(&mut live_chunks());
    drop(old);
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
/// `mark` already unlinks each dirty bucket under MAP. Drain those chunks in
/// O(1) without rescanning dirty keys or consuming the next assembly's work.
/// A full invalidation drains every part in [`LiveChunks::reset`].
pub(super) fn remove_obsolete_live_chunks(c: &mut LiveChunks) -> Vec<Arc<LiveChunk>> {
    std::mem::take(&mut c.evicted)
}

/// What [`live_with`] reads of some of the map's entries for `list`.
#[derive(Default)]
pub(super) struct LivePart {
    /// Some entry differs by list ([`Live::list`]).
    pub(super) scoped: bool,
    pub(super) table: Vec<u64>,
    pub(super) offsets: Vec<u32>,
    pub(super) holds: Holds,
    /// Rows reserved for a foreign first build. Only in list-scoped parts.
    pub(super) pending: Vec<PendingRow>,
    #[cfg(feature = "diagnostics")]
    pub(super) foreign_pending: Vec<u64>,
}

/// A row of a [`Live`] reserved for another recording's pending bottom level: the row, and
/// that generation's build and allocation ([`row_stands`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingRow {
    pub(super) row: usize,
    pub(super) build: u64,
    pub(super) allocation: u64,
}

impl LivePart {
    /// The bottom levels of `entries` as `list` sees them.
    pub(super) fn collect<'a>(entries: impl Iterator<Item = (&'a u64, &'a Versions)>, list: u64, cap: usize) -> LivePart {
        let mut part = LivePart {
            table: Vec::with_capacity(cap * 2),
            offsets: Vec::with_capacity(cap),
            holds: Holds { buffers: Vec::with_capacity(32), ranges: Vec::with_capacity(cap), ..Holds::default() },
            ..LivePart::default()
        };
        let mut seen_bufs = opt::LiveBuffers::default();
        // Single pass directly into output vectors, deduplicating slab
        // ID3D12Resources by raw COM pointer BEFORE cloning (avoids thousands
        // of redundant COM AddRef/Release + Arc refcount bounces per BLAS update).
        for (&a, versions) in entries {
            if !part.scoped && !versions.pending.is_empty() {
                let submitted = versions.submitted.as_ref().and_then(|g| bottom(g));
                part.scoped = versions.pending.iter().any(|g| bottom(g) != submitted);
            }
            let s = match versions.for_list(list) {
                Some(g) if !g.top => g,
                Some(_) => continue,
                None => {
                    let Some(g) = versions.pending.last().filter(|g| !g.top) else { continue };
                    #[cfg(feature = "diagnostics")]
                    part.foreign_pending.push(a);
                    // Reserve the sorted row and pin its exact resources like
                    // every other row. Never predict the active set of a refit.
                    if tl_refit_every().is_some() {
                        continue;
                    }
                    debug_assert!(part.scoped && g.list != list);
                    part.pending.push(PendingRow { row: part.offsets.len(), build: g.build, allocation: g.allocation });
                    g
                }
            };
            part.table.push(a);
            part.table.push(s.gpu);
            part.offsets.push(s.range.as_ref().map_or(NONE, |r| r.at as u32));
            let h = &mut part.holds;
            if seen_bufs.first(s.resource.as_raw() as usize) {
                h.buffers.push(s.resource.clone());
            }
            if let Some(r) = &s.range {
                h.ranges.push(r.clone());
            }
            // Leases (prebuilt levels) and spans (reserved blocks) are each a
            // part of the levels: grown as found, not sized for every entry.
            if let Some(l) = &s.lease {
                h.leases.push(l.clone());
            }
            if let Some(sp) = &s.span {
                h.spans.push(sp.clone());
            }
        }
        part
    }
}

/// [`live_with`]'s read of the map in kept 4 MiB parts: only the buckets
/// changed since (and those that differ by list) are read. Parts replaced go
/// to `let_go`, to be dropped with no lock held.
pub(super) fn live_chunked(m: &Structures, list: u64, let_go: &mut Vec<Arc<LiveChunk>>) -> LivePart {
    live_chunked_in(&mut live_chunks(), m, let_go, |entries| LivePart::collect(entries, list, 0))
}

/// [`live_chunked`] over the memo `c` and any map, each bucket's entries read
/// by `collect`.
pub(super) fn live_chunked_in<T>(
    c: &mut LiveChunks,
    m: &BTreeMap<u64, T>,
    let_go: &mut Vec<Arc<LiveChunk>>,
    mut collect: impl FnMut(std::collections::btree_map::Range<'_, u64, T>) -> LivePart,
) -> LivePart {
    let_go.append(&mut c.evicted);
    let due = c.due(m.keys().copied());
    let mut fresh: Vec<(u64, LivePart)> = Vec::new();
    for bucket in due {
        let lo = bucket << LIVE_CHUNK_SHIFT;
        let entries = match bucket.checked_add(1).and_then(|b| b.checked_mul(1 << LIVE_CHUNK_SHIFT)) {
            Some(hi) => m.range(lo..hi),
            None => m.range(lo..),
        };
        if let Some(part) = c.settle(bucket, collect(entries), let_go) {
            fresh.push((bucket, part));
        }
    }
    assemble_parts(&c.chunks, fresh)
}

/// The kept parts and this call's volatile ones (`fresh`, in bucket order, in
/// no bucket of `kept`), concatenated in bucket order: the table sorted by
/// name as each part is.
pub(super) fn assemble_parts(kept: &BTreeMap<u64, Arc<LiveChunk>>, fresh: Vec<(u64, LivePart)>) -> LivePart {
    let words: usize = kept.values().map(|k| k.offsets.len()).sum::<usize>()
        + fresh.iter().map(|(_, p)| p.offsets.len()).sum::<usize>();
    let mut out = LivePart {
        scoped: !fresh.is_empty(),
        table: Vec::with_capacity(words * 2),
        offsets: Vec::with_capacity(words),
        holds: Holds { chunks: Vec::with_capacity(kept.len() + fresh.len()), ..Holds::default() },
        ..LivePart::default()
    };
    let mut fresh = fresh.into_iter().peekable();
    for (&bucket, chunk) in kept {
        while let Some((_, part)) = fresh.next_if(|(b, _)| *b < bucket) {
            out.append_part(part);
        }
        out.table.extend_from_slice(&chunk.table);
        out.offsets.extend_from_slice(&chunk.offsets);
        out.holds.chunks.push(chunk.holds.clone());
    }
    for (_, part) in fresh {
        out.append_part(part);
    }
    out
}

impl LivePart {
    pub(super) fn append_part(&mut self, part: LivePart) {
        let base = self.offsets.len();
        self.pending.extend(part.pending.into_iter().map(|p| PendingRow { row: base + p.row, ..p }));
        self.table.extend_from_slice(&part.table);
        self.offsets.extend_from_slice(&part.offsets);
        #[cfg(feature = "diagnostics")]
        self.foreign_pending.extend_from_slice(&part.foreign_pending);
        self.holds.chunks.push(Arc::new(part.holds));
    }
}

/// What the instance pass reads of a bottom level, with the chunks of its span (what a top
/// level built over it holds of its memory); `None` for a top level.
#[allow(clippy::type_complexity)]
pub(super) fn bottom(s: &Structure) -> Option<(u64, usize, usize, Option<(u64, u32, u32)>)> {
    use windows::core::Interface;
    (!s.top).then(|| {
        (
            s.gpu,
            s.resource.as_raw() as usize,
            s.range.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize),
            s.span.as_ref().map(|p| p.chunks()),
        )
    })
}

/// MAP precedes HEAP_SLOTS and COPY_ACCESS. Never call a command list,
/// retire, release a lease or remake a descriptor under these locks.
pub(super) struct Displaced {
    pub(super) versions: Versions,
    pub(super) _shown: Vec<Shown>,
}

pub(super) fn gone(m: &mut Structures, at: u64) -> Option<Displaced> {
    let versions = m.remove(&at)?;
    Some(displace(&mut m.uncompacted, at, versions))
}

/// Detach the whole interval in one ordered walk. Keep the index and the
/// visibility changes atomic with removal. Drop the owners after MAP.
pub(super) fn gone_range(from: u64, last: u64) -> Vec<(u64, Displaced)> {
    let mut guard = map();
    let Some(Structures { by_name, uncompacted, .. }) = guard.as_mut() else { return Vec::new() };
    by_name.extract_if(from..=last, |_, _| true)
        .map(|(at, versions)| (at, displace(uncompacted, at, versions)))
        .collect()
}

pub(super) fn displace(names: &mut BTreeSet<u64>, at: u64, versions: Versions) -> Displaced {
    change_uncompacted(names, at, versions.submitted.as_deref(), None);
    if versions.readers().any(|g| !g.top) {
        bottoms_changed(at);
        ENDED_BOTTOMS.fetch_add(1, Ordering::Release);
    }
    let mut shown = Vec::new();
    if versions.submitted.as_ref().is_some_and(|g| g.top) {
        unshow(at, &mut shown);
    }
    Displaced { versions, _shown: shown }
}

pub(super) fn unshow(at: u64, shown: &mut Vec<Shown>) {
    if let Some(s) = heap_slots_mut().as_mut() {
        if let Some(old) = s.built.remove(&at) {
            shown.push(old);
        }
        for (title, now) in s.by_handle.values_mut() {
            if *title == at
                && let Some(old) = now.take()
            {
                shown.push(old);
            }
        }
    }
}

pub(super) fn current(at: u64) -> Option<Arc<Generation>> {
    map_read().as_ref()?.get(&at)?.latest().cloned()
}

/// The generation `list` may build on at `at` ([`Versions::for_list`]: its own newest pending
/// writer, else the submitted one) and the map's newest build id there ([`Versions::latest`],
/// what [`still_previous`] checks a build against), under one read lock.
///
/// A refit takes its source from the first only: another list's pending writer may never run,
/// or run after this one, so updating from it reads a structure not built yet. With no
/// list-visible source the refit becomes a full build ([`resolved_build_flags`]).
/// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
pub(super) fn current_for_list(at: u64, list: u64) -> (Option<Arc<Generation>>, Option<u64>) {
    let guard = map_read();
    let Some(v) = guard.as_ref().and_then(|m| m.get(&at)) else {
        return (None, None);
    };
    (v.for_list(list).cloned(), v.latest().map(|g| g.build))
}

/// A placement or copy can fail after consulting the title or driver.
/// Only invalidate the allocation we sized against, never a concurrent replacement.
#[track_caller]
pub(super) fn discard_previous(at: u64, previous: Option<&Arc<Generation>>) {
    let line = std::panic::Location::caller().line();
    crate::rtmiss::note(at, "a build given up; line", line.into());
    let Some(previous) = previous else { return };
    let old = {
        let mut guard = map();
        let Some(m) = guard.as_mut() else { return };
        if m.get(&at).is_none_or(|s| s.build != previous.build) {
            return;
        }
        gone(m, at)
    };
    drop_evicted_parts();
    ended(at, old);
}

#[track_caller]
pub(super) fn discard(at: u64) {
    crate::rtmiss::note(at, "let go; line", std::panic::Location::caller().line().into());
    let old = map().as_mut().and_then(|m| gone(m, at));
    drop_evicted_parts();
    ended(at, old);
}

/// A batch is captured by a list's submission step, not by MAP. Clearing
/// an unsubmitted list drops the step and rolls back only its own builds.
/// The same batch keeps every writer and its input alive up to list reset.
#[derive(Default)]
pub(super) struct Recordings {
    pub(super) writes: Vec<(u64, Arc<Generation>)>,
    pub(super) prior: Vec<Arc<Generation>>,
    pub(super) transient: Option<CountedBytes>,
    pub(super) submitted: std::sync::atomic::AtomicBool,
}

impl Recordings {
    /// The recording's [`Generation::kind`], for the list's claim ([`ListAccess::recorded`]).
    pub(super) fn put(&mut self, m: &mut Structures, at: u64, list: u64, data: Structure) -> u64 {
        let old = m.get(&at);
        // A pending first build's identity can change without moving its
        // backing. Refresh even list-scoped cached rows in that case (#3699).
        let changed = (!data.top && old.is_none_or(|s| s.submitted.is_none()))
            || old.and_then(|s| s.for_list(list)).and_then(|g| bottom(g)) != bottom(&data);
        let replacement = old.is_some_and(|s| {
            s.top != data.top
                || s.gpu != data.gpu
                || s.resource != data.resource
                || s.lease.as_ref().map(Arc::as_ptr) != data.lease.as_ref().map(Arc::as_ptr)
        });
        let alike = !replacement && old.is_some_and(|s| s.alike(&data));
        if let Some(s) = old {
            self.prior.extend(s.readers().cloned());
        }
        let g = m.entry(at).or_insert_with(Versions::new).record_alike(data, replacement, alike, list);
        let kind = g.kind;
        crate::rtmiss::note(at, if replacement { "recorded anew on list" } else { "recorded on list" }, list);
        self.writes.push((at, g));
        if changed {
            bottoms_changed(at);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.remove(&at));
        kind
    }

    pub(super) fn attach(self, list: &HostList) {
        list.defer_host(move || self.submit());
    }

    pub(super) fn submit(&self) {
        let replay = self.submitted.swap(true, Ordering::Relaxed);
        let mut old = Vec::with_capacity(self.writes.len());
        let mut shown = Vec::new();
        let mut remakes = Vec::new();
        {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            for (dest, g) in &self.writes {
                let Some(s) = m.get_mut(dest) else {
                    crate::rtmiss::note(*dest, "submitted, but let go before; list", g.list);
                    continue;
                };
                // Submission changes the default for foreign lists and may also
                // remove pending writers from superseded allocations.
                let changed = s.submitted.as_ref().and_then(|p| bottom(p)) != bottom(g)
                    || s.pending.iter().any(|p| p.allocation < g.allocation && bottom(p) != bottom(g));
                let Some((submission, previous)) = s.submit(g, replay) else {
                    crate::rtmiss::note(*dest, "submitted, but not pending; list", g.list);
                    continue;
                };
                crate::rtmiss::note(*dest, "submitted from list", g.list);
                change_uncompacted(&mut m.uncompacted, *dest, previous.as_deref(), Some(g));
                if previous.as_ref().is_some_and(|p| p.top && p.allocation != g.allocation) {
                    unshow(*dest, &mut shown);
                }
                if !g.top && previous.as_ref().is_none_or(|p| p.top) {
                    m.arrivals.note(BOTTOMS.load(Ordering::Relaxed) + 1, *dest, g.allocation);
                }
                old.extend(previous);
                if changed {
                    bottoms_changed(*dest);
                }
                if g.top {
                    remakes.push(Remake { dest: *dest, generation: g.clone(), submission });
                }
            }
        }
        drop_evicted_parts();
        // STARTED includes this submission. Retiring here covers readers
        // submitted after recording and before this writer actually ran.
        if !old.is_empty() || !shown.is_empty() {
            crate::host::retire((old, shown));
        }
        if !remakes.is_empty() {
            H[H_RETIRED].fetch_add(remakes.len() as u64, Ordering::Relaxed);
            crate::host::retire(remakes);
        }
    }
}

impl Drop for Recordings {
    fn drop(&mut self) {
        if !self.submitted.load(Ordering::Relaxed) && !self.writes.is_empty() {
            {
                let mut guard = map();
                let Some(m) = guard.as_mut() else { return };
                for (at, g) in self.writes.iter().rev() {
                    let Some(s) = m.get_mut(at) else { continue };
                    let before = s.for_list(g.list).and_then(|p| bottom(p));
                    // self.writes still owns the removed generation.
                    if s.take_pending(g).is_none() {
                        continue;
                    }
                    crate::rtmiss::note(*at, "recording dropped unsubmitted; list", g.list);
                    if s.latest().is_none() {
                        m.remove(at);
                        if before.is_some() {
                            ENDED_BOTTOMS.fetch_add(1, Ordering::Release);
                        }
                    }
                    if (!g.top && m.get(at).is_none_or(|v| v.submitted.is_none()))
                        || before != m.get(at).and_then(|v| v.for_list(g.list)).and_then(|p| bottom(p))
                    {
                        bottoms_changed(*at);
                    }
                }
            }
            drop_evicted_parts();
        }
    }
}

/// Byte layout of the packed GPU buffer holding a [`Live`] snapshot's `(table, offsets)`
/// arrays: `(offsets_byte_offset, total_buffer_bytes)` (#1444).
pub(super) fn live_table_layout(table_words: usize, offset_words: usize) -> (u64, u64) {
    let table_bytes = (table_words as u64 * 8).max(16);
    let offsets_at = table_bytes.next_multiple_of(256);
    let offsets_bytes = (offset_words as u64 * 4).max(16);
    let total = (offsets_at + offsets_bytes).next_multiple_of(256);
    (offsets_at, total)
}

/// Minimum size of a bump-suballocated GPU slab holding [`LiveGpu`] snapshots (2 MiB).
pub(super) const LIVE_SLAB_MIN: u64 = 2 << 20;

/// Append-only CPU-visible GPU slab for [`Live`] table/offset snapshots (#1444).
/// Placed in CPU-visible VRAM (`card_mapped_buffer`) when available so `INSTANCES`
/// binary-searches `table` in VRAM instead of across PCIe, with upload-buffer fallback.
pub(super) struct LiveSlab {
    pub(super) resource: Option<ID3D12Resource>,
    pub(super) data: *mut u8,
    pub(super) gpu: u64,
    pub(super) cap: u64,
    pub(super) bytes: Option<CountedBytes>,
}
// SAFETY: D3D12 resources are free-threaded; each caller writes only its own disjoint slice.
unsafe impl Send for LiveSlab {}
// SAFETY: as above.
unsafe impl Sync for LiveSlab {}

impl Drop for LiveSlab {
    fn drop(&mut self) {
        if let Some(resource) = self.resource.take() {
            let spare = SpareLive { resource, data: self.data as usize, gpu: self.gpu };
            crate::host::retire(RestingLive { slab: Some(spare), cap: self.cap, bytes: self.bytes.take() });
        }
    }
}

/// A slab of [`LIVE_SLAB_MIN`] bytes no snapshot uses and no submission reads.
pub(super) struct SpareLive {
    pub(super) resource: ID3D12Resource,
    pub(super) data: usize,
    pub(super) gpu: u64,
}

/// Spare slabs kept, for the next snapshots: the tables of a drive fill one
/// every few frames, and a buffer made for each stops the threads that ask
/// the driver for memory at the same time.
pub(super) static SPARE_LIVE: Mutex<Vec<SpareLive>> = Mutex::new(Vec::new());
pub(super) const SPARE_LIVE_MOST: usize = 8;

/// A slab the submissions sent so far may still read (`crate::host::retire`
/// drops it once they ran): spare from then on.
pub(super) struct RestingLive {
    pub(super) slab: Option<SpareLive>,
    pub(super) cap: u64,
    pub(super) bytes: Option<CountedBytes>,
}

impl Drop for RestingLive {
    fn drop(&mut self) {
        drop(self.bytes.take());
        let Some(slab) = self.slab.take().filter(|_| self.cap == LIVE_SLAB_MIN) else { return };
        let mut spare = SPARE_LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < SPARE_LIVE_MOST {
            spare.push(slab);
        }
    }
}

pub(super) struct LiveSlabCursor {
    pub(super) slab: Arc<LiveSlab>,
    pub(super) used: u64,
}

pub(super) static LIVE_SLAB: Mutex<Option<LiveSlabCursor>> = Mutex::new(None);

/// GPU-side slice of a [`Live`] snapshot's `table` and `offsets` arrays inside a [`LiveSlab`].
pub(super) struct LiveGpu {
    pub(super) slab: Arc<LiveSlab>,
    pub(super) table_gpu: u64,
    pub(super) offsets_gpu: u64,
    pub(super) group_mask: u32,
}

pub(super) fn upload_live_tables(table: &[u64], offsets: &[u32]) -> Option<LiveGpu> {
    if !crate::perf_flags::rt_live_cache() {
        // Keep the scoped CPU snapshots and use per-list scratch for the GPU.
        return None;
    }
    // Put the optional lookup directly after the offsets. The per-list
    // fallback has no index and always uses the sorted table.
    let index = instance_index::build(table);
    let (offsets_at, total) = live_table_layout(table.len(), offsets.len() + index.len());
    let existing = {
        let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
        cur.as_mut().and_then(|c| {
            let end = c.used.checked_add(total)?;
            if end <= c.slab.cap {
                let at = c.used;
                c.used = end;
                Some((c.slab.clone(), at))
            } else {
                None
            }
        })
    };
    let (slab, slice_at) = match existing {
        Some(pair) => pair,
        None => {
            let host = host()?;
            let cap = total.max(LIVE_SLAB_MIN);
            let spare = (cap == LIVE_SLAB_MIN)
                .then(|| SPARE_LIVE.lock().unwrap_or_else(|e| e.into_inner()).pop())
                .flatten();
            let (resource, data, gpu) = match spare {
                Some(s) => (s.resource, s.data as *mut u8, s.gpu),
                None => {
                    let (resource, data) = host
                        .card_mapped_buffer(crate::hostmem::Pool::RayTracing, cap)
                        .or_else(|| host.upload_buffer(crate::hostmem::Pool::RayTracing, cap))?;
                    crate::host::name(&resource, || "host ray tracing: live bottom-level table slab".into());
                    // SAFETY: a live buffer.
                    let gpu = unsafe { resource.GetGPUVirtualAddress() };
                    (resource, data, gpu)
                }
            };
            let bytes = Some(CountedBytes::new(&LIVE_TABLES, cap));
            let slab = Arc::new(LiveSlab { resource: Some(resource), data, gpu, cap, bytes });
            let old = {
                let mut cur = LIVE_SLAB.lock().unwrap_or_else(|e| e.into_inner());
                cur.replace(LiveSlabCursor { slab: slab.clone(), used: total })
            };
            drop(old);
            (slab, 0)
        }
    };
    // SAFETY: `[slice_at, slice_at + total)` is exclusively carved inside `slab.data`.
    unsafe {
        let base_ptr = slab.data.add(slice_at as usize);
        if table.is_empty() {
            std::ptr::write_bytes(base_ptr, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), base_ptr, table.len() * 8);
        }
        let offsets_ptr = base_ptr.add(offsets_at as usize);
        if offsets.is_empty() {
            std::ptr::write_bytes(offsets_ptr, 0, 16);
        } else {
            std::ptr::copy_nonoverlapping(offsets.as_ptr().cast::<u8>(), offsets_ptr, offsets.len() * 4);
            std::ptr::copy_nonoverlapping(index.as_ptr().cast::<u8>(), offsets_ptr.add(offsets.len() * 4), index.len() * 4);
        }
    }
    // A different recording thread can immediately consume this WC upload.
    unsafe { std::arch::x86_64::_mm_sfence() };
    let base_gpu = slab.gpu + slice_at;
    Some(LiveGpu {
        slab, table_gpu: base_gpu, offsets_gpu: base_gpu + offsets_at,
        group_mask: instance_index::group_mask(&index),
    })
}

/// The bottom levels alive, as a top level's instance pass reads them: the table of (name,
/// card address) in the order of the names (the two equal for a structure the title
/// allocates; the pass puts a prebuilt one's card address in place of its title address),
/// beside each entry the pool offset of its copy, a cached GPU buffer holding both arrays,
/// what a top level built from the table holds ([`Holds`]), and the copies' ranges.
pub(super) struct Live {
    pub(super) epoch: u64,
    /// Shared across recordings only if pending writers cannot change any entry.
    pub(super) list: Option<u64>,
    pub(super) table: Vec<u64>,
    pub(super) offsets: Vec<u32>,
    // An unsubmitted BLAS in another recording may still be cancelled.
    // Diagnose these omissions against the snapshot, never a later MAP.
    #[cfg(feature = "diagnostics")]
    pub(super) foreign_pending: Vec<u64>,
    pub(super) entries: u32,
    pub(super) pending: Vec<PendingRow>,
    pub(super) resolved: std::sync::Once,
    pub(super) gpu: Option<LiveGpu>,
    pub(super) holds: Arc<Holds>,
    pub(super) ranges: Arc<Vec<Arc<Range>>>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Live {}
// SAFETY: as above.
unsafe impl Sync for Live {}

/// [`Live`]s made, for the report.
pub(super) static TABLES: AtomicU64 = AtomicU64::new(0);

/// Scoped [`Live`]s kept at once: one per list recording top levels while
/// bottom-level builds are pending, so concurrent lists do not evict each other.
pub(super) const LIVE_SCOPED: usize = 4;

/// The [`Live`]s made at one count of [`BOTTOMS`]: the one every list may
/// use, and those scoped to one list ([`Live::list`]). Entries of an older
/// count leave the cache on replacement or in [`trim_live_tables`].
pub(super) struct LiveCache<T> {
    pub(super) at: u64,
    pub(super) shared: Option<Arc<T>>,
    pub(super) scoped: [Option<(u64, Arc<T>)>; LIVE_SCOPED],
    /// The scoped entry to replace next when all are taken.
    pub(super) next: usize,
}

impl<T> LiveCache<T> {
    pub(super) const fn new() -> Self {
        Self { at: 0, shared: None, scoped: [const { None }; LIVE_SCOPED], next: 0 }
    }

    /// Detach obsolete shared and list-scoped tables together. Keep the
    /// generation floor so a late upload cannot repopulate the stale cache.
    pub(super) fn take_before(&mut self, cutoff: u64, current: u64) -> Option<Self> {
        if self.at >= cutoff || (self.shared.is_none() && self.scoped.iter().all(Option::is_none)) {
            return None;
        }
        Some(std::mem::replace(self, Self { at: current, ..Self::new() }))
    }

    /// The entry made at `at` that `list` may use.
    pub(super) fn get(&self, at: u64, list: u64) -> Option<Arc<T>> {
        if self.at != at {
            return None;
        }
        if let Some(shared) = &self.shared {
            return Some(shared.clone());
        }
        self.scoped.iter().flatten().find(|(id, _)| *id == list).map(|(_, live)| live.clone())
    }

    /// Keeps `live`, made at `at` (scoped to `scope`, if any). What it lets go
    /// of is returned, to be dropped with no lock held.
    pub(super) fn put(&mut self, at: u64, scope: Option<u64>, live: Arc<T>) -> Vec<Arc<T>> {
        let mut old = Vec::new();
        if self.at != at {
            if at < self.at {
                // Made from an older map than one kept: not kept.
                return old;
            }
            self.at = at;
            old.extend(self.shared.take());
            old.extend(self.scoped.iter_mut().filter_map(|e| e.take().map(|(_, l)| l)));
            self.next = 0;
        }
        match scope {
            None => old.extend(self.shared.replace(live)),
            Some(list) => {
                let i = self.scoped.iter().position(|e| e.as_ref().is_some_and(|(id, _)| *id == list))
                    .or_else(|| self.scoped.iter().position(Option::is_none))
                    .unwrap_or_else(|| {
                        let i = self.next;
                        self.next = (i + 1) % LIVE_SCOPED;
                        i
                    });
                old.extend(self.scoped[i].replace((list, live)).map(|(_, l)| l));
            }
        }
        old
    }
}

/// The [`Live`]s made last and the count of [`BOTTOMS`] they were made at.
pub(super) static LIVE: std::sync::RwLock<LiveCache<Live>> = std::sync::RwLock::new(LiveCache::new());

// VODKA v0.7.7 #2892 (658fe2e), GPL-3.0-or-later.
/// A change of bottom levels can be followed by a long gap with no top-level
/// builds. No list can reuse the old tables then, but the cache still holds
/// their position ranges, slab leases and sparse spans. Retire them only if
/// already obsolete at the previous sweep, letting normal rebuilds evict them.
pub(super) fn take_stale_tables<T>(
    cache: &std::sync::RwLock<LiveCache<T>>,
    current: u64,
    previous: &AtomicU64,
) -> Option<LiveCache<T>> {
    let cutoff = previous.swap(current, Ordering::Relaxed).min(current);
    // Skip a busy cache. In particular a rebuild can be uploading a table.
    cache.try_write().ok()?.take_before(cutoff, current)
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
/// A BLAS removal need not be followed by a TLAS build. Retire the old
/// snapshots on the first sweep, preserving clean chunks and reader holds.
/// Follow live_with's lock order and retry a busy cache on the next sweep.
pub(super) fn prune_obsolete_live() {
    static PRUNED: AtomicU64 = AtomicU64::new(0);
    if ENDED_BOTTOMS.load(Ordering::Acquire) == PRUNED.load(Ordering::Relaxed) {
        return;
    }
    let (old, parts) = {
        let Ok(mut live) = LIVE.try_write() else { return };
        let Ok(_map) = MAP.try_read() else { return };
        let Ok(mut chunks) = LIVE_CHUNKS.try_lock() else { return };
        let ended = ENDED_BOTTOMS.load(Ordering::Acquire);
        let current = BOTTOMS.load(Ordering::Acquire);
        let old = live.take_before(current, current);
        let parts = remove_obsolete_live_chunks(&mut chunks);
        PRUNED.store(ended, Ordering::Relaxed);
        (old, parts)
    };
    if old.is_some() || !parts.is_empty() {
        crate::host::retire((old, parts));
    }
}

/// Diagnostics (`crate::rtmiss`): what the map and the table made last hold at `name`.
#[cfg(not(feature = "diagnostics"))]
pub(super) fn missed_state(name: u64) -> String {
    let guard = map_read();
    let Some(m) = guard.as_ref() else { return "no map".into() };
    let held = match m.get(&name) {
        None => {
            let near = m.range(..name).next_back().map(|(at, v)| (name - at, v.size));
            format!("not in the map (the one before it is (bytes before, size) {near:?})")
        }
        Some(v) => format!(
            "in the map, top {}, submitted {:?}, pending {:?} (list, build)",
            v.top,
            v.submitted.as_ref().map(|g| (g.list, g.build)),
            v.pending.iter().map(|g| (g.list, g.build)).collect::<Vec<_>>(),
        ),
    };
    drop(guard);
    let live = live(0);
    let shown = live.table.as_chunks::<2>().0.binary_search_by_key(&name, |row| row[0]).is_ok();
    format!("{held}, {} the table made now", if shown { "in" } else { "NOT in" })
}

/// Once per host sweep. Retire outside the cache lock. Recordings and
/// standing top levels keep their own references to the resources they use.
pub(crate) fn trim_live_tables() {
    static PREVIOUS: AtomicU64 = AtomicU64::new(0);
    prune_obsolete_live();
    if let Some(old) = take_stale_tables(&LIVE, BOTTOMS.load(Ordering::Acquire), &PREVIOUS) {
        // The kept parts of the tables hold the same ranges, leases and
        // spans: they go with them (made again at the next use). Skip a
        // busy memo, as a busy cache.
        let parts = LIVE_CHUNKS.try_lock().ok().map(|mut c| c.reset());
        crate::host::retire((old, parts));
    }
    drop_evicted_parts();
    // Age the transient pools here too: they otherwise age only when a build
    // asks for a buffer, so a burst's buffers stayed pinned through a quiet
    // stretch after it (a dusk or night change of the streamed set).
    trim_transients();
    // Spare slabs and idle transient buffers are kept for the next burst
    // only while the card has room for them.
    if card_memory_tight() {
        trim_spare_slabs();
    } else {
        let stale = slabs().take_stale(crate::frame::current());
        retire_spares(stale, Vec::new());
    }
}

/// The bottom levels alive now ([`Live`]): one made while no bottom level changed since that
/// `list` may use, else made here (the map is locked for the reading of its entries only).
pub(super) fn live(list: u64) -> Arc<Live> {
    live_with(list, &LIVE, upload_live_tables)
}

pub(super) fn live_with(
    list: u64,
    cache: &std::sync::RwLock<LiveCache<Live>>,
    upload: impl FnOnce(&[u64], &[u32]) -> Option<LiveGpu>,
) -> Arc<Live> {
    let current = BOTTOMS.load(Ordering::Acquire);
    if let Some(live) = cache.read().unwrap_or_else(|e| e.into_inner()).get(current, list) {
        return live;
    }
    // Parts of LIVE_CHUNKS replaced, dropped with no lock held.
    let mut let_go: Vec<Arc<LiveChunk>> = Vec::new();
    let (at, mut part) = {
        let kept = cache.read().unwrap_or_else(|e| e.into_inner());
        let m = map_read();
        let at = BOTTOMS.load(Ordering::Acquire);
        if let Some(live) = kept.get(at, list) {
            return live;
        }
        let chunked = crate::perf_flags::rt_live_chunked();
        let part = match m.as_ref() {
            Some(m) if chunked => live_chunked(m, list, &mut let_go),
            Some(m) => LivePart::collect(m.iter(), list, m.len()),
            None => {
                if chunked {
                    let_go.extend(live_chunks().reset());
                }
                LivePart::default()
            }
        };
        (at, part)
    };
    let LivePart { scoped, ref table, ref offsets, .. } = part;
    let entries = (table.len() / 2) as u32;
    let gpu = upload(table, offsets);
    #[cfg(not(feature = "diagnostics"))]
    if gpu.is_some() && part.pending.is_empty() && tl_refit_every().is_none() && !crate::submitahead::on() {
        part.table = Vec::new();
        part.offsets = Vec::new();
    }
    // The flat read's copies of positions are the Live's own; a chunked
    // read holds them in its parts' holds.
    let ranges = std::mem::take(&mut part.holds.ranges);
    let live = Arc::new(Live {
        epoch: at,
        list: scoped.then_some(list),
        #[cfg(feature = "diagnostics")]
        foreign_pending: part.foreign_pending,
        table: part.table,
        offsets: part.offsets,
        entries,
        pending: part.pending,
        resolved: std::sync::Once::new(),
        gpu,
        ranges: Arc::new(ranges),
        holds: Arc::new(part.holds),
    });
    TABLES.fetch_add(1, Ordering::Relaxed);
    // Building the index, allocating a mapped slab and copying to it can
    // run concurrently with readers. If another worker won, use its
    // snapshot. put rejects an older epoch after a concurrent publication.
    let mut kept = cache.write().unwrap_or_else(|e| e.into_inner());
    if let Some(winner) = kept.get(at, list) {
        drop(kept);
        return winner;
    }
    let old = kept.put(at, live.list, live.clone());
    drop(kept);
    drop(old);
    drop(let_go);
    live
}
