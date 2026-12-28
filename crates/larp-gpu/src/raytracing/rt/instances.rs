//! The rows of a top level's instances, and what holds them.

use super::*;

/// The instances in a build call can use one immutable upload until the
/// BLAS map changes. Keep the snapshot alive so its identity cannot be
/// reused for a different table.
pub(super) fn instance_table<T, U: Clone>(
    cached: &mut Option<(Arc<T>, U)>,
    snapshot: &Arc<T>,
    upload: impl FnOnce(&Arc<T>) -> Option<U>,
) -> Option<U> {
    if let Some((old, addresses)) = cached
        && Arc::ptr_eq(old, snapshot)
    {
        return Some(addresses.clone());
    }
    let addresses = upload(snapshot)?;
    *cached = Some((snapshot.clone(), addresses.clone()));
    Some(addresses)
}

// A detached TLAS can finish translation before an earlier list even
// *records* its BLAS. No pending row exists then. Keep the main indexed
// table shared and immutable. Only a miss searches this small, private
// sorted supplement, finalized once in list order before native execution.
pub(super) const LATE_CAP: usize = 512;

#[derive(Default)]
pub(super) struct Arrivals(pub(super) std::collections::VecDeque<(u64, u64, u64)>);

impl Arrivals {
    pub(super) fn note(&mut self, epoch: u64, name: u64, allocation: u64) {
        if self.0.len() == LATE_CAP {
            self.0.pop_front();
        }
        self.0.push_back((epoch, name, allocation));
    }

    pub(super) fn absent<'a, T>(
        &self, epoch: u64, table: &[u64], map: &'a BTreeMap<u64, Versions<T>>,
    ) -> Vec<(u64, &'a Arc<Generation<T>>)> {
        let mut rows = Vec::new();
        for &(at, name, allocation) in self.0.iter().rev() {
            if at <= epoch {
                break;
            }
            // A reserved row has its own identity and cancellation rules.
            // Never let a recycled address bypass those via the supplement.
            let i = table.as_chunks::<2>().0.partition_point(|row| row[0] < name);
            if table.get(i * 2) == Some(&name) {
                continue;
            }
            if let Some(g) = map.get(&name).and_then(|v| v.submitted.as_ref())
                && g.allocation == allocation
            {
                rows.push((name, g));
            }
        }
        rows.sort_unstable_by_key(|r| r.0);
        rows.dedup_by_key(|r| r.0);
        rows
    }
}

#[derive(Clone)]
pub(super) struct InstanceUpload {
    pub(super) addresses: [u64; 3],
    pub(super) holds: Arc<Holds>,
}

pub(super) fn instance_upload(list: &HostList, live: &Arc<Live>) -> Option<InstanceUpload> {
    let [table, offsets] = upload_instance_table(list, live)?;
    // Refits require the exact activity set certified at record time.
    let enabled = crate::submitahead::on() && tl_refit_every().is_none();
    let bytes = if enabled { 4 + 20 * LATE_CAP } else { 4 };
    let (late, data) = list.scratch(bytes as u64)?;
    // SAFETY: a private list scratch allocation. Zero rows until first submit.
    unsafe { data.cast::<u32>().write_unaligned(0) };
    let addresses = [table, offsets, late];
    if !enabled {
        return Some(InstanceUpload { addresses, holds: live.holds.clone() });
    }
    let data = data as usize;
    let live = live.clone();
    let holds = Arc::new(Holds { chunks: vec![live.holds.clone()], ..Holds::default() });
    let owners = holds.clone();
    list.defer_host(move || {
        owners.late.get_or_init(|| {
            if BOTTOMS.load(Ordering::Acquire) == live.epoch {
                return Vec::new();
            }
            let guard = map_read();
            let Some(m) = guard.as_ref() else { return Vec::new() };
            let rows = m.arrivals.absent(live.epoch, &live.table, m);
            let mut keep = Vec::with_capacity(rows.len());
            for (name, g) in rows {
                if g.top {
                    continue;
                }
                let offset = g.range.as_ref().map_or(NONE, |r| r.at as u32);
                // SAFETY: at most LATE_CAP rows, each name, GPU VA and pool
                // offset take 20 bytes after the count. No GPU reader yet.
                unsafe {
                    let p = (data as *mut u8).add(4 + 20 * keep.len());
                    p.cast::<[u64; 2]>().write_unaligned([name, g.gpu]);
                    p.add(16).cast::<u32>().write_unaligned(offset);
                }
                keep.push(g.clone());
            }
            drop(guard);
            if !keep.is_empty() {
                // SAFETY: first dword of this recording's private slice.
                unsafe { (data as *mut u32).write_unaligned(keep.len() as u32) };
                unsafe { std::arch::x86_64::_mm_sfence() };
                C[C_LATE_ROWS].fetch_add(keep.len() as u64, Ordering::Relaxed);
            }
            keep
        });
    });
    Some(InstanceUpload { addresses, holds })
}

/// An earlier list in the submission may have committed a first BLAS
/// since recording. Retain exactly those rows (`stands`: the row's name,
/// card address as recorded, pool offset as recorded, and its reservation).
/// Replace an unresolved row
/// with a duplicate of its predecessor (zero at the beginning): this
/// preserves the sort, row indices, offsets and the immutable hash index.
/// A stale index hit still has to pass the full name comparison in INSTANCES.
pub(super) fn resolve_rows(
    table: &[u64], offsets: &[u32], pending: &[PendingRow],
    mut stands: impl FnMut(u64, u64, u32, &PendingRow) -> bool,
    mut replace: impl FnMut(usize, [u64; 2], u32),
) -> usize {
    let mut unresolved = 0;
    let mut previous = None;
    for p in pending {
        let row = p.row;
        if stands(table[2 * row], table[2 * row + 1], offsets[row], p) {
            continue;
        }
        let before = match previous {
            Some((next, before)) if next == row => before,
            _ => row.checked_sub(1),
        };
        let (pair, offset) = before.map_or(([0, 0], NONE), |i| {
            ([table[2 * i], table[2 * i + 1]], offsets[i])
        });
        replace(row, pair, offset);
        previous = Some((row + 1, before));
        unresolved += 1;
    }
    unresolved
}

/// Whether `submitted`, the generation submitted at a pending row's name when the row's
/// recording is submitted, stands for the row as recorded: the reserved build itself, or
/// one of the same allocation (same buffer, card address, lease) whose bytes are those
/// the row names (`same`: a bottom level at the row's card address with the copy of
/// positions at the row's pool offset, so the range the recording holds).
///
/// With `LARP_SUBMIT_AHEAD` a top level is recorded before the earlier submission that
/// builds a first bottom level has run, so the row reserves the newest pending writer,
/// which can be another recording's later refit in place (submitted after the top level,
/// or never). Requiring that exact build dropped the instance though the bottom level the
/// earlier submission built stands at the same bytes; with the title's calls run on its
/// thread the row saw that build as submitted at recording. A replacement (another
/// allocation, even at a recycled address) never revives a row.
pub(super) fn row_stands<T>(submitted: &Generation<T>, row: &PendingRow, same: impl FnOnce(&T) -> bool) -> bool {
    submitted.build == row.build || (submitted.allocation == row.allocation && same(&submitted.data))
}

/// Only the recording that owns this scoped snapshot can consume it.
/// Its first submission finishes the upload before native execution. A
/// replay must never rewrite bytes a previous execution might still read.
pub(super) fn defer_rows(list: &HostList, live: &Arc<Live>, table: usize, offsets: usize) {
    if live.pending.is_empty() {
        return;
    }
    debug_assert_eq!(live.list, Some(list.id()));
    let live = live.clone();
    let local = std::sync::Once::new();
    list.defer_host(move || {
        // Scratch fallback slices are private to each upload, whereas the
        // slab slice may be bound by several batches of this recording.
        let once = if live.gpu.is_some() { &live.resolved } else { &local };
        once.call_once(|| {
            let guard = map_read();
            let missed = resolve_rows(&live.table, &live.offsets, &live.pending, |name, gpu, offset, p| {
                guard.as_ref().and_then(|m| m.get(&name)).and_then(|v| v.submitted.as_ref())
                    .is_some_and(|g| row_stands(g, p, |s| {
                        !s.top && s.gpu == gpu && s.range.as_ref().map_or(NONE, |r| r.at as u32) == offset
                    }))
            }, |row, pair, offset| {
                // SAFETY: these disjoint upload slices are held by the
                // recording and every row is in bounds. No GPU reader yet.
                unsafe {
                    (table as *mut [u64; 2]).add(row).write_unaligned(pair);
                    (offsets as *mut u32).add(row).write_unaligned(offset);
                }
            });
            drop(guard);
            unsafe { std::arch::x86_64::_mm_sfence() };
            C[C_LATE_ROWS].fetch_add((live.pending.len() - missed) as u64, Ordering::Relaxed);
            C[C_UNRESOLVED_ROWS].fetch_add(missed as u64, Ordering::Relaxed);
        });
    });
}

pub(super) fn upload_instance_table(list: &HostList, live: &Arc<Live>) -> Option<[u64; 2]> {
    if let Some(gpu) = &live.gpu
        && let Some(res) = &gpu.slab.resource
    {
        list.keep(res);
        let cpu = |at: u64| gpu.slab.data as usize + (at - gpu.slab.gpu) as usize;
        defer_rows(list, live, cpu(gpu.table_gpu), cpu(gpu.offsets_gpu));
        return Some([gpu.table_gpu, gpu.offsets_gpu]);
    }
    // Fallback when LiveSlab allocation failed: pack into per-list upload scratch.
    let offsets_at = (live.table.len() * size_of::<u64>()).max(16);
    let size = offsets_at + (live.offsets.len() * size_of::<u32>()).max(16);
    let (gpu, data) = list.scratch(size as u64)?;
    // SAFETY: the list holds `size` upload bytes and the two slices fit
    // in disjoint regions of that allocation.
    unsafe {
        std::ptr::copy_nonoverlapping(live.table.as_ptr(), data.cast(), live.table.len());
        std::ptr::copy_nonoverlapping(live.offsets.as_ptr(), data.add(offsets_at).cast(), live.offsets.len());
    }
    defer_rows(list, live, data as usize, data as usize + offsets_at);
    Some([gpu, gpu + offsets_at as u64])
}

/// What a top level holds of the bottom levels alive when it was built ([`Live`]): the buffers
/// they lie in, each once (the arena's [`Block`], the [`Slab`]s), the prebuilt ones'
/// ranges ([`Lease`]) and the spans of the others' bytes in a reserved block ([`Span`]), so
/// that no buffer a top level's instances may name is released, no slab range is another
/// structure's, and no chunk of a bottom level's memory is unmapped, while the top level stands
/// or a list that built or used it is not reset (a top-level build may read its bottom levels).
/// (A range of the arena is the title's to hand out again, by its own order.)
#[derive(Default)]
pub(super) struct Holds {
    /// Private to a recording. Pins late BLAS resources through TLAS retirement.
    pub(super) late: OnceLock<Vec<Arc<Generation>>>,
    pub(super) buffers: Vec<ID3D12Resource>,
    pub(super) leases: Vec<Arc<Lease>>,
    pub(super) spans: Vec<Arc<Span>>,
    /// The copies of the positions (a chunked read's; a flat read gives them
    /// to [`Live::ranges`]).
    pub(super) ranges: Vec<Arc<Range>>,
    /// A chunked read's parts ([`LiveChunk::holds`]).
    pub(super) chunks: Vec<Arc<Holds>>,
}

impl Holds {
    /// Every lease held, the parts' too.
    #[cfg(test)]
    pub(super) fn all_leases(&self) -> Vec<Arc<Lease>> {
        let mut all = self.leases.clone();
        for c in &self.chunks {
            all.extend(c.all_leases());
        }
        all
    }
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Holds {}
// SAFETY: as above.
unsafe impl Sync for Holds {}

/// Hold one complete generation per recording, including the instance array,
/// position ranges, leases and spans. Never deduplicate by a reusable GPU VA.
pub(super) fn keep_generation(list: &HostList, g: Arc<Generation>) {
    if list.first(Arc::as_ptr(&g) as usize) {
        list.hold(Box::new(g));
    }
}

/// The recorded binding may run before, between, or after queued rebuilds.
/// Snapshot both the submitted owner and all still-recordable generations.
/// A later writer retires the previous submitted owner behind the GPU fence.
pub(super) fn readers(title: u64) -> smallvec::SmallVec<[Arc<Generation>; 4]> {
    let guard = map_read();
    let Some(s) = guard.as_ref().and_then(|m| m.get(&title)).filter(|s| s.top) else {
        return smallvec::SmallVec::new();
    };
    let slots = heap_slots();
    let built = slots.as_ref().and_then(|h| h.built.get(&title)).and_then(|shown| shown.generation.as_ref());
    let mut held = smallvec::SmallVec::new();
    readers_into(s, built, &mut held);
    held
}

/// [`readers`] of the top level `s` with `built` (its last published generation in
/// [`HEAP_SLOTS`]), appended to `held`: the newest, every other outstanding one, and `built`
/// if neither is it. The caller holds MAP (read) and then HEAP_SLOTS, in that order.
pub(super) fn readers_into<T, A: smallvec::Array<Item = Arc<Generation<T>>>>(
    s: &Versions<T>,
    built: Option<&Arc<Generation<T>>>,
    held: &mut smallvec::SmallVec<A>,
) {
    let start = held.len();
    held.push(s.latest().unwrap().clone());
    held.extend(s.readers().filter(|g| g.build != s.build).cloned());
    if let Some(g) = built
        && !held[start..].iter().any(|owner| Arc::ptr_eq(owner, g))
    {
        held.push(g.clone());
    }
}

/// Distinct addresses in a dispatch or build batch. Keep the first 32
/// inline (a frame's views of top levels are few), the rest in a set.
#[derive(Default)]
pub(super) struct Titles {
    pub(super) inline: [u64; 32],
    pub(super) len: usize,
    pub(super) spill: crate::host::FastSet<u64>,
}

impl Titles {
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }

    /// True the first time `title` is inserted.
    pub(super) fn insert(&mut self, title: u64) -> bool {
        if self.inline[..self.len].contains(&title) {
            return false;
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = title;
            self.len += 1;
            return true;
        }
        self.spill.insert(title)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        self.inline[..self.len].iter().copied().chain(self.spill.iter().copied())
    }
}

/// The record at `at` ends, as the title gives the memory there back (counted: a structure
/// was there, or none was).
pub(super) fn end_at(at: u64) {
    crate::rtmiss::note(at, "the title freed it", 0);
    let gone = map().as_mut().and_then(|m| gone(m, at));
    end_claims(at);
    C[if gone.is_some() { C_FREED } else { C_FREED_OTHER }].fetch_add(1, Ordering::Relaxed);
    ended(at, gone);
}

/// The structure at `at`, taken out of the map, ends: the heap slots that show it stop, and the
/// diagnostics' records of it. Dropped here, with no lock of this module held: its buffer, and
/// its range of a [`Slab`], live on while a top level or a list holds them.
pub(super) fn ended(_at: u64, gone: Option<Displaced>) {
    #[cfg(feature = "diagnostics")]
    {
        with(&MADE, |m| m.remove(&_at));
        with(&TOPS, |m| m.remove(&_at));
    }
    if let Some(old) = gone {
        crate::host::retire(old);
    }
}

/// The streaming allocator takes back `[at, at + len)` of its arena (`crate::pager`, a block or
/// a small page's slots, beside `crate::pieces::released`): the structures named in it end, as
/// [`freed`] ends one. On the console a prebuilt structure is bytes of its resource's memory
/// and goes with it; the title frees none. A structure the title
/// allocates is named by a card address, which never lies in streamed memory's range
/// ([`structure_buffer`]), so only prebuilt ones are found here (any other is counted).
///
/// Called under the title's pager lock and the allocator's, from a title thread: this module's
/// locks are taken in MAP -> HEAP_SLOTS order. Retirement and resource drops
/// happen outside both locks. Neither is held when acquiring the pager's locks.
pub(crate) fn released(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    SLOTS.release(at as u64, len as u64);
    if made().is_none() {
        return;
    }
    let from = at as u64;
    let last = from.saturating_add(len as u64 - 1);
    for (name, s) in gone_range(from, last) {
        C[C_ENDED_WITH_MEMORY].fetch_add(1, Ordering::Relaxed);
        crate::rtmiss::note(name, "ended with its streamed memory; bytes", len as u64);
        if s.versions.lease.is_none() {
            C[C_ENDED_UNLEASED].fetch_add(1, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        with(&ENDED, |e| e.insert(name, ()));
        ended(name, Some(s));
    }
}
