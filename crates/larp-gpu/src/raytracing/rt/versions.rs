//! A structure's generations, and the lists that read or write each.

use super::*;

pub(super) fn checked_compacted_size<T>(
    size: u64,
    refitted: bool,
    build: Option<&T>,
    update: Option<&T>,
    read: impl FnOnce(&T) -> u64,
) -> Option<u64> {
    let current = if refitted { update } else { build };
    current.map(read).filter(|&n| n != 0 && n <= size)
}

/// Half-open GPU ranges, after slab/arena translation. Refuse overflow
/// and invalid sizes rather than wrapping either end into a disjoint range.
pub(super) fn disjoint_copy(source: u64, source_size: u64, dest: u64, dest_size: u64) -> bool {
    source_size != 0 && dest_size != 0
        && source.checked_add(source_size).zip(dest.checked_add(dest_size))
            .is_some_and(|(src_end, dst_end)| src_end <= dest || dst_end <= source)
}

/// A layer buffer the host builds of one call write their compacted sizes into
/// (D3D12 post-build information), a qword a structure built with `ALLOW_COMPACTION`: mapped,
/// zero until the GPU writes it or the CPU supplies the full size. Held by the structures
/// whose sizes it has (read at a compaction copy) and by the list that writes it.
pub(super) struct PostBuild {
    pub(super) resource: ID3D12Resource,
    pub(super) data: *mut u8,
}

// SAFETY: D3D12 objects are free-threaded. Each mapped qword has a single writer:
// the GPU query or the recording CPU before publication under the map lock.
unsafe impl Send for PostBuild {}
// SAFETY: as above.
unsafe impl Sync for PostBuild {}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Structure {}

/// One immutable recording, including all transitive ownership in Structure.
/// An address can be freed and reused even with the very same resource and GPU VA.
/// The first build of each allocation therefore also gives it a unique epoch.
pub(super) struct Generation<T = Structure> {
    pub(super) allocation: u64,
    pub(super) build: u64,
    /// The first build of the run of recordings this one is of, each of which leaves the same
    /// kind of structure in the same memory ([`Structure::alike`]). Never 0.
    pub(super) kind: u64,
    pub(super) list: u64,
    // Nonzero only after the producer is no longer replayable. A fresh
    // recording (including an in-place refit) always starts with zero.
    pub(super) final_size: AtomicU64,
    pub(super) data: T,
}

impl<T> std::ops::Deref for Generation<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.data
    }
}

pub(super) static NEXT_BUILD: AtomicU64 = AtomicU64::new(1);

/// Native DXR copies are already encoded when defer_host runs. Reject an
/// unordered source *before* encoding and protect it until the list can no
/// longer replay. Include writes to the companion position/instance array,
/// which can start before the structure itself is recorded.
#[derive(Default)]
pub(super) struct CopyAccess {
    pub(super) writers: smallvec::SmallVec<[Writer; 1]>,
    /// The list of each title copy pinned to it.
    pub(super) readers: smallvec::SmallVec<[u64; 1]>,
    // Unlike a title copy reader this only rules out reusing a slab in place.
    pub(super) compacting: usize,
}

/// A list's claim to write a structure, and the [`Generation::kind`] it writes: 0 until its
/// build or copy is recorded ([`ListAccess::recorded`]).
pub(super) struct Writer {
    pub(super) list: u64,
    pub(super) kind: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CopySource {
    SameList,
    Pinned,
}

impl CopyAccess {
    pub(super) fn write(&mut self, list: u64) -> bool {
        if !self.readers.is_empty() {
            return false;
        }
        self.writers.push(Writer { list, kind: 0 });
        true
    }

    pub(super) fn can_land(&self) -> bool {
        self.writers.is_empty() && self.readers.is_empty()
    }

    pub(super) fn can_compact(&self) -> bool {
        self.can_land() && self.compacting == 0
    }

    pub(super) fn compact(&mut self) -> bool {
        if !self.can_compact() {
            return false;
        }
        self.compacting += 1;
        true
    }

    pub(super) fn reuse_slab(&self) -> bool {
        self.compacting == 0
    }

    pub(super) fn read<T>(&mut self, versions: &Versions<T>, list: u64) -> Option<CopySource> {
        let source = versions.latest()?;
        if source.list == list {
            // The same native list always executes this writer before the copy.
            return Some(CopySource::SameList);
        }
        if self.unordered(versions).is_some() {
            return None;
        }
        self.readers.push(list);
        Some(CopySource::Pinned)
    }

    /// Why a copy on another list cannot rely on what its source holds when it runs (as
    /// [`crate::rtmiss`] says it), or `None`.
    pub(super) fn unordered<T>(&self, versions: &Versions<T>) -> Option<&'static str> {
        let Some((source, submitted)) = versions.latest().zip(versions.submitted.as_ref()) else {
            return Some("copy refused, its source is not submitted yet; source");
        };
        // A replay can be between two writes from the very same list, with
        // neither writer pending anymore. The list ID alone cannot distinguish
        // the intermediate submission from the final contents of the buffer.
        let settled = submitted.build == source.build
            && versions.pending.is_empty()
            && self.writers.len() <= 1
            && self.writers.first().is_none_or(|w| w.list == source.list);
        // The title builds a structure, refits it in the next frame and compacts it in the one
        // after, while both lists still hold their claims. Whichever of them ran last then, it
        // left the structure the copy is sized for (at full size: no compacted size is read
        // while a writer is outstanding, [`stable_copy`]). Refusing the copy would leave the
        // address the title names from then on without a structure.
        let alike = submitted.kind == source.kind
            && versions.pending.iter().all(|g| g.kind == source.kind)
            && self.writers.iter().all(|w| w.kind == source.kind);
        if settled || alike {
            None
        } else if versions.pending.is_empty() {
            Some("copy refused, its source has other writers outstanding; source")
        } else {
            Some("copy refused, its source has a writer not submitted yet; source")
        }
    }
}

/// A submitted recording can still replay with different geometry. Its write
/// claim goes away only at HostList reset/release, after its last GPU use.
/// A clone must not inherit a query its producer could subsequently overwrite.
pub(super) struct CopyPlan {
    pub(super) compact: Option<u64>,
    pub(super) size: u64,
    pub(super) keep_query: bool,
}

/// How the host's structures are built, decided once from its card.
#[derive(Clone, Copy)]
pub(super) struct RtHost {
    /// Immutable prebuilt BLAS copies default to cards before Blackwell.
    pub(super) compact_prebuilt_rt: bool,
}

impl RtHost {
    pub(super) fn detect(host: &crate::host::Host) -> Self {
        let name = host.nr_adapter().map(|d| String::from_utf16_lossy(&d.Description)).unwrap_or_default();
        let setting = std::env::var("LARP_RT_COMPACT_PREBUILT").ok();
        let compact_prebuilt_rt = vendor::compact_prebuilt_for(name.trim_end_matches('\0'), setting.as_deref());
        tracing::info!(compact_prebuilt_rt, full_tlas = vendor::full_tlas_builds(), "host ray tracing: build policy");
        Self { compact_prebuilt_rt }
    }
}

pub(super) fn stable_copy<T>(versions: &Versions<T>, access: Option<&CopyAccess>) -> bool {
    versions.standing().is_some() && access.is_none_or(|a| a.writers.is_empty())
}

pub(super) fn copy_plan<T>(
    stable: Option<&T>,
    size: u64,
    compact_requested: bool,
    query: impl FnOnce(&T) -> Option<u64>,
) -> CopyPlan {
    let compact = stable.filter(|_| compact_requested).and_then(query);
    CopyPlan { compact, size: compact.unwrap_or(size), keep_query: stable.is_some() }
}

pub(super) static COPY_ACCESS: Mutex<BTreeMap<u64, CopyAccess>> = Mutex::new(BTreeMap::new());

/// The title takes back the memory at `at`: what its lists claimed of the structure there ends
/// with it. The title frees a structure frames after its last use (it goes through its deferred
/// free list), so none of those lists runs again, but each keeps its claims until it is
/// recycled. A copy made from the old structure would then refuse the first build or copy of
/// the next one the title places at the address. A compaction of ours keeps its claim: it ends
/// by itself, and lands only on the build it was made from.
pub(super) fn end_claims(at: u64) {
    let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(a) = access.get_mut(&at) else { return };
    a.writers.clear();
    a.readers.clear();
    if a.compacting == 0 {
        access.remove(&at);
    }
}

/// Scoped to a native recording, including cancellation and repeated submission.
/// Acquire after MAP when nested. Never hold this lock over a list or MAP call.
pub(super) struct ListAccess {
    pub(super) list: u64,
    pub(super) writes: Vec<u64>,
    pub(super) read: Option<u64>,
    pub(super) compactions: Vec<u64>,
}

impl ListAccess {
    pub(super) fn new(list: u64) -> Self {
        Self { list, writes: Vec::new(), read: None, compactions: Vec::new() }
    }

    pub(super) fn write(&mut self, access: &mut BTreeMap<u64, CopyAccess>, at: u64) -> bool {
        self.claim_build(access, at).is_some()
    }

    /// None refuses a pinned write. Some(false) accepts it on a fresh lease.
    pub(super) fn claim_build(&mut self, access: &mut BTreeMap<u64, CopyAccess>, at: u64) -> Option<bool> {
        let a = access.entry(at).or_default();
        if !a.write(self.list) {
            return None;
        }
        self.writes.push(at);
        Some(a.reuse_slab())
    }

    pub(super) fn compact(&mut self, access: &mut BTreeMap<u64, CopyAccess>, name: u64) -> bool {
        if !access.entry(name).or_default().compact() {
            return false;
        }
        self.compactions.push(name);
        true
    }

    /// A rejected job in a mixed batch will never write, even on replay.
    /// Release just its claim, keeping any other writes to this address.
    pub(super) fn recheck_scratch(&mut self, dest: u64, gpu: u64, range: u64, need: u64) -> Option<u64> {
        if checked_title_scratch(gpu, range, need).is_some() {
            return Some(gpu);
        }
        self.release(dest);
        None
    }

    /// Gives back one of this list's claims of `dest`: a job that will never
    /// write it, even on replay (its scratch failed, or [`publish_builds`] found
    /// another writer had overtaken it). Another claim of the same list on
    /// `dest` (another job of the batch) stays. Takes COPY_ACCESS: never under
    /// MAP or a list call.
    pub(super) fn release(&mut self, dest: u64) {
        let i = self.writes.iter().position(|&at| at == dest).expect("claimed job");
        let mut cancelled = Self::new(self.list);
        cancelled.writes.push(self.writes.swap_remove(i));
    }

    pub(super) fn copy<T>(&mut self, source: u64, versions: &Versions<T>, dest: u64) -> bool {
        let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        if !self.write(&mut access, dest) {
            crate::rtmiss::note(dest, "copy refused, its place is still copied from; source", source);
            return false;
        }
        let from = access.entry(source).or_default();
        match from.read(versions, self.list) {
            Some(order) => {
                self.read = (order == CopySource::Pinned).then_some(source);
                true
            }
            None => {
                if let Some(why) = from.unordered(versions) {
                    crate::rtmiss::note(dest, why, source);
                }
                false
            }
        }
    }

    /// The build or copy this list claimed `dest` for is recorded, as one of `kind`. Called
    /// under the MAP lock it is recorded under. No claim is left if the title freed `dest`.
    pub(super) fn recorded(&self, dest: u64, kind: u64) {
        let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(a) = access.get_mut(&dest)
            && let Some(w) = a.writers.iter_mut().find(|w| w.list == self.list && w.kind == 0)
        {
            w.kind = kind;
        }
    }
}

impl Drop for ListAccess {
    fn drop(&mut self) {
        if self.writes.is_empty() && self.read.is_none() && self.compactions.is_empty() {
            return;
        }
        let mut access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        for &at in &self.compactions {
            let a = access.get_mut(&at).expect("outstanding compaction claim");
            a.compacting -= 1;
            if a.readers.is_empty() && a.writers.is_empty() && a.compacting == 0 {
                access.remove(&at);
            }
        }
        // Only claims of this list's: the title may have freed the address since, and what is
        // claimed there now be another structure ([`end_claims`]).
        for at in self.writes.iter().copied().chain(self.read) {
            let Some(a) = access.get_mut(&at) else { continue };
            if self.read == Some(at) {
                if let Some(i) = a.readers.iter().position(|&id| id == self.list) {
                    a.readers.swap_remove(i);
                }
            } else if let Some(i) = (0..a.writers.len())
                .filter(|&i| a.writers[i].list == self.list)
                // (of several, the last: one not recorded ([`ListAccess::release`]), else the newest)
                .max_by_key(|&i| (a.writers[i].kind == 0, a.writers[i].kind))
            {
                a.writers.swap_remove(i);
            }
            if a.readers.is_empty() && a.writers.is_empty() && a.compacting == 0 {
                access.remove(&at);
            }
        }
    }
}

/// A list can be reset without running, submitted out of recording order,
/// or submitted more than once. Keep all outstanding recordings and the
/// actual last submitted writer. A replacement is speculative until submitted:
/// cancelling it must leave both the standing allocation and its slots intact.
pub(super) struct Versions<T = Structure> {
    pub(super) pending: smallvec::SmallVec<[Arc<Generation<T>>; 1]>,
    pub(super) submitted: Option<Arc<Generation<T>>>,
    pub(super) submission: u64,
    pub(super) published: u64,
}

impl<T> Versions<T> {
    pub(super) fn new() -> Self {
        Self { pending: smallvec::SmallVec::new(), submitted: None, submission: 0, published: 0 }
    }

    #[cfg(test)]
    pub(super) fn record(&mut self, data: T) -> Arc<Generation<T>> {
        self.record_writer(data, false)
    }

    #[cfg(test)]
    pub(super) fn record_writer(&mut self, data: T, replacement: bool) -> Arc<Generation<T>> {
        self.record_on(data, replacement, 0)
    }

    #[cfg(test)]
    pub(super) fn record_on(&mut self, data: T, replacement: bool, list: u64) -> Arc<Generation<T>> {
        self.record_alike(data, replacement, false, list)
    }

    /// `alike`: `data` is of the kind of the newest recording, in the same memory.
    pub(super) fn record_alike(&mut self, data: T, replacement: bool, alike: bool, list: u64) -> Arc<Generation<T>> {
        let build = NEXT_BUILD.fetch_add(1, Ordering::Relaxed);
        let before = self.latest().filter(|_| !replacement);
        let allocation = before.map_or(build, |g| g.allocation);
        let kind = before.filter(|_| alike).map_or(build, |g| g.kind);
        let g = Arc::new(Generation { allocation, build, kind, list, final_size: AtomicU64::new(0), data });
        self.pending.push(g.clone());
        g
    }

    pub(super) fn latest(&self) -> Option<&Arc<Generation<T>>> {
        self.pending.last().into_iter().chain(self.submitted.as_ref()).max_by_key(|g| g.build)
    }

    /// Only earlier commands in this recording are ordered before its TLAS.
    /// A foreign recording can be cancelled even after we upload the table.
    pub(super) fn for_list(&self, list: u64) -> Option<&Arc<Generation<T>>> {
        self.pending.iter().rev().find(|g| g.list == list).or(self.submitted.as_ref())
    }

    pub(super) fn readers(&self) -> impl Iterator<Item = &Arc<Generation<T>>> {
        self.pending.iter().chain(self.submitted.iter())
    }

    pub(super) fn take_pending(&mut self, g: &Generation<T>) -> Option<Arc<Generation<T>>> {
        let i = self.pending.iter().position(|p| p.build == g.build)?;
        Some(self.pending.remove(i))
    }

    pub(super) fn submit(&mut self, g: &Arc<Generation<T>>, replay: bool) -> Option<(u64, Option<Arc<Generation<T>>>)> {
        // Every pending writer is owned by its recording. A committed replacement
        // supersedes older leases, even if one of their lists is submitted late.
        if replay {
            if self.submitted.as_ref()?.allocation != g.allocation {
                return None;
            }
        } else if self.take_pending(g).is_none() {
            return None;
        }
        self.pending.retain(|p| p.allocation >= g.allocation);
        self.submission += 1;
        Some((self.submission, self.submitted.replace(g.clone())))
    }

    pub(super) fn standing(&self) -> Option<&Arc<Generation<T>>> {
        self.submitted.as_ref().filter(|_| self.pending.is_empty())
    }

    /// The copy has finished. A fresh allocation also prevents a replay of
    /// an earlier recording from making the source current again.
    pub(super) fn land(&mut self, from_build: u64, data: T) -> Option<Arc<Generation<T>>> {
        if self.standing()?.build != from_build {
            return None;
        }
        let build = NEXT_BUILD.fetch_add(1, Ordering::Relaxed);
        self.submitted.replace(Arc::new(Generation {
            allocation: build, build, kind: build, list: 0, final_size: AtomicU64::new(0), data,
        }))
    }

    /// Claim the newest completion under MAP, atomically with the slot swap.
    /// Later submissions can still be in flight on every frame.
    pub(super) fn publish(&mut self, g: &Generation<T>, submission: u64) -> bool {
        if submission <= self.published || submission > self.submission
            || self.submitted.as_ref().is_none_or(|s| s.allocation != g.allocation)
        {
            return false;
        }
        self.published = submission;
        true
    }
}

impl<T> std::ops::Deref for Versions<T> {
    type Target = Generation<T>;
    fn deref(&self) -> &Self::Target {
        self.latest().expect("empty allocation removed under MAP")
    }
}

#[derive(Default)]
pub(super) struct Structures {
    pub(super) by_name: BTreeMap<u64, Versions>,
    /// Exactly the submitted immutable slab builds with a size slot. Pending
    /// writes and replay claims temporarily block reads without removing names.
    pub(super) uncompacted: BTreeSet<u64>,
    /// Newly submitted names only. Never keep a resource alive for the journal.
    pub(super) arrivals: Arrivals,
}

impl std::ops::Deref for Structures {
    type Target = BTreeMap<u64, Versions>;
    fn deref(&self) -> &Self::Target {
        &self.by_name
    }
}

impl std::ops::DerefMut for Structures {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.by_name
    }
}

/// The host structures by name, in address order: a card address in a [`Block`] for one the
/// title allocates, a title address of streamed memory for a prebuilt one (the two never meet:
/// [`structure_buffer`]). A range of streamed memory taken back finds the prebuilt structures
/// named in it ([`released`]); a block released, the structures in it ([`freed`]).
pub(super) static MAP: std::sync::RwLock<Option<Structures>> = std::sync::RwLock::new(None);

pub(super) fn uncompacted(g: &Generation) -> bool {
    !g.top && !g.updatable && g.compactable && g.lease.is_some()
        && if g.refitted { g.updated.is_some() } else { g.compacted.is_some() }
}

pub(super) fn change_uncompacted(names: &mut BTreeSet<u64>, at: u64, old: Option<&Generation>, new: Option<&Generation>) {
    match (old.is_some_and(uncompacted), new.is_some_and(uncompacted)) {
        (false, true) => { names.insert(at); }
        (true, false) => { names.remove(&at); }
        _ => {}
    }
}

/// A staging address owns its last answer until the readback copy takes
/// it, another build replaces it, or the title gives back the address.
pub(super) enum PostAnswer {
    Off,
    Mapped(Arc<PostBuild>, usize),
}

pub(super) struct PostSlots<T>(pub(super) Mutex<BTreeMap<u64, T>>);

impl<T> PostSlots<T> {
    pub(super) const fn new() -> Self {
        Self(Mutex::new(BTreeMap::new()))
    }

    pub(super) fn insert(&self, at: u64, answer: T) {
        let old = self.0.lock().unwrap_or_else(|e| e.into_inner()).insert(at, answer);
        drop(old);
    }

    pub(super) fn take(&self, at: u64, len: u64) -> Option<T> {
        if len != 8 {
            return None;
        }
        self.0.lock().unwrap_or_else(|e| e.into_inner()).remove(&at)
    }

    pub(super) fn release(&self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        // Detach only addresses in this allocation. Never drop the last
        // mapped resource reference under the slots lock.
        let mut slots = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<_> = slots.range(at..=at.saturating_add(len - 1)).map(|(&k, _)| k).collect();
        let removed: Vec<_> = keys.into_iter().filter_map(|k| slots.remove(&k)).collect();
        drop(slots);
        drop(removed);
    }
}

pub(super) static SLOTS: PostSlots<PostAnswer> = PostSlots::new();

#[cfg(test)]
pub(super) mod post_slot_tests {
    use super::{Arc, PostSlots};

    #[test]
    fn readback_transfers_the_mapping_once_and_reuse_replaces_it() {
        let slots = PostSlots::new();
        let post = Arc::new(1);
        slots.insert(8, post.clone());
        assert!(slots.take(8, 4).is_none());
        let copy = slots.take(8, 8).unwrap();
        assert!(slots.take(8, 8).is_none());
        assert_eq!(Arc::strong_count(&post), 2);
        slots.insert(8, post.clone());
        slots.insert(8, Arc::new(2));
        assert_eq!(Arc::strong_count(&post), 2);
        drop(copy);
        assert_eq!(Arc::strong_count(&post), 1);
        assert_eq!(*slots.take(8, 8).unwrap(), 2);
    }

    #[test]
    fn freeing_staging_memory_detaches_only_covered_unread_slots() {
        let slots = PostSlots::new();
        let post = Arc::new(1);
        for at in [8, 16, 24, 32, u64::MAX] {
            slots.insert(at, post.clone());
        }
        slots.release(8, 0);
        slots.release(16, 16);
        assert_eq!(Arc::strong_count(&post), 4);
        assert!(slots.take(16, 8).is_none());
        assert!(slots.take(24, 8).is_none());
        assert!(slots.take(8, 8).is_some());
        assert!(slots.take(32, 8).is_some());
        slots.release(u64::MAX - 7, 16);
        assert_eq!(Arc::strong_count(&post), 1);
    }
}

/// The title copies `len` bytes from `from` to `to` on `l` (its `CopyBufferRegion`). True if
/// `from` is a post-build slot the host answered ([`give_sizes`]): the title's copy of a
/// compacted size into the entry's readback buffer, which its CPU reads through `Map`
/// (`tex_readback_first_qword_q`). The host's size is stored at `to` when this list has run, in
/// place of the copy (the slot's bytes in title memory are not the answer when the copy is
/// recorded).
pub(crate) fn size_copied(l: &HostList, to: usize, from: usize, len: u64) -> bool {
    match SLOTS.take(from as u64, len) {
        None => return false,
        Some(PostAnswer::Off) => l.defer_write(to as *mut u8, crate::queue::Written::Value(OFF_SIZE), 8),
        Some(PostAnswer::Mapped(post, at)) => {
            l.defer_write(to as *mut u8, crate::queue::Written::Mapped(at), 8);
            l.hold(Box::new(post));
        }
    }
    C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
    true
}

pub(super) fn map() -> std::sync::RwLockWriteGuard<'static, Option<Structures>> {
    let _wait = larp_tracy::zone!("ray tracing: the structures' lock");
    MAP.write().unwrap_or_else(|e| e.into_inner())
}

#[inline]
pub(super) fn map_read() -> std::sync::RwLockReadGuard<'static, Option<Structures>> {
    MAP.read().unwrap_or_else(|e| e.into_inner())
}

/// Changes of what a top level's instance pass reads of the bottom levels in [`MAP`] (their
/// name, card address, buffer and copy), counted under the map's lock: [`live`] makes its
/// table again only after one.
pub(super) static BOTTOMS: AtomicU64 = AtomicU64::new(1);
/// Removals that can leave a stale live table holding the last slab lease.
pub(super) static ENDED_BOTTOMS: AtomicU64 = AtomicU64::new(0);

/// A change at `at` of what the instance pass reads of the bottom levels
/// (under [`MAP`]'s write lock): counts [`BOTTOMS`] and marks the chunk of
/// [`LIVE_CHUNKS`] it lies in.
pub(super) fn bottoms_changed(at: u64) {
    mark_live_dirty(at);
    BOTTOMS.fetch_add(1, Ordering::Release);
}

// ---- chunked live tables (`LARP_RT_LIVE_CHUNKED`) ----
//
// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later). A [`Live`] was
// made again from every bottom level in the map at each change of one of them:
// thousands of entries, and a clone of each one's range, lease and span. The
// map's names are now cut in 4 MiB buckets whose parts are kept, and only the
// buckets a change marked are made again; the table is their concatenation in
// bucket order, sorted by name as the instance pass's search wants.

/// 4 MiB buckets of names.
pub(super) const LIVE_CHUNK_SHIFT: u32 = 22;
