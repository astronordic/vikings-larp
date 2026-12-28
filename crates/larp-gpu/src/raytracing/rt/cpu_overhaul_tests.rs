use super::{
    AcceptedBuild, COPY_ACCESS, DestBatch, HEAP_SLOTS, ListAccess, LiveCache, PostCopyBarriers, PublishedInto,
    Recordings, SLOTS_EPOCH, Shown, SlotNow, Structure, Titles, Versions, heap_slots_mut, map, map_read,
    publish_builds, readers_into, slot_owners, slots_snapshot, still_previous,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// Every change of the heap slots moves the epoch a snapshot is read at,
/// so `heap_structures` reads the slots again after its cold path only
/// when something changed them.
#[test]
fn slot_changes_invalidate_the_snapshot_epoch() {
    let (_, before) = slots_snapshot();
    drop(heap_slots_mut());
    let (_, after) = slots_snapshot();
    assert!(after > before, "a change bumps the epoch");
    let _held = HEAP_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(SLOTS_EPOCH.load(Ordering::Relaxed) >= after);
}

#[test]
fn titles_deduplicate_inline_and_past_the_inline_window() {
    let mut t = Titles::default();
    for i in 0..40u64 {
        assert!(t.insert(i * 0x100));
    }
    for i in 0..40u64 {
        assert!(!t.insert(i * 0x100), "a repeat of {i}");
    }
    let mut all: Vec<_> = t.iter().collect();
    all.sort_unstable();
    assert_eq!(all, (0..40u64).map(|i| i * 0x100).collect::<Vec<_>>());
}

/// The batched readers keep the newest, every other outstanding
/// generation and the published one, each once.
#[test]
fn readers_into_appends_outstanding_and_published_once() {
    let mut v: Versions<u32> = Versions::new();
    let a = v.record_on(1u32, false, 1);
    assert!(v.submit(&a, false).is_some());
    let b = v.record_on(2u32, false, 2);
    let mut held: smallvec::SmallVec<[Arc<super::Generation<u32>>; 8]> = smallvec::SmallVec::new();
    readers_into(&v, Some(&a), &mut held);
    assert_eq!(held.len(), 2);
    assert!(Arc::ptr_eq(&held[0], &b));
    assert!(Arc::ptr_eq(&held[1], &a));
    // A second title appends without deduplicating against the first.
    let mut w: Versions<u32> = Versions::new();
    let c = w.record_on(3u32, false, 1);
    let published =
        Arc::new(super::Generation { allocation: 0, build: 0, kind: 0, list: 0, final_size: 0.into(), data: 9u32 });
    readers_into(&w, Some(&published), &mut held);
    assert_eq!(held.len(), 4);
    assert!(Arc::ptr_eq(&held[2], &c));
    assert!(Arc::ptr_eq(&held[3], &published));
}

/// Two lists recording top levels at one map state keep their own
/// scoped tables; a shared one serves every list; a newer state lets
/// go of all older ones.
#[test]
fn live_cache_keeps_scoped_tables_per_list() {
    let mut c = LiveCache::<u32>::new();
    assert!(c.put(5, Some(1), Arc::new(10)).is_empty());
    assert!(c.put(5, Some(2), Arc::new(20)).is_empty());
    assert_eq!(c.get(5, 1).as_deref(), Some(&10));
    assert_eq!(c.get(5, 2).as_deref(), Some(&20));
    assert!(c.get(5, 3).is_none());
    assert!(c.get(6, 1).is_none(), "a newer map state misses");
    // The same list again replaces only its own entry.
    assert_eq!(c.put(5, Some(1), Arc::new(11)).len(), 1);
    assert_eq!(c.get(5, 2).as_deref(), Some(&20));
    // More lists than entries: the oldest go round-robin, others stay.
    for list in 3..=5 {
        c.put(5, Some(list), Arc::new(list as u32 * 10));
    }
    assert_eq!(c.scoped.iter().flatten().count(), super::LIVE_SCOPED);
    // A newer state: everything older is let go of.
    let old = c.put(6, None, Arc::new(60));
    assert_eq!(old.len(), super::LIVE_SCOPED);
    assert_eq!(c.get(6, 42).as_deref(), Some(&60));
    // A table made from an older map than one kept is not kept.
    let stale = Arc::new(1);
    assert!(c.put(5, Some(1), stale).is_empty());
    assert!(c.get(5, 1).is_none());
    assert_eq!(c.get(6, 1).as_deref(), Some(&60));
}

#[test]
fn stale_tables_retire_together_without_releasing_recorded_owners() {
    let cache = std::sync::RwLock::new(LiveCache::new());
    let previous = std::sync::atomic::AtomicU64::new(0);
    let sweep = |current| super::take_stale_tables(&cache, current, &previous);
    let tables: Vec<_> = (0..super::LIVE_SCOPED as u64)
        .map(|id| {
            let table = Arc::new(id);
            let weak = Arc::downgrade(&table);
            cache.write().unwrap().put(5, Some(id), table);
            weak
        })
        .collect();
    let recording = cache.read().unwrap().get(5, 0).unwrap();
    let shared = Arc::new(99);
    let weak_shared = Arc::downgrade(&shared);
    cache.write().unwrap().put(5, None, shared);
    assert!(sweep(5).is_none());
    assert!(sweep(5).is_none());
    assert!(sweep(6).is_none());
    let reader = cache.read().unwrap();
    assert!(sweep(6).is_none());
    drop(reader);
    let writer = cache.write().unwrap();
    assert!(sweep(6).is_none());
    drop(writer);

    let old = sweep(7).unwrap();
    assert!(cache.read().unwrap().get(5, 0).is_none());
    assert!(sweep(8).is_none());
    assert!(sweep(8).is_none());
    assert!(tables.iter().all(|t| t.upgrade().is_some()));
    assert!(weak_shared.upgrade().is_some());
    drop(old);
    assert!(weak_shared.upgrade().is_none());
    assert!(tables[1..].iter().all(|t| t.upgrade().is_none()));
    assert_eq!(*recording, 0);
    drop(recording);
    assert!(tables[0].upgrade().is_none());
}

#[test]
fn skipped_busy_sweep_retries_without_displacing_a_newer_table() {
    let cache = std::sync::RwLock::new(LiveCache::new());
    let previous = std::sync::atomic::AtomicU64::new(3);
    let mut writer = cache.write().unwrap();
    writer.put(2, None, Arc::new(20));
    assert!(super::take_stale_tables(&cache, 4, &previous).is_none());
    writer.put(5, None, Arc::new(50));
    drop(writer);
    assert!(super::take_stale_tables(&cache, 5, &previous).is_none());
    assert_eq!(cache.read().unwrap().get(5, 0).as_deref(), Some(&50));
    assert!(super::take_stale_tables(&cache, 6, &previous).is_none());
    assert!(super::take_stale_tables(&cache, 6, &previous).is_some());
}

#[test]
fn rebuild_between_sweeps_keeps_the_new_table() {
    let cache = std::sync::RwLock::new(LiveCache::new());
    let previous = std::sync::atomic::AtomicU64::new(0);
    let sweep = |current| super::take_stale_tables(&cache, current, &previous);
    cache.write().unwrap().put(5, None, Arc::new(50));
    assert!(sweep(6).is_none());
    let old = cache.write().unwrap().put(6, None, Arc::new(60));
    assert_eq!(old.len(), 1);
    assert!(sweep(7).is_none());
    assert_eq!(cache.read().unwrap().get(6, 1).as_deref(), Some(&60));
    assert!(sweep(7).is_some());
    let mut kept = cache.write().unwrap();
    kept.put(6, None, Arc::new(61));
    assert!(kept.get(6, 1).is_none());
    kept.put(7, None, Arc::new(70));
    assert_eq!(kept.get(7, 1).as_deref(), Some(&70));
}

/// A record of a structure in `resource` at `gpu`, for [`MAP`](super::MAP).
pub(super) fn structure(resource: &ID3D12Resource, gpu: u64, top: bool) -> Structure {
    Structure {
        resource: resource.clone(),
        gpu,
        size: 256,
        lease: None,
        span: None,
        top,
        updatable: false,
        build_flags: 0,
        geom_sig: 0,
        holds: None,
        range: None,
        ranges: None,
        compactable: false,
        compacted: None,
        refitted: false,
        updated: None,
    }
}

#[test]
fn a_refit_is_alike_its_build_and_another_layout_is_not() {
    let Some(device) = warp_device() else { return };
    let r = warp_buffer(&device).unwrap();
    let (update, compact) = (super::ALLOW_UPDATE, super::ALLOW_COMPACTION);
    let build = || Structure { updatable: true, build_flags: update | compact, geom_sig: 7, ..structure(&r, 256, false) };
    assert!(build().alike(&build()));
    // (a refit keeps the size and loses ALLOW_COMPACTION where the driver cannot take it)
    assert!(build().alike(&Structure { build_flags: update, refitted: true, ..build() }));
    assert!(!build().alike(&Structure { size: 512, ..build() }));
    assert!(!build().alike(&Structure { geom_sig: 8, ..build() }));
    assert!(!build().alike(&Structure { updatable: false, build_flags: compact, ..build() }));
    assert!(super::ranges().is_none(), "standalone test without a runtime positions pool");
    let positions = || Some(Arc::new(super::Range { at: 64, len: 48, triangles: 1, array: false, span: None }));
    assert!(!build().alike(&Structure { range: positions(), ..build() }));
    assert!(!Structure { top: true, ..build() }.alike(&Structure { top: true, ..build() }));
}

/// A full bottom-level build of job `k` into `dest`, sized against build `previous`.
fn accepted(k: usize, dest: u64, previous: Option<u64>, resource: &ID3D12Resource) -> AcceptedBuild<'static> {
    AcceptedBuild {
        k,
        dest,
        previous,
        title_scratch: None,
        need: 256,
        post: None,
        updating: false,
        tl_refit: None,
        counter: super::C_BUILDS,
        desc: Default::default(),
        structure: structure(resource, dest, false),
    }
}

#[test]
fn interleaved_repeat_requires_the_published_writer_and_disjoint_intervening_work() {
    let Some(device) = warp_device() else { return };
    let resource = warp_buffer(&device).unwrap();
    let (a, b) = (0x7A5F_0000_1000, 0x7A5F_0000_2000);
    let full = |dest| {
        let mut j = super::job(dest, Ok(super::Header { top: false, flags: 0, count: 0, descs: 0 })).unwrap();
        j.placement = super::Placement::Block { resource: resource.clone(), span: None, capacity: 256 };
        j.scratch = Some((0x8000, 256));
        j.info.ScratchDataSizeInBytes = 256;
        j.info.ResultDataMaxSizeInBytes = 256;
        j
    };
    let mut earlier = [full(a), full(b)];
    let mut repeat = full(a);
    let mut batch = [a, b].into_iter().enumerate().map(|(k, dest)| {
        let mut accepted = accepted(k, dest, None, &resource);
        accepted.title_scratch = Some(0x8000);
        accepted.desc.DestAccelerationStructureData = dest;
        accepted
    }).collect();
    let mut recording = Recordings::default();
    let mut access = ListAccess::new(0x7A5F_0001);
    let mut into = PublishedInto {
        list: 0x7A5F_0001,
        writes: &mut Vec::new(),
        scratch_len: &mut 0,
        build_memory: &mut Vec::new(),
        build_resources: None,
        slots: &mut 0,
        recording: &mut recording,
        descs: &mut Vec::new(),
        #[cfg(feature = "diagnostics")]
        published: &mut Vec::new(),
    };
    publish_builds(&mut batch, &mut into, &mut access);
    let writer = into.recording.writes[0].1.clone();
    let other = Versions::<Structure>::new().record(structure(&resource, a, false));
    assert!(into.repeats_published(&repeat, &earlier, &writer, &[]));
    assert!(!into.repeats_published(&repeat, &earlier, &other, &[]));
    earlier[1].top = true;
    assert!(!into.repeats_published(&repeat, &earlier, &writer, &[]));
    earlier[1].top = false;
    earlier[1].posts.push(8);
    assert!(!into.repeats_published(&repeat, &earlier, &writer, &[]));
    earlier[1].posts.clear();
    repeat.scratch = Some((b, 256));
    assert!(!into.repeats_published(&repeat, &earlier, &writer, &[]));
    repeat.scratch = Some((0x9000, 256));
    assert!(into.repeats_published(&repeat, &earlier, &writer, &[]));
    into.build_memory[1].scratch = super::BuildScratch::TitleAddress(a);
    assert!(!into.repeats_published(&repeat, &earlier, &writer, &[]));
}

/// A mixed batch through the real `publish_builds`: a destination another
/// list replaced (and submitted) after the batch was sized is rejected and
/// gives back exactly its one claim, so a later cross-list copy from the
/// replacement is pinned; a destination claimed twice, its first build
/// overtaken and its repeat accepted, keeps the repeat's claim; and an
/// untouched destination is published with its claim.
#[test]
fn rejected_build_gives_back_its_claim_for_a_later_cross_list_copy() {
    let Some(device) = warp_device() else {
        eprintln!("no WARP device: publication claim check skipped");
        return;
    };
    let resource = warp_buffer(&device).expect("a WARP buffer");
    // Unique addresses and lists: MAP and COPY_ACCESS are process-wide.
    let (overtaken, twice, fresh) = (0x7A5E_0000_1000u64, 0x7A5E_0000_2000, 0x7A5E_0000_3000);
    let (ours, other, copier) = (0x7A5E_0001u64, 0x7A5E_0002, 0x7A5E_0003);
    let submit_on = |at: u64, gpu: u64, replacement: bool| {
        let mut guard = map();
        let v = guard.get_or_insert_default().entry(at).or_insert_with(Versions::new);
        let g = v.record_on(structure(&resource, gpu, false), replacement, other);
        v.submit(&g, false).unwrap();
        g.build
    };
    // The builds standing when the batch is sized, by another list.
    let standing = [overtaken, twice].map(|at| submit_on(at, at, false));
    // The batch claims every destination before its preparation.
    let mut access = ListAccess::new(ours);
    {
        let mut active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        for at in [overtaken, twice, twice, fresh] {
            assert!(access.write(&mut active, at));
        }
    }
    // The other list replaces both (submitted) before the batch publishes.
    let replaced = [overtaken, twice].map(|at| submit_on(at, at + 0x100, true));
    let mut batch = vec![
        accepted(0, overtaken, Some(standing[0]), &resource),
        accepted(1, twice, Some(standing[1]), &resource),
        // The repeat is read again (`DestBatch`): sized against the replacement.
        accepted(2, twice, Some(replaced[1]), &resource),
        accepted(3, fresh, None, &resource),
    ];
    let (mut writes, mut scratch_len, mut build_memory, mut build_resources) = (Vec::new(), 0u64, Vec::new(), Vec::new());
    let (mut slots, mut recording, mut descs) = (0u32, Recordings::default(), Vec::new());
    #[cfg(feature = "diagnostics")]
    let mut published = Vec::new();
    let mut into = PublishedInto {
        list: ours,
        writes: &mut writes,
        scratch_len: &mut scratch_len,
        build_memory: &mut build_memory,
        build_resources: Some(&mut build_resources),
        slots: &mut slots,
        recording: &mut recording,
        descs: &mut descs,
        #[cfg(feature = "diagnostics")]
        published: &mut published,
    };
    publish_builds(&mut batch, &mut into, &mut access);
    assert!(batch.is_empty());
    assert_eq!(descs.iter().map(|d| d.1).collect::<Vec<_>>(), [2, 3], "only the current builds publish");
    assert_eq!(build_memory.len(), 2);
    {
        let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!active.contains_key(&overtaken), "the overtaken build's claim went back");
        // (each with the kind of what it published, which a copy behind it is checked by)
        let claims = |at: u64| active[&at].writers.iter().map(|w| (w.list, w.kind)).collect::<Vec<_>>();
        let kinds: Vec<_> = recording.writes.iter().map(|(_, g)| g.kind).collect();
        assert_eq!(claims(twice), [(ours, kinds[0])], "the accepted repeat keeps its one claim");
        assert_eq!(claims(fresh), [(ours, kinds[1])]);
    }
    let mut claimed = access.writes.clone();
    claimed.sort_unstable();
    assert_eq!(claimed, [twice, fresh]);
    {
        // MAP, then COPY_ACCESS (each copy's claims go back as it drops).
        let guard = map_read();
        let m = guard.as_ref().unwrap();
        assert_eq!(m[&overtaken].build, replaced[0], "the newer writer stands");
        // The replacement's copy is pinned: no claim of ours is left on it.
        let mut copy = ListAccess::new(copier);
        assert!(copy.copy(overtaken, &m[&overtaken], 0x7A5E_0000_9000));
        assert_eq!(copy.read, Some(overtaken));
        // Ours stays the newest writer of `twice`: a foreign copy is refused.
        let mut refused = ListAccess::new(copier);
        assert!(!refused.copy(twice, &m[&twice], 0x7A5E_0000_A000));
    }
    // The unsubmitted recording rolls back our builds; then the rest goes.
    drop(recording);
    drop(access);
    let gone: Vec<_> = {
        let mut guard = map();
        let m = guard.as_mut().unwrap();
        assert!(!m.contains_key(&fresh));
        [overtaken, twice].map(|at| m.remove(&at)).into_iter().collect()
    };
    drop(gone);
    let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
    for at in [overtaken, twice, fresh, 0x7A5E_0000_9000, 0x7A5E_0000_A000] {
        assert!(!active.contains_key(&at), "claims of {at:#x} left");
    }
}

#[test]
fn repeated_show_requires_the_same_owner_even_when_the_va_matches() {
    let Some(device) = warp_device() else { return };
    let resource = warp_buffer(&device).unwrap();
    let mut versions = Versions::<Structure>::new();
    let mut shown = super::Shown { resource: resource.clone(), gpu: 256, generation: None };
    let mut slots = super::Slots::default();
    slots.by_handle.insert(1, (2, None));
    assert!(!slots.shows(1, 2, &shown));
    slots.by_handle.insert(1, (2, Some(shown.clone())));
    assert!(slots.shows(1, 2, &shown));
    assert!(!slots.shows(1, 3, &shown));
    shown.generation = Some(versions.record(structure(&resource, 256, true)));
    assert!(!slots.shows(1, 2, &shown));
    slots.by_handle.insert(1, (2, Some(shown.clone())));
    assert!(slots.shows(1, 2, &shown));
    shown.generation = Some(versions.record(structure(&resource, 256, true)));
    assert!(!slots.shows(1, 2, &shown));
}

#[test]
fn detached_tlas_sees_first_submissions_recorded_late_in_reverse_order() {
    // Snapshot first, before the detached BLAS translators have even
    // entered MAP. Only one name has a reserved row.
    let table = [512, 0x8000];
    let mut map = std::collections::BTreeMap::<u64, Versions<u64>>::new();
    let mut arrivals = super::Arrivals::default();
    let mut writes = Vec::new();
    for name in [1024, 768, 512, 256] {
        let v = map.entry(name).or_insert_with(Versions::new);
        writes.push((name, v.record_on(name * 16, false, name)));
    }
    assert!(arrivals.absent(10, &table, &map).is_empty());
    // A later refit has translated but must not get ahead of the
    // first submitted build. One list is cancelled altogether.
    let later = map.get_mut(&256).unwrap().record_on(99, false, 99);
    for (name, g) in writes {
        let v = map.get_mut(&name).unwrap();
        if name == 1024 {
            v.take_pending(&g);
            continue;
        }
        v.submit(&g, false).unwrap();
        arrivals.note(11, name, g.allocation);
    }
    let rows = arrivals.absent(10, &table, &map);
    assert_eq!(rows.iter().map(|(name, g)| (*name, g.data)).collect::<Vec<_>>(), [(256, 4096), (768, 12288)]);
    let active_misses = [256, 512, 768].into_iter().filter(|name| {
        table[0] != *name && rows.binary_search_by_key(name, |r| r.0).is_err()
    }).count();
    assert_eq!(active_misses, 0);
    let owner = rows[0].1.clone();
    assert!(arrivals.absent(11, &table, &map).is_empty());
    let v = map.get_mut(&256).unwrap();
    v.submit(&later, false).unwrap();
    let replacement = v.record_on(4096, true, 101);
    v.submit(&replacement, false).unwrap();
    assert_eq!(arrivals.absent(10, &table, &map).len(), 1, "a recycled name cannot revive the old row");
    assert_eq!(owner.data, 4096, "the first submission keeps its owner for replay");
}

#[test]
fn late_rows_resolve_only_the_exact_submitted_build_and_preserve_sorted_lookup() {
    let mut v = Versions::<i32>::new();
    let stale = v.record_on(1, false, 8);
    v.take_pending(&stale);
    let live = v.record_on(2, true, 9);
    let mut names = Vec::new();
    let mut offsets = Vec::new();
    for i in 1..=7 {
        names.extend([i * 256, i * 512]);
        offsets.push(i as u32 * 4);
    }
    let row = |row, g: &Arc<super::Generation<i32>>| super::PendingRow { row, build: g.build, allocation: g.allocation };
    let pending = [row(0, &stale), row(1, &stale), row(3, &live), row(4, &stale), row(5, &stale), row(6, &live)];
    let resolve = |v: &Versions<i32>| {
        let mut result = names.clone();
        let mut copies = offsets.clone();
        let missed = super::resolve_rows(&names, &offsets, &pending,
            |_, _, _, p| v.submitted.as_ref().is_some_and(|g| super::row_stands(g, p, |_| false)),
            |row, pair, offset| {
                result[2 * row..2 * row + 2].copy_from_slice(&pair);
                copies[row] = offset;
            });
        (result, copies, missed)
    };
    assert_eq!(resolve(&v).2, 6, "nothing submitted");
    v.submit(&live, false).unwrap();
    let (result, copies, missed) = resolve(&v);
    assert_eq!(missed, 4);
    assert_eq!(copies, [super::NONE, super::NONE, 12, 16, 16, 16, 28]);
    for (row, index) in [0, 0, 3, 4, 4, 4, 7].into_iter().enumerate() {
        assert_eq!(&result[2 * row..2 * row + 2], &[index * 256, index * 512]);
    }
    let replacement = v.record_on(3, true, 10);
    v.submit(&replacement, false).unwrap();
    assert_eq!(resolve(&v).2, 6, "a recycled address cannot revive a row");
}

/// Submit ahead: a top level recorded before an earlier submission's first
/// build ran reserves the newest pending writer, a later recording's refit in
/// place. The earlier build, submitted first, stands for the row when its
/// bytes are the row's; another allocation or other bytes never do.
#[test]
fn a_late_row_stands_on_the_earlier_build_of_its_allocation() {
    let mut v = Versions::<(u64, u32)>::new();
    let first = v.record_on((0x1000, 64), false, 1);
    let refit = v.record_on((0x1000, 64), false, 2);
    assert_eq!(first.allocation, refit.allocation, "a refit in place keeps the allocation");
    let row = super::PendingRow { row: 0, build: refit.build, allocation: refit.allocation };
    let same = |g: &super::Generation<(u64, u32)>| super::row_stands(g, &row, |d| *d == (0x1000, 64));
    v.submit(&first, false).unwrap();
    assert!(same(v.submitted.as_ref().unwrap()), "the earlier build at the same bytes");
    assert!(!super::row_stands(v.submitted.as_ref().unwrap(), &row, |_| false), "other bytes");
    v.submit(&refit, false).unwrap();
    assert!(same(v.submitted.as_ref().unwrap()), "the reserved build itself");
    let moved = v.record_on((0x1000, 64), true, 3);
    v.submit(&moved, false).unwrap();
    assert!(!same(v.submitted.as_ref().unwrap()), "a replacement at the same address");
}

#[test]
fn volatile_buckets_rebase_pending_rows_and_pin_their_owners() {
    let Some(device) = warp_device() else { return };
    let r = warp_buffer(&device).unwrap();
    let mut map = BTreeMap::<u64, Versions<Structure>>::new();
    for (addr, list) in [(256, 1), (512, 2), (1 << 22, 3), (2 << 22, 4)] {
        let v = map.entry(addr).or_insert_with(Versions::new);
        let g = v.record_on(structure(&r, addr, false), false, list);
        if list == 1 || list == 3 {
            v.submit(&g, false).unwrap();
        }
    }
    let mut chunks = super::LiveChunks::new();
    for id in [10, 2, 4] {
        let part = super::live_chunked_in(&mut chunks, &map, &mut Vec::new(),
            |entries| super::LivePart::collect(entries, id, 0));
        assert!(part.scoped);
        if super::tl_refit_every().is_some() {
            assert!(part.pending.is_empty());
            continue;
        }
        assert_eq!(part.offsets.len(), 4);
        assert_eq!(part.holds.chunks.len(), 3);
        let expected = [(1, 512), (3, 2 << 22)].into_iter()
            .filter(|(_, a)| map[a].list != id)
            .map(|(row, a)| super::PendingRow { row, build: map[&a].build, allocation: map[&a].allocation })
            .collect::<Vec<_>>();
        assert_eq!(part.pending, expected);
    }
}

/// The final locked pass checks the epoch on every path: a concurrent
/// `show()` that retargets a slot after the dispatch's snapshot (on the
/// fast path, no slot stale or unmade) is read again under the lock, so
/// the dispatch keeps the new title's structure and its readers, and the
/// earlier read is handed back to be dropped with no lock held.
#[test]
fn final_pass_reads_slots_again_after_a_concurrent_show() {
    let Some(device) = warp_device() else {
        eprintln!("no WARP device: slot epoch check skipped");
        return;
    };
    let resource = warp_buffer(&device).expect("a WARP buffer");
    let handle = 0x7A5E_5107_0000u64;
    let (old_title, new_title) = (0x7A5E_0000_B000u64, 0x7A5E_0000_C000);
    let make = |title: u64| {
        let mut guard = map();
        let v = guard.get_or_insert_default().entry(title).or_insert_with(Versions::new);
        let g = v.record_on(structure(&resource, title, true), false, 0x7A5E_0004);
        v.submit(&g, false).unwrap();
        g
    };
    let (old, new) = (make(old_title), make(new_title));
    let shown = |g: &Arc<super::Generation>| Shown { resource: resource.clone(), gpu: g.gpu, generation: Some(g.clone()) };
    heap_slots_mut().get_or_insert_with(Default::default).by_handle.insert(handle, (old_title, Some(shown(&old))));
    // The dispatch's snapshot: the slot shows the old title.
    let (mut slots, epoch) = slots_snapshot();
    assert!(slots.iter().any(|s| s.handle == handle && s.title == old_title));
    // A concurrent show() retargets the slot before the final pass.
    heap_slots_mut().get_or_insert_with(Default::default).by_handle.insert(handle, (new_title, Some(shown(&new))));
    let mut held = smallvec::SmallVec::new();
    let retired = slot_owners(&mut slots, epoch, &mut held);
    assert!(retired.iter().any(|s| s.handle == handle && s.title == old_title), "the earlier read is handed back");
    let slot = slots.iter().find(|s| s.handle == handle).unwrap();
    assert_eq!(slot.title, new_title);
    assert!(matches!(&slot.now, Some(SlotNow::Generation(g)) if Arc::ptr_eq(g, &new)));
    assert!(held.iter().any(|g| Arc::ptr_eq(g, &new)), "the new title's readers are kept");
    assert!(!held.iter().any(|g| Arc::ptr_eq(g, &old)), "the old title's are not");
    drop(retired);
    // Read at the current epoch, the pass keeps what it was given (other
    // tests may move the epoch meanwhile: the outcome is checked, not the path).
    let (mut again, at) = slots_snapshot();
    held.clear();
    drop(slot_owners(&mut again, at, &mut held));
    assert!(again.iter().any(|s| s.handle == handle && s.title == new_title));
    assert!(held.iter().any(|g| Arc::ptr_eq(g, &new)));
    drop((slots, again, held));
    let slot = heap_slots_mut().as_mut().and_then(|s| s.by_handle.remove(&handle));
    drop(slot);
    let gone: Vec<_> = {
        let mut guard = map();
        let m = guard.as_mut().unwrap();
        [old_title, new_title].map(|t| m.remove(&t)).into_iter().collect()
    };
    drop(gone);
}

#[test]
fn destination_repeats_are_flagged() {
    let mut m: BTreeMap<u64, Versions<u32>> = BTreeMap::new();
    let a = m.entry(0x100).or_insert_with(Versions::new).record_on(1, false, 1);
    assert!(still_previous(&m, 0x100, Some(a.build)));
    assert!(still_previous(&m, 0x200, None));
    m.entry(0x200).or_insert_with(Versions::new).record_on(2, false, 2);
    assert!(!still_previous(&m, 0x200, None), "a newer writer stands");
    let mut dests = DestBatch::default();
    assert!(!dests.repeat(0x100));
    assert!(!dests.repeat(0x200));
    assert!(dests.repeat(0x100));
}

/// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
#[test]
fn cross_list_refit_promotes_to_full_build_and_same_batch_blas_is_visible() {
    // List 10 records an unsubmitted BLAS; list 20 must not treat it as a refit source.
    let mut v: Versions<u32> = Versions::new();
    let blas_l10 = v.record_on(1, false, 10);
    assert!(v.for_list(20).is_none(), "foreign unsubmitted BLAS is invisible to list 20");
    let flags = super::resolved_build_flags(super::ALLOW_UPDATE | super::PERFORM_UPDATE, None, false, 0x1234);
    assert_eq!(flags & super::PERFORM_UPDATE, 0, "cross-list refit promotes safely to full build");
    // The map's newest build is still list 10's: what `still_previous` checks list 20 against.
    assert_eq!(v.latest().map(|g| g.build), Some(blas_l10.build));

    // Same-list BLAS published on list 10 IS visible to a same-batch TLAS on list 10.
    assert!(Arc::ptr_eq(v.for_list(10).unwrap(), &blas_l10));
    // Once submitted, list 20 sees the submitted BLAS for refits too.
    assert!(v.submit(&blas_l10, false).is_some());
    assert!(Arc::ptr_eq(v.for_list(20).unwrap(), &blas_l10));
    // A newer foreign pending writer leaves list 20 on the submitted source,
    // while the optimistic check sees the newer build.
    let blas_l30 = v.record_on(2, false, 30);
    assert!(Arc::ptr_eq(v.for_list(20).unwrap(), &blas_l10));
    assert_eq!(v.latest().map(|g| g.build), Some(blas_l30.build));
}

/// Asserts `barriers` are scoped UAV barriers on `expected`, in order.
fn assert_scoped(barriers: &[D3D12_RESOURCE_BARRIER], expected: &[&ID3D12Resource]) {
    assert_eq!(barriers.len(), expected.len());
    for (b, r) in barriers.iter().zip(expected) {
        assert_eq!(b.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        // SAFETY: UAV barriers just built.
        let on = unsafe { b.Anonymous.UAV.pResource.as_ref().map(Interface::as_raw) };
        assert_eq!(on, Some(r.as_raw()), "a barrier on each buffer copied into, never a global one");
    }
}

/// No copy: no barrier (never a global one). Two buffers, one copied
/// into twice: one scoped barrier each. Ten buffers (past the eight
/// inline, so the set spills to the heap), each copied into twice: ten
/// barriers, in first-copied order.
#[test]
fn post_copy_barriers_are_scoped_and_deduplicated() {
    assert!(PostCopyBarriers::default().barriers().is_empty());
    let Some(device) = warp_device() else {
        eprintln!("no WARP device: scoped barrier check skipped");
        return;
    };
    let buffers: Vec<ID3D12Resource> = (0..10).map(|_| warp_buffer(&device).expect("a WARP buffer")).collect();
    let mut two = PostCopyBarriers::default();
    two.push(&buffers[0]);
    two.push(&buffers[1]);
    two.push(&buffers[0]);
    assert!(!two.buffers.spilled());
    assert_scoped(&two.barriers(), &[&buffers[0], &buffers[1]]);
    let mut many = PostCopyBarriers::default();
    for b in buffers.iter().chain(buffers.iter().rev()) {
        many.push(b);
    }
    assert!(many.buffers.spilled(), "more than the inline eight");
    assert_eq!(many.buffers.len(), buffers.len());
    assert_scoped(&many.barriers(), &buffers.iter().collect::<Vec<_>>());
}

/// A standalone WARP device (none: no WARP here).
pub(super) fn warp_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;
    // SAFETY: a standalone WARP device.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
        device
    }
}

/// A small committed UAV buffer on `device`.
fn warp_buffer(device: &ID3D12Device) -> Option<ID3D12Resource> {
    warp_buffer_of(device, 256)
}

pub(super) fn warp_buffer_of(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: a committed buffer on a live device.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: size,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_UNKNOWN,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .ok()?;
    }
    r
}
