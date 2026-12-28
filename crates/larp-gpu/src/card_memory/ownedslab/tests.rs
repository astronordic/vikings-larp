use super::*;

#[test]
fn auto_reuses_shared_ranges_and_gates_card_ranges_at_three_quarters() {
    for value in [Some(" auto "), Some("AUTO")] {
        let mode = Reuse::parse(value);
        assert_eq!(mode.want(true, || unreachable!()), Want::Any);
        let card = |budget, used| mode.want(false, || {
            card_pressure(crate::cardmem::Figures { budget, used, system: budget })
        });
        assert_eq!(card(0, 0), Want::Fresh);
        assert_eq!(card(8 << 30, 0), Want::Zeroed);
        assert_eq!(card(10 << 30, 0), Want::Zeroed);
        assert_eq!(card(15280 << 20, 10172 << 20), Want::Fresh);
        assert_eq!(card(16 << 30, (12 << 30) - 1), Want::Fresh);
        assert_eq!(card(16 << 30, 12 << 30), Want::Zeroed);
        assert_eq!(card(16 << 30, 17 << 30), Want::Zeroed);
    }
    // Unset or not understood: on (VODKA v0.7.7 A1).
    assert_eq!(Reuse::parse(None), Reuse::On);
    assert_eq!(Reuse::parse(Some("unknown")), Reuse::On);
    for v in ["1", " On ", "TRUE", "yes", ""] {
        let mode = Reuse::parse(Some(v));
        assert_eq!(mode.want(false, || unreachable!()), Want::Zeroed);
        assert_eq!(mode.want(true, || unreachable!()), Want::Any);
    }
    for v in ["0", "OFF", " false ", "no"] {
        let mode = Reuse::parse(Some(v));
        assert_eq!(mode.want(false, || unreachable!()), Want::Fresh);
        assert_eq!(mode.want(true, || unreachable!()), Want::Fresh);
    }
}

#[test]
fn pressure_drop_skips_returned_ranges_until_reuse_resumes() {
    let mut free = Free { next: HEAP - ALIGN, ..Free::default() };
    free.zeroed(HEAP - 2 * ALIGN, ALIGN);
    assert!(free.dirty.give(0, ALIGN));
    assert_eq!(free.take(ALIGN, Want::Fresh), Some((HEAP - ALIGN, false)));
    assert_eq!(free.take(ALIGN, Want::Fresh), None);
    assert_eq!(free.take(ALIGN, Want::Zeroed), Some((HEAP - 2 * ALIGN, false)));
    assert_eq!(free.take(ALIGN, Want::Any), Some((0, true)));
}

fn counts() -> &'static Counts {
    Box::leak(Box::default())
}

#[test]
fn card_heaps_are_small_and_hold_the_largest_copy_four_times() {
    let c = counts();
    let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
    let mut made = 0;
    let placed: Vec<_> = (0..5)
        .map(|_| slabs.place_with_gone(LARGEST, Want::Zeroed, false, || { made += 1; Some(made) }).placed.unwrap())
        .collect();
    // Four in the first heap, the fifth in a second.
    assert_eq!(placed.iter().map(|p| (p.0, p.1)).collect::<Vec<_>>(), [(1, 0), (1, LARGEST), (1, 2 * LARGEST), (1, 3 * LARGEST), (2, 0)]);
    assert_eq!(c.kept.load(Relaxed), 2 * CARD_HEAP);
    assert_eq!(fit_in(CARD_HEAP - ALIGN, ALIGN, CARD_HEAP), Some((CARD_HEAP - ALIGN, CARD_HEAP)));
    assert_eq!(fit_in(CARD_HEAP - ALIGN, 2 * ALIGN, CARD_HEAP), None);
    drop(placed);
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, CARD_HEAP));
}

#[test]
fn owned_and_uploaded_copies_never_share_a_heap() {
    let c = counts();
    let owned = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
    let uploaded = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
    let a = place_owned(&owned, ALIGN, true, || Some(1)).unwrap();
    let b = place_owned(&uploaded, ALIGN, true, || Some(2)).unwrap();
    let a2 = place_owned(&owned, ALIGN, true, || unreachable!()).unwrap();
    assert_eq!((a.0, b.0, a2.0), (1, 2, 1));
    // One budget for both.
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (3 * ALIGN, 2 * CARD_HEAP));
    drop((a, b, a2));
}

fn set_next<H>(slabs: &Mutex<Slabs<H>>, next: u64) {
    lock(&lock(slabs).now.as_ref().unwrap().free).next = next;
}

#[test]
fn replaced_heap_releases_after_unlock_even_when_growth_fails() {
    struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(slabs) = self.0.upgrade() {
                assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                self.1.fetch_add(1, Relaxed);
            }
        }
    }

    for grow in [true, false] {
        let c = counts();
        let slabs = Arc::new(Mutex::new(Slabs::new(c)));
        let released = Arc::new(AtomicU64::new(0));
        let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
        drop(place_owned(&slabs, ALIGN, true, || Some(make())).unwrap());
        set_next(&slabs, HEAP);
        let next = place_owned(&slabs, ALIGN, true, || grow.then(make));
        assert_eq!(released.load(Relaxed), 1);
        assert_eq!(next.is_some(), grow);
        assert_eq!(slabs.lock().unwrap().now.is_some(), grow);
        assert_eq!(c.kept.load(Relaxed), if grow { HEAP } else { 0 });
        assert_eq!(c.live.load(Relaxed), if grow { ALIGN } else { 0 });
    }
}

#[test]
fn failed_growth_preserves_outstanding_placements_and_allows_retry() {
    let c = counts();
    let slabs = Mutex::new(Slabs::new(c));
    let old = place_owned(&slabs, ALIGN, true, || Some(1)).unwrap();
    set_next(&slabs, HEAP);
    assert!(place_owned(&slabs, ALIGN, true, || None).is_none());
    assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
    let new = place_owned(&slabs, ALIGN, true, || Some(2)).unwrap();
    assert_eq!((new.0, new.1), (2, 0));
    assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
    drop(old);
    assert_eq!((c.kept.load(Relaxed), c.live.load(Relaxed)), (HEAP, ALIGN));
}

#[test]
fn disabled_copy_slabs_fall_back_without_allocating_or_consuming_a_range() {
    let c = counts();
    let slabs = Mutex::new(Slabs::new(c));
    assert!(place_owned(&slabs, ALIGN, false, || unreachable!()).is_none());
    assert!(place_owned(&slabs, ALIGN, true, || None).is_none());
    let a = place_owned(&slabs, ALIGN, true, || Some(1u32)).unwrap();
    assert!(place_owned(&slabs, ALIGN, false, || unreachable!()).is_none());
    let b = place_owned(&slabs, ALIGN, true, || unreachable!()).unwrap();
    assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * ALIGN, HEAP));
}

#[test]
fn shared_placements_match_the_committed_buffer_mapping_and_have_their_own_budget() {
    use windows::Win32::Graphics::Direct3D12::*;
    let shared = properties(true);
    assert_eq!(shared.Type, D3D12_HEAP_TYPE_CUSTOM);
    assert_eq!(shared.CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
    assert_eq!(shared.MemoryPoolPreference, D3D12_MEMORY_POOL_L0);
    assert_eq!(properties(false).Type, D3D12_HEAP_TYPE_DEFAULT);
    assert!(!std::ptr::eq(&COUNTS, &SHARED_COUNTS));
    assert!(shadow_buffer(0, true).is_none());
    assert!(shadow_buffer(LARGEST + 1, false).is_none());
}

#[test]
fn copies_are_placed_one_after_another_on_64_kib() {
    assert_eq!(fit(0, 1), Some((0, ALIGN)));
    assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
    assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
}

#[test]
fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
    assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
    assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
    assert_eq!(fit(HEAP, 1), None);
    assert_eq!(fit(u64::MAX - 1, ALIGN), None);
}

#[test]
fn the_largest_copy_fits_a_fresh_heap_many_times() {
    const { assert!(LARGEST <= HEAP / 16) };
    assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
}

#[test]
fn copies_and_heaps_are_counted_until_let_go() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let a = slabs.place(1, || Some(1)).unwrap();
    let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
    assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
    assert_eq!(
        (c.live.load(Relaxed), c.kept.load(Relaxed)),
        (3 * ALIGN, HEAP)
    );
    assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
    drop((a, b));
    assert_eq!(c.live.load(Relaxed), 0);
    // The heap placed in now is still kept.
    assert_eq!(c.kept.load(Relaxed), HEAP);
    slabs.now = None;
    assert_eq!(c.kept.load(Relaxed), 0);
}

// ----- Free lists -----

#[test]
fn adjacent_returns_extend_only_the_tail_and_reject_overflow() {
    let mut f = FreeList::default();
    for at in [0, 3, 4, 5] {
        assert!(f.give(at * ALIGN, ALIGN));
    }
    assert_eq!(f.ranges, [(0, ALIGN), (3 * ALIGN, 3 * ALIGN)]);
    assert!(!f.give(6 * ALIGN, u64::MAX));
    assert!(!f.give(5 * ALIGN, ALIGN));
    assert_eq!(f.bytes, 4 * ALIGN);
}

#[test]
fn free_ranges_coalesce_with_both_neighbours() {
    let mut f = FreeList::default();
    assert!(f.give(4 * ALIGN, ALIGN));
    assert!(f.give(0, ALIGN));
    assert!(f.give(2 * ALIGN, ALIGN));
    assert_eq!(f.ranges, [(0, ALIGN), (2 * ALIGN, ALIGN), (4 * ALIGN, ALIGN)]);
    // Touching the one before.
    assert!(f.give(ALIGN, ALIGN / 2));
    assert_eq!(f.ranges[0], (0, ALIGN + ALIGN / 2));
    // Touching the one after.
    assert!(f.give(3 * ALIGN + ALIGN / 2, ALIGN / 2));
    assert_eq!(f.ranges[2], (3 * ALIGN + ALIGN / 2, ALIGN + ALIGN / 2));
    // Touching both: one range.
    assert!(f.give(ALIGN + ALIGN / 2, ALIGN / 2));
    assert!(f.give(3 * ALIGN, ALIGN / 2));
    assert_eq!(f.ranges, [(0, 5 * ALIGN)]);
    assert_eq!(f.bytes, 5 * ALIGN);
}

#[test]
fn a_range_free_already_is_not_given_twice() {
    let mut f = FreeList::default();
    assert!(f.give(ALIGN, 2 * ALIGN));
    for (at, len) in [(ALIGN, ALIGN), (0, 2 * ALIGN), (2 * ALIGN, 2 * ALIGN), (0, 8 * ALIGN), (u64::MAX, 2)] {
        assert!(!f.give(at, len), "{at:#x}+{len:#x}");
    }
    assert_eq!((f.ranges.clone(), f.bytes), (vec![(ALIGN, 2 * ALIGN)], 2 * ALIGN));
    assert!(f.give(0, 0));
    assert_eq!(f.bytes, 2 * ALIGN);
}

#[test]
fn first_fit_splits_a_range_and_keeps_alignment() {
    let mut f = FreeList::default();
    f.give(0, ALIGN);
    f.give(2 * ALIGN + 4096, 5 * ALIGN);
    // Too big for the first; the second's first aligned offset.
    assert_eq!(f.take(2 * ALIGN, ALIGN), Some(3 * ALIGN));
    assert_eq!(f.ranges, [(0, ALIGN), (2 * ALIGN + 4096, ALIGN - 4096), (5 * ALIGN, 2 * ALIGN + 4096)]);
    // Fits the first exactly: removed.
    assert_eq!(f.take(ALIGN, ALIGN), Some(0));
    assert_eq!(f.ranges, [(2 * ALIGN + 4096, ALIGN - 4096), (5 * ALIGN, 2 * ALIGN + 4096)]);
    assert_eq!(f.take(3 * ALIGN, ALIGN), None);
    assert_eq!(f.take(2 * ALIGN, ALIGN), Some(5 * ALIGN));
    assert_eq!(f.bytes, ALIGN - 4096 + 4096);
    assert_eq!(f.take(0, ALIGN), None);
}

#[test]
fn take_front_and_take_ending_at() {
    let mut f = FreeList::default();
    for at in [0, 2, 4, 6] {
        f.give(at * ALIGN, ALIGN);
    }
    assert_eq!(f.take_front(2 * ALIGN).as_slice(), [(0, ALIGN), (2 * ALIGN, ALIGN)]);
    // One range at least, even past the most.
    assert_eq!(f.take_front(1).as_slice(), [(4 * ALIGN, ALIGN)]);
    assert_eq!(f.take_ending_at(6 * ALIGN), None);
    assert_eq!(f.take_ending_at(7 * ALIGN), Some(6 * ALIGN));
    assert_eq!((f.ranges.len(), f.bytes), (0, 0));
    assert!(f.take_front(ALIGN).is_empty());
}

// ----- Reuse -----

/// Places `n` copies of `size` bytes in `slabs`, made heaps numbered
/// from 1.
fn fill(slabs: &mut Slabs<u32>, n: usize, size: u64, want: Want, made: &mut u32) -> Vec<(u32, u64, Placed<u32>)> {
    (0..n)
        .map(|_| {
            slabs
                .place_with_gone(size, want, false, || {
                    *made += 1;
                    Some(*made)
                })
                .placed
                .unwrap()
        })
        .collect()
}

#[test]
fn a_range_comes_back_only_when_its_buffer_goes() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let mut all = fill(&mut slabs, 16, ALIGN, Want::Zeroed, &mut made);
    let (_, at, mut placed) = all.remove(3);
    let lease = placed.take_lease().unwrap();
    // The copy is let go; a slot still keeps its buffer.
    drop(placed);
    assert_eq!(c.live.load(Relaxed), 15 * ALIGN);
    assert_eq!(c.dirty.load(Relaxed), 0);
    let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!((next.0, next.1), (1, 16 * ALIGN), "a range not given back yet");
    // The buffer goes: its range is free, holding its bytes.
    drop(lease);
    assert_eq!(c.dirty.load(Relaxed), ALIGN);
    // (Fresh bytes past the cursor go first.)
    set_next_of(&slabs, HEAP);
    let again = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!((again.0, again.1, again.2.dirty), (1, at, true));
    assert_eq!(c.dirty.load(Relaxed), 0);
    assert_eq!(made, 1);
}

#[test]
fn a_copy_never_attached_keeps_its_range_for_good() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let first = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    drop(first);
    assert_eq!(c.dirty.load(Relaxed), 0);
    set_next_of(&slabs, HEAP);
    // Nothing free in the first heap: a second is made.
    let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!((next.0, next.1, made), (2, 0, 2));
}

#[test]
fn zeroed_placements_wait_for_zeroing_and_can_extend_into_fresh_space() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let mut all = fill(&mut slabs, 4, ALIGN, Want::Zeroed, &mut made);
    let leases: Vec<_> = all.iter_mut().skip(2).map(|p| p.2.take_lease().unwrap()).collect();
    all.truncate(2);
    drop(leases);
    let slab = slabs.now.clone().unwrap();
    assert_eq!(lock(&slab.free).dirty.ranges, [(2 * ALIGN, 2 * ALIGN)]);
    // Fresh bytes past the cursor, not the dirty ones.
    let fresh = fill(&mut slabs, 1, ALIGN, Want::Zeroed, &mut made).pop().unwrap();
    assert_eq!((fresh.1, fresh.2.dirty), (4 * ALIGN, false));
    drop(fresh);
    // Collected for zeroing, taken, zeroed.
    let placing = slabs.place_with_gone(ALIGN, Want::Zeroed, true, || unreachable!());
    assert_eq!(placing.placed.as_ref().map(|p| p.1), Some(5 * ALIGN));
    assert_eq!(placing.dirty.len(), 1);
    let taken = {
        let mut f = lock(&slab.free);
        let t = f.dirty.take_front(ZERO_BATCH);
        f.zeroing += 2 * ALIGN;
        t
    };
    c.dirty.fetch_sub(2 * ALIGN, Relaxed);
    assert_eq!(taken.as_slice(), [(2 * ALIGN, 2 * ALIGN)]);
    // Being zeroed: not handed out.
    let during = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!(during.1, 6 * ALIGN);
    lock(&slab.free).zeroed(2 * ALIGN, 2 * ALIGN);
    let after = fill(&mut slabs, 2, ALIGN, Want::Zeroed, &mut made);
    assert_eq!(after.iter().map(|p| (p.1, p.2.dirty)).collect::<Vec<_>>(), [(2 * ALIGN, false), (3 * ALIGN, false)]);
    // A clean tail stays distinct until reuse is allowed.
    let mut f = Free { next: 6 * ALIGN, zeroing: 2 * ALIGN, ..Free::default() };
    f.zeroed(4 * ALIGN, 2 * ALIGN);
    assert_eq!((f.next, f.clean.bytes, f.zeroing), (6 * ALIGN, 2 * ALIGN, 0));
    assert_eq!(f.take(3 * ALIGN, Want::Zeroed), Some((4 * ALIGN, false)));
    assert_eq!((f.next, f.clean.bytes), (7 * ALIGN, 0));
    drop((all, placing, during, after));
}

#[test]
fn older_heaps_are_filled_before_a_new_one_is_made() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let mut first = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
    set_next_of(&slabs, HEAP);
    let second = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made);
    assert_eq!((made, second[0].0, second[0].1), (2, 2, 0));
    // One copy of the first heap goes, buffer and all.
    let (_, at, mut gone) = first.remove(7);
    let lease = gone.take_lease().unwrap();
    drop((gone, lease));
    // The second heap is full: the first's range is used again.
    set_next_of(&slabs, HEAP);
    let again = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!((again.0, again.1, made), (1, at, 2));
    drop((first, second, again));
}

fn set_next_of(slabs: &Slabs<u32>, next: u64) {
    lock(&slabs.now.as_ref().unwrap().free).next = next;
}

#[test]
fn a_heap_whose_copies_and_buffers_all_went_is_let_go() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let mut first = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
    set_next_of(&slabs, HEAP);
    let second = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made);
    assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
    let leases: Vec<_> = first.iter_mut().map(|p| p.2.take_lease().unwrap()).collect();
    // The copies go, their buffers not yet: the heap stays.
    drop(first);
    assert_eq!(c.kept.load(Relaxed), 2 * HEAP);
    assert_eq!(c.dirty.load(Relaxed), 0);
    // The buffers go; the last takes the heap with it, and its ranges
    // to zero leave the count.
    drop(leases);
    assert_eq!(c.kept.load(Relaxed), HEAP);
    assert_eq!(c.dirty.load(Relaxed), 0);
    assert_eq!(c.live.load(Relaxed), ALIGN);
    let next = fill(&mut slabs, 1, ALIGN, Want::Any, &mut made).pop().unwrap();
    assert_eq!((next.0, next.1), (2, ALIGN));
    assert!(slabs.older.iter().all(|(w, _)| w.strong_count() == 0));
    drop((second, next));
}

#[test]
fn mixed_sizes_reuse_coalesced_ranges() {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut made = 0;
    let mut small = fill(&mut slabs, 16, ALIGN, Want::Any, &mut made);
    // Four neighbours go: one range of 256 KiB.
    let leases: Vec<_> = small.drain(4..8).map(|mut p| p.2.take_lease().unwrap()).collect();
    drop(leases);
    let slab = slabs.now.clone().unwrap();
    assert_eq!(lock(&slab.free).dirty.ranges, [(4 * ALIGN, 4 * ALIGN)]);
    set_next_of(&slabs, HEAP);
    let big = slabs.place_with_gone(4 * ALIGN - 1, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!((big.1, big.2.dirty), (4 * ALIGN, true));
    assert_eq!(lock(&slab.free).dirty.bytes, 0);
    drop((small, big));
}

#[test]
fn full_current_slab_rotates_without_a_redundant_hold() {
    let mut slabs = Slabs::<u32>::with_capacity(counts(), ALIGN);
    let first = slabs.place(ALIGN, || Some(1)).unwrap();
    let second = slabs.place_with_gone(ALIGN, Want::Any, false, || Some(2));
    assert_eq!(second.placed.as_ref().unwrap().0, 2);
    assert_eq!(second.gone.len(), 1);
    drop((first, second));
    let third = slabs.place(ALIGN, || Some(3)).unwrap();
    assert_eq!(third.0, 3);
    assert_eq!(slabs.older.len(), 1, "rotation prunes expired entries");
}

#[test]
fn full_older_heaps_need_no_temporary_holds_until_a_lease_returns() {
    let c = counts();
    let mut slabs = Slabs::<u32>::card(c);
    let mut made = 0;
    let mut copies = fill(&mut slabs, 8 * 4 + 1, LARGEST, Want::Zeroed, &mut made);
    assert_eq!(made, 9);
    let (_, at, mut placed) = copies.remove(1);
    let lease = placed.take_lease().unwrap();
    drop(placed);
    // Losing the shadow alone cannot make the live descriptor's bytes available.
    // Keep more than one large slot free in heap 9 so its fresh tail
    // does not tie the exact hole in heap 1 after retirement.
    let out = slabs.place_with_gone(ALIGN, Want::Any, true, || unreachable!());
    assert_eq!(out.placed.as_ref().unwrap().0, 9);
    assert_eq!(out.gone.len(), 1, "only the current heap in collect_dirty");
    assert!(!out.gone.spilled());
    assert!(out.dirty.is_empty());
    drop(lease);
    let out = slabs.place_with_gone(LARGEST, Want::Zeroed, true, || unreachable!());
    assert_eq!(out.placed.as_ref().unwrap().0, 9);
    assert_eq!(out.dirty.len(), 1);
    let (heap, offset, reused) = slabs.place_with_gone(LARGEST, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!((heap, offset, reused.dirty), (1, at, true));
    assert_eq!(slabs.older[0].1.load(Relaxed), 0);
    assert_eq!((c.dirty.load(Relaxed), c.reserved.load(Relaxed)), (0, 9 * CARD_HEAP));
}

#[test]
fn fragmented_zero_batches_preserve_offsets_and_accounting_across_inline_limit() {
    let mut free = FreeList::default();
    for i in 0..9 {
        assert!(free.give(i * 2 * ALIGN, ALIGN));
    }
    let first = free.take_front(4 * ALIGN);
    assert!(!first.spilled());
    assert_eq!(free.bytes, 5 * ALIGN);
    let rest = free.take_front(ZERO_BATCH);
    assert_eq!(free.bytes, 0);
    assert!(free.ranges.is_empty());
    assert_eq!(first.len() + rest.len(), 9);
    for (i, range) in first.iter().chain(&rest).enumerate() {
        assert_eq!(*range, (i as u64 * 2 * ALIGN, ALIGN));
    }
}

#[test]
fn a_copy_goes_to_the_fullest_heap_that_holds_it() {
    let c = counts();
    let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
    let mut made = 0;
    let per_heap = (CARD_HEAP / ALIGN) as usize;
    // Heap 1 full, heap 2 (placed in now) with one copy.
    let mut first = fill(&mut slabs, per_heap + 1, ALIGN, Want::Any, &mut made);
    assert_eq!((first[per_heap - 1].0, first[per_heap].0), (1, 2));
    // Two of heap 1's copies go: two ranges left there, 63 in heap 2.
    let leases: Vec<_> = first.drain(3..5).map(|mut p| p.2.take_lease().unwrap()).collect();
    drop(leases);
    // The fullest heap that holds it, not the one placed in now: heap 2
    // drains while heap 1 fills its holes.
    let (heap, at, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!((*heap, *at), (1, 3 * ALIGN));
    let (heap, at, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!((*heap, *at), (1, 4 * ALIGN));
    // Heap 1 full again: heap 2.
    let (heap, _, _) = &slabs.place_with_gone(ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!(*heap, 2);
    // A copy no heap's free bytes hold whole: the bump cursor of heap 2.
    let leases: Vec<_> = first.drain(10..11).map(|mut p| p.2.take_lease().unwrap()).collect();
    drop(leases);
    let (heap, _, _) = &slabs.place_with_gone(2 * ALIGN, Want::Any, false, || unreachable!()).placed.unwrap();
    assert_eq!(*heap, 2);
    drop(first);
}

#[test]
fn heaps_reserved_are_counted_from_before_they_are_made_until_they_go() {
    let c = counts();
    let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
    let placing = slabs.place_with_gone(ALIGN, Want::Zeroed, false, || {
        // While the heap is made it is reserved, not kept.
        assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (CARD_HEAP, 0));
        Some(1)
    });
    assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (CARD_HEAP, CARD_HEAP));
    // A heap the host refuses is reserved no longer.
    set_next_of(&slabs, CARD_HEAP);
    assert!(slabs.place_with_gone(ALIGN, Want::Fresh, false, || None).placed.is_none());
    assert_eq!(c.reserved.load(Relaxed), CARD_HEAP);
    drop(placing);
    drop(slabs);
    assert_eq!((c.reserved.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
}

#[test]
fn idle_card_spares_follow_pressure_and_spill_recovery() {
    for budget in [8_u64 << 30, 12 << 30, 16 << 30] {
        let f = crate::cardmem::Figures { budget, system: budget, used: 0 };
        let policy = |used, level, recovery| spare_idle(crate::cardmem::Figures { used, ..f }, false, level, recovery);
        assert_eq!(policy(0, 0, false), (budget <= 12 << 30).then_some((3_000, 90)));
        // A larger card first fills what its textures' heaps may hold free.
        let cold = f.target() / 5 * 4 + if budget > 12 << 30 { 1 << 30 } else { 0 };
        assert_eq!(policy(cold, 0, false), Some((3_000, 90)));
        if budget > 12 << 30 {
            assert_eq!(policy(cold - 1, 0, false), None);
        }
        assert_eq!(policy(0, 1, false), Some((1_000, 30)));
        assert_eq!(policy(f.target(), 0, false), Some((1_000, 30)));
        assert_eq!(policy(budget + 1, 0, false), Some((0, 0)));
        assert_eq!(policy(0, 0, true), Some((0, 0)));
    }
}

#[test]
fn dirty_or_zeroing_space_does_not_make_a_slab_look_full() {
    let c = counts();
    let mut slabs = Slabs::<u32>::with_capacity(c, 8 * ALIGN);
    let mut made = 0;
    let mut copies = fill(&mut slabs, 15, ALIGN, Want::Zeroed, &mut made);
    let mut returned = copies.remove(0);
    drop(returned.2.take_lease());
    let first = &copies[0].2.slab;
    // One reusable hole in heap 1. Heap 2 has a fresh tail but six dirty ranges.
    let mut free = lock(&first.free);
    let at = free.dirty.take(ALIGN, ALIGN).unwrap();
    c.dirty.fetch_sub(ALIGN, Relaxed);
    free.zeroed(at, ALIGN);
    drop(free);
    for copy in &mut copies[8..] {
        drop(copy.2.take_lease());
    }
    let second = slabs.now.as_ref().unwrap();
    let mut free = lock(&second.free);
    assert_eq!(free.slack(), 7 * ALIGN);
    free.dirty.take(ALIGN, ALIGN).unwrap();
    c.dirty.fetch_sub(ALIGN, Relaxed);
    free.zeroing += ALIGN;
    assert_eq!(free.slack(), 7 * ALIGN);
    drop(free);
    let placed = slabs.place(ALIGN, || unreachable!()).unwrap();
    assert_eq!((placed.0, placed.1), (1, 0));
}

#[test]
fn the_sweep_lets_only_an_empty_idle_heap_go() {
    let c = counts();
    let mut slabs = Slabs::<u32>::card(c);
    let placed = slabs.place(ALIGN, || Some(1)).unwrap();
    assert_eq!(c.kept.load(Relaxed), CARD_HEAP, "4 MiB card heaps on every card");
    // A copy in it: kept, idle or not.
    assert!(slabs.take_idle(|_| true).is_none());
    drop(placed);
    // Empty but not idle: kept.
    assert!(slabs.take_idle(|_| false).is_none());
    assert!(slabs.now.is_some());
    let gone = slabs.take_idle(|_| true);
    assert!(gone.is_some() && slabs.now.is_none());
    drop(gone);
    assert_eq!((c.kept.load(Relaxed), c.reserved.load(Relaxed)), (0, 0));
}

/// A route driven back and forth: a burst of copies made, then let go.
/// The card's heaps are 4 MiB on every card, so a survivor keeps 4 MiB,
/// and once the copies and their buffers are gone only the spare stays
/// until the sweep lets it go.
#[test]
fn copy_heaps_roll_back_after_a_burst_of_copies_goes() {
    let c = counts();
    let owned = Mutex::new(Slabs::<u32>::card(c));
    let uploaded = Mutex::new(Slabs::<u32>::card(c));
    let mut made = 0;
    let mut burst = Vec::new();
    for slabs in [&owned, &uploaded] {
        // Sixty-four copies of 256 KiB: sixteen to a heap, four heaps each.
        burst.extend(fill(&mut lock(slabs), 64, 4 * ALIGN, Want::Zeroed, &mut made));
    }
    assert_eq!((made, c.kept.load(Relaxed)), (8, 8 * CARD_HEAP));
    // One survivor in the first heap of each producer; the rest go with
    // their buffers.
    let mut keep = Vec::new();
    for (i, mut copy) in burst.into_iter().enumerate() {
        if i % 64 == 0 {
            keep.push(copy);
        } else {
            drop(copy.2.take_lease());
        }
    }
    // A survivor keeps its own 4 MiB heap, plus each producer's spare.
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (2 * 4 * ALIGN, 4 * CARD_HEAP));
    for mut copy in keep {
        drop(copy.2.take_lease());
    }
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 2 * CARD_HEAP));
    // Pressure over: the sweep lets the spares go (at once past the budget).
    let f = crate::cardmem::Figures { budget: 16 << 30, system: 16 << 30, used: (16 << 30) + 1 };
    assert_eq!(spare_idle(f, false, 0, false), Some((0, 0)));
    let gone: Vec<_> = [&owned, &uploaded].into_iter().filter_map(|s| lock(s).take_idle(|_| true)).collect();
    assert_eq!(gone.len(), 2);
    drop(gone);
    assert_eq!((c.kept.load(Relaxed), c.reserved.load(Relaxed), c.dirty.load(Relaxed)), (0, 0, 0));
}

/// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
/// later (never for `None`), and checks after each that the heaps kept
/// stay within twice the most copies alive so far, the slack and the
/// heap being filled. With `reuse`, a copy's buffer goes with it.
/// Returns the copies placed, those left to commit, and the bytes of
/// copies alive and of heaps kept at the end.
fn churn(reuse: bool, life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
    let c = counts();
    let mut slabs = Slabs::<u32>::new(c);
    let mut alive: std::collections::BTreeMap<u32, Vec<(Placed<u32>, Option<Lease<u32>>)>> = Default::default();
    let mut forever = Vec::new();
    let (mut placed, mut committed, mut most) = (0, 0, 0);
    for n in 0..200_000u32 {
        alive.remove(&n);
        match slabs.place_with_gone(ALIGN, Want::Any, false, || Some(n)).placed {
            Some((_, _, mut p)) => {
                placed += 1;
                let lease = if reuse { p.take_lease() } else { None };
                match life(n) {
                    Some(l) => alive.entry(n + l.max(1)).or_default().push((p, lease)),
                    None => forever.push((p, lease)),
                }
            }
            None => committed += 1,
        }
        let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
        most = most.max(live);
        assert!(
            kept <= 2 * most + SLACK + HEAP,
            "kept {kept} most alive {most} at {n}"
        );
    }
    (
        placed,
        committed,
        c.live.load(Relaxed),
        c.kept.load(Relaxed),
    )
}

/// Copies let go after a few hundred others, as a frame's are: all are
/// placed.
#[test]
fn short_lived_copies_are_all_placed() {
    for reuse in [false, true] {
        let (placed, committed, _, kept) = churn(reuse, |n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }
}

/// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
/// within the bound, and every copy is placed or committed.
#[test]
fn staggered_lifetimes_stay_within_the_bound() {
    for reuse in [false, true] {
        let (placed, committed, _, _) = churn(reuse, |n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }
}

/// One copy in seven kept for good pins every heap: without reuse, past
/// the bound the rest are committed on their own; with it, the ranges
/// of the others are placed again, every copy is placed, and the heaps
/// kept hold little more than the copies alive.
#[test]
fn copies_kept_for_good_pin_heaps_only_without_reuse() {
    let (placed, committed, _, _) = churn(false, |n| (n % 7 != 0).then_some(300));
    assert!(
        placed > 0 && committed > 0,
        "placed {placed} committed {committed}"
    );
    let (placed, committed, live, kept) = churn(true, |n| (n % 7 != 0).then_some(300));
    assert_eq!((placed, committed), (200_000, 0));
    assert!(kept <= live + 3 * HEAP, "kept {kept} live {live}");
}

// VODKA v0.7.7 `f6426ea` 8 GB pieces (GPL-3.0-or-later).

#[test]
fn bin_heaps_hold_a_few_copies_of_their_class_and_shrink_with_slack() {
    assert_eq!(bin_capacity(ALIGN, 0), 8 * ALIGN);
    assert_eq!(bin_capacity(ALIGN, 64 << 20), 4 * ALIGN);
    assert_eq!(bin_capacity(ALIGN, 128 << 20), 2 * ALIGN);
    assert_eq!(bin_capacity(4 * ALIGN, 0), 2 << 20);
    // never past 2 MiB, never under one copy
    assert_eq!(bin_capacity(LARGEST, 0), 2 << 20);
    assert_eq!(bin_capacity(LARGEST, 1 << 30), 2 << 20);
    for bytes in (1..=CLASSES as u64).map(|k| k * ALIGN) {
        for slack in [0, 64 << 20, 128 << 20] {
            let cap = bin_capacity(bytes, slack);
            assert!(cap >= bytes && cap <= 2 << 20 && cap % bytes == 0, "{bytes} {slack}: {cap}");
        }
    }
    assert_eq!(Sizing::Fixed(CARD_HEAP).capacity(ALIGN, 1 << 30), CARD_HEAP);
}

#[test]
fn copies_go_to_the_bin_of_their_producer_and_size_class() {
    assert_eq!((class(1), class(ALIGN), class(ALIGN + 1), class(LARGEST)), (0, 0, 1, CLASSES - 1));
    let is = |a: &Mutex<Slabs<ID3D12Heap>>, b: &Mutex<Slabs<ID3D12Heap>>| std::ptr::eq(a, b);
    assert!(is(card_slabs(false, 3 * ALIGN, false), &SLABS.0));
    assert!(is(card_slabs(true, 3 * ALIGN, false), &UPLOADED.0));
    assert!(is(card_slabs(false, 3 * ALIGN, true), &OWNED_BINS[2]));
    assert!(is(card_slabs(true, 3 * ALIGN - 1, true), &UPLOADED_BINS[2]));
    assert!(is(card_slabs(true, LARGEST, true), &UPLOADED_BINS[CLASSES - 1]));
    // (what no heap takes keeps the producer's heaps, which refuse it)
    assert!(is(card_slabs(false, 0, true), &SLABS.0));
    assert!(is(card_slabs(true, LARGEST + 1, true), &UPLOADED.0));
}

#[test]
fn a_bin_fills_heaps_of_its_class_and_reuses_their_ranges_exactly() {
    let c = counts();
    let mut slabs = Slabs::<u32>::binned(c);
    let mut made = Vec::new();
    let mut placed: Vec<_> = (0..9)
        .map(|_| {
            slabs
                .place_sized(ALIGN, Want::Zeroed, false, |cap| {
                    made.push(cap);
                    Some(made.len() as u32)
                })
                .placed
                .unwrap()
        })
        .collect();
    // eight in a heap of eight copies, the ninth in a second, smaller with the slack
    assert_eq!(made, [8 * ALIGN, 8 * ALIGN]);
    assert_eq!(placed.iter().filter(|p| p.0 == 1).count(), 8);
    assert_eq!(c.kept.load(Relaxed), 16 * ALIGN);
    // a range given back (and zeroed) is the next copy's
    let (_, at, mut gone) = placed.remove(3);
    let lease = gone.take_lease().unwrap();
    drop(gone);
    drop(lease);
    let slab = slabs.older.iter().find_map(|(w, _)| w.upgrade()).unwrap();
    let (dirty_at, len) = lock(&slab.free).dirty.take_front(u64::MAX)[0];
    assert_eq!((dirty_at, len), (at, ALIGN));
    lock(&slab.free).zeroed(at, ALIGN);
    drop(slab);
    // (best fit: the exact hole of the older heap is filled first, then
    // the heap placed in last)
    let again = slabs.place_sized(ALIGN, Want::Zeroed, false, |_| unreachable!()).placed.unwrap();
    assert_eq!((again.0, again.1), (1, at));
    let rest: Vec<_> =
        (0..7).map(|_| slabs.place_sized(ALIGN, Want::Zeroed, false, |_| unreachable!()).placed.unwrap()).collect();
    assert!(rest.iter().all(|p| p.0 == 2));
    drop((placed, rest, again));
}

#[test]
fn the_budget_gate_asks_the_card_only_when_set() {
    assert!(growth_allowed(false, CARD_HEAP, |_| unreachable!()));
    assert!(growth_allowed(true, CARD_HEAP, |cap| cap == CARD_HEAP));
    assert!(!growth_allowed(true, CARD_HEAP, |_| false));
    // a refused heap consumes nothing: the copy is committed on its own
    let c = counts();
    let slabs = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
    let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |cap| {
        growth_allowed(true, cap, |_| false).then_some(1)
    });
    assert!(out.placed.is_none() && spare.is_none());
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
    let (out, _) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |cap| growth_allowed(true, cap, |_| true).then_some(2));
    assert_eq!(out.placed.as_ref().map(|p| (p.0, p.1)), Some((2, 0)));
}

#[test]
fn tight_and_over_budget_the_last_heap_goes_with_its_last_copy() {
    for spare_gone in [false, true] {
        let c = counts();
        let slabs = Mutex::new(Slabs::<u32>::with_capacity(c, CARD_HEAP));
        let (mut out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, spare_gone, |_| Some(1));
        let first = out.placed.take().unwrap();
        assert_eq!(spare.is_some(), spare_gone);
        drop((out, spare));
        // the next copy still goes to that heap while copies hold it
        let (mut out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, spare_gone, |_| unreachable!());
        let second = out.placed.take().unwrap();
        assert_eq!((second.0, second.1), (1, ALIGN));
        drop((out, spare));
        assert_eq!(lock(&slabs).now.is_some(), !spare_gone);
        drop((first, second));
        // held as the spare, or gone with its copies
        let kept = if spare_gone { 0 } else { CARD_HEAP };
        assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, kept));
    }
}

#[test]
fn a_spare_let_go_is_released_after_the_lock() {
    struct Probe(Weak<Mutex<Slabs<Arc<Probe>>>>, Arc<AtomicU64>);
    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(slabs) = self.0.upgrade() {
                assert!(slabs.try_lock().is_ok(), "heap released under the placement lock");
                self.1.fetch_add(1, Relaxed);
            }
        }
    }
    let c = counts();
    let slabs = Arc::new(Mutex::new(Slabs::with_capacity(c, CARD_HEAP)));
    let released = Arc::new(AtomicU64::new(0));
    let make = || Arc::new(Probe(Arc::downgrade(&slabs), released.clone()));
    let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, false, |_| Some(make()));
    drop((out, spare));
    assert_eq!(released.load(Relaxed), 0);
    // over budget on a tight card, a placement that fails lets go of the empty spare
    set_next(&slabs, CARD_HEAP);
    let (out, spare) = place_card(&slabs, ALIGN, Want::Zeroed, false, true, |_| None);
    assert!(out.placed.is_none());
    drop((out, spare));
    assert_eq!(released.load(Relaxed), 1);
    assert_eq!((c.live.load(Relaxed), c.kept.load(Relaxed)), (0, 0));
}

#[test]
fn sweeps_visit_only_enabled_card_pools() {
    assert_eq!(active_card_slabs(false).count(), 2);
    assert_eq!(active_card_slabs(true).count(), 2 + 2 * CLASSES);
}

#[test]
fn dirty_heaps_are_collected_for_zeroing_and_the_rest_let_go() {
    let c = counts();
    let mut slabs = Slabs::<u32>::with_capacity(c, CARD_HEAP);
    let (_, _, mut a) = slabs.place(ALIGN, || Some(1)).unwrap();
    let kept = slabs.place(ALIGN, || unreachable!()).unwrap();
    drop(a.take_lease());
    let (mut dirty, mut gone) = (Vec::new(), Deferred::new());
    let held = lock(&slabs.now.as_ref().unwrap().free);
    slabs.collect_dirty(&mut dirty, &mut gone);
    assert_eq!((dirty.len(), gone.len()), (0, 1));
    drop(held);
    gone.clear();
    slabs.collect_dirty(&mut dirty, &mut gone);
    assert_eq!((dirty.len(), gone.len()), (1, 0));
    drop((a, dirty));
    // no copy machinery here: nothing to flush, and no host to ask
    flush_zeros();
    drop(kept);
}
