use super::*;

const ALL_KINDS: [Kind; KINDS] = [
    Kind::Card, Kind::Upload, Kind::ReadBack, Kind::Shared, Kind::CardTilesFixed, Kind::CardGeometryTiles,
    Kind::CardMapped, Kind::CardObjects,
];

#[test]
fn free_mb_sums_fragments_and_spares_before_rounding_and_skips_released_heaps() {
    let fragments = || card_heap(2 << 20, &[(0, 384 << 10), (1 << 20, 384 << 10)]);
    let spare = card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
    assert_eq!(free_mb(&[fragments(), None, fragments(), spare]), 1 + (FIXED_TILE_HEAP >> 20));
}

#[test]
fn fullest_fit_skips_fragmented_heaps_and_keeps_first_tie() {
    let heaps = [
        None,
        card_heap(64, &[(0, 48)]),
        card_heap(64, &[(0, 8), (16, 8)]),
        card_heap(64, &[(0, 8), (24, 16)]),
        card_heap(64, &[(0, 24)]),
        card_heap(64, &[(32, 16)]),
    ];
    assert_eq!(fullest_fit(&heaps[..5], 16), Some((3, 24, 16)));
    assert_eq!(fullest_fit(&heaps, 16), Some((5, 32, 16)));
    assert_eq!(fullest_fit(&heaps, 49), None);
}

#[test]
fn kinds_lock_independently_and_pieces_coalesce_on_return() {
    assert_eq!(std::mem::align_of_val(&POOLS[0]), 64);
    assert_eq!(std::mem::align_of_val(&GROWTH[0]), 64);
    assert_eq!(std::mem::align_of_val(&PLACED), 64);
    let mut guards = Vec::new();
    for kind in ALL_KINDS {
        guards.push(POOLS[kind as usize].0.try_lock().expect("independent pool"));
    }
    assert_eq!(card_free_mb(), [None; CARD_KINDS.len()]);
    drop(guards);

    for kind in ALL_KINDS {
        let mut heap = Heap {
            _mapped: None, heap: kind, size: 64, free: BTreeMap::from([(0, 64)]), free_bytes: 64, large_slots: 0,
            empty_since: Some(0), lent: None,
        };
        for len in [16, 32] {
            let (at, n) = heap.first_fit(len).unwrap();
            heap.cut(at, n, len);
        }
        assert_eq!(heap.first_fit(17), None);
        assert_eq!(heap.empty_since, None);
        assert_eq!(heap.give_back(0, 16), 16);
        assert_eq!(heap.free_bytes, 32);
        assert_eq!(heap.first_fit(32), None); // Two separate pieces.
        assert_eq!(heap.give_back(16, 32), 64);
        assert!(heap.empty());
        assert_eq!(heap.first_fit(64), Some((0, 64)));
    }
}

fn card_heap(size: u64, pieces: &[(u64, u64)]) -> Option<Heap<()>> {
    let free: BTreeMap<u64, u64> = pieces.iter().copied().collect();
    let free_bytes = free.values().sum();
    let large_slots = free.values().map(|&n| n / MOST).sum();
    Some(Heap { _mapped: None, heap: (), size, free, free_bytes, large_slots, empty_since: None, lent: None })
}

#[test]
fn geometry_lends_ray_tracing_whole_chunks_it_has_more_than_enough_of() {
    const MIB: u64 = 1 << 20;
    let size = geometry_heap_size(crate::pieces::CHUNK_NORMAL, false);
    assert_eq!((crate::pieces::CHUNK_NORMAL, size), (FIXED_TILE_HEAP, 8 * FIXED_TILE_HEAP));
    // What stays free is more than what has the next heap made.
    assert!(LEND_PAST > TILES_AHEAD);
    let chunk = |i: u64| (i * FIXED_TILE_HEAP, FIXED_TILE_HEAP);
    let mut heaps = vec![card_heap(size, &[(0, size)]), None, card_heap(size, &[chunk(5)]), card_heap(size, &[chunk(1), chunk(3)])];
    assert_eq!(chunk_to_lend::<()>(&[]), None);
    assert_eq!(chunk_to_lend(&heaps[..1]), None, "eight are geometry's own");
    // The fullest one's, and the chunk is a heap like another, but that its
    // offsets are those of the heap it lies in.
    let (parent, base, n) = chunk_to_lend(&heaps).unwrap();
    assert_eq!((parent, base, n), (2, 20 * MIB, 4 * MIB));
    heaps[parent].as_mut().unwrap().cut(base, n, FIXED_TILE_HEAP);
    let mut lent = lent_heap((), parent, base, STEP);
    assert_eq!(lent.first_fit(FIXED_TILE_HEAP), None);
    let (at, n) = lent.first_fit(MIB).unwrap();
    assert_eq!((at, n), (base + STEP, FIXED_TILE_HEAP - STEP));
    lent.cut(at, n, MIB);
    lent.give_back(base, STEP);
    assert!(!lent.empty());
    lent.give_back(at, MIB);
    assert!(lent.empty());
    assert_eq!(lent.free, BTreeMap::from([(base, FIXED_TILE_HEAP)]));
    assert_eq!(lent.lent, Some((parent, base)));
    let whole = lent_heap((), parent, base, FIXED_TILE_HEAP);
    assert!(whole.free.is_empty() && whole.free_bytes == 0 && whole.empty_since.is_none());
    assert!(lent_heap((), parent, base, 0).empty());
    // Lent until geometry has no more than its own, then back as it was.
    let mut out = vec![(parent, base)];
    while let Some((i, at, n)) = chunk_to_lend(&heaps) {
        heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
        out.push((i, at));
    }
    assert_eq!(out, [(2, 20 * MIB), (3, 4 * MIB), (3, 12 * MIB)]);
    for (i, at) in out {
        heaps[i].as_mut().unwrap().give_back(at, FIXED_TILE_HEAP);
    }
    assert_eq!(heaps[3].as_ref().unwrap().free, BTreeMap::from([chunk(1), chunk(3)]));
    assert_eq!(free_mb(&heaps), 11 * 4);
}

#[test]
fn a_heap_installed_takes_the_first_number_free() {
    let mut heaps = vec![card_heap(STEP, &[]), None, None];
    assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 1);
    assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 2);
    assert_eq!(install(&mut heaps, card_heap(STEP, &[]).unwrap()), 3);
    assert!(heaps.iter().all(Option::is_some));
}

#[test]
fn the_next_heap_of_tiles_is_asked_for_while_a_few_chunks_still_fit() {
    const MIB: u64 = 1 << 20;
    let whole = || card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
    let holes = || card_heap(FIXED_TILE_HEAP, &[(0, 64 << 10), (MIB, 960 << 10)]);
    assert!(tiles_short::<()>(Growth::Ready, &[], MIB, TILES_AHEAD));
    assert!(!tiles_short(Growth::Ready, &[holes(), None, whole()], MIB, TILES_AHEAD));
    // Free bytes in pieces a chunk does not fit in are no room for it.
    assert!(tiles_short(Growth::Ready, &[holes(), holes(), holes(), holes(), holes()], MIB, TILES_AHEAD));
    let used = || card_heap(FIXED_TILE_HEAP, &[(MIB, 3 * MIB)]);
    assert!(tiles_short(Growth::Ready, &[used(), holes()], MIB, TILES_AHEAD));
    assert!(!tiles_short(Growth::Ready, &[used(), used()], MIB, TILES_AHEAD));
    // A pool that cannot grow asks for nothing.
    assert!(!tiles_short::<()>(Growth::Unsupported, &[], MIB, TILES_AHEAD));
    assert!(!tiles_short::<()>(Growth::RetryAfter(5), &[], MIB, TILES_AHEAD));
}

#[test]
fn slabs_of_structures_need_heaps_with_nothing_in_them() {
    const MIB: u64 = 1 << 20;
    let (_, chunk, ahead) = tile_chunk(Kind::CardTilesFixed).unwrap();
    assert_eq!((chunk, ahead), (FIXED_TILE_HEAP, WHOLE_AHEAD));
    let short = |heaps: &[Option<Heap<()>>]| tiles_short(Growth::Ready, heaps, chunk, ahead);
    let whole = || card_heap(FIXED_TILE_HEAP, &[(0, FIXED_TILE_HEAP)]);
    let used = || card_heap(FIXED_TILE_HEAP, &[(MIB, 3 * MIB)]);
    // 24 MiB free, and no room for one slab.
    let many: Vec<_> = (0..8).map(|_| used()).collect();
    assert!(fullest_fit(&many, FIXED_TILE_HEAP).is_none());
    assert!(short(&many));
    assert!(short(&[used(), None, whole()]));
    assert!(!short(&[whole(), used(), None, whole()]));
    // Two whole heaps are room for the smaller chunks too.
    assert!(!tiles_short(Growth::Ready, &[whole(), whole()], MIB, TILES_AHEAD));
    // Kept once they are made ahead; every other kind keeps one, or as
    // many of the small ones that the CPU maps as are made ahead.
    let kept = |kind| spares_kept_with(kind, WHOLE_STAY, false);
    assert_eq!(kept(Kind::CardTilesFixed), WHOLE_STAY);
    assert!(WHOLE_STAY as u64 >= WHOLE_AHEAD);
    assert!(ALL_KINDS.into_iter().filter(|&k| k != Kind::CardTilesFixed && !k.mapped()).all(|k| kept(k) == 1));
    for (kind, heap) in [(Kind::CardMapped, MAPPED_HEAP), (Kind::CardObjects, OBJECTS_HEAP)] {
        let (_, chunk, ahead) = tile_chunk(kind).unwrap();
        assert!(kept(kind) as u64 * heap >= chunk * ahead, "{kind:?}");
    }
}

#[test]
fn structures_borrow_only_what_the_frames_buffers_do_not_need() {
    let mib = |n: u64| n << 20;
    let spare = || card_heap(HEAP, &[(0, HEAP)]);
    // The fullest heap with room, not the empty one, nor a small empty one.
    let heaps = [
        card_heap(HEAP, &[(0, mib(40))]),
        spare(),
        None,
        card_heap(HEAP, &[(0, STEP), (mib(8), mib(5))]),
        card_heap(HEAP, &[(mib(4), mib(3))]),
        card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]),
    ];
    for opens in [false, true] {
        assert_eq!(borrow_fit(&heaps, FIXED_TILE_HEAP, HEAP, opens), Some((3, mib(8), mib(5))));
        assert_eq!(borrow_fit(&heaps, mib(1), HEAP, opens), Some((4, mib(4), mib(3))));
        assert_eq!(borrow_fit(&heaps, mib(6), HEAP, opens), Some((0, 0, mib(40))));
        assert_eq!(borrow_fit(&heaps, mib(41), HEAP, opens), None, "an empty heap would never go back");
        assert_eq!(borrow_fit::<()>(&[], STEP, HEAP, opens), None);
    }

    // No more than leaves the general heaps their room: taken until
    // nothing is given, they still ask for no heap of their own.
    let mut heaps = [card_heap(HEAP, &[(mib(16), HEAP - mib(16))]), card_heap(HEAP, &[(0, mib(60))])];
    let mut taken = 0;
    while let Some((i, at, n)) = borrow_fit(&heaps, FIXED_TILE_HEAP, HEAP, true) {
        heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
        taken += FIXED_TILE_HEAP;
        assert!(!card_needs_room(Growth::Ready, &heaps, HEAP));
    }
    assert_eq!(taken, mib(44));
    assert_eq!(heaps.iter().flatten().map(|h| h.free_bytes).sum::<u64>(), HEAP);

    // Nor the last piece the largest buffer fits in.
    let scattered: Vec<(u64, u64)> = (0..4).map(|i| (i * MOST, MOST - STEP)).collect();
    let heaps = [card_heap(HEAP, &scattered), card_heap(HEAP, &scattered), card_heap(HEAP, &[(0, MOST)])];
    assert_eq!(borrow_fit(&heaps, STEP, HEAP, true), None);
    let mut roomier = heaps.into_iter().collect::<Vec<_>>();
    roomier.push(card_heap(HEAP, &[(0, 2 * MOST)]));
    assert_eq!(borrow_fit(&roomier, STEP, HEAP, true), Some((2, 0, MOST)));
}

#[test]
fn structures_open_a_small_empty_heap_only_while_another_one_stays() {
    let mib = |n: u64| n << 20;
    let empty = || card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]);
    let mut heaps = [empty(), card_heap(SMALL_CARD_HEAP, &[(mib(4), mib(3))]), empty(), empty()];
    let fit = |heaps: &[_], len, opens| borrow_fit(heaps, len, SMALL_CARD_HEAP, opens);
    // What something lies in comes first, and is all there is on a card that is short.
    assert_eq!(fit(&heaps, mib(1), true), Some((1, mib(4), mib(3))));
    assert_eq!(fit(&heaps, FIXED_TILE_HEAP, false), None);
    assert_eq!(fit(&heaps, FIXED_TILE_HEAP, true), Some((0, 0, SMALL_CARD_HEAP)));

    // One is filled before the next is opened, and the last one stays whole.
    let mut order = Vec::new();
    while let Some((i, at, n)) = fit(&heaps, FIXED_TILE_HEAP, true) {
        heaps[i].as_mut().unwrap().cut(at, n, FIXED_TILE_HEAP);
        order.push(i);
        assert!(!card_needs_room(Growth::Ready, &heaps, SMALL_CARD_HEAP));
    }
    assert_eq!(order, [[0usize; 8], [2; 8]].concat());
    assert!(heaps[3].as_ref().unwrap().empty());
    // Nor is a large one opened, or the only small one.
    assert_eq!(fit(&[card_heap(HEAP, &[(0, HEAP)]), card_heap(HEAP, &[(0, HEAP)])], STEP, true), None);
    assert_eq!(fit(&[empty(), card_heap(HEAP, &[(0, mib(31)), (mib(40), mib(31))])], mib(32), true), None);
}

#[test]
fn small_heaps_stay_while_a_large_card_has_room() {
    const MIB: u64 = 1 << 20;
    let f = |budget, left: u64| {
        let f = crate::cardmem::Figures { budget, system: budget, used: 0 };
        Some(crate::cardmem::Figures { used: f.target() - left, ..f })
    };
    let large = 15 << 30;
    assert!(ample_card(f(large, AMPLE_CARD_FROM), false, false));
    assert!(!ample_card(f(large, AMPLE_CARD_FROM - 1), false, false));
    // What it keeps does not end it.
    assert!(ample_card(f(large, AMPLE_CARD_FROM - 1), true, false));
    assert!(ample_card(f(large, AMPLE_CARD_UNTIL), true, false));
    assert!(!ample_card(f(large, AMPLE_CARD_UNTIL - 1), true, false));
    assert!(!ample_card(f(large, AMPLE_CARD_FROM), true, true), "a card that recovers keeps none");
    assert!(!ample_card(f(12 << 30, 8 << 30), true, false), "12 GB cards go by the usual rule");
    assert!(!ample_card(None, true, false));
    let kept = |kind| spares_kept_with(kind, WHOLE_STAY, true) as u64;
    assert_eq!((kept(Kind::Card), kept(Kind::Upload)), (1, 1));
    let bytes = kept(Kind::CardTilesFixed) * FIXED_TILE_HEAP
        + kept(Kind::CardGeometryTiles) * (32 * MIB)
        + kept(Kind::CardMapped) * MAPPED_HEAP
        + kept(Kind::CardObjects) * OBJECTS_HEAP;
    assert!(bytes <= 384 * MIB && AMPLE_CARD_FROM - AMPLE_CARD_UNTIL > bytes, "{bytes}");
}

#[test]
fn prefill_capacity_matches_free_runs_after_mixed_returns() {
    let mut h = card_heap(HEAP, &[(0, HEAP)]).unwrap();
    let mut live = Vec::new();
    let check = |h: &Heap<()>| {
        assert_eq!(h.free_bytes, h.free.values().sum::<u64>());
        assert_eq!(h.large_slots, h.free.values().map(|&n| n / MOST).sum::<u64>());
        assert_eq!(h.first_fit(MOST).is_some(), h.large_slots != 0);
    };
    for len in [STEP, MOST, MOST - STEP, MOST / 2, STEP, MOST / 2 - STEP, MOST] {
        let (at, n) = h.first_fit(len).unwrap();
        h.cut(at, n, len);
        live.push((at, len));
        check(&h);
    }
    for i in [1, 3, 0, 2, 6, 4, 5] {
        let (at, len) = live[i];
        h.give_back(at, len);
        check(&h);
    }
    assert_eq!(h.first_fit(HEAP), Some((0, HEAP)));
}

#[test]
fn card_prefill_switch_is_default_on() {
    assert!(parse_card_prefill(None));
    assert!(parse_card_prefill(Some("1")));
    for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
        assert!(!parse_card_prefill(Some(off)), "{off:?}");
    }
}

#[test]
fn card_prefill_needs_two_gib_past_the_heap_under_the_target() {
    use crate::cardmem::Figures;
    const GIB: u64 = 1 << 30;
    let heap = HEAP;
    // A 16 GB card (RTX 4080) at 9 GiB used: plenty of room.
    let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 9 * GIB };
    assert!(card_prefill_room(Some(roomy), heap, false));
    // Exactly at the edge: the target less the heap leaves 2 GiB, not more.
    let edge = Figures { used: roomy.target() - CARD_PREFILL_HEADROOM - heap, ..roomy };
    assert!(!card_prefill_room(Some(edge), heap, false));
    assert!(card_prefill_room(Some(Figures { used: edge.used - 1, ..edge }), heap, false));
    // Near or past the target or budget: never.
    for used in [roomy.target() - GIB, roomy.target(), roomy.budget, roomy.budget + GIB] {
        assert!(!card_prefill_room(Some(Figures { used, ..roomy }), heap, false), "{used}");
    }
    // No figures, no budget, or a card that shares its alias pool: never.
    assert!(!card_prefill_room(None, heap, false));
    assert!(!card_prefill_room(Some(Figures { budget: 0, ..roomy }), heap, false));
    assert!(!card_prefill_room(Some(roomy), heap, true));
}

#[test]
fn a_nearly_full_card_gets_a_small_heap_ahead_and_a_short_one_none() {
    use crate::cardmem::Figures;
    const GIB: u64 = 1 << 30;
    let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 9 * GIB };
    let size = |used| card_prefill_size(Some(Figures { used, ..roomy }), HEAP, false, false);
    assert_eq!(size(roomy.used), Some(HEAP));
    // What a session with neural rendering leaves: 400 to 800 MiB.
    for left in [400 << 20, 800 << 20, CARD_PREFILL_HEADROOM + HEAP] {
        assert_eq!(size(roomy.target() - left), Some(SMALL_CARD_HEAP), "{left}");
    }
    let least = CARD_PREFILL_SMALL_HEADROOM + SMALL_CARD_HEAP;
    assert_eq!(size(roomy.target() - least - 1), Some(SMALL_CARD_HEAP));
    for used in [roomy.target() - least, roomy.target(), roomy.budget + GIB] {
        assert_eq!(size(used), None, "{used}");
    }
    // Thinned textures or a spill being undone: made, it was released at once, every second.
    assert_eq!(card_prefill_size(Some(roomy), HEAP, false, true), None);
    // A card that shares its alias pool, and no figures: as without.
    let near = Figures { used: roomy.target() - GIB, ..roomy };
    assert_eq!(card_prefill_size(Some(near), HEAP, true, false), None);
    assert_eq!(card_prefill_size(Some(Figures { budget: 0, ..near }), HEAP, false, false), None);
    assert_eq!(card_prefill_size(None, HEAP, false, false), None);
    // It fits the largest buffer placed, and is enough until that is taken.
    let made = [card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)])];
    assert!(fullest_fit(&made, MOST).is_some());
    assert!(!card_needs_room(Growth::Ready, &made, SMALL_CARD_HEAP));
}

#[test]
fn card_prefill_only_when_the_pool_runs_low() {
    let heap = HEAP;
    // An empty spare: room enough.
    let spare = [card_heap(heap, &[(0, heap)])];
    assert!(!card_needs_room(Growth::Ready, &spare, heap));
    // Two heaps with half a heap free each, in pieces that fit MOST.
    let halves = [card_heap(heap, &[(0, heap / 2)]), card_heap(heap, &[(heap / 2, heap / 2)])];
    assert!(!card_needs_room(Growth::Ready, &halves, heap));
    // Under a heap free in all.
    let low = [card_heap(heap, &[(0, heap / 2)]), card_heap(heap, &[(0, MOST)]), None];
    assert!(card_needs_room(Growth::Ready, &low, heap));
    // A heap's worth free, but no piece fits the largest buffer.
    let pieces: Vec<(u64, u64)> = (0..heap / MOST * 2).map(|i| (i * MOST, MOST / 2)).collect();
    let scattered = [card_heap(heap, &pieces), card_heap(heap, &pieces)];
    assert!(card_needs_room(Growth::Ready, &scattered, heap));
    // No heaps at all, or a pool that cannot grow now.
    assert!(card_needs_room(Growth::Ready, &[] as &[Option<Heap<()>>], heap));
    assert!(!card_needs_room(Growth::RetryAfter(5), &low, heap));
    assert!(!card_needs_room(Growth::Unsupported, &low, heap));
}

#[test]
fn deferred_release_charges_batches_through_destruction_and_never_exceeds_256_mib() {
    let pending = AtomicU64::new(0);
    let reserve = |bytes| reserve_release(&pending, bytes, false, None);
    let in_driver = reserve(HEAP).unwrap();
    let queued = reserve(4 * SMALL_CARD_HEAP).unwrap();
    assert_eq!(pending.load(Ordering::Relaxed), 256 << 20);
    assert!(reserve(FIXED_TILE_HEAP).is_none());
    assert!(reserve(u64::MAX).is_none());
    drop(in_driver);
    assert_eq!(pending.load(Ordering::Relaxed), HEAP);
    drop(queued);
    assert!(reserve(3 * HEAP).is_none());
    assert_eq!(pending.load(Ordering::Relaxed), 0);
}

#[test]
fn oversized_independent_backing_requires_an_idle_reaper() {
    let pending = AtomicU64::new(0);
    let small = reserve_bytes(&pending, 1, true).unwrap();
    assert!(reserve_bytes(&pending, MAX_DEFERRED_BYTES + 1, true).is_none());
    drop(small);
    let large = reserve_bytes(&pending, MAX_DEFERRED_BYTES + 1, true).unwrap();
    assert!(reserve_bytes(&pending, 1, true).is_none());
    drop(large);
    assert_eq!(pending.load(Ordering::Relaxed), 0);
}

#[test]
fn deferred_release_bypasses_video_memory_pressure_but_not_low_ram() {
    use crate::cardmem::Figures;
    let pending = AtomicU64::new(0);
    let f = Figures { budget: 8 << 30, system: 12 << 30, used: 0 };
    let reserve = |short, used| reserve_release(&pending, HEAP, short, Some(Figures { used, ..f }));
    assert!(reserve(false, f.target() - 1).is_some());
    for used in [f.target(), f.budget, f.budget + 1] {
        assert!(reserve(false, used).is_none());
    }
    assert!(reserve(true, 0).is_none());
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    // The shared memory's figures decide, whatever the RAM says.
    assert!(shared_short(Some([0, 0, 100, 76])));
    assert!(!shared_short(Some([0, 0, 100, 75])));
    assert!(!shared_short(Some([0, 0, 0, 76])));
    assert!(!shared_short(None));
    assert!(defers(true, false));
    assert!(!defers(true, true) && !defers(false, false) && !defers(false, true));
}

#[test]
fn heap_names_distinguish_kinds_and_reused_slots() {
    let mut generations = std::collections::HashSet::new();
    for (kind, label, size) in [
        (Kind::Card, "Card", HEAP),
        (Kind::Upload, "Upload", HEAP),
        (Kind::ReadBack, "ReadBack", HEAP),
        (Kind::Shared, "Shared", HEAP),
        (Kind::CardTilesFixed, "CardTilesFixed", FIXED_TILE_HEAP),
        (Kind::CardGeometryTiles, "CardGeometryTiles", geometry_heap_size(crate::pieces::CHUNK_TIGHT, true)),
        (Kind::CardMapped, "CardMapped", MAPPED_HEAP),
        (Kind::CardObjects, "CardObjects", OBJECTS_HEAP),
        (Kind::Card, "Card", HEAP), // A replacement in the same slot.
    ] {
        let name = heap_name(kind, size);
        let (prefix, rest) = name.split_once(" gen=").unwrap();
        assert_eq!(prefix, format!("placed buffer heap {label}"));
        let (generation, bytes) = rest.split_once(" bytes=").unwrap();
        assert_eq!(bytes.parse::<u64>().unwrap(), size);
        assert!(generations.insert(generation.parse::<u64>().unwrap()));
    }
}

#[test]
fn upload_growth_does_not_gate_other_heap_kinds_or_uncoordinated_requests() {
    let result = take_or_grow(Kind::Upload, true, STEP, || None, || {
        // Simulate a driver callback while the upload heap is being created.
        assert_eq!(take_or_grow(Kind::Upload, true, STEP, || None, || Some(0)), None);
        assert_eq!(take_or_grow(Kind::Upload, false, STEP, || None, || Some(1)), Some(1));
        for kind in ALL_KINDS.into_iter().filter(|&kind| kind != Kind::Upload) {
            assert_eq!(take_or_grow(kind, true, STEP, || None, || Some(2)), Some(2));
        }
        Some(3)
    });
    assert_eq!(result, Some(3));
}

#[test]
fn transient_memory_pressure_does_not_disable_a_pool_for_the_session() {
    let oom = Some(HRESULT(crate::object::E_OUTOFMEMORY));
    let cooling = Growth::Ready.failed(oom, 100);
    assert!(!cooling.allowed(1099));
    assert!(cooling.allowed(1100));
    let unsupported = cooling.failed(None, 1100);
    assert!(!unsupported.allowed(u64::MAX));
    assert_eq!(unsupported.failed(oom, 1200), Growth::Unsupported);
}

#[test]
fn upload_bursts_hold_spares_only_while_useful() {
    assert_eq!(UPLOAD_LIMIT, 2);
    assert!(!trim_upload(2, Some(20), UPLOAD_IDLE_MS + 19, UPLOAD_LIMIT, false));
    assert!(trim_upload(2, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, false));
    assert!(!trim_upload(2, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, true));
    assert!(!trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, UPLOAD_LIMIT, true));
    assert!(trim_upload(1, Some(20), 20, 0, true));
    assert!(trim_upload(2, Some(20), 20, 1, false));
    assert!(!trim_upload(2, Some(20), 20, 1, true));
    assert!(trim_upload(1, Some(20), UPLOAD_IDLE_MS + 20, 1, true));
    assert_eq!(retire_on_return(1, 4, [2].into_iter()), Some(2));
    assert_eq!(retire_on_return(UPLOAD_LIMIT, 2, 0..2), Some(2));
    assert_eq!(retire_on_return(UPLOAD_LIMIT, 1, 0..1), None);
}

#[test]
fn repeated_upload_bursts_reuse_one_spare_unless_ram_is_critical() {
    let gib = 1 << 30;
    let allocations = |sample| {
        let ram = ram_pressure(false, Some(sample));
        let limit = upload_spares(ram, Some(sample), None, UPLOAD_LIMIT);
        let mut made = 0;
        let mut spare = None;
        for burst in 0..20 {
            let now = burst * 1000;
            let heap = take_or_grow(Kind::Upload, false, STEP, || spare.map(Some), || {
                made += 1;
                Some(made)
            }).unwrap();
            // Each burst returns its last piece, then crosses a sweep
            // before the next allocation. No two bursts overlap.
            spare = retire_on_return(limit, heap, std::iter::empty()).is_none().then_some(heap);
            if spare.is_some() && trim_upload(1, Some(now), now + 999, limit, true) {
                spare = None;
            }
        }
        made
    };
    const { assert!(UPLOAD_KEPT > UPLOAD_AMPLE && UPLOAD_EARLY <= UPLOAD_KEPT) };
    for (free, expected) in [(gib, 1), (gib - 1, 20)] {
        assert_eq!(allocations((free, 8 * gib)), expected);
        assert_eq!(allocations((8 * gib, free)), expected);
    }
}

#[test]
fn ram_pressure_requires_both_headrooms_to_recover() {
    let gib = 1 << 30;
    for sample in [(gib, 8 * gib), (8 * gib, gib)] {
        assert!(ram_pressure(false, Some(sample)));
    }
    assert!(!ram_pressure(false, Some((2 * gib, 2 * gib))));
    assert!(ram_pressure(true, Some((3 * gib, 3 * gib - 1))));
    assert!(!ram_pressure(true, Some((3 * gib, 3 * gib))));
    for previous in [true, false] {
        assert_eq!(ram_pressure(previous, None), previous);
    }
    assert_eq!(upload_spares(true, None, None, 0), 0);
    assert_eq!(upload_spares(true, None, None, 1), 1);
    assert_eq!(upload_spares(false, None, Some([0, 0, 100, 76]), 1), 0);
    assert_eq!(upload_spares(false, None, Some([0, 0, 100, 75]), 1), UPLOAD_LIMIT);
    assert_eq!(upload_spares(false, None, Some([0, 0, 0, 76]), 1), UPLOAD_LIMIT);
}

#[test]
fn physical_pressure_onset_retrims_the_driver_cache() {
    let gib = 1 << 30;
    assert!(retrims_on_pressure(false, true, Some((8 * gib, gib))));
    assert!(retrims_on_pressure(false, true, Some((gib, gib))));
    // Commit-only pressure, staying under pressure, or no sample: no pass.
    assert!(!retrims_on_pressure(false, true, Some((gib, 8 * gib))));
    assert!(!retrims_on_pressure(true, true, Some((8 * gib, gib))));
    assert!(!retrims_on_pressure(false, false, Some((8 * gib, gib))));
    assert!(!retrims_on_pressure(false, true, None));
}

#[test]
fn ample_systems_keep_more_upload_spares_for_mip_bursts() {
    let gib = 1 << 30;
    let roomy = Some([16 * gib, 10 * gib, 32 * gib, 2 * gib]);
    assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib)), roomy, UPLOAD_LIMIT), UPLOAD_AMPLE);
    assert!(UPLOAD_AMPLE > UPLOAD_LIMIT);
    // Short of RAM headroom, or a busy shared or card budget: the base reserve.
    assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib - 1)), roomy, UPLOAD_LIMIT), UPLOAD_LIMIT);
    assert_eq!(upload_spares(false, None, roomy, UPLOAD_LIMIT), UPLOAD_LIMIT);
    let shared_busy = Some([16 * gib, 10 * gib, 32 * gib, 16 * gib + 1]);
    assert_eq!(upload_spares(false, Some((16 * gib, 16 * gib)), shared_busy, UPLOAD_LIMIT), UPLOAD_LIMIT);
    let card_full = Some([16 * gib, 15 * gib, 32 * gib, 2 * gib]);
    assert_eq!(upload_spares(false, Some((16 * gib, 8 * gib)), card_full, UPLOAD_LIMIT), UPLOAD_LIMIT);
    assert_eq!(upload_spares(false, Some((16 * gib, 16 * gib)), None, UPLOAD_LIMIT), UPLOAD_LIMIT);
    // More RAM to spare: the heaps made stay, however full the card is.
    let much = Some((12 * gib, 12 * gib));
    for video in [roomy, card_full] {
        assert_eq!(upload_spares(false, much, video, UPLOAD_LIMIT), UPLOAD_KEPT);
    }
    assert_eq!(upload_spares(false, much, shared_busy, UPLOAD_LIMIT), UPLOAD_LIMIT);
    assert_eq!(upload_spares(false, much, None, UPLOAD_LIMIT), UPLOAD_LIMIT);
    assert_eq!(upload_spares(true, much, roomy, UPLOAD_LIMIT), 1);
    assert!(!trim_upload(UPLOAD_KEPT, Some(0), u64::MAX, UPLOAD_KEPT, false));
    assert!(trim_upload(UPLOAD_KEPT, Some(0), u64::MAX, UPLOAD_AMPLE, false));
    assert_eq!(retire_on_return(UPLOAD_KEPT, 9, 0..UPLOAD_KEPT), Some(9));
    assert_eq!(retire_on_return(UPLOAD_KEPT, 9, 0..UPLOAD_KEPT - 1), None);
    // An ample reserve is not pressure, and keeps up to its count.
    assert_eq!(retire_on_return(UPLOAD_AMPLE, 9, 0..UPLOAD_AMPLE - 1), None);
    assert_eq!(retire_on_return(UPLOAD_AMPLE, 9, 0..UPLOAD_AMPLE), Some(9));
}

#[test]
fn spares_of_half_the_size_need_half_the_room_and_stay_between_bursts() {
    let gib = 1 << 30;
    let half = selected_heap_size(Kind::Upload, || SMALL_CARD_HEAP, None);
    assert_eq!(half, HEAP / 2);
    // What a played session of an 8 GB card in a PC of 32 GB has left of commit and RAM.
    let played = |heap, commit| {
        let video = Some([7 * gib, 6 * gib, 16 * gib, 3 * gib / 2]);
        let headroom = Some((commit, 12 * gib));
        let ram = ram_pressure(false, headroom);
        upload_spares(ram, if ram { headroom } else { upload_room(headroom, heap) }, video, UPLOAD_LIMIT)
    };
    // Bursts of three heaps, 15 s apart, each behind the sweeps of the seconds between.
    let made = |heap, limit| {
        let (mut spares, mut made) = (Vec::<u64>::new(), 0);
        for burst in 1..=20_u64 {
            let now = burst * 15_000;
            for second in 1..15 {
                let at = now - 15_000 + second * 1_000;
                let (empty, newest) = (spares.len(), spares.len().wrapping_sub(1));
                if let Some(i) =
                    (0..empty).find(|&i| upload_goes(empty, Some(spares[i]), at, limit, i == newest, heap))
                {
                    spares.remove(i);
                }
            }
            made += 3_usize.saturating_sub(spares.len());
            spares = vec![now; spares.len().max(3).min(limit)];
        }
        made
    };
    assert_eq!(played(half, 6 * gib), UPLOAD_KEPT);
    assert_eq!(played(half, 6 * gib - 1), UPLOAD_AMPLE);
    assert_eq!(played(half, 4 * gib - 1), UPLOAD_LIMIT);
    assert_eq!(made(half, UPLOAD_KEPT), 3);
    assert_eq!(made(half, UPLOAD_AMPLE), 3, "made once, not at every burst");
    // Heaps of the whole size as before.
    assert_eq!(played(HEAP, 12 * gib - 1), UPLOAD_AMPLE);
    assert_eq!(played(HEAP, 8 * gib - 1), UPLOAD_LIMIT);
    assert_eq!(made(HEAP, UPLOAD_AMPLE), 3 + 19 * 2);
    // Little RAM left: as before, whatever their size.
    for heap in [half, HEAP] {
        assert_eq!(played(heap, 2 * gib - 1), 1);
        assert_eq!(played(heap, gib - 1), 0);
        assert!(upload_goes(2, Some(0), 1, 1, false, heap) && upload_goes(1, Some(0), 1, 0, true, heap));
    }
    assert_eq!((upload_early(HEAP), upload_early(half)), (UPLOAD_EARLY, UPLOAD_KEPT));
}

#[test]
fn only_over_budget_cards_use_the_short_spare_timeout() {
    use crate::cardmem::Figures;
    for (budget, tight) in [(7_u64 << 30, true), (16 << 30, false)] {
        let f = Figures { budget, system: budget, used: 0 };
        let normal = Some(if tight { CardTrim::Pressure(SPARE_IDLE_MS) } else { CardTrim::Surplus });
        let policy = |used| card_trim(Figures { used, ..f }, tight, false, 0);
        assert_eq!(policy(f.target() - 1), (!tight).then_some(CardTrim::Surplus));
        assert_eq!(policy(f.target()), normal);
        assert_eq!(policy(budget), normal);
        assert_eq!(policy(budget + 1), Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS)));
        assert_eq!(card_trim(Figures { budget: 0, system: 0, used: 1 }, tight, false, 0), None);
    }
}

#[test]
fn twelve_gib_or_pressure_trims_the_last_cold_card_spare() {
    use crate::cardmem::Figures;
    for budget in [12_u64 << 30, 16 << 30] {
        let f = Figures { budget, system: budget, used: 0 };
        let trim = |used, level| card_trim(Figures { used, ..f }, false, false, level);
        let cold = Some(CardTrim::Pressure(SPARE_IDLE_MS));
        assert_eq!(trim(0, 0), Some(CardTrim::Surplus));
        assert_eq!(trim(0, 1), cold);
        assert_eq!(trim(f.target(), 0), if budget == 12 << 30 { cold } else { Some(CardTrim::Surplus) });
    }
}

#[test]
fn a_spill_recovery_returns_the_last_empty_spare_after_one_sweep() {
    use crate::cardmem::Figures;
    // Back out of the garage: under the target, but the card recovers.
    for (budget, tight) in [(7_u64 << 30, true), (16 << 30, false)] {
        let f = Figures { budget, system: budget, used: 0 };
        for used in [0, f.target() - 1, f.target(), budget] {
            let trim = card_trim(Figures { used, ..f }, tight, true, 0);
            assert_eq!(trim, Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS)), "{used}");
        }
        // No usable budget: nothing to recover toward.
        assert_eq!(card_trim(Figures { budget: 0, system: 0, used: 1 }, tight, true, 0), None);
    }
    // The pressure sweep keeps no spare (`keep` 0): the last empty heap
    // goes one sweep after it emptied; a heap with a live piece stays.
    let mut heaps = [card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)]), card_heap(SMALL_CARD_HEAP, &[(0, MOST / 2)])];
    heaps[0].as_mut().unwrap().empty_since = Some(1_000);
    let at = 1_000 + OVER_BUDGET_IDLE_MS;
    assert!(take_cold_spare(&mut heaps, Growth::Ready, at - 1, OVER_BUDGET_IDLE_MS, 0).is_none());
    let back = take_cold_spare(&mut heaps, Growth::Ready, at, OVER_BUDGET_IDLE_MS, 0).expect("the spare goes");
    assert_eq!(back.size, SMALL_CARD_HEAP);
    assert!(heaps[0].is_none() && heaps[1].is_some());
    assert!(take_cold_spare(&mut heaps, Growth::Ready, at * 10, OVER_BUDGET_IDLE_MS, 0).is_none());
    // Small card heaps are what lets them empty (VODKA v0.7.7 `7132b81`).
    assert_eq!(SMALL_CARD_HEAP, 32 << 20);
    assert_eq!(geometry_heap_size(crate::pieces::CHUNK_TIGHT, true), 8 << 20);
}

#[test]
fn surplus_card_sweep_preserves_one_warm_heap_and_live_pieces() {
    let mut heaps = [card_heap(HEAP, &[(0, HEAP)]), None, card_heap(HEAP, &[(0, HEAP)]), card_heap(HEAP, &[(0, MOST)])];
    heaps[0].as_mut().unwrap().empty_since = Some(200);
    heaps[2].as_mut().unwrap().empty_since = Some(100);
    assert!(take_cold_spare(&mut heaps, Growth::Ready, 12_099, SURPLUS_IDLE_MS, 1).is_none());
    assert!(take_cold_spare(&mut heaps, Growth::Ready, 12_100, SURPLUS_IDLE_MS, 1).is_some());
    assert!(heaps[2].is_none());
    assert!(take_cold_spare(&mut heaps, Growth::Ready, 30_000, SURPLUS_IDLE_MS, 1).is_none());
    assert!(heaps[0].is_some());
    assert!(take_cold_spare(&mut heaps, Growth::Ready, 30_000, OVER_BUDGET_IDLE_MS, 0).is_some());
    assert_eq!(heaps[3].as_ref().unwrap().free_bytes, MOST);
}

#[test]
fn small_card_heaps_are_for_large_cards_and_give_way_to_the_size_asked_for() {
    for dedicated in [0, 6 << 30, SMALL_CARD, 12 << 30, (12 << 30) + 1, 16 << 30, 24 << 30] {
        let automatic = heap_size_for(dedicated);
        assert_eq!(card_fit_with(true, None, automatic), dedicated == 0 || dedicated > 12 << 30, "{dedicated}");
        assert!(!card_fit_with(false, None, automatic));
        assert!(!card_fit_with(true, Some(SMALL_CARD_HEAP), automatic));
    }
    // The largest buffer placed fits one, and four are as much as one was.
    const { assert!(SMALL_CARD_HEAP >= MOST && CARD_KEPT_MOST as u64 * SMALL_CARD_HEAP == HEAP) };
}

#[test]
fn small_card_heaps_that_stay_are_as_many_as_would_be_made_ahead() {
    let empty = |n: usize| (0..n).map(|_| card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP)])).collect::<Vec<_>>();
    let short = |n, ready| card_needs_room(Growth::Ready, &empty(n), ready);
    // Making them ahead ends, and the sweep leaves nothing to be made again.
    assert!(short(CARD_KEPT_MOST - 1, HEAP) && !short(CARD_KEPT_MOST, HEAP));
    assert!(short(0, SMALL_CARD_HEAP) && !short(1, SMALL_CARD_HEAP));
    assert_eq!(card_kept(true), CARD_KEPT_MOST);
    assert!((1..=CARD_KEPT_MOST).contains(&card_kept(false)));
    // One emptied beside that many goes at once, swept or not.
    assert_eq!(spares_kept(Kind::Card), if card_fit() { CARD_KEPT_MOST } else { 1 });
    // One a sweep, behind a minute with nothing in it.
    let mut heaps = empty(4);
    heaps.push(card_heap(SMALL_CARD_HEAP, &[(0, SMALL_CARD_HEAP - STEP)]));
    for (i, h) in heaps[..4].iter_mut().flatten().enumerate() {
        h.empty_since = Some(1 + i as u64);
    }
    let mut sweep = |now| take_cold_spare(&mut heaps, Growth::Ready, now, CARD_IDLE_MS, 2).map(|h| h.empty_since);
    assert_eq!(sweep(CARD_IDLE_MS), None);
    assert_eq!(sweep(CARD_IDLE_MS + 9), Some(Some(1)));
    assert_eq!(sweep(CARD_IDLE_MS + 9), Some(Some(2)));
    assert_eq!(sweep(u64::MAX), None);
}

#[test]
fn a_card_heap_made_again_leaves_one_more_to_stay_and_no_more_than_a_large_one() {
    assert_eq!(kept_after(2, 0, 5), 2, "none was let go of yet");
    assert_eq!(kept_after(2, 1_000, 1_000), 3);
    assert_eq!(kept_after(2, 1_000, 999 + CARD_AGAIN_MS), 3);
    assert_eq!(kept_after(2, 1_000, 1_000 + CARD_AGAIN_MS), 2, "long ago");
    assert_eq!(kept_after(CARD_KEPT_MOST, 1_000, 1_001), CARD_KEPT_MOST);
    // Buffers that come and go by three heaps every other minute: made
    // again until that many stay, and never after that.
    let (mut kept, mut held, mut let_go, mut made) = (2, 4_usize, 0, 0);
    for minute in 1..60_u64 {
        let wanted = if minute % 2 == 0 { 4 } else { 1 };
        while held < wanted {
            held += 1;
            made += 1;
            kept = kept_after(kept, std::mem::take(&mut let_go), minute * 60_000);
        }
        if held > wanted + kept {
            held = wanted + kept;
            let_go = minute * 60_000;
        }
    }
    assert_eq!((kept, made), (3, 1));
    // A load makes several in a row: one more stays, not one for each.
    CARD_KEPT.store(2, Ordering::Relaxed);
    CARD_LET_GO.store(crate::host::now_ms().max(1), Ordering::Relaxed);
    for _ in 0..3 {
        card_heap_made();
        assert_eq!(CARD_KEPT.load(Ordering::Relaxed), 3);
    }
    CARD_KEPT.store(2, Ordering::Relaxed);
}

#[test]
fn trim_requires_a_continuously_empty_spare_and_a_pool_that_can_grow() {
    for kind in ALL_KINDS {
        assert_eq!(CARD_KINDS.contains(&kind), kind.on_card());
    }
    for idle in [SPARE_IDLE_MS, OVER_BUDGET_IDLE_MS] {
        let cold = 1_000 + idle;
        let trim = |growth, empty, since, now| trim_card_spare(growth, empty, since, now, idle);
        assert!(!trim(Growth::Ready, true, None, 20_000));
        assert!(!trim(Growth::Ready, true, Some(1_000), 999));
        assert!(!trim(Growth::Ready, true, Some(1_000), cold - 1));
        assert!(trim(Growth::Ready, true, Some(1_000), cold));
        assert!(!trim(Growth::Ready, false, Some(1_000), cold));
        assert!(!trim(Growth::Ready, true, Some(cold), cold));
        assert!(!trim(Growth::Unsupported, true, Some(1_000), cold));
        assert!(!trim(Growth::RetryAfter(cold + 1), true, Some(1_000), cold));
        assert!(trim(Growth::RetryAfter(cold), true, Some(1_000), cold));
    }
}

#[test]
fn the_pcs_heaps_are_not_zeroed_and_an_unknown_flag_is_left_out() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    for kind in CARD_KINDS {
        assert_eq!(unzeroed(kind), D3D12_HEAP_FLAG_NONE);
    }
    for kind in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
        assert_eq!(unzeroed(kind), D3D12_HEAP_FLAG_CREATE_NOT_ZEROED);
    }
    // SAFETY: plain DXGI and D3D12 calls on WARP, with pointers to live locals.
    let device = unsafe {
        let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
            return eprintln!("no WARP adapter: skipped");
        };
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
            return eprintln!("no WARP device: skipped");
        }
        device.expect("device")
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: STEP,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let unknown = D3D12_HEAP_FLAGS(1 << 30);
    for extra in [D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, unknown] {
        let heap = create_heap(&device, desc, extra).expect("a heap");
        // SAFETY: a plain question to a live heap.
        let got = unsafe { heap.GetDesc() };
        assert_eq!((got.SizeInBytes, got.Flags & unknown), (STEP, D3D12_HEAP_FLAG_NONE));
        assert_eq!(got.Flags & desc.Flags, desc.Flags);
    }
    // What is wrong for another reason stays an error.
    let nothing = D3D12_HEAP_DESC { SizeInBytes: 0, ..desc };
    assert!(create_heap(&device, nothing, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED).is_err());
}

#[test]
fn fixed_chunks_have_small_card_heaps_of_their_own() {
    assert!(Kind::CardTilesFixed.on_card() && Kind::Card.on_card());
    assert!(!Kind::Upload.on_card() && !Kind::ReadBack.on_card() && !Kind::Shared.on_card());
    assert!(matches!(Kind::CardTilesFixed.place(), crate::hostmem::Place::Card));
    assert_eq!(heap_size_of(Kind::CardTilesFixed), FIXED_TILE_HEAP);
    assert_eq!(selected_heap_size(Kind::Card, heap_size, None), heap_size());
    assert!(matches!(heap_size(), HEAP | MEDIUM_CARD_HEAP | SMALL_CARD_HEAP));
    // The fixed chunks (a structure's 64 KiB tile, the positions' pool's 1 MiB) fit,
    // several of the largest to a heap.
    assert!(FIXED_TILE_HEAP < HEAP && FIXED_TILE_HEAP.is_multiple_of(STEP));
    assert!(FIXED_TILE_HEAP >= 4 * (1 << 20));
    assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::CardTilesFixed);
    assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 64 << 10), Kind::CardTilesFixed);
    assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, 8 << 20), Kind::Card);
    assert_eq!(fixed_kind(Kind::Upload, crate::hostmem::Pool::RayTracing, 1 << 20), Kind::Upload);
}

#[test]
fn geometry_tiles_use_dedicated_fixed_heap_kind() {
    use crate::hostmem::Pool::Geometry;
    use crate::pieces::{CHUNK_NORMAL, CHUNK_TIGHT};

    assert_eq!(geometry_heap_size(CHUNK_TIGHT, true), 8 << 20);
    assert_eq!(geometry_heap_size(CHUNK_NORMAL, false), 32 << 20);
    for chunk in [1 << 20, CHUNK_TIGHT, CHUNK_NORMAL] {
        let kind = fixed_kind_with(Kind::Card, Geometry, chunk, || chunk);
        assert_eq!(kind, Kind::CardGeometryTiles);
        assert!(CARD_KINDS.contains(&kind));
        assert!(matches!(kind.place(), crate::hostmem::Place::Card));
        for (tight, count) in [(true, 4), (false, 8)] {
            // Neither the general card override nor adapter sizing should
            // replace the latched geometry budget and chunk size.
            let size = selected_heap_size_with(kind, || unreachable!(), Some(HEAP), || (chunk, tight));
            assert_eq!(size, count * chunk);
            assert!(size <= MOST && size.is_multiple_of(STEP));
        }
        assert_eq!(fixed_kind_with(Kind::Upload, Geometry, chunk, || chunk), Kind::Upload);
        for size in [chunk - STEP, chunk + STEP] {
            assert_eq!(fixed_kind_with(Kind::Card, Geometry, size, || chunk), Kind::Card);
        }
    }
}

#[test]
fn heaps_the_cpu_maps_hold_a_burst_of_chunks_and_are_made_while_the_card_has_room() {
    use crate::cardmem::Figures;
    assert!(Kind::CardMapped.on_card());
    assert_eq!(selected_heap_size_with(Kind::CardMapped, || unreachable!(), Some(HEAP), || unreachable!()), MAPPED_HEAP);
    let (at, chunk, ahead) = tile_chunk(Kind::CardMapped).unwrap();
    assert!(at < TILES_ASKED.len());
    assert!(MAPPED_HEAP.is_multiple_of(chunk) && chunk.is_multiple_of(STEP));
    // Every recording thread's next chunk, in no more heaps than one
    // round makes.
    let heaps = chunk * ahead / MAPPED_HEAP;
    assert!((1..=ahead).contains(&heaps));
    let whole = |n: u64| (0..n).map(|_| card_heap(MAPPED_HEAP, &[(0, MAPPED_HEAP)])).collect::<Vec<_>>();
    assert!(!tiles_short(Growth::Ready, &whole(heaps), chunk, ahead));
    assert!(tiles_short(Growth::Ready, &whole(heaps - 1), chunk, ahead));
    let mut begun = whole(heaps - 1);
    begun.push(card_heap(MAPPED_HEAP, &[(STEP, MAPPED_HEAP - STEP)]));
    assert!(tiles_short(Growth::Ready, &begun, chunk, ahead));
    begun.extend(whole(1));
    assert!(!tiles_short(Growth::Ready, &begun, chunk, ahead));
    // The target is kept with the heap made, and a short card gets none.
    let f = Figures { budget: 15 << 30, system: 15 << 30, used: 0 };
    let room = |used, held| mapped_room(Some(Figures { used, ..f }), MAPPED_HEAP, held);
    assert!(room(f.target() - MAPPED_HEAP, false));
    assert!(!room(f.target() - MAPPED_HEAP, true));
    assert!(!room(f.target() - MAPPED_HEAP + 1, false));
    assert!(!room(f.budget, false));
    assert!(!mapped_room(Some(Figures { budget: 0, ..f }), MAPPED_HEAP, false));
    assert!(!mapped_room(None, MAPPED_HEAP, false));
}

#[test]
fn copies_of_objects_lie_apart_from_the_chunks_of_lists() {
    let (chunks, _, _) = tile_chunk(Kind::CardMapped).unwrap();
    let (at, chunk, ahead) = tile_chunk(Kind::CardObjects).unwrap();
    assert!(at < TILES_ASKED.len() && at != chunks);
    assert_eq!(selected_heap_size_with(Kind::CardObjects, || unreachable!(), Some(HEAP), || unreachable!()), OBJECTS_HEAP);
    assert!(chunk.is_multiple_of(STEP) && OBJECTS_HEAP.is_multiple_of(chunk));
    // The heaps made ahead are room enough until a piece is taken.
    let left = |free| card_heap(OBJECTS_HEAP, &[(OBJECTS_HEAP - free, free)]);
    assert_eq!(chunk * ahead, 2 * OBJECTS_HEAP);
    assert!(!tiles_short(Growth::Ready, &[left(OBJECTS_HEAP), left(OBJECTS_HEAP)], chunk, ahead));
    assert!(tiles_short(Growth::Ready, &[left(OBJECTS_HEAP), left(OBJECTS_HEAP - STEP)], chunk, ahead));
    // These two and no other kind are never made by the thread that finds
    // no room, and take a piece back once no submission can read it.
    let mapped: Vec<_> = ALL_KINDS.into_iter().filter(|k| k.mapped()).collect();
    assert_eq!(mapped, [Kind::CardMapped, Kind::CardObjects]);
    assert!(mapped.iter().all(|k| k.on_card()));
}

#[test]
#[ignore = "requires a D3D12 adapter with GPU_UPLOAD support and a fresh process for the global heap pool"]
fn the_card_reads_what_the_cpu_wrote_in_a_mapped_piece() {
    let host = crate::host::host().expect("D3D12 host");
    assert!(host.card_mapped_supported() && card_mapped_on());
    let piece = || host.card_mapped_piece(crate::hostmem::Pool::Bind, MAPPED_CHUNK, false);
    // No heap stands yet: the taker goes its own way, and one is asked for.
    assert!(piece().is_none());
    let asked = std::time::Instant::now();
    let (buffer, data) = loop {
        if let Some(made) = piece() {
            break made;
        }
        assert!(asked.elapsed().as_secs() < 10, "no heap was made ahead");
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    let mut properties = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a live buffer.
    unsafe { buffer.GetHeapProperties(Some(&mut properties), None) }.expect("the heap's type");
    assert_eq!(properties.Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
    // SAFETY: the buffer's own mapped bytes, which nothing reads yet.
    unsafe { data.write_bytes(0xa5, MAPPED_CHUNK as usize) };
    let out = host.read_back_buffer(crate::hostmem::Pool::ReadBack, MAPPED_CHUNK).expect("read-back buffer");
    let list = host.new_list().expect("open list");
    // SAFETY: an open list and live buffers.
    unsafe { list.list.CopyBufferRegion(&out, 0, &buffer, 0, MAPPED_CHUNK) };
    list.note_gpu_work();
    list.close();
    host.execute(&[&list]);
    let mut read = std::ptr::null_mut();
    // SAFETY: the read-back buffer holds the whole chunk after the submission.
    unsafe {
        out.Map(0, None, Some(&mut read)).expect("read-back mapping");
        assert!(std::slice::from_raw_parts(read.cast::<u8>(), MAPPED_CHUNK as usize).iter().all(|&b| b == 0xa5));
        out.Unmap(0, None);
    }
}

#[test]
fn a_ray_tracing_slab_goes_to_a_fixed_heap() {
    for small in [false, true] {
        assert_eq!(slab_kind(4 << 20, false, true, small), Some(Kind::CardTilesFixed));
        assert_eq!(slab_kind(4 << 20, false, false, small), Some(Kind::Card));
    }
}

#[test]
fn a_slab_of_its_own_is_committed_on_a_small_card_only() {
    for size in [(2 << 20) + 256, 4 << 20, 9 << 20] {
        assert_eq!(slab_kind(size, true, true, true), None);
        assert_eq!(slab_kind(size, true, true, false), Some(Kind::Card));
        assert_eq!(slab_kind(size, true, false, true), Some(Kind::Card));
    }
}

#[test]
fn other_pools_and_sizes_are_unchanged() {
    for size in [1 << 20, FIXED_TILE_HEAP - 256, FIXED_TILE_HEAP + 256] {
        assert_eq!(slab_kind(size, false, true, false), Some(Kind::Card));
    }
    assert_eq!(fixed_kind(Kind::Card, crate::hostmem::Pool::Copies, FIXED_TILE_HEAP), Kind::Card);
}

#[test]
fn buffer_heap_override_preserves_placement_and_other_pools() {
    for (dedicated, system) in [(0, HEAP), (8 << 30, 64 << 20), (12 << 30, HEAP)] {
        let automatic = heap_size_for(dedicated);
        for (raw, mb) in [(" 32 ", 32), ("64", 64), ("128", 128)] {
            let card = card_heap_override(raw);
            assert_eq!(card, Some(mb << 20));
            let size = selected_heap_size(Kind::Card, || panic!("no adapter query needed"), card);
            assert_eq!(size, mb << 20);
            assert!(size >= MOST && size.is_multiple_of(STEP));
            assert_eq!(selected_heap_size(Kind::CardTilesFixed, || unreachable!(), card), FIXED_TILE_HEAP);
            for kind in [Kind::Upload, Kind::ReadBack] {
                assert_eq!(selected_heap_size(kind, || automatic, card), system);
            }
            assert_eq!(selected_heap_size(Kind::Shared, || automatic, card), SHARED_HEAP);
        }
    }
    assert_eq!(card_heap_override("32"), Some(MOST));
}

#[test]
#[ignore = "requires a D3D12 device and a fresh process for the global heap pool"]
fn card_heap_places_largest_buffer_and_reuses_its_space() {
    let device = crate::host::test_device().expect("D3D12 device");
    let place = |bytes| {
        buffer(
            &device, Kind::Card, crate::hostmem::Pool::Geometry, bytes,
            D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE,
        )
    };
    let snapshot = || {
        let card = pool(Kind::Card);
        let mut heaps = card.heaps.iter().flatten();
        let h = heaps.next().expect("one card heap");
        assert!(heaps.next().is_none());
        (h.heap.clone(), h.size, h.free_bytes, h.free.clone())
    };
    let size = heap_size_of(Kind::Card);
    eprintln!("card heap {} MiB, placement {} MiB", size >> 20, MOST >> 20);
    assert!(place(MOST + 1).is_none());
    let first = place(MOST).expect("largest placed buffer");
    let occupied = snapshot();
    assert_eq!((occupied.1, occupied.2), (size, size - MOST));
    if size == MOST {
        assert!(occupied.3.is_empty());
    }
    drop(first);
    let free = snapshot();
    assert_eq!(free.2, size);
    assert_eq!(free.3, BTreeMap::from([(0, size)]));
    let second = place(MOST).expect("reuse");
    assert_eq!(snapshot(), occupied);
    drop(second);
    assert_eq!(snapshot(), free);
}

#[test]
fn unsafe_or_invalid_buffer_heap_sizes_keep_automatic_sizing() {
    for raw in ["", "0", "16", "31", "33", "129", "-32", "32MB", "18446744073709551616"] {
        let card = card_heap_override(raw);
        assert_eq!(card, None);
        for dedicated in [0, 6 << 30, 12 << 30] {
            let auto = heap_size_for(dedicated);
            assert_eq!(selected_heap_size(Kind::Card, || auto, card), auto);
        }
    }
}

#[test]
fn small_upload_allocations_still_trigger_proactive_refill_when_room_is_low() {
    let empty = Pool { heaps: Vec::new(), growth: Growth::Ready };
    assert!(should_prefill_upload(true, Kind::Upload, &empty));
    assert!(!should_prefill_upload(false, Kind::Upload, &empty));
    assert!(!should_prefill_upload(true, Kind::Card, &empty));
    let cooling = Pool { heaps: Vec::new(), growth: Growth::RetryAfter(100) };
    assert!(!should_prefill_upload(true, Kind::Upload, &cooling));
}

#[test]
fn small_card_heap_is_32_mib_and_fits_most() {
    assert_eq!(heap_size_for(8 << 30), 32 << 20);
    assert_eq!(heap_size_for(SMALL_CARD - 1), SMALL_CARD_HEAP);
    assert_eq!(heap_size_for(SMALL_CARD), MEDIUM_CARD_HEAP);
    assert_eq!(heap_size_for(12 << 30), MEDIUM_CARD_HEAP);
    assert_eq!(heap_size_for((12 << 30) + 1), HEAP);
    assert_eq!(heap_size_for(0), HEAP);
    assert!(SMALL_CARD_HEAP >= MOST);
    assert_eq!(SMALL_CARD_HEAP % STEP, 0);
}
