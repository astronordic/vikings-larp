use super::*;

#[test]
fn last_pin_recycles_once_across_frame_and_landing_races() {
    let pins = Pins::default();
    pins.start(false);
    assert!(pins.release());
    pins.start(true);
    let winners = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..260 {
            pins.add_list();
        }
        for _ in 0..3 {
            scope.spawn(|| {
                for _ in 0..87 {
                    if pins.release() {
                        winners.fetch_add(1, Relaxed);
                    }
                }
            });
        }
        if pins.release() {
            winners.fetch_add(1, Relaxed);
        }
    });
    assert_eq!(winners.load(Relaxed), 1);
    pins.start(true);
    assert!(!pins.release());
    assert!(pins.release());
}

#[test]
fn affine_slot_recycles_inline() {
    let idle = AtomicUsize::new(0);
    let pool = FreeList::new(&idle);
    for i in 0..260 {
        pool.put(i, 1, true, |_| unreachable!());
        assert!(!pool.slots.spilled());
        assert_eq!(pool.take(|_| {}), Some(i));
    }
}

#[test]
fn reset_once_outside_the_claim_and_only_on_demand_when_lazy() {
    for lazy in [false, true] {
        let idle = AtomicUsize::new(0);
        let pool = FreeList::ring(&idle, 96);
        let mut reset = Vec::new();
        let mut driver = |item: &usize| {
            assert!(pool.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
            reset.push(*item);
        };
        for i in 0..50 {
            pool.put(i, 96, lazy, &mut driver);
        }
        assert_eq!(reset.len(), if lazy { 0 } else { 50 });
        for i in (0..50).rev() {
            let item = pool.take(|item| {
                assert!(pool.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                reset.push(*item);
            });
            assert_eq!(item, Some(i));
            assert!(reset.contains(&i));
        }
        assert_eq!(reset.len(), 50);
        assert_eq!(pool.take(|_| panic!("empty pool")), None);
    }
}

#[test]
fn affine_stacks_share_capacity_and_release_it_after_the_last_landing() {
    let idle = AtomicUsize::new(0);
    let home = Arc::new(FreeList::ring(&idle, 2));
    let other = FreeList::ring(&idle, 2);
    let weak = Arc::downgrade(&home);
    home.put(1, 2, true, |_| unreachable!());
    other.put(2, 2, true, |_| unreachable!());
    home.put(3, 2, false, |_| panic!("no reset on overflow"));
    assert_eq!(idle.load(Relaxed), 2);
    assert_eq!(other.take(|_| {}), Some(2));
    assert_eq!(other.take(|_| {}), None);
    let landing = weak.upgrade().unwrap();
    drop(home);
    landing.put(4, 2, true, |_| unreachable!());
    assert_eq!(idle.load(Relaxed), 2);
    drop(landing);
    assert!(weak.upgrade().is_none());
    assert_eq!(idle.load(Relaxed), 0);
}

#[test]
fn affine_burst_prefers_ready_local_and_shares_surplus_without_double_reset() {
    let idle = AtomicUsize::new(0);
    let local = FreeList::new(&idle);
    let shared = FreeList::ring(&idle, 3);
    let other = FreeList::new(&idle);
    let mut resets = Vec::new();
    for (item, lazy) in [(1, false), (2, false), (3, true)] {
        local.put_with_overflow(
            item,
            3,
            lazy,
            |item| {
                assert!(local.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                assert!(shared.slots.iter().all(|s| s.state.load(Relaxed) != BUSY));
                resets.push(*item);
            },
            Some(&shared),
        );
    }
    assert_eq!(idle.load(Relaxed), 3);
    assert_eq!(resets, [1, 2]);
    let mut driver = |item: &usize| resets.push(*item);
    assert_eq!(local.take_affine(&shared, &mut driver), Some(2));
    assert_eq!(local.take(&mut driver), None);
    assert_eq!(other.take_affine(&shared, &mut driver), Some(3));
    assert_eq!(other.take_affine(&shared, &mut driver), Some(1));
    assert_eq!(resets, [1, 2, 3]);
    assert_eq!(idle.load(Relaxed), 0);
}

#[test]
fn concurrent_affine_spills_share_one_reservation_per_idle_allocator() {
    for cap in [24, 96] {
        let idle = AtomicUsize::new(0);
        let shared = FreeList::ring(&idle, cap);
        let stacks: [_; 8] = std::array::from_fn(|_| FreeList::new(&idle));
        std::thread::scope(|scope| {
            for stack in &stacks {
                let shared = &shared;
                scope.spawn(move || {
                    for i in 0..28 {
                        stack.put_with_overflow(i, cap, true, |_| unreachable!(), Some(shared));
                    }
                });
            }
        });
        assert_eq!(idle.load(Relaxed), cap);
        let surplus = shared.slots.iter().filter(|s| s.state.load(Relaxed) == FULL).count();
        assert!(surplus >= cap - stacks.len());
        drop(stacks);
        assert_eq!(idle.load(Relaxed), surplus);
        drop(shared);
        assert_eq!(idle.load(Relaxed), 0);
    }
}

#[test]
fn ring_wraps_and_hands_off_each_reset_once_between_workers() {
    let idle = AtomicUsize::new(0);
    let ring = FreeList::ring(&idle, 24);
    let resets = AtomicUsize::new(0);
    let takes = AtomicUsize::new(0);
    let reset = |_: &usize| {
        resets.fetch_add(1, Relaxed);
    };
    ring.newest.store(21, Relaxed);
    for id in 0..12 {
        ring.put(id, 24, true, reset);
    }
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                for i in 0..267 {
                    if let Some(id) = ring.take(reset) {
                        takes.fetch_add(1, Relaxed);
                        ring.put(id, 24, i % 2 == 0, reset);
                    }
                }
            });
        }
    });
    let mut remaining = std::iter::from_fn(|| ring.take(reset)).collect::<Vec<_>>();
    remaining.sort_unstable();
    assert_eq!(remaining, (0..12).collect::<Vec<_>>());
    assert_eq!(resets.load(Relaxed), takes.load(Relaxed) + 12);
    assert_eq!(idle.load(Relaxed), 0);
}

#[test]
fn simultaneous_retirement_candidates_share_one_slot_each_frame() {
    let last = AtomicU64::new(u64::MAX);
    for frame in 1..=3 {
        let winners = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    if claim_retirement(&last, frame) {
                        winners.fetch_add(1, Relaxed);
                    }
                });
            }
        });
        assert_eq!(winners.load(Relaxed), 1);
        assert!(!claim_retirement(&last, frame - 1));
    }
}

#[test]
fn concurrent_returns_do_not_exceed_the_shared_idle_limit() {
    let idle = AtomicUsize::new(0);
    let stacks: [_; 8] = std::array::from_fn(|_| FreeList::ring(&idle, 96));
    std::thread::scope(|scope| {
        for stack in &stacks {
            scope.spawn(move || {
                for i in 0..32 {
                    stack.put(i, 96, true, |_| unreachable!());
                }
            });
        }
    });
    assert_eq!(idle.load(Relaxed), 96);
    drop(stacks);
    assert_eq!(idle.load(Relaxed), 0);
}

#[test]
fn retirement_is_bounded_and_respects_explicit_limits() {
    assert_eq!(retirement_limit(None), 512);
    assert_eq!(retirement_limit(Some("invalid")), 512);
    assert_eq!(retirement_limit(Some(" 0 ")), 0);
    assert_eq!(retirement_limit(Some("12")), 12);
}

#[test]
fn command_memory_ahead_is_for_pcs_with_ram_to_spare() {
    let of = |gib: u64| lists_ahead(Some(gib << 30));
    assert_eq!((lists_ahead(None), of(4), of(11)), (0, 0, 0));
    assert_eq!((of(12), of(23), of(24), of(100)), (800, 800, 3_000, 3_000));
    assert!([800, 3_000].iter().all(|n: &u32| n.is_multiple_of(AHEAD_EACH)));
}

#[test]
fn a_due_allocator_stays_where_there_is_memory_unless_asked_otherwise() {
    assert!(!spares_none(false, false, || false));
    assert!(spares_none(false, true, || false));
    assert!(spares_none(false, false, || true));
    assert!(spares_none(true, false, || unreachable!("asked for: no look at the card")));
}

#[test]
fn retirement_allows_one_release_per_frame_even_with_late_callers() {
    let last = AtomicU64::new(u64::MAX);
    assert!(claim_retirement(&last, 0));
    assert!(!claim_retirement(&last, 0));
    assert!(claim_retirement(&last, 2));
    assert!(!claim_retirement(&last, 1));
    assert!(!claim_retirement(&last, 2));
    assert!(claim_retirement(&last, 3));
}

#[test]
fn draining_allocators_keeps_the_per_kind_vector_allocation() {
    let mut allocators = Vec::with_capacity(8);
    allocators.extend([1, 2, 3]);
    let allocation = allocators.as_ptr();
    let capacity = allocators.capacity();
    let mut released = Vec::new();

    drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

    assert_eq!(released, [1, 2, 3]);
    assert!(allocators.is_empty());
    assert_eq!(allocators.as_ptr(), allocation);
    assert_eq!(allocators.capacity(), capacity);
}
