use super::*;

// Reference order before the cache-first lookup (VODKA v0.7.7 976bcc1),
// for views no ring name applies to.
fn old_placed_words(mut view: View) -> [u32; 2] {
    let View::Placed(unordered, resource, desc) = &mut view else { unreachable!() };
    *resource = crate::resource::placed_desc_key(resource);
    *desc = normalize_placed_desc(*unordered, desc);
    let (shape, address) = shape_of(*unordered, resource, desc);
    if crate::mips::is_handle(address)
        && let Some(shape) = shape_number(shape)
    {
        return mip_words(shape, address);
    }
    if address >> PLACED_ADDRESS_BITS == 0
        && let Some(shape) = shape_number(shape)
    {
        return placed_words(shape, address);
    }
    VIEWS.lock().unwrap().entry(view)
}

fn placed_sample(unordered: bool, buffer: bool, address: u64, format: u32) -> View {
    let mut resource = [0; 14];
    resource[0] = if buffer { 1 } else { 3 };
    resource[1] = 123;
    resource[4] = 256;
    resource[13] = 456;
    let mut desc = [0x1234; 16];
    desc[0] = format;
    desc[1] = if buffer { 1 } else { 4 };
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(unordered, resource, desc)
}

#[test]
fn normalization_is_idempotent_for_all_view_dimensions() {
    for unordered in [false, true] {
        for dimension in (0..=12).chain([u32::MAX]) {
            let mut desc = std::array::from_fn(|i| 0xa000_0000 + i as u32);
            desc[1] = dimension;
            let once = normalize_placed_desc(unordered, &desc);
            assert_eq!(normalize_placed_desc(unordered, &once), once);
        }
    }
}

#[test]
fn placed_texture_records_match_the_previous_path() {
    for uav in [false, true] {
        for (address, kind) in [(0x3000_0000, PLACED), (crate::mips::HANDLE | 0x100_0012, MIP), (1 << 40, 0)] {
            let view = placed_sample(uav, false, address, 0x7e10 + kind);
            let View::Placed(_, resource, desc) = &view else { unreachable!() };
            let normalized = View::Placed(uav, *resource, normalize_placed_desc(uav, desc));
            let [i, g] = words_for_placed_normalized(&normalized);
            assert_eq!(g >> KIND_SHIFT, kind);
            assert_eq!([i, g], words_for(view.clone()));
            assert_eq!([i, g], old_placed_words(view.clone()));
            assert!(view_at(i, g).is_some());
        }
    }
}

#[test]
fn permanent_placed_path_hashes_once() {
    let mut view = placed_sample(false, false, 0x10000, 0xfef0);
    let View::Placed(_, _, desc) = &mut view else { unreachable!() };
    *desc = normalize_placed_desc(false, desc);
    let words = words_for_placed_normalized(&view);
    assert_eq!(words[1] >> KIND_SHIFT, PLACED);
    for cold in [true, false] {
        if cold {
            SHAPE_NUMBERS.with_borrow_mut(Vec::clear);
        }
        HASH_CALLS.set(0);
        assert_eq!(words_for_placed_normalized(&view), words);
        assert_eq!(HASH_CALLS.get(), 1);
    }
}

#[test]
fn simultaneous_inserts_give_one_permanent_number() {
    let shape = (true, [0xfedc_ba98; 14], [0x89ab_cdef; 10]);
    let both = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let insert = || {
            let found = shape_lookup(&shape);
            both.wait();
            let ShapeFound::Unnumbered(h) = found else { panic!("shape already present") };
            number_new_shape(shape, h).unwrap()
        };
        let other = scope.spawn(insert);
        let n = insert();
        assert_eq!(other.join().unwrap(), n);
        assert_eq!(shape_at(n as usize), Some(&shape));
    });
}

#[test]
fn a_drain_batch_is_joined_by_remakes_and_restored_when_closed() {
    let _guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let was = crate::w4::set_placed_srv_cache(true);
    assert_eq!(drain_batch_open(), None);
    assert_eq!(drain_remake_refresh(), None);
    {
        let _outer = drain_batch(false, 4).unwrap();
        assert_eq!(drain_batch_open(), Some((false, 4)));
        {
            let _inner = drain_batch(true, 2).unwrap();
            assert_eq!(drain_batch_open(), Some((true, 2)));
            // A slot outside every heap: nothing is made, and the batch
            // is back open after the remake.
            remake(0x10, host::By::Drain);
            assert_eq!(drain_batch_open(), Some((true, 2)));
            assert_eq!(drain_remake_refresh(), None);
        }
        assert_eq!(drain_batch_open(), Some((false, 4)));
    }
    assert_eq!(drain_batch_open(), None);
    crate::w4::set_placed_srv_cache(false);
    assert!(drain_batch(true, 3).is_none());
    assert_eq!(drain_batch_open(), None);
    crate::w4::set_placed_srv_cache(was);
}

#[test]
fn permanent_shape_storage_stops_before_the_ring_number() {
    assert_eq!(SHAPE_PAGES.len() * SHAPE_PAGE, SHAPE_CAP);
    assert!(SHAPE_PAGES.get(SHAPE_CAP / SHAPE_PAGE).is_none());
    assert_eq!(shape_at(setnames::FRAMED_SHAPE as usize), None);
    let pages = SHAPE_CAP * size_of::<std::sync::OnceLock<Shape>>();
    assert!(pages + std::mem::size_of_val(&SHAPE_INDEX) <= 56 << 20);
    let last = shape_tag(u64::MAX) | SHAPE_CAP as u32;
    assert_eq!((last & SHAPE_INDEX_MASK) as usize, SHAPE_CAP);
}

#[test]
fn concurrent_texture_moves_reuse_one_shape_and_round_trip_each_address() {
    let mut resource = [0; 14];
    resource[0] = 3;
    resource[4] = 1024;
    resource[6] = 512;
    let mut desc = [0; 16];
    desc[..8].copy_from_slice(&[28, 4, 5768, 0, 2, 5, 1, 0]);
    let moved = |n: u32| {
        let mut r = resource;
        let mut d = desc;
        r[1] = n;
        r[13] = !n;
        d[3] = n;
        d[8..].fill(!n);
        d[10] = n * 4096;
        d[11] = n % 256;
        let [i, generation] = words_for(View::Placed(false, r, d));
        assert_eq!(generation >> KIND_SHIFT, PLACED);
        let mut expected = desc;
        expected[10..12].copy_from_slice(&d[10..12]);
        assert_eq!(view_at(i, generation), Some(View::Placed(false, resource, expected)));
        (payload(i, generation) >> PLACED_ADDRESS_BITS) as u32
    };
    let numbers = std::thread::scope(|scope| {
        let workers: Vec<_> = (1..=8).map(|n| scope.spawn(move || moved(n))).collect();
        workers.into_iter().map(|w| w.join().unwrap()).collect::<Vec<_>>()
    });
    for n in 1..=1024 {
        assert_eq!(moved(n), numbers[0]);
    }
    assert!(numbers.iter().all(|&n| n == numbers[0]));
    desc[4] += 1; // A different first mip must still get its own shape.
    let (other, _) = shape_of(false, &resource, &desc);
    assert_ne!(shape_number(other).unwrap(), numbers[0]);
}

#[test]
fn copy_runs_join_only_disjoint_pairs_and_flush_on_short_destinations() {
    let mut runs = Vec::new();
    copy_runs(
        &[(128, 0), (128, 2), (192, 3), (1024, 1)],
        &[(512, 1), (544, 0), (544, 3), (640, 4)],
        32,
        |n, to, from| runs.push((n, to, from)),
    );
    assert_eq!(runs, [(5, 128, 512), (1, 1024, 672)]);
    runs.clear();
    copy_runs(&[(160, 3)], &[(128, 1), (160, 2)], 32, |n, to, from| runs.push((n, to, from)));
    assert_eq!(runs, [(1, 160, 128), (2, 192, 160)]);
}

#[test]
fn gathered_single_slots_preserve_alias_order_and_truncate_to_room() {
    for (kind, step) in [(VIEWS_KIND, 32u64), (SAMPLERS, 16)] {
        let mut slots = [0u64; 40];
        let base = slots.as_mut_ptr() as u64;
        let handle = |i: u64| base + step * i;
        for i in 0..10 {
            slots[i * (step as usize / 8)] = i as u64 + 1;
        }
        let starts = [handle(9), handle(6), handle(7), handle(8)];
        copy(std::ptr::null(), 1, &base, &3, 4, starts.as_ptr(), std::ptr::null(), kind);
        let read = |i| read_record::<2>(handle(i))[0];
        assert_eq!([read(0), read(1), read(2), read(3)], [10, 7, 8, 4]);
        let starts = [base, handle(1), handle(2)];
        copy(std::ptr::null(), 1, &handle(1), &3, 3, starts.as_ptr(), std::ptr::null(), kind);
        assert_eq!([read(1), read(2), read(3)], [10; 3]);
    }
}

#[test]
fn scattered_copy_preserves_aliased_handles_and_large_borrowed_gathers() {
    let src: Vec<_> = (1..=129u64).map(|i| [i; 4]).collect();
    let starts: Vec<_> = src.iter().rev().map(|s| s.as_ptr() as u64).collect();
    let mut dst = vec![[0u64; 4]; src.len()];
    let base = dst.as_mut_ptr() as u64;
    let count = starts.len() as u32;
    for aliased in [true, false] {
        dst.fill([0; 4]);
        let handles = if aliased {
            dst.as_flattened_mut()[..starts.len()].copy_from_slice(&starts);
            dst.as_mut_ptr().cast::<u64>().cast_const()
        } else {
            starts.as_ptr()
        };
        copy(std::ptr::null(), 1, &base, &count, count, handles, std::ptr::null(), VIEWS_KIND);
        assert!(dst.iter().eq(src.iter().rev()));
    }
}

#[test]
fn scattered_copy_snapshots_implicit_sizes_and_queues_every_visible_slot() {
    let mut src = [[0u64; 4]; 24];
    let mut dst = [[0u64; 4]; 24];
    let starts: Vec<_> = src.iter_mut().enumerate().map(|(i, words)| {
        *words = [i as u64 + 1; 4];
        words.as_ptr() as u64
    }).collect();
    let base = dst.as_mut_ptr() as u64;
    let mut heap = test_view_heap();
    heap.start = base + 32;
    heap.desc.count = 22;
    let at = std::ptr::from_ref(&*heap) as usize;
    shader_heaps_change(|ranges| ranges.push((heap.start, heap.end(), at)));
    let null = std::ptr::null();
    copy(null, 1, &base, &24, 24, starts.as_ptr(), std::ptr::null(), VIEWS_KIND);
    assert_eq!(src, dst);
    assert_eq!(heap.pending.lock().unwrap().slots, (0..22).collect::<Vec<_>>());
    heap.pending.lock().unwrap().slots.clear();
    copy(null, 1, &(base + 96), &8, 8, starts.as_ptr(), std::ptr::null(), VIEWS_KIND);
    assert_eq!(dst[3..11], src[..8]);
    assert_eq!(heap.pending.lock().unwrap().slots, (2..10).collect::<Vec<_>>());
}

#[test]
fn v2_fast_copy_is_overlap_safe_for_sampler_and_view_records() {
    for (kind, stride) in [(VIEWS_KIND, 32), (SAMPLERS, 16)] {
        let mut data: [u64; 20] = std::array::from_fn(|i| (i as u64 + 1) << 32);
        let original = data;
        let start = data.as_mut_ptr() as u64;
        let words = stride as usize / 8;
        copy_simple(std::ptr::null(), 4, start + stride, start, kind);
        assert_eq!(data[words..5 * words], original[..4 * words]);
        copy_simple(std::ptr::null(), 4, start, start + stride, kind);
        copy_simple(std::ptr::null(), 4, start, start, kind);
        assert_eq!(data[..4 * words], original[..4 * words]);
    }
}

#[test]
fn failed_heap_creation_preserves_pending_writes_for_retry() {
    let heap = test_view_heap();
    let mut attempts = 0;
    for i in [3, 5] {
        with_host_range(&heap, i, 1, |_| panic!("heap unavailable"));
        assert!(heap.host_with(Instant::now, |_, _| {
            attempts += 1;
            None
        }).is_none());
        assert!(heap.host_after_replay().is_none());
    }
    assert_eq!(attempts, 2);
    assert_eq!(heap.pending.lock().unwrap().slots, [3, 5]);
}

#[test]
fn persistent_heap_failure_bounds_retries_and_repeated_writes() {
    let heap = test_view_heap();
    let start = Instant::now();
    let mut attempts = 0;
    for _ in 0..1024 {
        with_host_range(&heap, 5, 2, |_| unreachable!());
        with_host_range(&heap, 3, 1, |_| unreachable!());
        assert!(heap.host_with(|| start, |_, _| {
            attempts += 1;
            None
        }).is_none());
    }
    assert_eq!(attempts, 2);
    assert_eq!(heap.pending.lock().unwrap().slots, [5, 6, 3]);
    assert!(heap.host_with(|| start + Duration::from_secs(1), |_, _| {
        attempts += 1;
        None
    }).is_none());
    assert_eq!(attempts, 3);
}

#[test]
#[ignore = "requires D3D12; one shader-visible sampler heap, no title"]
fn failed_heap_creation_retries_and_publishes_once() {
    let mut slots = [[0u64; 2]; 2];
    let mut heap = test_view_heap();
    heap.desc.kind = SAMPLERS;
    heap.desc.count = slots.len() as u32;
    heap.start = slots.as_mut_ptr() as u64;
    with_host_range(&heap, 0, 1, |_| unreachable!());
    assert!(heap.host_with(Instant::now, |_, _| None).is_none());
    with_host_range(&heap, 1, 1, |_| unreachable!());
    let made = heap.host().expect("D3D12 sampler heap");
    assert!(heap.pending.lock().unwrap().slots.is_empty());
    assert!(std::ptr::eq(made, heap.host_after_replay().unwrap()));
    let cached = heap.host_with(Instant::now, |_, _| panic!("already published")).unwrap();
    assert!(std::ptr::eq(made, cached));
    with_host_range(&heap, 0, 1, |h| assert!(std::ptr::eq(made, h)));
    assert!(heap.pending.lock().unwrap().slots.is_empty());
}

#[test]
fn heap_offsets_and_old_two_kib_aliases_use_independent_stripes() {
    let base = 0x1234_0000;
    let coarse = crate::optimization("LARP_DESCRIPTOR_COARSE_STRIPES");
    assert_eq!(stripe_shift(), if coarse { COARSE_STRIPE_SHIFT } else { 0 });
    for i in 1..8 {
        assert_eq!(std::ptr::eq(stripe(base), stripe(base + i * 32)), coarse);
    }
    for step in [256, 2048, 4096, 131072, 1048576] {
        assert!(!std::ptr::eq(stripe(base), stripe(base + step)));
    }
    assert!(std::ptr::eq(stripe(base), stripe(base + 16)));
}

fn run_coarse(test: &str) -> bool {
    stage::tests::run_isolated_with(test, |cmd| {
        cmd.env("LARP_DESCRIPTOR_COARSE_STRIPES", "1");
        cmd.env("LARP_V2_DESC_FAST", "0");
    })
}

fn run_coarse_fast(test: &str) -> bool {
    stage::tests::run_isolated_with(test, |cmd| {
        cmd.env("LARP_DESCRIPTOR_COARSE_STRIPES", "1");
        cmd.env("LARP_V2_DESC_FAST", "1");
    })
}

#[test]
fn fine_stripes_opt_out_separates_adjacent_slots() {
    if stage::tests::run_isolated_with(
        "api::descriptor::placed_view_tests::fine_stripes_opt_out_separates_adjacent_slots",
        |cmd| {
            cmd.env("LARP_DESCRIPTOR_COARSE_STRIPES", "0");
        },
    ) {
        return;
    }
    assert_eq!(stripe_shift(), 0);
    let base = 0x1234_0000;
    for i in 1..8 {
        assert!(!std::ptr::eq(stripe(base), stripe(base + i * 32)));
    }
}

#[test]
fn coarse_runs_cover_each_slot_once_and_publish_one_completion_per_group() {
    if run_coarse("api::descriptor::placed_view_tests::coarse_runs_cover_each_slot_once_and_publish_one_completion_per_group") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;
    let fast = v2_fast::env_enabled();
    for back in [false, true] {
        for offset in 0..8 {
            // Placed heaps need not begin at an aligned address.
            let dst = 0x1234_0007 + offset * 32;
            for count in 0..=33 {
                let mut order = Vec::with_capacity(count as usize);
                let mut hints = [0; 33];
                copy_stripe_runs::<32>(dst, count, back, fast, |i, before| {
                    let word = stripe(dst + u64::from(i) * 32);
                    assert_eq!(word.load(Acquire), before + 1);
                    assert_eq!(before & STRIPE_WRITERS, 0);
                    hints[i as usize] = before + STRIPE_DONE;
                    order.push(i);
                });
                let mut expected: Vec<_> = (0..count).collect();
                if back {
                    expected.reverse();
                }
                assert_eq!(order, expected);
                for i in 0..count {
                    // Any extra guard on the group would stale earlier hints.
                    assert_eq!(stripe(dst + u64::from(i) * 32).load(Acquire), hints[i as usize]);
                }
            }
        }
    }
}

#[test]
fn coarse_sampler_copies_preserve_overlap_and_publish_once_per_group() {
    if run_coarse("api::descriptor::placed_view_tests::coarse_sampler_copies_preserve_overlap_and_publish_once_per_group") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;
    #[repr(align(256))]
    struct Slots([u8; 48 * 16]);
    let mut data = Slots(std::array::from_fn(|i| (i ^ (i >> 8)) as u8));
    let base = data.0.as_mut_ptr() as u64;
    for (from, to) in [(13, 14), (14, 13), (15, 15)] {
        // An unaligned placement crossing two 256-byte boundaries.
        let src = from * 16 + 7;
        let dst = to * 16 + 7;
        let mut expected = data.0;
        expected.copy_within(src..src + 21 * 16, dst);
        let handle = |i: usize| base + (dst + i * 16) as u64;
        let before: [u64; 21] = std::array::from_fn(|i| stripe(handle(i)).load(Acquire));
        copy_simple(std::ptr::null(), 21, handle(0), base + src as u64, SAMPLERS);
        assert_eq!(data.0, expected);
        for (i, stamp) in before.into_iter().enumerate() {
            assert_eq!(stripe(handle(i)).load(Acquire), stamp + STRIPE_DONE);
        }
    }
}

#[test]
fn coarse_fast_copies_preserve_overlap_and_publish_once_per_group() {
    if run_coarse_fast("api::descriptor::placed_view_tests::coarse_fast_copies_preserve_overlap_and_publish_once_per_group") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;
    #[repr(align(256))]
    struct Slots([u8; 48 * 32]);
    for (kind, step) in [(VIEWS_KIND, 32usize), (SAMPLERS, 16usize)] {
        let mut data = Slots(std::array::from_fn(|i| (i ^ (i >> 8)) as u8));
        let base = data.0.as_mut_ptr() as u64;
        for (from, to) in [(13, 14), (14, 13), (15, 15)] {
            let src = from * step + 7;
            let dst = to * step + 7;
            let mut expected = data.0;
            expected.copy_within(src..src + 21 * step, dst);
            let handle = |i: usize| base + (dst + i * step) as u64;
            let before: [u64; 21] = std::array::from_fn(|i| stripe(handle(i)).load(Acquire));
            copy_simple(std::ptr::null(), 21, handle(0), base + src as u64, kind);
            assert_eq!(data.0, expected);
            if from != to {
                let shift = 5 + stripe_shift();
                for (i, stamp) in before.into_iter().enumerate() {
                    // Two groups can fall on one stripe, by where the stack is.
                    let groups = (handle(0) >> shift..=handle(20) >> shift)
                        .filter(|group| std::ptr::eq(stripe(group << shift), stripe(handle(i))))
                        .count() as u64;
                    assert_eq!(stripe(handle(i)).load(Acquire), stamp + groups * STRIPE_DONE);
                }
            }
        }
    }
}

#[test]
fn coarse_neighbors_share_writer_counts_up_to_the_boundary() {
    if run_coarse("api::descriptor::placed_view_tests::coarse_neighbors_share_writer_counts_up_to_the_boundary") {
        return;
    }
    use std::sync::atomic::Ordering::Acquire;
    use std::time::{Duration, Instant};
    let base = 0x1234_0000;
    let first = writing(base);
    let last = writing(base + 7 * 32);
    let shared = stripe(base + 3 * 32);
    assert_eq!(shared.load(Acquire) & STRIPE_WRITERS, 2);
    assert_eq!(stripe(base + 8 * 32).load(Acquire) & STRIPE_WRITERS, 0);
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| read_striped(base + 3 * 32, || [42u32]));
        let until = Instant::now() + Duration::from_secs(5);
        while shared.load(Acquire) & STRIPE_PARKED == 0 && Instant::now() < until {
            std::thread::yield_now();
        }
        let parked = shared.load(Acquire) & STRIPE_PARKED != 0;
        drop(first);
        let waiting = !reader.is_finished() && shared.load(Acquire) & STRIPE_WRITERS == 1;
        drop(last);
        assert!(parked && waiting);
        assert_eq!(reader.join().unwrap(), [42]);
        assert_eq!(shared.load(Acquire) & (STRIPE_WRITERS | STRIPE_PARKED), 0);
    });
}

#[test]
fn coarse_copy_retries_torn_records_on_both_sides_of_a_boundary() {
    if run_coarse("api::descriptor::placed_view_tests::coarse_copy_retries_torn_records_on_both_sides_of_a_boundary") {
        return;
    }
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    #[repr(align(256))]
    struct Slots([[AtomicU32; 8]; 16]);
    let fast = v2_fast::env_enabled();
    for (target, back) in [(7, false), (8, true)] {
        let slots = Slots([const { [const { AtomicU32::new(1) }; 8] }; 16]);
        let base = slots.0.as_ptr() as u64;
        let overlap = Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                overlap.wait();
                copy_stripe_runs::<32>(base + 6 * 32, 4, back, fast, |i, _| {
                    for word in &slots.0[6 + i as usize] {
                        word.store(2, Relaxed);
                    }
                });
                overlap.wait();
            });
            let mut attempts = 0;
            let mut out = [[0; 4]; 4];
            read_records_batch(&[6u64, 7, 8, 9], &mut out, |&i| base + i * 32, |handle| {
                let i = ((handle - base) / 32) as usize;
                if i == target {
                    attempts += 1;
                }
                std::array::from_fn(|word| {
                    if i == target && word == 4 && attempts == 1 {
                        overlap.wait();
                        overlap.wait();
                    }
                    slots.0[i][word].load(Relaxed)
                })
            }, std::convert::identity);
            assert!(attempts >= 2);
            assert_eq!(out[target - 6], [0x0000_0002_0000_0002; 4]);
            assert!(out.iter().all(|&w| w == [0x0000_0001_0000_0001; 4] || w == [0x0000_0002_0000_0002; 4]));
        });
    }
}

#[test]
fn descriptor_readers_wait_for_the_last_writer_and_resume_together() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};
    let slot = [VIEW_TAG, 17, 23, 1, 2, 3, 4, 5];
    let handle = slot.as_ptr() as u64;
    let a = writing(handle);
    let b = writing(handle);
    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..6)
            .map(|_| scope.spawn(move || read_record::<8>(handle)))
            .collect();
        let until = Instant::now() + Duration::from_secs(5);
        let word = stripe(handle);
        while word.load(Ordering::Acquire) & STRIPE_PARKED == 0 && Instant::now() < until {
            std::thread::yield_now();
        }
        let parked = word.load(Ordering::Acquire) & STRIPE_PARKED != 0;
        drop(a);
        let still_blocked = readers.iter().all(|r| !r.is_finished());
        drop(b);
        assert!(parked && still_blocked);
        for reader in readers {
            assert_eq!(reader.join().unwrap(), slot);
        }
    });
}

#[test]
fn batch_records_match_striped_reads_for_repeats_masked_indices_and_chunk_boundaries() {
    #[repr(align(32))]
    struct Table([[u64; 4]; 65]);
    let slots = Table(std::array::from_fn(|i| std::array::from_fn(|j| (4 * i + j) as u64)));
    let table = slots.0.as_ptr() as u64;
    for indices in [vec![], vec![4; 33], (0..65).collect(), vec![64, 0, 17, 1, 17, 12, 64]] {
        let entries: Vec<_> = indices.iter().map(|i| 0x8000_0000u32 | i).collect();
        let handles: Vec<_> = indices.iter().map(|&i| table + u64::from(i) * 32).collect();
        let expected: Vec<_> = handles.iter().copied().map(record_words).collect();
        let mut out = vec![[u64::MAX; 4]; entries.len()];
        read_records_table_batch(table, &entries, 0x7fff_ffff, &mut out);
        assert_eq!(out, expected);
        out.fill([u64::MAX; 4]);
        read_records_handles(&handles, &mut out);
        assert_eq!(out, expected);
    }
    // Missing slots use the caller's zero sentinel. Invalid ranges must
    // never wrap into a low address or leave an old scratch value behind.
    let mut out = [[1; 4]; 3];
    let bytes: [u8; 64] = std::array::from_fn(|i| i as u8);
    for offset in 0..16 {
        let h = bytes[offset..].as_ptr() as u64;
        read_records_handles(&[h, h, h], &mut out);
        assert_eq!(out, [record_words(h); 3]);
        let expected = std::array::from_fn(|i| {
            let start = offset + i * 8;
            u64::from_ne_bytes(bytes[start..start + 8].try_into().unwrap())
        });
        assert_eq!(out, [expected; 3]);
    }
    read_records_handles(&[0, table, u64::MAX], &mut out);
    assert_eq!(out, [[0; 4], slots.0[0], [0; 4]]);
    read_records_table_batch(u64::MAX - 15, &[0, 1, 2], u32::MAX, &mut out);
    assert_eq!(out, [[0; 4]; 3]);
    out.fill([1; 4]);
    read_records_table_batch(0, &[0, 1, 2], u32::MAX, &mut out);
    assert_eq!(out, [[0; 4]; 3]);
}

#[test]
fn read_records_table_batch_retries_on_concurrent_writer_in_any_stripe() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    // Exercise the production batching and fallback protocol with atomic
    // payloads so the race itself is well-defined in Rust.
    let slots = [const { [const { AtomicU32::new(0) }; 8] }; 64];
    let table = slots.as_ptr() as u64;
    let entries: [usize; 64] = std::array::from_fn(|i| i);
    let handle = |&i: &usize| table + i as u64 * 32;
    let store = |i, v| {
        let _writing = writing(handle(&i));
        for word in &slots[i] {
            word.store(v, Relaxed);
        }
    };
    let mut out = [[0; 4]; 64];
    let overlap = Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            overlap.wait();
            store(43, 1);
            overlap.wait();
        });
        let mut reads = 0;
        read_records_batch(&entries, &mut out, handle, |h| {
            let i = ((h - table) / 32) as usize;
            if i == 43 {
                reads += 1;
            }
            std::array::from_fn(|j| {
                if i == 43 && reads == 1 && j == 4 {
                    overlap.wait();
                    overlap.wait();
                }
                slots[i][j].load(Relaxed)
            })
        }, std::convert::identity);
        assert!(reads >= 2);
        assert_eq!(out[43], [0x0000_0001_0000_0001; 4]);
    });
    std::thread::scope(|scope| {
        for parity in 0..2 {
            let store = &store;
            scope.spawn(move || {
                for v in 2..100_002u32 {
                    store((v as usize * 34 + parity) % 64, v);
                }
            });
        }
        for _ in 0..100_000 {
            read_records_batch(&entries, &mut out, handle, |h| {
                let slot = &slots[((h - table) / 32) as usize];
                std::array::from_fn(|j| slot[j].load(Relaxed))
            }, std::convert::identity);
            for words in &out {
                let value = words[0] as u32;
                assert_eq!(*words, [u64::from(value) * 0x1_0000_0001; 4]);
            }
        }
    });
}

#[test]
fn uninit_batch_reads_initialize_every_slot_like_the_zeroed_ones() {
    use std::mem::MaybeUninit;
    let records: Vec<[u32; 8]> = (0..70u32).map(|i| [VIEW_TAG, i, 1, i, i, i, i, i]).collect();
    let table = records.as_ptr() as u64;
    let entries: Vec<u32> = (0..70).rev().collect();
    let mut want = vec![[0; 4]; entries.len()];
    read_records_table_batch(table, &entries, u32::MAX, &mut want);
    let mut got: Vec<[u64; 4]> = Vec::with_capacity(entries.len());
    read_records_table_batch_uninit(table, &entries, u32::MAX, &mut got.spare_capacity_mut()[..entries.len()]);
    // SAFETY: the batch read wrote every slot.
    unsafe { got.set_len(entries.len()) };
    assert_eq!(got, want);
    let handles = [0, table + 32 * 5, u64::MAX];
    let mut out = [MaybeUninit::uninit(); 3];
    read_records_handles_uninit(&handles, &mut out);
    // SAFETY: as above.
    let out = out.map(|w| unsafe { w.assume_init() });
    assert_eq!(out[0], [0; 4]);
    assert_eq!(out[2], [0; 4]);
    assert_eq!(out[1], want[64]);
    let mut none = [MaybeUninit::uninit(); 2];
    read_records_table_batch_uninit(0, &[1, 2], u32::MAX, &mut none);
    // SAFETY: as above.
    assert_eq!(none.map(|w| unsafe { w.assume_init() }), [[0; 4]; 2]);
}

#[test]
fn completion_before_registration_does_not_leave_a_waiter() {
    use std::sync::atomic::{AtomicU64, Ordering};
    let word = AtomicU64::new(STRIPE_DONE);
    wait_for_writer(&word, 1);
    assert_eq!(word.load(Ordering::Acquire), STRIPE_DONE);
}

#[test]
fn remake_batch_queues_pending_slots_and_only_shader_slots_count_as_mirrored() {
    // A slot outside every shader-visible heap: the write runs, and no
    // drain remake is owed for it (VODKA v0.7.7).
    let mut loose = [0u32; 8];
    let loose_handle = loose.as_mut_ptr() as u64;
    let mut ran = false;
    assert!(!apart_from_makings(loose_handle, || ran = true));
    assert!(ran);
    remake_batch(&[loose_handle, loose_handle], host::By::Drain, false);

    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let mut heap = test_view_heap();
    heap.start = handle;
    heap.desc.count = 1;
    let at = std::ptr::from_ref(&*heap) as usize;
    shader_heaps_change(|ranges| ranges.push((handle, heap.end(), at)));
    let mut ran = false;
    assert!(apart_from_makings(handle, || ran = true));
    assert!(ran);
    // Before the heap's first bind, every handle of a batch (one or
    // several, repeated or not) waits to be replayed.
    remake_batch(&[], host::By::Drain, true);
    assert!(heap.pending.lock().unwrap().slots.is_empty());
    remake_batch(&[handle], host::By::Drain, false);
    assert_eq!(heap.pending.lock().unwrap().slots, [0]);
    remake_batch(&[handle, loose_handle, handle], host::By::Drain, true);
    assert_eq!(heap.pending.lock().unwrap().slots, [0, 0, 0]);
    shader_heaps_change(|ranges| ranges.retain(|&(_, _, h)| h != at));
}

#[test]
fn non_shader_slot_does_not_enqueue_mirror() {
    // Ported from VODKA v0.7.7 7b81822 (GPL-3.0-or-later).
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    let resource = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[28, 4, 5768, 0, 0, 1]);
    let view = View::Placed(false, resource, desc);
    event_record(handle, view.clone());
    assert_eq!(slot[0], VIEW_TAG);
    assert!(!crate::texevents::take_test_mirror(handle));

    let mut heap = test_view_heap();
    heap.start = handle;
    heap.desc.count = 1;
    let at = std::ptr::from_ref(&*heap) as usize;
    shader_heaps_change(|ranges| ranges.push((handle, heap.end(), at)));
    event_record(handle, view);
    assert!(crate::texevents::take_test_mirror(handle));
    remake_batch(&[handle], host::By::Drain, false);
    assert_eq!(heap.pending.lock().unwrap().slots, [0]);
}

#[test]
fn event_store_keeps_the_full_record_and_carried_entry() {
    let mut slot = [0u32; 8];
    let handle = slot.as_mut_ptr() as u64;
    write_words_in_table(handle, 17, 23, Some([1, 2, 3, 4, 5]));
    assert_eq!(read_record::<8>(handle), [VIEW_TAG, 17, 23, 1, 2, 3, 4, 5]);
    write_words_in_table(handle, 31, 41, None);
    assert_eq!(slot, [VIEW_TAG, 31, 41, 1, 2, 3, 4, 5]);
}

#[test]
fn normalization_keeps_address_and_buffer_fields() {
    let mut desc = [u32::MAX; 16];
    desc[1] = 1;
    let srv = normalize_placed_desc(false, &desc);
    assert_eq!(srv, [u32::MAX, 1, u32::MAX, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX,
                     u32::MAX, 0, u32::MAX, u32::MAX, 0, 0, 0, 0]);
    let uav = normalize_placed_desc(true, &desc);
    assert_eq!(uav[3], u32::MAX); // Part of FirstElement in a UAV.
    assert_eq!(uav[9..], [0, u32::MAX, u32::MAX, 0, 0, 0, 0]);
}

fn empty_views() -> Views {
    let ended = Box::leak(Box::new([const { AtomicU32::new(0) }; 64]));
    Views {
        list: Box::leak(Box::new(ViewSlots::new(ended))),
        len: 0,
        index: Default::default(),
        by_resource: Default::default(),
        free: Default::default(),
        ownerless: Default::default(),
        asked_again: Default::default(),
    }
}

/// A view whose every word comes from `seed`, of one of the kinds with
/// the most words, so a read that mixed two writes shows.
fn seeded_view(seed: u64) -> View {
    let word = |k: u32| (seed as u32).wrapping_mul(0x9E37_79B9).rotate_left(k) ^ (seed >> 32) as u32 ^ k;
    match seed % 4 {
        0 => View::Placed(seed & 8 != 0, std::array::from_fn(|k| word(k as u32)), std::array::from_fn(|k| word(k as u32 + 14))),
        1 => View::ConsoleSampler(std::array::from_fn(|k| word(k as u32))),
        2 => View::Unordered(seed as usize, !seed as usize, Some(std::array::from_fn(|k| word(k as u32)))),
        _ => View::Shader(seed as usize, (seed & 16 != 0).then(|| std::array::from_fn(|k| word(k as u32)))),
    }
}

#[test]
fn compact_table_views_read_only_their_payload() {
    for (view, len) in [
        (View::Constant(0x1234, 256), 4),
        (View::Shader(7, None), 4),
        (View::Unordered(7, 8, None), 6),
        (View::Shader(7, Some([3; 10])), 14),
        (View::Unordered(7, 8, Some([5; 10])), 16),
    ] {
        let words = encode_view(&view);
        let payload = &words[..len];
        assert_eq!(decode_view(|i| payload[i]), Some(view));
    }
}

#[test]
fn view_slot_words_round_trip_every_kind() {
    let views = [
        View::Constant(0x7FFF_1234_5678, 65_536),
        View::Shader(usize::MAX - 3, None),
        View::Shader(17, Some([1, 2, 3, 4, 5, 6, 7, 8, 9, u32::MAX])),
        View::Unordered(1 << 40, 3, None),
        View::Unordered(5, 0, Some([9; 10])),
        View::Sampler(std::array::from_fn(|k| k as u32 * 7)),
        View::ConsoleSampler(std::array::from_fn(|k| !(k as u32))),
        View::Placed(true, std::array::from_fn(|k| k as u32), std::array::from_fn(|k| u32::MAX - k as u32)),
        View::Placed(false, [0; 14], [0; 16]),
    ];
    for view in views.into_iter().chain((0..64).map(seeded_view)) {
        let encoded = encode_view(&view);
        assert_eq!(decode_view(|i| encoded[i]).as_ref(), Some(&view));
    }
    let mut bad = [0u32; VIEW_WORDS];
    bad[0] = 6;
    assert!(decode_view(|i| bad[i]).is_none());
}

#[test]
fn view_table_reads_need_the_entry_s_own_generation() {
    let mut views = empty_views();
    let slots = views.list;
    // Nothing made: no page, and generation 0 never names an entry.
    assert!(slots.view_if(0, 1).is_none());
    let view = View::Shader(7, None);
    let [i, generation] = views.entry(view.clone());
    assert_eq!(generation, 1);
    assert_eq!(slots.view_if(i, generation), Some(view.clone()));
    assert!(slots.view_if(i, 0).is_none());
    assert!(slots.view_if(i, generation + 1).is_none());
    // Unused entries of a made page hold generation 0.
    assert!(slots.view_if(i + 1, 1).is_none());
    assert!(slots.view_if(i + 1, 0).is_none());
    views.end_entry(i, &view, generation);
    assert_eq!(slots.ended.entries(0, 1), Some(vec![i]));
    assert!(slots.view_if(i, generation).is_none());
    let other = View::Shader(8, None);
    let [j, next] = views.entry(other.clone());
    assert_eq!((j, next), (i, generation + 1));
    assert!(slots.view_if(i, generation).is_none());
    assert_eq!(slots.view_if(j, next), Some(other));
    // The generation stays below the kind bits and above 0.
    let slot = slots.make(5);
    slot.publish(&view, GENERATIONS);
    views.len = 6;
    views.index.insert(view.clone(), 5);
    views.end_entry(5, &view, GENERATIONS);
    assert_eq!(views.generation(5), 1);
}

/// Writers make and end entries under the table's lock (as `entry` and
/// `forget` do) so entries are reused at new generations all the time,
/// while readers with no lock look up every (entry, generation) ever
/// given: a read gives exactly the view that generation was given for,
/// whole, or nothing; never a torn view and never the entry's next
/// view (no ABA).
#[test]
fn view_table_lock_free_reads_never_tear_or_name_a_reused_entry() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::sync::{Barrier, Mutex, RwLock};

    const WRITERS: u64 = 3;
    const READERS: usize = 5;
    const MADE: u64 = 12_000;
    const LIVE: usize = 48;
    let table = Mutex::new((empty_views(), Vec::<(u32, u32, u64)>::new()));
    let slots = table.lock().unwrap().0.list;
    let given = RwLock::new(Vec::<(u32, u32, u64)>::new());
    let done = AtomicBool::new(false);
    let (hits, misses) = (AtomicU64::new(0), AtomicU64::new(0));
    let start = Barrier::new(WRITERS as usize + READERS);
    std::thread::scope(|scope| {
        let mut writers = Vec::new();
        for w in 0..WRITERS {
            let (table, given, start) = (&table, &given, &start);
            writers.push(scope.spawn(move || {
                let mut rng = 0x2545_F491_4F6C_DD1Du64 ^ (w + 1);
                start.wait();
                for n in 0..MADE {
                    let seed = n * WRITERS + w + 1;
                    let mut guard = table.lock().unwrap();
                    let (views, live) = &mut *guard;
                    let [i, generation] = views.entry_kept(seeded_view(seed), usize::MAX);
                    live.push((i, generation, seed));
                    // Keep few entries live: most entries are reused soon.
                    while live.len() > LIVE {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        let (i, generation, seed) = live.swap_remove(rng as usize % live.len());
                        views.end_entry(i, &seeded_view(seed), generation);
                    }
                    drop(guard);
                    given.write().unwrap().push((i, generation, seed));
                }
            }));
        }
        for r in 0..READERS {
            let (given, done, hits, misses, start) = (&given, &done, &hits, &misses, &start);
            scope.spawn(move || {
                let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ r as u64;
                start.wait();
                while !done.load(Relaxed) {
                    let picked = {
                        let given = given.read().unwrap();
                        if given.is_empty() {
                            continue;
                        }
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        // Mostly the newest (still live, being reused),
                        // some of all.
                        let n = given.len();
                        let at = if rng & 3 == 0 { rng as usize % n } else { n - 1 - (rng >> 8) as usize % n.min(96) };
                        given[at]
                    };
                    let (i, generation, seed) = picked;
                    for _ in 0..16 {
                        match slots.view_if(i, generation) {
                            Some(view) => {
                                assert_eq!(view, seeded_view(seed), "entry {i} at generation {generation}");
                                hits.fetch_add(1, Relaxed);
                            }
                            None => {
                                misses.fetch_add(1, Relaxed);
                            }
                        }
                    }
                }
            });
        }
        for writer in writers {
            writer.join().unwrap();
        }
        done.store(true, Relaxed);
    });
    let (views, live) = table.into_inner().unwrap();
    // Every entry still live reads as given; the table stayed small.
    for &(i, generation, seed) in &live {
        assert_eq!(slots.view_if(i, generation), Some(seeded_view(seed)));
    }
    assert!(views.len as usize <= LIVE + WRITERS as usize + 1, "entries were not reused: {}", views.len);
    assert!(hits.load(Relaxed) > 0 && misses.load(Relaxed) > 0);
}

#[test]
fn pool_view_keys_exclude_counters_and_reused_table_entries() {
    let mut views = empty_views();
    let resource = 100;
    let counter = 200;
    let view = View::Unordered(resource, counter, None);
    let [index, generation] = views.entry(view.clone());
    let old = u64::from(generation) << 32 | u64::from(index);
    assert_eq!(views.pool_view_keys(resource), [old]);
    assert!(views.pool_view_keys(counter).is_empty());

    // As in forget, an entry released through its counter remains in
    // the primary object's reverse index after the entry is reused.
    views.index.remove(&view);
    let slot = views.list.make(index);
    slot.publish(&view, slot.generation_owned() + 1);
    views.free.push(index);
    let [reused, next] = views.entry(View::Shader(300, None));
    assert_eq!(index, reused);
    assert_ne!(generation, next);
    assert!(views.pool_view_keys(resource).is_empty());
    assert_eq!(views.pool_view_keys(300), [u64::from(next) << 32 | u64::from(index)]);
}

#[test]
fn ownerless_entries_reuse_slots_with_a_new_generation() {
    let mut views = empty_views();
    let a = View::Constant(16, 16);
    let b = View::Constant(32, 16);
    let c = View::Constant(48, 16);
    let first = views.entry_kept(a.clone(), 1);
    assert_eq!(views.entry_kept(a.clone(), 1), first);
    views.entry_kept(b.clone(), 1);
    let third = views.entry_kept(c, 1);
    assert_eq!(views.len, 2);
    assert_eq!(views.index.len(), 1);
    assert!(!views.index.contains_key(&a) && !views.index.contains_key(&b));
    assert_eq!(first[0], third[0]);
    assert_ne!(first[1], third[1]);
}

#[test]
fn ownerless_clock_gives_views_asked_again_a_second_chance() {
    let mut views = empty_views();
    let [a, b, c, d, e] = [16, 32, 48, 64, 80].map(|at| View::Constant(at, 16));
    let first_a = views.entry_kept(a.clone(), 2);
    views.entry_kept(b.clone(), 2);
    // The title asks for `a` again (a drive back into an area seen before).
    assert_eq!(views.entry_kept(a.clone(), 2), first_a);
    // FIFO would drop `a`; the clock passes over it and drops `b`.
    views.entry_kept(c.clone(), 2);
    assert!(views.index.contains_key(&a), "asked-again view kept");
    assert!(!views.index.contains_key(&b));
    assert!(views.index.contains_key(&c));
    assert_eq!(views.ownerless.len(), 2);
    // `a`'s chance is used up: unless asked again it is next to go.
    views.entry_kept(d.clone(), 2);
    assert!(!views.index.contains_key(&a));
    assert!(views.index.contains_key(&c) && views.index.contains_key(&d));
    // Everything asked again: each is passed over once, then the oldest goes,
    // never the entry being made.
    views.entry_kept(c.clone(), 2);
    views.entry_kept(d.clone(), 2);
    views.entry_kept(e.clone(), 2);
    assert!(views.index.contains_key(&e), "the new entry is never the one evicted");
    assert_eq!(views.index.len(), 2);
    assert_eq!(views.ownerless.len(), 2);
    // Of two views asked again, the older is passed over once and then goes.
    assert!(views.index.contains_key(&d));
}

#[test]
fn ownerless_cap_defaults_to_two_million_and_zero_keeps_all() {
    assert_eq!(parse_ownerless_cap(None), 2 << 20);
    assert_eq!(parse_ownerless_cap(Some(" 1048576 ")), 1 << 20);
    assert_eq!(parse_ownerless_cap(Some("0")), 0);
    assert_eq!(parse_ownerless_cap(Some("lots")), 2 << 20);
    let mut views = empty_views();
    for at in 0..64 {
        views.entry_kept(View::Constant(at * 16, 16), 0);
    }
    assert_eq!(views.index.len(), 64, "cap 0 keeps every view");
}

#[test]
fn read_record_spin_budget_yields_and_concurrent_reads_never_tear() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    assert_eq!(READ_RECORD_SPINS, 128);
    assert_eq!(READ_RECORD_YIELD, 64);
    let slot = [VIEW_TAG, 1, 1, 1, 1, 1, 1, 1].map(AtomicU32::new);
    let handle = slot.as_ptr() as u64;
    let overlap = Barrier::new(2);
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            overlap.wait();
            for v in 2..=2000 {
                {
                    let _guard = writing(handle);
                    for word in &slot[1..] {
                        word.store(v, Relaxed);
                    }
                }
                if v == 2 {
                    overlap.wait();
                }
            }
        });
        let mut attempts = 0;
        loop {
            let words = read_striped::<8>(handle, || {
                attempts += 1;
                std::array::from_fn(|i| {
                    if attempts == 1 && i == 2 {
                        // Force the very first snapshot to straddle a write.
                        overlap.wait();
                        overlap.wait();
                    }
                    slot[i].load(Relaxed)
                })
            });
            assert!(attempts >= 2);
            assert_eq!(words[0], VIEW_TAG);
            let v = words[1];
            assert!((2..=2000).contains(&v));
            assert_eq!(&words[1..], &[v; 7]);
            if writer.is_finished() {
                break;
            }
        }
        writer.join().unwrap();
    });
}
