use super::*;

#[test]
fn strides_elide_unchanged_wc_writes_and_update_on_change() {
    let mut backing = vec![0xDEAD_BEEFu32; 16];
    let strides = Strides::with_len((), backing.as_mut_ptr(), backing.len());

    // Matches initial RAM shadow (0): WC mapping is not touched.
    assert!(!write_stride(Some(&strides), 3, 0));
    assert_eq!(strides.held_for_test(3), 0);
    // SAFETY: test owns `backing` exclusively here.
    assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0xDEAD_BEEF);

    // First change writes both RAM shadow and mapped dword.
    assert!(write_stride(Some(&strides), 3, 16));
    assert_eq!(strides.held_for_test(3), 16);
    assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 16);

    // Repeating the same value elides the WC write (sentinel stays untouched).
    unsafe { backing.as_mut_ptr().add(3).write_volatile(0xCAFE_BABE) };
    assert!(!write_stride(Some(&strides), 3, 16));
    assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0xCAFE_BABE);

    // Clearing back to 0 writes again.
    assert!(write_stride(Some(&strides), 3, 0));
    assert_eq!(strides.held_for_test(3), 0);
    assert_eq!(unsafe { backing.as_ptr().add(3).read_volatile() }, 0);

    // Out-of-bounds slot and `None` table are ignored.
    assert!(!write_stride(Some(&strides), 16, 4));
    assert!(!write_stride(None::<&Strides<()>>, 0, 4));

    // With `Mirror` active, `Strides::held` stays empty (zero duplicate RAM)
    // and `write_stride_with` delegates WC elision to `Mirror::stride_changes`.
    let mut mbacking = vec![0xDEAD_BEEFu32; 8];
    let mstrides = Strides::with_len((), mbacking.as_mut_ptr(), 0);
    let mirror = crate::renderopt::Mirror::allocate(8, 8);
    assert!(!write_stride_with(Some(&mstrides), Some(&mirror), 2, 0));
    assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 0xDEAD_BEEF);
    assert!(write_stride_with(Some(&mstrides), Some(&mirror), 2, 32));
    assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 32);
    unsafe { mbacking.as_mut_ptr().add(2).write_volatile(0xBEEF_CAFE) };
    assert!(!write_stride_with(Some(&mstrides), Some(&mirror), 2, 32));
    assert_eq!(unsafe { mbacking.as_ptr().add(2).read_volatile() }, 0xBEEF_CAFE);
}

#[test]
fn strides_disjoint_slots_are_thread_safe() {
    struct SharedStrides(Strides<()>);
    // SAFETY: test threads write strictly disjoint indices within `backing`.
    unsafe impl Sync for SharedStrides {}

    let mut backing = vec![0u32; 6 * 128];
    let base = backing.as_mut_ptr() as usize;
    let strides = SharedStrides(Strides::with_len((), backing.as_mut_ptr(), backing.len()));
    let strides_ref = &strides;
    std::thread::scope(|scope| {
        for t in 0..6u32 {
            scope.spawn(move || {
                for i in 0..128u32 {
                    let slot = t * 128 + i;
                    let val = (t + 1) * 1000 + i;
                    assert!(write_stride(Some(&strides_ref.0), slot, val));
                    assert!(!write_stride(Some(&strides_ref.0), slot, val));
                    assert_eq!(strides_ref.0.held_for_test(slot), val);
                }
            });
        }
    });
    for t in 0..6u32 {
        for i in 0..128u32 {
            let slot = t * 128 + i;
            let val = (t + 1) * 1000 + i;
            // SAFETY: all writer threads joined.
            assert_eq!(unsafe { (base as *const u32).add(slot as usize).read_volatile() }, val);
        }
    }
}

#[test]
fn write_slot_shape_skips_unchanged_stores() {
    let mut backing = vec![0u32; 8];
    let shifts = Shifts {
        buffer: (),
        card: backing.as_mut_ptr(),
        held: (0..8).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
        shape: (0..8).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
    };
    write_slot_shape(Some(&shifts), 5, 11);
    assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), 11);
    write_slot_shape(Some(&shifts), 5, 11);
    assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), 11);
    write_slot_shape(Some(&shifts), 5, UAV_SHAPE | 11);
    assert_eq!(shifts.shape[5].load(std::sync::atomic::Ordering::Relaxed), UAV_SHAPE | 11);
}

#[test]
fn simple_bundle_requires_one_unbroken_source_range() {
    assert!(consecutive_slots(&[91]));
    assert!(consecutive_slots(&(23..5023).collect::<Vec<_>>()));
    assert!(consecutive_slots(&[u32::MAX - 1, u32::MAX]));
    assert!(!consecutive_slots(&[u32::MAX, 0]));
    assert!(!consecutive_slots(&[3, 4, 4]));
    assert!(!consecutive_slots(&[3, 4, 6]));
    assert!(!consecutive_slots(&[4, 3]));
}

#[test]
fn bundle_batches_preserve_sources_and_metadata_across_range_boundaries() {
    fn check(slots: &[u32], expected: &[(usize, usize)]) {
        let mut handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BUNDLE_RANGES];
        let mut sizes = [0; BUNDLE_RANGES];
        let mut copies = Vec::new();
        let mut metadata = Vec::new();
        let mut batches = Vec::new();
        while copies.len() < slots.len() {
            let base = copies.len();
            let (n, ranges) = bundle_batch(
                &slots[base..], &mut handles, &mut sizes,
                |from| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: from as usize },
                |k, from| {
                    assert_eq!(base + k as usize, metadata.len());
                    metadata.push(from);
                },
            );
            assert!(n > 0 && ranges > 0);
            batches.push((n, ranges));
            for i in 0..ranges {
                copies.extend((0..sizes[i]).map(|j| handles[i].ptr as u32 + j));
            }
            assert_eq!(copies.len(), base + n);
        }
        assert_eq!(batches, expected);
        assert_eq!(copies, slots);
        assert_eq!(metadata, slots);
    }
    check(&(7..5007).collect::<Vec<_>>(), &[(5000, 1)]);
    check(&[9, 9, 10, 8, u32::MAX, 0, 1], &[(7, 5)]);
    let slots: Vec<_> = (0..64).map(|i| i * 2).chain(127..200).chain([5, 6, 8]).collect();
    check(&slots, &[(140, 66)]);
    check(&[1; 129], &[(128, 128), (1, 1)]);
    let slots: Vec<_> = (0..128).map(|i| i * 2).chain(255..328).chain([5, 6, 8]).collect();
    check(&slots, &[(201, 128), (3, 2)]);
}

#[test]
fn copy_memo_probes_wrap_and_survive_failed_refresh_and_replacement() {
    use std::sync::Arc;
    let mut memo = CopyMemo::<u64>::default();
    let keys: Vec<_> = (1..1_000_000u64)
        .filter(|&a| CopyMemo::<u64>::slot_index(a, 64) == LIST_MEMO_SLOTS - 1)
        .take(5).collect();
    assert_eq!(keys.len(), 5);
    let mut owners: Vec<_> = keys.iter().copied().map(Arc::new).collect();
    let get = |memo: &mut CopyMemo<u64>, i: usize, owner: Option<&Arc<u64>>, hit: bool| {
        memo.get_or_insert_with(
            1, 1, 1, keys[i], 64, || 1, || 1, |v| {
                assert!(hit);
                assert_eq!(*v, keys[i]);
            }, |_, _| {
                assert!(!hit);
                owner.cloned()
            },
        )
    };
    for (i, owner) in owners.iter().take(4).enumerate() {
        assert!(get(&mut memo, i, Some(owner), false).is_some());
    }
    owners[1] = Arc::new(keys[1]);
    assert!(get(&mut memo, 1, None, false).is_none());
    assert!(get(&mut memo, 3, None, true).is_some());
    assert!(get(&mut memo, 1, Some(&owners[1]), false).is_some());
    assert!(get(&mut memo, 4, Some(&owners[4]), false).is_some());
    for i in 1..5 {
        assert!(get(&mut memo, i, None, true).is_some());
    }
    assert!(get(&mut memo, 0, None, false).is_none());
    assert_eq!(memo.occupied.len(), 4);
    memo.clear();
    assert!(owners.iter().all(|o| Arc::weak_count(o) == 0));
}

#[test]
fn copy_memo_retains_aligned_tables_across_second_pass() {
    use std::sync::Arc;
    let mut memo = CopyMemo::default();
    let owners: Vec<_> = (0..5000).map(Arc::new).collect();
    for stride in [64, 256, 1024, 2048, 4096] {
        memo.clear();
        for pass in 0..2 {
            for (i, owner) in owners.iter().enumerate() {
                let address = 0x1_0000_0000 + i as u64 * stride;
                let found = memo.get_or_insert_with(
                    1, 1, 1, address, 256, || 1, || 1, |_| {}, |_, _| {
                        assert_eq!(pass, 0, "miss at stride {stride}, index {i}");
                        Some(owner.clone())
                    },
                );
                assert!(Arc::ptr_eq(&found.unwrap(), owner));
            }
        }
    }
}

#[test]
fn copy_memo_holds_5000_ranges_and_clears_via_occupied_and_full_sweep() {
    use std::sync::Arc;

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let count = 5_000usize;
    let owners: Vec<Arc<u64>> = (0..count).map(|i| Arc::new(i as u64)).collect();
    let addr = |i: usize| 0x1_0000_0000u64 + (i as u64) * 0x1000;

    // First pass populates the memo (simulating mirror_for_heap_pass).
    let mut misses = 0usize;
    let mut hits = 0usize;
    for (i, owner) in owners.iter().enumerate() {
        let v = memo
            .get_or_insert_with(0x1000, 1, 1, addr(i), 256, || 1, || 1, |_| hits += 1, |_, _| {
                misses += 1;
                Some(owner.clone())
            })
            .expect("populate");
        assert_eq!(*v, i as u64);
    }
    assert_eq!((misses, hits), (count, 0));

    // Second pass (simulating buffer_copy_watched). The direct-mapped
    // cache hit only 3,762 of these 5,000 page-aligned ranges.
    let mut second_hits = 0usize;
    for (i, owner) in owners.iter().enumerate() {
        let v = memo
            .get_or_insert_with(0x1000, 1, 1, addr(i), 256, || 1, || 1, |_| second_hits += 1, |_, _| {
                Some(owner.clone())
            })
            .expect("second pass");
        assert_eq!(*v, i as u64);
    }
    assert!(second_hits >= 4_900, "expected >=4900/5000 hits, got {second_hits}");

    // Push past half capacity to exercise the full-sweep clear branch.
    let extra_owners: Vec<Arc<u64>> = (0..4_000usize).map(|i| Arc::new(100_000 + i as u64)).collect();
    for (i, owner) in extra_owners.iter().enumerate() {
        memo.get_or_insert_with(0x1000, 1, 1, addr(count + i), 256, || 1, || 1, |_| {}, |_, _| Some(owner.clone()));
    }
    assert_eq!(memo.occupied.len(), LIST_MEMO_SLOTS / 2);
    memo.clear_for(0x1000);
    assert!(memo.occupied.is_empty());
    assert!(memo.slots.iter().all(Option::is_none));

    // Small draw below half capacity: clear_for drains only `occupied`.
    for i in 0..8 {
        memo.get_or_insert_with(0x2000, 2, 1, addr(i), 256, || 2, || 1, |_| {}, |_, _| Some(owners[i].clone()));
    }
    assert_eq!(memo.occupied.len(), 8);
    memo.clear_for(0x2000);
    assert!(memo.occupied.is_empty());
    assert!(memo.slots.iter().all(Option::is_none));

    // Repeated dead-weak evictions never grow `occupied` past half capacity.
    for i in 0..(LIST_MEMO_SLOTS + 100) {
        let temp = Arc::new(i as u64);
        memo.get_or_insert_with(0x3000, 3, 1, 0x9000, 64, || 3, || 1, |_| {}, |_, _| Some(temp.clone()));
        drop(temp);
    }
    assert_eq!(memo.occupied.len(), 1);
    memo.clear();
    assert!(memo.occupied.is_empty());
    assert!(memo.slots.iter().all(Option::is_none));
}

#[test]
fn replace_kept_fast_path_skips_lock_when_both_none_and_is_thread_safe() {
    let kept: Vec<Mutex<Option<u32>>> = (0..64).map(|_| Mutex::new(None)).collect();
    let bits = AtomicSlotSet::new(64);

    // Hold slot 5's mutex on this thread: None -> None must return without
    // attempting to lock slot 5 (would deadlock otherwise).
    let guard = kept[5].lock().unwrap();
    let old = replace_kept_slot(&kept, Some(&bits), 5, None, PartialEq::eq, |_| {
        panic!("title slot must not call mark_dynamic");
    });
    assert_eq!(old, None);
    drop(guard);

    // Full lifecycle: None -> Some(10) -> Some(10) -> Some(20) -> None.
    assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(10), PartialEq::eq, |_| panic!("unexpected")), None);
    assert!(bits.contains(5));
    assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(10), PartialEq::eq, |_| panic!("unexpected")), None);
    assert!(bits.contains(5));
    assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, Some(20), PartialEq::eq, |_| panic!("unexpected")), Some(10));
    assert!(bits.contains(5));
    assert_eq!(replace_kept_slot(&kept, Some(&bits), 5, None, PartialEq::eq, |_| panic!("unexpected")), Some(20));
    assert!(!bits.contains(5));

    // Dynamic path (`title_bits = None`) still notifies `mark_dynamic`.
    let mut marks = Vec::new();
    assert_eq!(replace_kept_slot(&kept, None, 7, Some(1), PartialEq::eq, |on| marks.push(on)), None);
    assert_eq!(replace_kept_slot(&kept, None, 7, Some(1), PartialEq::eq, |on| marks.push(on)), None);
    assert_eq!(replace_kept_slot(&kept, None, 7, None, PartialEq::eq, |on| marks.push(on)), Some(1));
    assert_eq!(marks, [true, true, false]);

    // 6-thread disjoint-slot safety.
    let kept_wide: Vec<Mutex<Option<u32>>> = (0..6 * 64).map(|_| Mutex::new(None)).collect();
    let bits_wide = AtomicSlotSet::new(6 * 64);
    std::thread::scope(|scope| {
        for t in 0..6u32 {
            let kept_ref = &kept_wide;
            let bits_ref = &bits_wide;
            scope.spawn(move || {
                for i in 0..64u32 {
                    let slot = t * 64 + i;
                    assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, None, PartialEq::eq, |_| {}), None);
                    assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, Some(slot), PartialEq::eq, |_| {}), None);
                    assert!(bits_ref.contains(slot));
                    assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, Some(slot), PartialEq::eq, |_| {}), None);
                    if i % 2 == 0 {
                        assert_eq!(replace_kept_slot(kept_ref, Some(bits_ref), slot, None, PartialEq::eq, |_| {}), Some(slot));
                        assert!(!bits_ref.contains(slot));
                    }
                }
            });
        }
    });
    for slot in 0..6 * 64u32 {
        let expected = (slot % 2 == 1).then_some(slot);
        assert_eq!(bits_wide.contains(slot), expected.is_some());
        assert_eq!(*kept_wide[slot as usize].lock().unwrap(), expected);
    }
}

#[test]
fn update_buffer_membership_without_mirror_tracks_transitions_and_heap_pass() {
    let buffers = AtomicSlotSet::new(64);
    let changed = AtomicChangeSet::new(64);

    // Non-buffer on empty slot: no change queued.
    update_buffer_membership(&buffers, &changed, None, 4, false, Some(By::Write));
    assert!(!buffers.contains(4));
    assert!(changed.is_empty());

    // Insert buffer by Write queues change.
    update_buffer_membership(&buffers, &changed, None, 4, true, Some(By::Write));
    assert!(buffers.contains(4));
    assert_eq!(drain_buffer_changes(&changed), [4]);

    // Steady-state buffer by HeapPass keeps membership and queues nothing.
    update_buffer_membership(&buffers, &changed, None, 4, true, Some(By::HeapPass));
    assert!(buffers.contains(4));
    assert!(changed.is_empty());

    // Leaving buffer set removes membership and queues change.
    update_buffer_membership(&buffers, &changed, None, 4, false, Some(By::Write));
    assert!(!buffers.contains(4));
    assert_eq!(drain_buffer_changes(&changed), [4]);
}
