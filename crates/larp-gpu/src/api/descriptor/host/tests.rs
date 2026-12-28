use super::*;

#[test]
fn depth_plane_uavs_are_registered_while_their_view_lives() {
    let (depth, read_only) = (0x5EED_0D00_usize, 0x5EED_0E00_usize);
    super::super::VIEWS.lock().unwrap().entry(View::Unordered(depth, 0, None));
    super::super::VIEWS.lock().unwrap().entry(View::Shader(read_only, None));
    assert!(has_registered_depth_plane_uav(depth));
    assert!(!has_registered_depth_plane_uav(read_only));
    assert!(!has_registered_depth_plane_uav(0x5EED_0F00));
    assert_eq!(registered_uavs(depth), [true; 2]);
    assert_eq!(registered_uavs(0x5EED_0F00), [false; 2]);
    super::super::forget(depth);
    super::super::forget(read_only);
    assert!(!has_registered_depth_plane_uav(depth));
}

#[test]
fn stencil_plane_uavs_are_told_apart() {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    assert!(!stencil_plane_uav(&desc));
    desc.Anonymous.Texture2D.PlaneSlice = 1;
    assert!(stencil_plane_uav(&desc));
    desc.Anonymous.Texture2D.PlaneSlice = 0;
    desc.Format.0 = 47;
    assert!(stencil_plane_uav(&desc));
}

#[test]
fn ended_buffer_views_keep_the_null_kind_they_were_made_with() {
    assert_eq!(made_null_kind(&View::Constant(0x1000, 256), 0), NULL_KIND_CBV);
    assert_eq!(made_null_kind(&View::Shader(1, None), 11), NULL_KIND_BUF_SRV);
    assert_eq!(made_null_kind(&View::Unordered(1, 0, None), UAV_SHAPE | 10), NULL_KIND_BUF_UAV);
    assert_eq!(made_null_kind(&View::Shader(1, None), 0), NULL_KIND_OTHER);
    assert_eq!(null_kind_shape(NULL_KIND_BUF_SRV), 11);
}

#[test]
fn copy_memo_defaults_on_and_honors_disable_values() {
    assert!(parse_copy_memo(None));
    assert!(parse_copy_memo(Some("")));
    assert!(!parse_copy_memo(Some("0")));
    assert!(!parse_copy_memo(Some("off")));
    assert!(!parse_copy_memo(Some("FALSE")));
    assert!(!parse_copy_memo(Some(" no ")));
    assert!(parse_copy_memo(Some("invalid")));

    assert!(parse_copy_memo(Some("1")));
    assert!(parse_copy_memo(Some("on")));
    assert!(parse_copy_memo(Some("TRUE")));
    assert!(parse_copy_memo(Some(" yes ")));
}

#[test]
fn copy_memo_weak_does_not_pin_strong_count_and_falls_back_after_eviction() {
    use std::sync::Arc;

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let owner = Arc::new(42u64);
    assert_eq!(Arc::strong_count(&owner), 1);

    let mut misses = 0u32;
    let mut hits = 0u32;

    // First lookup caches Weak<u64>; once the caller drops its Arc, strong_count stays 1.
    {
        let v1 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(owner.clone())
            })
            .expect("cached entry");
        assert_eq!(*v1, 42);
        assert_eq!(Arc::strong_count(&owner), 2);
    }
    assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo must not pin Arc strong_count above 1");
    assert_eq!((misses, hits), (1, 0));

    // Hit upgrades Weak<u64>, runs on_hit, and again leaves strong_count == 1 after drop.
    {
        let v2 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(Arc::new(999))
            })
            .expect("cache hit");
        assert_eq!(*v2, 42);
        assert!(Arc::ptr_eq(&v2, &owner));
    }
    assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo hit must leave Arc strong_count at 1");
    assert_eq!((misses, hits), (1, 1));

    // Evict the backing Arc (simulating shadow.rs reclaiming an idle window on another thread).
    drop(owner);

    // Lookup sees dead Weak, clears the stale slot, and falls back to fresh lookup.
    let replacement = Arc::new(99u64);
    {
        let v3 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(replacement.clone())
            })
            .expect("fallback after eviction");
        assert_eq!(*v3, 99);
        assert!(Arc::ptr_eq(&v3, &replacement));
    }
    assert_eq!(Arc::strong_count(&replacement), 1);
    assert_eq!((misses, hits), (2, 1));
    assert_eq!(memo.occupied.len(), 1);

    // A failed refresh keeps a probe marker but no backing allocation.
    let weak = Arc::downgrade(&replacement);
    drop(replacement);
    let gone = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        None
    });
    assert!(gone.is_none());
    assert_eq!(memo.occupied.len(), 1);
    let marker = memo.slots[CopyMemo::<u64>::slot_index(0xA000, 64)].as_ref().unwrap();
    assert!(!marker.2.ptr_eq(&weak));
    assert!(marker.2.upgrade().is_none());
    assert_eq!((misses, hits), (3, 1));
}

#[test]
fn copy_memo_invalidates_on_list_seq_frame_clear_and_nested_scope() {
    use std::sync::Arc;

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let a = Arc::new(10u64);
    let b = Arc::new(20u64);
    let c = Arc::new(30u64);
    let d = Arc::new(40u64);
    let mut misses = 0u32;
    let mut hits = 0u32;

    let v1 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        Some(a.clone())
    });
    assert_eq!(v1.as_deref(), Some(&10));

    // None is never cached.
    let none = memo.get_or_insert_with(0x1000, 1, 10, 0xB000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        None
    });
    assert!(none.is_none());

    // Stage seq change invalidates cache.
    let v2 = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, || 2, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        Some(b.clone())
    });
    assert_eq!(v2.as_deref(), Some(&20));

    // Frame change invalidates cache.
    let v3 = memo.get_or_insert_with(0x1000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
        misses += 1;
        Some(c.clone())
    });
    assert_eq!(v3.as_deref(), Some(&30));

    // Switching list invalidates cache.
    let v4 = memo.get_or_insert_with(0x2000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
        misses += 1;
        Some(d.clone())
    });
    assert_eq!(v4.as_deref(), Some(&40));
    assert_eq!((misses, hits), (5, 0));

    // Targeted clear_for ignores other lists and clears the matching list.
    memo.clear_for(0x1000);
    assert_eq!(memo.occupied.len(), 1);
    memo.clear_for(0x2000);
    assert_eq!(memo.occupied.len(), 0);

    // Disabled memo_scope_with must not touch MEMO_LIST TLS.
    assert_eq!(MEMO_LIST.get(), 0);
    {
        let _off = memo_scope_with(0x9999, false);
        assert_eq!(MEMO_LIST.get(), 0);
    }
    assert_eq!(MEMO_LIST.get(), 0);

    // Nested enabled MemoScope restores previous list id on drop.
    {
        let _outer = memo_scope_with(0x1111, true);
        assert_eq!(MEMO_LIST.get(), 0x1111);
        {
            let _inner = memo_scope_with(0x2222, true);
            assert_eq!(MEMO_LIST.get(), 0x2222);
        }
        assert_eq!(MEMO_LIST.get(), 0x1111);
    }
    assert_eq!(MEMO_LIST.get(), 0);
}

#[test]
fn copy_memo_rejects_stale_hit_after_concurrent_stage_change() {
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    // Sanity-check that live stage::changed() advances stage::seq() (SeqCst).
    let live_before = crate::descriptor::stage::seq();
    crate::descriptor::stage::changed(0xA000, 0xA040);
    assert!(crate::descriptor::stage::seq() > live_before);

    let seq = Arc::new(AtomicU64::new(1));
    let old_arc = Arc::new(100u64);
    let new_arc = Arc::new(200u64);
    // External holder simulates another command list keeping the old Shadow
    // alive so Weak::upgrade() succeeds despite the concurrent remap.
    let pinned_old = old_arc.clone();
    let mapping = Arc::new(Mutex::new(old_arc));

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let mut hits = 0u32;
    let mut misses = 0u32;

    // Prime the memo at seq == 1.
    {
        let s0 = seq.load(Ordering::SeqCst);
        let primed = memo
            .get_or_insert_with(
                0x1000,
                s0,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("primed entry");
        assert!(Arc::ptr_eq(&primed, &pinned_old));
    }
    assert_eq!((misses, hits, memo.occupied.len()), (1, 0, 1));

    let sampled_seq = Arc::new(Barrier::new(2));
    let remapped = Arc::new(Barrier::new(2));

    std::thread::scope(|scope| {
        let seq_w = seq.clone();
        let map_w = mapping.clone();
        let new_w = new_arc.clone();
        let b_sampled = sampled_seq.clone();
        let b_remapped = remapped.clone();
        let writer = scope.spawn(move || {
            b_sampled.wait();
            {
                let mut guard = map_w.lock().unwrap();
                *guard = new_w;
                seq_w.fetch_add(1, Ordering::SeqCst);
            }
            b_remapped.wait();
        });

        // Reader samples seq_before == 1 and pauses before hitting the memo.
        let seq_before = seq.load(Ordering::SeqCst);
        assert_eq!(seq_before, 1);
        sampled_seq.wait();
        remapped.wait();

        // Old Arc is still live (Weak::upgrade() succeeds), yet the post-hit
        // sequence check must detect seq == 2, discard the stale Arc, clear
        // the memo, and fall back to a fresh lookup returning new_arc.
        assert_eq!(Arc::strong_count(&pinned_old), 1);
        let got = memo
            .get_or_insert_with(
                0x1000,
                seq_before,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("fallback lookup");
        assert!(Arc::ptr_eq(&got, &new_arc), "must return remapped shadow, not stale cached Arc");
        assert_eq!(*got, 200);
        assert_eq!(hits, 0, "stale hit must not run on_hit");
        assert_eq!(misses, 2, "stale hit must fall back to lookup");
        assert_eq!(memo.occupied.len(), 0, "stale cache must be cleared on sequence mismatch");
        assert_eq!(Arc::strong_count(&pinned_old), 1, "stale Arc must not remain referenced");

        writer.join().unwrap();
    });

    // Subsequent lookups at the new sequence populate cleanly and hit.
    let s_now = seq.load(Ordering::SeqCst);
    assert_eq!(s_now, 2);
    let fresh = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                Some(mapping.lock().unwrap().clone())
            },
        )
        .expect("populate at new seq");
    assert!(Arc::ptr_eq(&fresh, &new_arc));
    let cached = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                None
            },
        )
        .expect("hit at new seq");
    assert!(Arc::ptr_eq(&cached, &new_arc));
    assert_eq!((misses, hits, memo.occupied.len()), (3, 1, 1));
}

#[test]
fn copy_memo_does_not_cache_stale_miss_after_concurrent_stage_change() {
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    let seq = Arc::new(AtomicU64::new(1));
    let old_arc = Arc::new(10u64);
    let new_arc = Arc::new(20u64);
    let pinned_old = old_arc.clone();
    let mapping = Arc::new(Mutex::new(old_arc));

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let mut hits = 0u32;
    let mut misses = 0u32;

    let entered_lookup = Arc::new(Barrier::new(2));
    let remapped = Arc::new(Barrier::new(2));

    std::thread::scope(|scope| {
        let seq_w = seq.clone();
        let map_w = mapping.clone();
        let new_w = new_arc.clone();
        let b_entered = entered_lookup.clone();
        let b_remapped = remapped.clone();
        let writer = scope.spawn(move || {
            b_entered.wait();
            {
                let mut guard = map_w.lock().unwrap();
                *guard = new_w;
                seq_w.fetch_add(1, Ordering::SeqCst);
            }
            b_remapped.wait();
        });

        // Reader misses at seq == 1; writer advances seq to 2 while lookup runs.
        let seq_before = seq.load(Ordering::SeqCst);
        let got = memo
            .get_or_insert_with(
                0x1000,
                seq_before,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    let snapshot = mapping.lock().unwrap().clone();
                    entered_lookup.wait();
                    remapped.wait();
                    Some(snapshot)
                },
            )
            .expect("in-flight lookup result");
        assert!(Arc::ptr_eq(&got, &pinned_old));
        assert_eq!(
            memo.occupied.len(), 0,
            "must not insert lookup result when stage sequence advanced mid-lookup"
        );

        writer.join().unwrap();
    });

    // Next lookup at seq == 2 must miss and return new_arc rather than stale old_arc.
    let s_now = seq.load(Ordering::SeqCst);
    assert_eq!(s_now, 2);
    let next = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                Some(mapping.lock().unwrap().clone())
            },
        )
        .expect("fresh lookup at seq 2");
    assert!(Arc::ptr_eq(&next, &new_arc));
    assert_eq!((misses, hits, memo.occupied.len()), (2, 0, 1));
}

#[test]
#[ignore = "isolated D3D12 device with LARP_COPY_MEMO=1 and LARP_OBJECT_DIRECT=0"]
fn copy_memo_refusal_remains_retryable_inside_a_real_bind_scope() {
    use crate::shadow::first_upload_tests::{refuse_once, with_object};
    assert!(copy_memo());
    crate::host::host().expect("D3D12 device");
    with_object(|bytes| {
        let at = bytes.as_ptr() as u64;
        let _scope = memo_scope(17);
        assert!(refuse_once(|| find_in_list(at, 256)).is_err());
        let first = find_in_list(at, 256).unwrap().unwrap().shared();
        let again = find_in_list(at, 256).unwrap().unwrap().shared();
        assert!(std::sync::Arc::ptr_eq(&first, &again));
        assert!(COPY_MEMO.with_borrow(|memo| !memo.occupied.is_empty()));
        clear_list_memo(17);
        assert_eq!(COPY_MEMO.with_borrow(|memo| memo.occupied.len()), 0);
    });
}

#[test]
#[ignore = "requires an isolated D3D12 device"]
fn dynamic_batches_reserve_fixed_slots_and_release_holds() {
    let gpu = crate::host::host().expect("D3D12 device");
    let heap = HostHeap::new(false, 32).unwrap();
    let free = || heap.fast_pool.as_ref().map_or_else(
        || heap.next.lock().unwrap().free, v2_fast::AtomicSlotPool::free,
    );
    let before = free();
    let resource = gpu.uav_buffer(crate::hostmem::Pool::Bind, 256).unwrap();
    for _ in 0..16 {
        let (first, count) = heap.dynamic_batch(48, 64).unwrap();
        assert!(first > heap.dynamic_base);
        assert_eq!(count, 48);
        assert_eq!(free(), before - count);
        heap.keep_shown(first, &resource);
        heap.keep_shown(first + count - 1, &resource);
        heap.release(first, count);
        assert!(heap.kept[first as usize].lock().unwrap().is_none());
        assert!(heap.kept[(first + count - 1) as usize].lock().unwrap().is_none());
        assert_eq!(free(), before);
    }
    let first = heap.dynamic(before).unwrap();
    assert_eq!(first, heap.dynamic_base + heap.dynamic - before);
    assert_eq!(free(), 0);
    heap.release(first, before);
    assert_eq!(free(), before);
}

#[test]
fn raw_srv_writes_visible_directly_or_publishes_from_shadow() {
    use std::cell::Cell;
    let visible = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0 };
    let shadow = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 1 };
    let slots = [Cell::new(0), Cell::new(0)];
    write_raw_srv(visible, None, |at| slots[at.ptr].set(1), |_, _| panic!("unexpected copy"));
    assert_eq!((slots[0].get(), slots[1].get()), (1, 0));
    write_raw_srv(visible, Some(shadow), |at| slots[at.ptr].set(2), |dst, src| {
        assert_eq!((dst.ptr, src.ptr), (visible.ptr, shadow.ptr));
        slots[dst.ptr].set(slots[src.ptr].get());
    });
    assert_eq!((slots[0].get(), slots[1].get()), (2, 2));
}

#[test]
fn remake_batch_dedups_identical_tex_desc_srvs() {
    use std::cell::Cell;
    use std::sync::Arc;

    let owner = crate::texevents::Hosted::for_compaction_test(0);
    let mut batch = RemakeBatch::new(10);
    let entries = &mut batch.cache.as_mut().unwrap().entries;
    let cpu = |ptr| D3D12_CPU_DESCRIPTOR_HANDLE { ptr };
    let words = [28, 5, 5768, 0, 1, 4, 0, 2, 0, 0];
    let key = (17, words);
    // Mock D3D12 storage with disjoint title and private CPU ranges.
    let slots = [const { Cell::new(None) }; 64];
    let creates = Cell::new(0);
    let hits = Cell::new(0);
    let mut write = |dst, key| {
        write_batch_srv(
            entries, key, &owner, cpu(dst), |i| Some(cpu(32 + i as usize)),
            |at| {
                creates.set(creates.get() + 1);
                slots[at.ptr].set(Some(key));
                Some(5)
            },
            |dst, src, hit| {
                assert!(src.ptr >= 32);
                hits.set(hits.get() + usize::from(hit));
                slots[dst.ptr].set(slots[src.ptr].get());
            },
        )
    };
    for i in 0..10 {
        assert_eq!(write(i, key), Some(5));
        assert_eq!(slots[i].get(), Some(key));
    }
    assert_eq!((creates.get(), hits.get()), (1, 9));
    // A translator replacing the first destination, then duplicate
    // handles and a change of resource or of any SRV word.
    slots[0].set(None);
    assert_eq!(write(1, key), Some(5));
    assert_eq!(slots[1].get(), Some(key));
    assert_eq!(write(0, (18, words)), Some(5));
    for i in 0..10 {
        let mut changed = words;
        changed[i] ^= 1;
        assert_eq!(write(0, (17, changed)), Some(5));
        assert_eq!(slots[0].get(), Some((17, changed)));
    }
    assert_eq!(write(0, key), Some(5));
    assert_eq!(slots[0].get(), Some(key));
    assert_eq!(creates.get(), 12);
    assert_eq!(Arc::strong_count(&owner), 13);
    drop(batch);
    assert_eq!(Arc::strong_count(&owner), 1);
    // The spare cache comes back empty; a single remake takes none.
    assert!(RemakeBatch::new(10).cache.as_ref().unwrap().entries.is_empty());
    assert!(RemakeBatch::new(1).cache.is_none());
}

#[test]
fn batch_srv_refusal_and_scratch_failure_do_not_seed_the_cache() {
    let mut entries = crate::host::FastMap::default();
    let owner = crate::texevents::Hosted::for_compaction_test(0);
    let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 1 };
    let scratch = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 2 };
    for target in [Some(scratch), None] {
        let shape = write_batch_srv(
            &mut entries, (17, [0; 10]), &owner, dst,
            |_| target,
            |at| {
                assert_eq!(at, target.unwrap_or(dst));
                (at == dst).then_some(4)
            },
            |_, _, _| panic!("invalid scratch copy"),
        );
        assert_eq!(shape, target.is_none().then_some(4));
        assert!(entries.is_empty());
    }
}

#[test]
fn dropping_a_heap_range_removes_only_one_matching_registration() {
    let gpu = 0x1234_5678_abcd_0000;
    let first = GpuRange::register(gpu, 16, 32, false);
    let second = GpuRange::register(gpu, 16, 32, false);
    let sampler = GpuRange::register(gpu, 8, 16, true);
    let count = || near_heaps(gpu + 32).matches("view heap 0x12345678abcd0000+0x200: inside, slot 1").count();
    assert_eq!(count(), 2);
    drop(first);
    assert_eq!(count(), 1);
    drop(second);
    assert_eq!(count(), 0);
    assert!(near_heaps(gpu).contains("sampler heap 0x12345678abcd0000"));
    drop(sampler);
    assert!(!near_heaps(gpu).contains("heap 0x12345678abcd0000"));
}

#[test]
fn sampler_initialization_preserves_linear_clamp_after_the_last_title_slot() {
    use std::cell::Cell;
    for count in [0, 1, 127, 128, SAMPLERS - 1, SAMPLERS] {
        let slots = vec![Cell::new(None); SAMPLERS as usize];
        initialize_slots(
            true,
            count,
            SAMPLERS,
            |i, desc| slots[i as usize].set(Some(*desc)),
            |total| {
                assert_eq!(null_fill_block_size(total), count);
                for slot in &slots[..total as usize] {
                    slot.set(Some(point_sampler()));
                }
                Ok(())
            },
        )
        .unwrap();
        for (i, slot) in slots.iter().enumerate() {
            let desc = slot.get().unwrap();
            if i < count as usize {
                assert_eq!(desc.Filter, D3D12_FILTER_MIN_MAG_MIP_POINT);
            } else {
                assert_eq!(desc.Filter, D3D12_FILTER_MIN_MAG_MIP_LINEAR);
                assert_eq!((desc.MinLOD, desc.MaxLOD), (0.0, f32::MAX));
            }
            for mode in [desc.AddressU, desc.AddressV, desc.AddressW] {
                assert_eq!(mode, D3D12_TEXTURE_ADDRESS_MODE_CLAMP);
            }
            assert_eq!(desc.ComparisonFunc, D3D12_COMPARISON_FUNC_NEVER);
            assert_eq!(desc.MaxAnisotropy, 1);
        }
    }
}

#[test]
fn view_initialization_copies_the_last_partial_block_to_both_heaps() {
    let mut visible = Vec::new();
    let mut shadow = Vec::new();
    initialize_slots(
        false,
        1024,
        131_073,
        |_, _| panic!("sampler in view heap"),
        |total| {
            copy_null_blocks(
                total,
                null_fill_block_size(total),
                Some(&()),
                |i, n| visible.push((i, n)),
                |_, i, n| shadow.push((i, n)),
            );
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(visible, [(0, 65536), (65536, 65536), (131072, 1)]);
    assert_eq!(shadow, visible);
}

#[test]
fn null_fill_failure_rejects_both_heap_types() {
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    for sampler in [true, false] {
        let result = initialize_slots(
            sampler,
            2,
            4,
            |_, _| {},
            |total| {
                assert_eq!(total, if sampler { 2 } else { 4 });
                Err(E_OUTOFMEMORY.into())
            },
        );
        assert_eq!(result.unwrap_err().code(), E_OUTOFMEMORY);
    }
}

#[test]
fn view_heap_refuses_missing_cpu_copy_sources_but_samplers_need_none() {
    let result = ViewShadow::for_heap(false, 32, || Err(windows::Win32::Foundation::E_OUTOFMEMORY.into()));
    assert!(matches!(result, Err(e) if e.code() == windows::Win32::Foundation::E_OUTOFMEMORY));
    let sampler = ViewShadow::for_heap(true, 16, || panic!("sampler requested a view shadow"));
    assert!(matches!(sampler, Ok(None)));
}

#[test]
#[ignore = "requires an isolated D3D12 device and queued object uploads"]
fn heap_pass_retries_a_real_failed_upload_without_a_record_change() {
    use crate::shadow::{self, first_upload_tests::{refuse_once, with_object}};
    use std::sync::atomic::Ordering;

    crate::host::host().expect("D3D12 device");
    with_object(|bytes| {
        let heap = crate::descriptor::test_view_heap();
        let host = heap.host().unwrap();
        let mut record = [0u64; 4];
        let handle = record.as_mut_ptr() as u64;
        let view = View::Constant(bytes.as_ptr() as u64, 256);
        assert!(crate::descriptor::write_record(handle, view.clone()));
        let original = record;
        let slot = 2;
        for _ in 0..2 {
            refuse_once(|| host.mirror_for_heap_pass(slot, handle));
            assert_eq!(host.made.lock(slot).get(), 0);
            assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), 0);
            assert_eq!(host.buffer_changes(), [slot]);
            assert!(!shadow::owned_sends_waiting());
        }
        host.mirror_for_heap_pass(slot, handle);
        let key = host.made.lock(slot).get();
        assert_ne!(key, 0);
        assert_eq!(host.made_ready[slot as usize].load(Ordering::Acquire), key);
        assert!(host.buffer_changes().is_empty());
        let sends = shadow::owned_sends(0);
        assert_eq!(sends.len(), 1);
        let shown = host.kept[slot as usize].lock().unwrap().clone().unwrap();
        assert_eq!(*shown, sends[0].copy.buffer);
        host.mirror_for_heap_pass(slot, handle);
        assert!(!shadow::owned_sends_waiting());
        assert_eq!(record, original);
    });
}

#[test]
fn held_view_distinguishes_empty_descriptors_from_failed_creation() {
    for view in [View::Shader(0, None), View::Unordered(0, 0, None), View::Constant(0, 256), View::Constant(1, 0)] {
        assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::DescribedNull, 9));
    }
    let mut placed = [0; 16];
    placed[10] = 0x1000;
    for view in [View::Shader(1, None), View::Unordered(1, 0, None), View::Placed(false, [3; 14], placed)] {
        assert_eq!(HeldViewKind::resolve(&view, None, || 9), (HeldViewKind::Placeholder, 9));
        assert_eq!(HeldViewKind::resolve(&view, Some(10), || panic!("unexpected fallback")), (HeldViewKind::Made, 10));
    }
}

#[test]
fn unavailable_mirror_retries_the_same_record_once_per_pass_until_published() {
    use std::sync::atomic::{AtomicU64, Ordering};

    let keys = crate::renderopt::Made::new(2);
    let ready = AtomicU64::new(0);
    let changed = AtomicChangeSet::new(64);
    let key = 1u64 << 32 | 7;
    let index = 1;
    let publish = |result| {
        let mut made = keys.lock(index);
        ready.store(0, Ordering::Release); // make_from invalidates before writing.
        queue_buffer_change(&changed, index, Some(By::HeapPass));
        publish_mirror_key(&mut made, &ready, &changed, index, result);
        (made.get(), ready.load(Ordering::Acquire))
    };

    assert_eq!(publish(Ok(key)), (key, key));
    assert!(drain_buffer_changes(&changed).is_empty());
    // A forced remake of an already published record loses both keys.
    assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
    queue_buffer_change(&changed, index, Some(By::Write));
    assert_eq!(drain_buffer_changes(&changed), [index]);
    assert_eq!(publish(Err(UploadUnavailable)), (0, 0));
    assert_eq!(drain_buffer_changes(&changed), [index]);
    assert_eq!(publish(Ok(key)), (key, key));
    assert!(drain_buffer_changes(&changed).is_empty());
    // Ordinary deferral leaves no key and does not force another pass.
    assert_eq!(publish(Ok(0)), (0, 0));
    assert!(drain_buffer_changes(&changed).is_empty());
}

#[test]
fn a_slot_follows_another_copy_once_the_lists_from_before_have_run() {
    let mut following = Following::new();
    let waiting = |f: &Following| f.waits.keys().copied().collect::<Vec<_>>();
    let (slot, elsewhere) = ((1, 7), (2, 7));
    assert!(!following.due(slot, 40, 100, 2, (50, 50)));
    assert!(!following.due(slot, 40, 102, 2, (60, 60)));
    // Yet another copy: the wait for it begins when it is found.
    assert!(!following.due(slot, 41, 103, 2, (63, 63)));
    assert!(!following.due(elsewhere, 41, 104, 4, (66, 66)));
    // Three frames on the lists from before are sent; 72 is the last.
    assert!(!following.due(slot, 41, 106, 2, (72, 70)));
    assert!(!following.due(slot, 41, 107, 2, (75, 71)));
    // (With four buffers a list may be sent a frame later.)
    assert!(!following.due(elsewhere, 41, 107, 4, (75, 75)));
    assert!(following.due(slot, 41, 108, 2, (78, 72)));
    assert_eq!(waiting(&following), [elsewhere]);
    assert!(following.due(elsewhere, 41, 108, 4, (78, 78)));
    assert!(waiting(&following).is_empty());
    // A wait that ended another way counts for nothing later.
    assert!(!following.due(slot, 41, 200, 2, (300, 300)));
    assert!(!following.due(elsewhere, 41, 201 + FOLLOW_FORGET, 2, (330, 330)));
    assert_eq!(waiting(&following), [elsewhere]);
    assert!(!following.due(slot, 41, 202 + FOLLOW_FORGET, 2, (333, 333)));
}

#[test]
fn heap_pass_skips_only_its_own_live_buffer_notification() {
    let changed = AtomicChangeSet::new(64);
    queue_buffer_change(&changed, 1, Some(By::HeapPass));
    queue_buffer_change(&changed, 2, Some(By::Draw));
    queue_buffer_change(&changed, 3, Some(By::Write));
    queue_buffer_change(&changed, 4, Some(By::Drain));
    queue_buffer_change(&changed, 5, None); // Buffer removed.
    queue_buffer_change(&changed, 6, Some(By::HeapPass));
    assert_eq!(drain_buffer_changes(&changed), [2, 3, 4, 5]);
}

#[test]
fn heap_pass_preserves_concurrent_title_writes_after_taking_changes() {
    let changed = AtomicChangeSet::new(64);
    queue_buffer_change(&changed, 1, Some(By::Write));
    let taken = drain_buffer_changes(&changed);
    assert_eq!(taken, [1]);

    let written = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            queue_buffer_change(&changed, 1, Some(By::Write));
            written.wait();
            queue_buffer_change(&changed, 2, Some(By::Write));
            queue_buffer_change(&changed, 3, Some(By::Write));
        });
        written.wait(); // Slot 1 is queued again. Slot 2 can race the pass.
        for index in [1, 2, 4] {
            queue_buffer_change(&changed, index, Some(By::HeapPass));
        }
    });
    assert_eq!(drain_buffer_changes(&changed), [1, 2, 3]);
}

#[test]
fn stride_word_keeps_the_stride_and_the_flags() {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
    assert_eq!(stride_word(None, 0), 0);
    for bytes in [1, 4, 16, 2048] {
        for flags in [0, VIEW_INTEGER, VIEW_INTEGER | VIEW_SIGNED] {
            let word = stride_word(Some(bytes), flags);
            assert_eq!(word & VIEW_STRIDE_BITS, bytes);
            assert_eq!(word & !VIEW_STRIDE_BITS, flags);
        }
    }
}

#[test]
fn one_texture_description_checks_format_mips_and_slices() {
    let mut shape = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        MipLevels: 4,
        DepthOrArraySize: 3,
        ..Default::default()
    };
    let mut format = shape.Format;
    assert!(fits(&shape, Some(&mut format), false, &[]));
    let mut srv = [0; 10];
    srv[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
    srv[4..8].copy_from_slice(&[2, 2, 1, 2]);
    assert!(in_texture_desc(&shape, &srv, 4, false));
    srv[5] = 3;
    assert!(!in_texture_desc(&shape, &srv, 4, false));
    srv[5] = u32::MAX;
    assert!(in_texture_desc(&shape, &srv, 4, false));
    srv[7] = 3;
    assert!(!in_texture_desc(&shape, &srv, 4, false));

    let mut uav = [0; 10];
    uav[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
    uav[2..5].copy_from_slice(&[3, 2, 1]);
    assert!(in_texture_desc(&shape, &uav, 2, true));
    uav[2] = 4;
    assert!(!in_texture_desc(&shape, &uav, 2, true));
    shape.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    assert!(!fits(&shape, Some(&mut format), false, &[]));
}

#[test]
fn recycling_only_takes_resources_from_allocated_slots() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    let mut slots = DynamicSlots::new(66, 0);
    slots.next = 63;
    assert_eq!(slots.take(3), Some(63));
    assert_eq!(slots.clear_range_count(64, 65), 1);
    let kept: Vec<_> = (0..67).map(|i| Mutex::new(Some(i))).collect();
    let bits = [AtomicU64::new(1 << 63), AtomicU64::new(0b11)];
    assert_eq!(slots.take_kept(63, 66, 1, &bits, &kept), [64, 66]);
    assert_eq!(slots.clear_range_count(63, 66), 2);
    assert_eq!(bits[1].load(Relaxed), 1);
    assert_eq!(*kept[65].lock().unwrap(), Some(65));
    assert!(slots.take_kept(63, 66, 1, &bits, &kept).is_empty());
}

/// The allocator as it was before its summary, single pass and cache:
/// what each request must still give.
struct ModelSlots {
    taken: Vec<bool>,
    next: usize,
    free: usize,
}

impl ModelSlots {
    fn new(len: usize, fixed: usize) -> Self {
        let mut taken = vec![false; len];
        taken[..fixed].iter_mut().for_each(|t| *t = true);
        Self { taken, next: if fixed == len { 0 } else { fixed }, free: len - fixed }
    }

    fn run_in(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        (start..end.saturating_sub(n - 1).max(start)).find(|&p| p + n <= end && self.taken[p..p + n].iter().all(|t| !t))
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        let len = self.taken.len();
        if n == 0 || n > self.free {
            return None;
        }
        let first = self.run_in(self.next, len, n).or_else(|| self.run_in(0, (self.next + n - 1).min(len), n))?;
        self.taken[first..first + n].iter_mut().for_each(|t| *t = true);
        self.next = (first + n) % len;
        self.free -= n;
        Some(first)
    }

    fn take_batch(&mut self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let batch = batch_size(n, preferred, self.free as u32, self.taken.len() as u32);
        if batch > n
            && let Some(first) = self.take(batch as usize)
        {
            return Some((first as u32, batch));
        }
        self.take(n as usize).map(|first| (first as u32, n))
    }

    fn clear(&mut self, start: usize, end: usize) -> u32 {
        let mut given = 0;
        for t in &mut self.taken[start..end] {
            given += u32::from(*t);
            *t = false;
        }
        self.free += given as usize;
        given
    }
}

fn check_summary(slots: &DynamicSlots) {
    for (w, &word) in slots.words.iter().enumerate() {
        assert_eq!(slots.full[w / 64] >> (w % 64) & 1 == 1, word == u64::MAX, "summary of word {w}");
    }
    let valid: u32 = (0..slots.len as usize).map(|i| u32::from(slots.words[i / 64] >> (i % 64) & 1 == 0)).sum();
    assert_eq!(valid, slots.free);
}

#[test]
fn summarized_single_pass_allocator_matches_the_plain_search() {
    let mut seed = 0x51ED_2701_A5A5_0F0Fu64;
    let mut rand = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for (len, fixed, ops, most) in [(130u32, 2u32, 6000, 70u64), (4133, 3, 12_000, 200), (SINGLES, 2, 3000, 4096)] {
        let mut slots = DynamicSlots::new(len, fixed);
        let mut model = ModelSlots::new(len as usize, fixed as usize);
        let mut held: Vec<(usize, usize)> = Vec::new();
        for op in 0..ops {
            match rand(8) {
                0..=2 => {
                    let n = 1 + rand(most) as usize;
                    let got = slots.take(n);
                    assert_eq!(got, model.take(n), "take({n}) at op {op}");
                    if let Some(first) = got {
                        held.push((first, first + n));
                    }
                }
                3..=4 => {
                    let n = 1 + rand(most.min(64)) as u32;
                    let preferred = [n, 32, 64, 128][rand(4) as usize].max(n);
                    let got = slots.take_batch(n, preferred);
                    assert_eq!(got, model.take_batch(n, preferred), "take_batch({n}, {preferred}) at op {op}");
                    if let Some((first, n)) = got {
                        held.push((first as usize, first as usize + n as usize));
                    }
                }
                _ if !held.is_empty() => {
                    let (first, end) = held.swap_remove(rand(held.len() as u64) as usize);
                    // Sometimes only part of it, the rest later.
                    let cut = first + rand((end - first) as u64 + 1) as usize;
                    if cut > first && cut < end && rand(2) == 0 {
                        held.push((cut, end));
                        assert_eq!(slots.clear_range_count(first, cut), model.clear(first, cut));
                    } else {
                        assert_eq!(slots.clear_range_count(first, end), model.clear(first, end));
                    }
                }
                _ => {}
            }
            assert_eq!((slots.next as usize, slots.free as usize), (model.next, model.free), "op {op}");
            if op % 97 == 0 {
                check_summary(&slots);
            }
        }
        check_summary(&slots);
        // Every run the plain search finds, the single one does.
        for n in [1, 2, 7, 48, 64, 65, 300] {
            assert_eq!(slots.find_run_in(0, len as usize, n), model.run_in(0, len as usize, n), "run of {n}");
        }
    }
}

#[test]
fn freeing_a_slot_keeps_the_failed_run_unless_the_joined_run_reaches_it() {
    let mut slots = DynamicSlots::new(256, 0);
    assert_eq!(slots.take(256), Some(0));
    assert_eq!(slots.clear_range_count(0, 32), 32);
    assert_eq!(slots.clear_range_count(100, 132), 32);
    assert_eq!(slots.take(48), None);
    assert_eq!(slots.too_long, 48);
    // A lone slot far from either hole: no run of 48 can have come of it.
    assert_eq!(slots.clear_range_count(200, 201), 1);
    assert_eq!(slots.too_long, 48);
    // Joined to [0, 32): 40 is still short of 48.
    assert_eq!(slots.clear_range_count(32, 40), 8);
    assert_eq!(slots.too_long, 48);
    // A run of 40 is had without a search of the whole bitmap.
    assert_eq!(slots.take(40), Some(0));
    assert_eq!(slots.clear_range_count(0, 40), 40);
    assert_eq!(slots.too_long, 48);
    // Joined on both sides: [0, 40) + [40, 41) + [41, 48) reaches 48.
    assert_eq!(slots.clear_range_count(41, 48), 7);
    assert_eq!(slots.too_long, 48);
    assert_eq!(slots.clear_range_count(40, 41), 1);
    assert_eq!(slots.too_long, u32::MAX);
    assert_eq!(slots.take(48), Some(0));
    // A run that grows to the end of the slots, from the right.
    let mut slots = DynamicSlots::new(130, 0);
    assert_eq!(slots.take(130), Some(0));
    assert_eq!(slots.clear_range_count(100, 129), 29);
    assert_eq!(slots.take(30), None);
    assert_eq!(slots.clear_range_count(129, 130), 1);
    assert_eq!(slots.too_long, u32::MAX);
    assert_eq!(slots.take(30), Some(100));
}

#[test]
fn a_failed_batch_takes_the_smaller_run_in_the_same_pass() {
    let mut slots = DynamicSlots::new(130, 2);
    assert_eq!(slots.take(128), Some(2));
    // Runs of 16 at 10 and 20 at 90, `next` past both.
    assert_eq!(slots.clear_range_count(10, 26), 16);
    assert_eq!(slots.clear_range_count(90, 110), 20);
    slots.next = 120;
    // batch_size(16, 32, ...) wants 16 more than asked only with half free.
    assert_eq!(slots.take_batch(16, 64), Some((10, 16)));
    assert_eq!(slots.next, 26);
    assert_eq!(slots.take_batch(17, 64), Some((90, 17)));
    // Three left, at 107: too few for 4, which is no search.
    assert_eq!(slots.take_batch(4, 4), None);
    assert_eq!(slots.too_long, 32);
    assert_eq!(slots.take_batch(3, 64), Some((107, 3)));
    assert_eq!(slots.free, 0);
    check_summary(&slots);
}

#[test]
fn release_takes_kept_resources_without_the_allocator_locked_and_clears_after() {
    use std::sync::atomic::{AtomicU64, Ordering::Acquire};
    use std::time::{Duration, Instant};

    let next = Mutex::new(DynamicSlots::new(128, 0));
    assert_eq!(next.lock().unwrap().take(16), Some(0));
    let base = 1000;
    let kept: Vec<Mutex<Option<u32>>> = (0..1128).map(|_| Mutex::new(None)).collect();
    let bits = [AtomicU64::new(0), AtomicU64::new(0)];
    for slot in [3usize, 5] {
        *kept[base + slot].lock().unwrap() = Some(slot as u32);
        bits[0].fetch_or(1 << slot, std::sync::atomic::Ordering::Release);
    }
    // A free slot with a stale resource is not the release's.
    *kept[base + 40].lock().unwrap() = Some(40);
    bits[0].fetch_or(1 << 40, std::sync::atomic::Ordering::Release);
    std::thread::scope(|scope| {
        // The slot's own lock is held (a keep in progress elsewhere).
        let holding = kept[base + 5].lock().unwrap();
        // Slots 16..32 of the range are free: one is taken while the
        // release waits, and must stay its taker's.
        let release = scope.spawn(|| release_range(&next, 0, 32, base, &bits, &kept));
        let deadline = Instant::now() + Duration::from_secs(5);
        // The release took the slot's bit and waits on its lock...
        while bits[0].load(Acquire) & (1 << 5) != 0 {
            assert!(Instant::now() < deadline, "release never reached the slot");
            std::thread::yield_now();
        }
        // ...with the allocator free for every other taker, and the
        // slots still allocated, so none of them can be taken.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok(mut slots) = next.try_lock() {
                assert_eq!(slots.words[0] & 0xFFFF, 0xFFFF);
                assert_eq!(slots.take(1), Some(16));
                break;
            }
            assert!(Instant::now() < deadline, "release held the allocator while waiting for a slot");
            std::thread::yield_now();
        }
        assert!(!release.is_finished());
        drop(holding);
        let mut old = release.join().unwrap();
        old.sort_unstable();
        assert_eq!(old, [3, 5]);
    });
    let slots = next.lock().unwrap();
    // Only after the resources were out: the range is clear but slot 16.
    assert_eq!(slots.words[0], 1 << 16);
    assert_eq!(slots.free, 127);
    assert_eq!(*kept[base + 40].lock().unwrap(), Some(40));
    assert_eq!(bits[0].load(Acquire), 1 << 40);
    check_summary(&slots);
}

#[test]
fn only_typed_buffer_views_have_an_element_grid() {
    let view = |format: u32, stride: u32, flags: u32| {
        // Format, dimension 1 (a buffer), mapping, first element (two
        // words), elements, stride, flags.
        typed_element(&srv_desc(&[format, 1, 0, 0, 5, 0, 16, stride, flags, 0]))
    };
    let raw = D3D12_BUFFER_SRV_FLAG_RAW.0 as u32;
    for format in [DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32_UINT] {
        let bytes = crate::resource::element(format.0 as u32).unwrap().0;
        assert_eq!(view(format.0 as u32, 0, 0), bytes);
    }
    assert_eq!(view(DXGI_FORMAT_R32_TYPELESS.0 as u32, 0, raw), 0);
    assert_eq!(view(DXGI_FORMAT_UNKNOWN.0 as u32, 12, 0), 0);
}

#[test]
fn typed_buffer_views_require_device_format_support() {
    if host().is_none() {
        eprintln!("no host GPU; skipped");
        return;
    }
    for format in [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_D32_FLOAT] {
        assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, false));
        assert!(!buffer_view_ok(format, 0, 16, 0, false, 4096, true));
    }
    for format in [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT] {
        for uav in [false, true] {
            assert!(buffer_view_ok(format, 2, 16, 0, false, 4096, uav));
            assert!(!buffer_view_ok(format, 1020, 16, 0, false, 4096, uav));
        }
    }
    let format = DXGI_FORMAT_R32G32B32_FLOAT;
    let uav = format_support(format).contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
    assert!(buffer_view_ok(format, 0, 16, 0, false, 4096, false));
    assert_eq!(buffer_view_ok(format, 0, 16, 0, false, 4096, true), uav);
}

#[test]
fn promoted_bundles_pack_without_tails_and_shader_slots_stay_fixed() {
    for (size, clamp) in [(PORTABLE_VIEWS, 606_782), (UNCAPPED_VIEWS, 1_703_934)] {
        assert_eq!(title_end(size), clamp);
        assert_eq!(clamp + 1 + SINGLES + STAGED, size - 1);
    }
    // Keep the fixed views and a permanent memory run live throughout.
    // 48-slot bundles take exactly 48 slots, no 64-slot batch tails, so
    // the single slots fill completely before a bundle is refused.
    let mut slots = DynamicSlots::new(SINGLES, 2);
    assert_eq!(slots.take(1024), Some(2));
    let fit = (SINGLES - 1026) / 48;
    for i in 0..fit {
        assert_eq!(slots.take_batch(48, 64), Some((1026 + i * 48, 48)));
    }
    assert_eq!(slots.free, SINGLES - 1026 - fit * 48);
    assert!(slots.free < 48);
    assert_eq!(slots.take_batch(48, 64), None);
    assert_eq!(slots.clear_range_count(1026, 1026 + fit as usize * 48), fit * 48);
    assert_eq!(slots.take(slots.free as usize), Some(1026));
    assert_eq!(slots.take(1), None);
}

#[test]
fn default_split_keeps_the_long_standing_staged_region() {
    assert_eq!((SINGLES, STAGED), (131_072, 262_144));
    assert_eq!(SINGLES + STAGED, LIST_SLOTS);
}

#[test]
fn singles_peak_only_rises() {
    // Process-wide: other tests may raise it concurrently, never lower it.
    let (before, capacity) = singles_peak();
    assert_eq!(capacity, SINGLES);
    note_singles_peak(before.saturating_sub(1), SINGLES);
    assert!(singles_peak().0 >= before);
    note_singles_peak(SINGLES / 2 + 1, SINGLES);
    assert!(singles_peak().0 >= SINGLES / 2 + 1);
    assert!(SINGLES_PEAK_EIGHTH.load(std::sync::atomic::Ordering::Relaxed) >= 4);
}

#[test]
fn fragmented_bundle_retries_only_after_adjacent_slots_are_returned() {
    let mut slots = DynamicSlots::new(130, 2);
    assert_eq!(slots.take(128), Some(2));
    for _ in 0..100 {
        assert_eq!(slots.clear_range_count(2, 34), 32);
        assert_eq!(slots.clear_range_count(66, 98), 32);
        assert_eq!(slots.free, 64);
        assert_eq!(slots.take_batch(48, 64), None);
        assert_eq!(slots.too_long, 48);
        // Neither hole can span a still-live range. Return only the
        // neighboring allocation and reuse the newly joined run.
        assert_eq!(slots.clear_range_count(34, 50), 16);
        assert_eq!(slots.clear_range_count(34, 50), 0);
        assert_eq!(slots.take_batch(48, 64), Some((2, 48)));
        assert_eq!(slots.take(32), Some(66));
        assert_eq!(slots.free, 0);
        assert_eq!(slots.take(1), None);
    }
}

#[test]
fn speculative_batch_failure_still_takes_a_smaller_free_run() {
    let mut slots = DynamicSlots::new(128, 0);
    assert_eq!(slots.take(128), Some(0));
    for first in [0, 48, 96] {
        slots.clear_range_count(first, first + 32);
    }
    assert_eq!(slots.take_batch(16, 64), Some((0, 16)));
    assert_eq!(slots.too_long, 64);
    assert_eq!(slots.free, 80);
}

#[test]
fn dynamic_slots_single_and_runs_across_words() {
    let mut s = DynamicSlots::new(130, 2);
    // Fixed slots 0..2 are reserved; first allocation starts at 2.
    assert_eq!(s.take(1), Some(2));
    assert_eq!(s.take(62), Some(3)); // fills through bit 64 (word 0 + bit 0 of word 1)
    assert_eq!(s.take(65), Some(65)); // fills 65..130 exactly
    assert_eq!(s.take(1), None); // completely full (tail padding bits must not be allocated)

    // Release a non-contiguous middle run and check non-wrapping + wrap-around.
    assert_eq!(s.clear_range_count(60, 70), 10);
    assert_eq!(s.clear_range_count(60, 70), 0); // double release reports 0
    assert_eq!(s.take(11), None);
    assert_eq!(s.take(10), Some(60));
    assert_eq!(s.take(1), None);

    // Release tail [126, 130) and head [2, 6): a run of 5 must NOT wrap across 130->0.
    assert_eq!(s.clear_range_count(126, 130), 4);
    assert_eq!(s.clear_range_count(2, 6), 4);
    assert_eq!(s.take(5), None);
    assert_eq!(s.take(4), Some(126));
    assert_eq!(s.take(4), Some(2));
    assert_eq!(s.take(1), None);
}

#[test]
fn dynamic_slots_wrap_single() {
    let mut s = DynamicSlots::new(70, 1);
    for expected in 1..70 {
        assert_eq!(s.take(1), Some(expected));
    }
    assert_eq!(s.take(1), None);
    // Advance next to 0, free slot 35, allocate -> 35; free slot 10, allocate -> 10 (wrap in same/earlier word).
    assert_eq!(s.clear_range_count(35, 36), 1);
    assert_eq!(s.take(1), Some(35));
    assert_eq!(s.clear_range_count(10, 11), 1);
    assert_eq!(s.take(1), Some(10));
    // Free slot 3 within word 0 while next == 11 (same word, lower bit).
    assert_eq!(s.clear_range_count(3, 4), 1);
    assert_eq!(s.take(1), Some(3));
    assert_eq!(s.take(1), None);
}

#[test]
fn dynamic_slots_find_a_run_across_next() {
    let mut s = DynamicSlots::new(128, 0);
    assert_eq!(s.take(128), Some(0));
    // [60, 70) free, given back in two parts, the search starting at 64.
    assert_eq!(s.clear_range_count(60, 64), 4);
    assert_eq!(s.clear_range_count(64, 70), 6);
    s.next = 64;
    assert_eq!(s.take(11), None);
    assert_eq!(s.take(10), Some(60));
    assert_eq!(s.next, 70);
    assert_eq!(s.take(1), None);
}

#[test]
fn dense_changes_cross_summary_words_and_stop_at_the_partial_tail() {
    let changed = AtomicChangeSet::new(4271);
    let expected = (4028..4271).filter(|&i| i != 4227).collect::<Vec<_>>();
    for &i in expected.iter().rev() {
        changed.insert(i);
        changed.insert(i);
    }
    assert_eq!(changed.drain(), expected);
    assert!(changed.drain().is_empty());
}

#[test]
fn drain_buffer_changes_drains_and_clears_summary_bits() {
    let changed = AtomicChangeSet::new(10_000);
    for i in [0u32, 31, 63, 64, 4095, 4096, 9999] {
        changed.insert(i);
        assert!(changed.contains(i));
    }
    assert!(!changed.contains(1));
    assert!(!changed.contains(10_000));
    let drained = drain_buffer_changes(&changed);
    assert_eq!(drained, [0, 31, 63, 64, 4095, 4096, 9999]);
    assert!(!changed.contains(4096));
    assert!(changed.is_empty());
    assert!(drain_buffer_changes(&changed).is_empty());
}

#[test]
fn mirror_tracks_rewrites_and_reuse_without_losing_adjacent_slots() {
    let buffers = AtomicSlotSet::new(64);
    let changed = AtomicChangeSet::new(64);
    let mirror = crate::renderopt::Mirror::allocate(0, 64);
    let write = |slot, buffer, by| {
        update_buffer_membership(&buffers, &changed, Some(&mirror), slot, buffer, by);
    };
    write(7, true, Some(By::Write));
    write(8, true, Some(By::Write));
    assert_eq!(drain_buffer_changes(&changed), [7, 8]);
    write(7, true, Some(By::HeapPass));
    assert!(changed.is_empty());
    write(7, true, Some(By::Write));
    assert_eq!(drain_buffer_changes(&changed), [7]);
    write(7, false, None);
    assert!(!mirror.is_buffer(7) && mirror.is_buffer(8));
    assert_eq!(drain_buffer_changes(&changed), [7]);
    write(7, false, None);
    assert!(changed.is_empty());
    write(7, true, Some(By::Write));
    assert!(mirror.is_buffer(7) && mirror.is_buffer(8));
    assert_eq!(buffers.collect_all(), [7, 8]);
    assert_eq!(drain_buffer_changes(&changed), [7]);
}

#[test]
fn update_buffer_membership_tracks_transitions_and_heap_pass_without_nesting() {
    let buffers = AtomicSlotSet::new(64);
    let changed = AtomicChangeSet::new(64);
    // Non-buffer write on empty slot: no change queued.
    update_buffer_membership(&buffers, &changed, None, 7, false, Some(By::Write));
    assert!(buffers.is_empty());
    assert!(changed.is_empty());

    // Buffer write inserts and queues.
    update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::Write));
    assert!(buffers.contains(7));
    assert_eq!(drain_buffer_changes(&changed), [7]);

    // HeapPass live buffer refresh keeps membership without re-queueing.
    update_buffer_membership(&buffers, &changed, None, 7, true, Some(By::HeapPass));
    assert!(buffers.contains(7));
    assert!(changed.is_empty());

    // Removal removes from buffers and queues change even when `by` is None.
    update_buffer_membership(&buffers, &changed, None, 7, false, None);
    assert!(!buffers.contains(7));
    assert_eq!(drain_buffer_changes(&changed), [7]);

    // Second removal is a no-op.
    update_buffer_membership(&buffers, &changed, None, 7, false, None);
    assert!(changed.is_empty());
}

#[test]
fn lock_free_buffer_and_changed_bitsets_are_lossless_under_multithreaded_updates() {
    use std::sync::atomic::{AtomicBool, Ordering};

    const SLOTS: u32 = 10_000;
    const THREADS: u32 = 8;
    const PER_THREAD: u32 = 1_024;
    let buffers = AtomicSlotSet::new(SLOTS);
    let changed = AtomicChangeSet::new(SLOTS);
    let writers_done = AtomicBool::new(false);

    let start = std::sync::Barrier::new(THREADS as usize);
    let mut drained_total = vec![false; SLOTS as usize];
    std::thread::scope(|scope| {
        let drain_handle = scope.spawn(|| {
            let mut seen = vec![false; SLOTS as usize];
            while !writers_done.load(Ordering::Acquire) {
                for idx in drain_buffer_changes(&changed) {
                    seen[idx as usize] = true;
                }
                std::thread::yield_now();
            }
            // Final drain after all writers complete must observe every remaining slot.
            for idx in drain_buffer_changes(&changed) {
                seen[idx as usize] = true;
            }
            seen
        });

        let mut handles = Vec::new();
        for tid in 0..THREADS {
            let buffers = &buffers;
            let changed = &changed;
            let start = &start;
            handles.push(scope.spawn(move || {
                start.wait();
                for k in 0..PER_THREAD {
                    // Interleave threads within the same 64-bit words AND across
                    // multiple 4096-slot summary words to maximize word-level contention.
                    let slot = (k * THREADS + tid) % SLOTS;
                    update_buffer_membership(buffers, changed, None, slot, true, Some(By::Write));
                    if k % 4 == 0 {
                        update_buffer_membership(buffers, changed, None, slot, false, None);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        writers_done.store(true, Ordering::Release);
        drained_total = drain_handle.join().unwrap();
    });

    let mut expected_live = Vec::new();
    for tid in 0..THREADS {
        for k in 0..PER_THREAD {
            let slot = (k * THREADS + tid) % SLOTS;
            assert!(drained_total[slot as usize], "lost change notification for slot {slot}");
            if k % 4 != 0 {
                expected_live.push(slot);
            }
        }
    }
    expected_live.sort_unstable();
    expected_live.dedup();
    assert_eq!(buffers.collect_all(), expected_live);
    assert_eq!(buffers.count(), expected_live.len());
    assert_eq!(buffers.collect_from(4096, 16), expected_live.iter().copied().filter(|&s| s >= 4096).take(16).collect::<Vec<_>>());
    assert!(changed.is_empty());
    assert!(drain_buffer_changes(&changed).is_empty());
}
