use super::*;

#[test]
fn active_size_preserves_half_res_supports_full_res_and_suppresses_ambiguous_missing_cbv() {
    // GI-High / console half-res: full-size source texture with half-res active guide in CBV.
    assert_eq!(
        resolve_active_size([1920, 1080], Some([960.0, 540.0]), Some([1920, 1080])),
        Some([960, 540])
    );
    // GI-Ultra full-res: full-size source texture with full-res active guide in CBV.
    assert_eq!(
        resolve_active_size([1920, 1080], Some([1920.0, 1080.0]), Some([1920, 1080])),
        Some([1920, 1080])
    );
    assert_eq!(
        resolve_active_size([2688, 1560], Some([2688.0, 1560.0]), Some([2688, 1560])),
        Some([2688, 1560])
    );
    assert_eq!(
        resolve_active_size([3840, 2160], Some([3840.0, 2160.0]), Some([3840, 2160])),
        Some([3840, 2160])
    );
    // Unambiguous half-res source texture without CBV still resolves to source_size.
    assert_eq!(
        resolve_active_size([960, 540], None, Some([1920, 1080])),
        Some([960, 540])
    );
    // Ambiguous full-size source with missing/invalid CBV is suppressed (None) rather than
    // silently cropping a full-res GI-Ultra guide to the top-left quarter.
    assert_eq!(resolve_active_size([1920, 1080], None, Some([1920, 1080])), None);
    assert_eq!(resolve_active_size([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080])), None);
    assert_eq!(resolve_active_size([1920, 1080], Some([4096.0, 2160.0]), Some([1920, 1080])), None);
    assert_eq!(resolve_active_size([0, 1080], Some([960.0, 540.0]), None), None);
    assert_eq!(resolve_active_size([1, 1], Some([1.0, 1.0]), None), Some([1, 1]));
}

#[test]
fn resolve_active_size_for_tier_falls_back_to_half_or_full_when_cbv_missing() {
    // CBV unavailable on full-res source: GI-High (full_res=false) -> top-left quarter.
    assert_eq!(
        resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), false),
        Some([1280, 720])
    );
    assert_eq!(
        resolve_active_size_for_tier([2224, 1248], None, Some([2224, 1248]), false),
        Some([1112, 624])
    );
    // Odd dimensions round up via div_ceil(2).
    assert_eq!(
        resolve_active_size_for_tier([1921, 1081], None, Some([1921, 1081]), false),
        Some([961, 541])
    );
    // CBV unavailable on full-res source: GI-Ultra (full_res=true) -> full source_size.
    assert_eq!(
        resolve_active_size_for_tier([2560, 1440], None, Some([2560, 1440]), true),
        Some([2560, 1440])
    );
    assert_eq!(
        resolve_active_size_for_tier([3840, 2160], None, Some([3840, 2160]), true),
        Some([3840, 2160])
    );
    // Already half-res source texture is never halved twice even when full_res=false.
    assert_eq!(
        resolve_active_size_for_tier([960, 540], None, Some([1920, 1080]), false),
        Some([960, 540])
    );
    // Valid CBV still takes precedence over full_res_refl.
    assert_eq!(
        resolve_active_size_for_tier([1920, 1080], Some([960.0, 540.0]), Some([1920, 1080]), true),
        Some([960, 540])
    );
    // Corrupt / out-of-range CBV stays suppressed (None) instead of guessing.
    assert_eq!(
        resolve_active_size_for_tier([1920, 1080], Some([f32::NAN, 1080.0]), Some([1920, 1080]), false),
        None
    );
    assert_eq!(
        resolve_active_size_for_tier([1920, 1080], Some([4096.0, 2160.0]), Some([1920, 1080]), true),
        None
    );
    assert_eq!(resolve_active_size_for_tier([0, 1080], None, Some([1920, 1080]), false), None);

    // set_full_res_reflections toggles atomic state cleanly and resets to default false.
    set_full_res_reflections(true);
    assert!(FULL_RES_REFL.load(Relaxed));
    set_full_res_reflections(false);
    assert!(!FULL_RES_REFL.load(Relaxed));
}

#[test]
fn copy_box_covers_all_four_quadrants_at_full_res_and_top_left_at_half_res() {
    let half = copy_box([960, 540]);
    assert_eq!((half.left, half.top, half.right, half.bottom, half.front, half.back), (0, 0, 960, 540, 0, 1));
    let full = copy_box([1920, 1080]);
    assert_eq!((full.left, full.top, full.right, full.bottom, full.front, full.back), (0, 0, 1920, 1080, 0, 1));
    for (qx, qy) in [(480u32, 270u32), (1440, 270), (480, 810), (1440, 810)] {
        assert!(qx >= full.left && qx < full.right);
        assert!(qy >= full.top && qy < full.bottom);
    }
    // Compute-queue legal rest state (no PIXEL_SHADER_RESOURCE bit).
    assert_eq!(REST.0 & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0, 0);
    assert_ne!(REST.0 & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0, 0);
}

#[test]
fn ring_state_resets_on_transitions_invalidates_on_alloc_fail_and_enforces_frame_and_seq_order() {
    let mut state: RingState<([u32; 2], usize)> = RingState::new();
    let make_ring = |sz: [u32; 2]| Some((0..RING).map(|i| (sz, i)).collect::<Vec<_>>());

    // Frame 10 at half-res (GI-High).
    let a1 = state.acquire([960, 540], 10, make_ring).unwrap();
    assert_eq!(a1.texture, ([960, 540], 0));
    assert!(a1.retired.is_empty());
    assert!(state.newest_for_frame(10).is_none());
    assert!(state.publish(a1.generation, a1.seq, a1.index, 10));
    assert_eq!(state.newest_for_frame(10).map(|(t, sz, _)| (t, sz)), Some((([960, 540], 0), [960, 540])));
    // Frame 11 without resolve must not reuse frame 10's snapshot.
    assert!(state.newest_for_frame(11).is_none());

    // Out-of-order publish within same generation: newer seq wins, older seq is rejected.
    let a1b = state.acquire([960, 540], 11, |_| panic!("must not reallocate")).unwrap();
    let a1c = state.acquire([960, 540], 11, |_| panic!("must not reallocate")).unwrap();
    assert_eq!((a1b.generation, a1c.generation), (a1.generation, a1.generation));
    assert!(a1b.retired.is_empty() && a1c.retired.is_empty());
    assert!(state.publish(a1c.generation, a1c.seq, a1c.index, 11));
    assert!(!state.publish(a1b.generation, a1b.seq, a1b.index, 11), "older acquisition must not overwrite newer snapshot");
    assert_eq!(state.newest_for_frame(11).map(|(t, sz, _)| (t, sz)), Some((([960, 540], 2), [960, 540])));

    // P0-1: Failed allocation on transition to 1920x1080 MUST invalidate the obsolete 960x540 snapshot!
    assert!(state.acquire([1920, 1080], 11, |_| None).is_none());
    assert!(state.newest_for_frame(11).is_none(), "failed resize alloc must not leave obsolete snapshot live");
    assert!(!state.publish(a1.generation, a1c.seq + 1, a1.index, 11), "pre-invalidation generation must be rejected");

    // Subsequent successful transition to full-res GI-Ultra (1920x1080) sets the old ring aside.
    let a2 = state.acquire([1920, 1080], 12, make_ring).unwrap();
    assert!(a2.generation > a1.generation);
    assert_eq!(a2.texture, ([1920, 1080], 0));
    assert!(a2.retired.is_empty());
    assert!(state.publish(a2.generation, a2.seq, a2.index, 12));
    assert_eq!(state.newest_for_frame(12).map(|(t, sz, _)| (t, sz)), Some((([1920, 1080], 0), [1920, 1080])));

    // Dynamic resize to 2688x1560 and back to 960x540: each lets the ring set aside before go.
    let a3 = state.acquire([2688, 1560], 13, make_ring).unwrap();
    assert!(a3.generation > a2.generation);
    assert_eq!(a3.retired, (0..RING).map(|i| ([960, 540], i)).collect::<Vec<_>>());
    assert!(state.newest_for_frame(12).is_none());
    assert!(state.publish(a3.generation, a3.seq, a3.index, 13));
    assert_eq!(state.newest_for_frame(13).map(|(t, sz, _)| (t, sz)), Some((([2688, 1560], 0), [2688, 1560])));

    let a4 = state.acquire([960, 540], 14, make_ring).unwrap();
    assert!(a4.generation > a3.generation);
    assert_eq!(a4.retired, (0..RING).map(|i| ([1920, 1080], i)).collect::<Vec<_>>());
    assert!(state.publish(a4.generation, a4.seq, a4.index, 14));
    assert_eq!(state.newest_for_frame(14).map(|(t, sz, _)| (t, sz)), Some((([960, 540], 0), [960, 540])));

    // Older frame (13) arriving after frame 14 cannot acquire, publish, or invalidate frame 14!
    assert!(state.acquire([960, 540], 13, make_ring).is_none());
    assert!(!state.publish(a4.generation, a4.seq + 1, a4.index, 13));
    state.invalidate_for_frame(13);
    assert_eq!(state.newest_for_frame(14).map(|(t, sz, _)| (t, sz)), Some((([960, 540], 0), [960, 540])));
}

#[test]
fn ring_resize_retires_old_textures_for_command_list_hold_and_never_drops_early() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone)]
    struct TrackedTex {
        size: [u32; 2],
        slot: usize,
        _guard: Arc<DropGuard>,
    }
    struct DropGuard(Arc<AtomicUsize>);
    impl Drop for DropGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let dropped_960 = Arc::new(AtomicUsize::new(0));
    let dropped_2688 = Arc::new(AtomicUsize::new(0));
    let make = |counter: &Arc<AtomicUsize>| {
        let counter = Arc::clone(counter);
        move |size: [u32; 2]| {
            Some(
                (0..RING)
                    .map(|slot| TrackedTex {
                        size,
                        slot,
                        _guard: Arc::new(DropGuard(Arc::clone(&counter))),
                    })
                    .collect(),
            )
        }
    };

    let mut state: RingState<TrackedTex> = RingState::new();
    let a0 = state.acquire([960, 540], 1, make(&dropped_960)).unwrap();
    assert!(a0.retired.is_empty());
    assert_eq!(dropped_960.load(Ordering::SeqCst), 0);

    // Same-size acquire and failed resize must NOT drop or retire any 960x540 slot.
    let a1 = state.acquire([960, 540], 2, |_| panic!("unexpected realloc")).unwrap();
    assert!(a1.retired.is_empty());
    drop((a0, a1));
    assert!(state.acquire([2688, 1560], 3, |_| None).is_none());
    assert_eq!(dropped_960.load(Ordering::SeqCst), 0, "failed resize must not drop old ring early");

    // Successful transition 960x540 -> 2688x1560 sets the old ring aside.
    let a2 = state.acquire([2688, 1560], 4, make(&dropped_2688)).unwrap();
    assert!(a2.retired.is_empty());
    drop(a2.texture);
    assert_eq!(dropped_960.load(Ordering::SeqCst), 0, "the ring set aside stays");

    // Transition 2688x1560 -> 3840x2160 hands all 4 of the first ring's textures out in `retired`.
    let dropped_3840 = Arc::new(AtomicUsize::new(0));
    let a3 = state.acquire([3840, 2160], 5, make(&dropped_3840)).unwrap();
    assert_eq!(a3.retired.len(), RING);
    assert!(a3.retired.iter().enumerate().all(|(i, t)| t.size == [960, 540] && t.slot == i));
    // Simulating `list.keep(old)`: while the command list holds `retired`, zero old textures drop.
    let flight_hold_960 = a3.retired;
    drop(a3.texture);
    assert_eq!(dropped_960.load(Ordering::SeqCst), 0, "old ring must stay alive while flight holds it");

    // Unused for long, the second ring is handed out the same way, by an acquisition that has a list.
    let a4 = state.acquire([3840, 2160], 5 + KEPT_FRAMES, |_| panic!("unexpected realloc")).unwrap();
    assert!(a4.retired.is_empty());
    let a5 = state.acquire([3840, 2160], 6 + KEPT_FRAMES, |_| panic!("unexpected realloc")).unwrap();
    assert_eq!(a5.retired.len(), RING);
    let flight_hold_2688 = a5.retired;
    assert_eq!(dropped_2688.load(Ordering::SeqCst), 0);

    // Once each flight completes and resets its command list, all 4 retired textures release cleanly.
    drop(flight_hold_960);
    assert_eq!(dropped_960.load(Ordering::SeqCst), RING);
    assert_eq!(dropped_2688.load(Ordering::SeqCst), 0);
    drop(flight_hold_2688);
    assert_eq!(dropped_2688.load(Ordering::SeqCst), RING);
    assert_eq!(dropped_3840.load(Ordering::SeqCst), 0);
}

#[test]
fn checked_descriptor_handle_enforces_bound_heap_and_record_extent() {
    let heap_start = 0x1_0000_0000u64;
    // 256 descriptors * 32 B = 8192 B (covers VIEW +64 B and REFL_CBV +4128 B).
    let heap_end = heap_start + 256 * VIEW_DESCRIPTOR_BYTES;

    // Valid VIEW (+64 B) and REFL_CBV (+4128 B) inside bound heap.
    assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, heap_end), Some(heap_start + 64));
    assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, heap_end), Some(heap_start + 4128));

    // Exact last descriptor slot (`heap_end - 32`): valid.
    let last_base_view = heap_end - VIEW_DESCRIPTOR_BYTES - VIEW.1 * 4;
    assert_eq!(
        checked_descriptor_handle(last_base_view, VIEW.1, heap_start, heap_end),
        Some(heap_end - VIEW_DESCRIPTOR_BYTES),
    );
    let last_base_cbv = heap_end - VIEW_DESCRIPTOR_BYTES - REFL_CBV.1 * 4;
    assert_eq!(
        checked_descriptor_handle(last_base_cbv, REFL_CBV.1, heap_start, heap_end),
        Some(heap_end - VIEW_DESCRIPTOR_BYTES),
    );

    // Partial record overrun (`record_end > heap_end`) MUST be rejected before read_record::<3>.
    assert_eq!(checked_descriptor_handle(last_base_view + 1, VIEW.1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(last_base_view + 20, VIEW.1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(last_base_cbv + 1, REFL_CBV.1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_end - 32, VIEW.1, heap_start, heap_end), None);

    // Small heap (e.g. 64 descriptors = 2048 B): VIEW (+64) fits, REFL_CBV (+4128) rejected cleanly.
    let small_end = heap_start + 64 * VIEW_DESCRIPTOR_BYTES;
    assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, small_end), Some(heap_start + 64));
    assert_eq!(checked_descriptor_handle(heap_start, REFL_CBV.1, heap_start, small_end), None);

    // Out-of-heap bases, null/degenerate heap, and u64 arithmetic overflow all return None.
    assert_eq!(checked_descriptor_handle(heap_start - 32, VIEW.1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_end, 0, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, 0, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_start, VIEW.1, heap_start, heap_start), None);
    assert_eq!(checked_descriptor_handle(u64::MAX - 16, VIEW.1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_start, u64::MAX, heap_start, heap_end), None);
}

#[test]
fn ring_never_overwrites_busy_slots_and_suppresses_guide_when_all_four_in_flight() {
    let mut state: RingState<usize> = RingState::new();
    let make = |_sz: [u32; 2]| Some((0..RING).collect::<Vec<_>>());

    // Hold all 4 producer leases in flight across 4 acquisitions.
    let mut in_flight = Vec::new();
    for f in 1..=RING as u64 {
        let acq = state.acquire([2688, 1560], f, make).expect("free slot");
        assert_eq!(acq.index, (f - 1) as usize);
        assert!(state.publish(acq.generation, acq.seq, acq.index, f));
        in_flight.push(acq);
    }
    // Consumer (`rrdecode`) reads frame 4 during frame 4 and holds slot 3's lease.
    let (_, _, decode_lease_3) = state.newest_for_frame(4).expect("frame 4 published");

    // 5th acquisition while all 4 slots are still held MUST suppress (return None) and invalidate frame 5!
    assert!(state.acquire([2688, 1560], 5, make).is_none());
    assert!(state.newest_for_frame(5).is_none());

    // Releasing producer 3 alone must NOT free slot 3 while `decode_lease_3` is still active!
    let prod_3 = in_flight.remove(3);
    drop(prod_3);
    // Slot 3 is still held by `decode_lease_3`; slots 0..2 still held by producers -> STILL busy!
    assert!(state.acquire([2688, 1560], 5, make).is_none());

    // Once the consumer command list resets (`drop(decode_lease_3)`), slot 3 becomes eligible for reuse!
    drop(decode_lease_3);
    let acq5 = state.acquire([2688, 1560], 5, make).expect("slot 3 now free");
    assert_eq!(acq5.index, 3);
    assert!(state.publish(acq5.generation, acq5.seq, acq5.index, 5));
    assert_eq!(state.newest_for_frame(5).map(|(t, sz, _)| (t, sz)), Some((3, [2688, 1560])));
}

#[test]
fn checked_descriptor_handle_rejects_misaligned_and_reaches_both_overflow_branches() {
    let heap_start = 0x1_0000_0000u64;
    let heap_end = heap_start + 256 * VIEW_DESCRIPTOR_BYTES;

    // Interior / misaligned base (`heap_start + 4`, `+16`, `+28`) MUST be rejected (P1-1).
    for skew in [1u64, 4, 8, 16, 28, 31] {
        assert_eq!(checked_descriptor_handle(heap_start + skew, VIEW.1, heap_start, heap_end), None);
        assert_eq!(checked_descriptor_handle(heap_start + skew, REFL_CBV.1, heap_start, heap_end), None);
    }
    // Misaligned dword offset (not a multiple of 8 dwords = 32 bytes) MUST be rejected.
    assert_eq!(checked_descriptor_handle(heap_start, 1, heap_start, heap_end), None);
    assert_eq!(checked_descriptor_handle(heap_start, 7, heap_start, heap_end), None);

    // Explicitly reach both `checked_add` overflow branches with a valid in-heap aligned base (P3-3).
    let hi_start = u64::MAX - 255; // aligned span: 7 * 32 = 224 bytes fits; base near u64::MAX
    let hi_end = u64::MAX;
    let aligned_near_max = hi_start + 7 * VIEW_DESCRIPTOR_BYTES; // u64::MAX - 31 (in [hi_start, hi_end))
    assert!(aligned_near_max >= hi_start && aligned_near_max < hi_end);
    // 1) `base.checked_add(offset)` overflow (`aligned_near_max + 64` overflows u64).
    assert_eq!(checked_descriptor_handle(aligned_near_max, VIEW.1, hi_start, hi_end), None);
    // 2) `handle.checked_add(VIEW_DESCRIPTOR_BYTES)` overflow (`aligned_near_max + 0 + 32` overflows u64).
    assert_eq!(checked_descriptor_handle(aligned_near_max, 0, hi_start, hi_end), None);
}

#[test]
fn reclaiming_published_slot_clears_newest_and_delayed_resize_cannot_undo_invalidation() {
    let mut state: RingState<usize> = RingState::new();
    let make = |_sz: [u32; 2]| Some((0..RING).collect::<Vec<_>>());

    // Publish slot 0 on frame 10, then drop its producer lease (no decode yet) and hold slots 1..3.
    let a0 = state.acquire([960, 540], 10, make).unwrap();
    assert_eq!(a0.index, 0);
    assert!(state.publish(a0.generation, a0.seq, a0.index, 10));
    assert!(state.newest_for_frame(10).is_some());
    drop(a0); // producer 0 finished/reset, slot 0 is now free while ring.newest still points at 0

    let a1 = state.acquire([960, 540], 10, make).unwrap();
    let a2 = state.acquire([960, 540], 10, make).unwrap();
    let a3 = state.acquire([960, 540], 10, make).unwrap();
    assert_eq!((a1.index, a2.index, a3.index), (1, 2, 3));
    // Still published as slot 0 until slot 0 itself is reclaimed.
    assert_eq!(state.newest_for_frame(10).map(|(t, _, _)| t), Some(0));

    // Same-frame capture reclaims slot 0: MUST clear `ring.newest` immediately under RINGS lock
    // so `rrdecode` cannot lease slot 0 while the new producer overwrites it!
    let a0_reclaimed = state.acquire([960, 540], 10, make).unwrap();
    assert_eq!(a0_reclaimed.index, 0);
    assert!(state.newest_for_frame(10).is_none(), "reclaiming published slot must clear newest");
    // Even after `newest` was cleared on reclaim, a stalled older producer (`a1`? No, `a0`'s seq was
    // already published < `a1.seq`; test a genuinely older stalled producer `a_old` vs newer `a_new`!):
    drop((a1, a2, a3, a0_reclaimed));

    // New P2 regression test: producer `stalled` acquires first (lower seq), producer `newer` acquires
    // second, publishes, and drops; producer `reclaimer` reclaims `newer`'s slot (clearing `newest`);
    // `stalled` MUST still be rejected by `last_published` high-water mark!
    let mut s2: RingState<usize> = RingState::new();
    let stalled = s2.acquire([960, 540], 20, make).unwrap(); // slot 0, seq=1
    let newer = s2.acquire([960, 540], 20, make).unwrap();   // slot 1, seq=2
    let hold2 = s2.acquire([960, 540], 20, make).unwrap();   // slot 2, seq=3
    let hold3 = s2.acquire([960, 540], 20, make).unwrap();   // slot 3, seq=4
    assert!(s2.publish(newer.generation, newer.seq, newer.index, 20));
    drop(newer); // slot 1 is now free while slots 0, 2, 3 remain held
    let reclaimer = s2.acquire([960, 540], 20, make).unwrap();
    assert_eq!(reclaimer.index, 1);
    assert!(s2.newest_for_frame(20).is_none());
    assert!(
        !s2.publish(stalled.generation, stalled.seq, stalled.index, 20),
        "stalled older producer must NOT publish after newer slot was reclaimed"
    );
    assert!(s2.newest_for_frame(20).is_none());
    drop((stalled, hold2, hold3, reclaimer));

    // Delayed out-of-lock resize attempt vs same-frame invalidation (P2-new):
    let AcquireStep::NeedAlloc { generation: gen_a } = state.try_acquire_existing([2688, 1560], 0, 11) else {
        panic!("expected NeedAlloc for resize");
    };
    // Another resolve invalidates frame 11 while thread A is allocating outside the lock.
    state.invalidate_for_frame(11);
    let (acq_a, unused_a) = state.install_and_acquire([2688, 1560], 0, 11, gen_a, vec![10, 11, 12, 13]);
    assert!(acq_a.is_none(), "stale resize attempt must be rejected after same-frame invalidation");
    assert_eq!(unused_a, vec![10, 11, 12, 13], "rejected candidate must be returned to drop outside lock");
    assert!(state.newest_for_frame(11).is_none());
}

#[test]
fn a_format_change_at_the_same_size_makes_the_ring_again() {
    let mut state: RingState<usize> = RingState::new();
    let make = |_sz: [u32; 2]| Some((0..RING).collect::<Vec<_>>());
    let a = state.acquire([960, 540], 1, make).unwrap();
    assert!(state.publish(a.generation, a.seq, a.index, 1));
    drop(a);
    // Same size, another format (R16F after RGBA16F): a new ring, the old one set aside.
    let AcquireStep::NeedAlloc { generation } = state.try_acquire_existing([960, 540], 54, 2) else {
        panic!("a format change must reallocate");
    };
    let (b, unused) = state.install_and_acquire([960, 540], 54, 2, generation, vec![7, 8, 9, 10]);
    assert!(unused.is_empty());
    let b = b.unwrap();
    assert!(b.retired.is_empty());
    assert!(state.publish(b.generation, b.seq, b.index, 2));
    assert_eq!(state.newest_for_frame(2).map(|(t, sz, _)| (t, sz)), Some((7, [960, 540])));
    // The same format again needs no allocation.
    assert!(matches!(state.try_acquire_existing([960, 540], 54, 3), AcquireStep::Ready(_)));
}

#[test]
fn two_sources_in_turn_each_keep_their_ring() {
    let mut state: RingState<usize> = RingState::new();
    let sizes = [([2960, 1664], 100), ([1480, 832], 200)];
    let mut late = None;
    for frame in 1..=40u64 {
        let (size, first) = sizes[(frame % 2) as usize];
        let acq = state
            .acquire(size, frame, |_| {
                assert!(frame <= 2, "a ring made again at frame {frame}");
                Some((first..first + RING).collect())
            })
            .unwrap();
        assert!((first..first + RING).contains(&acq.texture) && acq.retired.is_empty());
        // One recorded before the change over cannot publish after it.
        if let Some((generation, seq, index)) = late.replace((acq.generation, acq.seq, acq.index)) {
            assert!(!state.publish(generation, seq, index, frame));
        }
        assert!(state.newest_for_frame(frame).is_none());
        assert!(state.publish(acq.generation, acq.seq, acq.index, frame));
        assert_eq!(state.newest_for_frame(frame).map(|(t, sz, _)| (t, sz)), Some((acq.texture, size)));
    }
    assert_eq!(state.swaps, 38);
    // A slot still in flight when its ring is set aside is not handed out when it comes back.
    let held = state.acquire(sizes[1].0, 41, |_| panic!("made again")).unwrap();
    state.acquire(sizes[0].0, 42, |_| panic!("made again")).unwrap();
    let others: Vec<_> = (0..RING - 1).map(|_| state.acquire(sizes[1].0, 43, |_| panic!("made again")).unwrap()).collect();
    assert!(others.iter().all(|a| a.texture != held.texture));
    assert!(state.acquire(sizes[1].0, 43, |_| panic!("made again")).is_none());
}

#[test]
fn the_one_snapshot_serves_an_evaluation_recorded_before_or_after_its_resolve() {
    let mut one = One { texture: 7usize, size: [1280, 720], format: 10, frame: None };
    assert!(one.fresh(10).is_none(), "no resolve yet");
    // A list of frame `f` counts `f`, or `f - 1` while the frame before is not presented.
    let counts = |f: u64| [f - 1, f];
    for evaluation in counts(100) {
        // Its own frame's resolve recorded first, or only the frame before's so far, or the next one's already.
        for resolve in counts(100).into_iter().chain(counts(99)).chain(counts(101)) {
            one.frame = Some(resolve);
            assert_eq!(one.fresh(evaluation), Some((7, [1280, 720])), "resolve at {resolve}, evaluation at {evaluation}");
        }
    }
    // The resolve no longer runs (no reflections): the noted texture takes over.
    one.frame = Some(100);
    assert!(one.fresh(103).is_none());
    // A resolve without a copy ends it, one behind the last copy's does not.
    one.invalidate(99);
    assert!(one.fresh(100).is_some());
    one.invalidate(100);
    assert!(one.fresh(100).is_none());
    assert!(one.of([1280, 720], 10) && !one.of([1480, 832], 10) && !one.of([1280, 720], 41));
}

#[test]
fn snapshot_formats_are_the_resolves_and_single_channel_hit_distances() {
    assert_eq!(snapshot_format(DXGI_FORMAT_R16G16B16A16_FLOAT), Some(true));
    assert_eq!(snapshot_format(DXGI_FORMAT_R16_FLOAT), Some(false));
    assert_eq!(snapshot_format(DXGI_FORMAT_R32_FLOAT), Some(false));
    assert_eq!(snapshot_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
    assert_eq!(snapshot_format(DXGI_FORMAT_R32G32B32A32_FLOAT), None);
}

#[test]
fn read_cbv_refl_size_skips_gpu_owned_taken_region() {
    let mut buf = [1112.0_f32, 624.0_f32];
    let addr = buf.as_mut_ptr() as usize;
    assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
    assert!(crate::regions::take(addr, 8));
    assert_eq!(read_cbv_refl_size(addr as u64, 8), None);
    assert!(crate::regions::untake(addr));
    assert_eq!(read_cbv_refl_size(addr as u64, 8), Some([1112.0, 624.0]));
}
