use super::*;

#[test]
fn breadcrumb_ops_and_allocations_are_named() {
    assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH), "op 42 DispatchMesh");
    assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER), "op 15 ResourceBarrier");
    assert_eq!(op_text(D3D12_AUTO_BREADCRUMB_OP(1000)), "op 1000 video or other");
    assert_eq!(allocation_kind(D3D12_DRED_ALLOCATION_TYPE_RESOURCE), "resource");
    assert_eq!(allocation_kind(D3D12_DRED_ALLOCATION_TYPE(30)), "type 30");
}

#[test]
fn work_in_flight_is_bounded_by_enhanced_barriers_too() {
    let op = D3D12_AUTO_BREADCRUMB_OP;
    // dispatch, Barrier, marker, mesh, marker, mesh, Barrier, dispatch
    let history = [op(6), op(45), op(0), op(42), op(0), op(42), op(45), op(6)];
    let markers = [(2, "first".to_owned()), (4, "second".to_owned())];
    let text = in_flight(&history, &markers, 5);
    assert!(text.starts_with(", commands 2..6 between its barriers:"), "{text}");
    assert!(text.contains("; command 3 (op 42 DispatchMesh): first"), "{text}");
    assert!(text.contains("; command 5 (op 42 DispatchMesh): second"), "{text}");
    assert!(!text.contains("command 7"), "{text}");
}

#[test]
fn deferred_gpu_write_ranges_preserve_gaps_and_reset() {
    let mut deferred = Deferred::default();
    for (address, len) in [(40, 8), (12, 4), (8, 4), (10, 2), (24, 0), (32, 12)] {
        deferred.note_gpu_write(address, len);
    }
    assert_eq!(deferred.gpu_writes, [(8, 16), (32, 48)]);
    assert!(!touches(&deferred.gpu_writes, 16, 32));
    assert!(!touches(&deferred.gpu_writes, 12, 12));
    assert!(touches(&deferred.gpu_writes, 15, 32));
    assert!(touches(&deferred.gpu_writes, 16, 33));
    deferred.note_gpu_write(14, 20);
    deferred.note_gpu_write(usize::MAX - 8, 16);
    assert_eq!(deferred.gpu_writes, [(8, 48), (usize::MAX - 8, usize::MAX)]);
    deferred.clear();
    assert!(deferred.gpu_writes.is_empty());
}

#[test]
fn read_now_keeps_both_resources_and_blocks_reset_until_the_copy_finishes() {
    use std::sync::Arc;
    let mut read = ReadNow { sent: 0, pending: None };
    let source = Arc::new("source");
    let dest = Arc::new("destination");
    let record = || Ok(((), source.clone(), dest.clone()));
    // A failed signal or event registration after ExecuteCommandLists.
    assert_eq!(read.run(|| 0, record, |(), sent| Err(sent)), Err(1));
    for done in [0, u64::MAX, 0] {
        assert_eq!(Arc::strong_count(&source), 2);
        assert_eq!(Arc::strong_count(&dest), 2);
        let blocked = read.run(
            || done,
            || -> Result<((), _, _), u64> { panic!("reset before completion") },
            |(), _| panic!("overwrote a pending read"),
        );
        assert_eq!(blocked, Ok(None));
    }
    // Delayed completion permits reuse. A wake before the next fence
    // value must not hand back the second buffer for mapping.
    let wake = read.run(|| 1, record, |(), sent| {
        assert_eq!(sent, 2);
        Ok(())
    });
    assert_eq!(wake, Ok(None));
    assert_eq!(Arc::strong_count(&source), 2);
    assert_eq!(Arc::strong_count(&dest), 2);
    let done = std::cell::Cell::new(2);
    let buffer = read.run(|| done.get(), record, |(), sent| {
        assert_eq!(sent, 3);
        done.set(sent);
        Ok(())
    }).unwrap().unwrap();
    assert!(Arc::ptr_eq(&buffer, &dest));
    drop(buffer);
    assert_eq!(Arc::strong_count(&source), 1);
    assert_eq!(Arc::strong_count(&dest), 1);
}

#[test]
fn read_now_record_failure_leaves_the_slot_available() {
    let mut read = ReadNow { sent: 0, pending: None };
    assert_eq!(read.run(|| 0, || Err("close"), |(), _| panic!("submitted")), Err("close"));
    let next = read.run(|| 1, || Ok::<_, &str>(((), 1, 2)), |(), sent| {
        assert_eq!(sent, 1);
        Ok(())
    });
    assert_eq!(next, Ok(Some(2)));
}

#[test]
#[ignore = "requires an isolated D3D12 device and buffer registry"]
fn deferred_gpu_write_tracks_only_this_recording() {
    let list = host().expect("D3D12 host").new_list().unwrap();
    let bytes = [0u8; 512];
    let base = bytes.as_ptr() as usize;
    crate::shadow::register(1, base as u64, bytes.len() as u64);
    let shadow = crate::shadow::find(base as u64, 64).unwrap();
    list.bump_indirect_epoch();
    assert!(!list.has_dirty(DIRTY_GPU_WRITES));
    assert!(!list.defers_gpu_write(base, 64));
    shadow.gpu_writes(&list, base as u64 + 16, 16);
    assert!(list.has_dirty(DIRTY_GPU_WRITES));
    assert!(list.defers_gpu_write(base + 15, 2));
    assert!(list.defers_gpu_write(base + 31, 2));
    assert!(!list.defers_gpu_write(base, 16));
    assert!(!list.defers_gpu_write(base + 32, 16));
    list.close();
    list.reset();
    assert!(!list.has_dirty(DIRTY_GPU_WRITES));
    assert!(!list.defers_gpu_write(base, 64));
    list.defer_gpu_write(&shadow, base + 48, 8);
    assert!(!list.defers_gpu_write(base + 16, 16));
    assert!(list.defers_gpu_write(base + 48, 8));
    list.close();
    list.release();
    crate::shadow::unregister(1, base as u64);
}

#[test]
#[ignore = "requires an isolated D3D12 device and registered upload object"]
fn private_constant_and_padded_srv_copies_preserve_twin_sync() {
    let device = host().expect("D3D12 host");
    crate::shadow::first_upload_tests::with_object(|bytes| {
        let address = bytes.as_ptr() as u64;
        let shadow = crate::shadow::find(address, 4).unwrap();
        let list = device.new_list().unwrap();
        let pair = TwinSync::for_copy(1, 2, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
        list.mark_dirty(DIRTY_SYNCED_TWIN);
        list.synced_twin.lock().unwrap().record(pair);
        list.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);

        list.card_constants_at(&shadow, address, 4).unwrap();
        assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_TWIN_SYNCED);
        assert!(list.synced_twin.lock().unwrap().covers(pair));
        list.card_srv_padded(&shadow, address, 4, 16).unwrap();
        assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_TWIN_SYNCED);
        assert!(list.synced_twin.lock().unwrap().covers(pair));

        list.note_gpu_work();
        assert_eq!(list.gpu_work.load(Ordering::Relaxed), GPU_COMMANDS);
        assert!(list.synced_twin.lock().unwrap().is_empty());
        list.close();
        list.release();
    });
}

#[test]
#[ignore = "requires an isolated D3D12 device and registered upload object"]
fn padded_reread_after_declared_gpu_write_allocates_a_new_snapshot() {
    let device = host().expect("D3D12 host");
    crate::shadow::first_upload_tests::with_object(|bytes| {
        let address = bytes.as_ptr() as u64;
        let shadow = crate::shadow::find(address, 4).unwrap();
        assert!(!shadow.owned());
        let list = device.new_list().unwrap();
        let first = list.card_srv_padded(&shadow, address, 4, 16).unwrap();
        shadow.gpu_writes(&list, address, 4);
        list.bump_indirect_epoch();
        let second = list.card_srv_padded(&shadow, address, 4, 16).unwrap();
        assert_ne!(first, second);
        assert_eq!(list.card_reads.lock().unwrap().len(), 2);
        list.close();
        list.release();
        assert!(list.card_constants.lock().unwrap().slabs.is_empty());
    });
}

#[test]
fn card_constants_pool_caps_spare_vram_and_releases_on_reset() {
    let empty = CardConstants::default();
    assert!(empty.slabs.is_empty());
    assert_eq!(empty.used, 0);
    assert!(!empty.readable);
    assert_eq!(CARD_CONST_FIRST, 256 << 10);
    assert_eq!(CARD_CONST_FULL, 1 << 20);
    assert!(CARD_CONST_SPARE_MOST <= 48 << 20);
    assert_eq!(CARD_CONST_SPARE_MOST, 32 << 20);
    assert!(SPARE_MOST <= 96 << 20);

    let mut pool: CardConstPool<u32> = CardConstPool::new();
    assert_eq!(pool.bytes, 0);
    assert_eq!(pool.take(CARD_CONST_FIRST), None);

    // Return 2x 256 KiB and 1x 1 MiB slabs; LIFO reuse per size class.
    let mut returned = vec![(1, CARD_CONST_FIRST), (2, CARD_CONST_FIRST), (3, CARD_CONST_FULL)];
    pool.give(&mut returned);
    assert!(returned.is_empty(), "slabs within cap must be admitted");
    assert_eq!(pool.bytes, 2 * CARD_CONST_FIRST + CARD_CONST_FULL);
    assert_eq!(pool.take(CARD_CONST_FIRST), Some(2));
    assert_eq!(pool.take(CARD_CONST_FULL), Some(3));
    assert_eq!(pool.bytes, CARD_CONST_FIRST);

    // Flood pool beyond CARD_CONST_SPARE_MOST (32 MiB): excess slabs must remain in `returned`
    // so the caller releases their VRAM outside the lock.
    let mut flood: Vec<(u32, u64)> = (10..60).map(|id| (id, CARD_CONST_FULL)).collect();
    pool.give(&mut flood);
    assert!(pool.bytes <= CARD_CONST_SPARE_MOST);
    assert_eq!(pool.bytes, 31 * CARD_CONST_FULL + CARD_CONST_FIRST);
    assert_eq!(flood.len(), 50 - 31, "excess slabs above 32 MiB cap must be rejected for release");
    // Verify all remaining 1 MiB slabs drain cleanly back to 256 KiB.
    let mut popped = 0u64;
    while pool.take(CARD_CONST_FULL).is_some() {
        popped += 1;
    }
    assert_eq!(popped, 31);
    assert_eq!(pool.bytes, CARD_CONST_FIRST);
    assert_eq!(pool.take(CARD_CONST_FIRST), Some(1));
    assert_eq!(pool.bytes, 0);

    // Odd/invalid slab sizes are never hoarded.
    let mut odd = vec![(99, 128 << 10)];
    pool.give(&mut odd);
    assert_eq!(odd, vec![(99, 128 << 10)]);
    assert_eq!(pool.bytes, 0);
}

#[test]
fn private_card_copies_preserve_but_cannot_restore_twin_sync() {
    let pair = TwinSync::for_copy(1, 2, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
    let mut tracker = TwinSyncTracker::default();
    tracker.record(pair);

    // A constant copy followed by a padded SRV copy targets only bind slabs.
    let constants = work_after_command(GPU_TWIN_SYNCED, || true);
    let padded = work_after_command(constants, || true);
    assert_eq!(padded, GPU_TWIN_SYNCED);
    assert!(tracker.covers(pair));

    // A write to the twin invalidates the proof even if more slab copies follow.
    let written = work_after_command(padded, || tracker.retain_after_write(pair.colour, true));
    assert_eq!(work_after_command(written, || true), GPU_COMMANDS);
    assert!(!tracker.covers(pair));
}

#[test]
fn twin_skip_clean_proves_plane_pairs_only_behind_the_copy_into_the_twins() {
    // One-plane pairs: proved behind a copy either way, switch or not.
    for (colour, skip) in [(true, true), (false, true), (true, false), (false, false)] {
        assert!(twin_proves_after_copy(false, colour, skip));
    }
    // Pairs with a depth plane pass: only the copy into the twins, and
    // only with LARP_TWIN_SKIP_CLEAN. Out of the twins the pass follows.
    assert!(twin_proves_after_copy(true, true, true));
    assert!(!twin_proves_after_copy(true, true, false));
    assert!(!twin_proves_after_copy(true, false, true));
    assert!(!twin_proves_after_copy(true, false, false));
}

#[test]
fn twin_skip_clean_skips_the_copy_out_only_while_nothing_writes_the_pair() {
    const DEPTH: usize = 0x10;
    const STENCIL_TWIN: usize = 0x20;
    const PLANE_TWIN: usize = 0x30;
    // A depth texture with a stencil plane: two planes, one mip, one slice.
    let pair = TwinSync {
        plane: PLANE_TWIN,
        ..TwinSync::for_copy(DEPTH, STENCIL_TWIN, crate::barriers::WHOLE, [1, 1, 2], false).unwrap()
    };
    // What `HostList::twin_copy` does at a copy in (`colour`) or out,
    // returning whether it recorded the copy (and, out, the plane pass).
    let copy = |tracker: &mut TwinSyncTracker, work: &mut u8, colour: bool, skip: bool| {
        if *work == GPU_TWIN_SYNCED && tracker.covers(pair) {
            return false;
        }
        if work_after_command(*work, || tracker.retain_after_write(if colour { STENCIL_TWIN } else { DEPTH }, true))
            != GPU_TWIN_SYNCED
        {
            tracker.clear();
            *work = GPU_COMMANDS;
        }
        if twin_proves_after_copy(true, colour, skip) {
            tracker.record(pair);
            *work = GPU_TWIN_SYNCED;
        }
        true
    };
    // In, nothing written, out: the copy out and its pass are left out,
    // and so is the next copy in.
    let (mut tracker, mut work) = (TwinSyncTracker::default(), GPU_COMMANDS);
    assert!(copy(&mut tracker, &mut work, true, true));
    assert!(!copy(&mut tracker, &mut work, false, true));
    assert!(!copy(&mut tracker, &mut work, true, true));
    // A shader's unordered access to the depth texture (its twins),
    // the plane's twin or the stencil twin written: the copy out runs.
    for written in [DEPTH, PLANE_TWIN, STENCIL_TWIN] {
        let (mut tracker, mut work) = (TwinSyncTracker::default(), GPU_COMMANDS);
        assert!(copy(&mut tracker, &mut work, true, true));
        work = work_after_command(work, || tracker.retain_after_write(written, true));
        assert!(copy(&mut tracker, &mut work, false, true), "{written:#x}");
    }
    // A draw, a clear or a copy (any command that does not preserve
    // twins) between: the copy out runs.
    let (mut tracker, mut work) = (TwinSyncTracker::default(), GPU_COMMANDS);
    assert!(copy(&mut tracker, &mut work, true, true));
    work = work_after_command(work, || false);
    assert_eq!(work, GPU_COMMANDS);
    assert!(copy(&mut tracker, &mut work, false, true));
    // A command that cannot write a twin (a buffer-only dispatch, a
    // barrier) keeps the proof.
    let (mut tracker, mut work) = (TwinSyncTracker::default(), GPU_COMMANDS);
    assert!(copy(&mut tracker, &mut work, true, true));
    work = work_after_command(work, || true);
    assert!(!copy(&mut tracker, &mut work, false, true));
    // Off: every copy and pass is recorded, as before.
    let (mut tracker, mut work) = (TwinSyncTracker::default(), GPU_COMMANDS);
    assert!(copy(&mut tracker, &mut work, true, false));
    assert!(copy(&mut tracker, &mut work, false, false));
    assert!(copy(&mut tracker, &mut work, true, false));
    // A proof of another pair, or of part of a range, never covers this one.
    let other = TwinSync { depth: 0x40, ..pair };
    let mut tracker = TwinSyncTracker::default();
    tracker.record(other);
    assert!(!tracker.covers(pair));
    assert!(!TwinSync { plane: 0, ..pair }.covers(pair));
}

#[test]
fn twin_copies_a_b_a_only_copy_the_first_two_pairs() {
    let pair = |d, c| TwinSync::for_copy(d, c, crate::barriers::WHOLE, [1, 1, 1], false).unwrap();
    let (a, b) = (pair(1, 2), pair(3, 4));
    let mut tracker = TwinSyncTracker::default();
    let mut work = GPU_EMPTY;
    let mut copies = Vec::new();
    for next in [a, b, a] {
        if work == GPU_TWIN_SYNCED && tracker.covers(next) {
            continue;
        }
        if work_after_command(work, || tracker.retain_after_write(next.colour, true)) != GPU_TWIN_SYNCED {
            tracker.clear();
        }
        copies.push(next);
        tracker.record(next);
        work = GPU_TWIN_SYNCED;
    }
    assert_eq!(copies, [a, b]);
    assert!(tracker.retain_after_write(a.depth, true));
    assert!(!tracker.covers(a));
    assert!(tracker.covers(b));
    assert!(!tracker.retain_after_write(a.depth, false));
}

#[test]
fn twin_sync_tracker_preserves_unrelated_pairs_and_extends_strips() {
    let shape = [2, 4, 1];
    let a_part = TwinSync::for_copy(10, 20, [0, 2, 0, 2, 0, 1], shape, false).unwrap();
    let a_more = TwinSync::for_copy(10, 20, [0, 2, 1, 2, 0, 1], shape, false).unwrap();
    let b_whole = TwinSync::for_copy(30, 40, crate::barriers::WHOLE, shape, false).unwrap();
    let mut tracker = TwinSyncTracker::default();
    tracker.record(a_part);
    tracker.record(b_whole);
    assert!(tracker.covers(a_part));
    assert!(tracker.covers(b_whole));
    // Extending pair A leaves pair B untouched and only requests uncovered slice 2.
    let (union, strip) = tracker.extend(a_more).expect("adjacent slice strip extends");
    assert_eq!(strip, [0, 2, 2, 1, 0, 1]);
    tracker.record(union);
    assert!(tracker.covers(a_more));
    assert!(tracker.covers(b_whole));
    // Invalidating an unrelated color RT (99) preserves both pairs; invalidating depth 10 drops only pair A.
    tracker.invalidate_resource(99);
    assert!(tracker.covers(a_more));
    assert!(tracker.covers(b_whole));
    tracker.invalidate_resource(10);
    assert!(!tracker.covers(a_more));
    assert!(tracker.covers(b_whole));
}

#[test]
fn plane_pass_decodes_flat_stencil_and_partial_mips() {
    let shape = [4, 3, 2];
    assert_eq!(plane_range([18, 0, 0, 0, 0, 0], shape), Some([2, 1, 1, 1, 1, 1]));
    let partial = [1, 2, 2, 1, 0, 2];
    assert_eq!(plane_range(partial, shape), Some(partial));
    assert_eq!(plane_range(crate::barriers::WHOLE, shape), Some([0, 4, 0, 3, 0, 2]));
    assert_eq!(plane_range([3, 2, 0, 1, 0, 1], shape), None);
}
