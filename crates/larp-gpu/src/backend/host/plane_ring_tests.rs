use super::*;

#[test]
fn plane_ring_wraps_inside_its_256_slots() {
    assert_eq!(PLANE_RING_SLOTS, 256);
    assert_eq!(ring_slot(0), 0);
    assert_eq!(ring_slot(255), 255);
    assert_eq!(ring_slot(256), 0);
    assert_eq!(ring_slot(u32::MAX), u32::MAX % 256);
    let (cpu, gpu, step) = (0x1000_0000usize, 0x2_0000_0000u64, 32u32);
    assert_eq!(ring_handles(cpu, gpu, step, 0), (cpu, gpu));
    assert_eq!(ring_handles(cpu, gpu, step, 3), (cpu + 96, gpu + 96));
    assert_eq!(ring_handles(cpu, gpu, step, 256 + 3), (cpu + 96, gpu + 96));
    // Every position stays below the ring's end: the staged views past
    // it are never written by the pass.
    for n in [0, 1, 255, 256, 1000, u32::MAX] {
        let (c, g) = ring_handles(cpu, gpu, step, n);
        assert!(c < cpu + 256 * step as usize && g < gpu + 256 * u64::from(step));
    }
}

#[test]
fn asked_set_finds_what_it_was_told_and_only_that() {
    let set = AskedSet::new();
    assert!(!set.contains(0x1234_5670));
    set.insert(0x1234_5670);
    set.insert(0x1234_5670);
    set.insert(0);
    assert!(set.contains(0x1234_5670));
    assert!(!set.contains(0x1234_5680));
    assert!(!set.full.load(Ordering::Relaxed));
    // Twin textures are 64 KiB-aligned COM objects or heap pointers:
    // a run of neighbours all fit.
    for i in 1..=2048usize {
        set.insert(i << 16);
    }
    assert!((1..=2048usize).all(|i| set.contains(i << 16)));
    assert!(!set.contains(4097 << 16));
}

#[test]
fn a_full_asked_set_counts_every_twin_as_asked() {
    let set = AskedSet::new();
    for i in 1..=(2 * ASKED_SLOTS) {
        set.insert(i * 16);
    }
    assert!(set.full.load(Ordering::Relaxed));
    assert!(set.contains(0xdead_0000), "past full, copies run as without the gate");
}

#[test]
fn twin_gate_skips_only_twins_never_asked_for() {
    assert!(!twin_in_should_copy(true, false));
    assert!(twin_in_should_copy(true, true));
    assert!(twin_in_should_copy(false, false));
    assert_eq!(twin_out_targets(true, (false, false)), (false, false));
    assert_eq!(twin_out_targets(true, (true, false)), (true, false));
    assert_eq!(twin_out_targets(true, (false, true)), (false, true));
    assert_eq!(twin_out_targets(true, (true, true)), (true, true));
    assert_eq!(twin_out_targets(false, (false, false)), (true, true));
    // `twin_in_result` returns `None` (mapped to `false`) when gated out,
    // `Some(false)` when `twin_copy` declined, and `Some(true)` only when
    // the copy actually executed.
    let mut called = false;
    assert_eq!(twin_in_result(true, false, || { called = true; true }), None);
    assert!(!called);
    assert_eq!(twin_in_result(true, true, || false), Some(false));
    assert_eq!(twin_in_result(true, true, || true), Some(true));
    assert_eq!(twin_in_result(false, false, || true), Some(true));
}

#[test]
fn defer_refresh_batch_reserves_deduplicates_and_keeps_batch_capacity() {
    let mut a = vec![0u8; 256];
    let mut b = vec![0u8; 256];
    let base_a = a.as_mut_ptr() as usize;
    let base_b = b.as_mut_ptr() as usize;
    crate::shadow::register(9_001, base_a as u64, a.len() as u64);
    crate::shadow::register(9_002, base_b as u64, b.len() as u64);
    let sa = crate::shadow::find(base_a as u64, 64).unwrap();
    let sb = crate::shadow::find(base_b as u64, 64).unwrap();

    let mut deferred = Deferred::default();
    reserve_deferred_batch(&mut deferred, 128, 64);
    assert!(deferred.copies.capacity() >= 128);
    assert!(deferred.refreshed.capacity() >= 128);
    assert!(deferred.copies_held.capacity() >= 64);

    let held_lately: HeldLately = std::array::from_fn(|_| HeldSet::default());
    let before_sa = std::sync::Arc::strong_count(&sa);
    {
        let mut batch = DeferredRefreshBatch { deferred: &mut deferred, held_lately: &held_lately };
        batch.hold_plain(&sa);
        assert_eq!(std::sync::Arc::strong_count(&sa), before_sa + 1);
        // Second hold hits `held_lately`: no extra Arc clone or map insert.
        batch.hold_plain(&sa);
        assert_eq!(std::sync::Arc::strong_count(&sa), before_sa + 1);
        batch.hold_plain(&sb);
        batch.refresh(&sa, base_a as u64, 64, Ask::sized(Who::HeapViews, 64));
        batch.refresh(&sa, base_a as u64, 64, Ask::sized(Who::HeapViews, 64));
        batch.refresh(&sb, base_b as u64, 64, Ask::sized(Who::HeapViews, 64));
    }
    assert_eq!(deferred.copies_held.len(), 2);
    assert_eq!(deferred.refreshed.len(), 2);
    assert_eq!(deferred.copies.len(), 2);

    // `reuse_capped_*` keeps allocations sized for `heap_buffers_pass`
    // (above KEEP_BYTES but within BATCH_KEEP_BYTES) and drops runaway ones.
    let mut v: Vec<u8> = Vec::with_capacity(512 << 10);
    reuse_capped_vec(&mut v, BATCH_KEEP_BYTES);
    assert!(v.capacity() >= 512 << 10);
    reuse_capped_vec(&mut v, KEEP_BYTES);
    assert_eq!(v.capacity(), 0);

    let mut s: FastSet<(usize, usize, usize)> = FastSet::default();
    s.reserve(12_000);
    let cap = s.capacity();
    assert!(cap.saturating_mul(std::mem::size_of::<(usize, usize, usize)>()) > KEEP_BYTES);
    reuse_capped_set(&mut s, BATCH_KEEP_BYTES);
    assert_eq!(s.capacity(), cap);
    reuse_capped_set(&mut s, KEEP_BYTES);
    assert_eq!(s.capacity(), 0);

    let mut m: FastMap<usize, usize> = FastMap::default();
    m.reserve(20_000);
    let mcap = m.capacity();
    assert!(mcap.saturating_mul(std::mem::size_of::<(usize, usize)>()) > KEEP_BYTES);
    reuse_capped_map(&mut m, BATCH_KEEP_BYTES);
    assert_eq!(m.capacity(), mcap);
    reuse_capped_map(&mut m, KEEP_BYTES);
    assert_eq!(m.capacity(), 0);

    drop(deferred);
    drop(sa);
    drop(sb);
    crate::shadow::unregister(9_001, base_a as u64);
    crate::shadow::unregister(9_002, base_b as u64);
}

/// The commands [`through_sequence`] records, in order: a barrier call
/// as the transitions it holds, a copy as its name.
fn through_commands(carry: &mut Vec<&'static str>, batch: bool) -> (Vec<String>, usize) {
    let log = std::cell::RefCell::new(Vec::new());
    let saved = through_sequence(
        carry,
        batch,
        ["buffer->dest", "buffer->source", "buffer->common"],
        |b| log.borrow_mut().push(format!("barrier[{}]", b.join(","))),
        || log.borrow_mut().push("copy out".to_owned()),
        || log.borrow_mut().push("copy in".to_owned()),
    );
    (log.into_inner(), saved)
}

#[test]
fn twin_barriers_unbatched_are_one_call_each_as_before() {
    // Off (`LARP_TWIN_BATCH_BARRIERS=0`): the twin's own moves are
    // recorded by `own_use` around the copy, `carry` stays empty.
    let mut carry = Vec::new();
    let (log, saved) = through_commands(&mut carry, false);
    assert_eq!(
        log,
        ["barrier[buffer->dest]", "copy out", "barrier[buffer->source]", "copy in", "barrier[buffer->common]"]
    );
    assert_eq!(saved, 0);
    assert!(carry.is_empty());
}

#[test]
fn twin_barriers_batched_join_ahead_of_and_behind_the_copy() {
    // The twin's move to the copy's state rides with the buffer's
    // first; the buffer's move back is left for the caller.
    let mut carry = vec!["twin->copy"];
    let (log, saved) = through_commands(&mut carry, true);
    assert_eq!(log, ["barrier[twin->copy,buffer->dest]", "copy out", "barrier[buffer->source]", "copy in"]);
    assert_eq!(saved, 1);
    assert_eq!(carry, ["buffer->common"]);
    // twin_copy adds the twin's way back, twin_out the plane's move to
    // be read by its pass: one call where there were three.
    carry.push("twin->unordered");
    carry.push("plane->read");
    let mut calls = Vec::new();
    assert_eq!(drain_carried(&mut carry, |b| calls.push(b.to_vec())), 2);
    assert_eq!(calls, [vec!["buffer->common", "twin->unordered", "plane->read"]]);
    assert!(carry.is_empty());
}

#[test]
fn twin_barriers_keep_every_transition_once_and_none_across_its_copy() {
    for batch in [false, true] {
        let mut carry = if batch { vec!["twin->copy"] } else { Vec::new() };
        let (mut log, _) = through_commands(&mut carry, batch);
        let mut rest = Vec::new();
        drain_carried(&mut carry, |b| rest.extend_from_slice(b));
        if !rest.is_empty() {
            log.push(format!("barrier[{}]", rest.join(",")));
        }
        let at = |what: &str| log.iter().position(|c| c.contains(what)).unwrap();
        for t in ["buffer->dest", "buffer->source", "buffer->common"] {
            assert_eq!(log.iter().filter(|c| c.contains(t)).count(), 1, "{batch} {t}");
        }
        // Each copy finds its buffer in the state it needs, and the
        // buffer's last move comes behind the copy that reads it.
        assert!(at("buffer->dest") < at("copy out"));
        assert!(at("copy out") < at("buffer->source") && at("buffer->source") < at("copy in"));
        assert!(at("copy in") < at("buffer->common"));
        if batch {
            assert!(at("twin->copy") < at("copy out"));
        }
    }
}

#[test]
fn carried_transitions_record_nothing_when_empty() {
    let mut carry: Vec<u8> = Vec::new();
    let mut calls = 0;
    assert_eq!(drain_carried(&mut carry, |_| calls += 1), 0);
    assert_eq!(calls, 0, "no call for nothing");
    carry.push(7);
    assert_eq!(drain_carried(&mut carry, |b| { calls += 1; assert_eq!(b, [7]) }), 0, "one alone saves nothing");
    assert_eq!(calls, 1);
    assert!(carry.is_empty());
}

#[test]
fn upload_buckets_are_powers_of_two_from_64_kib_to_32_mib() {
    assert_eq!(upload_bucket(0), None);
    assert_eq!(upload_bucket(1), Some((0, 64 << 10)));
    assert_eq!(upload_bucket(64 << 10), Some((0, 64 << 10)));
    assert_eq!(upload_bucket((64 << 10) + 1), Some((1, 128 << 10)));
    assert_eq!(upload_bucket(3 << 20), Some((6, 4 << 20)));
    assert_eq!(upload_bucket(32 << 20), Some((9, 32 << 20)));
    assert_eq!(upload_bucket((32 << 20) + 1), None);
    for size in [1u64, 4095, 65_536, 100_000, 1 << 20, 33_554_432] {
        let (index, cap) = upload_bucket(size).unwrap();
        assert!(cap >= size && cap.is_power_of_two() && index < UPLOAD_POOL_BUCKETS);
    }
}

#[test]
fn upload_pool_reuses_the_newest_buffer_of_a_bucket() {
    let pool = UploadPool::<u32>::new();
    let now = std::time::Instant::now();
    let (index, cap) = upload_bucket(100_000).unwrap();
    assert!(pool.take(index, now).is_none());
    assert_eq!(pool.give(1, 0x1000, cap, now), None);
    assert_eq!(pool.give(2, 0x2000, cap, now), None);
    assert_eq!(pool.bytes.load(Ordering::Relaxed), 2 * cap);
    let entry = pool.take(index, now).unwrap();
    assert_eq!((entry.buffer, entry.mapped, entry.cap), (2, 0x2000, cap));
    assert_eq!(pool.take(index, now).unwrap().buffer, 1);
    assert!(pool.take(index, now).is_none());
    assert_eq!(pool.bytes.load(Ordering::Relaxed), 0);
    assert_eq!(pool.stats[0].load(Ordering::Relaxed), 2);
    assert_eq!(pool.stats[2].load(Ordering::Relaxed), 2);
    // Another bucket's buffers are not handed out for this one.
    assert_eq!(pool.give(3, 0x3000, 1 << 20, now), None);
    assert!(pool.take(index, now).is_none());
}

#[test]
fn upload_pool_refuses_what_it_cannot_keep() {
    let pool = UploadPool::<u32>::new();
    let now = std::time::Instant::now();
    // Not a bucket's size, unmapped, or past 32 MiB: given back.
    assert_eq!(pool.give(1, 0x1000, 100_000, now), Some(1));
    assert_eq!(pool.give(2, 0, 64 << 10, now), Some(2));
    assert_eq!(pool.give(3, 0x1000, 64 << 20, now), Some(3));
    // At most 16 a bucket.
    for i in 0..UPLOAD_POOL_PER_BUCKET as u32 {
        assert_eq!(pool.give(i, 0x1000, 64 << 10, now), None);
    }
    assert_eq!(pool.give(99, 0x1000, 64 << 10, now), Some(99));
    // At most 128 MiB in all: four 32 MiB buffers, then no more.
    let big = UploadPool::<u32>::new();
    for i in 0..4 {
        assert_eq!(big.give(i, 0x1000, 32 << 20, now), None);
    }
    assert_eq!(big.give(4, 0x1000, 32 << 20, now), Some(4));
    assert_eq!(big.give(5, 0x1000, 64 << 10, now), Some(5));
    assert_eq!(big.bytes.load(Ordering::Relaxed), UPLOAD_POOL_CAP_BYTES);
}

#[test]
fn upload_pool_lets_idle_buffers_go() {
    let pool = UploadPool::<u32>::new();
    let then = std::time::Instant::now();
    let later = then + UPLOAD_POOL_IDLE + std::time::Duration::from_secs(1);
    for i in 0..3 {
        assert_eq!(pool.give(i, 0x1000, 64 << 10, then), None);
    }
    assert_eq!(pool.give(9, 0x1000, 64 << 10, later), None);
    // The newest is taken; the three idle ones are let go with it.
    assert_eq!(pool.take(0, later).unwrap().buffer, 9);
    assert_eq!(pool.stats[3].load(Ordering::Relaxed), 3);
    assert!(pool.take(0, later).is_none());
    assert_eq!(pool.bytes.load(Ordering::Relaxed), 0);
}

#[test]
fn copy_drains_join_behind_a_barrier_unless_turned_off() {
    for on in [None, Some("auto"), Some(" 1 "), Some("on")] {
        assert!(copy_barriers_for(on));
    }
    assert!(!copy_barriers_for(Some("0")));
    assert!(!copy_barriers_for(Some("off")));
    let group = copy_phase_barrier_group(&COPY_PHASE_BARRIER);
    assert_eq!(group.Type, D3D12_BARRIER_TYPE_GLOBAL);
    assert_eq!(group.NumBarriers, 1);
    assert_eq!(COPY_PHASE_BARRIER.SyncBefore, D3D12_BARRIER_SYNC_COPY);
    assert_eq!(COPY_PHASE_BARRIER.SyncAfter, D3D12_BARRIER_SYNC_COPY);
    assert_eq!(COPY_PHASE_BARRIER.AccessBefore, D3D12_BARRIER_ACCESS_COPY_DEST);
    assert_eq!(COPY_PHASE_BARRIER.AccessAfter, D3D12_BARRIER_ACCESS_COPY_DEST);
}
