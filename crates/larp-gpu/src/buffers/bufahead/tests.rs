use super::*;

#[test]
fn age_only_removes_the_expired_prefix_including_frame_gaps() {
    let mut ages = VecDeque::from([1, 1, 2, 5, 5, 20]);
    for (frame, left) in [(301, 6), (302, 4), (306, 1), (320, 1), (321, 0)] {
        while ages.front().is_some_and(|a| expired(*a, frame)) {
            ages.pop_front();
        }
        assert_eq!(ages.len(), left);
    }
}

#[test]
fn taken_reuse_bypasses_completed_hints_but_coalesces_pending_work() {
    let notes = NotedTable::new();
    let t = Instant::now();
    for state in [State::Made(1), State::Found(2), State::Skipped, State::NoCopy] {
        let _ = notes.note(32, 64, t, true);
        assert!(!notes.note(32, 64, t, true).0);
        notes.set_state((32, 32, t), state);
        assert!(!notes.note(32, 64, t, false).0);
        assert!(notes.note(32, 64, t, true).0);
    }
    assert!(notes.note(32, 64, t + Duration::from_millis(REHAND_MS), true).0);
    assert!(notes.note(32, 96, t, true).0);
}

#[test]
fn old_worker_result_cannot_complete_a_replacement_hint() {
    let notes = NotedTable::new();
    let t = Instant::now();
    let later = t + Duration::from_millis(REHAND_MS);
    assert!(notes.note(32, 64, t, true).0);
    assert!(notes.note(32, 96, t, true).0);
    notes.set_state((32, 32, t), State::Made(1));
    assert!(!notes.note(32, 96, t, true).0);
    assert!(notes.note(32, 96, later, true).0);
    notes.set_state((32, 64, t), State::Skipped);
    assert!(!notes.note(32, 96, later, true).0);
    notes.set_state((32, 64, later), State::Made(2));
    assert!(notes.note(32, 96, later, true).0);
}

#[test]
fn refill_preserves_fifo_and_prioritizes_new_hints_over_carry() {
    let mut batch = Hints::new();
    let now = Instant::now();
    let (tx, q) = mpsc::sync_channel(WORKER_BATCH + 3);
    for i in 0..WORKER_BATCH as u64 + 3 {
        tx.try_send((i, 16, now)).unwrap();
    }
    assert!(matches!(tx.try_send((99, 16, now)), Err(mpsc::TrySendError::Full(_))));
    let mut retry: Hints = (100..100 + WORKER_BATCH as u64).map(|i| (i, 32, now)).collect();
    refill(&mut batch, &q, &mut retry, false);
    assert_eq!(batch.len(), WORKER_BATCH);
    assert_eq!(retry.len(), WORKER_BATCH);
    assert!(batch.drain(..).eq((0..WORKER_BATCH as u64).map(|i| (i, 16, now))));
    refill(&mut batch, &q, &mut retry, true);
    assert_eq!(batch.len(), WORKER_BATCH);
    assert!(q.try_recv().is_err());
    assert_eq!(retry.len(), 3);
    assert_eq!(batch[0], (WORKER_BATCH as u64, 16, now));
    assert_eq!(batch[3], (100, 32, now));
    batch.clear();
    refill(&mut batch, &q, &mut retry, false);
    assert!(batch.is_empty());
    refill(&mut batch, &q, &mut retry, true);
    assert_eq!(batch.len(), 3);
    assert!(retry.is_empty());
}

#[test]
fn misses_never_create_loose_windows() {
    let data = [0u8; 128];
    let address = data.as_ptr() as u64;
    assert!(crate::shadow::precreate(address, 128, 4 << 20).is_none());
    assert!(crate::shadow::precreate(u64::MAX, 128, 4 << 20).is_none());
}

#[test]
fn a_range_with_no_copy_is_still_handed() {
    let data = [0u8; 4096];
    let address = data.as_ptr() as u64;
    assert!(!never_made(address, 4096));
    assert!(!crate::shadow::has_copy(address, address + 4096));
    assert!(!crate::shadow::has_copy(address, address));
    assert!(!crate::shadow::has_copy(u64::MAX, 128));
    if !on() {
        return;
    }
    written(address, 4096);
    let noted = NOTED.covering(address).map(|(start, end, ..)| (start, end));
    assert_eq!(noted, Some((address, address + 4096)));
}

#[test]
fn limits_saturate_and_charge_full_allocations() {
    assert_eq!(remaining(1, 1 << 20), 0);
    assert_eq!(remaining(1, 2 << 20), 0);
    assert_eq!(remaining(1, (1 << 20) - 15), 15);
    assert_eq!(remaining(u64::MAX, 1), u64::MAX - 1);
}

#[test]
fn gunfight_defaults_raise_burst_caps_without_raising_idle_budget() {
    assert_eq!(DEFAULT_FRAME_N, 128);
    assert_eq!(DEFAULT_FRAME_MB, 64);
    assert_eq!(DEFAULT_IDLE_MB, 128);
    assert_eq!(MOST_QUEUED, 16_384);
    assert_eq!(SHARD_MOST_NOTED * NOTED_SHARDS, MOST_NOTED);
}

#[test]
fn recent_filter_and_sharded_noted_deduplicate_without_dropping_distinct_ranges() {
    let recent = RecentFilter::new();
    let noted = NotedTable::new();
    let t0 = Instant::now();
    let (slot_a, word_a) = recent.packed(0x10_0000, 0x10_0100, t0);
    let (slot_b, word_b) = recent.packed(0x10_0000, 0x10_0200, t0);
    assert!(!recent.seen(slot_a, word_a));
    assert_eq!(noted.note(0x10_0000, 0x10_0100, t0, false), (true, false));
    recent.remember(slot_a, word_a);
    assert!(recent.seen(slot_a, word_a));
    // Different length at the same start address is not suppressed.
    assert!(!recent.seen(slot_b, word_b));
    assert_eq!(noted.note(0x10_0000, 0x10_0200, t0, false), (true, false));
    // Within REHAND_MS after the 1-second recent bucket rolls over, NOTED still deduplicates.
    let t1 = t0 + Duration::from_millis(1_100);
    let (slot_a1, word_a1) = recent.packed(0x10_0000, 0x10_0100, t1);
    assert!(!recent.seen(slot_a1, word_a1));
    assert_eq!(noted.note(0x10_0000, 0x10_0200, t1, false), (false, false));
    // Past REHAND_MS, the range is handed again.
    let t2 = t0 + Duration::from_millis(REHAND_MS + 100);
    assert_eq!(noted.note(0x10_0000, 0x10_0200, t2, false), (true, false));
    // Sharded covering lookup returns the closest range covering `address`.
    assert_eq!(noted.note(0x20_0000, 0x20_4000, t2, false), (true, false));
    assert_eq!(noted.note(0x20_1000, 0x20_2000, t2, false), (true, false));
    assert_eq!(noted.covering(0x20_1800).map(|(s, e, _, _)| (s, e)), Some((0x20_1000, 0x20_2000)));
    assert_eq!(noted.covering(0x20_3000).map(|(s, e, _, _)| (s, e)), Some((0x20_0000, 0x20_4000)));
    noted.set_state((0x20_1000, 0x1000, t2), State::Made(7));
    assert!(matches!(noted.covering(0x20_1800).map(|(_, _, _, st)| st), Some(State::Made(7))));
}

#[test]
fn sharded_noted_overflow_clears_only_the_full_shard() {
    let noted = NotedTable::new();
    let now = Instant::now();
    let target_shard = NotedTable::shard_ix(0);
    let peer = (1u64..1024)
        .map(|i| i << 4)
        .find(|&addr| NotedTable::shard_ix(addr) != target_shard)
        .expect("peer address in a different shard");
    assert_eq!(noted.note(peer, peer + 16, now, false), (true, false));
    let mut same_shard = (1u64..)
        .map(|i| i << 4)
        .filter(|&addr| NotedTable::shard_ix(addr) == target_shard);
    for _ in 0..SHARD_MOST_NOTED {
        let addr = same_shard.next().unwrap();
        let (inserted, cleared) = noted.note(addr, addr + 16, now, false);
        assert!(inserted && !cleared);
    }
    let existing = *noted.shard(0).lock().unwrap().keys().next().unwrap();
    assert_eq!(noted.note(existing, existing + 32, now, false), (true, false));
    let overflow_addr = same_shard.next().unwrap();
    let (inserted, cleared) = noted.note(overflow_addr, overflow_addr + 16, now, false);
    assert!(inserted && cleared);
    assert_eq!(noted.covering(peer + 4).map(|(s, e, _, _)| (s, e)), Some((peer, peer + 16)));
}

#[test]
fn concurrent_recent_and_noted_deduplicate_across_six_threads() {
    let recent = Arc::new(RecentFilter::new());
    let noted = Arc::new(NotedTable::new());
    let inserted = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let now = Instant::now();
    let ranges = 256u64;
    std::thread::scope(|scope| {
        for _ in 0..6 {
            let recent = Arc::clone(&recent);
            let noted = Arc::clone(&noted);
            let inserted = Arc::clone(&inserted);
            scope.spawn(move || {
                for _round in 0..4u64 {
                    for i in 0..ranges {
                        let addr = 0x40_0000 + i * 0x100;
                        let end = addr + 0x80;
                        let (slot, word) = recent.packed(addr, end, now);
                        if recent.seen(slot, word) {
                            continue;
                        }
                        let (did_insert, cleared) = noted.note(addr, end, now, false);
                        assert!(!cleared);
                        recent.remember(slot, word);
                        if did_insert {
                            inserted.fetch_add(1, Relaxed);
                        }
                    }
                }
            });
        }
    });
    assert_eq!(inserted.load(Relaxed), ranges);
}
