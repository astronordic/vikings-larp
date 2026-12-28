use super::*;

#[test]
fn idle_trim_drops_resources_on_worker() {
    use std::sync::mpsc;
    struct Probe(mpsc::Sender<std::thread::ThreadId>);
    impl Drop for Probe {
        fn drop(&mut self) {
            let _ = self.0.send(std::thread::current().id());
        }
    }
    let (tx, rx) = mpsc::channel();
    let mut pool = Spare::new();
    pool.give(&mut (0..5).map(|_| (Probe(tx.clone()), SCRATCH_CHUNK)).collect());
    let worker = bind_trim_worker(move |now| {
        let removed = pool.trim_idle(now, 0);
        assert_eq!(removed.len(), 5);
        drop(removed);
    })
    .unwrap();
    worker.try_send(SPARE_IDLE_MS + 1).unwrap();
    let dropper = rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    assert_ne!(dropper, std::thread::current().id());
    drop(worker);
}
#[test]
fn keeps_what_the_last_peaks_needed_past_the_cap() {
    let mut pool = Spare::new();
    let most = (SPARE_MOST / SCRATCH_CHUNK) as usize;
    let peak = most + 10;
    // Lists hold `peak` chunks at once: all of them stay when given back.
    let hold = |pool: &mut Spare<usize>, n: usize, now: u64| {
        let mut chunks = Vec::new();
        for i in 0..n {
            pool.wanted(SCRATCH_CHUNK, now);
            chunks.push((pool.take(SCRATCH_CHUNK).unwrap_or(1_000 + i), SCRATCH_CHUNK));
        }
        chunks
    };
    let mut chunks = hold(&mut pool, peak, 1);
    pool.give(&mut chunks);
    assert!(chunks.is_empty());
    assert_eq!((pool.full.len(), pool.held[1]), (peak, 0));
    // Still so through the next stretch of the clock, then only the cap.
    for (now, needed) in [(SPARE_PEAK_MS + 1, peak), (2 * SPARE_PEAK_MS + 1, 1)] {
        let mut chunks = hold(&mut pool, 1, now);
        assert_eq!(pool.needed(1), needed);
        pool.give(&mut chunks);
    }
    assert_eq!(pool.needed(1), 1);
    let mut chunks = hold(&mut pool, 5, 3 * SPARE_PEAK_MS + 1);
    pool.give(&mut chunks);
    assert_eq!(chunks.len(), 5, "past the cap, and no peak needs them");
    // Pressure takes no chunk a peak needed; a full card does.
    let mut pool = Spare::with_card(|_| true);
    let mut chunks = hold(&mut pool, 20, 1);
    pool.give(&mut chunks);
    pool.trim(1_000, TrimPressure::Target);
    assert!(pool.trim(2_000, TrimPressure::Target).is_empty());
    assert!(!pool.trim(3_000, TrimPressure::OverBudget).is_empty());
}

#[test]
fn takes_the_last_returned_chunk_of_the_requested_size() {
    let mut pool = Spare::new();
    let mut chunks = vec![(1, SCRATCH_FIRST), (2, SCRATCH_CHUNK)];
    pool.give(&mut chunks);
    assert!(chunks.is_empty());
    chunks.extend([(3, SCRATCH_FIRST), (4, SCRATCH_CHUNK)]);
    pool.give(&mut chunks);
    assert!(chunks.is_empty());
    assert_eq!(pool.take(SCRATCH_FIRST), Some(3));
    assert_eq!(pool.take(SCRATCH_FIRST), Some(1));
    assert_eq!(pool.take(SCRATCH_FIRST), None);
    assert_eq!(pool.bytes, 2 * SCRATCH_CHUNK);
    assert_eq!(pool.take(SCRATCH_CHUNK), Some(4));
    assert_eq!(pool.take(SCRATCH_CHUNK), Some(2));
    assert_eq!(pool.bytes, 0);
}

#[test]
fn both_sizes_share_the_limit_and_a_smaller_chunk_can_still_fit() {
    let mut pool = Spare::new();
    let count = ((SPARE_MOST - SCRATCH_FIRST) / SCRATCH_FIRST) as usize;
    pool.give(&mut vec![(0, SCRATCH_FIRST); count]);
    let mut chunks = vec![(1, SCRATCH_CHUNK), (2, SCRATCH_FIRST), (3, SCRATCH_FIRST)];
    pool.give(&mut chunks);
    assert_eq!(chunks, [(1, SCRATCH_CHUNK), (3, SCRATCH_FIRST)]);
    assert_eq!(pool.bytes, SPARE_MOST);
    assert_eq!(pool.take(SCRATCH_CHUNK), None);
    assert_eq!(pool.take(SCRATCH_FIRST), Some(2));
    assert_eq!(pool.bytes, SPARE_MOST - SCRATCH_FIRST);
}

#[test]
fn unsupported_sizes_never_enter_the_pool_or_overflow_return_accounting() {
    let pool = Mutex::new(Spare::new());
    let alive = [const { AtomicU64::new(0) }; 8];
    let mut chunks = vec![(0, u64::MAX), (1, 1), (2, SCRATCH_FIRST)];
    for &(_, bytes) in &chunks {
        alive[1].fetch_add(1, Ordering::Relaxed);
        alive[2].fetch_add(bytes, Ordering::Relaxed);
    }
    give_chunks_to(&mut chunks, &pool, &alive);
    assert!(chunks.is_empty());
    assert_eq!(alive[1].load(Ordering::Relaxed), 1);
    assert_eq!(alive[2].load(Ordering::Relaxed), SCRATCH_FIRST);
    let mut spare = pool.lock().unwrap();
    assert_eq!(spare.bytes, SCRATCH_FIRST);
    assert_eq!(spare.take(SCRATCH_FIRST), Some(2));
    assert_eq!(spare.bytes, 0);
}

#[test]
fn successive_resets_reuse_slots_and_count_only_admitted_chunks() {
    let pool = Mutex::new(Spare::new());
    let alive = [const { AtomicU64::new(0) }; 8];
    let full = SPARE_MOST / SCRATCH_CHUNK;
    let mut chunks = Vec::with_capacity(4);
    let slots = chunks.as_ptr();
    alive[1].store(full + 2, Ordering::Relaxed);
    alive[2].store(SPARE_MOST + 2 * SCRATCH_FIRST, Ordering::Relaxed);
    for n in 0..full - 1 {
        chunks.push((n, SCRATCH_CHUNK));
        give_chunks_to(&mut chunks, &pool, &alive);
        assert!(chunks.is_empty());
        assert_eq!(chunks.as_ptr(), slots);
    }
    // A small return rules out the next full chunk, but leaves space for another small one.
    chunks.extend([(full, SCRATCH_FIRST), (full + 1, SCRATCH_CHUNK), (full + 2, SCRATCH_FIRST)]);
    give_chunks_to(&mut chunks, &pool, &alive);
    assert!(chunks.is_empty());
    assert_eq!(chunks.as_ptr(), slots);
    let kept = SPARE_MOST - SCRATCH_CHUNK + 2 * SCRATCH_FIRST;
    for (i, expected) in [(1, full + 1), (2, kept), (3, full + 1), (4, kept)] {
        assert_eq!(alive[i].load(Ordering::Relaxed), expected);
    }
    let mut spare = pool.lock().unwrap();
    assert_eq!(spare.bytes, kept);
    assert_eq!(spare.take(SCRATCH_CHUNK), Some(full - 2));
    assert_eq!(spare.take(SCRATCH_FIRST), Some(full + 2));
    assert_eq!(spare.take(SCRATCH_FIRST), Some(full));
}

#[test]
fn idle_spares_trim_to_their_floor_only_after_ten_seconds_unused() {
    let pool = Mutex::new(Spare::new());
    let alive = [const { AtomicU64::new(0) }; 8];
    let full = SPARE_MOST / SCRATCH_CHUNK;
    let mut chunks: Vec<_> = (0..full).map(|n| (n, SCRATCH_CHUNK)).collect();
    alive[1].store(full, Ordering::Relaxed);
    alive[2].store(SPARE_MOST, Ordering::Relaxed);
    give_chunks_to(&mut chunks, &pool, &alive);
    pool.lock().unwrap().used_ms = 1_000;
    // Used within the last ten seconds: nothing goes.
    assert!(trim_idle_chunks_in(&pool, &alive, 1_000 + SPARE_IDLE_MS).is_empty());
    assert_eq!(pool.lock().unwrap().bytes, SPARE_MOST);
    // Idle: down to the floor, the oldest chunks first.
    let trimmed = trim_idle_chunks_in(&pool, &alive, 1_001 + SPARE_IDLE_MS);
    let gone = (SPARE_MOST - SPARE_IDLE_KEEP) / SCRATCH_CHUNK;
    assert_eq!(trimmed.iter().map(|c| c.0).collect::<Vec<_>>(), (0..gone).collect::<Vec<_>>());
    let kept = full - gone;
    for (i, expected) in [(1, kept), (2, SPARE_IDLE_KEEP), (3, kept), (4, SPARE_IDLE_KEEP)] {
        assert_eq!(alive[i].load(Ordering::Relaxed), expected);
    }
    let mut spare = pool.lock().unwrap();
    assert_eq!(spare.bytes, SPARE_IDLE_KEEP);
    // At the floor, a later sweep leaves it alone; the newest chunk is still on top.
    assert!(spare.trim_idle(u64::MAX, SPARE_IDLE_KEEP).is_empty());
    assert_eq!(spare.take(SCRATCH_CHUNK), Some(full - 1));
}

#[test]
fn idle_trim_takes_large_spares_before_small_ones() {
    let mut pool = Spare::new();
    let small = (8 << 20) / SCRATCH_FIRST;
    let mut chunks: Vec<_> = (0..small).map(|n| (n, SCRATCH_FIRST)).collect();
    chunks.extend((100..104).map(|n| (n, SCRATCH_CHUNK)));
    pool.give(&mut chunks);
    assert_eq!(pool.bytes, 24 << 20);
    let trimmed = pool.trim_idle(SPARE_IDLE_MS + 1, SPARE_IDLE_KEEP);
    assert_eq!(trimmed, [(100, SCRATCH_CHUNK), (101, SCRATCH_CHUNK)]);
    assert_eq!(pool.bytes, SPARE_IDLE_KEEP);
    // A floor below the large spares takes the rest of them, then small ones, oldest first.
    let trimmed = pool.trim_idle(SPARE_IDLE_MS + 1, 4 << 20);
    let small_gone = (4 << 20) / SCRATCH_FIRST;
    assert_eq!(trimmed.len() as u64, 2 + small_gone);
    assert_eq!(trimmed[..2], [(102, SCRATCH_CHUNK), (103, SCRATCH_CHUNK)]);
    assert_eq!(trimmed[2], (0, SCRATCH_FIRST));
    assert_eq!(pool.bytes, 4 << 20);
    assert!(pool.full.is_empty());
    assert_eq!(pool.take(SCRATCH_FIRST), Some(small - 1));
}

#[test]
fn card_constant_spares_trim_to_eight_mib_when_idle() {
    let mut pool = CardConstPool::new();
    let mut slabs: Vec<_> = (0..CARD_CONST_SPARE_MOST / CARD_CONST_FULL).map(|n| (n, CARD_CONST_FULL)).collect();
    pool.give(&mut slabs);
    assert_eq!(pool.bytes, CARD_CONST_SPARE_MOST);
    pool.used_ms = 50;
    assert!(pool.trim_idle(50 + SPARE_IDLE_MS, CARD_CONST_IDLE_KEEP).is_empty());
    let trimmed = pool.trim_idle(51 + SPARE_IDLE_MS, CARD_CONST_IDLE_KEEP);
    assert_eq!(trimmed.len() as u64, (CARD_CONST_SPARE_MOST - CARD_CONST_IDLE_KEEP) / CARD_CONST_FULL);
    assert_eq!(pool.bytes, CARD_CONST_IDLE_KEEP);
    assert!(spare_idle_trim_asked(None));
    assert!(spare_idle_trim_asked(Some("1")));
    for off in ["0", "off", "FALSE", " no "] {
        assert!(!spare_idle_trim_asked(Some(off)), "{off:?}");
    }
}

#[test]
fn reset_reuses_small_slot_arrays_and_drops_rejections_after_unlocking() {
    use std::sync::{Arc, Weak};

    struct Probe(Weak<Mutex<Spare<Probe>>>);

    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(pool) = self.0.upgrade() {
                assert!(pool.try_lock().is_ok());
            }
        }
    }

    let pool = Arc::new(Mutex::new(Spare::new()));
    let alive = [const { AtomicU64::new(0) }; 8];
    let full = SPARE_MOST / SCRATCH_CHUNK;
    let mut chunks: Vec<_> = (0..=full).map(|_| (Probe(Arc::downgrade(&pool)), SCRATCH_CHUNK)).collect();
    alive[1].store(full + 1, Ordering::Relaxed);
    alive[2].store(SPARE_MOST + SCRATCH_CHUNK, Ordering::Relaxed);
    let mut first = vec![chunks.pop().unwrap()];
    give_chunks_to(&mut first, &pool, &alive);
    assert!(first.is_empty());
    assert_eq!(alive[4].load(Ordering::Relaxed), SCRATCH_CHUNK);
    give_chunks_to(&mut chunks, &pool, &alive);
    assert_eq!(chunks.capacity(), 0);
    let mut small = Vec::with_capacity(4);
    small.push((Probe(Arc::downgrade(&pool)), SCRATCH_FIRST));
    alive[1].fetch_add(1, Ordering::Relaxed);
    alive[2].fetch_add(SCRATCH_FIRST, Ordering::Relaxed);
    give_chunks_to(&mut small, &pool, &alive);
    assert!(small.is_empty());
    assert_eq!(small.capacity(), 4);
    assert_eq!(Arc::weak_count(&pool), full as usize);
    for (i, expected) in [(1, full), (2, SPARE_MOST), (3, full), (4, SPARE_MOST)] {
        assert_eq!(alive[i].load(Ordering::Relaxed), expected);
    }
}

#[test]
fn spare_trim_preserves_lifo_hot_end_skips_pc_chunks_and_keeps_alive_exact() {
    use std::sync::{Arc, Weak};
    struct Probe(usize, bool, Weak<Mutex<Spare<Probe>>>);
    impl Drop for Probe {
        fn drop(&mut self) {
            if let Some(pool) = self.2.upgrade() {
                assert!(pool.try_lock().is_ok());
            }
        }
    }
    let pool = Arc::new(Mutex::new(Spare::with_card(|c: &Probe| c.1)));
    let alive = [const { AtomicU64::new(0) }; 8];
    let mut chunks: Vec<_> = (0..10)
        .map(|i| {
            (
                Probe(i, i != 1 && i != 8, Arc::downgrade(&pool)),
                if i < 7 { SCRATCH_CHUNK } else { SCRATCH_FIRST },
            )
        })
        .collect();
    alive[1].store(10, Ordering::Relaxed);
    alive[2].store(7 * SCRATCH_CHUNK + 3 * SCRATCH_FIRST, Ordering::Relaxed);
    give_chunks_to(&mut chunks, &pool, &alive);
    trim_scratch(&pool, &alive, 45, TrimPressure::Target);
    trim_scratch(&pool, &alive, 90, TrimPressure::Target);
    let pool = pool.lock().unwrap();
    assert_eq!(pool.full.iter().map(|p| p.0).collect::<Vec<_>>(), [1, 3, 4, 5, 6]);
    assert_eq!(pool.first.iter().map(|p| p.0).collect::<Vec<_>>(), [8, 9]);
    assert_eq!(pool.card_bytes, 4 * SCRATCH_CHUNK + SCRATCH_FIRST);
    assert_eq!(pool.bytes, 5 * SCRATCH_CHUNK + 2 * SCRATCH_FIRST);
    for i in [1, 3] {
        assert_eq!(alive[i].load(Ordering::Relaxed), 7);
        assert_eq!(alive[i + 1].load(Ordering::Relaxed), pool.bytes);
    }
}

#[test]
fn pressure_trim_protects_recent_allocations_and_hot_chunks() {
    let mut pool = Spare::with_card(|_: &usize| true);
    pool.give(&mut (0..10).map(|i| (i, SCRATCH_CHUNK)).collect());
    pool.last_alloc_frame[1] = 100;
    assert!(pool.trim(100, TrimPressure::Target).is_empty());
    assert!(pool.trim(145, TrimPressure::Target).is_empty());
    let mut hot: Vec<_> = (0..8).map(|_| (pool.take(SCRATCH_CHUNK).unwrap(), SCRATCH_CHUNK)).collect();
    pool.give(&mut hot);
    assert!(pool.trim(189, TrimPressure::Target).is_empty());
    assert_eq!(pool.trim(190, TrimPressure::Target), [0]);
    assert_eq!(pool.card_bytes, 9 * SCRATCH_CHUNK);
    assert!(pool.trim(191, TrimPressure::Target).is_empty());
}

#[test]
fn pressure_trim_reclaims_two_window_cold_chunks_during_cooldown() {
    let mut pool = Spare::with_card(|_: &usize| true);
    pool.give(&mut (0..10).map(|i| (i, SCRATCH_CHUNK)).collect());
    pool.last_alloc_frame[1] = 100;
    assert!(pool.trim(100, TrimPressure::Target).is_empty());
    assert!(pool.trim(145, TrimPressure::Target).is_empty());
    // Fresh allocation resets cooldown while 4 chunks stayed cold across two windows.
    let mut hot: Vec<_> = (0..6).map(|_| (pool.take(SCRATCH_CHUNK).unwrap(), SCRATCH_CHUNK)).collect();
    pool.give(&mut hot);
    pool.last_alloc_frame[1] = 185;
    assert_eq!(pool.trim(190, TrimPressure::Target), [0, 1, 2]);
    assert_eq!(pool.card_bytes, 7 * SCRATCH_CHUNK);
}

#[test]
fn first_and_full_bin_misses_do_not_block_each_others_trim() {
    let mut pool = Spare::with_card(|_: &usize| true);
    pool.give(&mut (0..6).map(|i| (i, SCRATCH_CHUNK)).collect());
    pool.give(&mut (6..10).map(|i| (i, SCRATCH_FIRST)).collect());
    assert!(pool.trim(45, TrimPressure::Target).is_empty());
    pool.last_alloc_frame[0] = 89;
    assert_eq!(pool.trim(90, TrimPressure::Target), [0, 1]);
    assert_eq!(pool.first, [6, 7, 8, 9]);
    pool.last_alloc_frame = [130, 130];
    assert_eq!(pool.trim(135, TrimPressure::Target), [6, 7, 8]);
    assert_eq!(pool.first, [9]);
    assert_eq!(pool.full, [2, 3, 4, 5]);
}

#[test]
fn tight_budget_caps_spare_admission_at_32_mib() {
    for (tight, cap) in [(true, 32 << 20), (false, SPARE_MOST)] {
        let mut pool = Spare::with_budget(|_: &usize| true, tight);
        let mut returned = (0..25).map(|i| (i, SCRATCH_CHUNK)).collect();
        pool.give(&mut returned);
        assert_eq!(pool.card_bytes, cap);
        assert_eq!(returned.len(), 25 - (cap / SCRATCH_CHUNK) as usize);
        assert!(pool.trim(45, TrimPressure::OverBudget).is_empty());
        // At most four chunks go in a window.
        for window in 2..=(cap / (4 * SCRATCH_CHUNK)) + 1 {
            pool.trim(window * PRESSURE_WINDOW, TrimPressure::OverBudget);
        }
        assert_eq!(pool.card_bytes, 8 << 20);
    }
}

#[test]
fn card_const_surplus_above_16_mib_escapes_cooldown() {
    for (count, expected) in [(16, 0), (17, 8)] {
        let mut pool = CardConstPool::new();
        pool.give(&mut (0..count).map(|i| (i, CARD_CONST_FULL)).collect());
        assert!(pool.trim(45).is_empty());
        pool.last_alloc_frame = 89;
        assert_eq!(pool.trim(90).len(), expected);
        assert_eq!(pool.bytes, (count - expected) as u64 * CARD_CONST_FULL);
    }
}

#[test]
fn spare_demand_requires_two_cold_windows_after_burst_reuse() {
    let mut pool = Spare::with_card(|_: &usize| true);
    pool.give(&mut (0..10).map(|i| (i, SCRATCH_CHUNK)).collect());
    assert!(pool.trim(120, TrimPressure::Calm).is_empty());
    assert!(pool.trim(240, TrimPressure::Calm).is_empty());
    let mut busy: Vec<_> = (0..9).map(|_| (pool.take(SCRATCH_CHUNK).unwrap(), SCRATCH_CHUNK)).collect();
    pool.give(&mut busy);
    assert!(pool.trim(360, TrimPressure::Calm).is_empty());
    assert!(pool.trim(480, TrimPressure::Calm).is_empty());
    assert_eq!(pool.trim(600, TrimPressure::Calm).len(), 4);
}

#[test]
fn exact_refresh_picks_ntsc_rational_rate_for_truncated_gdi_freq() {
    use crate::pacing::Refresh;
    let modes = [
        (3840, 2160, 59_940, 1000),
        (3840, 2160, 60_000, 1001),
        (3840, 2160, 60, 1),
        (3840, 2160, 120_000, 1001),
        (3840, 2160, 120, 1),
    ];
    assert_eq!(
        pick_exact_refresh(3840, 2160, 59, modes.into_iter()),
        Some(Refresh { num: 60_000, den: 1001 })
    );
    assert_eq!(
        pick_exact_refresh(3840, 2160, 60, modes.into_iter()),
        Some(Refresh { num: 60, den: 1 })
    );
    assert_eq!(
        pick_exact_refresh(3840, 2160, 119, modes.into_iter()),
        Some(Refresh { num: 120_000, den: 1001 })
    );
    assert_eq!(
        pick_exact_refresh(3840, 2160, 120, modes.into_iter()),
        Some(Refresh { num: 120, den: 1 })
    );
    assert_eq!(pick_exact_refresh(1920, 1080, 60, modes.into_iter()), None);
}
