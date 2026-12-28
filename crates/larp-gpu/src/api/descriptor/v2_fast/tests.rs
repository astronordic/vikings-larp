use super::*;
use std::sync::{
    Barrier,
    atomic::{AtomicBool, Ordering::AcqRel},
};

#[test]
fn zero_runs_match_first_fit_even_in_fragmented_words() {
    let mut bits = 0x5555_5555_5555_5555u64;
    for _ in 0..256 {
        for word in [bits, bits & (bits >> 1), 0, u64::MAX, 1, 1 << 63] {
            for n in 1..=64 {
                let expected = (0..=64 - n).find(|&i| word & (low_bits(n) << i) == 0);
                assert_eq!(zero_run(word, n), expected, "{word:x}, {n}");
            }
        }
        bits = bits.wrapping_mul(6364136223846793005).wrapping_add(1);
    }
}

#[test]
fn atomic_slot_pool_8thread_no_duplicates_and_exact_reclaim() {
    let total = 2048 + 13;
    let pool = AtomicSlotPool::new(total);
    let live: Vec<_> = (0..total).map(|_| AtomicBool::new(false)).collect();
    let barrier = Barrier::new(8);
    std::thread::scope(|scope| {
        for worker in 0..8 {
            let (pool, live, barrier) = (&pool, &live, &barrier);
            scope.spawn(move || {
                barrier.wait();
                for turn in 0..512 {
                    let n = [1, 16, 64, 128][(turn + worker) % 4];
                    let at = (0..1000)
                        .find_map(|_| {
                            let found = pool.alloc(n);
                            if found.is_none() {
                                std::thread::yield_now();
                            }
                            found
                        })
                        .expect("room for all eight owners");
                    assert!(at + n <= total);
                    let mark = |slot: u32| (slot as usize + worker + turn).is_multiple_of(3);
                    for slot in at..at + n {
                        assert!(!live[slot as usize].swap(true, AcqRel), "overlap at {slot}");
                        assert!(!pool.is_kept(slot));
                        if mark(slot) {
                            pool.mark_kept(slot);
                        }
                    }

                    let mut next = (at..at + n).filter(|&slot| mark(slot));
                    for slot in at..at + n {
                        assert!(live[slot as usize].swap(false, AcqRel));
                    }
                    let freed = pool.release_with(at, n, |slot| {
                        assert_eq!(next.next(), Some(slot));
                        assert!(pool.is_kept(slot));
                        assert_ne!(
                            pool.bits[(slot / 64) as usize].load(Acquire) & (1 << (slot % 64)),
                            0
                        );
                    });
                    assert_eq!(freed, n);
                    assert_eq!(next.next(), None);
                }
            });
        }
    });
    assert!(live.iter().all(|slot| !slot.load(Relaxed)));
    assert_eq!(pool.free(), total);
    assert_eq!(pool.alloc(total), Some(0));
    assert_eq!(pool.alloc(1), None);
    assert_eq!(
        pool.release_with(0, u32::MAX, |_| panic!("stale kept bit")),
        total
    );
    assert_eq!(pool.release_with(0, total, |_| panic!("already free")), 0);
    assert_eq!(pool.free(), total);

    let short = AtomicSlotPool::new(70);
    assert!(short.reserve(1));
    assert_eq!(
        short.alloc(64),
        Some(1),
        "64 slots across the word boundary"
    );
    assert_eq!(short.alloc(16), None, "the last word is padded");
    short.mark_kept(2);
    short.clear_kept(2);
    assert_eq!(
        short.release_with(1, 64, |_| panic!("cleared kept bit")),
        64
    );

    // Small runs pack from the top, large ones take free words from
    // the bottom, so neither splits the other's room.
    let split = AtomicSlotPool::new(64 * 8);
    assert_eq!(
        split.alloc(8),
        Some(7 * 64),
        "a small run opens the highest free word"
    );
    assert_eq!(
        split.alloc(16),
        Some(7 * 64 + 8),
        "and the next packs beside it"
    );
    assert_eq!(split.alloc(42), Some(0), "a bundle starts at the bottom");
    assert_eq!(split.alloc(130), Some(42), "the next lies beside it");
    assert_eq!(split.alloc(1), Some(7 * 64 + 24));
    assert_eq!(split.release_with(7 * 64, 8, |_| {}), 8);
    assert_eq!(
        split.alloc(4),
        Some(7 * 64),
        "a hole of a word in use is filled first"
    );
}

/// A long session's lists: single batches (1, 8, 16 slots) and promoted
/// table bundles (33..=64) held until their list retires a few frames
/// on, a few of each held for hundreds of frames, kept at `free_pct`%
/// of the slots free. Each frame also asks for every bundle of 42..=64.
/// The bundles refused and asked for.
fn churn(cap: u32, free_pct: u32, frames: u32) -> (u32, u32) {
    let pool = AtomicSlotPool::new(cap);
    assert!(pool.reserve(1));
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rand = move |m: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % m
    };
    let floor = cap / 100 * free_pct;
    let mut held: Vec<(u32, u32, u32)> = Vec::new();
    let (mut refused, mut asked) = (0u32, 0u32);
    for frame in 0..frames {
        held.retain(|&(retire, at, n)| {
            if retire > frame {
                return true;
            }
            assert_eq!(pool.release_with(at, n, |_| {}), n);
            false
        });
        while pool.free() > floor {
            let small = rand(10) < 7;
            let n = if small {
                [1, 8, 16][rand(3) as usize]
            } else {
                [33, 42, 48, 64][rand(4) as usize]
            };
            let long = rand(1000) < if small { 15 } else { 5 };
            let life = if long { 100 + rand(700) } else { 1 + rand(3) } as u32;
            asked += u32::from(!small);
            match pool.alloc(n) {
                Some(at) => held.push((frame + life, at, n)),
                None => {
                    refused += u32::from(!small);
                    break;
                }
            }
        }
        for n in 42..=64 {
            asked += 1;
            match pool.alloc(n) {
                Some(at) => assert_eq!(pool.release_with(at, n, |_| {}), n),
                None => refused += 1,
            }
        }
    }
    for &(_, at, n) in &held {
        assert_eq!(pool.release_with(at, n, |_| {}), n);
    }
    assert_eq!(pool.free(), cap - 1);
    (refused, asked)
}

/// The support bundle's refusal, `n=42 free=36750 capacity=130816`
/// (28% free): mixed first fit let long-held small runs split every
/// word (3,528 of 142k bundles refused at 28% of 32Ki free). With small
/// runs kept to words of their own none is refused there, and at 24%
/// free fewer than one in a thousand.
#[test]
fn atomic_slot_pool_mixed_lifetimes_never_strand_a_bundle_run() {
    for cap in [130_816, 32 * 1024] {
        let (refused, asked) = churn(cap, 28, 1200);
        assert_eq!(
            refused, 0,
            "{refused} of {asked} bundles refused at 28% of {cap} free"
        );
    }
    let (refused, asked) = churn(32 * 1024, 24, 1500);
    assert!(
        refused * 1000 < asked,
        "{refused} of {asked} bundles refused at 24% free"
    );
}

#[test]
fn change_readers_keep_a_full_window_while_the_writer_is_locked() {
    let rings = ChangeRings::new(4);
    assert_eq!(rings.all.changes_in(0, 0), Some(vec![]));
    assert!(!rings.all.met_since(0, (0, 1), 0));
    assert!(rings.all.slots.get().is_none());
    for i in 0..4 {
        rings.push(i, i + 1, i % 2 == 0);
    }
    {
        let _writer = rings.writer.0.lock().unwrap();
        assert_eq!(rings.all.seq(), 4);
        assert_eq!(rings.buffers.seq(), 2);
        assert_eq!(rings.all.changes_in(0, 4), Some(vec![(3, 4), (2, 3), (1, 2), (0, 1)]));
        assert_eq!(rings.all.changes_in(3, 5), None);
        assert!(!rings.all.met_since(0, (4, 5), 4));
        assert!(rings.all.met_since(0, (0, 1), 4));
        if env_enabled() {
            assert_eq!(rings.buffers.changes_in(0, 2), Some(vec![(2, 3), (0, 1)]));
        } else {
            assert!(rings.buffers.slots.get().is_none());
        }
    }
    rings.push(4, 5, false);
    assert_eq!(rings.all.changes_in(0, 1), None);
    assert_eq!(rings.all.changes_in(1, 3), Some(vec![(2, 3), (1, 2)]));
    assert!(rings.all.met_since(0, (5, 6), u64::MAX));
}

#[test]
fn atomic_change_ring_8thread_no_missed_overlap_and_wrap_conservative() {
    let rings = ChangeRings::new(CHANGE_RING_CAP);
    let ring = &rings.all;
    let stamp = ring.seq();
    assert!(!ring.met_since(stamp, (0, 8), u64::MAX));
    assert_eq!(rings.push(0, 8, false), stamp + 1);
    assert_eq!(rings.push(16, 24, false), stamp + 2);
    assert!(!ring.met_since(stamp, (8, 16), u64::MAX));
    assert_eq!(
        ring.changes_in(stamp, stamp + 2),
        Some(vec![(16, 24), (0, 8)])
    );

    let barrier = Barrier::new(10);
    std::thread::scope(|scope| {
        for writer in 0..2 {
            let (rings, barrier) = (&rings, &barrier);
            scope.spawn(move || {
                barrier.wait();
                for i in 0..CHANGE_RING_CAP as u64 {
                    let start = (i * 2 + writer + 2) * 16;
                    rings.push(start, start + 8, true);
                }
            });
        }
        for _ in 0..8 {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..2048 {
                    assert!(ring.met_since(stamp, (1, 2), u64::MAX));
                    let head = ring.seq();
                    if let Some(changes) = ring.changes_in(head - 1, head) {
                        let [(start, end)] = changes[..] else {
                            panic!("one change per sequence")
                        };
                        assert_eq!(start % 16, 0);
                        assert_eq!(end, start + 8);
                        assert!(ring.met_since(head - 1, (start, end), u64::MAX));
                    }
                }
            });
        }
    });
    assert_eq!(rings.counts(), (2 + 2 * CHANGE_RING_CAP as u64, 2 * CHANGE_RING_CAP as u64));
    if env_enabled() {
        let head = ring.seq();
        let after = head - CHANGE_RING_CAP as u64;
        let shared = ring.changes_in(after, head).unwrap();
        assert_eq!(rings.buffers.changes_in(after - 2, head - 2), Some(shared));
    }
    assert!(ring.met_since(stamp, (u64::MAX - 1, u64::MAX), u64::MAX));
    assert_eq!(ring.changes_in(stamp, ring.seq()), None);
    assert_eq!(ring.changes_in(stamp, stamp + 1), None);
}

#[test]
fn atomic_change_ring_with_capacity_retains_streaming_bursts() {
    let rings = ChangeRings::new(1 << 14);
    let ring = &rings.all;
    let before = ring.seq();
    for i in 0..8192u64 {
        let start = (i + 1) * 64;
        rings.push(start, start + 32, false);
    }
    let after = ring.seq();
    let changes = ring
        .changes_in(before, after)
        .expect("burst within configured capacity must not overflow");
    assert_eq!(changes.len(), 8192);
    assert!(!ring.met_since(before, (0, 64), u64::MAX));
    assert!(ring.met_since(before, (64 * 4000, 64 * 4000 + 4), u64::MAX));
}
