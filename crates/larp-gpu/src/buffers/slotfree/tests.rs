use super::*;

struct Waiting {
    slot: u64,
    frame: u64,
    stamp: u64,
}

impl Queue {
    fn drain_ready(&mut self, frame: u64, started: u64, finished: u64, can_stamp: bool, wait: u64)
        -> (Ready, u64, u64)
    {
        if can_stamp {
            self.stamp(frame, started, wait);
        }
        self.drain(frame, finished)
    }

    fn take_ready(&mut self, frame: u64, started: u64, finished: u64, can_stamp: bool, wait: u64)
        -> (Vec<u64>, u64, u64)
    {
        let (ready, early, waited) = self.drain_ready(frame, started, finished, can_stamp, wait);
        (ready.into_iter().flatten().collect(), early, waited)
    }
}

/// The wait under triple buffering.
const W: u64 = frames_for(3);

#[test]
fn worker_wake_covers_multiple_batches_and_never_stamps_new_frees() {
    let q = Returns::new();
    for slot in 1..=3_000 {
        q.push(slot, 1);
    }
    assert!(!q.due(|| unreachable!()));
    q.stamp(1 + W, 100, W);
    assert!(q.detach(1 + W, || 100).0.is_empty());
    assert!(!q.due(|| 100));
    assert!(q.due(|| 101));
    q.push(3_001, 1 + W);
    assert!(!q.due(|| 101), "a wake is already pending");
    let (ready, early, waited) = q.detach(1 + W, || 101);
    assert_eq!((early, waited), (0, 3_000 * W));
    assert!(ready.into_iter().flatten().eq(1..=3_000));
    assert_eq!(q.waiting.load(Acquire), 1);
    assert!(q.detach(10, || 200).0.is_empty());
}

#[test]
fn pending_worker_does_not_disable_emergency_returns() {
    let q = Returns::new();
    for slot in 0..=LIMIT as u64 {
        q.push(slot, 1);
    }
    let (ready, early, _) = q.detach(1, || 0);
    assert!(ready.into_iter().flatten().eq([0]));
    assert_eq!(early, 1);
    assert_eq!(q.waiting.load(Acquire), LIMIT);
}

#[test]
fn delayed_worker_obeys_each_stamp_in_fifo_order() {
    let q = Returns::new();
    q.push(1, 0);
    q.push(2, 1);
    q.stamp(W, 10, W);
    q.push(3, W);
    q.stamp(W + 1, 20, W);
    // The worker slept through two stamp events. Neither the later
    // frame nor its fence can change which frees the first one saw.
    assert!(q.detach(20, || 10).0.is_empty());
    assert!(q.detach(20, || 11).0.into_iter().flatten().eq([1]));
    assert!(!q.due(|| 20));
    assert!(q.due(|| 21));
    assert!(q.detach(20, || 21).0.into_iter().flatten().eq([2]));
    assert_eq!(q.waiting.load(Acquire), 1);
    q.stamp(20, 21, W);
    assert!(q.detach(20, || 21).0.is_empty());
    assert!(q.detach(20, || 22).0.into_iter().flatten().eq([3]));
}

#[test]
fn producers_publish_while_consumer_is_busy_without_losing_or_reordering_frees() {
    let q = Returns::new();
    let held = q.consumer.lock().unwrap();
    std::thread::scope(|scope| {
        for producer in 0..6 {
            let q = &q;
            scope.spawn(move || {
                for sequence in 0..1000 {
                    q.push(producer * 1000 + sequence, 10);
                }
            });
        }
    });
    q.stamp(10 + W, 99, W);
    drop(held);
    let (ready, early, waited) = q.detach(10 + W, || 100);
    let mut next = [0; 6];
    for slot in ready.into_iter().flatten() {
        let index = (slot / 1000) as usize;
        assert_eq!(slot % 1000, next[index]);
        next[index] += 1;
    }
    assert_eq!(next, [1000; 6]);
    assert_eq!((early, waited), (0, 6000 * W));
    assert_eq!(q.waiting.load(Acquire), 0);
}

#[test]
fn grouped_release_keeps_alignment_and_region_in_word_key() {
    let holds = Holds::default();
    let region = 1 << 24;
    for base in [0, 1, region] {
        holds.register(base);
        holds.register(base + 32);
    }
    holds.release([0, 33, region]);
    assert_eq!(holds.count(), 3);
    assert!(holds.contains(32) && holds.contains(1) && holds.contains(region + 32));
}

#[test]
fn grouped_mask_clears_only_registered_bits_across_word_boundaries() {
    let holds = Holds::default();
    for i in 0..130 {
        holds.register(i * 32);
    }
    holds.release([0, 32, 32, 63 * 32, 64 * 32, 65 * 32, 129 * 32, 130 * 32, 0]);
    assert_eq!(holds.count(), 124);
    for i in 0..130 {
        assert_eq!(holds.contains(i * 32), ![0, 1, 63, 64, 65, 129].contains(&i));
    }
}

#[test]
fn wait_frames_follow_the_swap_chain_buffers() {
    assert_eq!(frames_for(2), 4);
    assert_eq!(frames_for(3), 4, "triple buffering waits four frames");
    assert_eq!(frames_for(4), 5);
    assert_eq!(plain_swap_buffers(None), 3);
    assert_eq!(plain_swap_buffers(Some(" 4 ")), 4);
    assert_eq!(plain_swap_buffers(Some("9")), 4);
    assert_eq!(plain_swap_buffers(Some("1")), 2);
    assert_eq!(plain_swap_buffers(Some("x")), 3);
}

#[test]
fn a_reset_waits_for_the_card_but_not_forever() {
    assert!(idle_within(Duration::ZERO, || true));
    let mut asked = 0;
    assert!(idle_within(Duration::from_secs(10), || {
        asked += 1;
        asked == 3
    }));
    assert_eq!(asked, 3);
    assert!(!idle_within(Duration::from_millis(3), || false));
}

#[test]
fn stamps_wait_for_submissions_queued_ahead() {
    // Idle line: stamp. Busy line off the worker: no stamp (queued
    // submissions are not counted by `started` yet). On the worker: the
    // calls queued before the running one have all run.
    assert!(stamp_allowed(false, || panic!("not asked when idle")));
    assert!(!stamp_allowed(true, || false));
    assert!(stamp_allowed(true, || true));
    // A test thread is not the worker.
    assert!(!on_submit_worker());
    let named = std::thread::Builder::new().name(SUBMIT_AHEAD_THREAD.into()).spawn(on_submit_worker).unwrap();
    assert!(named.join().unwrap());
}

#[test]
fn defer_never_stamps_and_a_stamp_never_frees_in_its_own_call() {
    let mut queue = Queue::new();
    queue.push(0x40, 1);
    // A quick card (`finished == started`), well past the wait: the
    // free-side call (`can_stamp == false`) neither stamps nor pushes.
    for _ in 0..3 {
        assert!(queue.take_ready(1 + 10 * W, 7, 7, false, W).0.is_empty());
        assert_eq!(queue.entries[0].stamp, 0);
        assert_eq!(queue.stamped, 0);
    }
    // Submit-ahead busy (`send` with `may_stamp() == false`): the same.
    assert!(queue.take_ready(1 + 10 * W, 8, 8, false, W).0.is_empty());
    // The submission's call stamps the one being submitted, past
    // everything finished, so not in that call...
    assert!(queue.take_ready(1 + 10 * W, 8, 8, true, W).0.is_empty());
    assert_eq!(queue.entries[0].stamp, 9);
    // ...nor by a free while 9 runs...
    assert!(queue.take_ready(1 + 10 * W, 9, 8, false, W).0.is_empty());
    // ...but by a free (or a submission) once it has finished.
    assert_eq!(queue.take_ready(1 + 10 * W, 9, 9, false, W).0, [0x40]);
    assert!(queue.entries.is_empty());
    assert_eq!(queue.stamped, 0);
}

#[test]
fn triple_buffering_holds_slots_for_four_frames() {
    let mut queue = Queue::new();
    queue.push(0x80, 10);
    for frame in 10..10 + W {
        assert!(queue.take_ready(frame, 100, 100, true, W).0.is_empty());
        assert_eq!(queue.entries[0].stamp, 0, "frame {frame}: stamped before {W} frames");
    }
    assert!(queue.take_ready(10 + W, 100, 100, true, W).0.is_empty());
    assert_eq!(queue.entries[0].stamp, 101);
    assert_eq!(queue.take_ready(10 + W, 101, 101, true, W).0, [0x80]);
}

#[test]
fn cleared_record_stays_held_on_another_thread_until_the_return() {
    let holds = Holds::default();
    let mut words = [1_u32; 8];
    let slot = words.as_mut_ptr() as u64;
    let ready = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            ready.wait();
            assert_eq!(crate::descriptor::read_record::<3>(slot), [0, 1, 1]);
            assert!(holds.contains(slot));
        });
        clear_record(slot, Some(&holds));
        ready.wait();
    });
    holds.release([slot]);
    assert!(!holds.contains(slot));
    assert_eq!(words[0], 0);
}

#[test]
fn forced_return_releases_only_the_oldest_held_slot() {
    let holds = Holds::default();
    let mut queue = Queue::new();
    for slot in 1..=LIMIT as u64 + 1 {
        queue.push(slot, 1);
    }
    holds.register(1);
    holds.register(2);
    let (ready, early, _) = queue.take_ready(1, 0, 0, true, W);
    assert_eq!(early, 1);
    assert_eq!(ready, [1]);
    holds.release(ready);
    assert!(!holds.contains(1));
    assert!(holds.contains(2));
}

#[test]
fn held_views_survive_the_frame_and_submission_gates_until_reuse() {
    let holds = Holds::default();
    let mut queue = Queue::new();
    for (slot, frame) in [(32, 1), (64, 2)] {
        holds.register(slot);
        assert!(holds.contains(slot));
        queue.push(slot, frame);
    }
    // Frame 4 < 1 + W: no stamp, whatever has finished.
    assert!(queue.take_ready(W, 9, 9, true, W).0.is_empty());
    // Frame 5: 32 is stamped 11 (the submission after the last started),
    // past every finished one: not pushed in the call that stamps it.
    assert!(queue.take_ready(W + 1, 10, 10, true, W).0.is_empty());
    assert_eq!(queue.entries[0].stamp, 11);
    assert!(queue.take_ready(W + 1, 11, 10, true, W).0.is_empty());
    assert!(holds.contains(32));
    let ready = queue.take_ready(W + 1, 11, 11, true, W).0;
    assert_eq!(ready, [32]);
    holds.release(ready);
    assert!(!holds.contains(32));
    assert!(holds.contains(64));
    holds.register(32);
    // 64 stamped 12 at frame 6, pushed once 12 finishes.
    assert!(queue.take_ready(W + 2, 11, 11, true, W).0.is_empty());
    holds.release(queue.take_ready(W + 2, 12, 12, true, W).0);
    assert!(!holds.contains(64));
    assert!(holds.contains(32));
    holds.release([32]);
    assert!(!holds.contains(32));
}

#[test]
fn concurrent_free_lookup_and_drain_share_bitmap_words() {
    let holds = Holds::default();
    let queue = Mutex::new(Queue::new());
    let slots = |lane: u64| (0..1_500_u64).map(move |i| 0x1000 + (3 * i + lane) * 32);
    for slot in slots(0) {
        holds.register(slot);
        queue.lock().unwrap().push(slot, 1);
    }
    assert!(queue.lock().unwrap().drain_ready(W + 1, 7, 7, true, W).0.is_empty());
    for slot in slots(1) {
        holds.register(slot);
    }
    let start = std::sync::Barrier::new(3);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for slot in slots(2) {
                holds.register(slot);
                queue.lock().unwrap().push(slot, W + 1);
                assert!(holds.contains(slot));
            }
        });
        scope.spawn(|| {
            start.wait();
            for slot in slots(1) {
                assert!(holds.contains(slot));
                assert!(!holds.contains(slot + 1));
            }
        });
        start.wait();
        let (ready, early, waited) = queue.lock().unwrap().drain_ready(W + 1, 8, 8, true, W);
        assert_eq!((ready.len(), early, waited), (1, 0, 1_500 * W));
        assert!(ready[0].iter().copied().eq(slots(0)));
        assert!(ready[0].iter().all(|&slot| holds.contains(slot)));
        holds.release(ready.into_iter().flatten());
    });
    assert!(slots(0).all(|slot| !holds.contains(slot)));
    assert!(slots(1).chain(slots(2)).all(|slot| holds.contains(slot)));
    let mut queue = queue.into_inner().unwrap();
    assert_eq!(queue.len, 1_500);
    assert!(queue.drain_ready(2 * W + 1, 8, 8, true, W).0.is_empty());
    let ready = queue.drain_ready(2 * W + 1, 9, 9, false, W).0;
    assert!(ready.iter().flatten().copied().eq(slots(2)));
    holds.release(ready.into_iter().flatten());
    holds.release(slots(1));
    assert_eq!(holds.count(), 0);
}

#[test]
fn concurrent_registration_distinguishes_regions_and_alignment() {
    let holds = Holds::default();
    let slots = [32, 33, 32 + (1 << 24), 32 + (1 << 40)];
    assert!(!holds.contains(32));
    assert!(holds.first.get().is_none());
    std::thread::scope(|scope| {
        for slot in &slots {
            scope.spawn(|| holds.register(*slot));
        }
    });
    for (i, slot) in slots.into_iter().enumerate() {
        assert!(holds.contains(slot));
        holds.release([slot]);
        assert!(slots[..=i].iter().all(|&s| !holds.contains(s)));
    }
    assert_eq!(holds.count(), 0);
}

fn ref_take_ready(
    q: &mut VecDeque<Waiting>,
    frame: u64,
    started: u64,
    finished: u64,
) -> (Vec<u64>, u64, u64) {
    if q.is_empty() {
        return (Vec::new(), 0, 0);
    }
    for w in q.iter_mut() {
        if w.stamp != 0 {
            continue;
        }
        if frame < w.frame.saturating_add(W) {
            break;
        }
        w.stamp = started + 1;
    }
    let mut ready = Vec::new();
    let mut early = 0u64;
    let mut waited_frames = 0u64;
    while let Some(w) = q.front() {
        let over = q.len() > LIMIT;
        if !over && (w.stamp == 0 || finished < w.stamp) {
            break;
        }
        early += u64::from(over && (w.stamp == 0 || finished < w.stamp));
        waited_frames += frame.saturating_sub(w.frame);
        ready.push(w.slot);
        q.pop_front();
    }
    (ready, early, waited_frames)
}

#[test]
fn queue_stamp_cursor_matches_full_scan_and_limit_eviction() {
    let mut fast = Queue::new();
    let mut reference: VecDeque<Waiting> = VecDeque::new();
    let mut slot = 0x1000u64;
    let mut frame = 1u64;
    let mut started = 1u64;
    let mut finished = 0u64;

    let check_invariant = |q: &Queue, r: &VecDeque<Waiting>| {
        assert_eq!(q.len, r.len());
        assert!(q.stamped <= q.entries.len());
        let mut expected = r.iter();
        for (i, batch) in q.entries.iter().enumerate() {
            assert_eq!(batch.stamp != 0, i < q.stamped);
            for &slot in &batch.slots {
                let b = expected.next().unwrap();
                assert_eq!((slot, batch.frame, batch.stamp), (b.slot, b.frame, b.stamp));
            }
        }
        assert!(expected.next().is_none());
    };

    // Steady-state frames with staggered submissions & finishes.
    for step in 0..400u64 {
        if step % 20 == 0 {
            frame += 1;
        }
        if step % 7 == 0 {
            started += 1;
        }
        if step % 11 == 0 && finished < started {
            finished += 1;
        }
        for _ in 0..5 {
            slot += 0x20;
            fast.push(slot, frame);
            reference.push_back(Waiting { slot, frame, stamp: 0 });
            let got = fast.take_ready(frame, started, finished, true, W);
            let exp = ref_take_ready(&mut reference, frame, started, finished);
            assert_eq!(got, exp);
            check_invariant(&fast, &reference);
        }
    }

    // Drain everything.
    frame += W + 1;
    started += 1;
    // Stamped `started + 1` in this call: drained by the next one.
    let got = fast.take_ready(frame, started, finished, true, W);
    let exp = ref_take_ready(&mut reference, frame, started, finished);
    assert_eq!(got, exp);
    started += 1;
    finished = started;
    let got = fast.take_ready(frame, started, finished, true, W);
    let exp = ref_take_ready(&mut reference, frame, started, finished);
    assert_eq!(got, exp);
    assert!(fast.entries.is_empty());
    assert_eq!(fast.stamped, 0);

    // Exceed LIMIT while stamped == 0 (all unstamped -> early eviction must not underflow stamped).
    for _ in 0..=LIMIT + 10 {
        slot += 0x20;
        fast.push(slot, frame);
        reference.push_back(Waiting { slot, frame, stamp: 0 });
    }
    let got = fast.take_ready(frame, started, finished, true, W);
    let exp = ref_take_ready(&mut reference, frame, started, finished);
    assert_eq!(got, exp);
    assert_eq!(got.1, 11);
    assert_eq!(fast.stamped, 0);
    check_invariant(&fast, &reference);

    // Exceed LIMIT with a mix of stamped (unfinished) and unstamped entries.
    frame += W;
    started += 10;
    let got = fast.take_ready(frame, started, finished, true, W);
    let exp = ref_take_ready(&mut reference, frame, started, finished);
    assert_eq!(got, exp);
    assert_eq!(fast.stamped, fast.entries.len());
    let stamped_batches = fast.stamped;
    check_invariant(&fast, &reference);
    for _ in 0..5 {
        slot += 0x20;
        fast.push(slot, frame);
        reference.push_back(Waiting { slot, frame, stamp: 0 });
    }
    let got = fast.take_ready(frame, started, finished, true, W);
    let exp = ref_take_ready(&mut reference, frame, started, finished);
    assert_eq!(got, exp);
    assert_eq!(got.1, 5);
    // Both the first and last stamped batches are partial after eviction.
    assert_eq!(fast.stamped, stamped_batches);
    check_invariant(&fast, &reference);
}

#[test]
#[ignore = "benchmark"]
fn benchmark_slotfree_batch() {
    use std::time::Instant;

    let queue = Returns::new();
    let holds = Holds::default();
    let mut samples = Vec::new();
    for frame in 1..=205 {
        let start = Instant::now();
        for i in 0..1_500 {
            let slot = ((frame % 8) * 1_500 + i) * 32;
            holds.register(slot);
            queue.push(slot, frame);
            std::hint::black_box(holds.contains(slot));
        }
        queue.stamp(frame, frame, W);
        let ready = queue.detach(frame, || frame).0;
        holds.release(ready.into_iter().flatten());
        if frame > 5 {
            samples.push(start.elapsed());
        }
    }
    samples.sort_unstable();
    eprintln!("1,500 registrations, lookups, enqueues and returns: median {:?}, p99 {:?}",
        samples[100], samples[197]);
}
