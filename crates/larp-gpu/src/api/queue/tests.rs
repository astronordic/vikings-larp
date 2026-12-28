use super::*;

fn watch_until_hit(
    flips_after: std::time::Duration,
    nap: std::time::Duration,
) -> (Watched, std::time::Duration, u32) {
    let start = std::time::Instant::now();
    let hits = std::cell::Cell::new(0u32);
    let watched = watch_stand(
        || start.elapsed() >= flips_after,
        || hits.get() == 0,
        || hits.set(hits.get() + 1),
        SPIN_BUDGET,
        nap,
        std::thread::sleep,
    );
    (watched, start.elapsed(), hits.get())
}

#[test]
fn non_spinning_watch_checks_on_wake_and_sleeps_only_for_unmet_values() {
    let done = std::cell::Cell::new(false);
    let naps = std::cell::Cell::new(0);
    for expected in [0, 2] {
        done.set(false);
        naps.set(0);
        watch_stand(
            || naps.get() == expected,
            || !done.get(),
            || done.set(true),
            std::time::Duration::ZERO,
            VALUE_WATCH,
            |d| {
                assert_eq!(d, VALUE_WATCH);
                naps.set(naps.get() + 1);
                assert!(naps.get() <= expected);
            },
        );
        assert_eq!(naps.get(), expected);
    }
}

#[test]
fn fast_value_watch_sees_a_value_stored_within_the_spin_budget_without_sleeping() {
    let (watched, took, hits) =
        watch_until_hit(std::time::Duration::from_micros(30), std::time::Duration::from_millis(50));
    assert_eq!(hits, 1);
    assert!(took < std::time::Duration::from_millis(5), "took {took:?}");
    assert!(watched.spin_hits >= 1, "{watched:?}");
    assert_eq!(watched.sleep_hits, 0, "{watched:?}");
    assert!((20..5000).contains(&watched.wait_us), "{watched:?}");
}

#[test]
fn fast_value_watch_falls_back_to_sleeping_once_the_spin_budget_is_spent() {
    let (watched, took, hits) = watch_until_hit(std::time::Duration::from_millis(3), VALUE_WATCH);
    assert_eq!(hits, 1);
    assert!(took >= std::time::Duration::from_millis(3), "took {took:?}");
    assert_eq!(watched.spin_hits, 0, "{watched:?}");
    assert_eq!(watched.sleep_hits, 1, "{watched:?}");
    assert!(watched.wait_us >= 2900, "{watched:?}");
}

#[test]
fn fast_value_watch_naps_between_looks_that_stay_met() {
    let nap = std::time::Duration::from_millis(5);
    let start = std::time::Instant::now();
    let hits = std::cell::Cell::new(0u32);
    let watched =
        watch_stand(|| true, || hits.get() < 3, || hits.set(hits.get() + 1), SPIN_BUDGET, nap, std::thread::sleep);
    let took = start.elapsed();
    assert_eq!(hits.get(), 3);
    assert!(took >= nap * 2, "took {took:?}");
    assert_eq!(watched.spin_hits + watched.sleep_hits, 3, "{watched:?}");
}

#[test]
fn fast_value_watch_stops_when_no_queue_stands() {
    let looks = std::cell::Cell::new(0u32);
    let watched = watch_stand(
        || {
            looks.set(looks.get() + 1);
            false
        },
        || looks.get() < 10,
        || unreachable!(),
        SPIN_BUDGET,
        VALUE_WATCH,
        std::thread::sleep,
    );
    assert_eq!(looks.get(), 10);
    assert_eq!(watched, Watched::default());
}

/// A held wait and a held signal keep a reference of their own to their
/// fence (#3033): the title may release its last one first. Draining
/// drops it; so does releasing the queue that still holds them.
#[test]
fn queued_wait_and_signal_retain_fence_until_drained_or_queue_released() {
    let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let make_fence = |initial: u64| -> This {
        let mut out: This = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), initial, 0, &crate::fence::FENCE_IIDS[0], &mut out),
            S_OK
        );
        out
    };
    let make_queue = || -> This {
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let mut q: This = std::ptr::null();
        assert_eq!(create(std::ptr::null(), &raw const desc, &QUEUE_IIDS[0], &mut q), S_OK);
        q
    };
    let release_com = |obj: This| -> u32 {
        // SAFETY: a live object of ours; slot 2 of its table is Release.
        let rel: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*(*obj).table().add(2)) };
        rel(obj)
    };
    let refs = |obj: This| -> u32 {
        object::add_ref(obj);
        release_com(obj)
    };

    let (q, gate, signalled) = (make_queue(), make_fence(0), make_fence(0));
    assert_eq!(refs(gate), 1);
    assert_eq!(wait(q, gate, 1), S_OK);
    assert_eq!(refs(gate), 2, "a held wait retains its fence");
    assert_eq!(signal(q, signalled, 3), S_OK);
    assert_eq!(refs(signalled), 2, "a held signal retains its fence");

    // The title lets its own reference go while the wait is held: the
    // fence lives until the wait is drained.
    assert_eq!(release_com(gate), 1);
    assert_eq!(crate::fence::value(gate), 0);

    crate::fence::set(gate, 1);
    release_held(false, Releaser::Fence);
    assert_eq!(crate::fence::value(signalled), 3);
    assert_eq!(refs(signalled), 1, "a drained signal drops its reference");
    assert!(lock(&queue(q).held).is_empty());
    assert_eq!(release_com(signalled), 0);
    assert_eq!(release_com(q), 0);

    // The inline submit-ahead variants must own both references until
    // the worker transfers them to the held queue, in FIFO order.
    let (q, gate, signalled) = (make_queue(), make_fence(0), make_fence(0));
    let wait_call = FenceCall::Wait(q as usize, crate::fence::FenceRef::retain(gate), 1);
    let signal_call = FenceCall::Signal(q as usize, crate::fence::FenceRef::retain(signalled), 7);
    assert_eq!(release_com(gate), 1);
    if crate::submitahead::on() {
        crate::submitahead::push_fence(wait_call);
        crate::submitahead::push_fence(signal_call);
        crate::submitahead::drain(crate::submitahead::Drain::Other);
    } else {
        wait_call.run();
        signal_call.run();
    }
    assert_eq!(crate::fence::value(signalled), 0);
    assert_eq!(refs(signalled), 2);
    crate::fence::set(gate, 1);
    release_held(false, Releaser::Fence);
    assert_eq!(crate::fence::value(signalled), 7);
    assert_eq!(release_com(signalled), 0);
    assert_eq!(release_com(q), 0);

    // A queue released with a wait still held drops the fence's reference.
    let (q, gate) = (make_queue(), make_fence(0));
    assert_eq!(wait(q, gate, 1), S_OK);
    assert_eq!(refs(gate), 2);
    assert_eq!(release_com(q), 0);
    assert_eq!(refs(gate), 1, "releasing the queue drops held fence references");
    assert_eq!(release_com(gate), 0);
}

#[test]
fn held_send_allows_appends_without_exposing_an_empty_queue_or_reordering() {
    for earlier in [false, true] {
        let gate = std::sync::Mutex::new(VecDeque::new());
        let mut held = lock(&gate);
        if earlier {
            held.push_back(Held::Run(Vec::new(), Vec::new(), [1, 0]));
        }
        let mut held = while_sending(&gate, held, || {
            let mut producer = gate.try_lock().expect("a submission must not block producers");
            assert!(matches!(producer.front(), Some(Held::Sending)));
            producer.push_back(Held::Run(Vec::new(), Vec::new(), [2, 0]));
        });
        if earlier {
            assert!(matches!(held.pop_front(), Some(Held::Run(_, _, [1, 0]))));
        }
        assert!(matches!(held.pop_front(), Some(Held::Run(_, _, [2, 0]))));
        assert!(held.is_empty());
    }
}

#[test]
fn joinable_takes_runs_past_waits_met_in_memory_only() {
    use Look::*;
    let run = |lists| Run { lists, clear: true };
    // Straight behind, and past met waits.
    assert_eq!(joinable([run(3)].into_iter(), 2, 256), Some(0));
    assert_eq!(joinable([Met, Met, run(3), Unmet].into_iter(), 2, 256), Some(2));
    // An unmet wait, a fence wait or a signal is an order point.
    assert_eq!(joinable([Met, Unmet, run(3)].into_iter(), 2, 256), None);
    assert_eq!(joinable([Other, run(3)].into_iter(), 2, 256), None);
    assert_eq!(joinable([Met, Other, run(3)].into_iter(), 2, 256), None);
    // A run behind a mark of a host queue keeps its own submission.
    assert_eq!(joinable([Met, Run { lists: 1, clear: false }].into_iter(), 2, 256), None);
    // Nothing behind, or only waits.
    assert_eq!(joinable([].into_iter(), 2, 256), None);
    assert_eq!(joinable([Met, Met].into_iter(), 2, 256), None);
    // The cap on list places.
    assert_eq!(joinable([run(4)].into_iter(), 4, 8), Some(0));
    assert_eq!(joinable([run(5)].into_iter(), 4, 8), None);
}

#[test]
fn joinable_reads_memory_only_up_to_the_run_it_finds() {
    let looked = std::cell::Cell::new(0);
    let behind = [Look::Met, Look::Run { lists: 1, clear: true }, Look::Met, Look::Unmet]
        .into_iter()
        .inspect(|_| looked.set(looked.get() + 1));
    assert_eq!(joinable(behind, 1, 256), Some(1));
    assert_eq!(looked.get(), 2);
}

#[test]
fn join_moves_the_later_runs_places_past_the_earlier_lists() {
    // A run whose order repeats a list and puts a prepass first.
    let (mut lists, mut order) = (vec!['a', 'b'], vec![1, 0, 1]);
    join(&mut lists, &mut order, vec!['c', 'd', 'e'], vec![2, 0, 1]);
    assert_eq!(lists, ['a', 'b', 'c', 'd', 'e']);
    assert_eq!(order, [1, 0, 1, 4, 2, 3]);
    assert_eq!(order.iter().map(|&i| lists[i]).collect::<String>(), "babecd");
    let (mut lists, mut order) = (Vec::<u8>::new(), Vec::new());
    join(&mut lists, &mut order, vec![7], vec![0]);
    assert_eq!((lists, order), (vec![7], vec![0]));
}

#[test]
fn producers_keep_the_newest_signal_per_fence_and_drop_the_oldest_fence() {
    let mut p = Vec::new();
    note_in(&mut p, 10, 0, 2);
    note_in(&mut p, 20, 1, 2);
    note_in(&mut p, 10, 1, 2);
    assert_eq!(p, [(20, 1), (10, 1)]);
    note_in(&mut p, 30, 0, 2);
    assert_eq!(p, [(10, 1), (30, 0)]);
    note_in(&mut p, 30, 1, 2);
    assert_eq!(p, [(10, 1), (30, 1)]);
}

/// A title fence wait a queue stands at is timed when it passes, and
/// filed by the host queue of the title queue that signalled the fence.
#[test]
fn fence_waits_stood_at_are_counted_by_the_signalling_host_queue() {
    use crate::queues::{COMPUTE, GRAPHICS};
    let _guard = QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let make_fence = || -> This {
        let mut out: This = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut out), S_OK);
        out
    };
    let make_queue = |kind: u32| -> This {
        let desc = QueueDesc { kind, priority: 0, flags: 0, nodes: 0 };
        let mut q: This = std::ptr::null();
        assert_eq!(create(std::ptr::null(), &raw const desc, &QUEUE_IIDS[0], &mut q), S_OK);
        q
    };
    let release_com = |obj: This| -> u32 {
        // SAFETY: a live object of ours; slot 2 of its table is Release.
        let rel: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*(*obj).table().add(2)) };
        rel(obj)
    };
    let count = |at: usize| TELEMETRY[GRAPHICS][at].load(Ordering::Relaxed);
    let consumer = make_queue(0);
    assert_eq!(crate::queues::for_kind(0), GRAPHICS);
    let compute_producer = crate::queues::for_kind(2);

    // A wait for a fence already there does not stand.
    let (ready, compute, graphics) = (make_fence(), make_fence(), make_fence());
    crate::fence::set(ready, 1);
    let stood = count(T_FENCE_STOOD);
    assert_eq!(wait(consumer, ready, 1), S_OK);
    assert!(lock(&queue(consumer).held).is_empty());
    assert_eq!(count(T_FENCE_STOOD), stood);

    // Signalled from a title compute queue.
    let producer = make_queue(2);
    let (stood, same, other) = (count(T_FENCE_STOOD), count(T_FENCE_SAME), count(T_FENCE_OTHER));
    assert_eq!(wait(consumer, compute, 1), S_OK);
    assert_eq!(lock(&queue(consumer).held).len(), 1);
    assert_eq!(signal(producer, compute, 1), S_OK);
    assert!(lock(&queue(consumer).held).is_empty());
    assert_eq!(count(T_FENCE_STOOD), stood + 1);
    if compute_producer == COMPUTE {
        assert_eq!((count(T_FENCE_SAME), count(T_FENCE_OTHER)), (same, other + 1));
    } else {
        // `LARP_ONE_QUEUE=1`: both on the graphics host queue.
        assert_eq!((count(T_FENCE_SAME), count(T_FENCE_OTHER)), (same + 1, other));
    }
    assert_eq!(release_com(producer), 0);

    // Signalled from a title graphics queue.
    let producer = make_queue(0);
    let (stood, same) = (count(T_FENCE_STOOD), count(T_FENCE_SAME));
    assert_eq!(wait(consumer, graphics, 1), S_OK);
    assert_eq!(signal(producer, graphics, 1), S_OK);
    assert!(lock(&queue(consumer).held).is_empty());
    assert_eq!((count(T_FENCE_STOOD), count(T_FENCE_SAME)), (stood + 1, same + 1));
    assert_eq!(producer_of(graphics), Some(GRAPHICS));
    assert_eq!(release_com(producer), 0);

    assert_eq!(release_com(consumer), 0);
    for fence in [ready, compute, graphics] {
        assert_eq!(release_com(fence), 0);
    }
}

fn producer_of(fence: This) -> Option<usize> {
    producer(fence as usize)
}
