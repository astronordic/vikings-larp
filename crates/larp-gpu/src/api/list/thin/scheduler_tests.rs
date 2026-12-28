use super::*;

#[test]
fn normal_unthrottled_changes_only_priority() {
    assert!(!PriorityMode::Normal.disable_throttling());
    assert!(PriorityMode::Demand.disable_throttling());
    for asked in ["normal-unthrottled", " NORMAL-UNTHROTTLED "] {
        let mode = PriorityMode::parse(Some(asked));
        assert_eq!(mode, PriorityMode::NormalUnthrottled);
        assert_eq!(mode.peak_priority(), 0);
        assert!(mode.disable_throttling());
        assert_eq!(mode.label(), "normal-unthrottled");
    }
}

#[test]
fn translator_priority_defaults_to_demand_and_preserves_overrides() {
    assert_eq!(priority_for(None), 1);
    assert_eq!(PriorityMode::parse(None), PriorityMode::Demand);
    for asked in [Some("fast"), Some("Normal"), Some(""), Some("demand"), Some("auto")] {
        assert_eq!(priority_for(asked), 1);
        assert_eq!(PriorityMode::parse(asked), PriorityMode::Demand);
    }
    for asked in ["normal", "NORMAL", " normal ", "0", "off", "OFF"] {
        assert_eq!(priority_for(Some(asked)), 0);
        assert_eq!(PriorityMode::parse(Some(asked)), PriorityMode::Normal);
    }
    for asked in ["1", "on", "true", "above", "above_normal", "always", " ABOVE "] {
        assert_eq!(priority_for(Some(asked)), 1);
        assert_eq!(PriorityMode::parse(Some(asked)), PriorityMode::AboveNormal);
    }
}

#[test]
fn opt_in_and_default_on_flags_parse() {
    // `early_priority` and `largest_first` read `default_on_flag`.
    assert!(!opt_in_flag(None));
    for asked in ["1", "on", "ON", "true", "Yes"] {
        assert!(opt_in_flag(Some(asked)));
    }
    for asked in ["", "0", "off", "false", "no", "auto"] {
        assert!(!opt_in_flag(Some(asked)));
    }
    for asked in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes")] {
        assert!(default_on_flag(asked));
    }
    for asked in ["0", "off", "OFF", "false", "FALSE", "no", " NO "] {
        assert!(!default_on_flag(Some(asked)));
    }
}

fn job(required: bool) -> Arc<Recording> {
    let r = Arc::new(Recording::new(0));
    r.required.store(required, Release);
    r
}

/// The scan per list [`promote_pending`] makes below [`BURST_MIN`].
fn promote_scalar(pending: &[Arc<Recording>], queue: &Mutex<ReadyQueue>) -> (Option<Arc<Recording>>, usize) {
    let mut promoted = Vec::new();
    let mut ready = held(queue);
    for rec in pending {
        if !rec.done()
            && let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, rec))
            && let Some(r) = ready.queue.remove(pos)
        {
            promoted.push(r);
        }
    }
    let mut ordered = promoted.into_iter();
    let first = ordered.next();
    let remaining = ordered.len();
    for r in ordered.rev() {
        ready.queue.push_front(r);
    }
    (first, remaining.min(ready.idle))
}

#[test]
fn burst_promotion_matches_scalar_order_and_wake_count() {
    let mut seed = 17usize;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed >> 12
    };
    for n in [0, 1, 15, 16, 17, 64] {
        for idle in 0..=6 {
            let jobs: Vec<_> = (0..70)
                .map(|i| {
                    let r = Arc::new(Recording::new(if i % 5 == 0 { 2 } else { 0 }));
                    r.handed_words.store((random() % 5) as u64, Release);
                    r.done.store(i % 7 == 0, Release);
                    r
                })
                .collect();
            let pending: Vec<_> = (0..n).map(|_| jobs[random() % 60].clone()).collect();
            let mut order = VecDeque::from(jobs[8..].to_vec());
            order.rotate_left(random() % 60);
            let burst = Mutex::new(ReadyQueue { queue: order.clone(), idle, ..ReadyQueue::new() });
            let scalar = Mutex::new(ReadyQueue { queue: order, idle, ..ReadyQueue::new() });
            let (a, wake_a) = promote_burst(&pending, &burst);
            let (b, wake_b) = promote_scalar(&pending, &scalar);
            assert_eq!(a.as_ref().map(Arc::as_ptr), b.as_ref().map(Arc::as_ptr), "n {n} idle {idle}");
            assert_eq!(wake_a, wake_b);
            assert!(held(&burst).queue.iter().map(Arc::as_ptr).eq(held(&scalar).queue.iter().map(Arc::as_ptr)));
        }
    }
}

#[test]
fn racing_burst_promotions_and_worker_claim_each_entry_once() {
    let jobs: Vec<_> = (0..64).map(|_| job(true)).collect();
    let queue = Mutex::new(ReadyQueue { queue: jobs.clone().into(), idle: 1, ..ReadyQueue::new() });
    let gate = std::sync::Barrier::new(3);
    let mut claims = std::thread::scope(|scope| {
        let submit = || {
            let pending = jobs.clone();
            gate.wait();
            promote_burst(&pending, &queue).0.unwrap()
        };
        let a = scope.spawn(submit);
        let b = scope.spawn(submit);
        gate.wait();
        let worker = held(&queue).queue.pop_front().unwrap();
        vec![worker, a.join().unwrap(), b.join().unwrap()]
    });
    claims.extend(held(&queue).queue.drain(..));
    assert_eq!(claims.len(), jobs.len());
    assert!(jobs.iter().all(|r| claims.iter().filter(|c| Arc::ptr_eq(c, r)).count() == 1));
}

#[test]
fn submitted_keeps_direct_and_duplicate_slots_after_a_missing_back() {
    let direct = super::upload_tests::closed_list();
    let direct_ptr: This = (&raw const *direct).cast();
    let back_ptr: This = Box::into_raw(super::upload_tests::closed_list()).cast();
    let finished = |ptr: This| {
        let mut list = super::upload_tests::closed_list();
        list.object = Object::new(&THIN_FUNCTIONS);
        let recording = job(false);
        // Transfer ownership of the CPU-only back to the recording.
        recording.back_ptr.store(ptr as usize, Release);
        held(&recording.inner).closed = true;
        recording.done.store(true, Release);
        list.thin.get_mut().unwrap().recording = Some(recording);
        list
    };
    let mut missing = finished(std::ptr::null());
    let mut translated = finished(back_ptr);
    let gap: This = (&raw mut *missing).cast_const().cast();
    let front: This = (&raw mut *translated).cast_const().cast();
    let closed = close(&[gap, direct_ptr, front, gap, std::ptr::null(), front], true);
    let storage = closed.slots.as_ptr();
    let result = closed.wait();
    assert_eq!(result.lists, [direct_ptr, back_ptr, std::ptr::null(), back_ptr]);
    assert_eq!(result._kept.as_ptr(), storage);
    assert_eq!(result._kept.iter().flatten().count(), 2);
    assert!(submitted(&[gap]).is_empty());
}

#[test]
fn only_one_submitter_marks_a_shared_recording_required() {
    let rec = job(false);
    std::thread::scope(|scope| {
        let other = scope.spawn(|| rec.mark_required());
        assert_ne!(rec.mark_required(), other.join().unwrap());
    });
    assert!(!rec.mark_required());
}

#[test]
fn frame_pool_sizing_uses_half_logical_cores_and_honours_overrides() {
    for (logical, physical, expected) in [(1, 1, 2), (6, 6, 3), (8, 4, 4), (12, 6, 6),
        (16, 8, 8), (20, 10, 8), (24, 12, 8)]
    {
        assert_eq!(threads_for(logical, physical, None), expected);
        assert_eq!(threads_for(logical, physical, Some(7)), 7);
    }
    assert!(can_shed(12, 6, 0));
    assert!(!can_shed(16, 8, 0));
    assert!(!can_shed(12, 6, 2));
    assert!(!can_shed(12, 6, 4));
}

#[test]
fn pressure_ages_without_new_reads_and_steps_down_only_after_quiet_intervals() {
    use Pressure::*;
    let bus = StreamPressure::default();
    let sample = |now| bus.sample(now, true, true);
    assert_eq!(sample(0), Calm);
    bus.publish(1, 10, false);
    assert_eq!(sample(21), Calm);
    assert_eq!(sample(22), Active);
    assert_eq!(sample(50), Critical);
    bus.publish(0, 0, false);
    assert_eq!(sample(51), Critical);
    assert_eq!(sample(250), Critical);
    bus.publish(4, 250, false);
    assert_eq!(sample(250), Critical);
    bus.publish(0, 0, false);
    assert_eq!(sample(251), Critical);
    assert_eq!(sample(450), Critical);
    assert_eq!(sample(451), Active);
    assert_eq!(sample(600), Active);
    assert_eq!(sample(601), Calm);
    bus.publish(1, 700, true);
    assert_eq!(sample(700), Calm);
    assert_eq!(sample(711), Calm);
    assert_eq!(sample(712), Active);
    assert_eq!(sample(715), Critical);
    assert_eq!(bus.sample(716, false, true), Calm);
}

#[test]
fn active_pressure_can_expire_under_light_continuous_streaming() {
    use Pressure::*;
    let bus = StreamPressure::default();
    bus.publish(4, 0, false);
    assert_eq!(bus.sample(0, true, true), Active);
    bus.detiles.store(3, Release);
    for now in 1..=151 {
        bus.publish(1, now, true);
        assert_eq!(bus.sample(now, true, true), if now < 151 { Active } else { Calm });
    }
    bus.publish(16, 0, true);
    bus.detiles.store(24, Release);
    assert_eq!(bus.sample(200, false, true), Calm);
    assert_eq!(bus.state.load(Acquire), 0);
}

#[test]
fn read_publication_and_urgent_reader_boost_share_the_stream_switch() {
    for asked in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no")] {
        assert!(!opt_in_flag(asked));
    }
    for asked in ["1", "on", "ON", "true", "TRUE", "yes", " YES "] {
        assert!(opt_in_flag(Some(asked)));
    }
    let enabled = opt_in_flag(std::env::var("LARP_THIN_STREAM_YIELD").ok().as_deref());
    assert_eq!(update_dstorage_pressure(16, Some(std::time::Instant::now()), true), enabled);
    let bus = stream();
    assert_eq!(bus.reads.load(Acquire) != 0, enabled);
    if !enabled {
        assert_eq!(stream_pressure(), Pressure::Calm);
    }
    update_dstorage_pressure(0, None, false);
}

#[test]
fn detile_markers_balance_on_another_thread_without_sharing_test_pressure() {
    let bus = stream();
    let markers: Vec<_> = (0..8).map(|_| DetileQueued::new()).collect();
    assert_eq!(bus.detiles.load(Acquire), if stream_enabled() { 8 } else { 0 });
    std::thread::spawn(move || {
        assert_eq!(stream().detiles.load(Acquire), 0);
        drop(markers);
        assert_eq!(stream().detiles.load(Acquire), 0);
    }).join().unwrap();
    assert_eq!(bus.detiles.load(Acquire), 0);
}

#[test]
fn pressure_sources_combine_and_large_or_hybrid_cpus_never_shed() {
    use Pressure::*;
    for shed in [true, false] {
        let bus = StreamPressure::default();
        let active = if shed { Active } else { Calm };
        let severe = if shed { Critical } else { Calm };
        bus.publish(4, 1, false);
        assert_eq!(bus.sample(1, true, shed), active);
        bus.publish(16, 1, false);
        assert_eq!(bus.sample(1, true, shed), severe);
        let bus = StreamPressure::default();
        bus.detiles.store(8, Release);
        assert_eq!(bus.sample(1, true, shed), active);
        bus.detiles.store(24, Release);
        assert_eq!(bus.sample(2, true, shed), severe);
        bus.publish(0, 0, false);
        assert_eq!(bus.sample(500, true, shed), severe);
        assert!(!translate_inline(true, true, || unreachable!()));
        assert_eq!(translate_inline(true, false, || severe), shed);
        assert!(!translate_inline(true, false, || Calm));
        assert!(translate_inline(false, false, || unreachable!()));
    }
}

#[test]
fn pressure_keeps_the_calm_pool_and_limits_boosts_during_bursts() {
    let count = AtomicUsize::new(0);
    for (logical, n) in [(6, 2), (8, 3), (12, 6), (16, 8)] {
        assert_eq!(background_limit(n, Pressure::Calm), n);
        assert_eq!(boost_cap(logical, n, Pressure::Calm), n);
        assert_eq!(background_limit(n, Pressure::Active), (n / 2).clamp(1, 3));
        let cap = boost_cap(logical, n, Pressure::Active);
        assert!(cap <= logical - 2);
        assert!(!reserve_boost(&count, cap, || false));
        for _ in 0..cap - 1 {
            assert!(reserve_boost(&count, cap - 1, || true));
        }
        assert!(!reserve_boost(&count, cap - 1, || unreachable!()));
        assert!(reserve_boost(&count, cap, || true));
        assert!(!reserve_boost(&count, cap, || unreachable!()));
        count.store(0, Release);
    }
}

#[test]
fn concurrent_step_down_only_demotes_excess_workers_and_retries_failed_restores() {
    let count = AtomicUsize::new(8);
    let calls = AtomicUsize::new(0);
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let slot = WorkerSlot::new();
                let epoch = slot.begin_recording();
                assert!(slot.boost_if_epoch_with(epoch, true, |_, _, _| true));
                start.wait();
                slot.demote_excess(&count, 3, |_, _, above| {
                    assert!(!above);
                    calls.fetch_add(1, Relaxed);
                    true
                });
                slot.end_recording();
            });
        }
    });
    assert_eq!(calls.load(Relaxed), 5);
    assert_eq!(count.load(Relaxed), 3);
    assert!(!claim_excess(&count, 3));
    let slot = WorkerSlot::new();
    let epoch = slot.begin_recording();
    assert!(slot.boost_if_epoch_with(epoch, true, |_, _, _| true));
    slot.demote_excess(&count, 2, |_, _, _| false);
    assert_eq!(count.load(Relaxed), 3);
    assert!(slot.is_boosted());
    slot.demote_excess(&count, 2, |_, _, _| true);
    assert_eq!(count.load(Relaxed), 2);
    assert!(!slot.is_boosted());
    slot.end_recording();
}

#[test]
fn external_donation_ends_at_the_first_unblocked_chunk() {
    let r = job(false);
    let slot = WorkerSlot::new();
    let epoch = slot.begin_recording();
    assert!(slot.boost_if_epoch_with(epoch, false, |_, _, _| true));
    for (required, waiters) in [(false, 1), (true, 0), (false, 0)] {
        r.required.store(required, Release);
        r.waiters.store(waiters, Release);
        if should_demote(r.required.load(Acquire), r.waiters.load(Acquire) != 0) {
            assert!(slot.ensure_normal_with(|_, _, above| !above));
        }
        assert_eq!(slot.is_boosted(), required || waiters != 0);
    }
    slot.end_recording();
}

#[test]
fn copies_and_compute_precede_graphics_without_reordering_equal_work() {
    let make = |kind, words| {
        let r = Arc::new(Recording::new(kind));
        r.required.store(true, Release);
        r.handed_words.store(words, Release);
        r
    };
    let [small, big, compute, copy] = [make(0, 90), make(0, 4000), make(2, 32), make(3, 32)];
    for by_size in [false, true] {
        let mut pending = [small.clone(), compute.clone(), big.clone(), copy.clone()];
        let mut queue = VecDeque::from(pending.clone());
        let expected = if by_size { [&compute, &copy, &big, &small] } else { [&compute, &copy, &small, &big] };
        for r in expected {
            assert!(Arc::ptr_eq(&take_required(&mut queue, by_size).unwrap(), r));
        }
        // [`Closed::urgent`] promotes in the order the wait claims in.
        let mut sorted = pending.clone();
        sort_pending(&mut sorted, by_size);
        assert!(sorted.iter().zip(expected).all(|(got, want)| Arc::ptr_eq(got, want)));
        let queue = Mutex::new(ReadyQueue { queue: VecDeque::from(pending.clone()), idle: 3, ..ReadyQueue::new() });
        let (first, wake) = promote_pending(&mut pending, &queue, by_size);
        assert!(Arc::ptr_eq(&first.unwrap(), &compute));
        assert_eq!(wake, 3);
        for (got, want) in pending.iter().zip(expected) {
            assert!(Arc::ptr_eq(got, want));
        }
    }
}

#[test]
fn rewrite_boost_is_lazy_and_restored_only_with_no_held_lanes() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
    std::thread::spawn(|| {
        // SAFETY: all priority operations are local to this test worker.
        let thread = unsafe { GetCurrentThread() };
        let priority = || unsafe { GetThreadPriority(thread) };
        assert_ne!(unsafe { SetThreadPriority(thread, -1) }, 0);
        drop(Rewriting::begin());
        assert_eq!(priority(), -1);
        let guard = Rewriting::begin();
        assert_eq!(priority(), -1);
        table_writing(118);
        table_writing(118);
        table_writing(119);
        let enabled = priority_mode().peak_priority() > 0;
        assert_eq!(priority(), if enabled { 1 } else { -1 });
        assert_eq!(REWRITE_PREV_PRIO.get(), enabled.then_some(-1));
        HELD.with_borrow(|held| assert_eq!(held.len(), 2 * lanes()));
        drop(guard); // set_rewrite_priority asserts HELD is empty.
        assert_eq!(priority(), -1);
        assert_eq!(REWRITE_PREV_PRIO.get(), None);
    }).join().unwrap();
}

#[test]
fn promotion_orders_only_pending_work_and_claims_each_recording_once() {
    let [small, big, tie, running, other] = std::array::from_fn(|_| job(false));
    small.handed.store(10, Release);
    small.translated.store(9, Release);
    big.handed.store(5, Release);
    tie.handed.store(7, Release);
    tie.translated.store(2, Release);
    running.handed.store(20, Release);
    let slots = [small.clone(), big.clone(), running.clone(), tie.clone(), big.clone()];
    for by_size in [false, true] {
        let mut pending = slots.clone();
        let queue = Mutex::new(ReadyQueue {
            queue: VecDeque::from([other.clone(), tie.clone(), small.clone(), big.clone()]),
            idle: 4,
            ..ReadyQueue::new()
        });
        let (first, wake) = promote_pending(&mut pending, &queue, by_size);
        let first = first.unwrap();
        assert_eq!(wake, 2);
        let expected = if by_size { [&big, &tie, &small] } else { [&small, &big, &tie] };
        assert!(Arc::ptr_eq(&first, expected[0]));
        let ready = held(&queue);
        assert_eq!(ready.queue.len(), 3);
        assert!(Arc::ptr_eq(&ready.queue[0], expected[1]));
        assert!(Arc::ptr_eq(&ready.queue[1], expected[2]));
        assert!(Arc::ptr_eq(&ready.queue[2], &other));
    }
}

#[test]
fn promotion_caps_wake_count_to_idle_workers_and_prefers_word_volume() {
    let [tiny_one_chunk, heavy_one_chunk, multi_chunk] = std::array::from_fn(|_| job(true));
    tiny_one_chunk.handed.store(1, Release);
    tiny_one_chunk.handed_words.store(4, Release);
    heavy_one_chunk.handed.store(1, Release);
    heavy_one_chunk.handed_words.store(360, Release);
    multi_chunk.handed.store(3, Release);
    multi_chunk.handed_words.store(1100, Release);
    multi_chunk.translated_words.store(384, Release); // 716 remaining > 360 > 4

    let mut pending = [tiny_one_chunk.clone(), heavy_one_chunk.clone(), multi_chunk.clone()];
    let queue = Mutex::new(ReadyQueue {
        queue: VecDeque::from([tiny_one_chunk.clone(), heavy_one_chunk.clone(), multi_chunk.clone()]),
        idle: 1,
        ..ReadyQueue::new()
    });
    let (first, wake) = promote_pending(&mut pending, &queue, true);
    assert!(Arc::ptr_eq(&first.unwrap(), &multi_chunk));
    // 2 remaining promoted items, but only 1 idle worker -> wake == 1.
    assert_eq!(wake, 1);
    let ready = held(&queue);
    assert!(Arc::ptr_eq(&ready.queue[0], &heavy_one_chunk));
    assert!(Arc::ptr_eq(&ready.queue[1], &tiny_one_chunk));
}

/// A title list written down whose recording is `rec` (`owned_recording`).
fn front_of(rec: &Arc<Recording>) -> Box<List> {
    let mut list = super::upload_tests::closed_list();
    list.object = Object::new(&THIN_FUNCTIONS);
    held(&list.thin).recording = Some(rec.clone());
    list
}

fn not_required(empty: usize) -> (Arc<Recording>, usize) {
    let (rec, back) = owned_recording(empty);
    rec.required.store(false, Release);
    (rec, back)
}

fn in_ready(rec: &Arc<Recording>) -> Option<usize> {
    held(&READY).queue.iter().position(|r| Arc::ptr_eq(r, rec))
}

/// Takes a test's recording back out of [`READY`] (shared by tests).
fn unqueue(rec: &Arc<Recording>) {
    held(&READY).queue.retain(|r| !Arc::ptr_eq(r, rec));
}

#[test]
fn small_whole_lists_translate_where_they_close() {
    assert!(close_inline(true, false, true, 1));
    assert!(close_inline(true, false, true, TINY_WORDS));
    assert!(!close_inline(true, false, true, TINY_WORDS + 1), "more than a few commands");
    assert!(!close_inline(true, false, false, 1), "chunks went to a thread of ours before");
    assert!(!close_inline(true, true, true, 1), "never inside a table rewrite");
    assert!(!close_inline(false, false, true, 1), "LARP_THIN_WAIT_HELP=0");
    assert!(!tiny_at_close(), "tests make no lists of ours on a device");
}

#[test]
fn a_waited_submission_jumps_its_queued_lists_ahead_and_translates_each_once() {
    let background = job(false);
    let (a, back_a) = not_required(2);
    let (b, back_b) = not_required(5);
    held(&READY).queue.extend([background.clone(), b.clone(), a.clone()]);
    let (mut fa, mut fb) = (front_of(&a), front_of(&b));
    let direct = super::upload_tests::closed_list();
    let direct_ptr: This = (&raw const *direct).cast();
    let fa_ptr: This = (&raw mut *fa).cast_const().cast();
    let fb_ptr: This = (&raw mut *fb).cast_const().cast();
    let closed = close(&[fa_ptr, direct_ptr, fb_ptr], true);
    assert!(a.required.load(Acquire) && b.required.load(Acquire));
    assert!(!background.required.load(Acquire), "later lists keep their place");
    assert!(closed.priority.is_some() && SUBMITTING.load(Acquire) != 0);
    // Promoted to the front of READY at close even when early_priority is on,
    // in `work_key` order (largest-first when enabled, else submission order).
    let (pa, pb, pg) = (in_ready(&a).unwrap(), in_ready(&b).unwrap(), in_ready(&background).unwrap());
    if largest_first() {
        assert!(pb < pa && pa < pg, "{pa} {pb} {pg}");
    } else {
        assert!(pa < pb && pb < pg, "{pa} {pb} {pg}");
    }
    assert!(closed.promoted, "promoted once, at the close");
    assert_eq!(*closed.wait(), [back_a as This, direct_ptr, back_b as This]);
    for rec in [&a, &b] {
        assert!(rec.done());
        // Each chunk translated exactly once, by one thread.
        assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
        assert!(in_ready(rec).is_none());
    }
    assert!(in_ready(&background).is_some());
    unqueue(&background);
    drop((fa, fb));
    reclaim(&a, back_a);
    reclaim(&b, back_b);
}

#[test]
fn a_submission_closed_on_one_thread_is_waited_for_on_another() {
    let (a, back_a) = not_required(3);
    held(&READY).queue.push_back(a.clone());
    let mut fa = front_of(&a);
    let fa_ptr: This = (&raw mut *fa).cast_const().cast();
    let closed = close(&[fa_ptr, fa_ptr], false);
    assert_eq!(closed.lists(), 2);
    let got: Vec<usize> = std::thread::spawn(move || closed.wait().iter().map(|&l| l as usize).collect())
        .join()
        .unwrap();
    assert_eq!(got, [back_a, back_a], "a list submitted twice names its list of ours twice");
    assert!(a.done());
    assert_eq!(a.translated.load(Acquire), a.handed.load(Acquire));
    drop(fa);
    reclaim(&a, back_a);
}

/// `LARP_SUBMIT_AHEAD=1` + `LARP_SUBMIT_AHEAD_WAIT=worker`: the title
/// resets a submitted list as soon as its `ExecuteCommandLists` returns,
/// before `larp-submit-ahead` waits for the translation. The wait's
/// lists of ours must stay with their recordings until the caller has
/// detached them: a last reference dropped inside the wait gave a list
/// of ours back to `BACKS` for the next recording to RESET while its
/// host list was still being submitted (E_FAIL at the host `Close`).
#[test]
fn a_submission_waited_after_a_title_reset_keeps_its_lists_of_ours_until_dropped() {
    let (a, back_a) = not_required(2);
    held(&READY).queue.push_back(a.clone());
    let mut fa = front_of(&a);
    let fa_ptr: This = (&raw mut *fa).cast_const().cast();
    let closed = close(&[fa_ptr], false);
    // The title resets its list: the front lets go of the recording,
    // submitted, so not abandoned.
    held(&fa.thin).leave();
    assert!(held(&fa.thin).recording.is_none());
    assert!(!a.abandoned.load(Acquire), "a submitted recording runs to its end");
    let made = closed.wait();
    assert_eq!(*made, [back_a as This]);
    assert!(a.done() && in_ready(&a).is_none());
    assert_eq!(a.translated.load(Acquire), a.handed.load(Acquire));
    assert_eq!(Arc::strong_count(&a), 2, "held until the caller detached the lists of ours");
    drop(made);
    assert_eq!(Arc::strong_count(&a), 1, "then let go, for the list of ours to be used again");
    drop(fa);
    reclaim(&a, back_a);
}

/// A submission of more lists than [`PENDING_FEW`] promotes every queued
/// one at once at its close ([`Closed::urgent`]), ahead of later lists
/// and in its order; its wait does not promote them again and claims
/// them all itself (no thread of ours runs in tests), each once.
#[test]
fn a_large_submission_is_promoted_at_once_and_stolen_by_its_waiter() {
    let background = job(false);
    let recs: Vec<_> = (0..PENDING_FEW + 4).map(|i| not_required(i % 3 + 1)).collect();
    {
        let mut ready = held(&READY);
        ready.queue.push_back(background.clone());
        // Queued back to front: the promotion restores submission order.
        ready.queue.extend(recs.iter().rev().map(|(r, _)| r.clone()));
    }
    let mut fronts: Vec<_> = recs.iter().map(|(r, _)| front_of(r)).collect();
    let ptrs: Vec<This> = fronts.iter_mut().map(|f| (&raw mut **f).cast_const().cast()).collect();
    let closed = close(&ptrs, false);
    assert!(closed.priority.is_some());
    assert!(recs.iter().all(|(r, _)| r.required.load(Acquire)));
    assert!(!background.required.load(Acquire));
    assert!(closed.promoted);
    let mut expected_order: Vec<_> = recs.iter().map(|(r, _)| r.clone()).collect();
    sort_pending(&mut expected_order, largest_first());
    let places: Vec<usize> = expected_order.iter().map(|r| in_ready(r).unwrap()).collect();
    let behind = in_ready(&background).unwrap();
    assert!(places.windows(2).all(|w| w[0] < w[1]), "work_key order: {places:?}");
    assert!(places.iter().all(|&p| p < behind), "all ahead of the later list");
    let made = closed.wait();
    let backs: Vec<This> = recs.iter().map(|&(_, b)| b as This).collect();
    assert_eq!(*made, backs[..]);
    for (rec, _) in &recs {
        assert!(rec.done() && in_ready(rec).is_none());
        assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
    }
    assert!(in_ready(&background).is_some(), "a later list keeps its place");
    unqueue(&background);
    drop(made);
    drop(fronts);
    for (rec, back) in &recs {
        reclaim(rec, *back);
    }
}

#[test]
fn concurrent_waits_on_shared_lists_never_translate_twice_or_deadlock() {
    let recs: Vec<_> = (0..4).map(|i| not_required(i * 2 + 1)).collect();
    let mut fronts: Vec<_> = recs.iter().map(|(r, _)| front_of(r)).collect();
    let ptrs: Vec<usize> = fronts.iter_mut().map(|f| (&raw mut **f) as usize).collect();
    held(&READY).queue.extend(recs.iter().map(|(r, _)| r.clone()));
    let backs: Vec<usize> = recs.iter().map(|&(_, b)| b).collect();
    std::thread::scope(|scope| {
        // Another thread taking only this test's lists (as an inline
        // caller: no hand-off of the shared queue's other lists).
        let helper = scope.spawn(|| {
            for (rec, _) in recs.iter().rev() {
                if rec.claim() {
                    assert!(rec.run(false).is_none());
                }
            }
        });
        let f = ptrs.clone();
        let b: Vec<usize> = ptrs.iter().rev().copied().collect();
        let one = scope.spawn(move || {
            let lists: Vec<This> = f.iter().map(|&p| p as This).collect();
            submitted(&lists).into_iter().map(|l| l as usize).collect::<Vec<_>>()
        });
        let two = scope.spawn(move || {
            let lists: Vec<This> = b.iter().map(|&p| p as This).collect();
            submitted(&lists).into_iter().map(|l| l as usize).collect::<Vec<_>>()
        });
        assert_eq!(one.join().unwrap(), backs);
        assert_eq!(two.join().unwrap(), backs.iter().rev().copied().collect::<Vec<_>>());
        helper.join().unwrap();
    });
    for (rec, _) in &recs {
        assert!(rec.done());
        assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
        assert!(in_ready(rec).is_none());
    }
    drop(fronts);
    for (rec, back) in &recs {
        reclaim(rec, *back);
    }
}

#[test]
fn a_submission_with_everything_done_holds_no_priority() {
    let (a, back_a) = not_required(0);
    assert!(a.run(false).is_none());
    let mut fa = front_of(&a);
    let fa_ptr: This = (&raw mut *fa).cast_const().cast();
    let closed = close(&[fa_ptr], true);
    assert!(closed.priority.is_none() && closed.pending.is_empty());
    assert!(!a.required.load(Acquire));
    assert_eq!(*closed.wait(), [back_a as This]);
    drop(fa);
    reclaim(&a, back_a);
}

#[test]
fn back_lanes_share_capacity_and_drain_across_workers() {
    let pool = BackPool::new();
    for limit in [48, 108, 192] {
        let mut accepted = Vec::new();
        for ptr in 1..=225 {
            if pool.put(BackEntry { ptr, indirect_excess: 0 }, limit) {
                accepted.push(ptr);
            }
        }
        assert_eq!(accepted.len(), limit);
        let mut taken = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..BACK_LANES).map(|first| {
                let pool = &pool;
                scope.spawn(move || std::iter::from_fn(|| pool.take(first)).collect::<Vec<_>>())
            }).collect();
            workers.into_iter().flat_map(|w| w.join().unwrap()).collect::<Vec<_>>()
        });
        taken.sort_unstable();
        assert_eq!(taken, accepted);
        assert!(pool.take(MOST_THREADS).is_none());
    }
}

#[test]
fn back_scratch_cap_is_shared_and_overflow_refunds_its_reservation() {
    let pool = BackPool::new();
    let bytes = 1 << 20;
    std::thread::scope(|scope| {
        for ptr in 1..=BACK_LANES {
            let pool = &pool;
            scope.spawn(move || {
                if pool.reserve_indirect(bytes, 3 * bytes) {
                    assert!(pool.put(BackEntry { ptr, indirect_excess: bytes }, 48));
                }
            });
        }
    });
    assert_eq!(pool.indirect.load(Relaxed), 3 * bytes);
    assert!(!pool.reserve_indirect(bytes, 3 * bytes));
    assert!(pool.reserve_indirect(bytes, 0));
    assert!(!pool.put(BackEntry { ptr: 9, indirect_excess: bytes }, 0));
    assert_eq!(pool.indirect.load(Relaxed), 3 * bytes);
    assert_eq!(std::iter::from_fn(|| pool.take(0)).count(), 3);
    assert_eq!(pool.indirect.load(Relaxed), 0);
}

#[test]
fn promotion_does_not_wake_workers_already_notified_for_the_batch() {
    let mut ready = ReadyQueue { idle: 8, ..ReadyQueue::new() };
    for queued in 1..=225 {
        assert_eq!(ready.reserve_wakes(queued), usize::from(queued <= 8));
    }
    assert_eq!(ready.reserve_wakes(225), 0);
    for _ in 0..8 {
        ready.resumed();
    }
    assert_eq!((ready.idle, ready.waking), (0, 0));
    ready.idle = 3;
    ready.resumed(); // Spurious return or timeout while capped.
    assert_eq!(ready.reserve_wakes(1), 1);
    assert_eq!(ready.reserve_wakes(1), 0);
    assert_eq!(ready.reserve_wakes(2), 1);
}

#[test]
fn wakes_are_one_notify_per_promoted_list_never_a_broadcast() {
    for n in [0usize, 1, 2, 7] {
        let mut notified = 0;
        wake_with(n, || notified += 1);
        assert_eq!(notified, n, "{n} promoted lists for idle workers wake exactly {n}");
    }
}

#[test]
fn a_wake_for_a_completion_rescans_ready_only_when_a_list_could_be_back_there() {
    let (required, background) = (job(true), job(false));
    // A timeout always rescans (a claim can race a worker).
    assert!(recheck_ready(false, &[required.clone()]));
    assert!(recheck_ready(false, &[]));
    // The whole batch required: nothing can have been handed back.
    assert!(!recheck_ready(true, &[required.clone()]));
    assert!(!recheck_ready(true, &[]));
    // One not required (early priority off) may be back in READY.
    assert!(recheck_ready(true, &[required.clone(), background.clone()]));
    // ... unless it is already done.
    background.done.store(true, Release);
    assert!(!recheck_ready(true, &[required, background]));
}

#[test]
fn submission_waits_for_close_but_external_calls_see_each_chunk() {
    let rec = job(false);
    let mut inner = held(&rec.inner);
    assert!(!inner.needs_wake(true, &rec.waiters));
    rec.waiters.store(1, Release);
    assert!(!inner.needs_wake(false, &rec.waiters));
    assert!(inner.needs_wake(true, &rec.waiters));
    inner.progress_waiters += 1;
    rec.waiters.fetch_add(1, AcqRel);
    assert!(inner.needs_wake(false, &rec.waiters));
    assert!(inner.needs_wake(true, &rec.waiters));
    inner.progress_waiters -= 1;
    rec.waiters.fetch_sub(1, Release);
    assert!(!inner.needs_wake(false, &rec.waiters));
    assert!(inner.needs_wake(true, &rec.waiters));
}

#[test]
fn partial_and_close_waiters_are_notified_before_timeout() {
    let rec = job(false);
    // Exercise the real worker with a CPU-only back list. A live D3D
    // list must be reset before CLOSE, which this fixture never submits.
    let back = Box::into_raw(super::upload_tests::closed_list()) as usize;
    rec.back_ptr.store(back, Release);
    for whole in [false, true] {
        {
            let mut inner = held(&rec.inner);
            inner.scheduled = true;
            inner.chunks.push(if whole { vec![CLOSE] } else { vec![] });
            inner.advance(&rec.handed);
        }
        std::thread::scope(|scope| {
            let (tx, rx) = std::sync::mpsc::channel();
            let r = &rec;
            let waiter = scope.spawn(move || {
                let mut inner = held(&r.inner);
                tx.send(()).unwrap();
                while if whole { !r.done() } else { r.translated.load(Acquire) == 0 } {
                    assert_eq!(r.wait_for_change(inner, whole, std::time::Duration::from_secs(5)), WaitOutcome::Notified);
                    inner = held(&r.inner);
                }
            });
            rx.recv().unwrap();
            // The worker cannot acquire the lock until registration.
            assert!(rec.run(false).is_none());
            waiter.join().unwrap();
        });
        assert_eq!(rec.done(), whole);
        assert_eq!(rec.waiters.load(Acquire), 0);
        assert_eq!(held(&rec.inner).progress_waiters, 0);
    }
    let back = rec.back_ptr.swap(0, AcqRel);
    // SAFETY: the scoped workers have joined. Reclaim the test fixture
    // here so the CPU-only list never enters the device recycling pool.
    unsafe { drop(Box::from_raw(back as *mut List)) };
}

#[test]
fn worker_quantum_defaults_to_four_chunks_with_a_bounded_override() {
    assert_eq!(WORKER_QUANTUM, 4);
    for asked in [None, Some(""), Some("0"), Some("65"), Some("-1"), Some("four")] {
        assert_eq!(parse_quantum(asked), WORKER_QUANTUM);
    }
    for (asked, n) in [("1", 1), (" 4 ", 4), ("64", 64)] {
        assert_eq!(parse_quantum(Some(asked)), n);
    }
}

/// A recording a thread of ours owns (`scheduled`), with `empty` chunks
/// of no calls and then CLOSE, on a CPU-only list of ours.
fn owned_recording(empty: usize) -> (Arc<Recording>, usize) {
    let rec = job(true);
    let back = Box::into_raw(super::upload_tests::closed_list()) as usize;
    let mut inner = held(&rec.inner);
    inner.scheduled = true;
    // Full-size buffers: translated chunks are recycled into the shared
    // word pool, which other tests take chunk-sized buffers from.
    let buffer = || Vec::with_capacity(chunk() + 256);
    for _ in 0..empty {
        inner.chunks.push(buffer());
        inner.advance(&rec.handed);
    }
    let mut close = buffer();
    close.push(CLOSE);
    inner.chunks.push(close);
    inner.advance(&rec.handed);
    drop(inner);
    rec.back_ptr.store(back, Release);
    (rec, back)
}

fn reclaim(rec: &Recording, back: usize) {
    assert_eq!(rec.back_ptr.swap(0, AcqRel), back);
    // SAFETY: no thread translates it any more. Reclaim the fixture so
    // the CPU-only list never enters the device recycling pool.
    unsafe { drop(Box::from_raw(back as *mut List)) };
}

struct SlowCore;
impl SlowCore {
    fn set(slow: bool) -> Self {
        SLOW_CORE.set(Some(slow));
        Self
    }
}
impl Drop for SlowCore {
    fn drop(&mut self) {
        SLOW_CORE.set(None);
    }
}

#[test]
fn a_slow_thread_gives_up_an_asked_for_list_only_with_chunks_enough_left() {
    let _slow = SlowCore::set(true);
    // Not asked for: translated to the end where it is.
    let (rec, back) = owned_recording(4);
    assert!(rec.run(true).is_none());
    assert!(rec.done());
    reclaim(&rec, back);

    // Asked for, with fewer than TAKEOVER_MIN_CHUNKS left after the first.
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS - 1);
    rec.takeover.store(TAKEOVER_SLOW, Release);
    assert!(rec.run(true).is_none());
    assert!(rec.done());
    assert!(!held(&rec.inner).yielded);
    reclaim(&rec, back);

    // Asked for with enough left: given up after one chunk, still
    // scheduled so nobody queues it again.
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS + 2);
    rec.takeover.store(TAKEOVER_SLOW, Release);
    assert!(rec.run(true).is_none());
    assert!(!rec.done());
    assert_eq!(rec.translated.load(Acquire), 1);
    {
        let inner = held(&rec.inner);
        assert!(inner.yielded && inner.scheduled);
        assert_eq!(inner.pending_chunks(), TAKEOVER_MIN_CHUNKS + 2);
    }
    // An inline caller (not a worker) never gives it up: `wait` takes it
    // and translates the rest here.
    rec.wait(true);
    assert!(rec.done());
    assert!(!held(&rec.inner).yielded);
    assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
    reclaim(&rec, back);
}

#[test]
fn a_thread_marks_a_list_slow_while_it_runs_or_after_giving_it_up() {
    let _slow = SlowCore::set(true);
    // Translated to the end where it is: no mark left.
    let (rec, back) = owned_recording(4);
    assert!(rec.run(true).is_none());
    assert!(rec.done() && !rec.running_slow.load(Acquire));
    reclaim(&rec, back);

    // Given up: marked until someone takes it.
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS + 2);
    rec.takeover.store(TAKEOVER_SLOW, Release);
    assert!(rec.run(true).is_none());
    assert!(!rec.done() && rec.running_slow.load(Acquire));
    rec.wait(true);
    assert!(rec.done() && !rec.running_slow.load(Acquire));
    reclaim(&rec, back);

    // An inline caller marks nothing, wherever it runs.
    let (rec, back) = owned_recording(4);
    assert!(rec.run(false).is_none());
    assert!(rec.done() && !rec.running_slow.load(Acquire));
    reclaim(&rec, back);
}

#[test]
fn a_submitter_asks_for_a_list_on_a_slow_core_before_the_first() {
    let [a, b, c] = [job(true), job(true), job(true)];
    let pending = vec![a.clone(), b.clone(), c.clone()];
    let is = |got: &Arc<Recording>, want: &Arc<Recording>| Arc::ptr_eq(got, want);
    // None on a slower core: the first, as before.
    assert!(is(takeover_target(&pending, None), &a));
    // One on a slower core (or given up): that one.
    c.running_slow.store(true, Release);
    assert!(is(takeover_target(&pending, None), &c));
    assert!(is(takeover_target(&pending, Some(&a)), &c));
    // Two: the one asked for stays asked for; else the first of them.
    b.running_slow.store(true, Release);
    assert!(is(takeover_target(&pending, Some(&c)), &c));
    assert!(is(takeover_target(&pending, None), &b));
    // None any more: the one asked for while not done, else the first.
    b.running_slow.store(false, Release);
    c.running_slow.store(false, Release);
    assert!(is(takeover_target(&pending, Some(&c)), &c));
    c.done.store(true, Release);
    assert!(is(takeover_target(&pending, Some(&c)), &a));
}

#[test]
fn waiter_claims_a_yield_before_unlocking_after_notification() {
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS + 1);
    std::thread::scope(|scope| {
        let inner = held(&rec.inner);
        rec.takeover.store(TAKEOVER_SLOW, Release);
        scope.spawn(|| {
            let _slow = SlowCore::set(true);
            assert!(rec.run(true).is_none());
        });
        let mut guard = inner;
        loop {
            match rec.wait_for_change(guard, true, std::time::Duration::from_secs(5)) {
                WaitOutcome::Takeover => break,
                WaitOutcome::Notified => guard = held(&rec.inner),
                WaitOutcome::TimedOut => panic!("missed worker handoff"),
            }
        }
        assert!(!held(&rec.inner).yielded);
        assert_eq!(rec.waiters.load(Acquire), 0);
        assert_eq!(rec.translated.load(Acquire), 1);
        rec.run_guarded();
    });
    assert!(rec.done());
    assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
    reclaim(&rec, back);
}

#[test]
fn a_thread_on_a_fast_core_keeps_an_asked_for_list() {
    let _fast = SlowCore::set(false);
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS + 2);
    rec.takeover.store(TAKEOVER_SLOW, Release);
    assert!(rec.run(true).is_none());
    assert!(rec.done());
    assert!(!held(&rec.inner).yielded);
    reclaim(&rec, back);
}

#[test]
fn a_submitter_takes_over_the_list_a_slow_thread_gives_up() {
    let (rec, back) = owned_recording(TAKEOVER_MIN_CHUNKS + 3);
    let mut list = super::upload_tests::closed_list();
    list.object = Object::new(&THIN_FUNCTIONS);
    held(&list.thin).recording = Some(rec.clone());
    let front: This = (&raw mut *list).cast_const().cast();
    let _fast = SlowCore::set(false);
    std::thread::scope(|scope| {
        let r = &rec;
        let worker = scope.spawn(move || {
            let _slow = SlowCore::set(true);
            // The thread of ours reaches a chunk boundary only once the
            // submitter sleeps on the list and has asked for it.
            while r.takeover.load(Acquire) == TAKEOVER_NONE {
                std::thread::yield_now();
            }
            assert!(r.run(true).is_none());
        });
        assert_eq!(submitted(&[front]), [back as This]);
        worker.join().unwrap();
    });
    assert!(rec.done());
    assert_eq!(rec.translated.load(Acquire), rec.handed.load(Acquire));
    assert!(!held(&rec.inner).yielded);
    drop(list);
    reclaim(&rec, back);
}

#[test]
fn early_priority_is_stable_and_normal_work_stays_fifo() {
    let [a, b, c, d] = [job(false), job(true), job(false), job(true)];
    let mut queue = VecDeque::from([a.clone(), b.clone(), c.clone(), d.clone()]);
    let mut fifo = queue.clone();
    for expected in [&b, &d, &a, &c] {
        assert!(Arc::ptr_eq(&take_ready(&mut queue, true, false).unwrap(), expected));
    }
    assert!(queue.is_empty());
    for expected in [&a, &b, &c, &d] {
        assert!(Arc::ptr_eq(&take_ready(&mut fifo, false, true).unwrap(), expected));
    }
}

#[test]
fn take_required_largest_first_picks_heaviest_and_breaks_ties_fifo() {
    let [bg, small, tie_a, huge, tie_b] = [job(false), job(true), job(true), job(true), job(true)];
    bg.handed_words.store(9999, Release);
    small.handed_words.store(100, Release);
    tie_a.handed_words.store(500, Release);
    huge.handed_words.store(2000, Release);
    tie_b.handed_words.store(500, Release);
    let mut queue = VecDeque::from([bg.clone(), small.clone(), tie_a.clone(), huge.clone(), tie_b.clone()]);
    for expected in [&huge, &tie_a, &tie_b, &small, &bg] {
        assert!(Arc::ptr_eq(&take_ready(&mut queue, true, true).unwrap(), expected));
    }
    assert!(queue.is_empty());
}

#[test]
fn handoff_only_exchanges_a_background_job_for_a_required_one() {
    let active = job(false);
    let other = job(false);
    let small_urgent = job(true);
    let big_urgent = job(true);
    small_urgent.handed_words.store(120, Release);
    big_urgent.handed_words.store(900, Release);
    let mut queue = VecDeque::from([other.clone()]);
    let mut inner = held(&active.inner);
    inner.scheduled = true;
    inner.chunks.extend([vec![0], vec![11], vec![22]]);
    let first = inner.next_chunk().unwrap();
    inner.finish_chunk(first);
    assert!(inner.has_pending());
    assert!(handoff(&mut queue, &active, true).is_none());
    queue.push_back(small_urgent.clone());
    queue.push_back(big_urgent.clone());
    active.waiters.store(1, Release);
    assert!(handoff(&mut queue, &active, true).is_none());
    active.waiters.store(0, Release);
    active.required.store(true, Release);
    assert!(handoff(&mut queue, &active, true).is_none());
    active.required.store(false, Release);
    assert!(Arc::ptr_eq(&handoff(&mut queue, &active, true).unwrap(), &big_urgent));
    assert_eq!(queue.len(), 3);
    assert!(Arc::ptr_eq(&queue[0], &other));
    assert!(Arc::ptr_eq(&queue[1], &small_urgent));
    assert!(Arc::ptr_eq(&queue[2], &active));
    assert!(inner.scheduled);
    drop(inner);
    let resumed = queue.pop_back().unwrap();
    let mut inner = held(&resumed.inner);
    for value in [11, 22] {
        let next = inner.next_chunk().unwrap();
        assert_eq!(next, [value]);
        inner.finish_chunk(next);
    }
    assert!(!inner.has_pending());
    assert_eq!(inner.take_finished(), [vec![0], vec![11], vec![22]]);
}

#[test]
fn outgoing_owner_does_not_clear_a_successor_after_handoff() {
    let first = WorkerSlot::new();
    let next = WorkerSlot::new();
    let token = pack_owner(0, first.begin_recording());
    let owner = AtomicU64::new(token);
    let outgoing = OwnerGuard {
        owner: &owner,
        worker: &first,
        token,
    };

    let successor = pack_owner(1, next.begin_recording());
    owner.store(successor, Release);
    let incoming = OwnerGuard {
        owner: &owner,
        worker: &next,
        token: successor,
    };
    drop(outgoing);
    assert_eq!(owner.load(Acquire), successor);
    assert_eq!(first.epoch.load(Acquire), 2);
    assert_eq!(next.epoch.load(Acquire), 1);
    drop(incoming);
    assert_eq!(owner.load(Acquire), 0);
    assert_eq!(next.epoch.load(Acquire), 2);
}

#[test]
fn priority_hold_lowers_only_background_work_with_nothing_urgent_queued() {
    for hold in [false, true] {
        for urgent in [false, true] {
            // Wanted or waited for: never, and the queue is not looked at.
            assert!(!demotion_due(true, false, hold, || unreachable!()));
            assert!(!demotion_due(false, true, hold, || unreachable!()));
            assert_eq!(demotion_due(false, false, hold, || urgent), !(hold && urgent));
        }
    }
    // As before the switch: one answer, without taking READY.
    assert!(demotion_due(false, false, false, || unreachable!()));
}

#[test]
fn priority_hold_sleeps_and_wakes_raised_without_an_os_call_or_a_held_place() {
    let slot = WorkerSlot::new();
    let count = AtomicUsize::new(0);
    assert!(!slot.sleeps_raised(&count), "a worker at normal priority has no place to give up");
    assert_eq!(count.load(Relaxed), 0);

    let ep = slot.begin_recording();
    assert!(slot.boost_if_epoch_with(ep, true, |_, _, _| reserve_boost(&count, 1, || true)));
    slot.end_recording();
    assert_eq!(count.load(Relaxed), 1);
    assert!(slot.sleeps_raised(&count));
    // Asleep it is still raised, and the one place is another's to take.
    assert!(slot.is_boosted());
    assert!(reserve_boost(&count, 1, || true));

    // Woken with the limit met: counted over it, until a chunk boundary
    // lowers exactly one.
    slot.woken(&count);
    assert_eq!(count.load(Relaxed), 2);
    let mut lowered = 0;
    for _ in 0..2 {
        slot.demote_excess(&count, 1, |_, _, above| {
            assert!(!above);
            lowered += 1;
            true
        });
    }
    assert_eq!((lowered, count.load(Relaxed), slot.is_boosted()), (1, 1, false));
    assert!(!slot.sleeps_raised(&count));
}

#[test]
fn priority_hold_waits_for_a_raise_under_way_before_sleeping() {
    let slot = WorkerSlot::new();
    let count = AtomicUsize::new(0);
    let ep = slot.begin_recording();
    let (inside, entered) = std::sync::mpsc::channel();
    let (go, proceed) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let (slot, count) = (&slot, &count);
        scope.spawn(move || {
            assert!(slot.boost_if_epoch_with(ep, false, |_, _, _| {
                inside.send(()).unwrap();
                proceed.recv().unwrap();
                reserve_boost(count, 1, || true)
            }));
        });
        entered.recv().unwrap();
        // The raise passed its epoch check; the worker finishes now.
        slot.end_recording();
        let sleeper = scope.spawn(move || slot.sleeps_raised(count));
        go.send(()).unwrap();
        assert!(sleeper.join().unwrap(), "the late raise is seen");
    });
    assert_eq!(count.load(Relaxed), 0);
    assert!(slot.is_boosted());
    // No raise can land on a sleeping worker.
    assert!(!slot.boost_if_epoch_with(ep, false, |_, _, _| unreachable!()));
}

#[test]
fn early_large_requires_size_ordering_and_honors_default_on_opt_outs() {
    for asked in [None, Some(""), Some("yes"), Some("unknown")] {
        assert!(early_large_enabled(true, asked));
        assert!(!early_large_enabled(false, asked));
    }
    for asked in ["0", "OFF", "false", "no", " No "] {
        assert!(!early_large_enabled(true, Some(asked)));
    }
}

fn backlog(words: u64) -> Arc<Recording> {
    let r = job(false);
    r.handed_words.store(words, Relaxed);
    r
}

#[test]
fn early_large_needs_both_the_word_threshold_and_double_the_front() {
    for (front, words, early) in [(1, 1535, false), (768, 1536, true), (900, 1799, false), (900, 1800, true)] {
        let jobs = [backlog(front), backlog(words)];
        let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
        ready.queue.extend(jobs.iter().cloned());
        assert!(Arc::ptr_eq(&ready.pick(false, true).unwrap(), &jobs[usize::from(early)]));
    }
}

#[test]
fn early_large_scans_eight_breaks_ties_by_age_and_alternates_with_fifo() {
    let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
    let jobs = [100, 100, 9000, 2000, 2000, 100, 100, 2500, 8000].map(backlog);
    jobs[2].translated_words.store(8900, Relaxed);
    ready.queue.extend(jobs.iter().cloned());
    for i in [7, 0, 8, 1, 3, 2, 4, 5, 6] {
        assert!(Arc::ptr_eq(&ready.pick(false, true).unwrap(), &jobs[i]), "expected job {i}");
    }
    assert!(ready.queue.is_empty());
}

#[test]
fn early_large_preserves_fifo_when_disabled_and_never_bypasses_demand() {
    for (mode, by_size, submitting) in [
        (EarlyLarge::Off, true, false), (EarlyLarge::Scan, false, false), (EarlyLarge::Scan, true, true),
    ] {
        let mut ready = ReadyQueue { early_large: mode, ..ReadyQueue::new() };
        let jobs = [100, 2000, 8000].map(backlog);
        ready.queue.extend(jobs.iter().cloned());
        for expected in &jobs {
            assert!(Arc::ptr_eq(&ready.pick(submitting, by_size).unwrap(), expected));
        }
    }
    let waited = job(false);
    waited.waiters.store(1, Release);
    for demanded in [job(true), waited] {
        let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
        let front = backlog(100);
        ready.queue.extend([front.clone(), backlog(8000), demanded]);
        assert!(Arc::ptr_eq(&ready.pick(false, true).unwrap(), &front));
    }
    let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
    let [front, abandoned] = [100, 8000].map(backlog);
    abandoned.abandoned.store(true, Release);
    ready.queue.extend([front.clone(), abandoned]);
    assert!(Arc::ptr_eq(&ready.pick(false, true).unwrap(), &front));
}

#[test]
fn tail_boost_defaults_on_only_in_demand_mode() {
    for mode in [PriorityMode::Normal, PriorityMode::NormalUnthrottled, PriorityMode::AboveNormal, PriorityMode::Demand] {
        for value in ["0", "off", "false", "no", " NO "] {
            assert!(!TailBoost::requested(Some(value), mode));
        }
        for value in [None, Some(""), Some("1"), Some(" on "), Some("True"), Some("invalid")] {
            assert_eq!(TailBoost::requested(value, mode), mode == PriorityMode::Demand);
        }
    }
    let value = std::env::var("LARP_THIN_TAIL_BOOST").ok();
    assert_eq!(tail_boost().is_some(), TailBoost::requested(value.as_deref(), priority_mode()));
}

fn tail_candidate(slots: &[WorkerSlot], index: usize) -> (Recording, u64) {
    let worker = &slots[index];
    held(&worker.ctrl).handle = 10 + index;
    let epoch = worker.begin_recording();
    assert!(worker.boost_if_epoch_with(epoch, false, |_, _, _| true));
    let rec = Recording::new(0);
    let token = pack_owner(index, epoch);
    rec.required.store(true, Release);
    rec.owner.store(token, Release);
    (rec, token)
}

#[test]
fn a_timeout_needs_the_same_live_donated_worker_and_an_unfinished_recording() {
    let tail = TailBoost::default();
    let slots = [WorkerSlot::new()];
    let worker = &slots[0];
    let (rec, token) = tail_candidate(&slots, 0);
    let reject = |t| tail.timed_out(&rec, t, &slots, |_, _| unreachable!());
    reject(0);
    reject(pack_owner(0, 2));
    reject(pack_owner(1, 1));
    rec.required.store(false, Release);
    reject(token);
    rec.required.store(true, Release);
    rec.owner.store(0, Release);
    reject(token);
    rec.owner.store(token, Release);
    rec.done.store(true, Release);
    reject(token);
    rec.done.store(false, Release);
    held(&worker.ctrl).handle = 0;
    reject(token);
    held(&worker.ctrl).handle = 10;
    {
        let _busy = held(&worker.ctrl);
        reject(token);
    }
    tail.timed_out(&rec, token, &slots, |_, _| false);
    assert_eq!(tail.owner.load(Acquire), 0);
    worker.end_recording();
    let next = worker.begin_recording();
    reject(token); // the old recording still names it
    assert_eq!(tail.owner.load(Acquire), 0);
    assert!(worker.ensure_normal_with(|_, _, _| true));
    let new_token = pack_owner(0, next);
    rec.owner.store(new_token, Release);
    reject(new_token); // no existing donation to upgrade
    worker.end_recording();
}

#[test]
fn a_table_rewrite_blocks_new_upgrades_and_matches_an_existing_one() {
    let tail = TailBoost::default();
    let slots = [WorkerSlot::new()];
    let (rec, token) = tail_candidate(&slots, 0);
    let reject = || tail.timed_out(&rec, token, &slots, |_, _| unreachable!());
    let writer = tail.writer();
    assert!(!tail.writer_needs_highest());
    assert!(!reject());
    assert_eq!(tail.owner.load(Acquire), 0);
    drop(writer);
    assert!(tail.timed_out(&rec, token, &slots, |_, up| up));
    let writer = tail.writer();
    assert!(tail.writer_needs_highest());
    slots[0].end_recording();
    tail.finish(&slots[0], token, |_, up| !up, || unreachable!());
    assert!(!tail.writer_needs_highest());
    let next = pack_owner(0, slots[0].begin_recording());
    rec.owner.store(next, Release);
    tail.timed_out(&rec, next, &slots, |_, _| unreachable!());
    drop(writer);
    assert_eq!(tail.writers.load(Acquire), 0);
    assert_eq!(tail.owner.load(Acquire), 0);
    slots[0].end_recording();
}

#[test]
fn tail_boost_is_exclusive_and_does_not_follow_a_successor_or_undo_a_budget_demotion() {
    let tail = TailBoost::default();
    let slots = [WorkerSlot::new(), WorkerSlot::new()];
    let candidates = [tail_candidate(&slots, 0), tail_candidate(&slots, 1)];
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let (gate, tail, workers) = (&gate, &tail, &slots[..]);
        for (rec, token) in &candidates {
            scope.spawn(move || {
                gate.wait();
                tail.timed_out(rec, *token, workers, |handle, raise| {
                    assert!(raise);
                    assert_eq!(handle, 10 + unpack_owner(*token).unwrap().0);
                    true
                });
            });
        }
    });
    let winner = tail.owner.load(Acquire);
    let (index, _) = unpack_owner(winner).unwrap();
    let other = 1 - index;
    tail.timed_out(&candidates[index].0, winner, &slots, |_, _| unreachable!());
    slots[index].end_recording();
    let mut attempts = Vec::new();
    tail.finish(&slots[index], winner, |handle, raise| {
        assert!(!raise);
        attempts.push(handle);
        handle == 0
    }, || unreachable!());
    assert_eq!(attempts, [10 + index, 0]);
    assert!(slots[index].is_boosted(), "retain the ordinary +1 donation");
    assert_eq!(tail.owner.load(Acquire), 0);
    let (rec, token) = &candidates[other];
    tail.timed_out(rec, *token, &slots, |_, raise| raise);
    assert_eq!(tail.owner.load(Acquire), *token);
    tail.finish(&slots[index], winner, |_, _| unreachable!(), || unreachable!());
    assert!(slots[other].ensure_normal_with(|_, _, above| !above));
    slots[other].end_recording();
    tail.finish(&slots[other], *token, |_, _| unreachable!(), || unreachable!());
    assert_eq!(tail.owner.load(Acquire), 0);
    assert!(!slots[other].is_boosted());
}

#[test]
fn finishing_waits_out_an_in_progress_tail_raise_and_reports_failed_restores() {
    use std::sync::mpsc;
    use std::time::Duration;
    for (succeeds, restored) in [(true, true), (true, false), (false, false)] {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new()];
        let (rec, token) = tail_candidate(&slots, 0);
        let (entered, started) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let limit = Duration::from_secs(5);
        std::thread::scope(|scope| {
            let raise = move |handle, up| {
                assert_eq!((handle, up), (10, true));
                entered.send(()).unwrap();
                paused.recv_timeout(limit).unwrap();
                succeeds
            };
            let request = scope.spawn(|| tail.timed_out(&rec, token, &slots, raise));
            started.recv_timeout(limit).unwrap();
            let writer = tail.writer();
            assert!(tail.writer_needs_highest(), "a raise in the OS already counts");
            slots[0].end_recording();
            let finish = scope.spawn(|| {
                tail.finish(&slots[0], token, |_, _| false, || {
                    assert!(succeeds);
                    slots[0].ensure_normal_with(|_, _, _| restored)
                });
            });
            resume.send(()).unwrap();
            assert_eq!(request.join().unwrap(), succeeds);
            finish.join().unwrap();
            drop(writer);
        });
        assert_eq!(tail.owner.load(Acquire), if succeeds && !restored { token } else { 0 });
        assert_eq!(slots[0].is_boosted(), !restored);
    }
}

#[test]
fn tail_wait_needs_five_milliseconds_on_one_owner_and_resets_on_wake() {
    let mut wait = TailWait::default();
    let mut step = |token, outcome| wait.elapsed(token, wait.timeout(token), outcome);
    for token in [1, 3] {
        assert!(!step(token, WaitOutcome::TimedOut));
        assert!(!step(token, WaitOutcome::TimedOut));
    }
    assert!(!step(3, WaitOutcome::Notified));
    assert!(!step(3, WaitOutcome::TimedOut));
    assert!(!step(3, WaitOutcome::TimedOut));
    assert!(step(3, WaitOutcome::TimedOut));
    assert_eq!(wait.waited, std::time::Duration::from_millis(5));
}

#[test]
fn worker_priority_inheritance_boosts_matching_epoch_and_restores_cleanly() {
    use std::sync::atomic::AtomicI32;

    let slot = WorkerSlot::new();
    held(&slot.ctrl).handle = 0x1234;
    let level = AtomicI32::new(0);
    let calls = AtomicU64::new(0);
    let mock_set = |handle: usize, is_self: bool, above: bool| {
        if handle == 0 && !is_self {
            return false;
        }
        calls.fetch_add(1, Relaxed);
        level.store(i32::from(above), Relaxed);
        true
    };

    // Even epoch (idle): external boost is rejected.
    assert!(!slot.boost_if_epoch_with(0, false, mock_set));
    assert!(!slot.is_boosted());
    assert_eq!(calls.load(Relaxed), 0);

    // Begin recording (epoch 1, odd): external boost succeeds once and is idempotent.
    let ep1 = slot.begin_recording();
    assert_eq!(ep1, 1);
    let packed = pack_owner(3, ep1);
    assert_eq!(unpack_owner(packed), Some((3, 1)));
    assert_eq!(unpack_owner(0), None);
    assert!(slot.boost_if_epoch_with(ep1, false, mock_set));
    assert!(slot.is_boosted());
    assert_eq!(level.load(Relaxed), 1);
    assert_eq!(calls.load(Relaxed), 1);
    // Redundant boost does not repeat the OS call.
    assert!(!slot.boost_if_epoch_with(ep1, true, mock_set));
    assert_eq!(calls.load(Relaxed), 1);

    // End recording (epoch 2, even): restore drops priority back to NORMAL.
    slot.end_recording();
    assert!(slot.ensure_normal_with(mock_set));
    assert!(!slot.is_boosted());
    assert_eq!(level.load(Relaxed), 0);
    assert_eq!(calls.load(Relaxed), 2);
    // Second restore is a lock-free no-op.
    assert!(!slot.ensure_normal_with(mock_set));
    assert_eq!(calls.load(Relaxed), 2);

    // Start a second recording (epoch 3): stale epoch 1 boost is ignored.
    let ep3 = slot.begin_recording();
    assert_eq!(ep3, 3);
    assert!(!slot.boost_if_epoch_with(ep1, false, mock_set));
    assert!(!slot.is_boosted());
    assert_eq!(calls.load(Relaxed), 2);

    // Missing handle rejects non-self external boost, but still allows self boost.
    held(&slot.ctrl).handle = 0;
    assert!(!slot.boost_if_epoch_with(ep3, false, mock_set));
    assert!(!slot.is_boosted());
    assert!(slot.boost_if_epoch_with(ep3, true, mock_set));
    assert!(slot.is_boosted());
    slot.end_recording();
    assert!(slot.ensure_normal_with(mock_set));
    assert_eq!(level.load(Relaxed), 0);
}

#[test]
fn worker_priority_restore_falls_back_to_the_current_thread() {
    let slot = WorkerSlot::new();
    held(&slot.ctrl).handle = 0x1234;
    let ep = slot.begin_recording();
    assert!(slot.boost_if_epoch_with(ep, false, |_, _, _| true));
    slot.end_recording();

    let mut calls = Vec::new();
    assert!(slot.ensure_normal_with(|handle, is_self, above| {
        calls.push((handle, is_self, above));
        handle == 0 && is_self
    }));
    assert_eq!(calls, [(0x1234, true, false), (0, true, false)]);
    assert!(!slot.is_boosted());
    assert!(!held(&slot.ctrl).boosted);
}

#[test]
fn worker_priority_restore_bounds_failed_attempts_and_can_recover() {
    for handle in [0, 0x1234] {
        let slot = WorkerSlot::new();
        held(&slot.ctrl).handle = handle;
        let ep = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(ep, true, |_, _, _| true));
        slot.end_recording();

        let mut calls = 0;
        assert!(!slot.ensure_normal_with(|_, _, _| {
            calls += 1;
            assert!(calls <= 2);
            false
        }));
        assert_eq!(calls, if handle == 0 { 1 } else { 2 });
        assert!(slot.is_boosted());
        assert!(held(&slot.ctrl).boosted);
        assert!(slot.ensure_normal_with(|_, _, _| true));
        assert!(!slot.is_boosted());
    }
}

#[test]
fn worker_priority_inheritance_never_stays_stuck_boosted_under_concurrent_finish() {
    use std::sync::atomic::AtomicI32;

    struct StopBooster<'a>(&'a AtomicBool);
    impl Drop for StopBooster<'_> {
        fn drop(&mut self) {
            self.0.store(true, Release);
        }
    }

    let slot = WorkerSlot::new();
    held(&slot.ctrl).handle = 0x5678;
    let level = AtomicI32::new(0);
    let mock_set = |_handle: usize, _is_self: bool, above: bool| {
        level.store(i32::from(above), Release);
        true
    };
    let owner = AtomicU64::new(0);
    let done = AtomicBool::new(false);

    std::thread::scope(|scope| {
        let booster = scope.spawn(|| {
            while !done.load(Acquire) {
                if let Some((_, ep)) = unpack_owner(owner.load(Acquire)) {
                    slot.boost_if_epoch_with(ep, false, mock_set);
                }
                std::hint::spin_loop();
            }
        });
        // Drop before scope joins the booster, including on assertion panic.
        let stop = StopBooster(&done);
        for _ in 0..4_000 {
            let ep = slot.begin_recording();
            owner.store(pack_owner(0, ep), Release);
            std::hint::spin_loop();
            owner.store(0, Release);
            slot.end_recording();
            slot.ensure_normal_with(mock_set);
            // A stale booster can transiently publish true before rejecting
            // this epoch. Inspect only the state committed under ctrl.
            let ctrl = held(&slot.ctrl);
            assert!(!ctrl.boosted);
            assert!(!slot.is_boosted());
            assert_eq!(level.load(Acquire), 0);
        }
        drop(stop);
        booster.join().unwrap();
    });
    assert!(!slot.is_boosted());
    assert_eq!(level.load(Acquire), 0);
}

#[test]
fn closed_front_releases_its_chunk_buffer_instead_of_hoarding_it() {
    let mut front = Front::default();
    front.begin(0, std::ptr::null());
    front.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
    assert!(front.words.capacity() >= chunk());
    let recording = front.recording.clone().unwrap();
    held(&recording.inner).scheduled = true;
    front.close();
    assert!(front.words.is_empty());
    assert_eq!(front.words.capacity(), 0);
    assert!(recording.remaining_work() > 0);
}

#[test]
fn backpressure_gate_and_required_generation_stay_exact() {
    assert!(!backpressure_active(1, 100, 32));
    assert!(!backpressure_active(0, 31, 32));
    assert!(backpressure_active(0, 32, 32));
    assert!(!backpressure_active(0, 100, 0));

    // Verify `take_required_with_gen` skips empty scans until bumped, and finds
    // newly marked recordings immediately (using local atomics so parallel tests
    // never interfere).
    let req_gen = AtomicU64::new(0);
    let seen_gen = AtomicU64::new(0);
    let bg = job(false);
    let req = job(false);
    let mut q = VecDeque::from([bg.clone(), req.clone()]);
    assert!(take_required_with_gen(&mut q, true, &req_gen, &seen_gen).is_none());
    req.required.store(true, Release);
    req_gen.fetch_add(1, AcqRel);
    assert_ne!(req_gen.load(Acquire), seen_gen.load(Acquire));
    let picked = take_required_with_gen(&mut q, true, &req_gen, &seen_gen).unwrap();
    assert!(Arc::ptr_eq(&picked, &req));
    assert!(take_required_with_gen(&mut q, true, &req_gen, &seen_gen).is_none());
    assert_eq!(req_gen.load(Acquire), seen_gen.load(Acquire));
}
