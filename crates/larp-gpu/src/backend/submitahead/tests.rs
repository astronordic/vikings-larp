use super::{
    CALL_GROUP_MOST, DEFAULT_ON, Drain, Line, MISSES_TO_PARK, Moment, Prewait, REARM, Spin, Turn, Work, default_off,
    default_on, finish_early, opted_out, push, spin_until, switch, take_group, wait_all,
};
use std::time::Duration;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Calls and submissions queued back to back are taken together in
/// their order, up to the limit; off, one at a time.
#[test]
fn queued_calls_and_submissions_group_in_order() {
    let mut queue: VecDeque<u32> = [0, 2, 4, 5, 6, 8, 7, 9].into_iter().collect();
    let mut group = Vec::new();
    take_group(&mut queue, false, &mut group);
    assert_eq!(group, [0], "off: one at a time");
    group.clear();
    take_group(&mut queue, true, &mut group);
    assert_eq!(group, [2, 4, 5, 6, 8, 7, 9], "nothing reordered or left behind");
    group.clear();
    take_group(&mut queue, true, &mut group);
    assert!(group.is_empty());

    let mut calls: VecDeque<u32> = (0..2 * CALL_GROUP_MOST as u32).collect();
    take_group(&mut calls, true, &mut group);
    assert_eq!(group, (0..CALL_GROUP_MOST as u32).collect::<Vec<_>>());
    group.clear();
    take_group(&mut calls, true, &mut group);
    assert_eq!(group, (CALL_GROUP_MOST as u32..2 * CALL_GROUP_MOST as u32).collect::<Vec<_>>());
    assert!(calls.is_empty());
}

/// A drain whose target lies inside a group is finished as soon as its
/// last call has run; none, or one beyond, waits for the group's end.
#[test]
fn a_drain_inside_a_group_finishes_it_early() {
    // Group of 4 taken at done = 10: calls 11..=14.
    assert!(!finish_early(0, 10, 1, true), "no drain");
    assert!(!finish_early(12, 10, 1, true), "target not reached yet");
    assert!(finish_early(12, 10, 2, true), "target reached mid-group");
    assert!(finish_early(11, 10, 3, true), "an earlier target is reached too");
    assert!(!finish_early(14, 10, 4, false), "the group's end finishes it");
    assert!(!finish_early(20, 10, 3, true), "a target past the group waits for its end");
}

/// Finishing a group counts each call, and wakes a drain whose target
/// lies inside it.
#[test]
fn a_finished_group_wakes_drains_inside_it() {
    let mut line = Line::new();
    line.pushed = 5;
    line.register_drain(2);
    let woke = line.finish(3);
    assert!(woke);
    assert_eq!(line.done, 3);
    assert!(line.drains.is_empty());
}

#[test]
fn opt_out_parsing_accepts_expected_values() {
    for v in ["0", " 0 ", "off", "OFF", "false", "False", "no", " NO "] {
        assert!(opted_out(v), "{v:?} turns it off");
    }
    for v in ["1", "on", "true", "yes", "", "2", "auto"] {
        assert!(!opted_out(v), "{v:?} leaves it on");
    }
}

/// Default-off and default-on switch helpers follow their policies;
/// `LARP_SUBMIT_AHEAD` itself follows [`DEFAULT_ON`].
#[test]
fn switches_follow_their_default_policies() {
    assert!(!default_off(None), "unset submit-ahead: off");
    for v in ["1", "on", "true", "TRUE", "yes", " 1 "] {
        assert!(default_off(Some(v)), "{v:?}: on");
    }
    for v in ["0", "off", "false", "no", " Off ", "", "auto"] {
        assert!(!default_off(Some(v)), "{v:?}: off");
    }
    assert!(default_on(None), "unset: on");
    for v in ["1", "on", "true", "TRUE", " 1 "] {
        assert!(default_on(Some(v)), "{v:?}: on");
    }
    for v in ["0", "off", "false", "no", " Off "] {
        assert!(!default_on(Some(v)), "{v:?}: off");
    }
}

#[test]
fn translation_finishing_during_the_spin_to_park_handoff_is_never_lost() {
    for delay in [0, 32, 256, 4096] {
        let slot = Prewait::<usize, usize>::new(delay);
        assert_eq!(slot.claim(), Some(delay));
        std::thread::scope(|s| {
            let worker = s.spawn(|| slot.take());
            for _ in 0..delay {
                std::hint::spin_loop();
            }
            slot.made(delay + 1);
            assert!(matches!(worker.join().unwrap(), Turn::Made(n, _) if n == delay + 1));
        });
        assert_eq!(slot.claim(), None);
    }
}

/// Translated ahead before its turn: the worker sends what was made.
#[test]
fn a_submission_translated_ahead_is_taken_made() {
    let slot = Prewait::<u32, u32>::new(1);
    assert_eq!(slot.claim(), Some(1));
    slot.made(2);
    assert!(matches!(slot.take(), Turn::Made(2, _)));
    assert_eq!(slot.claim(), None, "sent: nothing to take ahead");
}

/// The worker comes to a submission the translate-ahead thread waits for:
/// it waits for the rest of that translation, not for its own.
#[test]
fn the_worker_waits_for_a_translation_under_way_ahead() {
    let slot = Arc::new(Prewait::<u32, u32>::new(1));
    assert_eq!(slot.claim(), Some(1));
    let ahead = Arc::clone(&slot);
    let made = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        ahead.made(2);
    });
    let Turn::Made(made_ahead, waited) = slot.take() else { panic!("translated ahead") };
    assert_eq!(made_ahead, 2);
    assert!(waited > Duration::ZERO);
    made.join().unwrap();
}

/// The worker came first: the translate-ahead thread takes nothing, and
/// goes on only once the worker's own wait is over (in order).
#[test]
fn the_translate_ahead_thread_waits_behind_the_workers_own_wait() {
    let slot = Arc::new(Prewait::<u32, u32>::new(1));
    let Turn::Closed(closed) = slot.take() else { panic!("not taken ahead") };
    assert_eq!(closed, 1);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (ahead, seen) = (Arc::clone(&slot), Arc::clone(&done));
    let claimed = std::thread::spawn(move || {
        let claimed = ahead.claim();
        (claimed, seen.load(std::sync::atomic::Ordering::SeqCst))
    });
    std::thread::sleep(Duration::from_millis(5));
    done.store(true, std::sync::atomic::Ordering::SeqCst);
    slot.waited();
    assert_eq!(claimed.join().unwrap(), (None, true), "claimed nothing, after the worker's wait");
}

/// `LARP_SUBMIT_AHEAD_WAIT` keeps the title's thread unless `worker`.
#[test]
fn a_written_submission_counts_as_one_and_waits_for_nothing_closed() {
    let closed = crate::list::thin_close(&[]);
    let written = crate::queue::WrittenDown::new(std::ptr::null(), closed);
    assert_eq!(written.lists(), 0);
    let written = super::Work::Written(std::sync::Arc::new(super::Prewait::new(written)));
    assert!(written.submits(), "outstanding like a detached submission");
    assert!(!super::Work::Call(Box::new(|| {})).submits());
    // No title list closed: nothing to wait for, nothing submitted.
    let closed = crate::list::thin_close(&[]);
    assert_eq!(closed.lists(), 0);
    assert!(closed.wait().is_empty());
}

#[test]
fn translation_wait_stays_on_the_title_thread_unless_worker() {
    assert!(!super::wait_here(None, false), "unset: title");
    assert!(super::wait_here(None, true), "unset with submit ahead on by default: worker");
    for default in [false, true] {
        for v in ["", "title", "TITLE", " Title ", "1", "0", "here", "workers"] {
            assert!(!super::wait_here(Some(v), default), "{v:?}: title");
        }
        for v in ["worker", "WORKER", " Worker "] {
            assert!(super::wait_here(Some(v), default), "{v:?}: worker");
        }
    }
}

/// Submit ahead defaults on via [`DEFAULT_ON`]; explicit values win over
/// either default (`LARP_SUBMIT_AHEAD=0` restores synchronous submission).
#[test]
fn submit_ahead_default_is_one_constant_and_explicit_values_win() {
    assert!(DEFAULT_ON, "promoted after DTVC A/B win; explicit =0 restores sync");
    for default in [false, true] {
        assert_eq!(switch(None, default), default);
        assert!(switch(Some("1"), default) && switch(Some(" yes "), default));
        assert!(!switch(Some("0"), default) && !switch(Some("off"), default));
    }
}

/// The idle spin backs off after dry spins and comes back after a park
/// that a call ended soon.
#[test]
fn idle_spin_backs_off_when_dry_and_rearms_on_a_quick_wake() {
    let mut spin = Spin::new();
    assert!(spin.on);
    for _ in 1..MISSES_TO_PARK {
        spin.spun(false);
        assert!(spin.on);
    }
    spin.spun(true);
    for _ in 1..MISSES_TO_PARK {
        spin.spun(false);
    }
    assert!(spin.on, "a found call starts the count again");
    spin.spun(false);
    assert!(!spin.on, "dry in a row: parks at once");
    spin.woke_after(REARM * 4);
    assert!(!spin.on, "a long park keeps it off");
    spin.woke_after(REARM);
    assert!(spin.on, "a call soon after parking: spins again");
}

#[test]
fn spin_until_returns_when_ready_or_after_its_budget() {
    let mut n = 0;
    assert!(spin_until(Duration::from_secs(5), || {
        n += 1;
        n == 100
    }));
    let began = std::time::Instant::now();
    assert!(!spin_until(Duration::from_micros(200), || false));
    assert!(began.elapsed() >= Duration::from_micros(200));
}

/// Only the default can adapt to a backlog of title submissions.
#[test]
fn send_as_prepared_keeps_frame_start_and_explicit_overrides() {
    for outstanding in 0..=64 {
        assert_eq!(super::allow_split(None, true, outstanding), outstanding < 2);
        assert!(super::allow_split(None, false, outstanding));
        assert!(super::allow_split(Some(true), true, outstanding));
        assert!(!super::allow_split(Some(false), false, outstanding));
    }
}

#[test]
fn overlapping_drains_wake_at_the_earliest_target() {
    let mut line = Line::new();
    line.pushed = 4;
    line.register_drain(2);
    line.register_drain(3);
    line.register_drain(3);
    assert!(!line.finish(1));
    assert!(line.finish(1));
    // The second waiter need not wake and register again.
    line.register_drain(4);
    assert_eq!(line.drains, [3, 4]);
    assert!(line.finish(1));
    assert!(line.finish(1));
    assert!(line.drains.is_empty());
}

/// Each call sends its own lists under its place in the line, and
/// anything else under none.
#[test]
fn own_lists_are_sent_under_their_calls_place() {
    let _guard = crate::queue::QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let before = Moment::now().calls;
    for i in 0..20 {
        let seen = Arc::clone(&seen);
        push(Work::Call(Box::new(move || {
            if i == 0 {
                // The rest go in one group behind this one.
                std::thread::sleep(Duration::from_millis(20));
            }
            let own = super::own_lists(super::sending);
            seen.lock().unwrap().push((own, super::sending(), Moment::now().calls));
        })));
    }
    wait_all(Drain::Other);
    let seen = seen.lock().unwrap();
    for (at, &(own, other, queued)) in (before + 1..).zip(seen.iter()) {
        assert_eq!((own, other), (at, 0));
        assert!(queued >= at);
    }
    assert_eq!(seen.len(), 20);
    assert_eq!(super::own_lists(super::sending), 0, "not on the worker");
}

#[test]
fn a_moment_covers_the_calls_queued_by_then_until_a_wait_is_passed() {
    let then = Moment { calls: 5, passed: 2 };
    assert!(then.covers_at(4, 2) && then.covers_at(5, 2));
    assert!(!then.covers_at(6, 2), "queued later");
    assert!(!then.covers_at(4, 3), "written before the wait was let go");
    assert!(!then.covers_at(0, 2), "a call that is not known");
}

/// The title writes a buffer and queues a call that reads it; for every
/// third call it writes behind the call and then lets go of a wait
/// before it. The buffer is read again only when no earlier read covers
/// the call, and each call finds its bytes.
#[test]
fn a_covered_call_finds_what_the_title_wrote_for_it() {
    use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
    const CALLS: u64 = 30_000;
    let [title, queued, let_go, passed] = [const { AtomicU64::new(0) }; 4];
    let mut covered = 0;
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for call in 1..=CALLS {
                if call % 3 != 0 {
                    title.store(call, Relaxed);
                }
                queued.store(call, Release);
                if call % 3 == 0 {
                    title.store(call, Relaxed);
                    let_go.store(call, Release);
                }
                if call % 64 == 0 {
                    std::thread::yield_now();
                }
            }
        });
        let (mut read, mut card) = (Moment::default(), 0);
        for call in 1..=CALLS {
            while queued.load(Acquire) < call {
                std::hint::spin_loop();
            }
            if call % 3 == 0 {
                while let_go.load(Acquire) < call {
                    std::hint::spin_loop();
                }
                passed.fetch_add(1, Release);
            }
            if read.covers_at(call, passed.load(Acquire)) {
                covered += 1;
            } else {
                read = Moment { calls: queued.load(Acquire), passed: passed.load(Acquire) };
                card = title.load(Relaxed);
            }
            assert!(card >= call, "call {call} finds {card}");
        }
    });
    assert!(covered < CALLS);
}

/// Calls run in strict FIFO order even past a full line, and `wait_all` waits for completion.
#[test]
fn calls_run_in_order_and_a_drain_waits_for_them() {
    // Hold `QUEUE_TEST` while this test makes `submitahead::busy()` true so
    // concurrent queue unit tests do not unexpectedly defer onto the worker.
    let _guard = crate::queue::QUEUE_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let seen = Arc::new(Mutex::new(Vec::new()));
    for i in 0..(super::MOST_QUEUED as u32 * 2) {
        let seen = Arc::clone(&seen);
        push(Work::Call(Box::new(move || {
            if i % 50 == 0 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            seen.lock().unwrap().push(i);
        })));
    }
    wait_all(Drain::Other);
    assert_eq!(*seen.lock().unwrap(), (0..(super::MOST_QUEUED as u32 * 2)).collect::<Vec<_>>());
}
