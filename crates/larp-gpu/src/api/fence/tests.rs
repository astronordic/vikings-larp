use super::*;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct TestFence(This);
// SAFETY: `Fence` synchronizes all mutable fields via atomics, `Mutex`, and `Condvar`.
unsafe impl Send for TestFence {}
unsafe impl Sync for TestFence {}

impl TestFence {
    fn new(initial: u64) -> Self {
        let mut out: This = std::ptr::null();
        let hr = create(std::ptr::null(), initial, 0, &FENCE_IIDS[0], &mut out);
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        Self(out)
    }

    fn ptr(&self) -> This {
        self.0
    }
}

impl Drop for TestFence {
    fn drop(&mut self) {
        release(self.0);
    }
}

#[derive(Clone, Copy)]
struct SendEvent(usize);
impl SendEvent {
    fn as_ptr(self) -> *mut c_void {
        self.0 as *mut c_void
    }
}

fn wait_until_true(flag: &AtomicBool, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while !flag.load(Ordering::Acquire) {
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

#[test]
fn null_event_returns_immediately_when_value_already_reached() {
    let f = TestFence::new(5);
    // The normal fast path exits before settlement and Condvar timing.
    assert_eq!(fence(f.ptr()).wait_null_event_with(5, || panic!("drained a fast hit"), || panic!("settled a fast hit")), S_OK);
    assert_eq!(set_event_on_completion(f.ptr(), 5, std::ptr::null_mut()), S_OK);
    assert_eq!(set_event_on_completion(f.ptr(), 3, std::ptr::null_mut()), S_OK);
}

#[test]
fn null_event_blocks_until_set_reaches_target_value() {
    let f = Arc::new(TestFence::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let f_w = Arc::clone(&f);
    let done_w = Arc::clone(&done);

    let waiter = std::thread::spawn(move || {
        let hr = set_event_on_completion(f_w.ptr(), 5, std::ptr::null_mut());
        done_w.store(true, Ordering::Release);
        hr
    });

    // Intermediate value below target must not unblock the waiter.
    set(f.ptr(), 3);
    std::thread::sleep(Duration::from_millis(20));
    assert!(!done.load(Ordering::Acquire));

    set(f.ptr(), 5);
    assert!(wait_until_true(&done, Duration::from_secs(2)));
    assert_eq!(waiter.join().unwrap(), S_OK);
}

#[test]
fn null_event_wakes_multiple_waiters_at_their_respective_thresholds() {
    let f = Arc::new(TestFence::new(0));
    let done_3 = Arc::new(AtomicBool::new(false));
    let done_5_a = Arc::new(AtomicBool::new(false));
    let done_5_b = Arc::new(AtomicBool::new(false));

    let spawn_waiter = |target: u64, flag: &Arc<AtomicBool>| {
        let f = Arc::clone(&f);
        let flag = Arc::clone(flag);
        std::thread::spawn(move || {
            let hr = set_event_on_completion(f.ptr(), target, std::ptr::null_mut());
            flag.store(true, Ordering::Release);
            hr
        })
    };

    let w3 = spawn_waiter(3, &done_3);
    let w5a = spawn_waiter(5, &done_5_a);
    let w5b = spawn_waiter(5, &done_5_b);

    set(f.ptr(), 3);
    assert!(wait_until_true(&done_3, Duration::from_secs(2)));
    std::thread::sleep(Duration::from_millis(20));
    assert!(!done_5_a.load(Ordering::Acquire));
    assert!(!done_5_b.load(Ordering::Acquire));

    set(f.ptr(), 5);
    assert!(wait_until_true(&done_5_a, Duration::from_secs(2)));
    assert!(wait_until_true(&done_5_b, Duration::from_secs(2)));
    assert_eq!(w3.join().unwrap(), S_OK);
    assert_eq!(w5a.join().unwrap(), S_OK);
    assert_eq!(w5b.join().unwrap(), S_OK);
}

#[test]
fn null_event_does_not_lose_signal_between_initial_check_and_wait() {
    // Exercises the window between the initial unlocked check and entering
    // `Condvar::wait` (including confirming `settle` runs without holding
    // `waiters`, so calling `set` inside or concurrently with `settle`
    // cannot deadlock or lose the wakeup).
    let f = Arc::new(TestFence::new(0));
    let settle_calls = AtomicUsize::new(0);
    let ptr = f.ptr();
    let hr = fence(ptr).wait_null_event_with(7, || {}, || {
        settle_calls.fetch_add(1, Ordering::Relaxed);
        set(ptr, 7);
    });
    assert_eq!(hr, S_OK);
    assert_eq!(settle_calls.load(Ordering::Relaxed), 1);

    // Repeated concurrent check-to-wait stress rounds: signaller races
    // directly against the waiter entering `wait_null_event_with`.
    for round in 1..=64u64 {
        let target = 10 + round;
        let f_s = Arc::clone(&f);
        let signaller = std::thread::spawn(move || {
            set(f_s.ptr(), target);
        });
        let hr = fence(f.ptr()).wait_null_event_with(target, || {}, || {
            std::thread::yield_now();
        });
        assert_eq!(hr, S_OK);
        signaller.join().unwrap();
    }
}

#[test]
fn non_null_event_registration_and_signal_behavior_unchanged() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let f = TestFence::new(1);
    // SAFETY: creating an unnamed manual-reset Win32 event.
    let ev_already = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    let ev_later = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!ev_already.is_null() && !ev_later.is_null());

    assert_eq!(set_event_on_completion(f.ptr(), 1, ev_already), S_OK);
    assert_eq!(unsafe { WaitForSingleObject(ev_already, 0) }, WAIT_OBJECT_0);

    assert_eq!(set_event_on_completion(f.ptr(), 4, ev_later), S_OK);
    assert_eq!(unsafe { WaitForSingleObject(ev_later, 0) }, WAIT_TIMEOUT);

    set(f.ptr(), 4);
    assert_eq!(unsafe { WaitForSingleObject(ev_later, 1000) }, WAIT_OBJECT_0);

    unsafe {
        CloseHandle(ev_already);
        CloseHandle(ev_later);
    }
}

#[test]
fn event_waiters_stay_inline_then_spill_without_losing_thresholds() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let f = TestFence::new(0);
    let events = [3, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1].map(|target| {
        // SAFETY: each registration owns a distinct manual-reset event until the last signal.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert!(!event.is_null());
        assert_eq!(set_event_on_completion(f.ptr(), target, event), S_OK);
        let waiters = fence(f.ptr()).waiters.lock().unwrap();
        assert_eq!(waiters.spilled(), waiters.len() > 2);
        (target, event)
    });
    for value in 1..=3 {
        set(f.ptr(), value);
        for (target, event) in events {
            // SAFETY: live handles owned by this test.
            let status = unsafe { WaitForSingleObject(event, 0) };
            assert_eq!(status, if value >= target { WAIT_OBJECT_0 } else { WAIT_TIMEOUT });
        }
    }
    assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
    for (_, event) in events {
        // SAFETY: all signals completed and no registration retains the handle.
        unsafe { CloseHandle(event) };
    }
}

#[test]
fn fast_path_signals_immediately_without_queuing_waiters() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let f = TestFence::new(10);
    // SAFETY: manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());

    assert_eq!(set_event_on_completion(f.ptr(), 10, event), S_OK);
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
    assert_eq!(set_event_on_completion(f.ptr(), 5, std::ptr::null_mut()), S_OK);
    assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire), 0);

    unsafe { CloseHandle(event) };
}

#[test]
fn set_and_set_event_on_completion_race_never_loses_wakeup() {
    use std::sync::Barrier;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

    const ITERS: u64 = 5_000;
    let f = Arc::new(TestFence::new(0));
    // SAFETY: creating a manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());

    let ready = Arc::new(Barrier::new(2));
    let done_step = Arc::new(Barrier::new(2));

    let f_sig = Arc::clone(&f);
    let r_sig = Arc::clone(&ready);
    let d_sig = Arc::clone(&done_step);
    let signaler = std::thread::spawn(move || {
        for target in 1..=ITERS {
            r_sig.wait();
            set(f_sig.ptr(), target);
            d_sig.wait();
        }
    });

    for target in 1..=ITERS {
        // SAFETY: valid event handle.
        unsafe { ResetEvent(event) };
        ready.wait();
        assert_eq!(set_event_on_completion(f.ptr(), target, event), S_OK);
        // SAFETY: valid event handle; must become signaled promptly with zero lost wakeups.
        let waited = unsafe { WaitForSingleObject(event, 5_000) };
        assert_eq!(waited, WAIT_OBJECT_0, "lost fence wakeup at target {target}");
        done_step.wait();
    }

    signaler.join().unwrap();
    // SAFETY: valid event handle.
    unsafe { CloseHandle(event) };
    assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire), 0);
}

#[test]
fn rewind_never_wakes_waiter_registered_after_rewind() {
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let f = TestFence::new(0);
    // SAFETY: manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());

    set(f.ptr(), 9);
    set(f.ptr(), 3);
    assert_eq!(set_event_on_completion(f.ptr(), 8, event), S_OK);
    // Must remain unsignaled after rewind to 3.
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

    set(f.ptr(), 8);
    assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    unsafe { CloseHandle(event) };
}

#[test]
fn concurrent_rewind_after_fast_path_load_never_signals_stale_event() {
    use std::sync::Barrier;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    let f = Arc::new(TestFence::new(9));
    // SAFETY: manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());
    let ev = SendEvent(event as usize);

    let fast_loaded = Arc::new(Barrier::new(2));
    let rewind_finished = Arc::new(Barrier::new(2));

    let f_w = Arc::clone(&f);
    let b_loaded = Arc::clone(&fast_loaded);
    let b_rewound = Arc::clone(&rewind_finished);
    let waiter = std::thread::spawn(move || {
        let _hook = test_hooks::on_after_fast_load(move || {
            // Fast path observed stale pre-rewind value `9 >= 8`; pause
            // while main thread rewinds to `3` and returns.
            b_loaded.wait();
            b_rewound.wait();
        });
        assert_eq!(set_event_on_completion(f_w.ptr(), 8, ev.as_ptr()), S_OK);
    });

    fast_loaded.wait();
    set(f.ptr(), 3);
    assert_eq!(value(f.ptr()), 3);
    rewind_finished.wait();
    waiter.join().unwrap();

    // Waiter must have re-checked after the rewind, left `event` unsignaled,
    // and registered `(8, event)` under `waiters`.
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
    assert_eq!(fence(f.ptr()).waiters.lock().unwrap().len(), 1);

    set(f.ptr(), 8);
    assert_eq!(unsafe { WaitForSingleObject(event, 1_000) }, WAIT_OBJECT_0);
    assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    unsafe { CloseHandle(event) };
}

#[test]
fn concurrent_rewind_drains_in_flight_fast_path_signal_before_returning() {
    use std::sync::Barrier;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

    let f = Arc::new(TestFence::new(9));
    // SAFETY: manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());
    let ev = SendEvent(event as usize);

    let before_signal = Arc::new(Barrier::new(2));
    let release_signal = Arc::new(Barrier::new(2));
    let drain_entered = Arc::new(Barrier::new(2));
    let rewind_done = Arc::new(AtomicBool::new(false));

    let f_fast = Arc::clone(&f);
    let b_sig = Arc::clone(&before_signal);
    let b_rel = Arc::clone(&release_signal);
    let fast_thread = std::thread::spawn(move || {
        let _hook = test_hooks::on_before_fast_set_event(move || {
            // Fast path pinned its `ThreadSlot` and re-validated `9 >= 8`;
            // pause right before calling `SetEvent`.
            b_sig.wait();
            b_rel.wait();
        });
        assert_eq!(set_event_on_completion(f_fast.ptr(), 8, ev.as_ptr()), S_OK);
    });

    before_signal.wait();

    let f_rew = Arc::clone(&f);
    let b_drain = Arc::clone(&drain_entered);
    let done_rew = Arc::clone(&rewind_done);
    let rewinder = std::thread::spawn(move || {
        let notified = AtomicBool::new(false);
        let _hook = test_hooks::on_drain_wait(move || {
            if !notified.swap(true, Ordering::AcqRel) {
                b_drain.wait();
            }
        });
        set(f_rew.ptr(), 3);
        done_rew.store(true, Ordering::Release);
    });

    // Deterministically observe that `set(3)` is blocked draining the
    // in-flight fast-path signal and has neither lowered `value` nor returned.
    drain_entered.wait();
    assert!(!rewind_done.load(Ordering::Acquire));
    assert_eq!(value(f.ptr()), 9);

    // Release `fast_thread` to complete `SetEvent` and exit its slot.
    release_signal.wait();
    rewinder.join().unwrap();

    // Once `set(3)` returns, the pre-rewind `SetEvent` has already completed;
    // resetting `event` immediately after `set(3)` observes no late signal.
    assert_eq!(value(f.ptr()), 3);
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
    unsafe { ResetEvent(event) };

    fast_thread.join().unwrap();
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
    assert!(fence(f.ptr()).waiters.lock().unwrap().is_empty());
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    unsafe { CloseHandle(event) };
}

#[test]
fn concurrent_rewind_after_fast_path_load_null_event_rechecks_under_lock() {
    use std::sync::Barrier;

    // Case 1: rewind 9 -> 3 while null-event caller waits for 8 => must not
    // return stale `S_OK`; must block until `set(8)` reaches target.
    {
        let f = Arc::new(TestFence::new(9));
        let loaded = Arc::new(Barrier::new(2));
        let rewound = Arc::new(Barrier::new(2));
        let done = Arc::new(AtomicBool::new(false));
        let (settling, blocked) = mpsc::channel();

        let (f_w, b_l, b_r, done_w) = (
            Arc::clone(&f),
            Arc::clone(&loaded),
            Arc::clone(&rewound),
            Arc::clone(&done),
        );
        let caller = std::thread::spawn(move || {
            let _hook = test_hooks::on_after_fast_load(move || {
                b_l.wait();
                b_r.wait();
            });
            let hr = fence(f_w.ptr()).wait_null_event_with(8, || {}, || settling.send(()).unwrap());
            done_w.store(true, Ordering::Release);
            hr
        });

        loaded.wait();
        set(f.ptr(), 3);
        rewound.wait();
        blocked.recv_timeout(Duration::from_secs(2)).unwrap();

        // Intermediate value below 8 must keep the caller blocked.
        set(f.ptr(), 7);
        std::thread::sleep(Duration::from_millis(20));
        assert!(!done.load(Ordering::Acquire));

        set(f.ptr(), 8);
        assert!(wait_until_true(&done, Duration::from_secs(2)));
        assert_eq!(caller.join().unwrap(), S_OK);
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    }

    // Case 2: rewind 9 -> 3 while null-event caller waits for 2 => still
    // returns `S_OK` after locked re-check without calling `settle`.
    {
        let f = Arc::new(TestFence::new(9));
        let loaded = Arc::new(Barrier::new(2));
        let rewound = Arc::new(Barrier::new(2));
        let settle_calls = Arc::new(AtomicUsize::new(0));

        let (f_w, b_l, b_r, sc) = (
            Arc::clone(&f),
            Arc::clone(&loaded),
            Arc::clone(&rewound),
            Arc::clone(&settle_calls),
        );
        let caller = std::thread::spawn(move || {
            let _hook = test_hooks::on_after_fast_load(move || {
                b_l.wait();
                b_r.wait();
            });
            fence(f_w.ptr()).wait_null_event_with(2, || {}, || {
                sc.fetch_add(1, Ordering::Relaxed);
            })
        });

        loaded.wait();
        set(f.ptr(), 3);
        rewound.wait();
        assert_eq!(caller.join().unwrap(), S_OK);
        assert_eq!(settle_calls.load(Ordering::Relaxed), 0);
        assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    }
}

#[test]
fn concurrent_rewind_drains_in_flight_unlocked_set_wakeup() {
    use std::sync::Barrier;
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::{CreateEventW, ResetEvent, WaitForSingleObject};

    let f = Arc::new(TestFence::new(0));
    // SAFETY: manual-reset Win32 event.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null());

    assert_eq!(set_event_on_completion(f.ptr(), 8, event), S_OK);
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);

    let before_signal = Arc::new(Barrier::new(2));
    let release_signal = Arc::new(Barrier::new(2));
    let drain_entered = Arc::new(Barrier::new(2));
    let rewind_done = Arc::new(AtomicBool::new(false));

    let f_sig = Arc::clone(&f);
    let b_sig = Arc::clone(&before_signal);
    let b_rel = Arc::clone(&release_signal);
    let signaler = std::thread::spawn(move || {
        let _hook = test_hooks::on_before_unlocked_set_signal(move || {
            b_sig.wait();
            b_rel.wait();
        });
        set(f_sig.ptr(), 9);
    });

    before_signal.wait();

    let f_rew = Arc::clone(&f);
    let b_drain = Arc::clone(&drain_entered);
    let done_rew = Arc::clone(&rewind_done);
    let rewinder = std::thread::spawn(move || {
        let notified = AtomicBool::new(false);
        let _hook = test_hooks::on_drain_wait(move || {
            if !notified.swap(true, Ordering::AcqRel) {
                b_drain.wait();
            }
        });
        set(f_rew.ptr(), 3);
        done_rew.store(true, Ordering::Release);
    });

    drain_entered.wait();
    assert!(!rewind_done.load(Ordering::Acquire));
    assert_eq!(value(f.ptr()), 9);

    release_signal.wait();
    rewinder.join().unwrap();

    assert_eq!(value(f.ptr()), 3);
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
    unsafe { ResetEvent(event) };

    signaler.join().unwrap();
    assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_TIMEOUT);
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
    unsafe { CloseHandle(event) };
}

#[test]
fn null_event_covered_by_a_queue_signal_skips_later_worker_calls_and_flights() {
    // The scope's readback: the title signalled 5 on a queue, the signal
    // sits behind flights, and the CPU waits for it. Only that signal's
    // `set` is waited for; the flights sent after it are not settled.
    let f = Arc::new(TestFence::new(0));
    asked(f.ptr(), 5);
    let drained = AtomicUsize::new(0);
    let f_s = Arc::clone(&f);
    let signaller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(15));
        set(f_s.ptr(), 5);
    });
    let hr = fence(f.ptr()).wait_null_event_with(
        5,
        || {
            drained.fetch_add(1, Ordering::Relaxed);
        },
        || panic!("settled every flight for a value a queue signal covers"),
    );
    assert_eq!(hr, S_OK);
    assert_eq!(drained.load(Ordering::Relaxed), 0);
    assert_eq!(value(f.ptr()), 5);
    signaller.join().unwrap();
}

#[test]
fn null_event_settles_when_no_queue_signal_covers_the_value() {
    // Asked for 4 only: a wait for 6 may be met by a write or a CPU
    // signal, so the flights are settled first, as before.
    let f = TestFence::new(0);
    asked(f.ptr(), 4);
    let settled = AtomicUsize::new(0);
    let ptr = f.ptr();
    let hr = fence(ptr).wait_null_event_with(
        6,
        || {},
        || {
            settled.fetch_add(1, Ordering::Relaxed);
            set(ptr, 6);
        },
    );
    assert_eq!(hr, S_OK);
    assert_eq!(settled.load(Ordering::Relaxed), 1);
}

#[test]
fn a_rewind_drops_the_covering_signal_and_the_wait_settles_again() {
    let f = Arc::new(TestFence::new(5));
    asked(f.ptr(), 9);
    assert!(fence(f.ptr()).signal_coming(8));
    let settled = Arc::new(AtomicUsize::new(0));
    let (f_w, settled_w) = (Arc::clone(&f), Arc::clone(&settled));
    let waiter = std::thread::spawn(move || {
        let ptr = f_w.ptr();
        let drained = std::cell::Cell::new(false);
        fence(ptr).wait_null_event_with(
            8,
            || {
                assert!(!fence(ptr).signal_coming(8));
                assert!(!drained.replace(true));
            },
            || {
                assert!(drained.get());
                settled_w.fetch_add(1, Ordering::Relaxed);
                set(ptr, 8);
            },
        )
    });
    // Covered: the waiter sleeps without settling.
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(settled.load(Ordering::Relaxed), 0);
    // The rewind lowers what was asked; the next slice settles.
    set(f.ptr(), 2);
    assert!(!fence(f.ptr()).signal_coming(8));
    assert_eq!(waiter.join().unwrap(), S_OK);
    assert_eq!(settled.load(Ordering::Relaxed), 1);
    assert_eq!(value(f.ptr()), 8);
    assert_eq!(fence(f.ptr()).rewind_seq.load(Ordering::Acquire) & 1, 0);
}

#[test]
fn spin_until_ends_at_the_value_or_the_budget() {
    let f = Arc::new(TestFence::new(0));
    // Reached while spinning: no OS wait.
    let f_s = Arc::clone(&f);
    let flipper = std::thread::spawn(move || set(f_s.ptr(), 1));
    assert!(spin_until(|| fence(f.ptr()).reached(1) || { std::thread::yield_now(); false }, Duration::from_secs(5)));
    flipper.join().unwrap();
    // Never reached: gives up once the budget has passed, promptly.
    let began = Instant::now();
    assert!(!spin_until(|| fence(f.ptr()).reached(2), NULL_EVENT_SPIN));
    let took = began.elapsed();
    assert!(took >= NULL_EVENT_SPIN && took < Duration::from_millis(250), "{took:?}");
}

#[test]
fn null_event_met_by_the_drain_neither_settles_nor_sleeps() {
    // Reached by the time the drain returns (the signal ran on the
    // submit-ahead worker): neither settles nor sleeps.
    let f = TestFence::new(0);
    let ptr = f.ptr();
    let hr = fence(ptr).wait_null_event_with(3, || set(ptr, 3), || panic!("settled a value already met"));
    assert_eq!(hr, S_OK);
}
