use super::*;
use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    CreateEventW, CreateMutexW, ReleaseMutex, SetEvent,
};

#[test]
fn short_sleep_hires_defaults_on_and_is_scoped_to_one_and_two_ms() {
    assert!(parse_short_sleep_hires(None));
    for off in [Some(""), Some("0"), Some("off"), Some("false"), Some("typo")] {
        assert!(!parse_short_sleep_hires(off), "{off:?}");
    }
    for on in ["1", " true ", "ON", "yes"] {
        assert!(parse_short_sleep_hires(Some(on)), "{on}");
    }
    assert!(short_sleep_hires_wait(1));
    assert!(short_sleep_hires_wait(2));
    for ms in [0, 3, 10, 13, 16, u32::MAX] {
        assert!(!short_sleep_hires_wait(ms), "{ms}");
    }
}

#[test]
fn only_the_loading_polls_take_the_wait_of_their_own() {
    for place in [0x1e1_011f, 0x1e1_018f, 0x1e1_01d7, 0x1e1_0287, 0x1c8_2ba3, 0x1c8_2c00, 0x23c_f729] {
        assert!(load_poll(place, 1), "{place:#x}");
        assert!(!load_poll(place + 1, 1), "{place:#x}");
        for ms in [0, 2, 33, u32::MAX] {
            assert!(!load_poll(place, ms), "{place:#x} {ms}");
        }
        assert!(!audio_pacer_wait(place, 1), "{place:#x}");
    }
    assert!(!load_poll(0, 1));
}

#[test]
fn load_poll_setting_never_waits_longer_than_the_title_asks() {
    assert_eq!(parse_load_poll_us(None), 800);
    assert_eq!(parse_load_poll_us(Some("typo")), 800);
    assert_eq!(parse_load_poll_us(Some("0")), 1000);
    assert_eq!(parse_load_poll_us(Some(" 400 ")), 400);
    assert_eq!(parse_load_poll_us(Some("5000")), 1000);
}

#[test]
fn only_the_two_sleeps_of_a_loading_tick_hand_over() {
    assert_eq!(hand_over_side(0x23c_f729, 1), Some(0));
    assert_eq!(hand_over_side(0x12_073e, 2), Some(1));
    for (place, ms) in [(0x23c_f729, 2), (0x12_073e, 1), (0x23c_f72a, 1), (0x12_073f, 2), (0, 1), (0, 2)] {
        assert_eq!(hand_over_side(place, ms), None, "{place:#x} {ms}");
    }
}

#[test]
fn each_side_of_a_hand_over_ends_the_others_sleep() {
    let events = event_pair().unwrap();
    // Nobody on the other side: the sleep runs its time.
    let begun = Instant::now();
    if !hand_over_sleep(&events, 0, 20_000) {
        return; // No high-resolution timer here: the title's own Sleep is used.
    }
    assert!(begun.elapsed() >= Duration::from_millis(15));
    // Both there: each ends long before its ten seconds, whoever comes first.
    for _ in 0..20 {
        let begun = Instant::now();
        std::thread::scope(|s| {
            for side in [0, 1] {
                s.spawn({
                    let events = &events;
                    move || assert!(hand_over_sleep(events, side, 10_000_000))
                });
            }
        });
        assert!(begun.elapsed() < Duration::from_secs(5));
    }
}

#[test]
fn thread_local_pacer_preserves_last_error_even_on_fallback() {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    std::thread::spawn(|| {
        for error in [123, 456] {
            // SAFETY: read and write this test thread's own error slot.
            unsafe { SetLastError(error) };
            let _ = sleep_precise(1000);
            assert_eq!(unsafe { GetLastError() }, error);
        }
    })
    .join()
    .unwrap();
}

#[test]
fn wait_hooks_follow_timer_and_spin_settings_and_preserve_the_selected_sleep_entry() {
    let module = module();
    let enabled = parse_wait_spin_us(std::env::var("LARP_WAIT_SPIN_US").ok().as_deref()) != 0
        || short_sleep_hires_enabled();
    for name in ["WaitForSingleObject", "WaitForSingleObjectEx"] {
        assert_eq!(module.exports.iter().any(|e| e.name == name), enabled);
    }
    let sleep = module.exports.iter().find(|e| e.name == "Sleep").unwrap();
    let expected = if workers::timing_enabled() {
        timed_Sleep
    } else {
        Sleep
    };
    assert_eq!(sleep.address, expected as *const () as usize);
}

#[test]
fn spin_setting_is_off_by_default_and_bounded() {
    assert_eq!(parse_wait_spin_us(None), 0);
    assert_eq!(parse_wait_spin_us(Some("0")), 0);
    assert_eq!(parse_wait_spin_us(Some(" 50 ")), 50);
    assert_eq!(parse_wait_spin_us(Some("200")), 200);
    assert_eq!(parse_wait_spin_us(Some("201")), MAX_WAIT_SPIN_US);
    assert_eq!(parse_wait_spin_us(Some("not-a-number")), 0);
}

#[test]
fn signaled_poll_result_is_returned_without_a_second_wait() {
    let mut calls = Vec::new();
    let result = wait_with_spin(100, 50, |timeout| {
        calls.push(timeout);
        WAIT_OBJECT_0
    });

    assert_eq!(result, WAIT_OBJECT_0);
    assert_eq!(calls, [0]);
}

#[test]
fn zero_timeout_is_not_extended_by_the_spin_window() {
    let mut calls = Vec::new();
    let result = wait_with_spin(0, 50, |timeout| {
        calls.push(timeout);
        WAIT_TIMEOUT
    });

    assert_eq!(result, WAIT_TIMEOUT);
    assert_eq!(calls, [0]);
}

#[test]
fn disabled_spin_uses_the_original_timeout_once() {
    let mut calls = Vec::new();
    let result = wait_with_spin(17, 0, |timeout| {
        calls.push(timeout);
        WAIT_TIMEOUT
    });

    assert_eq!(result, WAIT_TIMEOUT);
    assert_eq!(calls, [17]);
}

#[test]
fn final_wait_charges_only_whole_ms_and_preserves_infinite() {
    for (timeout, elapsed_us, remaining) in [
        (17, 199, 17),
        (17, 3_900, 14),
        (17, 17_000, 0),
        (u32::MAX, 17_000, u32::MAX),
    ] {
        let start = Instant::now();
        let mut now = start;
        let mut calls = Vec::new();
        let result = poll_then_wait(
            timeout,
            50,
            |ms| {
                calls.push(ms);
                if ms == 0 { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }
            },
            || std::mem::replace(&mut now, start + Duration::from_micros(elapsed_us)),
        );

        if remaining == 0 {
            assert_eq!(result, WAIT_TIMEOUT);
            assert_eq!(calls, [0]);
        } else {
            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(calls, [0, remaining]);
        }
    }
}

#[test]
fn polling_is_bounded_even_if_the_clock_stalls() {
    for step in [Duration::ZERO, Duration::from_nanos(500)] {
        let mut now = Instant::now();
        let mut reads = 0;
        let mut calls = Vec::new();
        let result = poll_then_wait(
            u32::MAX,
            MAX_WAIT_SPIN_US,
            |ms| {
                calls.push(ms);
                assert!(calls.len() <= MAX_POLLS as usize + 1);
                if ms == 0 { WAIT_TIMEOUT } else { WAIT_OBJECT_0 }
            },
            || {
                reads += 1;
                assert!(reads <= MAX_PAUSES_PER_POLL + 2);
                now += step;
                now
            },
        );
        assert_eq!(result, WAIT_OBJECT_0);
        assert_eq!(calls.pop(), Some(u32::MAX));
        let expected = if step.is_zero() {
            1
        } else {
            MAX_POLLS as usize
        };
        assert_eq!(calls.len(), expected);
        assert!(calls.iter().all(|&ms| ms == 0));
    }
}

#[test]
fn signaled_semaphore_consumes_one_permit_per_wait() {
    use windows_sys::Win32::System::Threading::CreateSemaphoreW;
    // SAFETY: unnamed semaphore with two permits, owned by this test.
    let raw = unsafe { CreateSemaphoreW(std::ptr::null(), 2, 2, std::ptr::null()) };
    assert!(!raw.is_null());
    let semaphore = unsafe { OwnedHandle::from_raw_handle(raw) };
    let mut calls = Vec::new();
    for _ in 0..2 {
        let result = wait_with_spin(100, MAX_WAIT_SPIN_US, |ms| {
            calls.push(ms);
            // SAFETY: the semaphore stays open throughout the wait.
            unsafe { host_wait_for_single_object(semaphore.as_raw_handle(), ms) }
        });
        assert_eq!(result, WAIT_OBJECT_0);
    }
    assert_eq!(calls, [0, 0]);
    assert_eq!(unsafe { host_wait_for_single_object(raw, 0) }, WAIT_TIMEOUT);
}

#[test]
fn non_timeout_statuses_are_returned_without_retrying() {
    for status in [0x80, u32::MAX] {
        let mut calls = 0;
        let result = wait_with_spin(17, 50, |_| {
            calls += 1;
            status
        });

        assert_eq!(result, status);
        assert_eq!(calls, 1);
    }
}

#[test]
fn alertable_waits_bypass_polling() {
    let mut calls = Vec::new();
    let result = wait_ex_with_spin(17, 50, 1, |timeout, alertable| {
        calls.push((timeout, alertable));
        WAIT_TIMEOUT
    });

    assert_eq!(result, WAIT_TIMEOUT);
    assert_eq!(calls, [(17, 1)]);
}

#[test]
fn precise_wait_consumes_one_signal_and_rearms_for_timeout() {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
    let event = unsafe { CreateEventW(std::ptr::null(), 0, 1, std::ptr::null()) };
    assert!(!event.is_null());
    // SAFETY: CreateEventW transferred the non-null handle to this test.
    let _owner = unsafe { OwnedHandle::from_raw_handle(event) };
    unsafe { SetLastError(456) };
    let acquired = precise_object_wait(event, 2);
    assert_eq!(unsafe { GetLastError() }, 456);
    if let Some(status) = acquired {
        assert_eq!(status, WAIT_OBJECT_0);
        assert_eq!(unsafe { host_wait_for_single_object(event, 0) }, WAIT_TIMEOUT);
        assert_eq!(precise_object_wait(event, 1), Some(WAIT_TIMEOUT));
        assert_ne!(unsafe { SetEvent(event) }, 0);
    }
    assert_eq!(WaitForSingleObjectEx(event, 1, 0), WAIT_OBJECT_0);
    assert_eq!(WaitForSingleObject(event, 2), WAIT_TIMEOUT);
}

#[test]
fn precise_wait_preserves_failure_error_after_cancellation() {
    use windows_sys::Win32::Foundation::{ERROR_INVALID_HANDLE, GetLastError, WAIT_FAILED};
    if let Some(result) = precise_object_wait(std::ptr::null_mut(), 1) {
        assert_eq!(result, WAIT_FAILED);
        assert_eq!(unsafe { GetLastError() }, ERROR_INVALID_HANDLE);
    }
}

#[test]
fn auto_reset_event_poll_consumes_the_signal_exactly_once() {
    // SAFETY: create and close an event owned by this test.
    let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
    assert!(!event.is_null());
    // SAFETY: event is valid and owned by this test.
    assert_ne!(unsafe { SetEvent(event) }, 0);

    let result = wait_ex_with_spin(u32::MAX, 50, 0, |timeout, alertable| unsafe {
        host_wait_for_single_object_ex(event, timeout, alertable)
    });
    assert_eq!(result, WAIT_OBJECT_0);

    // The successful poll was the caller's wait and consumed the auto-reset
    // signal; it must not be consumed a second time.
    // SAFETY: event remains valid until CloseHandle below.
    assert_eq!(
        unsafe { host_wait_for_single_object(event, 0) },
        WAIT_TIMEOUT
    );
    // SAFETY: close the handle created above.
    assert_ne!(unsafe { CloseHandle(event) }, 0);
}

#[test]
fn abandoned_mutex_result_is_returned_and_ownership_is_granted_once() {
    // SAFETY: create and close a mutex owned by this test.
    let mutex = unsafe { CreateMutexW(std::ptr::null(), 0, std::ptr::null()) };
    assert!(!mutex.is_null());

    let mutex_handle = mutex as usize;
    let owner = std::thread::spawn(move || {
        // SAFETY: the parent keeps the mutex handle open until this thread joins.
        assert_eq!(
            unsafe { host_wait_for_single_object(mutex_handle as HANDLE, u32::MAX) },
            WAIT_OBJECT_0
        );
        // Exiting while owning the mutex deliberately makes it abandoned.
    });
    owner.join().expect("mutex owner thread");

    let mut calls = Vec::new();
    let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| {
        calls.push(timeout);
        // SAFETY: the mutex remains valid and is not owned by another thread.
        unsafe { host_wait_for_single_object_ex(mutex, timeout, alertable) }
    });

    assert_eq!(result, 0x80); // WAIT_ABANDONED_0
    assert_eq!(calls, [0]);
    // SAFETY: WAIT_ABANDONED granted ownership to this thread.
    assert_ne!(unsafe { ReleaseMutex(mutex) }, 0);
    // SAFETY: close the mutex created above.
    assert_ne!(unsafe { CloseHandle(mutex) }, 0);
}

#[test]
fn signal_after_the_spin_window_is_seen_by_the_final_wait() {
    // SAFETY: create an event shared with the signaling test thread.
    let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
    assert!(!event.is_null());

    let signal_handle = event as usize;
    let signaler = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(5));
        // SAFETY: the parent keeps the event alive until this thread joins.
        assert_ne!(unsafe { SetEvent(signal_handle as HANDLE) }, 0);
    });

    let result = wait_ex_with_spin(1_000, 50, 0, |timeout, alertable| unsafe {
        host_wait_for_single_object_ex(event, timeout, alertable)
    });
    assert_eq!(result, WAIT_OBJECT_0);
    signaler.join().expect("event signaler thread");

    // SAFETY: close the handle created above after the signaler has joined.
    assert_ne!(unsafe { CloseHandle(event) }, 0);
}
