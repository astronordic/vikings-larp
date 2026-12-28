use super::*;

#[test]
fn logs_only_the_flag_bytes_and_forwards_the_original_arguments() {
    const HEADPHONES: u32 = 2622041089;
    const CHANGED: u32 = 905682688;
    assert_eq!(logged_flag(HEADPHONES), 1);
    assert_eq!(logged_flag(CHANGED), 0);
    assert_eq!(logged_flag(CHANGED + 1), 1);

    unsafe extern "system" fn init(
        this: *mut c_void,
        device: *mut c_void,
        headphones: u32,
        changed: u32,
        config: *const c_void,
    ) -> u32 {
        // SAFETY: the test passes its own counter for the duration of the call.
        unsafe { *this.cast::<usize>() += 1 };
        if device.is_null()
            && headphones == HEADPHONES
            && changed == CHANGED
            && config.is_null()
        {
            0x101
        } else {
            1
        }
    }
    let mut calls = 0usize;
    let _hook = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
    let saved = ORIGINAL.swap(init as *const () as usize, Ordering::AcqRel);
    // SAFETY: the test initializer accepts a counter and null opaque arguments.
    let result = unsafe {
        hook_spatial_init(
            (&raw mut calls).cast(),
            std::ptr::null_mut(),
            HEADPHONES,
            CHANGED,
            std::ptr::null(),
        )
    };
    ORIGINAL.store(saved, Ordering::Release);
    assert_eq!(result, 0x101);
    assert_eq!(calls, 1);
}

/// Tests that put their own initializer behind the hook.
static HOOK: Mutex<()> = Mutex::new(());

/// A stand-in for the title's audio manager with the two counts set.
#[repr(C, align(16))]
struct Manager([u8; 0x540]);

fn manager(streams: u32, rings: u32) -> Manager {
    let mut m = Manager([0; 0x540]);
    m.0[STREAM_COUNT..STREAM_COUNT + 4].copy_from_slice(&streams.to_le_bytes());
    m.0[RING_COUNT..RING_COUNT + 4].copy_from_slice(&rings.to_le_bytes());
    m
}

#[test]
fn manager_counts_read_both_fields_and_refuse_a_null_manager() {
    let m = manager(0x0102_0304, 7);
    // SAFETY: a full stand-in manager, or null.
    unsafe {
        assert_eq!(manager_counts(m.0.as_ptr().cast()), Some((0x0102_0304, 7)));
        assert_eq!(manager_counts(std::ptr::null()), None);
        assert!(may_reenter(manager(0, 0).0.as_ptr().cast()));
        assert!(!may_reenter(std::ptr::null()));
        for (streams, rings) in [(1, 0), (0, 1), (2, 3)] {
            assert!(!may_reenter(manager(streams, rings).0.as_ptr().cast()));
        }
    }
}

/// A manager the failed init left with streams or rings makes the
/// fallback stop before it probes, enumerates or calls the title again,
/// both when entered directly and behind the hook.
#[test]
fn leftover_streams_or_rings_mean_no_extra_initializer_call() {
    static CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn failing(
        _: *mut c_void,
        _: *mut c_void,
        _: u32,
        _: u32,
        _: *const c_void,
    ) -> u32 {
        CALLS.fetch_add(1, Ordering::SeqCst);
        0x100
    }
    for (streams, rings) in [(0, 1), (1, 0), (4, 2)] {
        let mut m = manager(streams, rings);
        // SAFETY: a full stand-in manager; the device is null.
        let ret = unsafe {
            recover_spatial_init(
                failing,
                m.0.as_mut_ptr().cast(),
                std::ptr::null_mut(),
                1,
                0,
                std::ptr::null(),
                Instant::now(),
            )
        };
        assert_eq!(ret, 0);
    }
    assert_eq!(CALLS.load(Ordering::SeqCst), 0);

    let _hook = HOOK.lock().unwrap_or_else(PoisonError::into_inner);
    let saved = ORIGINAL.swap(failing as *const () as usize, Ordering::AcqRel);
    BACKOFF.lock().unwrap_or_else(PoisonError::into_inner).failed_at = None;
    let mut m = manager(0, 1);
    for _ in 0..2 {
        // SAFETY: a full stand-in manager, a null device and config; the
        // changed flag's low byte is 0, so no endpoint is queried.
        let ret = unsafe {
            hook_spatial_init(m.0.as_mut_ptr().cast(), std::ptr::null_mut(), 0, 0x100, std::ptr::null())
        };
        assert_eq!(ret & 0xFF, 0);
    }
    BACKOFF.lock().unwrap_or_else(PoisonError::into_inner).failed_at = None;
    ORIGINAL.store(saved, Ordering::Release);
    // Only the title's own two calls.
    assert_eq!(CALLS.load(Ordering::SeqCst), 2);
}

#[test]
fn a_pass_that_recovers_nothing_is_not_repeated_for_two_seconds() {
    use std::cell::Cell;

    let backoff = Mutex::new(Backoff::default());
    let t0 = Instant::now();
    let passes = Cell::new(0);
    let attempt = |at: Instant, result: u32| {
        with_backoff(&backoff, || at, 0x100, || {
            passes.set(passes.get() + 1);
            result
        })
    };
    let ms = Duration::from_millis;

    // Two failures 100 ms apart: one enumeration, then the title's own
    // failure is returned as it is.
    assert_eq!(attempt(t0, 0), 0);
    assert_eq!(attempt(t0 + ms(100), 0), 0x100);
    assert_eq!(attempt(t0 + ms(1_999), 1), 0x100);
    assert_eq!(passes.get(), 1);
    // Tried again from two seconds on.
    assert_eq!(attempt(t0 + RECOVERY_BACKOFF, 0), 0);
    assert_eq!(passes.get(), 2);
    assert_eq!(attempt(t0 + ms(4_000), 1), 1);
    assert_eq!(passes.get(), 3);
    // A recovery clears the wait: the next failure is tried at once.
    assert_eq!(attempt(t0 + ms(4_100), 0), 0);
    assert_eq!(passes.get(), 4);
}

/// While a pass runs, a second call (from another thread, or re-entered
/// from inside the pass) returns the title's failure without its own
/// pass; the flag is released when the pass returns or panics.
#[test]
fn a_second_call_during_a_pass_does_not_run_another() {
    use std::sync::mpsc;

    let backoff = Mutex::new(Backoff::default());
    let t0 = Instant::now();
    let ms = Duration::from_millis;

    // Re-entered from inside the pass.
    let nested = with_backoff(&backoff, || t0, 0x100, || {
        with_backoff(&backoff, || t0, 0x200, || unreachable!("a nested pass ran"))
    });
    assert_eq!(nested, 0x200);
    assert!(!backoff.lock().unwrap().in_progress);

    // From another thread while the first pass is held open.
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let shared = &backoff;
    let other = std::thread::scope(|scope| {
        let first = scope.spawn(move || {
            with_backoff(shared, || t0 + ms(10_000), 0x100, || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                1
            })
        });
        entered_rx.recv().unwrap();
        let other = with_backoff(&backoff, || t0 + ms(10_000), 0x300, || unreachable!("passes overlapped"));
        release_tx.send(()).unwrap();
        assert_eq!(first.join().unwrap(), 1);
        other
    });
    assert_eq!(other, 0x300);
    assert!(!backoff.lock().unwrap().in_progress);

    // A panicking pass releases the flag too; the next call runs.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_backoff(&backoff, || t0 + ms(20_000), 0x100, || panic!("pass failed"))
    }));
    assert!(panicked.is_err());
    assert!(!backoff.lock().unwrap_or_else(PoisonError::into_inner).in_progress);
    assert_eq!(with_backoff(&backoff, || t0 + ms(20_000), 0x100, || 1), 1);
}

fn cand(
    index: usize,
    id: &str,
    name: &str,
    form_factor: Option<u32>,
    spatial_ok: bool,
    format_count: u32,
) -> CandidateInfo {
    CandidateInfo {
        index,
        id: Some(id.to_string()),
        friendly_name: Some(name.to_string()),
        form_factor,
        spatial_ok,
        format_count,
    }
}

#[test]
fn skips_failed_virtual_sonar_and_ranks_physical_endpoints_first() {
    let candidates = vec![
        // Default virtual Sonar endpoint that failed.
        cand(
            0,
            "{sonar-game}",
            "SteelSeries Sonar - Gaming",
            Some(10),
            true,
            4,
        ),
        // Broken virtual cable (no spatial support).
        cand(
            1,
            "{vb-cable}",
            "CABLE Input (VB-Audio)",
            Some(10),
            false,
            0,
        ),
        // Unknown virtual endpoint that supports spatial.
        cand(
            2,
            "{sonar-chat}",
            "SteelSeries Sonar - Chat",
            Some(10),
            true,
            8,
        ),
        // HDMI monitor audio.
        cand(
            3,
            "{hdmi}",
            "NVIDIA High Definition Audio",
            Some(9),
            true,
            4,
        ),
        // Desktop speakers.
        cand(
            4,
            "{speakers}",
            "Speakers (Realtek Audio)",
            Some(1),
            true,
            2,
        ),
        // Physical headset (highest priority).
        cand(
            5,
            "{headset}",
            "Headphones (Arctis Nova Pro)",
            Some(3),
            true,
            2,
        ),
        // Endpoint with 0 formats must be excluded.
        cand(6, "{empty}", "Empty Spatial", Some(5), true, 0),
    ];

    let order = rank_fallback_candidates(&candidates, Some("{SONAR-GAME}"));
    assert_eq!(order, vec![5, 4, 3, 2]);
}

#[test]
fn ties_within_same_form_factor_prefer_higher_format_count_then_index() {
    let candidates = vec![
        cand(0, "{hp-a}", "Headphones A", Some(3), true, 2),
        cand(1, "{hp-b}", "Headset B", Some(5), true, 6),
        cand(2, "{hp-c}", "Headphones C", Some(3), true, 6),
    ];
    let order = rank_fallback_candidates(&candidates, None);
    assert_eq!(order, vec![1, 2, 0]);
}

#[test]
fn headphones_flag_matches_form_factor_or_preserves_original() {
    assert_eq!(headphones_flag_for_form_factor(Some(3), 0), 1);
    assert_eq!(headphones_flag_for_form_factor(Some(5), 0), 1);
    assert_eq!(headphones_flag_for_form_factor(Some(1), 1), 0);
    assert_eq!(headphones_flag_for_form_factor(Some(9), 1), 0);
    assert_eq!(headphones_flag_for_form_factor(Some(10), 1), 1);
    assert_eq!(headphones_flag_for_form_factor(None, 0), 0);
    for form_factor in [None, Some(10)] {
        let raw = headphones_flag_for_form_factor(form_factor, 0x1234_5601);
        assert_eq!(raw, 0x1234_5601);
        assert_eq!(logged_flag(raw), 1);
    }
}

#[test]
fn force_stereo_retry_restores_on_failure_and_keeps_on_success() {
    let mut flag: u8 = 0;

    // Failed retry must restore flag back to 0.
    let r_fail = unsafe {
        retry_with_force_stereo(&raw mut flag, || {
            assert_eq!(flag, 1);
            0x100
        })
    };
    assert_eq!(r_fail, 0x100);
    assert_eq!(flag, 0);

    // Successful retry returns non-zero and keeps flag at 1.
    let r_ok = unsafe {
        retry_with_force_stereo(&raw mut flag, || {
            assert_eq!(flag, 1);
            1
        })
    };
    assert_eq!(r_ok, 1);
    assert_eq!(flag, 1);

    // When flag is already non-zero, retry is skipped.
    let mut called = false;
    let r_skip = unsafe {
        retry_with_force_stereo(&mut flag, || {
            called = true;
            1
        })
    };
    assert_eq!(r_skip, 0);
    assert!(!called);
    assert_eq!(flag, 1);

    // Null pointer is a safe no-op.
    let r_null = unsafe { retry_with_force_stereo(std::ptr::null_mut(), || 1) };
    assert_eq!(r_null, 0);
}

#[test]
fn probe_does_not_invent_a_hresult_for_a_later_failure() {
    assert_eq!(
        SpatialStep::ActivateFailed(0x8889_0008).summary(),
        ("Activate(ISpatialAudioClient)", Some(0x8889_0008), 0)
    );
    assert_eq!(
        SpatialStep::EmptyFormats.summary(),
        ("IAudioFormatEnumerator::GetCount(0)", None, 0)
    );
    let (step, hr, count) = SpatialStep::FormatsAvailable { format_count: 4 }.summary();
    assert_eq!(hr, None);
    assert_eq!(count, 4);
    assert!(step.contains("unavailable"));
    assert!(SpatialStep::FormatsAvailable { format_count: 4 }.ready());
    assert!(!SpatialStep::EmptyFormats.ready());
}
