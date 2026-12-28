use std::cell::Cell;
use std::os::windows::io::{AsRawHandle, BorrowedHandle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{E_NOTIMPL, ERROR_TIMEOUT, HANDLE, WAIT_TIMEOUT};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW, D3D12_RESIDENCY_PRIORITY_MAXIMUM,
    D3D12_RESIDENCY_PRIORITY_MINIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{SetEvent, WaitForSingleObject};

use super::{
    GATE_WAIT, Priority, Publication, SETTLE_WAIT, flag_on, may_page_async, publication, room_of, wait_until,
};

#[test]
fn priority_switch_defaults_on_and_respects_opt_out() {
    assert!(flag_on(None));
    assert!(flag_on(Some("1")));
    assert!(flag_on(Some("")));
    for off in ["0", "off", "OFF", "false", "no", " NO "] {
        assert!(!flag_on(Some(off)), "{off:?}");
    }
}

#[test]
fn four_priority_tiers_stay_ordered_within_the_guaranteed_range() {
    let raw = |p: Priority| p.raw().0 as u32;
    assert_eq!(raw(Priority::Critical), D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32);
    assert_eq!(raw(Priority::Normal), D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32);
    assert_eq!(raw(Priority::Low), D3D12_RESIDENCY_PRIORITY_LOW.0 as u32);
    assert!((D3D12_RESIDENCY_PRIORITY_MINIMUM.0 as u32) < raw(Priority::Low));
    assert!(raw(Priority::Low) < raw(Priority::Normal));
    assert!(raw(Priority::Normal) < raw(Priority::Elevated));
    assert!(raw(Priority::Elevated) < raw(Priority::Critical));
    assert!(raw(Priority::Critical) < D3D12_RESIDENCY_PRIORITY_MAXIMUM.0 as u32);
    let buckets = [Priority::Critical, Priority::Elevated, Priority::Normal, Priority::Low].map(Priority::bucket);
    assert_eq!(buckets, [0, 1, 2, 3]);
}

#[test]
fn waits_are_bounded_short_for_title_slots_and_longer_for_submissions() {
    assert_eq!(SETTLE_WAIT, Duration::from_millis(50));
    assert_eq!(GATE_WAIT, Duration::from_secs(2));
}

#[test]
fn free_paging_fences_return_overflow_for_off_lock_release() {
    let mut pool = Vec::new();
    for i in 0..super::MAX_FREE_FENCES {
        assert_eq!(super::push_capped(&mut pool, i, super::MAX_FREE_FENCES), None);
    }
    assert_eq!(super::push_capped(&mut pool, 99, super::MAX_FREE_FENCES), Some(99));
    assert_eq!(pool.len(), 64);
}

#[test]
fn texture_admission_retries_once_after_relief_without_allowing_overbudget() {
    use std::cell::Cell;
    for (size, succeeds_on, calls) in [
        (8 << 30, 1, 1), (8 << 30, 2, 2), (8 << 30, 3, 2), (super::LARGE_CARD_VRAM, 2, 1),
    ] {
        let mut attempts = 0;
        let relieved = Cell::new(false);
        let result = super::enqueue_with_retry(|flags| {
            assert_eq!(flags, super::D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET);
            assert_eq!(relieved.get(), attempts == 1);
            attempts += 1;
            if attempts == succeeds_on { Ok(()) } else { Err(attempts) }
        }, || size, || assert!(!relieved.replace(true)));
        assert_eq!(attempts, calls);
        assert_eq!(relieved.get(), calls == 2);
        assert_eq!(result.is_ok(), succeeds_on <= calls);
    }
}

#[test]
fn async_paging_needs_room_and_no_backoff() {
    assert!(may_page_async(Some(256 << 20), false));
    assert!(may_page_async(None, false));
    assert!(!may_page_async(Some(0), false));
    assert!(!may_page_async(Some(256 << 20), true));
    assert!(!may_page_async(None, true));
}

#[test]
fn room_is_the_target_less_use_and_none_without_a_budget() {
    let figures = |budget: u64, used: u64| crate::cardmem::Figures { budget, system: budget, used };
    assert_eq!(room_of(None), None);
    assert_eq!(room_of(Some(figures(0, 5))), None);
    let f = figures(8 << 30, 1 << 30);
    assert_eq!(room_of(Some(f)), Some(f.target() - (1 << 30)));
    assert_eq!(room_of(Some(figures(8 << 30, 9 << 30))), Some(0));
}

#[test]
fn publication_reads_ready_waiting_and_lost() {
    assert_eq!(publication(3, 3), Publication::Ready);
    assert_eq!(publication(4, 3), Publication::Ready);
    assert_eq!(publication(2, 3), Publication::Waiting);
    assert_eq!(publication(u64::MAX, 3), Publication::Lost);
}

#[test]
fn completed_paging_fence_skips_event_registration() {
    let deadline = Instant::now() + Duration::from_secs(2);
    wait_until(7, deadline, || 7, |_| panic!("completed fence must not register")).unwrap();
}

#[test]
fn cpu_residency_wait_wakes_when_another_thread_signals_completion() {
    let completed = AtomicU64::new(0);
    let deadline = Instant::now() + Duration::from_secs(2);
    std::thread::scope(|scope| {
        wait_until(
            7,
            deadline,
            || completed.load(Ordering::Acquire),
            |event| {
                // SAFETY: the event handle stays open through the scoped thread.
                let event = unsafe { BorrowedHandle::borrow_raw(event.0) };
                let completed = &completed;
                scope.spawn(move || {
                    std::thread::sleep(Duration::from_millis(10));
                    completed.store(7, Ordering::Release);
                    // SAFETY: the event handle is still open.
                    unsafe { SetEvent(HANDLE(event.as_raw_handle())) }.unwrap();
                });
                Ok(())
            },
        )
        .unwrap();
    });
    assert!(Instant::now() < deadline);
}

#[test]
fn cpu_residency_wait_survives_a_stale_signal() {
    let event = Cell::new(None::<HANDLE>);
    let mut reports = [0, 0, 7].into_iter();
    let deadline = Instant::now() + Duration::from_secs(2);
    wait_until(
        7,
        deadline,
        || {
            // A stale wake, then the real one: each not-yet report
            // signals the event again, as the fence would at 7.
            let done = reports.next().unwrap();
            if done == 0
                && let Some(handle) = event.get()
            {
                // SAFETY: the event handle is still open.
                unsafe { SetEvent(handle) }.unwrap();
            }
            done
        },
        |handle| {
            event.set(Some(handle));
            // SAFETY: the event handle is still open.
            unsafe { SetEvent(handle) }
        },
    )
    .unwrap();
    assert!(Instant::now() < deadline);
    assert!(reports.next().is_none());
    // SAFETY: the event handle is still open.
    assert_eq!(unsafe { WaitForSingleObject(event.get().unwrap(), 0) }, WAIT_TIMEOUT);
}

#[test]
fn cpu_residency_wait_rejects_device_removal() {
    let deadline = Instant::now() + Duration::from_secs(2);
    let error = wait_until(1, deadline, || u64::MAX, |_| panic!("removed device must not register")).unwrap_err();
    assert_eq!(error.code(), DXGI_ERROR_DEVICE_REMOVED);
}

#[test]
fn cpu_residency_wait_rechecks_completion_at_the_deadline() {
    let mut reports = [0, 1].into_iter();
    wait_until(1, Instant::now(), || reports.next().unwrap(), |_| panic!("expired deadline must not register"))
        .unwrap();
    assert!(reports.next().is_none());
}

#[test]
fn stalled_paging_obeys_the_cpu_deadline() {
    for registration in [Ok(()), Err(E_NOTIMPL.into())] {
        let began = Instant::now();
        let limit = Duration::from_millis(5);
        let error = wait_until(1, began + limit, || 0, |_| registration).unwrap_err();
        assert_eq!(error.code(), ERROR_TIMEOUT.to_hresult());
        assert!(began.elapsed() >= limit);
        assert!(began.elapsed() < Duration::from_secs(2));
    }
}

#[test]
fn reclaim_state_waits_for_spill_hysteresis_headroom_and_cooldown() {
    use super::{
        RECLAIM_CALM_SAMPLES, RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState,
    };

    let t0 = Instant::now();
    let budget = 10 << 30;
    let sample = |secs: u64, used: u64, shared: u64, gpu_idle: bool| ReclaimSample {
        now: t0 + Duration::from_secs(secs),
        local_budget: budget,
        local_used: used,
        shared_used: shared,
        gpu_idle,
    };

    let mut st = ReclaimState::new();
    // Disabled or missing budget never acts.
    assert_eq!(st.step(sample(0, 11 << 30, 500 << 20, true), false, false), ReclaimAction::None);
    let mut zero_budget = sample(0, 5 << 30, 500 << 20, true);
    zero_budget.local_budget = 0;
    assert_eq!(st.step(zero_budget, true, false), ReclaimAction::None);

    // Calm baseline never triggers reclaim.
    assert_eq!(st.step(sample(1, 8 << 30, 200 << 20, true), true, false), ReclaimAction::None);

    // Explicit local over-budget marks spill, does not reclaim while over budget.
    assert_eq!(st.step(sample(2, 10500 << 20, 1200 << 20, true), true, false), ReclaimAction::None);
    assert!(st.spilled && st.observed_local_over);

    // Tight headroom (below max(512 MiB, 5% = 512 MiB)) keeps waiting.
    assert_eq!(st.step(sample(3, (10 << 30) - (256 << 20), 1200 << 20, true), true, false), ReclaimAction::None);

    // Calm samples with headroom wait for RECLAIM_CALM_SAMPLES; paging backoff blocks firing.
    for s in 0..RECLAIM_CALM_SAMPLES {
        let act = st.step(sample(4 + u64::from(s), 8 << 30, 1200 << 20, true), true, true);
        assert_eq!(act, ReclaimAction::None);
    }

    // Clearing backoff triggers priority-only when GPU isn't idle.
    assert_eq!(
        st.step(sample(7, 8 << 30, 1200 << 20, false), true, false),
        ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: false }
    );
    // A cycle that touched nothing still respects cooldown.
    st.record_cycle(t0 + Duration::from_secs(7), 1200 << 20, 0);
    assert_eq!(st.step(sample(10, 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);

    // After cooldown, idle GPU permits eviction + make-resident.
    let t1 = 7 + RECLAIM_COOLDOWN.as_secs();
    assert_eq!(
        st.step(sample(t1, 8 << 30, 1200 << 20, true), true, false),
        ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
    );
    st.record_cycle(t0 + Duration::from_secs(t1), 1200 << 20, 1);

    // No progress doubles cooldown.
    let t2 = t1 + RECLAIM_COOLDOWN.as_secs();
    assert_eq!(
        st.step(sample(t2, 8 << 30, 1200 << 20, true), true, false),
        ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
    );
    assert_eq!(st.cooldown, RECLAIM_COOLDOWN * 2);
    st.record_cycle(t0 + Duration::from_secs(t2), 1200 << 20, 1);

    // Before doubled cooldown expires, stays idle.
    assert_eq!(st.step(sample(t2 + 15, 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);

    // Measurable drop (>= 32 MiB) resets cooldown to base.
    let t3 = t2 + (RECLAIM_COOLDOWN * 2).as_secs();
    assert_eq!(
        st.step(sample(t3, 8 << 30, 1100 << 20, true), true, false),
        ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
    );
    assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
    assert!(st.cooldown <= RECLAIM_MAX_COOLDOWN);

    // Over-budget seen before any calm sample still reclaims instead of
    // mistaking the already-spilled shared usage for baseline.
    let mut cold = ReclaimState::new();
    assert_eq!(cold.step(sample(0, 11 << 30, 1200 << 20, true), true, false), ReclaimAction::None);
    for s in 1..RECLAIM_CALM_SAMPLES {
        assert_eq!(cold.step(sample(u64::from(s), 8 << 30, 1200 << 20, true), true, false), ReclaimAction::None);
    }
    assert_eq!(
        cold.step(sample(u64::from(RECLAIM_CALM_SAMPLES), 8 << 30, 1200 << 20, true), true, false),
        ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: true }
    );
}

#[test]
fn evict_then_make_resident_never_leaves_object_evicted_on_refusal() {
    use super::{EvictReclaimResult, evict_then_make_resident};
    let mut prio = false;
    let r = evict_then_make_resident(
        || prio = true,
        || Ok::<_, &str>(()),
        || Ok(()),
        || unreachable!(),
        || unreachable!(),
    );
    assert!(prio);
    assert_eq!(r, EvictReclaimResult::EnqueuedDenyOverbudget);

    let r2 = evict_then_make_resident(
        || {},
        || Ok::<_, &str>(()),
        || Err("overbudget"),
        || Ok(()),
        || unreachable!(),
    );
    assert_eq!(r2, EvictReclaimResult::EnqueuedAllowOverbudget);

    let r3 = evict_then_make_resident(
        || {},
        || Ok::<_, &str>(()),
        || Err("overbudget"),
        || Err("async failed"),
        || Ok(()),
    );
    assert_eq!(r3, EvictReclaimResult::SyncFallback);

    let r4 = evict_then_make_resident(
        || {},
        || Err("evict failed"),
        || unreachable!(),
        || unreachable!(),
        || unreachable!(),
    );
    assert_eq!(r4, EvictReclaimResult::EvictFailed("evict failed"));
}

#[test]
fn reclaim_state_detects_silent_shared_spike_and_retires_false_positive() {
    use super::{
        RECLAIM_CALM_SAMPLES, RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState,
    };
    let t0 = Instant::now();
    let sample = |secs: u64, shared: u64| ReclaimSample {
        now: t0 + Duration::from_secs(secs),
        local_budget: 12 << 30,
        local_used: 8 << 30,
        shared_used: shared,
        gpu_idle: true,
    };
    let mut st = ReclaimState::new();
    assert_eq!(st.step(sample(0, 180 << 20), true, false), ReclaimAction::None);
    // Shared jumps above 180 + 64 MiB without observed local breach.
    for s in 1..RECLAIM_CALM_SAMPLES {
        assert_eq!(st.step(sample(u64::from(s), 900 << 20), true, false), ReclaimAction::None);
    }
    let mut now_s = u64::from(RECLAIM_CALM_SAMPLES);
    let mut cooldown = RECLAIM_COOLDOWN;
    loop {
        let act = st.step(sample(now_s, 900 << 20), true, false);
        if act == ReclaimAction::None {
            assert!(!st.spilled, "false positive rebased once max backoff showed no drop");
            assert_eq!(st.baseline_shared, Some(900 << 20));
            break;
        }
        st.record_cycle(t0 + Duration::from_secs(now_s), 900 << 20, 1);
        now_s += cooldown.as_secs();
        cooldown = (cooldown * 2).min(RECLAIM_MAX_COOLDOWN);
        assert!(now_s < 1000, "backoff must converge and clear false positive");
    }
}

#[test]
fn priority_only_cycles_back_off_and_an_evening_shared_floor_is_rebased() {
    use super::{RECLAIM_COOLDOWN, RECLAIM_MAX_COOLDOWN, ReclaimAction, ReclaimSample, ReclaimState};
    let t0 = Instant::now();
    // No idle fence, as `crate::cardmem` steps it: refreshes only.
    let sample = |secs: u64, used: u64, shared: u64| ReclaimSample {
        now: t0 + Duration::from_secs(secs),
        local_budget: 13 << 30,
        local_used: used,
        shared_used: shared,
        gpu_idle: false,
    };
    let refresh = ReclaimAction::Reclaim { max_bytes: 256 << 20, max_items: 4, allow_evict: false };
    // Day: a calm floor. Dusk: the night's uploads raise the shared
    // floor to stay, the card keeping its headroom.
    let mut st = ReclaimState::new();
    assert_eq!(st.step(sample(0, 9 << 30, 200 << 20), true, false), ReclaimAction::None);
    let mut now_s = 1;
    let mut cycles = 0;
    loop {
        match st.step(sample(now_s, 9 << 30, 700 << 20), true, false) {
            ReclaimAction::None if !st.spilled => break,
            ReclaimAction::None => {}
            act => {
                assert_eq!(act, refresh);
                st.record_cycle(t0 + Duration::from_secs(now_s), 700 << 20, 4);
                cycles += 1;
            }
        }
        now_s += 1;
        assert!(now_s < 600, "priority-only refreshes must back off and rebase");
    }
    // Refreshes 15 s, 30 s and 60 s apart, none showing a drop: the floor
    // is the night's, not a spill.
    assert_eq!(cycles, 3);
    assert_eq!(st.baseline_shared, Some(700 << 20));
    assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
    assert_eq!(st.step(sample(now_s + 1, 9 << 30, 720 << 20), true, false), ReclaimAction::None);

    // A real spill past the budget: refreshes back off to the longest
    // cooldown and keep going; one that shows a drop returns to the
    // shortest.
    let mut st = ReclaimState::new();
    assert_eq!(st.step(sample(0, 9 << 30, 200 << 20), true, false), ReclaimAction::None);
    assert_eq!(st.step(sample(1, 14 << 30, 1200 << 20), true, false), ReclaimAction::None);
    let mut now_s = 2;
    let mut last_shared = 1200 << 20;
    while st.cooldown < RECLAIM_MAX_COOLDOWN {
        if st.step(sample(now_s, 9 << 30, last_shared), true, false) == refresh {
            st.record_cycle(t0 + Duration::from_secs(now_s), last_shared, 4);
        }
        now_s += 1;
        assert!(now_s < 600);
    }
    assert!(st.spilled, "a spill seen past the budget is never rebased away");
    last_shared -= 64 << 20;
    loop {
        if st.step(sample(now_s, 9 << 30, last_shared), true, false) == refresh {
            break;
        }
        now_s += 1;
        assert!(now_s < 900);
    }
    assert_eq!(st.cooldown, RECLAIM_COOLDOWN);
}
