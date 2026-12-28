use super::*;

#[test]
fn a_slow_driver_probe_is_waited_out_after_the_warm_call_returns() {
    let (entered, ready) = std::sync::mpsc::channel();
    let worker = std::thread::Builder::new().name("larp-cache-probe".into()).spawn(move || {
        entered.send(()).unwrap();
        std::thread::sleep(Duration::from_secs(1));
    }).unwrap();
    ready.recv().unwrap();
    let found = wait_for_cache_probe(Instant::now());
    let completed = worker.is_finished();
    worker.join().unwrap();
    assert!(found && completed);
}

#[test]
fn the_watchdog_is_fed_through_the_startup_probe() {
    assert!(!cache_needs_watchdog(false, false));
    assert!(cache_needs_watchdog(true, false));
    assert!(cache_needs_watchdog(false, true));
}

#[test]
fn bulk_phases_refit_and_warm_workers_require_their_reserve_after_pressure() {
    let mut q = Queue::new();
    q.automatic = Some(4);
    q.begin_phase();
    q.push(&Arc::new(Pending::new(Vec::new(), None)), QUEUED);
    q.recovery.as_mut().unwrap().add_warm(4);
    let working = |q: &mut Queue, ram| {
        (0..8).filter(|&w| !q.pause_for_memory(w, || Some((20 * GIB, ram)))).count()
    };
    assert_eq!(working(&mut q, 11 * GIB), 8);
    assert_eq!(working(&mut q, GIB - 1), 1);
    assert_eq!(working(&mut q, RESUME_BYTES), 4);
    assert_eq!(working(&mut q, 10 * GIB), 6);
    assert_eq!(working(&mut q, 11 * GIB), 8);
    q.end_phase(false);
    q.begin_phase();
    assert_eq!(working(&mut q, 5 * GIB / 2), THROTTLED_WORKERS);
}

#[test]
fn intel_caps_automatic_workers_and_respects_explicit_counts() {
    let wide = WorkerPlan { steady: 18, initial: 20, spawn: 24 };
    let capped = WorkerPlan { steady: 16, initial: 16, spawn: 16 };
    assert_eq!(cap_compilers(wide, Some(24), None, true), (capped, Some(16)));
    assert_eq!(cap_compilers(wide, None, Some(24), true), (wide, None));
    assert_eq!(cap_compilers(wide, Some(24), None, false), (wide, Some(24)));
}

#[test]
fn deferred_jobs_reserve_a_worker_and_skip_stale_claims() {
    assert!(drains_deferred(0, 8, 2, 0, true));
    assert!(!drains_deferred(1, 8, 2, 0, true));
    assert!(!drains_deferred(0, 1, 8, 0, true));
    assert!(!drains_deferred(0, 8, 2, 1, true));
    assert!(!drains_deferred(0, 8, 2, 0, false));
    assert!(!drains_deferred(2, 8, 8, 0, true));
    let mut q = Queue::new();
    let stale = Arc::new(Pending::new(Vec::new(), None));
    let fresh = Arc::new(Pending::new(Vec::new(), None));
    q.deferred.extend(std::iter::repeat_n(stale.clone(), DEFERRED_SCAN));
    q.deferred.push_back(fresh.clone());
    assert!(!q.has_jobs());
    assert_eq!(q.push(&stale, REQUESTED), Some(true));
    assert!(q.pop_deferred(0).is_none());
    assert!(Arc::ptr_eq(&q.pop_requested(0).unwrap(), &stale));
    assert!(Arc::ptr_eq(&q.pop_deferred(0).unwrap(), &fresh));
    assert_eq!(fresh.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn a_start_waits_for_a_variant_only_if_it_was_made_or_drawn_before() {
    assert!(variant_can_wait(false, false));
    assert!(!variant_can_wait(true, false), "has a blob: made in milliseconds");
    assert!(!variant_can_wait(false, true), "drawn before");
}

#[test]
fn waiting_variants_are_made_only_out_of_the_world_and_after_all_else() {
    // Those that serve what is asked for stay free, and one always does.
    for (cap, requested_cap, workers, first) in [(2, 3, 8, 3), (2, 3, 4, 3), (2, 3, 3, 2), (1, 2, 2, 1), (1, 1, 1, 1)] {
        assert_eq!(first_background_worker(requested_cap, workers), first);
        for worker in 0..workers {
            let parked = matches!(Work::for_worker(worker, cap, requested_cap, false), Work::Parked);
            assert!(!parked || drains_background(worker, first, workers, 0, true, false));
            assert!(worker >= first || !drains_background(worker, first, workers, 0, true, false));
        }
    }
    assert!(!drains_background(7, 3, 8, 1, true, false), "others are waiting");
    assert!(!drains_background(7, 3, 8, 0, true, true), "the world is drawn");
    assert!(!drains_background(7, 3, 8, 0, false, false), "the start is not over");
    let mut q = Queue::new();
    let p = Arc::new(Pending::new(Vec::new(), None));
    q.background.push_back(p.clone());
    assert!(!q.has_jobs(), "holds nothing back");
    // A draw that asks for it first takes it from the background.
    assert_eq!(q.push(&p, REQUESTED), Some(true));
    assert!(q.pop_background(0).is_none());
    assert!(Arc::ptr_eq(&q.pop_requested(0).unwrap(), &p));
}

/// Takes `p` out of a lane of the workers' own queue: how often it was there.
pub(super) fn taken_from_queue(lane: usize, p: &Arc<Pending>) -> usize {
    let lane = &mut QUEUE.lock().unwrap_or_else(|e| e.into_inner()).requested[lane];
    let before = lane.len();
    lane.retain(|q| !Arc::ptr_eq(p, q));
    before - lane.len()
}

#[test]
fn the_world_waits_of_a_frame_share_what_they_really_wait() {
    let waited = |spent: &FrameBudget, frame, budget| {
        let p = Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None);
        let started = Instant::now();
        wait_shared(&p, frame, started, spent, budget);
        assert!(p.slow.load(Ordering::Relaxed), "left to the workers");
        started.elapsed()
    };
    let (spent, budget) = (FrameBudget::new(), Duration::from_millis(300));
    // What the frame does before a wait and between two is no wait, and
    // neither is a pipeline that is ready.
    let made = Pending::new(Vec::new(), None);
    assert!(made.made.set(None).is_ok());
    wait_shared(&made, 7, Instant::now(), &spent, budget);
    assert!(!made.slow.load(Ordering::Relaxed));
    std::thread::sleep(budget);
    assert!(waited(&spent, 7, budget) >= budget / 2, "the frame has waited for nothing yet");
    // Then it has waited its time: the next one is given up on at once.
    assert!(waited(&spent, 7, budget) < budget);
    // The next frame has its own.
    assert!(waited(&spent, 8, budget) >= budget);
}

#[test]
fn only_effects_in_play_share_the_waits_of_a_frame() {
    let pass = |stage, state| Pending::new(vec![test_shader(stage, "0123456789abcdef")], state);
    let screen = |blended| Some(Arc::new(GraphicsState::test_screen_pass(blended)));
    let effect = pass("pixel", screen(true));
    assert!(shares_frame_wait(&effect, true));
    assert!(!shares_frame_wait(&effect, false), "a load's one-time draw");
    assert!(!shares_frame_wait(&pass("pixel", screen(false)), true), "replaces its target");
    assert!(!shares_frame_wait(&pass("pixel", Some(Arc::new(GraphicsState::default()))), true), "writes no colour");
    assert!(!shares_frame_wait(&pass("compute", None), true));
    // Let go as cold and drawn again: waited for, also if an earlier wait
    // gave up on it.
    effect.slow.store(true, Ordering::Relaxed);
    effect.mark_evicted();
    assert!(!shares_frame_wait(&effect, true));
    assert!(!effect.slow.load(Ordering::Relaxed));
}

#[test]
fn world_wait_is_bounded_and_marks_slow() {
    let p = Arc::new(Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None));
    assert_eq!(worker_wait_limit(&p, false), Some(Duration::from_secs(4)));
    let bound = Duration::from_millis(50);
    let started = Instant::now();
    wait_for_worker(&p, 42, started, Some(bound));
    assert!(started.elapsed() >= bound);
    assert!(p.slow.load(Ordering::Relaxed));
    assert!(p.made.get().is_none());
    // A second request must leave the slow job for a worker, even if
    // it could otherwise be claimed for synchronous compilation.
    p.queue_state.store(REQUESTED, Ordering::Relaxed);
    let waited_for = |playing, frame| {
        TEST_IN_PLAY.set(Some(playing));
        wait_until_ready(&p, frame);
        TEST_IN_PLAY.set(None);
        assert_eq!(p.queue_state.load(Ordering::Relaxed), REQUESTED);
        assert!(p.made.get().is_none());
        taken_from_queue(LANE_WAITED, &p)
    };
    assert_eq!(waited_for(true, 43), 0, "given up on in play: no thread stands still for it");
    assert_eq!(waited_for(false, 44), 1, "a load waits for it in each frame");

    let compute = Pending::new(vec![test_shader("compute", "0123456789abcdef")], None);
    assert_eq!(worker_wait_limit(&compute, false), Some(lasting_wait().max(Duration::from_secs(10))));
    wait_for_worker(&compute, 44, Instant::now(), Some(Duration::ZERO));
    assert!(compute.slow.load(Ordering::Relaxed));
}

#[test]
fn cull_wait_is_unbounded_in_world() {
    for stage in ["pixel", "compute"] {
        let mut shader = test_shader(stage, "0123456789abcdef");
        Arc::get_mut(&mut shader).unwrap().cull = true;
        let p = Pending::new(vec![shader], None);
        assert_eq!(worker_wait_limit(&p, false), None);
    }
}

#[test]
fn a_start_gives_up_only_when_nothing_moves() {
    let limit = Some(Duration::from_secs(3));
    let start = Instant::now();
    let at = |s| start + Duration::from_secs(s);
    let mut p = Patience::new(5, start);
    assert!(!p.over(5, false, at(1), limit));
    assert!(!p.over(5, false, at(2), limit));
    assert!(!p.over(6, false, at(3), limit)); // one finished
    assert!(!p.over(6, false, at(900), limit)); // the PC slept
    assert!(!p.over(6, true, at(901), limit)); // still reading the list
    assert!(!p.over(6, false, at(902), limit));
    assert!(!p.over(6, false, at(903), limit));
    assert!(!p.over(6, false, at(904), None)); // switched off
    assert!(p.over(6, false, at(905), limit));
}

#[test]
fn startup_wait_is_unbounded() {
    let p = Pending::new(Vec::new(), None);
    let phases = PhasePreloads::default();
    phases.during(|| {
        let limit = worker_wait_limit(&p, phases.enabled(false));
        assert_eq!(limit, None);
        // The waiter must stay until publication, even after a spurious wake.
        std::thread::scope(|scope| {
            let waiter = scope.spawn(|| {
                let now = Instant::now();
                let started = now.checked_sub(Duration::from_secs(11)).unwrap_or(now);
                wait_for_worker(&p, 7, started, limit);
            });
            std::thread::sleep(Duration::from_millis(50));
            notify_done();
            std::thread::sleep(Duration::from_millis(50));
            let returned_early = waiter.is_finished();
            assert!(p.made.set(None).is_ok());
            notify_done();
            waiter.join().unwrap();
            assert!(!returned_early);
            assert!(!p.slow.load(Ordering::Relaxed));
        });
    });
}

#[test]
fn long_compile_requires_one_continuous_job() {
    let starts = CompileStarts::default();
    let t = Instant::now();
    let first = starts.begin(t);
    let second = starts.begin(t + Duration::from_millis(600));
    drop(first);
    assert!(!starts.has_long_compile(t + Duration::from_millis(1200)));
    let third = starts.begin(t + Duration::from_millis(1300));
    assert!(starts.has_long_compile(t + Duration::from_millis(1600)));
    drop(second);
    assert!(!starts.has_long_compile(t + Duration::from_millis(1600)));
    drop(third);
    assert!(!starts.has_long_compile(t + Duration::from_secs(5)));
}

#[test]
fn warning_schedule() {
    let mut next = FIRST_WARNING;
    let warnings: Vec<_> = (0..=41).filter(|&s| warning_due(Duration::from_secs(s), &mut next)).collect();
    assert_eq!(warnings, [5, 10, 20, 40]);
}

#[cfg(feature = "diagnostics")]
#[test]
fn drop_evidence_distinguishes_preload_admission_from_tier_and_prior_warming() {
    let p = Pending::new(Vec::new(), None);
    p.mark_preload_drawn();
    assert_eq!(p.first_request_frame(), None);
    assert_eq!(p.evidence.request_age_ms(), None);
    assert_eq!(p.evidence.make_kind(), "unknown");
    p.evidence.record_make(false, false, true, false);
    assert_eq!(p.evidence.make_kind(), "warming");
    p.evidence.record_make(false, true, false, false);
    assert_eq!(p.evidence.make_kind(), "preload");
    p.warmed.store(true, Ordering::Relaxed);
    p.asked.store(0, Ordering::Relaxed);
    assert_eq!(p.first_request_frame(), Some(0));
    p.evidence.record_make(false, false, false, true);
    assert_eq!(p.evidence.make_kind(), "requested");
    p.evidence.record_make(false, true, false, true);
    assert_eq!(p.evidence.make_kind(), "requested");
}

#[cfg(feature = "diagnostics")]
#[test]
fn late_drop_and_panicked_make_do_not_strand_diagnostic_records() {
    let late = Pending::new(Vec::new(), None);
    assert!(late.made.set(None).is_ok());
    late.report_drops();
    note_dropped(&late);
    assert!(late.dropped.lock().unwrap().is_none());

    let pending = Pending::new(Vec::new(), None);
    note_dropped(&pending);
    assert!(pending.dropped.lock().unwrap().is_some());
    pending.make_with(|_| panic!("test interrupted publication"));
    assert!(pending.dropped.lock().unwrap().is_none());
}

#[test]
fn worker_limits_follow_the_cpu_and_the_memory_unless_asked() {
    assert_eq!(worker_limits(32, Some(128), None), (24, 24));
    assert_eq!(worker_limits(32, Some(16), None), (4, 4));
    assert_eq!(worker_limits(32, Some(128), Some(12)), (12, 12));
}

const GIB: u64 = 1 << 30;

#[test]
fn gameplay_requests_stay_below_normal_until_a_blocking_wait_donates() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        // SAFETY: querying this test thread synchronously.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        let slots = [WorkerSlot::new(), WorkerSlot::new()];
        let _registered = slots[1].register_current_thread();
        let mut current = Some(false);
        assert!(set_compile_priority(-1));
        let mut queue = Queue::new();
        for requested in [false, true] {
            let p = Arc::new(Pending::new(Vec::new(), None));
            queue.push(&p, if requested { REQUESTED } else { QUEUED });
            let p = queue.pop(1).unwrap();
            let mut guard = PipelineOwnerGuard::begin(p.clone(), &slots[1], 1, false, &mut current);
            guard.prepare();
            assert_eq!(priority(), -1);
            assert!(!claim(&p));
            std::thread::scope(|s| {
                s.spawn(|| donate_priority(&p, &slots, 1)).join().unwrap();
            });
            assert_eq!(priority(), 1);
            guard.prepare();
            assert_eq!(priority(), 1);
            drop(guard);
            assert_eq!(current, None);
            assert_eq!(priority(), -1);
            assert_eq!(p.owner.load(Ordering::Acquire), 0);
        }
    }).join().unwrap();
}

#[test]
fn blocking_wait_before_worker_claim_donates_only_for_that_job() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        let slot = WorkerSlot::new();
        let _registered = slot.register_current_thread();
        let mut current = Some(false);
        assert!(set_compile_priority(-1));
        let p = Arc::new(Pending::new(Vec::new(), None));
        let waiting = BlockingWait::enter(&p);
        let mut job = PipelineOwnerGuard::begin(p.clone(), &slot, 0, false, &mut current);
        job.prepare();
        // SAFETY: querying the calling thread.
        assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, BOOST_MAKER_LEVEL);
        drop(waiting);
        drop(job);
        assert_eq!(p.blocking.load(Ordering::Acquire), 0);
        // SAFETY: querying the calling thread.
        assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, -1);
    }).join().unwrap();
}

/// How many processors the calling thread selects (0: any).
fn selected_cpu_sets() -> u32 {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadSelectedCpuSets};
    let (mut ids, mut count) = ([0u32; 64], 0u32);
    // SAFETY: the array holds as many ids as said, and outlives the call.
    assert_ne!(unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), ids.as_mut_ptr(), 64, &mut count) }, 0);
    count
}

fn select_one_cpu_set() {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, SetThreadSelectedCpuSets};
    // SAFETY: the buffer's true size is passed, and the first record is
    // read only after the call filled it.
    unsafe {
        let mut sets = [std::mem::zeroed::<SYSTEM_CPU_SET_INFORMATION>(); 256];
        let mut len = 0;
        let size = std::mem::size_of_val(&sets) as u32;
        assert_ne!(GetSystemCpuSetInformation(sets.as_mut_ptr(), size, &mut len, GetCurrentProcess(), 0), 0);
        let id = sets[0].Anonymous.CpuSet.Id;
        assert_ne!(SetThreadSelectedCpuSets(GetCurrentThread(), &id, 1), 0);
    }
    assert_eq!(selected_cpu_sets(), 1);
}

#[test]
fn a_compile_a_draw_stands_at_runs_on_any_core() {
    std::thread::spawn(|| {
        let slots = [WorkerSlot::new()];
        let _registered = slots[0].register_current_thread();
        let mut current = Some(false);
        // Nothing waits: it stays where the background work goes.
        select_one_cpu_set();
        let p = Arc::new(Pending::new(Vec::new(), None));
        let mut job = PipelineOwnerGuard::begin(p.clone(), &slots[0], 0, false, &mut current);
        job.prepare();
        drop(job);
        assert_eq!((selected_cpu_sets(), current), (1, Some(false)));
        // A draw that comes to wait in the middle of the compile.
        let mut job = PipelineOwnerGuard::begin(p.clone(), &slots[0], 0, false, &mut current);
        job.prepare();
        donate_priority(&p, &slots, BOOST_MAKER_LEVEL);
        assert_eq!(selected_cpu_sets(), 0);
        drop(job);
        // The next look at the priority selects the background's again.
        assert_eq!(current, None);
        // One that waited before the worker took it.
        current = Some(false);
        select_one_cpu_set();
        let waiting = BlockingWait::enter(&p);
        let mut job = PipelineOwnerGuard::begin(p.clone(), &slots[0], 0, false, &mut current);
        job.prepare();
        assert_eq!(selected_cpu_sets(), 0);
        drop(waiting);
        drop(job);
        assert_eq!(current, None);
    }).join().unwrap();
}

#[test]
fn donation_before_bulk_prepare_does_not_leave_gameplay_at_normal_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        let slots = [WorkerSlot::new()];
        let _registered = slots[0].register_current_thread();
        let mut current = Some(false);
        assert!(set_compile_priority(-1));
        let p = Arc::new(Pending::new(Vec::new(), None));
        let mut job = PipelineOwnerGuard::begin(p.clone(), &slots[0], 0, true, &mut current);
        donate_priority(&p, &slots, 1);
        job.prepare();
        drop(job);
        assert_eq!(current, None);
        sync_worker_priority(false, &mut current);
        // SAFETY: synchronous query of the test thread.
        assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, -1);
    }).join().unwrap();
}

#[test]
fn a_finishing_pipeline_rejects_late_donations_and_keeps_its_successor() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        let slots = [WorkerSlot::new(), WorkerSlot::new()];
        let _registered = slots[0].register_current_thread();
        assert!(set_compile_priority(-1));
        let p = Arc::new(Pending::new(Vec::new(), None));
        std::thread::scope(|s| {
            let booster = s.spawn(|| {
                for _ in 0..2000 { donate_priority(&p, &slots, 1); }
            });
            let (mut a, mut b) = (None, None);
            for _ in 0..200 {
                let first = PipelineOwnerGuard::begin(p.clone(), &slots[0], 0, false, &mut a);
                let next = PipelineOwnerGuard::begin(p.clone(), &slots[1], 1, false, &mut b);
                drop(first);
                assert_eq!(p.owner.load(Ordering::Acquire), next.token);
                drop(next);
            }
            booster.join().unwrap();
        });
        // SAFETY: synchronous query of the test thread after both owners finished.
        assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, -1);
    }).join().unwrap();
}

#[cfg(panic = "unwind")]
#[test]
fn a_make_that_panics_wakes_waiters_and_the_same_worker_runs_the_next_job() {
    let first = Arc::new(Pending::new(Vec::new(), None));
    let second = Arc::new(Pending::new(Vec::new(), None));
    first.queue_state.store(MAKING, Ordering::Relaxed);
    second.queue_state.store(MAKING, Ordering::Relaxed);
    let before = FINISHED.load(Ordering::Relaxed);
    WAITING.fetch_add(2, Ordering::Relaxed);
    let waiting = first.clone();
    let (ready, registered) = std::sync::mpsc::sync_channel(0);
    let waiter = std::thread::spawn(move || {
        let _waiter = DoneWaiter::enter();
        let mut guard = DONE.0.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + Duration::from_secs(5);
        ready.send(()).unwrap();
        loop {
            let remaining = deadline.checked_duration_since(Instant::now()).expect("waiter deadline");
            let (next, timeout) = DONE.1.wait_timeout(guard, remaining).unwrap_or_else(|e| e.into_inner());
            // A late predicate check alone would pass if nobody notified us.
            assert!(!timeout.timed_out(), "pipeline completion did not wake its waiter");
            guard = next;
            if waiting.made.get().is_some() {
                break;
            }
        }
        assert!(matches!(waiting.made.get(), Some(None)));
    });
    registered.recv_timeout(Duration::from_secs(5)).unwrap();
    // Ensure the waiter actually released the lock to sleep.
    drop(DONE.0.lock().unwrap_or_else(|e| e.into_inner()));
    first.asked.store(0, Ordering::Relaxed);
    let requested = std::cell::Cell::new(false);
    first.late_us.store(1, Ordering::Relaxed);
    worker_makes(&first, Instant::now(), |_| {
        requested.set(super::super::blobs::draw_waiting());
        super::super::blobs::unless_on_disk(true, || panic!("index out of bounds in translation"));
    });
    waiter.join().unwrap();
    // make_with catches panics, including failed assertions.
    assert!(requested.get());
    assert!(!super::super::blobs::draw_waiting());
    assert_eq!(WAITING.load(Ordering::Relaxed), 1);
    assert_eq!(BUSY.load(Ordering::Relaxed), 0);
    assert_eq!(first.queue_state.load(Ordering::Relaxed), MAKING);
    assert_eq!(first.late_us.load(Ordering::Relaxed), 0, "late no more");
    assert!(peek(&first).is_none());
    let observed = std::cell::Cell::new(None);
    worker_makes(&second, Instant::now(), |p| {
        let initial = super::super::blobs::draw_waiting();
        p.asked.store(0, Ordering::Relaxed);
        observed.set(Some((initial, super::super::blobs::draw_waiting())));
        let _ = p.made.set(None);
    });
    assert_eq!(observed.get(), Some((false, true)));
    assert!(!super::super::blobs::draw_waiting());
    assert!(matches!(second.made.get(), Some(None)));
    assert_eq!(WAITING.load(Ordering::Relaxed), 0);
    assert_eq!(BUSY.load(Ordering::Relaxed), 0);
    assert_eq!(FINISHED.load(Ordering::Relaxed), before + 2);
}

#[test]
fn pipeline_banner_startup_follows_the_render_wait_after_hold() {
    let startup = |hold, at_phases, waiting, of| {
        pipeline_banner_visible("startup", false, hold, at_phases, waiting, of)
    };
    assert!(startup(true, false, 0, 8)); // HOLD's idle interval.
    assert!(!startup(false, false, 20, 20)); // Constructors alone do not count.
    assert!(startup(false, true, 20, 20));
    assert!(startup(false, true, 1, 20));
    assert!(!startup(false, true, 0, 20)); // Drained before the fence clears.
    assert!(!startup(false, false, 10, 10)); // Gameplay.
    assert!(startup(false, true, 1, 2)); // Even a small second batch can block.
}

#[test]
fn pipeline_banner_respects_hide_and_default_batch_threshold() {
    assert!(!pipeline_banner_visible("startup", true, true, false, 1, 1));
    assert!(!pipeline_banner_visible("startup", true, false, true, 10, 10));
    for mode in ["off", "0"] {
        assert!(!pipeline_banner_visible(mode, false, true, false, 10, 10));
        assert!(!pipeline_banner_visible(mode, false, false, true, 10, 10));
    }
    assert!(pipeline_banner_visible("", false, true, false, 1, 1));
    for at_phases in [false, true] {
        assert!(!pipeline_banner_visible("", false, false, at_phases, 1, 9));
        assert!(pipeline_banner_visible("", false, false, at_phases, 1, 10));
        assert!(!pipeline_banner_visible("", false, false, at_phases, 0, 10));
    }
}

#[test]
fn stalled_queue_tracks_completions_and_reports_once_per_stall() {
    let start = Instant::now();
    let mut watch = StallWatch::default();
    let mut reports = Vec::new();
    for (seconds, waiting, finished) in [
        (0, 5022, 10),
        (29, 5022, 10),
        (30, 5022, 11), // A new submission replaced a completed job.
        (59, 5022, 11),
        (60, 5022, 11),
        (91, 5022, 11),
        (92, 5023, 11), // A submission also resets the timer.
        (121, 5023, 11),
        (122, 5023, 11),
        (123, 3, 5031),
        (153, 3, 5031),
        (154, 0, 5034),
        (200, 0, 5034),
    ] {
        watch.check(waiting, finished, start + Duration::from_secs(seconds), || {
            reports.push(seconds);
            true
        });
    }
    assert_eq!(reports, [60, 122, 153]);
}

#[test]
fn stalled_tail_finds_a_single_startup_job_in_a_large_map() {
    let mut map = FastMap::with_capacity_and_hasher(100_000, Default::default());
    let done = Arc::new(Pending::new(Vec::new(), None));
    for i in 0..8192 {
        map.insert(i.to_string(), done.clone());
    }
    assert!(stalled_jobs(&map, false).is_none());
    assert!(stalled_jobs(&map, true).unwrap().is_empty());
    let last = Arc::new(Pending::new(Vec::new(), None));
    last.queue_state.store(MAKING, Ordering::Relaxed);
    *map.values_mut().last().unwrap() = last.clone();
    let jobs = stalled_jobs(&map, true).unwrap();
    assert_eq!(jobs.len(), 1);
    assert_eq!(jobs[0].0, "making");
    assert!(Arc::ptr_eq(&jobs[0].1, &last));
    done.queue_state.store(QUEUED, Ordering::Relaxed);
    assert_eq!(stalled_jobs(&map, true).unwrap().len(), STALLED_TAIL);
}

#[test]
fn stalled_tail_retries_a_busy_snapshot_until_reported() {
    let start = Instant::now();
    let mut watch = StallWatch::default();
    let mut attempts = Vec::new();
    for seconds in [0, 30, 31, 61] {
        watch.check(4, 10, start + Duration::from_secs(seconds), || {
            attempts.push(seconds);
            attempts.len() == 2
        });
    }
    assert_eq!(attempts, [30, 31]);
}

#[test]
fn stalled_tail_ignores_unqueued_released_and_failed_pipelines() {
    let p = Pending::new(Vec::new(), None);
    assert_eq!(p.pending_state(), None);
    for (state, name) in [(QUEUED, "queued"), (REQUESTED, "requested"), (MAKING, "making")] {
        p.queue_state.store(state, Ordering::Relaxed);
        assert_eq!(p.pending_state(), Some(name));
    }
    assert!(p.release_if_unasked());
    assert_eq!(p.pending_state(), None);
    p.queue_state.store(MAKING, Ordering::Relaxed);
    let _ = p.made.set(None);
    assert_eq!(p.pending_state(), None);
}

#[test]
fn fallback_claim_preserves_draws_on_either_side_of_warm_release() {
    // The producer released first. A late preload must not resurrect
    // the work, but a draw must still be able to take it exactly once.
    let released = Pending::new(Vec::new(), None);
    assert!(claim_without_workers(&released, QUEUED));
    assert!(released.release_if_unasked());
    assert!(!claim_without_workers(&released, QUEUED));
    assert_eq!(released.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
    released.asked.store(0, Ordering::Relaxed);
    assert!(claim_without_workers(&released, REQUESTED));
    assert!(!claim_without_workers(&released, REQUESTED));

    // The draw arrived first. The producer retains the answer, so no
    // other caller takes or releases this pipeline.
    let asked = Pending::new(Vec::new(), None);
    assert!(claim_without_workers(&asked, QUEUED));
    asked.asked.store(0, Ordering::Relaxed);
    assert!(!claim_without_workers(&asked, REQUESTED));
    assert!(!asked.release_if_unasked());
    assert_eq!(asked.queue_state.load(Ordering::Relaxed), MAKING);
    assert!(!asked.warmed.load(Ordering::Relaxed));
}

#[test]
fn replay_and_title_creation_share_one_queue_entry_until_a_draw() {
    let mut queue = Queue::new();
    let p = Arc::new(Pending::new(Vec::new(), None));
    p.mark_preload_drawn();
    assert_eq!(queue.push(&p, QUEUED), Some(true));
    assert_eq!(queue.push(&p, QUEUED), None);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    assert!(p.release_if_unasked());
    assert_eq!(queue.push(&p, QUEUED), None);
    assert_eq!(queue.push(&p, REQUESTED), Some(true));
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    assert!(queue.pop(0).is_none());
}

#[test]
fn wake_targets_match_worker_eligibility() {
    for bulk in [false, true] {
        for worker in 0..8 {
            let waiting = Work::for_worker(worker, 2, 3, bulk).signal();
            let notified = |priority| {
                Work::wake_targets(priority)
                    .iter()
                    .any(|work| std::ptr::eq(work.signal(), waiting))
            };
            assert_eq!(notified(QUEUED), bulk || worker < 2);
            assert_eq!(notified(REQUESTED), bulk || worker < 3);
        }
    }
}

#[test]
fn selective_startup_keeps_blocking_dispatches_and_draw_history() {
    assert!(preload_on_creation(true, true, TIER_NONE));
    assert!(preload_on_creation(true, false, TIER_DRAWN));
    for tier in [TIER_NONE, TIER_NO_DEPTH_SHADOW, TIER_NO_DEPTH_OTHER] {
        assert!(!preload_on_creation(true, false, tier));
        assert!(preload_on_creation(false, false, tier));
    }
}

#[test]
fn broad_graphics_retention_values() {
    for raw in ["", "auto", "off", "0", "unknown", "none", "drawn", " Drawn "] {
        assert_eq!(retention(raw), Retention::Drawn, "{raw:?}");
    }
    assert_eq!(retention(" BASE "), Retention::Base);
    assert_eq!(retention("all"), Retention::All);
    assert_eq!(retention("1"), Retention::All);
    assert_eq!(retention("on"), Retention::All);
}

#[test]
fn drawn_retention_releases_every_never_drawn_pipeline() {
    // Drawn: only drawn and preload-tier pipelines stay (decided outside
    // `extra_retention`); every never-drawn one is released after warming.
    assert!(!retention_admits(Retention::Drawn, false));
    assert!(!retention_admits(Retention::Drawn, true));
    // Base keeps never-drawn base pipelines, not their quad variants.
    assert!(retention_admits(Retention::Base, false));
    assert!(!retention_admits(Retention::Base, true));
    // All keeps both.
    assert!(retention_admits(Retention::All, false));
    assert!(retention_admits(Retention::All, true));
}

#[test]
fn retention_card_headroom_is_none_on_a_tight_budget() {
    let card = crate::cardmem::Figures { budget: 12 * GIB, system: 12 * GIB, used: 4 * GIB };
    assert_eq!(card_headroom(false, Some(card)), Some(8 * GIB));
    assert_eq!(card_headroom(true, Some(card)), Some(0));
    assert_eq!(card_headroom(true, None), Some(0));
    assert_eq!(card_headroom(false, None), None);
    let over = crate::cardmem::Figures { budget: 6 * GIB, system: 6 * GIB, used: 7 * GIB };
    assert_eq!(card_headroom(false, Some(over)), Some(0));
}

#[test]
fn extra_retention_pauses_on_low_vram_even_with_ram_to_spare() {
    let floor = 4 * GIB;
    let ram = || Some((64 * GIB, 48 * GIB));
    let card_resume = RETENTION_VRAM_FLOOR + PRELOAD_RECOVERY_MARGIN;
    let mut checks = RetentionChecks::default();
    assert!(checks.allows(floor, ram, || Some(8 * GIB)));
    let mut checks = RetentionChecks::default();
    assert!(!checks.allows(floor, ram, || Some(RETENTION_VRAM_FLOOR - 1)), "under 3 GiB of VRAM");
    for _ in 1..64 {
        assert!(!checks.allows(floor, ram, || panic!("early recovery check")));
    }
    // Recovery needs the band above the VRAM floor too.
    assert!(!checks.allows(floor, ram, || Some(card_resume - 1)));
    for _ in 1..64 {
        assert!(!checks.allows(floor, ram, || panic!("early recovery check")));
    }
    assert!(checks.allows(floor, ram, || Some(card_resume)));
    // A tight budget reads as no room at all.
    let mut checks = RetentionChecks::default();
    assert!(!checks.allows(floor, ram, || card_headroom(true, None)));
    // Unknown VRAM keeps the RAM-only decision.
    let mut checks = RetentionChecks::default();
    assert!(checks.allows(floor, ram, || None));
    // Near the VRAM floor every admission samples again.
    let mut checks = RetentionChecks::default();
    assert!(checks.allows(floor, ram, || Some(RETENTION_VRAM_FLOOR)));
    assert!(!checks.allows(floor, ram, || Some(RETENTION_VRAM_FLOOR - 1)));
}

#[test]
fn default_on_switches_turn_off_only_on_explicit_off_words() {
    assert!(switch_on(None));
    for on in ["1", "on", "yes", "", "bogus"] {
        assert!(switch_on(Some(on)), "{on:?}");
    }
    for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
        assert!(!switch_on(Some(off)), "{off:?}");
    }
}

#[test]
fn quad_variant_wait_budget_defaults_small_and_is_capped() {
    assert_eq!(parse_quad_wait_ms(None), QUAD_WAIT_DEFAULT);
    assert_eq!(parse_quad_wait_ms(Some("bogus")), QUAD_WAIT_DEFAULT);
    assert_eq!(parse_quad_wait_ms(Some(" 0 ")), Duration::ZERO);
    assert_eq!(parse_quad_wait_ms(Some("12")), Duration::from_millis(12));
    assert_eq!(parse_quad_wait_ms(Some("4000")), QUAD_WAIT_MOST);
    // Far under the 4 s a lasting wait may take in a frame.
    assert!(QUAD_WAIT_DEFAULT < Duration::from_millis(17));
}

#[test]
fn quad_variant_waits_share_one_budget_per_frame() {
    let budget = Duration::from_millis(4);
    let b = FrameBudget::new();
    // The first thread takes all that is left, the second none.
    let first = b.take(7, budget);
    assert_eq!(first, budget);
    assert_eq!(b.take(7, budget), Duration::ZERO);
    // What the first did not wait goes back to the frame.
    b.give_back(7, first, Duration::from_millis(1));
    assert_eq!(b.take(7, budget), Duration::from_millis(3));
    // A new frame has its own budget; a late give-back of an old frame
    // does not inflate it.
    assert_eq!(b.take(8, budget), budget);
    b.give_back(7, budget, Duration::ZERO);
    assert_eq!(b.take(8, budget), Duration::ZERO);
    // Nor can a delayed take re-open an old frame.
    assert_eq!(b.take(7, budget), Duration::ZERO);
    assert_eq!(b.take(8, budget), Duration::ZERO);
    // Late wakeups are charged in full to diagnostics, never refunded.
    assert_eq!(b.take(9, budget), budget);
    b.give_back(9, budget, Duration::from_millis(280));
    let _held = b.state.lock().unwrap();
    assert_eq!(b.take(9, budget), Duration::ZERO);
    // A zero budget never waits.
    assert_eq!(FrameBudget::new().take(1, Duration::ZERO), Duration::ZERO);
}

#[test]
fn wide_in_world_workers_use_idle_cores_only_on_large_cpus() {
    // 24-thread i9-12900K (8P+8E): 4 in-world workers, 5 for asked-for ones.
    assert_eq!(in_world_default_cap(24, true), 4);
    assert_eq!(in_world_requested_default(24, 4, true), 5);
    assert_eq!(in_world_default_cap(32, true), 4);
    // Unchanged under 24 threads (MiniXS #501: 2 on 6C/12T).
    for logical in [1, 4, 6, 8, 12, 16, 20] {
        let cap = in_world_default_cap(logical, true);
        assert_eq!(cap, in_world_default_cap(logical, false), "{logical}");
        assert_eq!(in_world_requested_default(logical, cap, true), in_world_requested_default(logical, cap, false));
    }
    assert_eq!(in_world_default_cap(12, true), 2);
    assert_eq!(in_world_requested_default(12, 2, true), 3);
    // Kill switch: the previous cap of 3.
    assert_eq!(in_world_default_cap(24, false), 3);
    assert_eq!(in_world_default_cap(64, false), 3);
    assert_eq!(in_world_requested_default(24, 3, false), 3);
    // An explicit cap above the default still raises the asked-for workers.
    assert_eq!(in_world_requested_default(24, 6, false), 6);
}

#[test]
fn tequila_defaults_keep_drawn_pipelines_and_fall_back_for_quad_variants() {
    assert_eq!(retention_from(None), Retention::Drawn);
    assert_eq!(retention_from(Some("0")), Retention::Drawn);
    assert_eq!(retention_from(Some("drawn")), Retention::Drawn);
    assert_eq!(retention_from(Some("base")), Retention::Base);
    assert_eq!(retention_from(Some("all")), Retention::All);
    assert!(!quad_variant_wait_requested(None));
    assert!(!quad_variant_wait_requested(Some("off")));
    assert!(quad_variant_wait_requested(Some("1")));
    assert!(!quad_variant_wait_requested(Some(" 0 ")));
}

#[test]
fn extra_retention_floor_rejects_unsafe_or_overflowing_values() {
    for raw in [None, Some("off"), Some("0"), Some("2047"), Some("18446744073709551615")] {
        assert_eq!(retention_floor(raw), 4 * GIB);
    }
    assert_eq!(retention_floor(Some(" 2560 ")), 2560 << 20);
    assert_eq!(retention_floor(Some("8192")), 8 * GIB);
}

#[test]
fn extra_retention_recovers_only_after_both_memory_limits_clear_the_band() {
    let floor = 4 * GIB;
    let resume = floor + (512 << 20);
    let mut checks = RetentionChecks::default();
    let card = || None;
    for low in [None, Some((floor - 1, resume)), Some((resume, floor - 1))] {
        assert!(checks.allows(floor, || Some((floor, floor)), card));
        assert!(!checks.allows(floor, || low, card));
        for sample in [(resume - 1, resume), (resume, resume - 1), (resume, resume)] {
            for _ in 1..64 {
                assert!(!checks.allows(floor, || panic!("early recovery check"), card));
            }
            assert_eq!(checks.allows(floor, || Some(sample), card), sample == (resume, resume));
        }
        for _ in 1..32 {
            assert!(checks.allows(floor, || panic!("early headroom check"), card));
        }
    }
}

#[test]
fn offline_compile_slots_follow_the_bulk_throttle() {
    // Not known, or at the throttle's line and over: every thread.
    assert_eq!(effective_compile_slots(24, None), 24);
    assert_eq!(effective_compile_slots(24, Some(64 * GIB)), 24);
    assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES)), 24);
    // Under it: as many as a throttled run keeps compiling.
    assert_eq!(effective_compile_slots(24, Some(COMMIT_LOW_BYTES - 1)), THROTTLED_WORKERS);
    assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES)), THROTTLED_WORKERS);
    assert_eq!(effective_compile_slots(24, Some(CRITICAL_BYTES - 1)), 1);
    assert_eq!(effective_compile_slots(24, Some(0)), 1);
    // Never more than asked, never none.
    assert_eq!(effective_compile_slots(1, Some(0)), 1);
    assert_eq!(effective_compile_slots(0, None), 1);
    assert_eq!(effective_compile_slots(0, Some(0)), 1);
}

pub(super) fn test_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        cull: false,
        container: Vec::new(),
        builder_spilled: OnceLock::new(),
        compile_started: Default::default(),
        translated: OnceLock::new(),
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
        unpromoted: OnceLock::new(),
        quad_unpromoted: OnceLock::new(),
        rr_raw: OnceLock::new(),
    })
}

#[test]
fn lazy_replay_can_select_the_recorded_transition_before_its_first_draw() {

    use super::super::created::{Record, replay_record};
    let mesh = test_shader("mesh", "308fb94acd6bff45");
    let mut base = Record::new(true);
    base.shader(&mesh);
    let mut material = Record::new(true);
    material.shader(&mesh);
    material.shader(&test_shader("pixel", "84115dd138edbac6"));
    let records = || vec![replay_record(&material), replay_record(&base)];
    let empty = HashSet::new();
    let mut list = records();
    select_lazy(&mut list, None, &empty, false);
    assert!(list.is_empty());
    let mut list = records();
    select_lazy(&mut list, None, &empty, true);
    assert_eq!(list.len(), 1);
    let live = Pending::new(vec![mesh.clone()], Some(Arc::new(GraphicsState::default())));
    assert_eq!(list[0].key(), live.key());
    let mut list = records();
    let drawn = HashSet::from([list[0].key()]);
    select_lazy(&mut list, Some((&drawn, &empty)), &empty, true);
    assert_eq!(list.len(), 2);
}

#[test]
fn transition_stages_require_the_exact_material_or_zero_target_mesh() {
    let mesh = ("mesh", "308fb94acd6bff45");
    let other = ("mesh", "87558b78c7580ac2");
    let vertex = ("vertex", "0260409b066ffdbe");
    let pixel = ("pixel", "cf9264a021fd83a4");
    let matches = |stages: &[(&str, &str)]| cut_limit(stages.iter().copied(), || true) > 0;
    assert!(matches(&[mesh]) && matches(&[other]));
    assert_eq!(cut_limit([mesh].into_iter(), || false), 0);
    assert!(!matches(&[("vertex", mesh.1)]));
    assert!(!matches(&[mesh, pixel]));
    assert!(matches(&[vertex, pixel]) && matches(&[pixel, vertex]));
    assert!(!matches(&[("mesh", vertex.1), pixel]));
    assert!(!matches(&[vertex, ("pixel", "84115dd138edbac6")]));
    assert!(!matches(&[vertex, pixel, mesh]));
}

#[test]
fn lazy_transition_uses_one_base_slot_and_preserves_draw_history() {
    let mesh = || Arc::new(Pending::new(
        vec![test_shader("mesh", "308fb94acd6bff45")],
        Some(Arc::new(GraphicsState::default())),
    ));
    let count = AtomicUsize::new(CUT_LIMIT - 1);
    let p = mesh();
    assert_eq!(p.preload_tier(), TIER_NO_DEPTH_SHADOW);
    assert!(!preload_on_creation(true, false, p.preload_tier()));
    mark_prediction(&p, true, false, false, &count);
    mark_prediction(&p, false, true, false, &count);
    assert_eq!(p.preload_tier(), TIER_NO_DEPTH_SHADOW);
    let other = Pending::new(vec![test_shader("mesh", "87558b78c7580ac2")], None);
    mark_prediction(&other, true, true, false, &count);
    assert_ne!(other.preload_tier(), TIER_PREDICTED);
    mark_prediction(&p, true, true, false, &count);
    mark_prediction(&p, true, true, false, &count);
    assert_eq!(count.load(Ordering::Relaxed), CUT_LIMIT);
    assert_eq!(p.preload_tier(), TIER_PREDICTED);
    assert!(preload_on_creation(true, false, p.preload_tier()));
    let excess = mesh();
    mark_prediction(&excess, true, true, false, &count);
    assert_ne!(excess.preload_tier(), TIER_PREDICTED);
    let quad = Pending::quad_of(&p);
    mark_prediction(&quad, true, true, true, &AtomicUsize::new(0));
    assert_eq!(quad.preload_tier(), TIER_NONE);
    p.mark_preload_drawn();
    mark_prediction(&p, true, true, true, &AtomicUsize::new(0));
    assert_eq!(p.preload_tier(), TIER_DRAWN);
}

#[test]
fn predictions_need_both_ram_limits_and_the_cards_streaming_reserve() {
    let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
    let ram = Some((floor, floor));
    let mut card = crate::cardmem::Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
    card.used = card.target() - card.reserve();
    assert!(prediction_room(ram, Some(card)));
    assert!(!prediction_room(None, Some(card)));
    assert!(!prediction_room(ram, None));
    assert!(!prediction_room(Some((floor - 1, floor)), Some(card)));
    assert!(!prediction_room(Some((floor, floor - 1)), Some(card)));
    card.used += 1;
    assert!(!prediction_room(ram, Some(card)));
    use PreloadNoDepthMode::*;
    assert_eq!(preload_floor_for(Auto, TIER_PREDICTED), Some(floor));
    for mode in [Off, Drawn, All, Force] {
        assert_eq!(preload_floor_for(mode, TIER_PREDICTED), None);
    }
}

#[test]
fn refused_sibling_remains_requestable_without_claiming_a_warm_blob() {
    let p = Arc::new(Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None));
    mark_prediction(&p, true, false, true, &AtomicUsize::new(0));
    let mut queue = Queue::new();
    assert_eq!(queue.push(&p, QUEUED), Some(true));
    assert_eq!(queue.preload_other.len(), 1);
    assert!(queue.preload_drawn.is_empty());
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    assert!(p.release_unasked(false));
    assert!(!p.warmed.load(Ordering::Relaxed));
    p.asked.store(1951, Ordering::Relaxed);
    assert_eq!(queue.push(&p, REQUESTED), Some(true));
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    assert!(!p.release_unasked(false));
    assert_eq!(p.queue_state.load(Ordering::Relaxed), MAKING);
}

#[test]
fn listed_quad_key_reuses_only_the_exact_recorded_names() {
    let vertex = "0123456789abcdef";
    let pixel = "fedcba9876543210";
    let graphics = Arc::new(GraphicsState::default());
    let p = Pending::new(
        vec![test_shader("vertex", vertex), test_shader("pixel", pixel)],
        Some(graphics.clone()),
    );
    let recorded = [("vertex", vertex.to_owned()), ("pixel", pixel.to_owned())];
    let key = listed_quad_key(&recorded, &p);
    assert!(matches!(key, Cow::Borrowed(_)));
    let bytes = format!("vertex{vertex}pixel{pixel}{}", graphics.describe());
    assert_eq!(key.as_ref(), &blake3::hash(bytes.as_bytes()).to_hex()[..32]);

    for changed in [
        vec![("mesh", vertex.to_owned()), recorded[1].clone()],
        vec![("vertex", pixel.to_owned()), recorded[1].clone()],
        vec![recorded[1].clone(), recorded[0].clone()],
        vec![recorded[0].clone()],
    ] {
        let key = listed_quad_key(&changed, &p);
        let names = changed.iter().map(|(stage, hash)| (*stage, hash.as_str()));
        assert_eq!(key, key_of(names, Some(&graphics)));
        assert_ne!(key, p.key());
    }
    assert_eq!(listed_quad_key(&recorded, &p), p.key());
}

#[test]
fn phase_wait_includes_listing_and_its_final_submission() {
    let active = AtomicBool::new(false);
    let waiting = AtomicU64::new(0);
    assert!(!phases_pending(&active, &waiting));
    let reader = Listing::begin(&active);
    assert!(phases_pending(&active, &waiting));
    waiting.store(1, Ordering::Relaxed);
    drop(reader);
    assert!(phases_pending(&active, &waiting));
    waiting.store(0, Ordering::Relaxed);
    assert!(!phases_pending(&active, &waiting));
    let reader = Listing::begin(&active);
    let unstarted = move || drop(reader);
    drop(unstarted);
    assert!(!phases_pending(&active, &waiting));
}

#[test]
fn refused_bind_records_first_request_without_caching_a_host() {
    let p = Arc::new(Pending::new(vec![test_shader("compute", "aa019efc022798de")], None));
    assert!(p.made.set(None).is_ok());
    let binding = Binding::new(p.clone());
    assert!(binding.peek().is_none());
    assert_eq!(p.asked.load(Ordering::Relaxed), u64::MAX);
    assert!(binding.ready().is_none());
    let first = p.asked.load(Ordering::Relaxed);
    assert_ne!(first, u64::MAX);
    assert!(binding.ready().is_none());
    assert_eq!(p.asked.load(Ordering::Relaxed), first);
    assert!(binding.cached.load(Ordering::Relaxed).is_null());
    assert_eq!(p.cold.load(Ordering::Relaxed), COLD_UNTRACKED);
}

#[test]
fn first_quad_bind_reuses_the_linked_preload() {
    let base = shared(Pending::new(
        vec![test_shader("vertex", "39091efc022798df")],
        Some(Arc::new(GraphicsState::default())),
    ));
    let prior = shared_quad(&base);
    prior.mark_preload_drawn();
    let binding = Binding::new(base);
    let linked = binding.pending().quad.get().unwrap().upgrade().unwrap();
    assert!(Arc::ptr_eq(&prior, &linked));
    let live = binding.quad();
    assert!(Arc::ptr_eq(&prior, live.pending()));
    assert_eq!(live.pending().preload_tier(), TIER_DRAWN);
}

#[test]
fn independently_reconstructed_graphics_share_base_and_quad() {
    let build = || shared(Pending::new(
        vec![test_shader("vertex", "39091efc022798de")],
        Some(Arc::new(GraphicsState::default())),
    ));
    let prior = build();
    prior.mark_preload_drawn();
    let live = build();
    assert!(Arc::ptr_eq(&prior, &live));
    assert_eq!(live.preload_tier(), TIER_DRAWN);
    let variant = shared(Pending::quad_of(&prior));
    assert!(Arc::ptr_eq(&variant, &shared(Pending::quad_of(&live))));
}

#[test]
fn selective_history_replays_only_exact_prior_bases_and_masks() {
    let drawn = HashSet::from(["base".to_owned(), quad_key("masked")]);
    let quads = HashSet::from(["legacy".to_owned()]);
    assert_eq!(drawn_history("base", &drawn, &quads), (true, false));
    assert_eq!(drawn_history("masked", &drawn, &quads), (true, true));
    assert_eq!(drawn_history("legacy", &drawn, &quads), (true, true));
    assert_eq!(drawn_history("other", &drawn, &quads), (false, false));
}

#[test]
fn listed_quad_key_follows_graphics_state_changes() {
    let recorded = [("vertex", "0123456789abcdef".to_owned())];
    let shaders = vec![test_shader("vertex", &recorded[0].1)];
    let mut state = Arc::new(GraphicsState::default());
    let original = Pending::new(shaders.clone(), Some(state.clone()));
    let before = listed_quad_key(&recorded, &original).into_owned();
    drop(original);

    let mask = [9u32, 0x0f0f_00ff];
    // SAFETY: a complete sample-mask subobject (type and u32 payload).
    assert!(unsafe { Arc::get_mut(&mut state).unwrap().read(9, mask.as_ptr().cast()) });
    let updated = Pending::new(shaders, Some(state.clone()));
    let after = listed_quad_key(&recorded, &updated);
    assert_ne!(after, before);
    let bytes = format!("vertex0123456789abcdef{}", state.describe());
    assert_eq!(after.as_ref(), &blake3::hash(bytes.as_bytes()).to_hex()[..32]);
}

#[test]
fn queue_tracks_each_shared_shader_once_and_quad_pixels_separately() {
    let shader = |stage| test_shader(stage, stage);
    let vertex = shader("vertex");
    let pixel = shader("pixel");
    let base = Arc::new(Pending::new(vec![vertex, pixel.clone()], None));
    let shared = Arc::new(Pending::new(base.shaders.clone(), None));
    let other = Arc::new(Pending::new(vec![shader("vertex")], None));
    let quad = Arc::new(Pending::quad_of(&base));
    let mut queue = Queue::new();
    for p in [&base, &shared, &other] {
        queue.push(p, QUEUED);
    }
    queue.push(&base, REQUESTED);
    assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &base));
    assert_eq!(queue.compiling.len(), 2);
    // Skip the shared stages while worker 0 compiles them.
    assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &other));
    queue.done(1);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &shared));
    assert!(queue.compiling.is_empty());

    queue.push(&quad, QUEUED);
    assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &quad));
    assert_eq!(queue.compiling, [(1, Arc::as_ptr(&pixel) as usize | 1)]);
    let again = Arc::new(Pending::quad_of(&base));
    queue.push(&again, REQUESTED);
    assert!(Arc::ptr_eq(&queue.pop(1).unwrap(), &again));
    assert!(queue.compiling.is_empty());
    let normal = Arc::new(Pending::new(base.shaders.clone(), None));
    queue.push(&normal, QUEUED);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &normal));
    assert!(queue.compiling.is_empty());
}


#[test]
fn worker_counts_fit_the_free_ram_at_the_start() {
    // Plenty free (or not known): as by CPU and installed RAM.
    assert_eq!(fit_to_free_ram((8, 8), None), (8, 8));
    assert_eq!(fit_to_free_ram((8, 8), Some(20 * GIB)), (8, 8));
    assert_eq!(fit_to_free_ram((12, 16), Some(48 * GIB)), (12, 16));
    assert_eq!(fit_to_free_ram((8, 8), Some(12 * GIB)), (8, 8));
    // Less: one worker per 1.5 GiB free.
    assert_eq!(fit_to_free_ram((8, 8), Some(9 * GIB)), (6, 6));
    assert_eq!(fit_to_free_ram((12, 16), Some(16 * GIB)), (10, 10));
    assert_eq!(fit_to_free_ram((8, 8), Some(6 * GIB - 1)), (3, 3));
    // Never under two, nor over what was given.
    assert_eq!(fit_to_free_ram((8, 8), Some(GIB)), (2, 2));
    assert_eq!(fit_to_free_ram((8, 8), Some(0)), (2, 2));
    assert_eq!(fit_to_free_ram((2, 4), Some(0)), (2, 2));
    assert_eq!(fit_to_free_ram((1, 1), Some(0)), (1, 1));
    // The burst count is never under the steady one.
    for avail in [0, GIB, 4 * GIB, 9 * GIB, 64 * GIB] {
        let (steady, held) = fit_to_free_ram((12, 16), Some(avail));
        assert!(held >= steady, "{avail}");
    }
}

#[test]
fn startup_recovery_respects_overrides_and_fitted_retirement() {
    let plan = |asked, in_world, recover| {
        worker_plan(12, Some(31), asked, Some(5 * GIB), in_world, recover)
    };
    assert_eq!(plan(None, None, false), WorkerPlan { steady: 3, initial: 3, spawn: 3 });
    assert_eq!(plan(None, None, true), WorkerPlan { steady: 3, initial: 3, spawn: 8 });
    for n in [1, 4, 12] {
        assert_eq!(plan(Some(n), None, true), WorkerPlan { steady: n, initial: n, spawn: n });
    }
    assert_eq!(plan(None, Some(12), true).steady, 3);
    let limited = plan(None, Some(2), true);
    for i in 0..limited.spawn {
        assert!(!leaves(i, limited.steady, true));
        assert_eq!(leaves(i, limited.steady, false), i >= 2);
    }
}

#[test]
fn startup_recovery_requires_a_full_interval_for_each_slot() {
    let mut recovery = StartupRecovery::new(3, 5);
    let start = Instant::now();
    let tick = Duration::from_millis(250);
    for i in 0..=8 {
        recovery.observe(Some(4 * PHYS_PER_WORKER), start + tick * i);
        assert_eq!(recovery.slots, if i < 8 { 3 } else { 4 });
    }
    // Concurrent admissions at the same instant cannot spend that
    // interval twice. A partial pool must stop at its actual size.
    for i in 8..=24 {
        recovery.observe(Some(14 * GIB), start + tick * i);
        assert_eq!(recovery.slots, if i < 16 { 4 } else { 5 });
    }
    recovery.observe(Some(RESUME_BYTES - 1), start + tick * 25);
    assert_eq!(recovery.slots, 3);
}

#[test]
fn startup_recovery_restarts_after_shortfall_missing_sample_or_gap() {
    let start = Instant::now();
    let tick = Duration::from_millis(250);
    let needed = 5 * PHYS_PER_WORKER;
    for interruption in [Some(needed - 1), None, Some(CRITICAL_BYTES - 1)] {
        let mut recovery = StartupRecovery::new(4, 8);
        for i in 0..8 {
            recovery.observe(Some(needed), start + tick * i);
        }
        recovery.observe(interruption, start + tick * 8);
        for i in 9..17 {
            recovery.observe(Some(needed), start + tick * i);
            assert_eq!(recovery.slots, 4);
        }
        recovery.observe(Some(needed), start + tick * 20);
        assert_eq!(recovery.slots, 4);
    }
}

#[test]
fn startup_recovery_fence_retires_only_reserves_while_hold_continues() {
    let plan = WorkerPlan { steady: 2, initial: 3, spawn: 8 };
    let mut queue = Queue::new();
    queue.finish_spawning(plan.initial, 5);
    let recovery = queue.recovery.as_mut().unwrap();
    assert_eq!(recovery.ceiling, 5);
    recovery.slots = 4; // One recovered worker and one parked reserve.
    assert!(!queue.retire_worker(3, &plan, true));
    queue.compiling.extend([(2, 10), (3, 11)]);
    queue.bulk_limit = BulkLimit::Critical;

    // AT_PHASES clears before the three-second HOLD idle interval.
    queue.end_phase(true);
    assert!(queue.recovery.is_none());
    assert_eq!(queue.bulk_limit, BulkLimit::Critical);
    let requested = Arc::new(Pending::new(Vec::new(), None));
    assert_eq!(queue.push(&requested, REQUESTED), Some(true));
    // Even full headroom can now admit only the fitted burst.
    assert!(!queue.pause_for_memory(2, || Some((16 * GIB, 16 * GIB))));
    assert_eq!(queue.bulk_limit, BulkLimit::Full);
    assert!(queue.recovery.is_none());
    for worker in 0..5 {
        assert_eq!(queue.retire_worker(worker, &plan, true), worker >= plan.initial);
    }
    assert_eq!(queue.compiling, [(2, 10)]);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &requested));

    // HOLD ends later. Its normal burst worker now leaves as well.
    queue.end_phase(false);
    assert_eq!(queue.bulk_limit, BulkLimit::Full);
    assert!(queue.retire_worker(2, &plan, false));
    assert!(!queue.retire_worker(1, &plan, false));
    assert!(queue.compiling.is_empty());
}

#[test]
fn startup_recovery_partial_spawn_cannot_reopen_a_finished_fence() {
    let plan = WorkerPlan { steady: 2, initial: 3, spawn: 8 };
    for started in 0..=plan.initial {
        let mut queue = Queue::new();
        queue.finish_spawning(plan.initial, started);
        assert!(queue.recovery.is_none());
        for worker in 0..started {
            assert!(!queue.retire_worker(worker, &plan, true));
        }
    }

    // The fence can run between planning the pool and publishing the
    // successful spawn count. A late worker must exit on its first poll.
    let mut queue = Queue::new();
    queue.end_phase(true);
    queue.finish_spawning(plan.initial, 5);
    assert!(queue.recovery.is_none());
    assert!(queue.retire_worker(3, &plan, true));
    assert!(!queue.retire_worker(2, &plan, true));
}

#[test]
fn startup_recovery_shares_bulk_checks_and_ends_even_during_phase_wait() {
    let mut queue = Queue::new();
    let queued = Arc::new(Pending::new(Vec::new(), None));
    let requested = Arc::new(Pending::new(Vec::new(), None));
    assert_eq!(queue.push(&queued, QUEUED), Some(true));
    assert_eq!(queue.push(&requested, REQUESTED), Some(true));
    queue.finish_spawning(3, 8);
    let needed = 4 * PHYS_PER_WORKER;
    for sample in [(needed - 1, needed), (needed, needed - 1)] {
        assert!(queue.pause_for_memory(3, || Some(sample)));
        assert!(queue.recovery.as_ref().unwrap().healthy.is_none());
    }
    assert!(!queue.pause_for_memory(2, || Some((needed, needed))));
    assert!(queue.recovery.as_ref().unwrap().healthy.is_some());
    assert_eq!(queue.pressure(8), None);
    assert!(queue.pause_for_memory(2, || Some((GIB, needed))));
    assert_eq!(queue.pressure(8).unwrap().slots, 2);
    assert!(queue.pause_for_memory(1, || Some((needed, GIB - 1))));
    assert_eq!(queue.pressure(8).unwrap().slots, 1);
    assert!(!queue.pause_for_memory(0, || panic!("worker zero must drain requests")));
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &requested));
    queue.end_phase(true); // HOLD ends first, still at the render-phase fence.
    assert!(queue.recovery.is_none());
    assert_eq!(queue.bulk_limit, BulkLimit::Critical);
    queue.end_phase(false);
    assert_eq!(queue.bulk_limit, BulkLimit::Full);
}

#[test]
fn bulk_limits_recover_in_stages_without_parking_the_last_worker() {
    let mut limit = BulkLimit::Full;
    for (bytes, count) in [
        (COMMIT_LOW_BYTES, 8),
        (COMMIT_LOW_BYTES - 1, 2),
        (CRITICAL_BYTES - 1, 1),
        (COMMIT_LOW_BYTES - 1, 1),
        (COMMIT_LOW_BYTES, 2),
        (RESUME_BYTES - 1, 2),
        (RESUME_BYTES, 8),
    ] {
        limit = limit.update(Some(bytes));
        assert_eq!(limit.slots(8), count);
    }
    assert_eq!(BulkLimit::Critical.update(None), BulkLimit::Full);
}

#[test]
fn progress_tracks_memory_pressure_even_when_counts_are_unchanged() {
    let mut queue = Queue::new();
    let p = Arc::new(Pending::new(Vec::new(), None));
    assert_eq!(queue.push(&p, QUEUED), Some(true));
    for (commit, phys, message) in [
        (1917, 6527, "Low virtual memory - up to 2 workers"),
        (6527, 1917, "Low free RAM - up to 2 workers"),
        (6527, 900, "Low free RAM - up to 1 worker"),
        (6527, 2500, "Low free RAM - up to 2 workers"),
    ] {
        assert!(queue.pause_for_memory(2, || Some((commit << 20, phys << 20))));
        let panel = progress_panel(17, 42, queue.pressure(8));
        assert_eq!(panel.rows[2].spans[0].text, message);
        assert!(message.len() <= usize::from(panel.columns));
        assert_eq!(queue.pressure(1), None);
    }
    assert_eq!(queue.pressure(2), None);
    assert!(!queue.pause_for_memory(2, || Some((3 * GIB, 3 * GIB))));
    assert_eq!(progress_panel(17, 42, queue.pressure(8)).rows.len(), 2);
    assert!(queue.pause_for_memory(2, || Some((GIB, GIB))));
    assert!(queue.pop(0).is_some());
    assert_eq!(queue.pressure(8), None);
}

#[test]
fn bulk_workers_recheck_headroom_before_claiming_the_only_job() {
    for (commit, phys) in [(8 * GIB, 842 << 20), (296 << 20, 8 * GIB)] {
        let mut queue = Queue::new();
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(!queue.pause_for_memory(2, || panic!("empty queue")));
        assert_eq!(queue.push(&p, QUEUED), Some(true));
        assert!(queue.pause_for_memory(1, || Some((commit, phys))));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), QUEUED);
        assert!(queue.pause_for_memory(2, || Some((8 * GIB, COMMIT_LOW_BYTES))));
        assert!(!queue.pause_for_memory(0, || panic!("last worker cannot pause")));
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    }
}

fn warm_pool(logical: usize, ram_gib: u64, asked: Option<usize>, recover: bool, avail: u64) -> Pool {
    let plan = worker_plan(logical, Some(ram_gib), asked, Some(avail), None, recover);
    Pool { plan, ceiling: warm_ceiling(logical, asked, recover), started: plan.spawn, prebind: false }
}

#[test]
fn a_warm_start_fills_the_cpu_when_memory_is_free() {
    // (logical, installed GiB, free GiB) -> (pool, warm start).
    for (logical, ram, free, pool, warm) in [
        (16, 31, 20, 8, 16),
        (12, 31, 20, 8, 12),
        (12, 23, 16, 6, 12),
        // Already one per logical processor.
        (8, 31, 20, 8, 8),
        (16, 63, 50, 16, 16),
        // At most 24, whatever the CPU has.
        (32, 63, 50, 16, 24),
        (64, 127, 100, 24, 24),
    ] {
        let p = warm_pool(logical, ram, None, false, free * GIB);
        assert_eq!(p.started, pool, "{logical} {ram} {free}");
        assert_eq!(p.warm_target(true, 0, Some(free * GIB)), warm, "{logical} {ram} {free}");
    }
}

#[test]
fn a_warm_start_keeps_memory_for_the_running_pool_and_the_throttle_margin() {
    // 16 GB PCs: four workers hold 6 GiB and 3 GiB stay clear.
    for logical in [8, 16] {
        for (free, warm) in [(6, 4), (9, 4), (10, 6), (11, 8)] {
            let p = warm_pool(logical, 15, None, false, free * GIB);
            assert_eq!(p.started, 4);
            assert_eq!(p.warm_target(true, 0, Some(free * GIB)), warm, "{logical} {free}");
        }
    }
    // A 4C/8T CPU is never given more than its eight threads.
    assert_eq!(warm_pool(8, 15, None, false, 15 * GIB).warm_target(true, 0, Some(15 * GIB)), 8);
    // Little free, or not known: nothing added.
    let p = warm_pool(16, 31, None, false, 20 * GIB);
    assert_eq!(p.warm_target(true, 0, Some(15 * GIB)), 8);
    assert_eq!(p.warm_target(true, 0, Some(15 * GIB + WARM_BYTES_PER_WORKER)), 9);
    assert_eq!(p.warm_target(true, 0, Some(0)), 8);
    assert_eq!(p.warm_target(true, 0, None), 8);
    // Every budget stays inside what is free.
    for logical in [2, 8, 12, 16, 32] {
        for ram in [15, 23, 31, 63, 127] {
            for free in 0..ram {
                let p = warm_pool(logical, ram, None, false, free * GIB);
                let target = p.warm_target(true, 0, Some(free * GIB));
                assert!(target >= p.started && target <= p.started.max(logical.min(24)));
                if target > p.started {
                    let extra = (target - p.started) as u64 * WARM_BYTES_PER_WORKER;
                    assert!(p.started as u64 * PHYS_PER_WORKER + extra + RESUME_BYTES <= free * GIB);
                }
            }
        }
    }
}

#[test]
fn a_warm_start_leaves_asked_capped_recovering_and_ended_pools_alone() {
    let free = 100 * GIB;
    let target = |p: Pool| p.warm_target(true, 0, Some(free));
    for n in [1, 4, 32] {
        assert_eq!(target(warm_pool(32, 127, Some(n), false, free)), n);
    }
    assert_eq!(target(warm_pool(16, 31, None, true, free)), 8);

    let p = warm_pool(16, 31, None, false, free);
    assert_eq!(p.warm_target(true, 0, Some(free)), 16);
    assert_eq!(p.warm_target(false, 0, Some(free)), 8, "the startup phase is over");
    assert_eq!(p.warm_target(true, WARM_UNCACHED_LIMIT + 1, Some(free)), 8, "already compiling");
    for started in [0, 7] {
        let partial = Pool { started, ..p };
        assert_eq!(partial.warm_target(true, 0, Some(free)), started, "a spawn failed");
    }
}

#[test]
fn warm_start_workers_are_added_once_in_either_order() {
    let pool = warm_pool(16, 31, None, false, 20 * GIB);
    let mut warm = WarmStart::new();
    assert_eq!(warm.pool_started(pool), None, "no manifest with entries");
    assert_eq!(warm.manifest_loaded(), Some(pool));
    assert_eq!(warm.manifest_loaded(), None);
    let mut warm = WarmStart::new();
    assert_eq!(warm.manifest_loaded(), None);
    assert_eq!(warm.pool_started(pool), Some(pool));
    assert_eq!(warm.manifest_loaded(), None);

    for _ in 0..200 {
        let warm = Mutex::new(WarmStart::new());
        let together = std::sync::Barrier::new(2);
        let added = std::thread::scope(|s| {
            let workers = s.spawn(|| {
                together.wait();
                warm.lock().unwrap().pool_started(pool).is_some()
            });
            together.wait();
            let manifest = warm.lock().unwrap().manifest_loaded().is_some();
            usize::from(manifest) + usize::from(workers.join().unwrap())
        });
        assert_eq!(added, 1);
    }
}

#[test]
fn warm_start_workers_leave_a_cold_cache_and_the_finished_startup() {
    let pool = warm_pool(16, 31, None, false, 20 * GIB);
    let extras = pool.started..pool.warm_target(true, 0, Some(20 * GIB));
    assert_eq!(extras, 8..16);

    // A few new pipelines are normal. One refused round is not.
    let mut queue = Queue::new();
    queue.compiling.extend([(0, 10), (8, 11)]);
    assert!(!queue.retire_warm_worker(8, 0));
    assert!(!queue.retire_warm_worker(8, WARM_UNCACHED_LIMIT));
    assert_eq!(queue.compiling.len(), 2);
    assert!((WARM_UNCACHED_LIMIT as usize) < extras.end, "the first refused round is enough");
    for worker in extras.clone() {
        assert!(queue.retire_warm_worker(worker, WARM_UNCACHED_LIMIT + 1));
    }
    assert_eq!(queue.compiling, [(0, 10)], "shaders of a worker that left are free again");

    // Low memory pauses them with the rest, and the hold ending or the
    // render-phase fence retires them but not the planned pool.
    let job = Arc::new(Pending::new(Vec::new(), None));
    queue.push(&job, QUEUED);
    assert!(queue.pause_for_memory(8, || Some((20 * GIB, COMMIT_LOW_BYTES - 1))));
    for worker in extras.clone() {
        assert!(!queue.retire_worker(worker, &pool.plan, true));
        assert!(queue.retire_worker(worker, &pool.plan, false));
    }
    queue.end_phase(true);
    for worker in 0..extras.end {
        assert_eq!(queue.retire_worker(worker, &pool.plan, true), extras.contains(&worker));
    }
}

#[test]
fn a_warm_start_worker_thread_ends_when_the_startup_is_over() {
    // No startup is active in the tests: the case of a hold that ends
    // between the check and the spawn.
    assert!(!startup_active());
    let slots = PIPELINE_WORKER_SLOTS.get_or_init(|| (0..24).map(|_| WorkerSlot::new()).collect());
    let plan = WorkerPlan { steady: 1, initial: 1, spawn: 1 };
    for i in 1..slots.len() {
        spawn_worker(i, plan, false).expect("a thread").join().unwrap();
    }
}

#[test]
fn worker_counts_scale_with_cpu_and_ram() {
    // 16 GB PCs cap at 4 workers even on high-core CPUs.
    assert_eq!(default_workers_for(16, Some(15)), 4);
    assert_eq!(hold_workers_for(16, Some(15)), 4);
    // 32 GB, 12-thread PC: capped at 8 workers (both steady and hold) to avoid RAM exhaustion (#239).
    assert_eq!(default_workers_for(12, Some(31)), 8);
    assert_eq!(hold_workers_for(12, Some(31)), 8);
    // 64 GB, 16-thread PC: 12 steady, 16 during startup menu hold.
    assert_eq!(default_workers_for(16, Some(63)), 12);
    assert_eq!(hold_workers_for(16, Some(63)), 16);
    // 128 GB, 32-thread PC: 24 steady and 24 hold.
    assert_eq!(default_workers_for(32, Some(127)), 24);
    assert_eq!(hold_workers_for(32, Some(127)), 24);
    // Burst workers only exit once menu hold ends.
    assert!(!leaves(15, 12, true));
    assert!(leaves(15, 12, false));
    assert!(!leaves(11, 12, false));
}

#[test]
fn drawn_samples_do_not_allow_unseen_preloads_below_their_floor() {
    for headroom in [(3 * GIB, 8 * GIB), (8 * GIB, 3 * GIB)] {
        let checks = PreloadChecks::new();
        let allow = |tier| {
            let floor = preload_floor_for(PreloadNoDepthMode::Auto, tier).unwrap();
            checks.allows(tier, floor, || Some(headroom))
        };
        // With one shared counter only the drawn requests would sample.
        for _ in 0..2 {
            assert!(allow(TIER_DRAWN));
            for _ in 0..31 {
                assert!(!allow(TIER_NO_DEPTH_SHADOW));
            }
        }
    }
}

#[test]
fn preload_samples_are_shared_by_unseen_tiers_and_expire_after_32_admissions() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_UNSEEN_FLOOR_BYTES;
    assert!(checks.allows(TIER_NO_DEPTH_SHADOW, floor, || Some((floor, floor))));
    for _ in 1..32 {
        assert!(checks.allows(TIER_NO_DEPTH_OTHER, floor, || panic!("sampled too early")));
    }
    assert!(!checks.allows(TIER_NO_DEPTH_OTHER, floor, || Some((floor, floor - 1))));
    assert!(!checks.allows(TIER_NO_DEPTH_SHADOW, floor, || panic!("group already stopped")));
    assert!(checks.allows(TIER_DRAWN, PRELOAD_DRAWN_FLOOR_BYTES, || None));
}

#[test]
fn pressure_trim_resamples_drawn_without_reopening_an_unsafe_interval() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    assert!(checks.allows(TIER_NO_DEPTH_OTHER, PRELOAD_UNSEEN_FLOOR_BYTES, || None));
    assert!(!checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, 1646 << 20))));
    checks.resample_drawn();
    assert!(!checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, floor))));
    checks.resample_drawn();
    assert!(!checks.allows(TIER_DRAWN, floor, || Some((floor - 1, 8 * GIB))));
    checks.resample_drawn();
    assert!(checks.allows(TIER_DRAWN, floor, || Some((8 * GIB, floor + PRELOAD_RECOVERY_MARGIN))));
    assert!(checks.allows(TIER_NO_DEPTH_OTHER, PRELOAD_UNSEEN_FLOOR_BYTES, || panic!("unrelated tier")));
}

#[test]
fn pressure_trim_invalidates_a_sample_taken_before_it_started() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let sampled = std::cell::Cell::new(false);
    assert!(checks.allows(TIER_DRAWN, floor, || {
        if !sampled.replace(true) {
            checks.resample_drawn();
            Some((8 * GIB, GIB))
        } else {
            Some((8 * GIB, 8 * GIB))
        }
    }));
    assert!(sampled.get());
}

#[test]
fn late_preload_sample_cannot_restart_a_paused_group() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    // A second worker finishes its check while the first is still sampling.
    assert!(!checks.allows(TIER_DRAWN, floor, || {
        assert!(!checks.allows(TIER_DRAWN, floor, || Some((0, 0))));
        Some((8 * GIB, 8 * GIB))
    }));
    assert!(!checks.allows(TIER_DRAWN, floor, || panic!("group already stopped")));
}

#[test]
fn render_phase_batch_can_use_unspent_trim_grace_after_the_menu_drains() {
    let scope = PhasePreloads::default();
    let mut queue = Queue::new();
    let drawn = Arc::new(Pending::new(Vec::new(), None));
    drawn.mark_preload_drawn();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let start = Instant::now();
    assert!(scope.enabled(true));
    assert_eq!(queue.preload_delay(floor, start, || panic!("empty menu queue")), None);
    assert!(!scope.enabled(false));
    scope.during(|| {
        // The title is constructing the batch. Both HOLD and AT_PHASES
        // are clear as the worker tries to claim its first drawn job.
        assert_eq!(queue.push(&drawn, QUEUED), Some(true));
        assert!(scope.enabled(false));
        let later = start + Duration::from_secs(17);
        let low = || Some((37565 << 20, 1670 << 20));
        assert_eq!(queue.preload_delay(floor, later, low), Some(Duration::from_millis(100)));
        assert_eq!(drawn.queue_state.load(Ordering::Relaxed), QUEUED);
        // The host wait starts after construction. No new deadline.
        assert!(scope.enabled(true));
        assert_eq!(queue.preload_delay(floor, later + Duration::from_secs(2), || Some((8 * GIB, 3 * GIB))), None);
        assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &drawn));
    });
    assert!(!scope.enabled(false));
}

#[test]
fn phase_preloads_do_not_leak_out_of_nested_construction() {
    let scope = PhasePreloads::default();
    let result = scope.during(|| {
        scope.during(|| assert!(scope.enabled(false)));
        assert!(scope.enabled(false));
        42
    });
    assert_eq!(result, 42);
    assert!(!scope.enabled(false));
}

#[test]
fn drawn_preloads_wait_once_and_promote_on_request() {
    let mut queue = Queue::new();
    let p = Arc::new(Pending::new(Vec::new(), None));
    p.mark_preload_drawn();
    assert_eq!(queue.push(&p, QUEUED), Some(true));
    let start = Instant::now();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let low = || Some((8 * GIB, 854 << 20));
    assert_eq!(queue.preload_delay(floor, start, || Some((GIB, 8 * GIB))), None);
    assert_eq!(queue.preload_delay(floor, start, || None), None);
    assert_eq!(queue.preload_deadline, None);
    assert_eq!(queue.preload_delay(floor, start, low), Some(Duration::from_millis(100)));
    assert_eq!(p.queue_state.load(Ordering::Relaxed), QUEUED);
    let later = start + Duration::from_millis(2450);
    assert_eq!(queue.preload_delay(floor, later, low), Some(Duration::from_millis(50)));
    assert_eq!(queue.push(&p, REQUESTED), Some(false));
    assert_eq!(queue.preload_delay(floor, later, || panic!("requested")), None);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &p));
    assert_eq!(queue.preload_delay(floor, start + Duration::from_secs(3), low), None);
}

#[test]
fn preload_grace_does_not_hold_compute_or_renew_on_another_dip() {
    let mut queue = Queue::new();
    let start = Instant::now();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let p = Arc::new(Pending::new(Vec::new(), None));
    p.queue_state.store(QUEUED, Ordering::Relaxed);
    queue.preload_drawn.push_back(p.clone());
    queue.compute_queued.push_back(p);
    assert_eq!(queue.preload_delay(floor, start, || panic!("compute first")), None);
    queue.compute_queued.clear();
    let low = || Some((8 * GIB, GIB));
    assert!(queue.preload_delay(floor, start, low).is_some());
    let after = start + Duration::from_secs(1);
    assert!(queue.preload_delay(floor, after, || Some((8 * GIB, 2294 << 20))).is_some());
    assert_eq!(queue.preload_delay(floor, after, || Some((8 * GIB, 3 * GIB))), None);
    assert_eq!(queue.preload_delay(floor, start + Duration::from_secs(3), low), None);
}

#[test]
fn stale_priority_entries_do_not_force_a_drawn_preload_through_the_floor() {
    let mut queue = Queue::new();
    let old = Arc::new(Pending::new(Vec::new(), None));
    old.queue_state.store(MAKING, Ordering::Relaxed);
    for lane in &mut queue.requested {
        lane.push_back(old.clone());
    }
    queue.compute_queued.push_back(old.clone());
    queue.preload_drawn.push_back(old);
    let drawn = Arc::new(Pending::new(Vec::new(), None));
    drawn.mark_preload_drawn();
    assert_eq!(queue.push(&drawn, QUEUED), Some(true));
    let now = Instant::now();
    let delay = queue.preload_delay(PRELOAD_DRAWN_FLOOR_BYTES, now, || Some((8 * GIB, GIB)));
    assert!(delay.is_some());
    assert!(queue.requested.iter().all(VecDeque::is_empty) && queue.compute_queued.is_empty());
    assert_eq!(queue.preload_drawn.len(), 1);
    assert_eq!(drawn.queue_state.load(Ordering::Relaxed), QUEUED);
}

#[test]
fn paused_preloads_require_fresh_physical_and_commit_margin_to_resume() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let resume = floor + PRELOAD_RECOVERY_MARGIN;
    for headroom in [Some((8 * GIB, GIB)), None, Some((resume - 1, 8 * GIB)), Some((8 * GIB, resume - 1))] {
        assert!(!checks.allows(TIER_DRAWN, floor, || headroom));
        for _ in 1..32 {
            assert!(!checks.allows(TIER_DRAWN, floor, || panic!("early resample")));
        }
    }
    assert!(checks.allows(TIER_DRAWN, floor, || Some((resume, resume))));
    assert!(checks.allows(TIER_DRAWN, floor, || panic!("recovered")));
}

#[test]
fn delayed_sample_is_retried_after_another_full_interval() {
    let checks = PreloadChecks::new();
    let floor = PRELOAD_DRAWN_FLOOR_BYTES;
    let first = std::cell::Cell::new(true);
    assert!(!checks.allows(TIER_DRAWN, floor, || {
        if first.replace(false) {
            // Other workers fill one interval before this sample returns.
            for _ in 0..32 {
                assert!(checks.allows(TIER_DRAWN, floor, || Some((floor, floor))));
            }
            Some((floor, floor))
        } else {
            Some((floor - 1, floor))
        }
    }));
}

#[test]
fn auto_screen_preloads_are_bounded_and_distinct_from_draw_history() {
    let pass = |stage, blended| Arc::new(Pending::new(
        vec![test_shader(stage, "0123456789abcdef"), test_shader("pixel", "fedcba9876543210")],
        Some(Arc::new(GraphicsState::test_screen_pass(blended))),
    ));
    let screen = pass("vertex", true);
    let mesh = pass("mesh", true);
    assert!(pass("mesh", false).screen_pass(), "replaces its target");
    assert_eq!(screen.preload_tier(), TIER_NO_DEPTH_OTHER);
    assert_eq!(mesh.preload_tier(), TIER_NO_DEPTH_OTHER);
    assert!(screen.screen_pass());
    assert!(!mesh.screen_pass());
    assert!(!Pending::quad_of(&screen).screen_pass());
    let mut queue = Queue::new();
    queue.push(&mesh, QUEUED);
    queue.push(&screen, QUEUED);
    assert!(Arc::ptr_eq(&queue.pop(0).unwrap(), &screen));
    let count = AtomicUsize::new(SCREEN_LIMIT - 1);
    assert!(reserve_screen_pass(&count));
    assert!(!reserve_screen_pass(&count));
    assert_eq!(count.load(Ordering::Relaxed), SCREEN_LIMIT);
    mesh.mark_preload_drawn();
    assert_eq!(mesh.preload_tier(), TIER_DRAWN);
}

#[test]
fn preload_no_depth_mode_parsing_and_ram_floors() {
    assert_eq!(parse_preload_no_depth_mode(None), PreloadNoDepthMode::Auto);
    assert_eq!(parse_preload_no_depth_mode(Some("all")), PreloadNoDepthMode::All);
    assert_eq!(parse_preload_no_depth_mode(Some("force")), PreloadNoDepthMode::Force);
    assert_eq!(parse_preload_no_depth_mode(Some("shadows")), PreloadNoDepthMode::Auto);
    assert_eq!(parse_preload_no_depth_mode(Some("drawn")), PreloadNoDepthMode::Drawn);
    assert_eq!(parse_preload_no_depth_mode(Some("0")), PreloadNoDepthMode::Off);
    assert_eq!(parse_preload_no_depth_mode(Some("off")), PreloadNoDepthMode::Off);

    // Auto preloads drawn, shadows and selected screen passes.
    assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NONE), None);
    assert_eq!(
        preload_floor_for(PreloadNoDepthMode::Auto, TIER_DRAWN),
        Some(PRELOAD_DRAWN_FLOOR_BYTES)
    );
    assert_eq!(
        preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_SHADOW),
        Some(PRELOAD_UNSEEN_FLOOR_BYTES)
    );
    assert_eq!(preload_floor_for(PreloadNoDepthMode::Auto, TIER_NO_DEPTH_OTHER), Some(6 * GIB));
    assert!(headroom_allows_preload(Some((6 * GIB, 6 * GIB)), SCREEN_FLOOR_BYTES));
    assert!(!headroom_allows_preload(Some((6 * GIB - 1, 8 * GIB)), SCREEN_FLOOR_BYTES));
    assert!(!headroom_allows_preload(Some((8 * GIB, 6 * GIB - 1)), SCREEN_FLOOR_BYTES));

    // All includes TIER_NO_DEPTH_OTHER at 4 GiB floor; Force lowers floor to 1.5 GiB.
    assert_eq!(
        preload_floor_for(PreloadNoDepthMode::All, TIER_NO_DEPTH_OTHER),
        Some(PRELOAD_UNSEEN_FLOOR_BYTES)
    );
    assert_eq!(
        preload_floor_for(PreloadNoDepthMode::Force, TIER_NO_DEPTH_OTHER),
        Some(PRELOAD_ALL_FLOOR_BYTES)
    );

    // Drawn skips both unseen tiers; Off skips all.
    assert_eq!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_NO_DEPTH_SHADOW), None);
    assert!(preload_floor_for(PreloadNoDepthMode::Drawn, TIER_DRAWN).is_some());
    assert_eq!(preload_floor_for(PreloadNoDepthMode::Off, TIER_DRAWN), None);

    // RAM headroom check enforces both commit and physical free RAM floors.
    assert!(headroom_allows_preload(Some((8 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
    assert!(!headroom_allows_preload(Some((3 * GIB, 8 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
    assert!(!headroom_allows_preload(Some((8 * GIB, 3 * GIB)), PRELOAD_UNSEEN_FLOOR_BYTES));
    assert!(headroom_allows_preload(None, PRELOAD_UNSEEN_FLOOR_BYTES));
}
