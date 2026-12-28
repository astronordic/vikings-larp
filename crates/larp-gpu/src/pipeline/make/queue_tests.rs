use super::tests::test_shader;
use super::*;

fn named(stage: &'static str, hash: &str, container: &[u8]) -> Arc<Shader> {
    let mut shader = test_shader(stage, hash);
    Arc::get_mut(&mut shader).unwrap().container = container.to_vec();
    shader
}

#[test]
fn hold_orders_existing_and_new_jobs_by_largest_stage_with_stable_ties() {
    let pending = |size| Arc::new(Pending::new(vec![named("compute", "test", &vec![0; size])], None));
    let [a, b, c, d] = [2, 5, 5, 9].map(pending);
    let mut q = Queue::new();
    q.push(&a, QUEUED);
    q.push(&b, QUEUED);
    q.order_for_hold();
    q.holding = true;
    q.push(&c, QUEUED);
    q.push(&d, QUEUED);
    for expected in [&d, &b, &c, &a] {
        assert!(Arc::ptr_eq(&q.pop(0).unwrap(), expected));
    }
}

#[test]
fn the_budgeted_wait_is_for_non_blocking_graphics_in_play_only() {
    assert!(viking_applies(false, false, false, true, || false));
    // A quad mask variant has its base drawn meanwhile.
    assert!(!viking_applies(true, false, false, true, || false));
    // Past its grace a pipeline is waited for in full.
    assert!(!viking_applies(false, true, false, true, || false));
    // LARP_WAIT_PIPELINES=1 waits for every pipeline.
    assert!(!viking_applies(false, false, true, true, || false));
    // Before gameplay (a load's one-time setup draws) nothing is left out.
    assert!(!viking_applies(false, false, false, false, || false));
    // Compute, bakes, the culling chain, shadows and depth-only passes.
    assert!(!viking_applies(false, false, false, true, || true));
    // The shaders' names are read last, and only if all else allows.
    let asked = std::cell::Cell::new(false);
    assert!(!viking_applies(false, true, false, true, || {
        asked.set(true);
        false
    }));
    assert!(!asked.get());
}

#[test]
fn the_wait_budget_is_whole_milliseconds_above_zero() {
    assert_eq!(parse_wait_budget(None), None);
    assert_eq!(parse_wait_budget(Some("0")), None);
    assert_eq!(parse_wait_budget(Some("x")), None);
    assert_eq!(parse_wait_budget(Some(" 1 ")), Some(Duration::from_millis(1)));
    assert_eq!(parse_wait_budget(Some("16")), Some(Duration::from_millis(16)));
}

#[test]
fn a_pass_that_replaces_its_target_is_never_left_out() {
    let pass = |blended| {
        let shaders = vec![
            named("vertex", "00000000000000c1", b"g:VS_Blur_0123abcd_Wrapped"),
            named("pixel", "00000000000000c2", b"g:PS_Blur_0123abcd_Wrapped"),
        ];
        Pending::new(shaders, Some(Arc::new(GraphicsState::test_screen_pass(blended))))
    };
    assert!(!pass(false).may_be_left_out());
    assert!(pass(true).may_be_left_out());
    let bake = vec![named("pixel", "00000000000000c3", b"g:PS_BakeDecorations_0123abcd_Wrapped")];
    assert!(!Pending::new(bake, Some(Arc::new(GraphicsState::default()))).may_be_left_out());
}

#[test]
fn a_pass_given_up_on_still_waits_in_each_frame_and_an_effect_does_not() {
    let slow = |blended| {
        let shaders = vec![named("pixel", "00000000000000c4", b"g:PS_Blur_0123abcd_Wrapped")];
        let p = Pending::new(shaders, Some(Arc::new(GraphicsState::test_screen_pass(blended))));
        assert_eq!(worker_wait_limit(&p, false), Some(Duration::from_secs(4)));
        // Past its grace, and past a world wait.
        p.dropped_once.store(true, Ordering::Relaxed);
        p.slow.store(true, Ordering::Relaxed);
        p.queue_state.store(REQUESTED, Ordering::Relaxed);
        Arc::new(p)
    };
    let waited = |p: &Arc<Pending>, frames: std::ops::Range<u64>| {
        let started = Instant::now();
        for frame in frames {
            wait_until_ready(p, frame);
        }
        assert!(p.made.get().is_none());
        started.elapsed()
    };
    TEST_IN_PLAY.set(Some(true));
    assert!(waited(&slow(false), 7_100_000..7_100_001) >= WAIT_BUDGET, "its target would show old memory");
    assert!(waited(&slow(true), 7_100_010..7_100_020) < WAIT_BUDGET, "it must not hold every frame");
    // A load's one-time draws wait as before.
    TEST_IN_PLAY.set(Some(false));
    assert!(waited(&slow(true), 7_100_030..7_100_031) >= WAIT_BUDGET);
    TEST_IN_PLAY.set(None);
}

#[test]
fn lasting_culling_and_shadow_pipelines_block_their_draws() {
    let compute = Pending::new(vec![test_shader("compute", "0123456789abcdef")], None);
    assert!(compute.blocks_draw());
    let mut cull = test_shader("pixel", "0123456789abcdef");
    Arc::get_mut(&mut cull).unwrap().cull = true;
    assert!(Pending::new(vec![cull], None).blocks_draw());
    let effect = Pending::new(
        vec![
            named("vertex", "00000000000000a1", b"g:VS_MuzzleFlash_0123abcd_Wrapped"),
            named("pixel", "00000000000000a2", b"g:PS_MuzzleFlash_0123abcd_Wrapped"),
        ],
        None,
    );
    assert!(!effect.blocks_draw());
    assert_eq!(effect.shadow.load(Ordering::Relaxed), NO);
    let shadow = Pending::new(
        vec![
            named("vertex", "00000000000000b1", b"g:VS_CascadeShadow_0123abcd_Wrapped"),
            named("pixel", "00000000000000b2", b"g:PS_Opaque_0123abcd_Wrapped"),
        ],
        None,
    );
    assert_eq!(shadow.blocks_draw(), crate::cullfirst::shadow_wait());
    if crate::cullfirst::shadow_wait() {
        assert_eq!(shadow.shadow.load(Ordering::Relaxed), YES);
    }
}

#[test]
fn lasting_work_waits_long_and_an_effect_does_not() {
    assert_eq!(parse_lasting_wait(None), Duration::from_secs(LASTING_WAIT_S));
    assert_eq!(parse_lasting_wait(Some("x")), Duration::from_secs(LASTING_WAIT_S));
    assert_eq!(parse_lasting_wait(Some(" 30 ")), Duration::from_secs(30));
    assert_eq!(parse_lasting_wait(Some("0")), Duration::ZERO);
    let limit = |stage, name: &[u8]| {
        let p = Pending::new(vec![named(stage, "00000000000000d1", name)], None);
        worker_wait_limit(&p, false)
    };
    let short = Duration::from_secs(4);
    assert_eq!(limit("pixel", b"g:PS_MuzzleFlash_0123abcd_Wrapped"), Some(short));
    // (The variable is not set in a test run: the default.)
    if std::env::var_os("LARP_LASTING_WAIT_S").is_none() {
        assert_eq!(lasting_wait(), Duration::from_secs(LASTING_WAIT_S));
    }
    assert_eq!(limit("compute", b"g:CS_HairSetup_0123abcd_Wrapped"), Some(lasting_wait().max(Duration::from_secs(10))));
    let shadow = if crate::cullfirst::shadow_wait() { lasting_wait().max(short) } else { short };
    assert_eq!(limit("vertex", b"g:VS_CascadeShadow_0123abcd_Wrapped"), Some(shadow));
}

#[test]
fn a_waited_for_pipeline_is_made_before_those_asked_for_earlier() {
    // [`bump`] on a queue of its own: the front, and only once.
    let mut queue = Queue::new();
    let asked: Vec<_> = (0..3).map(|_| Arc::new(Pending::new(Vec::new(), None))).collect();
    for p in &asked {
        assert_eq!(queue.push(p, REQUESTED), Some(true));
    }
    queue.bump(&asked[2]);
    for want in [2, 0, 1] {
        assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &asked[want]));
    }
    assert!(queue.pop_requested(0).is_none());
    // One a worker has taken already is not queued again.
    queue.bump(&asked[2]);
    assert!(queue.pop_requested(0).is_none());
}

#[test]
fn what_is_asked_for_is_made_in_the_order_it_is_missed_most() {
    let pass = |hash| Arc::new(Pending::new(vec![test_shader("vertex", hash), test_shader("pixel", hash)], None));
    let base = pass("00000000000000e1");
    let variant = Arc::new(Pending::quad_of(&base));
    let [missing, waited, load, cold] =
        ["00000000000000e2", "00000000000000e3", "00000000000000e4", "00000000000000e5"].map(pass);
    load.warmed.store(true, Ordering::Relaxed);
    cold.evicted.store(true, Ordering::Relaxed);
    let mut queue = Queue::new();
    for p in [&variant, &missing, &waited, &load, &cold] {
        assert_eq!(queue.push(p, REQUESTED), Some(true));
    }
    queue.bump(&waited);
    for want in [&waited, &load, &cold, &missing] {
        assert!(Arc::ptr_eq(&queue.pop_missing(2).unwrap(), want));
    }
    // The reserved worker leaves the variant to every other one.
    assert!(queue.pop_missing(2).is_none() && queue.has_jobs());
    assert!(Arc::ptr_eq(&queue.pop_requested(1).unwrap(), &variant));
    assert!(queue.pop(0).is_none() && !queue.has_jobs());

    // One a title thread does wait for goes first like any other.
    let variant = Arc::new(Pending::quad_of(&base));
    assert_eq!(queue.push(&variant, REQUESTED), Some(true));
    queue.bump(&variant);
    assert!(Arc::ptr_eq(&queue.pop_missing(2).unwrap(), &variant));

    // Nothing is drawn in place of a bake's variant.
    let bake = Arc::new(Pending::new(vec![test_shader("pixel", crate::draw::BAKE_PIXEL_SHADERS[0])], None));
    assert_eq!(Pending::quad_of(&bake).lane(true), LANE_MISSING);
    // LARP_PIPELINE_LANES=0: as they come.
    for p in [&variant, &missing, &load, &cold] {
        assert_eq!(p.lane(false), LANE_MISSING);
    }
}

#[test]
fn a_late_pipeline_is_compiled_first_but_not_before_one_waited_for() {
    let mut queue = Queue::new();
    let asked: Vec<_> = (0..5).map(|_| Arc::new(Pending::new(Vec::new(), None))).collect();
    asked[4].warmed.store(true, Ordering::Relaxed);
    for p in &asked {
        assert_eq!(queue.push(p, REQUESTED), Some(true));
    }
    for late in [2, 1] {
        asked[late].late_us.store(1, Ordering::Relaxed);
        queue.late(&asked[late]);
    }
    queue.bump(&asked[3]);
    for want in [3, 4, 2, 1, 0] {
        assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &asked[want]));
    }
    assert!(queue.pop_requested(0).is_none());
    // One a worker has taken already is not queued again.
    queue.late(&asked[1]);
    assert!(!queue.has_jobs());
}

#[test]
fn late_world_geometry_does_not_pass_an_effect_a_title_thread_will_wait_for() {
    let mut state = GraphicsState::test_screen_pass(false);
    let d32 = [16u32, 40];
    // SAFETY: a complete depth format subobject (type and u32 payload).
    assert!(unsafe { state.read(16, d32.as_ptr().cast()) });
    let state = Arc::new(state);
    let geometry = || Arc::new(Pending::new(Vec::new(), Some(state.clone())));
    let effect = || Arc::new(Pending::new(Vec::new(), None));
    assert!(geometry().is_async_geometry() && !effect().is_async_geometry());
    let mut queue = Queue::new();
    let asked = [effect(), geometry(), effect(), geometry(), geometry(), effect(), geometry()];
    for p in &asked {
        assert_eq!(queue.push(p, REQUESTED), Some(true));
    }
    // The title's thread made the first itself: its entry holds up nothing.
    asked[0].queue_state.store(MAKING, Ordering::Relaxed);
    for late in [4, 5, 6] {
        asked[late].late_us.store(1, Ordering::Relaxed);
        queue.late(&asked[late]);
    }
    // Geometry is never waited for, and an effect is from its next draw on.
    for want in [5, 1, 2, 4, 6, 3] {
        assert!(Arc::ptr_eq(&queue.pop_requested(0).unwrap(), &asked[want]), "{want}");
    }
    assert!(queue.pop_requested(0).is_none());
}

#[test]
fn the_reserved_worker_wakes_for_a_variant_a_title_thread_waits_for() {
    for waits in [Queue::bump, Queue::stand_in_line] {
        let base = Arc::new(Pending::new(vec![test_shader("pixel", "00000000000000e6")], None));
        let variant = Arc::new(Pending::quad_of(&base));
        variant.queue_state.store(REQUESTED, Ordering::Relaxed);
        let queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        std::thread::scope(|s| {
            // It has the lock once this thread sleeps.
            s.spawn(|| waits(&mut QUEUE.lock().unwrap_or_else(|e| e.into_inner()), &variant));
            let (queue, slept) = Work::Reserved.signal().wait_timeout(queue, Duration::from_secs(5)).unwrap();
            drop(queue);
            assert!(!slept.timed_out());
        });
        assert_eq!(super::tests::taken_from_queue(LANE_WAITED, &variant), 1);
    }
}

#[test]
fn a_grace_that_runs_out_marks_its_pipeline_late_and_waits_for_nothing() {
    let p = Arc::new(Pending::new(vec![test_shader("pixel", "00000000000000c4")], None));
    p.queue_state.store(REQUESTED, Ordering::Relaxed);
    let started = Instant::now();
    grace_over(&p);
    assert!(started.elapsed() < Duration::from_secs(1));
    assert!(p.dropped_once.load(Ordering::Relaxed));
    assert_ne!(p.late_us.load(Ordering::Relaxed), 0);
    assert_eq!(super::tests::taken_from_queue(LANE_MISSING, &p), 1);
}

#[test]
fn a_late_pipeline_is_compiled_at_the_titles_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        // SAFETY: querying this test thread synchronously.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        let slots = [WorkerSlot::new()];
        let _registered = slots[0].register_current_thread();
        assert!(set_compile_priority(-1));
        for (bulk, lent) in [(false, BOOST_MAKER_LEVEL), (true, -1)] {
            let mut current = Some(bulk);
            let p = Arc::new(Pending::new(Vec::new(), None));
            p.late_us.store(1, Ordering::Relaxed);
            let mut guard = PipelineOwnerGuard::begin(p, &slots[0], 0, bulk, &mut current);
            guard.prepare();
            assert_eq!(priority(), lent, "bulk: {bulk}");
            drop(guard);
            assert_eq!(priority(), -1, "bulk: {bulk}");
        }
    })
    .join()
    .unwrap();
}

#[test]
fn a_missing_effect_waits_its_frame_budget_then_is_left_to_the_workers() {
    let p = Arc::new(Pending::new(vec![test_shader("pixel", "00000000000000c1")], None));
    p.queue_state.store(REQUESTED, Ordering::Relaxed);
    let frame = (1 << 40) + 1;
    let budget = Duration::from_millis(20);
    let started = Instant::now();
    wait_budgeted(&p, frame, budget);
    assert!(started.elapsed() >= budget);
    // Never made on the title's thread: the worker keeps its claim.
    assert_eq!(p.queue_state.load(Ordering::Relaxed), REQUESTED);
    assert!(p.made.get().is_none());
    // The frame's budget is one for all draws: spent, the next returns at once.
    let again = Instant::now();
    wait_budgeted(&p, frame, budget);
    assert!(again.elapsed() < budget);
    // A worker publishing within the next frame's budget ends the wait early.
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(5));
            assert!(p.made.set(None).is_ok());
            std::sync::atomic::fence(Ordering::SeqCst);
            notify_done();
        });
        let started = Instant::now();
        wait_budgeted(&p, frame + 1, Duration::from_secs(5));
        assert!(started.elapsed() < Duration::from_secs(4));
    });
    assert!(p.made.get().is_some());
}

#[test]
fn in_play_two_workers_make_pipelines_after_120_presents() {
    assert_eq!(in_play_worker_cap(None), Some(2));
    assert_eq!(in_play_worker_cap(Some("x")), Some(2));
    assert_eq!(in_play_worker_cap(Some(" 0 ")), None);
    assert_eq!(in_play_worker_cap(Some(" 3 ")), Some(3));
    assert!(!in_play(false, IN_PLAY_AFTER_PRESENTS - 1));
    assert!(in_play(false, IN_PLAY_AFTER_PRESENTS));
    // The menu hold and render-phase waits keep every worker.
    assert!(!in_play(true, 10_000));

    let world = (4, 5);
    assert_eq!(capped_for_play(world, Some(2), true), (2, 2));
    assert_eq!(capped_for_play(world, Some(2), false), world);
    assert_eq!(capped_for_play(world, None, true), world);
    assert_eq!(capped_for_play((1, 2), Some(2), true), (1, 2));
    // The menu and loading screens keep every worker; the drawn world is capped.
    assert!(!play_capped(false, 50_000));
    assert!(!play_capped(true, 14));
    assert!(!play_capped(true, WORLD_DRAWS_PER_FRAME - 1));
    assert!(play_capped(true, WORLD_DRAWS_PER_FRAME));
    // Workers past the cap sleep in play, for queued and asked-for work alike.
    let (cap, req) = capped_for_play(world, Some(2), true);
    let lanes: Vec<_> = (0..5).map(|w| Work::for_worker(w, cap, req, false)).collect();
    assert!(lanes[..2].iter().all(|&w| w == Work::Any));
    assert!(lanes[2..].iter().all(|&w| w == Work::Parked));
    // A bulk build (startup, render phases) uses them all.
    assert!((0..5).all(|w| Work::for_worker(w, cap, req, true) == Work::Any));
}

#[test]
fn one_worker_past_the_in_play_cap_is_kept_for_what_draws_miss() {
    use Work::{Any, Parked, Requested, Reserved};
    let kept = |world: (usize, usize), play, capped, bulk| {
        let (cap, req) = capped_for_play(world, play, capped);
        [0, 1, 2, 3, 4].map(|w| Work::for_worker(w, cap, req, bulk).or_reserved(w, req, world.1, true))
    };
    assert!(kept((4, 5), Some(2), true, false) == [Any, Any, Reserved, Parked, Parked]);
    assert!(kept((2, 3), Some(1), true, false) == [Any, Reserved, Parked, Parked, Parked]);
    // Small CPUs (8 and 10 threads): the other that makes variants stays.
    assert!(kept((1, 2), Some(2), true, false) == [Any, Requested, Parked, Parked, Parked]);
    assert!(kept((1, 3), Some(2), true, false) == [Any, Requested, Reserved, Parked, Parked]);
    // Nothing to add out of play, or without the cap.
    assert!(kept((2, 3), Some(2), false, false) == [Any, Any, Requested, Parked, Parked]);
    assert!(kept((4, 5), None, true, false) == [Any, Any, Any, Any, Requested]);
    assert!(kept((4, 5), Some(2), true, true) == [Any; 5]);
    // LARP_IN_PLAY_RESERVED_WORKER=0
    assert!(Parked.or_reserved(2, 2, 5, false) == Parked);
    assert!(Work::wake_targets(REQUESTED).contains(&Reserved) && !Work::wake_targets(QUEUED).contains(&Reserved));
}

#[test]
fn boost_maker_lends_normal_priority_to_the_maker_in_play_only() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    std::thread::spawn(|| {
        // SAFETY: querying this test thread synchronously.
        let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
        let slots = [WorkerSlot::new(), WorkerSlot::new()];
        let _registered = slots[1].register_current_thread();
        let mut current = Some(false);
        assert!(set_compile_priority(-1));
        let p = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();
        queue.push(&p, QUEUED);
        let p = queue.pop(1).unwrap();
        let mut guard = PipelineOwnerGuard::begin(p.clone(), &slots[1], 1, false, &mut current);
        guard.prepare();
        assert_eq!(priority(), -1);
        // During a bulk build nothing is lent (the workers run normal there).
        std::thread::scope(|s| {
            s.spawn(|| boost_maker_with(&p, Some(&slots), true)).join().unwrap();
        });
        assert_eq!(priority(), -1);
        // No workers: nothing to lend to.
        boost_maker_with(&p, None, false);
        assert_eq!(priority(), -1);
        // In play, a title thread asking lends the maker normal priority.
        std::thread::scope(|s| {
            s.spawn(|| boost_maker_with(&p, Some(&slots), false)).join().unwrap();
        });
        assert_eq!(priority(), BOOST_MAKER_LEVEL);
        // Once per job: a second ask changes nothing.
        std::thread::scope(|s| {
            s.spawn(|| boost_maker_with(&p, Some(&slots), false)).join().unwrap();
        });
        assert_eq!(priority(), BOOST_MAKER_LEVEL);
        // The job's end gives the worker its gameplay priority back.
        drop(guard);
        assert_eq!(priority(), -1);
        assert_eq!(p.owner.load(Ordering::Acquire), 0);
        // A later ask finds no owner and lends nothing.
        boost_maker_with(&p, Some(&slots), false);
        assert_eq!(priority(), -1);
    })
    .join()
    .unwrap();
}

#[test]
fn the_slot_is_set_once_until_taken_and_lends_what_it_holds() {
    let slot = Slot::<Option<String>>::new();
    assert!(slot.get().is_none());
    assert!(slot.take_if(|_| true).is_none());
    assert!(slot.set(Some("first".into())).is_ok());
    assert_eq!(slot.set(Some("second".into())), Err(Some("second".into())));
    let lent = slot.get().unwrap().as_deref().unwrap();
    assert!(slot.take_if(|_| false).is_none());
    let taken = slot.take_if(Option::is_some).unwrap();
    // What was lent stays valid while the taker keeps the box.
    assert_eq!(lent, "first");
    assert!(slot.get().is_none());
    assert!(slot.set(Some("again".into())).is_ok());
    assert_eq!(slot.get().unwrap().as_deref(), Some("again"));
    drop(taken);
    // A refusal is the answer and is never taken as cold.
    let refused = Slot::<Option<String>>::new();
    assert!(refused.set(None).is_ok());
    assert!(refused.take_if(Option::is_some).is_none());
    assert!(matches!(refused.get(), Some(None)));
}

#[test]
fn a_cold_pipeline_is_let_go_and_made_again_at_its_next_draw() {
    use super::super::created::cold::{Cold, SWEEP_MOST};
    const MINUTE_US: u64 = 60_000_000;
    let after = 5 * MINUTE_US;
    let keys = ["0123456789abcdef0123456789abcdef", "fedcba9876543210fedcba9876543210", "00112233445566778899aabbccddeeff"];
    let slots: Vec<Slot<Option<String>>> = (0..3).map(|_| Slot::new()).collect();
    let states: Vec<AtomicU8> = (0..3).map(|_| AtomicU8::new(MAKING)).collect();
    let mut last = [0u64; 3];
    let mut cold = Cold::default();
    for (i, slot) in slots.iter().enumerate() {
        assert!(slot.set(Some(format!("pso {i}"))).is_ok());
        cold.made(keys[i], i, 0);
    }
    // 0: a cutscene's, never drawn again; 1: a street's, drawn just now;
    // 2: an interior's, drawn 6 minutes ago.
    let now = 20 * MINUTE_US;
    last[1] = now - MINUTE_US;
    last[2] = now - 6 * MINUTE_US;
    for (i, &at) in last.iter().enumerate() {
        cold.drawn(keys[i], at);
    }
    // Level 0 (a 16 GB card, no pressure): nothing is looked at.
    assert_eq!(cold.sweep(now, after, SWEEP_MOST, false, |_| unreachable!()), 0);
    let mut chosen = Vec::new();
    assert_eq!(cold.sweep(now, after, SWEEP_MOST, true, |i| chosen.push(i)), 2);
    chosen.sort_unstable();
    assert_eq!(chosen, [0, 2]);
    assert!(chosen.len() <= SWEEP_MOST);
    // Pipeline 2 was drawn again between the sweep's choice and the let-go.
    last[2] = now;
    // A recording still holds what the slot lent it before the let-go.
    let lent = slots[0].get().unwrap().as_deref().unwrap();
    let mut held = Vec::new();
    for &i in &chosen {
        if let Some(taken) = evict_slot(&slots[i], &states[i], last[i], now, after) {
            held.push(taken);
        }
    }
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].as_deref(), Some("pso 0"));
    // Kept (LIMBO): the borrow is still good.
    assert_eq!(lent, "pso 0");
    assert!(slots[0].get().is_none());
    assert_eq!(states[0].load(Ordering::Relaxed), NOT_QUEUED);
    // The hot one is untouched.
    assert_eq!(slots[1].get().unwrap().as_deref(), Some("pso 1"));
    assert_eq!(slots[2].get().unwrap().as_deref(), Some("pso 2"));
    assert_eq!(states[2].load(Ordering::Relaxed), MAKING);
    // Its next draw finds it not queued: a first ask's start queues it
    // and a worker makes it again from its blob into the same slot.
    assert!(ask_again(false, true, states[0].load(Ordering::Relaxed)));
    states[0].store(MAKING, Ordering::Relaxed);
    assert!(slots[0].set(Some("pso 0 again".into())).is_ok());
    assert!(cold.made(keys[0], 0, now).is_none());
    assert_eq!(slots[0].get().unwrap().as_deref(), Some("pso 0 again"));
    // Not again for the cold age.
    assert!(evict_slot(&slots[0], &states[0], now, now + after, after).is_none());
    assert!(evict_slot(&slots[0], &states[0], now, now + after + 1, after).is_some());
    drop(held);
}

#[test]
fn only_a_retained_made_pipeline_is_let_go() {
    let after = super::super::created::cold::COLD_AFTER_S * 1_000_000;
    for state in [NOT_QUEUED, QUEUED, REQUESTED] {
        let slot = Slot::new();
        assert!(slot.set(Some(1u8)).is_ok());
        let state = AtomicU8::new(state);
        assert!(evict_slot(&slot, &state, 0, after + 1, after).is_none());
        assert!(slot.get().is_some());
    }
    let refused = Slot::<Option<u8>>::new();
    assert!(refused.set(None).is_ok());
    assert!(evict_slot(&refused, &AtomicU8::new(MAKING), 0, after + 1, after).is_none());
    let empty = Slot::<Option<u8>>::new();
    assert!(evict_slot(&empty, &AtomicU8::new(MAKING), 0, after + 1, after).is_none());
}

fn tracked_in_the_book(p: &Arc<Pending>) -> usize {
    let held = COLD.lock().unwrap_or_else(|e| e.into_inner());
    held.as_ref().map_or(0, |b| b.tracked.iter().filter(|q| Arc::ptr_eq(p, q)).count())
}

#[test]
fn compute_and_the_culling_chain_never_enter_the_cold_book() {
    let compute = Arc::new(Pending::new(vec![test_shader("compute", "0123456789abcdef")], None));
    let mut cull = test_shader("pixel", "0123456789abcdef");
    Arc::get_mut(&mut cull).unwrap().cull = true;
    let culls = Arc::new(Pending::new(vec![cull], None));
    for p in [&compute, &culls] {
        assert!(cold_pinned(p));
        // Every bind is told, the first too: it may keep the address.
        assert!(cold_touch(p));
        assert_eq!(p.cold.load(Ordering::Relaxed), COLD_PINNED);
        assert!(cold_touch(p));
        assert_eq!(p.last_us.load(Ordering::Relaxed), 0);
        assert_eq!(tracked_in_the_book(p), 0);
    }
}

#[test]
fn a_preload_enters_the_cold_book_at_its_first_bind_whatever_its_tier() {
    // Drawn in an earlier run or not: never bound, it has nothing on the
    // card, and a sweep does not know it.
    let drawn_tier = Arc::new(Pending::new(vec![test_shader("pixel", "fedcba9876543210")], None));
    drawn_tier.mark_preload_drawn();
    let effect = Arc::new(Pending::new(vec![test_shader("pixel", "0123456789abcdef")], None));
    for p in [&drawn_tier, &effect] {
        assert!(!cold_pinned(p));
        // A worker made it, and did not bind it.
        cold_prebound(p);
        assert_eq!(p.cold.load(Ordering::Relaxed), COLD_UNTRACKED);
        assert_eq!(tracked_in_the_book(p), 0);
        // Its first draw. (Another test's sweep may hold the book.)
        let before = crate::host::now_us();
        while p.cold.load(Ordering::Relaxed) == COLD_UNTRACKED {
            assert!(!cold_touch(p));
        }
        assert_eq!(p.cold.load(Ordering::Relaxed), COLD_TRACKED);
        assert!(p.last_us.load(Ordering::Relaxed) >= before);
        assert!(!cold_touch(p));
        assert_eq!(tracked_in_the_book(p), 1);
    }
    // Bound by the worker that made it (`LARP_PSO_PREBIND`): in it then.
    let prebound = Arc::new(Pending::new(vec![test_shader("pixel", "00112233aabbccdd")], None));
    prebound.last_us.store(7, Ordering::Relaxed);
    cold_prebound(&prebound);
    assert_eq!(prebound.cold.load(Ordering::Relaxed), COLD_TRACKED);
    cold_prebound(&prebound);
    assert_eq!(tracked_in_the_book(&prebound), 1);
}

#[test]
fn only_a_pipeline_never_let_go_keeps_its_address_for_the_next_bind() {
    let compute = Arc::new(Pending::new(vec![test_shader("compute", "aa019efc022798df")], None));
    let graphics = Arc::new(Pending::new(vec![test_shader("pixel", "aa019efc022798d0")], None));
    for (p, kept) in [(&compute, true), (&graphics, false)] {
        assert_eq!(cold_touch(p), kept);
        assert_eq!(cold_touch(p), kept);
    }
}

#[test]
fn a_repeat_ask_takes_the_queue_lock_only_when_it_changes_something() {
    // The first ask always locks: it may race a worker's release.
    for state in [NOT_QUEUED, QUEUED, REQUESTED, MAKING] {
        assert!(ask_again(true, true, state));
        // With no workers the asking thread claims it (`start`).
        assert!(ask_again(false, false, state));
    }
    // Queued in the background, or let go as cold: put ahead.
    assert!(ask_again(false, true, NOT_QUEUED));
    assert!(ask_again(false, true, QUEUED));
    // Already asked for: nothing would change under the lock.
    assert!(!ask_again(false, true, REQUESTED));
    // Being made: no queue or owner lock on repeat draws.
    assert!(!ask_again(false, true, MAKING));
}

#[test]
fn an_empty_cold_book_reads_no_memory_figures() {
    // A book with nothing tracked: the (costly) pressure gate is never
    // asked.
    let tracked = COLD.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|b| !b.tracked.is_empty());
    if !tracked {
        assert_eq!(cold_sweep(u64::MAX, 0, usize::MAX, || unreachable!()), 0);
    }
}

#[test]
fn the_live_count_falls_with_each_pipeline_let_go() {
    let live = live_count();
    let evicted = EVICTED.load(Ordering::Relaxed);
    // A let-go with nothing kept never wraps.
    assert!(live >= KEPT_FOR_DRAWS.load(Ordering::Relaxed).saturating_sub(evicted));
    assert_eq!(evict(&[], 0, 0), 0);
    assert_eq!(EVICTED.load(Ordering::Relaxed), evicted);
}

#[test]
fn let_go_pipelines_wait_in_limbo_past_every_recording() {
    let base = 1 << 50;
    let [a, b] = ["00000000000000c1", "00000000000000c2"]
        .map(|hash| Arc::new(Pending::new(vec![test_shader("pixel", hash)], None)));
    {
        let mut limbo = LIMBO.lock().unwrap_or_else(|e| e.into_inner());
        let let_go = |at_us, p: &Arc<Pending>| Limbo {
            at_us, at_frame: 100, sent: None, held: Box::new(None), p: p.clone(),
        };
        limbo.extend([let_go(base, &a), let_go(base + 1_000_000, &b)]);
    }
    let left = again::left();
    assert_eq!(release_limbo(base + LIMBO_US - 1, 200, 50, 50), 0);
    // Long enough, but the title has not drawn enough frames since.
    assert_eq!(release_limbo(base + LIMBO_US, 100 + LIMBO_FRAMES - 1, 50, 50), 0);
    // And then for the submissions in flight: 50 was the last sent.
    assert_eq!(release_limbo(base + LIMBO_US, 100 + LIMBO_FRAMES, 50, 48), 0);
    assert_eq!(release_limbo(base + LIMBO_US, 100 + LIMBO_FRAMES, 51, 49), 0);
    assert_eq!(again::left(), left, "not made again while the old one lives");
    assert_eq!(release_limbo(base + LIMBO_US, 100 + LIMBO_FRAMES, 53, 50), 1);
    assert_eq!(again::left(), left + 1);
    // The other, with none in flight.
    assert_eq!(release_limbo(base + LIMBO_US + 1_000_000, 200, 53, 53), 1);
    assert_eq!(again::left(), left + 2);
    assert!(LIMBO.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
}

#[test]
fn the_coarse_clock_never_goes_back() {
    let a = coarse_us();
    let b = coarse_us();
    assert!(b >= a);
}
