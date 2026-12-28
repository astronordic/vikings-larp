use super::*;

#[test]
fn sleep_spin_split_keeps_zero_overhead_and_caps_spin_tail_at_1500us() {
    let split = |wait| sleep_spin_split(wait, SPIN_MARGIN);
    assert_eq!(split(Duration::ZERO), (Duration::ZERO, Duration::ZERO));
    assert_eq!(
        split(Duration::from_micros(500)),
        (Duration::ZERO, Duration::from_micros(500))
    );
    assert_eq!(
        split(Duration::from_micros(1500)),
        (Duration::ZERO, Duration::from_micros(1500))
    );
    assert_eq!(
        split(Duration::from_micros(1501)),
        (Duration::from_micros(1), Duration::from_micros(1500))
    );
    assert_eq!(
        split(SIXTIETH),
        (
            Duration::from_micros(16_667 - 1500),
            Duration::from_micros(1500)
        )
    );

    assert_eq!(wait_until(Instant::now(), None, Instant::now, |_| panic!()).0, Duration::ZERO);
}

#[test]
fn sleep_precise_zero_returns_immediately() {
    let t = Instant::now();
    for _ in 0..1000 {
        sleep_precise_tail(Duration::ZERO, SPIN_MARGIN);
    }
    assert!(t.elapsed() < Duration::from_millis(50));
}

#[test]
fn sleep_precise_reaches_deadline() {
    for target in [Duration::from_micros(300), Duration::from_millis(3), Duration::from_millis(5)] {
        let t = Instant::now();
        sleep_precise_tail(target, SPIN_MARGIN);
        let elapsed = t.elapsed();
        assert!(elapsed >= target, "woke early: {elapsed:?} < {target:?}");
    }
    let t = Instant::now();
    sleep_precise_tail(Duration::from_millis(4), Duration::ZERO);
    assert!(t.elapsed() >= Duration::from_millis(4), "a zero tail still ends at the deadline");
}

#[test]
fn high_resolution_coarse_sleep_waits_at_least_its_time() {
    let target = Duration::from_millis(2);
    let t = Instant::now();
    sleep_coarse(target);
    // The waitable timer never fires early; the fallback Sleep neither.
    assert!(t.elapsed() + Duration::from_micros(100) >= target);
    sleep_coarse(Duration::ZERO);
}

#[test]
fn unfocused_fps_parses_off_words_and_bounds() {
    for off in [None, Some(""), Some(" "), Some("0"), Some("off"), Some("FALSE"), Some("no")] {
        assert_eq!(parse_unfocused_fps(off), None, "{off:?}");
    }
    assert_eq!(parse_unfocused_fps(Some(" 30 ")), Some(30));
    assert_eq!(parse_unfocused_fps(Some("1000")), Some(1000));
    assert_eq!(parse_unfocused_fps(Some("1001")), None);
    assert_eq!(parse_unfocused_fps(Some("abc")), None);
    assert_eq!(fps_to_interval_us(30), 33_333);
    assert_eq!(fps_to_interval_us(60), 16_667);
}

#[test]
fn unfocused_cap_only_lengthens_the_interval_while_unfocused() {
    let base = Duration::from_micros(16_667);
    assert_eq!(interval_for_focus(base, true, 33_333), base, "focused: never throttled");
    assert_eq!(interval_for_focus(base, false, 0), base, "no cap: never throttled");
    assert_eq!(interval_for_focus(base, false, 33_333), Duration::from_micros(33_333));
    // A cap above the title's own rate never speeds it up.
    assert_eq!(interval_for_focus(Duration::from_micros(40_000), false, 33_333), Duration::from_micros(40_000));
}

fn test_clock() -> Clock {
    Clock {
        start: Instant::now(),
        interval: Duration::from_millis(10),
        first: 40,
        earliest: None,
        rebase: false,
        catch_up: false,
    }
}

fn rebasing_clock() -> Clock {
    Clock { rebase: true, ..test_clock() }
}

/// Flips for frames of `work` each, a flip waiting out its deadline:
/// the times between consecutive flips.
fn flip_gaps(mut clock: Clock, work: &[Duration], smooth: bool) -> Vec<Duration> {
    let mut now = clock.start;
    let mut last = clock.first;
    let mut flips = vec![now];
    for &w in work {
        now += w;
        let wait = clock.plan(now, last, Duration::from_millis(100), smooth, false);
        assert!(!wait.timed_out);
        assert!(wait.tick > last, "a tick repeats");
        assert!(wait.deadline >= now);
        now = wait.deadline;
        last = wait.tick;
        flips.push(now);
    }
    flips.windows(2).map(|f| f[1] - f[0]).collect()
}

#[test]
fn catch_up_is_opt_in_and_polls_consume_only_the_latest_missed_tick() {
    for value in [None, Some("0"), Some("on"), Some("true"), Some("2"), Some("1"), Some(" 1 ")] {
        let enabled = parse_catch_up(value);
        assert_eq!(enabled, matches!(value, Some("1" | " 1 ")));
        for rebase in [true, false] {
            let mut clock = Clock { catch_up: enabled, rebase, ..test_clock() };
            let start = clock.start;
            let late = start + Duration::from_millis(37);
            let poll = clock.plan(late, 40, Duration::ZERO, true, false);
            assert_eq!(poll.timed_out, !enabled);
            assert_eq!((clock.start, clock.first, clock.earliest), (start, 40, None));
            if enabled {
                assert_eq!((poll.tick, poll.deadline), (43, late));
                assert!(clock.plan(late, poll.tick, Duration::ZERO, false, false).timed_out);
            }
            let flip = clock.plan(late, 40, clock.interval, false, false);
            assert!(!flip.timed_out);
            assert_eq!((flip.tick, flip.deadline), (43, late));
            assert_eq!(clock.start, if rebase { late } else { start });
        }
    }
}

#[test]
fn flip_rebase_switch_is_default_on() {
    assert!(default_on(None));
    assert!(!default_on(Some("0")));
    assert!(!default_on(Some("off")));
}

#[test]
fn a_spike_at_the_cap_recovers_in_one_step_with_no_short_frame() {
    let us = Duration::from_micros;
    let interval = SIXTIETH;
    // At a 60 FPS cap with 10 ms frames, one of 45 ms, then 10 ms again.
    let mut work = vec![us(10_000); 4];
    work.push(us(45_000));
    work.extend([us(10_000); 6]);
    for smooth in [false, true] {
        let gaps = flip_gaps(Clock { interval, ..rebasing_clock() }, &work, smooth);
        for (i, &gap) in gaps.iter().enumerate() {
            if i == 4 {
                // The spike itself: as long as it took from the flip
                // before, and no longer.
                assert_eq!(gap, us(45_000), "smooth={smooth}");
            } else {
                assert_eq!(gap, interval, "smooth={smooth} flip {i}: {gaps:?}");
            }
        }
        // The boot-time grid shows the second jolt the rebase removes.
        let grid = flip_gaps(Clock { interval, ..test_clock() }, &work, smooth);
        assert!(grid.iter().any(|&g| g < interval - us(1000)), "smooth={smooth}: {grid:?}");
    }
}

#[test]
fn a_rebased_clock_hands_out_rising_ticks_and_full_intervals_after_misses() {
    let ms = Duration::from_millis;
    let mut clock = rebasing_clock();
    let start = clock.start;
    let missed = clock.plan(start + ms(39), 41, ms(50), false, false);
    assert!(!missed.timed_out);
    assert_eq!((missed.tick, missed.deadline), (43, start + ms(39)));
    assert_eq!((clock.start, clock.first), (start + ms(39), 43));
    let next = clock.plan(start + ms(40), missed.tick, ms(50), false, false);
    assert_eq!((next.tick, next.deadline), (44, start + ms(49)));
    // A second miss rebases again; ticks keep rising past the old grid's.
    let late = clock.plan(start + ms(75), next.tick, ms(50), false, false);
    assert_eq!((late.tick, late.deadline), (46, start + ms(75)));
    let after = clock.plan(start + ms(76), late.tick, ms(50), false, false);
    assert_eq!((after.tick, after.deadline), (47, start + ms(85)));
}

#[test]
fn returning_from_below_the_cap_takes_one_full_interval() {
    // GPU-bound at 35-40 FPS under a 60 FPS cap, then light again.
    let us = Duration::from_micros;
    for smooth in [false, true] {
        let work = [25_000, 28_000, 26_000, 9_000, 9_000, 9_000].map(us);
        let gaps = flip_gaps(Clock { interval: SIXTIETH, ..rebasing_clock() }, &work, smooth);
        // Below the cap: as the frames came, nothing added.
        assert_eq!(gaps[..3], work[..3], "smooth={smooth}");
        // Back at the cap: whole intervals at once.
        assert!(gaps[3..].iter().all(|&g| g == SIXTIETH), "smooth={smooth}: {gaps:?}");
    }
}

#[test]
fn rebase_never_moves_the_clock_for_a_poll_a_time_out_or_an_on_time_tick() {
    let ms = Duration::from_millis;
    let mut clock = rebasing_clock();
    let start = clock.start;
    // On time: no miss.
    let on_time = clock.plan(start + ms(7), 40, ms(50), false, false);
    assert_eq!((on_time.tick, on_time.deadline), (41, start + ms(10)));
    assert_eq!((clock.start, clock.first), (start, 40));
    // A poll that finds a missed tick returns it at once and keeps the grid.
    let poll = clock.plan(start + ms(27), 41, ms(3), false, false);
    assert!(!poll.timed_out);
    assert_eq!((poll.tick, poll.deadline), (42, start + ms(27)));
    assert_eq!((clock.start, clock.first), (start, 40));
    // A time-out.
    let out = clock.plan(start + ms(31), 43, ms(2), false, false);
    assert!(out.timed_out);
    assert_eq!((clock.start, clock.first), (start, 40));
}

#[test]
fn repeated_oversleep_at_90_fps_recovers_on_the_next_absolute_tick() {
    for rebase in [false, true] {
        repeated_oversleep_at_90_fps(rebase);
    }
}

fn repeated_oversleep_at_90_fps(rebase: bool) {
    let us = Duration::from_micros;
    let mut clock = Clock { rebase, ..test_clock() };
    clock.interval = us(11_111);
    let mut now = clock.start;
    let mut margin = SPIN_MARGIN;
    for (i, late) in [200, 0, 0].into_iter().enumerate() {
        let last = clock.first + i as u64;
        let wait = clock.plan(now, last, clock.interval, true, false);
        assert!(wait.smooth);
        assert_eq!(wait.tick, last + 1);
        assert_eq!(wait.deadline, clock.start + clock.interval * (i as u32 + 1));
        let (sleep, _) = sleep_spin_split(wait.deadline - now, margin);
        let wake = now + sleep + us(1700);
        margin = next_spin_margin(margin, wake - now - sleep);
        now = wake.max(wait.deadline);
        assert_eq!(now - wait.deadline, us(late));
    }
}

#[test]
fn spin_margin_caps_a_stall_and_decays_after_accurate_sleeps() {
    let mut margin = next_spin_margin(SPIN_MARGIN, Duration::MAX);
    assert_eq!(margin, Duration::from_millis(2));
    for _ in 0..32 {
        margin = next_spin_margin(margin, Duration::ZERO);
    }
    assert_eq!(margin, SPIN_FLOOR);
    assert_eq!(sleep_spin_split(SIXTIETH, margin).0, SIXTIETH - margin);
}

#[test]
fn adaptive_spin_covers_any_overshoot_up_to_the_cap_at_once() {
    let us = Duration::from_micros;
    for margin in [SPIN_FLOOR, us(800), SPIN_MARGIN, us(2000)] {
        for overshoot in [us(0), us(300), us(450), us(1200), us(1899)] {
            let next = next_spin_margin(margin, overshoot);
            // The next sleep ends early enough for the same overshoot.
            assert!(next >= overshoot + us(100), "{margin:?} {overshoot:?}");
            assert!((SPIN_FLOOR..=us(2000)).contains(&next));
            // Never sheds more than an eighth per sleep.
            assert!(next >= (margin - margin / 8).max(SPIN_FLOOR));
        }
    }
}

#[test]
fn adaptive_spin_switch_is_default_on() {
    for asked in [None, Some(""), Some("1"), Some("on"), Some("auto")] {
        assert!(default_on(asked));
    }
    for asked in ["0", "off", "OFF", "false", " no "] {
        assert!(!default_on(Some(asked)));
    }
}

#[test]
fn below_the_cap_every_flip_returns_at_once_and_smoothing_never_binds() {
    // 60 FPS interval, frames of 25-28 ms (35-40 FPS): each flip has
    // missed its tick, so neither mode waits and both hand out the same
    // spacing as the frames themselves.
    let us = Duration::from_micros;
    for (smooth, rebase) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut clock = Clock { rebase, ..test_clock() };
        clock.interval = SIXTIETH;
        let mut now = clock.start;
        let mut last = clock.first;
        for work in [25_000, 28_000, 25_500, 26_000, 27_000, 25_000] {
            now += us(work);
            let wait = clock.plan(now, last, Duration::from_millis(100), smooth, false);
            assert!(!wait.timed_out);
            assert_eq!(wait.deadline, now, "smooth={smooth}");
            last = wait.tick;
        }
    }
}

#[test]
fn absolute_deadlines_do_not_drift_or_repeat_a_tick() {
    for (smooth, rebase) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut clock = Clock { rebase, ..test_clock() };
        let start = clock.start;
        let limit = Duration::from_millis(50);
        let first = clock.plan(start + Duration::from_millis(7), 40, limit, smooth, false);
        assert_eq!(first.smooth, smooth);
        assert_eq!(first.tick, 41);
        assert_eq!(first.deadline, start + Duration::from_millis(10));
        let next = clock.plan(first.deadline - Duration::from_micros(1), 41, limit, smooth, false);
        assert_eq!(next.tick, 42);
        assert_eq!(next.deadline, start + Duration::from_millis(20));
        assert_eq!((clock.start, clock.first), (start, 40));
    }
}

#[test]
fn first_missed_tick_returns_immediately_and_smoothing_limits_catch_up() {
    for smooth in [false, true] {
        let mut clock = test_clock();
        let start = clock.start;
        let late = start + Duration::from_millis(39);
        let limit = Duration::from_millis(50);
        let missed = clock.plan(late, 41, limit, smooth, false);
        assert!(!missed.timed_out);
        assert_eq!(missed.tick, 43);
        assert_eq!(missed.deadline, late);

        let ready = late + Duration::from_micros(500);
        let next = clock.plan(ready, missed.tick, limit, smooth, false);
        assert_eq!(next.tick, 44);
        let expected_us = if smooth { 46_500 } else { 40_000 };
        assert_eq!(next.deadline, start + Duration::from_micros(expected_us));
        assert_eq!(clock.start, start);
    }
}

#[test]
fn consecutive_missed_ticks_keep_minimum_spacing_and_recover() {
    let mut clock = test_clock();
    let start = clock.start;
    let ms = Duration::from_millis;
    let first = clock.plan(start + ms(39), 41, ms(50), true, false);
    let second = clock.plan(start + ms(41), first.tick, ms(50), true, false);
    assert_eq!(second.tick, 44);
    assert_eq!(
        second.deadline - first.deadline,
        Duration::from_micros(7500)
    );
    let third = clock.plan(second.deadline, second.tick, ms(50), true, false);
    let fourth = clock.plan(third.deadline, third.tick, ms(50), true, false);
    let fifth = clock.plan(fourth.deadline, fourth.tick, ms(50), true, false);
    assert_eq!(fifth.deadline, start + ms(70));
    assert_eq!(fifth.tick, 47);
}

#[test]
fn small_repeated_misses_do_not_move_a_later_poll() {
    let mut clock = test_clock();
    let start = clock.start;
    let ms = Duration::from_millis;
    assert_eq!(clock.plan(start + ms(11), 40, ms(50), true, false).tick, 41);
    assert_eq!(clock.plan(start + ms(22), 41, ms(50), true, false).tick, 42);
    let poll = clock.plan(start + ms(29), 42, ms(1), true, false);
    assert!(!poll.timed_out);
    assert_eq!(poll.deadline, start + ms(30));
}

#[test]
fn smoothing_does_not_delay_a_short_poll_after_a_late_flip() {
    let mut clock = test_clock();
    let start = clock.start;
    let ms = Duration::from_millis;
    let late = clock.plan(start + ms(38), 41, ms(50), true, false);
    let poll = clock.plan(start + ms(39), late.tick, ms(1), true, false);
    assert!(!poll.timed_out);
    assert!(!poll.smooth);
    assert_eq!(poll.deadline, start + ms(40));
    assert_eq!(poll.tick, 44);
}

#[test]
fn short_polls_keep_their_timeout_and_never_rebase_the_clock() {
    for rebase in [false, true] {
        short_polls_keep_their_timeout(rebase);
    }
}

fn short_polls_keep_their_timeout(rebase: bool) {
    let mut clock = Clock { rebase, ..test_clock() };
    let start = clock.start;
    let now = start + Duration::from_millis(27);
    for limit in [Duration::ZERO, Duration::from_millis(2)] {
        let poll = clock.plan(now, 40, limit, true, false);
        assert!(poll.timed_out);
        assert!(!poll.smooth);
        assert_eq!(poll.deadline, now + limit);
    }
    let boundary = clock.plan(now, 40, Duration::from_millis(3), true, false);
    assert!(!boundary.timed_out);
    assert_eq!(boundary.tick, 42);
    assert_eq!(boundary.deadline, now);
    assert_eq!(clock.start, start);
    assert_eq!(clock.first, 40);
}

#[test]
fn unpaced_probe_leaves_poll_timeouts_and_normal_waits_alone() {
    let mut clock = test_clock();
    let ms = Duration::from_millis;
    let now = clock.start + ms(1);
    for replay in [true, false] {
        let poll = clock.plan(now, 42, ms(3), false, replay);
        assert!(poll.timed_out);
        assert_eq!(poll.deadline, now + ms(3));
        let full = clock.plan(now, 42, ms(10), false, replay);
        assert_eq!(full.timed_out, !replay);
        assert_eq!((full.tick, full.deadline), (43, if replay { now } else { now + ms(10) }));
    }
    assert!(issues_token(ORIGIN, S_OK, 0));
    assert!(!issues_token(ORIGIN, TIMEOUT, 0));
    assert!(issues_token(ORIGIN, TIMEOUT, TOKEN_ON_TIMEOUT));
    assert!(!issues_token(1, S_OK, TOKEN_ON_TIMEOUT));
    assert!(clock.next_tick(now, u64::MAX).is_none());
    clock.first = u64::MAX;
    assert!(clock.next_tick(now, 0).is_none());
}

#[test]
fn deadlines_survive_preemption_and_coarse_overshoot() {
    let mut clock = test_clock();
    let us = Duration::from_micros;
    let at = clock.start + us(2000);
    for (limit, delay, blocked, timeout) in [
        (10000, 0, 8000, false), (10000, 2000, 6000, false), (10000, 6900, 1100, false),
        (10000, 10000, 0, false), (3000, 1000, 2000, true), (3000, 9000, 0, true),
        (8000, 0, 8000, false),
    ] {
        let p = clock.plan(at, 40, us(limit), false, false);
        assert_eq!(p.timed_out, timeout);
        let now = std::cell::Cell::new(at + us(delay));
        let (actual, late) = wait_until(p.deadline, None, || {
            let t = now.get();
            now.set(t + us(1));
            t
        }, |d| now.set(now.get() + d));
        assert_eq!(actual, us(blocked));
        assert_eq!(late, us(delay).saturating_sub(p.deadline - at));
    }
    let time = std::cell::Cell::new(at);
    assert_eq!(
        wait_until(at + us(8000), None, || time.get(), |d| time.set(at + d + us(2000))),
        (us(8500), us(500))
    );
}

#[test]
fn caps_stay_on_the_original_phase() {
    for hz in [30, 40, 60, 120, 240] {
        let interval = Duration::from_micros((1_000_000 + hz / 2) / hz);
        let mut clock = Clock { interval, ..rebasing_clock() };
        let start = clock.start;
        for i in 0..500 {
            let now = start + interval * i + Duration::from_micros(300);
            let last = 40 + u64::from(i);
            let p = clock.plan(now, last, interval, false, false);
            assert_eq!((p.timed_out, p.deadline, p.tick), (false, start + interval * (i + 1), last + 1));
        }
    }
}

#[test]
fn live_fps_override_absorbs_stale_title_set_interval_during_commit() {
    let mut clock = FrameClock::default();
    clock.apply(Some(60), None, 100);
    assert_eq!(clock.effective_interval_us(33_333, 100), SIXTIETH);
    clock.apply(Some(30), None, 100);
    assert_eq!(clock.effective_interval_us(16_667, 104), Duration::from_micros(33_333));
    assert_eq!(clock.effective_interval_us(25_000, 105), Duration::from_millis(25));
}

#[test]
fn configured_40_corrects_only_the_reported_interval_at_boot_and_later() {
    let clock = FrameClock { configured_fps: Some(40), ..Default::default() };
    assert!(clock.timer.is_none());
    assert_eq!(clock.effective_interval_us(16_667, 0), Duration::from_millis(25));
    assert_eq!(clock.effective_interval_us(0, 1), SIXTIETH);
    for us in [8_333, 16_666, 20_000, 25_000, 33_333, 50_000] {
        assert_eq!(clock.effective_interval_us(us, 100), Duration::from_micros(u64::from(us)));
    }
    assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
    for configured_fps in [None, Some(0), Some(20), Some(30), Some(45), Some(60)] {
        let clock = FrameClock { configured_fps, ..Default::default() };
        assert_eq!(clock.effective_interval_us(16_667, 0), SIXTIETH);
    }
}

#[test]
fn live_40_survives_display_commits_until_changed_or_cleared() {
    let mut clock = FrameClock::default();
    clock.apply(Some(40), None, 100);
    assert_eq!(clock.timer.as_ref().unwrap()[0].interval, Duration::from_millis(25));
    assert_eq!(clock.effective_interval_us(33_333, 104), Duration::from_millis(25));
    assert_eq!(clock.effective_interval_us(33_333, 105), Duration::from_micros(33_333));
    assert_eq!(clock.effective_interval_us(16_667, 200), Duration::from_millis(25));
    clock.apply(Some(60), None, 201);
    assert_eq!(clock.effective_interval_us(25_000, 201), SIXTIETH);
    assert_eq!(clock.effective_interval_us(16_667, 300), SIXTIETH);
    clock.apply(Some(40), None, 301);
    clock.apply(None, None, 302);
    assert_eq!(clock.effective_interval_us(16_667, 302), SIXTIETH);
    clock.apply(Some(40), None, 303);
    clock.apply(None, Some(40), 304);
    assert_eq!(clock.effective_interval_us(16_667, 304), Duration::from_millis(25));
    assert_eq!(clock.effective_interval_us(16_667, 309), SIXTIETH);
}

#[test]
fn vblank_hold_shortens_only_clock_schedule_and_restores_on_clear() {
    let prev_ns = VBLANK_HOLD_NS.swap(0, Ordering::AcqRel);
    let base = Duration::from_micros(33_333);
    let mut fc = FrameClock::default();
    fc.restart(base);
    assert_eq!(fc.timer.as_ref().unwrap()[0].interval, base);
    VBLANK_HOLD_NS.store(33_300_000, Ordering::Release);
    fc.restart(base);
    assert_eq!(fc.timer.as_ref().unwrap()[0].interval, Duration::from_micros(33_300));
    // Longer hold never stretches the interval past base.
    VBLANK_HOLD_NS.store(40_000_000, Ordering::Release);
    fc.restart(base);
    assert_eq!(fc.timer.as_ref().unwrap()[0].interval, base);
    VBLANK_HOLD_NS.store(prev_ns, Ordering::Release);
}
