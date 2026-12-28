use super::*;

/// Frames of `ms` each (alternating `ms + jitter` and `ms - jitter`) with
/// `draws` draws, deferring or not, for `secs` seconds from `at`.
fn run(a: &mut Adapt, at: &mut Instant, drawn: &mut u64, secs: f64, frame: impl Fn(bool, u64) -> (f64, u64)) -> Vec<Verdict> {
    let end = *at + Duration::from_secs_f64(secs);
    let mut out = Vec::new();
    let mut n = 0;
    while *at < end {
        let (ms, draws) = frame(a.defer(), n);
        n += 1;
        *at += Duration::from_secs_f64(ms / 1000.0);
        *drawn += draws;
        out.extend(a.frame(*at, *drawn));
    }
    out
}

#[test]
fn deferring_is_kept_where_it_makes_frames_shorter() {
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
    assert_eq!(v.len(), 1, "{v:?}");
    assert!(v[0].defer, "{v:?}");
    assert_eq!(v[0].pairs, PAIRS);
    assert!(a.defer());
}

#[test]
fn the_titles_threads_are_kept_where_deferring_is_slower() {
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 52.0 } else { 48.0 }, 11_700));
    assert_eq!(v.len(), 1, "{v:?}");
    assert!(!v[0].defer, "{v:?}");
    assert!(!a.defer());
}

#[test]
fn a_shorter_mean_with_frames_long_and_short_in_turn_loses() {
    // The 5900X + RTX 4090 report: deferring a little shorter on average
    // but each frame 35 ms off the one before.
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, n| {
        if defer { (if n % 2 == 0 { 30.0 } else { 62.0 }, 12_000) } else { (47.0, 11_800) }
    });
    assert!(!v[0].defer, "{v:?}");
}

#[test]
fn a_shorter_mean_with_a_hitch_every_second_loses() {
    // jfm1894 on #3863: a mean ~19% shorter, but one 80 ms frame in each
    // window; without the tail in the score deferring would win.
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, n| {
        if defer { (if n % 30 == 0 { 80.0 } else { 25.0 }, 6000) } else { (33.0, 6000) }
    });
    assert!(!v[0].defer, "{v:?}");
}

#[test]
fn a_tie_keeps_the_titles_threads() {
    // At a frame-rate cap both ways give the same frames.
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |_, _| (16.7, 7000));
    assert!(!v[0].defer, "{v:?}");
}

#[test]
fn menus_and_loading_screens_decide_nothing() {
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 10.0 } else { 16.0 }, 120));
    assert_eq!(v[0].pairs, 0, "{v:?}");
    assert!(!v[0].defer);
}

#[test]
fn a_trial_in_the_menus_is_retried_soon_not_held() {
    // JokieDev on #3863: the menus' trial (no usable pairs) held the
    // title's threads for HOLD, about 33 s into the world.
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let menus = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 10.0 } else { 16.0 }, 120));
    assert_eq!(menus[0].pairs, 0, "{menus:?}");
    // In the world, well inside HOLD: a real trial has decided already.
    let world = run(&mut a, &mut at, &mut drawn, 20.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
    assert_eq!(world.len(), 1, "{world:?}");
    assert!(world[0].defer && world[0].pairs == PAIRS, "{world:?}");
    assert!(a.defer());
}

#[test]
fn windows_of_unlike_load_are_not_compared() {
    let on = Window { frames: 40, ms: 40.0 * 25.0, steps: 0.0, steps_n: 39, draws: 40.0 * 4000.0, worst: 25.0 };
    let off = Window { frames: 30, ms: 30.0 * 33.0, steps: 0.0, steps_n: 29, draws: 30.0 * 9000.0, worst: 33.0 };
    let v = verdict(&[(on, off); PAIRS]);
    assert_eq!(v.pairs, 0);
    assert!(!v.defer);
}

#[test]
fn the_way_is_kept_for_the_hold_then_tried_again() {
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 6000));
    assert_eq!(v.len(), 1);
    // Kept: no trial (no switching) until the hold ends.
    let mut switched = false;
    let end = at + HOLD - Duration::from_secs(1);
    while at < end {
        at += Duration::from_millis(25);
        drawn += 6000;
        assert!(a.frame(at, drawn).is_none());
        switched |= !a.defer();
    }
    assert!(!switched);
    // Then tried again, and the second trial ends with a verdict too.
    let v = run(&mut a, &mut at, &mut drawn, 16.0, |defer, _| (if defer { 40.0 } else { 33.0 }, 6000));
    assert_eq!(v.len(), 1, "{v:?}");
    assert!(!v[0].defer);
}

#[test]
fn switch_boundary_hitch_does_not_pollute_the_next_windows_step() {
    let mut at = Instant::now();
    let mut drawn = 0u64;
    let mut a = Adapt::new(at);
    // Advance until the exact frame that flips defer from true -> false.
    let mut flipped = false;
    for _ in 0..50 {
        at += Duration::from_millis(25);
        drawn += 6000;
        assert!(a.frame(at, drawn).is_none());
        if !a.defer() {
            flipped = true;
            break;
        }
    }
    assert!(flipped, "expected mode switch at WINDOW");
    assert!(a.last_ms.is_none(), "switch must clear last_ms");
    // Feed a single 250 ms frame spanning SETTLE right after the switch, then 30 ms frames.
    at += Duration::from_millis(250);
    drawn += 6000;
    let _ = a.frame(at, drawn);
    for _ in 0..4 {
        at += Duration::from_millis(30);
        drawn += 6000;
        let _ = a.frame(at, drawn);
    }
    if let Phase::Trying { window, .. } = &a.phase {
        // Only the first 30 ms frame steps against 250 ms; the 250 ms frame itself has no step.
        assert_eq!(window.steps_n, window.frames - 1, "first counted frame must have no cross-switch step");
    } else {
        panic!("expected Trying phase");
    }
}

#[test]
fn large_scene_load_shift_retries_early_after_min_hold() {
    let (mut at, mut drawn) = (Instant::now(), 0);
    let mut a = Adapt::new(at);
    // Initial trial in a light scene (2,000 draws/frame): deferring wins.
    let v = run(&mut a, &mut at, &mut drawn, 14.0, |defer, _| (if defer { 25.0 } else { 33.0 }, 2000));
    assert_eq!(v.len(), 1);
    assert!(v[0].defer);
    // Stay in a heavy scene (6,000 draws/frame > 2x baseline): retries well before HOLD (60 s).
    let v = run(&mut a, &mut at, &mut drawn, 30.0, |defer, _| (if defer { 45.0 } else { 33.0 }, 6000));
    assert_eq!(v.len(), 1, "expected early re-trial on scene load shift, got {v:?}");
    assert!(!v[0].defer);
}
