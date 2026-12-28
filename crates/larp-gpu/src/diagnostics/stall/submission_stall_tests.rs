use super::*;

fn stalled(now_ms: u64, frameless_ms: u64, phase: u64, phase_ms: u64, pressure: bool, card_ms: u64) -> Seen {
    let pressure = if pressure { Pressure::PastTarget } else { Pressure::None };
    Seen { now_ms, frame_moved: false, frameless_ms, phase, phase_ms, pressure, card_ms }
}

#[test]
fn nothing_is_fed_between_submissions_or_before_two_seconds_or_without_pressure_or_the_card() {
    let mut stall = SubmissionStall::default();
    assert_eq!(stall.see(stalled(10_000, 10_000, 0, 10_000, true, 10_000)), Steps::default());
    assert_eq!(stall.see(stalled(10_000, 10_000, 3, 10_000, true, 10_000)), Steps::default());
    assert_eq!(stall.see(stalled(10_000, 10_000, 1, 1_999, true, 10_000)), Steps::default());
    assert_eq!(stall.see(stalled(10_000, 10_000, 1, 4_000, false, 1_999)), Steps::default());
    assert!(!stall.fed);
}

#[test]
fn a_driver_paging_stall_is_fed_on_a_one_second_lease_and_said_once() {
    let mut stall = SubmissionStall::default();
    let first = stall.see(stalled(50_000, 3_000, 2, 2_500, false, 2_500));
    assert_eq!(first, Steps { feed_until: 51_000, began: true, ..Steps::default() });
    let later = stall.see(stalled(70_000, 23_000, 2, 22_500, false, 22_500));
    assert_eq!(later, Steps { feed_until: 71_000, ..Steps::default() });
    let pressured = stall.see(stalled(90_000, 43_000, 1, 3_000, true, 0));
    assert_eq!(pressured.feed_until, 91_000);
    assert!(!pressured.began);
}

#[test]
fn a_stuck_memory_query_feeds_but_never_trims() {
    let mut stall = SubmissionStall::default();
    let stuck = Seen { pressure: Pressure::QueryStuck, ..stalled(30_000, 9_000, 1, 9_000, false, 0) };
    assert_eq!(stall.see(stuck), Steps { feed_until: 31_000, began: true, ..Steps::default() });
}

#[test]
fn the_feed_stops_at_120_seconds_without_a_frame_and_says_so_once() {
    let mut stall = SubmissionStall::default();
    assert_eq!(stall.see(stalled(100_000, 30_000, 2, 30_000, true, 30_000)).feed_until, 101_000);
    assert_eq!(stall.see(stalled(189_600, 119_600, 2, 119_600, true, 119_600)).feed_until, 190_000);
    let capped = stall.see(stalled(190_000, 120_000, 2, 120_000, true, 120_000));
    assert_eq!(capped, Steps { capped: true, ..Steps::default() });
    let after = stall.see(stalled(250_000, 180_000, 2, 180_000, true, 180_000));
    assert_eq!(after, Steps::default());
    assert!(stall.capped);
}

#[test]
fn the_cap_counts_from_the_last_frame_not_from_the_submission() {
    let mut stall = SubmissionStall::default();
    let late = stall.see(stalled(200_000, 125_000, 1, 3_000, true, 3_000));
    assert_eq!(late, Steps::default());
}

#[test]
fn a_frame_ends_the_stall_and_a_new_one_is_fed_and_capped_afresh() {
    let mut stall = SubmissionStall::default();
    stall.see(stalled(10_000, 10_000, 2, 10_000, true, 10_000));
    stall.see(stalled(130_000, 130_000, 2, 130_000, true, 130_000));
    let moved = stall.see(Seen { now_ms: 131_000, frame_moved: true, ..Seen::default() });
    assert_eq!(moved, Steps { ended: true, ..Steps::default() });
    let again = stall.see(stalled(140_000, 9_000, 2, 9_000, false, 9_000));
    assert_eq!(again, Steps { feed_until: 141_000, began: true, ..Steps::default() });
    let unfed_move = SubmissionStall::default().see(Seen { frame_moved: true, ..Seen::default() });
    assert_eq!(unfed_move, Steps::default());
}

#[test]
fn a_trim_is_asked_once_per_stall_after_five_seconds_preparing_under_pressure() {
    let mut stall = SubmissionStall::default();
    assert!(!stall.see(stalled(10_000, 10_000, 1, 4_999, true, 0)).trim);
    assert!(!stall.see(stalled(10_000, 10_000, 1, 6_000, false, 6_000)).trim);
    assert!(!stall.see(stalled(10_000, 10_000, 2, 6_000, true, 6_000)).trim);
    let trimmed = stall.see(stalled(10_000, 10_000, 1, 5_000, true, 0));
    assert!(trimmed.trim);
    assert!(!stall.see(stalled(11_000, 11_000, 1, 6_000, true, 0)).trim);
    stall.see(Seen { frame_moved: true, ..Seen::default() });
    assert!(stall.see(stalled(20_000, 6_000, 1, 6_000, true, 0)).trim);
}

#[test]
fn a_trim_is_still_asked_after_the_cap() {
    let mut stall = SubmissionStall::default();
    let late = stall.see(stalled(200_000, 150_000, 1, 6_000, true, 0));
    assert!(late.trim);
    assert_eq!(late.feed_until, 0);
}

#[test]
fn the_feed_lapses_by_itself_when_its_lease_is_not_renewed() {
    assert!(leased(51_000, 50_000));
    assert!(leased(51_000, 50_999));
    assert!(!leased(51_000, 51_000));
    assert!(!leased(0, 50_000));
}

#[test]
fn only_a_driver_call_or_a_wait_for_the_card_counts_as_the_card_busy() {
    for doing in (0..20).map(Doing::from) {
        assert_eq!(waits_on_card(doing), matches!(doing, Doing::CardWait | Doing::CardSubmit), "{doing:?}");
    }
}

#[test]
fn the_card_is_busy_for_as_long_as_its_oldest_driver_call_or_wait() {
    let notes = [(Doing::GuardsLock, 1_000), (Doing::CardSubmit, 4_000), (Doing::CardWait, 7_000), (Doing::Nothing, 0)];
    assert_eq!(card_ms(10_000, notes.into_iter()), 6_000);
    assert_eq!(card_ms(10_000, notes[2..].iter().copied()), 3_000);
    assert_eq!(card_ms(10_000, notes[..1].iter().copied()), 0);
    assert_eq!(card_ms(10_000, std::iter::empty()), 0);
}

#[test]
fn a_wait_for_the_card_inside_a_driver_call_keeps_the_call_s_start() {
    assert_eq!(noted_since(Doing::CardSubmit, 4_000, Doing::CardWait, 9_000), 4_000);
    assert_eq!(noted_since(Doing::CardWait, 4_000, Doing::CardSubmit, 9_000), 4_000);
    assert_eq!(noted_since(Doing::GuardsLock, 4_000, Doing::CardWait, 9_000), 9_000);
    assert_eq!(noted_since(Doing::CardSubmit, 4_000, Doing::PipelineWait, 9_000), 9_000);
}

#[test]
fn the_memory_sample_presses_only_when_fresh_and_past_the_target_or_its_query_is_stuck() {
    let sample = Sample::new();
    assert_eq!(sample.pressure(60_000), Pressure::None);
    sample.begin(10_000);
    sample.end(Some(true), 10_010);
    assert_eq!(sample.pressure(12_010), Pressure::PastTarget);
    assert_eq!(sample.pressure(12_011), Pressure::None);
    sample.begin(10_500);
    sample.end(Some(false), 10_510);
    assert_eq!(sample.pressure(11_000), Pressure::None);
    sample.begin(10_600);
    sample.end(None, 10_610);
    assert_eq!(sample.pressure(11_000), Pressure::None);
    sample.begin(20_000);
    assert_eq!(sample.pressure(21_999), Pressure::None);
    assert_eq!(sample.pressure(22_000), Pressure::QueryStuck);
    sample.end(Some(true), 22_100);
    assert_eq!(sample.pressure(22_200), Pressure::PastTarget);
}

#[test]
fn what_the_lease_thread_saw_reaches_the_reporting_thread_once() {
    let told = Told::new();
    assert_eq!(told.take(), None);
    let seen = Seen { pressure: Pressure::QueryStuck, ..stalled(5_000, 4_000, 1, 3_000, false, 2_500) };
    told.publish(seen, Steps::default());
    assert_eq!(told.take(), None);
    told.publish(seen, Steps { feed_until: 6_000, began: true, trim: true, ..Steps::default() });
    let (said, steps) = told.take().expect("told");
    assert_eq!(said, Seen { now_ms: 0, ..seen });
    assert_eq!(steps, Steps { began: true, trim: true, ..Steps::default() });
    told.publish(seen, Steps { capped: true, ..Steps::default() });
    told.publish(Seen { frame_moved: true, frameless_ms: 9_000, ..Seen::default() }, Steps { ended: true, ..Steps::default() });
    let (said, steps) = told.take().expect("told");
    assert_eq!(said.frameless_ms, 9_000);
    assert_eq!(steps, Steps { capped: true, ended: true, ..Steps::default() });
    assert_eq!(told.take(), None);
}

#[test]
fn each_lease_tick_stores_the_lease_and_counts_frameless_time_from_the_last_frame() {
    let (lease_word, told) = (AtomicU64::new(0), Told::new());
    let mut lease = Lease::new(7, 1_000, &lease_word, &told);
    let steps = lease.tick(4_000, 7, (2, 2_500), Pressure::None, 2_500);
    assert_eq!(steps.feed_until, 5_000);
    assert_eq!(lease_word.load(Relaxed), 5_000);
    assert!(told.take().expect("began").1.began);
    lease.tick(4_100, 7, (2, 2_600), Pressure::PastTarget, 0);
    assert_eq!(lease_word.load(Relaxed), 5_100);
    lease.tick(4_200, 7, (2, 2_700), Pressure::None, 0);
    assert_eq!(lease_word.load(Relaxed), 0);
    let moved = lease.tick(4_300, 8, (0, 0), Pressure::None, 0);
    assert!(moved.ended);
    assert_eq!(told.take().expect("ended").0.frameless_ms, 3_300);
    lease.tick(6_400, 8, (1, 2_100), Pressure::QueryStuck, 0);
    assert_eq!(lease_word.load(Relaxed), 7_400);
    assert_eq!(told.take().expect("began").0.frameless_ms, 2_100);
}

#[test]
fn the_lease_thread_runs_with_the_report_off_and_feeds_a_stuck_submission() {
    const CHILD: &str = "LARP_TEST_STALL_LEASE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let name = "diagnostics::stall::submission_stall_tests::the_lease_thread_runs_with_the_report_off_and_feeds_a_stuck_submission";
        let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .env("LARP_STALL_S", "0")
            .output()
            .expect("run the lease thread's child test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let until = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "{what}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    };
    assert_eq!(after_s(), 0);
    start();
    let coarse_at_start = COARSE.load(Relaxed);
    crate::host::submitting_for_test(2);
    let waiting = doing(Doing::CardWait, 0);
    until("a wait for the card past two seconds is fed", &feeds_title_watchdog);
    assert!(COARSE.load(Relaxed) > coarse_at_start);
    drop(waiting);
    crate::host::submitting_for_test(0);
    until("the lease lapses between submissions", &|| !feeds_title_watchdog());
}
