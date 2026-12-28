use super::playstation::Mode;
use super::*;

fn pad(buttons: u32) -> PadState {
    PadState { buttons, ..Default::default() }
}

/// Polls per step of these tests: each step is half the overlap window
/// (8 ms), as long as a poll was when they were written.
const STEP: usize = OVERLAP_POLLS / 2;

/// An [`AutoHid`] whose host slots translate HID presses (a remapper's
/// virtual pad): every slot with a pad is armed ([`HostOverlap::armed`]).
fn armed() -> AutoHid {
    let mut auto = AutoHid::default();
    auto.slots.iter_mut().for_each(|slot| slot.armed = true);
    auto
}

/// [`AutoHid::sample`] for one step: what the step's first poll gives,
/// the step's other polls seeing the same state.
fn sample_step(
    auto: &mut AutoHid,
    pads: &[Option<PadState>; PADS],
    read: impl Fn(&mut Vec<(u64, PadState)>),
) -> Vec<(u64, PadState)> {
    let first = auto.sample(Mode::Auto, pads, &[false; PADS], &read);
    for _ in 1..STEP {
        auto.sample(Mode::Auto, pads, &[false; PADS], &read);
    }
    first
}

fn poll(auto: &mut AutoHid, host: Option<PadState>, hid: Option<(u64, PadState)>) -> Option<PadState> {
    let mut pads = [None; PADS];
    pads[PADS - 1] = host;
    let reports = sample_step(auto, &pads, |out| out.extend(hid));
    reports.first().map(|&(_, state)| state)
}

/// One 4 ms poll, without the stepping of [`poll`].
fn poll_once(auto: &mut AutoHid, host: Option<PadState>, hid: PadState) -> PadState {
    let mut pads = [None; PADS];
    pads[PADS - 1] = host;
    auto.sample(Mode::Auto, &pads, &[false; PADS], |out| out.push((1, hid)))[0].1
}

#[test]
fn an_idle_host_never_delays_hid_buttons_or_triggers() {
    // An idle Xbox pad, a wheel resting with its pedal down, a keyboard's
    // analog joystick: none has translated a HID press.
    let idle = [
        pad(0),
        PadState { left_trigger: 1.0, left_x: 0.4, ..pad(0) },
        PadState { right_x: 0.03, right_y: -0.02, ..pad(0) },
    ];
    for host in idle {
        let mut auto = AutoHid::default();
        for _ in 0..3 {
            assert_eq!(poll_once(&mut auto, Some(host), pad(0)), pad(0));
        }
        // A press is there on the poll it is read, and so is its release.
        assert_eq!(poll_once(&mut auto, Some(host), pad(A)), pad(A));
        assert_eq!(poll_once(&mut auto, Some(host), pad(0)), pad(0));
        // A slow squeeze is live through the quarter mark: no re-check,
        // no frozen or dropped level.
        for rt in [0.05, 0.15, 0.24, 0.26, 0.4, 0.7, 1.0, 0.6, 0.2, 0.0] {
            let hid = PadState { right_trigger: rt, ..pad(0) };
            assert_eq!(poll_once(&mut auto, Some(host), hid).right_trigger, rt, "{host:?}");
        }
        assert!(auto.slots.iter().all(|slot| !slot.armed));
    }
}

#[test]
fn a_host_press_beside_a_hid_press_arms_the_slot_until_it_empties() {
    for lag in 0..OVERLAP_POLLS {
        let mut auto = AutoHid::default();
        poll_once(&mut auto, Some(pad(0)), pad(0));
        // The HID press, then the remapper's translation `lag` polls later.
        assert_eq!(poll_once(&mut auto, Some(pad(0)), pad(A)), pad(A), "the first press is not held back");
        for _ in 0..lag {
            poll_once(&mut auto, Some(pad(0)), pad(A));
        }
        poll_once(&mut auto, Some(pad(B)), pad(A));
        assert!(auto.slots[PADS - 1].armed, "lag {lag}");
        for _ in 0..OVERLAP_POLLS + 2 {
            poll_once(&mut auto, Some(pad(0)), pad(0));
        }
        // Now armed: the next HID press waits the window for a translation.
        for _ in 0..OVERLAP_POLLS {
            assert_eq!(poll_once(&mut auto, Some(pad(0)), pad(X)).buttons, 0, "lag {lag}");
        }
        assert_eq!(poll_once(&mut auto, Some(pad(0)), pad(X)).buttons, X);
        // The virtual pad goes (the remapper closed): presses pass again.
        poll_once(&mut auto, None, pad(0));
        assert_eq!(poll_once(&mut auto, Some(pad(0)), pad(Y)).buttons, Y);
    }
}

#[test]
fn host_and_hid_presses_far_apart_do_not_arm() {
    let mut auto = AutoHid::default();
    poll_once(&mut auto, Some(pad(0)), pad(A));
    for _ in 0..OVERLAP_POLLS + 1 {
        poll_once(&mut auto, Some(pad(0)), pad(0));
    }
    // Someone presses the other pad long after: no remap.
    poll_once(&mut auto, Some(pad(B)), pad(0));
    poll_once(&mut auto, Some(pad(0)), pad(0));
    assert!(!auto.slots[PADS - 1].armed);
    for _ in 0..OVERLAP_POLLS + 1 {
        poll_once(&mut auto, Some(pad(0)), pad(0));
    }
    assert_eq!(poll_once(&mut auto, Some(pad(0)), pad(A)).buttons, A);
}

#[test]
fn the_poll_ticker_keeps_a_4_ms_period() {
    let ticker = Ticker::new();
    assert!(ticker.high_resolution(), "Windows 10 1803+ has high-resolution timers");
    let mut waits: Vec<Duration> = (0..25)
        .map(|_| {
            let began = Instant::now();
            ticker.wait(POLL);
            began.elapsed()
        })
        .collect();
    assert!(waits.iter().all(|&w| w >= POLL - Duration::from_micros(500)), "{waits:?}");
    waits.sort_unstable();
    // Rounded to the system timer a wait would be 15.6 ms.
    assert!(waits[waits.len() / 2] < Duration::from_millis(12), "{waits:?}");
}

#[test]
fn a_drifting_idle_pad_cannot_take_over_a_centred_one() {
    let centred = PadState { left_x: 0.01, ..pad(0) };
    let drift = PadState { left_x: -0.04, left_y: 0.02, right_y: 0.045, left_trigger: 0.03, ..pad(0) };
    assert_eq!(merged(&[Some(drift), Some(centred)]), pad(0));
    assert_eq!(merged(&[Some(centred), None, Some(drift)]), pad(0));
    // A real push, on either pad, still wins; buttons always join.
    let pushed = PadState { right_x: 0.3, right_trigger: 0.06, ..pad(A) };
    assert_eq!(merged(&[Some(drift), Some(pushed)]), PadState { right_x: 0.3, right_trigger: 0.06, ..pad(A) });
    let stronger_drift = PadState { left_x: 0.2, ..pad(0) };
    assert_eq!(merged(&[Some(stronger_drift), Some(centred)]).left_x, 0.2);
    // A lone pad is passed as it is, its smallest movements too.
    assert_eq!(merged(&[None, Some(drift)]), drift);
    assert_eq!(merged(&[Some(centred)]), centred);
}

#[test]
fn the_overlap_window_is_sixteen_ms_of_polls() {
    assert_eq!(OVERLAP_POLLS as u128 * POLL.as_millis(), OVERLAP_WINDOW.as_millis());
    assert_eq!((POLL, OVERLAP_WINDOW), (Duration::from_millis(4), Duration::from_millis(16)));
    assert!(STEP >= 1);
}

#[test]
fn late_host_translation_cancels_a_released_tap() {
    let mut auto = armed();
    let mut seen = Vec::new();
    for (host, hid) in [(0, A), (0, 0), (B, 0), (0, 0)] {
        let routed = poll(&mut auto, Some(pad(host)), Some((1, pad(hid))));
        seen.push(host | routed.unwrap_or_default().buttons);
    }
    assert_eq!(seen, [0, 0, B, 0]);
}

#[test]
fn host_press_before_the_first_report_still_counts() {
    for gap in 0..=1 {
        let mut auto = armed();
        poll(&mut auto, Some(pad(B)), None);
        for _ in 0..gap {
            poll(&mut auto, Some(pad(0)), None);
        }
        for hid in [A, 0, 0, 0] {
            let routed = poll(&mut auto, Some(pad(0)), Some((1, pad(hid))));
            assert_eq!(routed.unwrap_or_default().buttons, 0);
        }
    }
}

#[test]
fn host_trigger_press_can_be_a_remap() {
    let mut auto = armed();
    for (rt, hid) in [(0.0, 0), (0.0, A), (1.0, A), (1.0, A), (0.0, A), (0.0, 0)] {
        let host = PadState { right_trigger: rt, ..pad(0) };
        let routed = poll(&mut auto, Some(host), Some((1, pad(hid))));
        assert_eq!(routed.unwrap_or_default().buttons, 0);
    }
}

#[test]
fn remapped_trigger_stays_with_host_until_physical_release() {
    for skew in -2..=2 {
        let mut auto = armed();
        let mut pads = [None; PADS];
        let mut targets = Vec::new();
        let mut reports = Vec::new();
        for tick in 0..12 {
            let host = if (3 + skew..9).contains(&tick) { B } else { 0 };
            pads[2] = Some(pad(host));
            let rt = if (3..10).contains(&tick) { 0.8 } else { 0.0 };
            let hid = PadState { right_trigger: rt, ..pad(0) };
            for poll in 0..STEP {
                auto.sample_into(Mode::Auto, &pads, &[false; PADS], &mut reports, |out| {
                    out.push((1, hid));
                });
                if poll != 0 {
                    continue;
                }
                assert_eq!(reports.len(), 1);
                let input = joined_input(Mode::Auto, &pads, Some(reports[0].1));
                assert_eq!(input, pad(host), "skew {skew}, tick {tick}");
                auto.motor_targets(Mode::Auto, &pads, &reports, &mut targets);
                if host == B {
                    assert_eq!(targets, [MotorTarget::Host(2)], "skew {skew}, tick {tick}");
                }
            }
        }
    }
}

#[test]
fn held_remap_keeps_rumble_past_the_overlap_window() {
    let mut auto = armed();
    let stick = PadState { right_x: 0.7, ..pad(0) };
    let hid = PadState { right_trigger: 1.0, ..stick };
    for tick in 0..6 {
        assert_eq!(poll(&mut auto, Some(pad(B)), Some((1, hid))), Some(stick));
        assert_eq!(auto.host, Some(PADS - 1), "tick {tick}");
    }
    assert_eq!(poll(&mut auto, Some(pad(0)), Some((1, stick))), Some(stick));
    assert_eq!(auto.host, None);
}

#[test]
fn gradual_squeeze_yields_to_a_remap_near_the_activity_threshold() {
    for delay in 0..=2 {
        let mut auto = armed();
        for (tick, rt) in [0.05, 0.15, 0.30, 0.60, 0.90, 1.0, 0.50, 0.0].into_iter().enumerate() {
            let host = if (2 + delay..6).contains(&tick) { B } else { 0 };
            let hid = PadState { right_trigger: rt, ..pad(0) };
            let routed = poll(&mut auto, Some(pad(host)), Some((1, hid))).unwrap();
            assert_eq!(routed.right_trigger, 0.0, "delay {delay}, tick {tick}");
            if tick >= 2 + delay {
                assert_eq!(auto.host, Some(PADS - 1));
            }
        }
    }
}

#[test]
fn accepted_trigger_keeps_a_peak_even_before_full_release() {
    for lead in 0..=5 {
        for fall in [0.0, 0.05, 0.3, 0.75] {
            let mut auto = armed();
            let host = Some(pad(0));
            let mut sample = |rt| {
                let hid = PadState { right_trigger: rt, ..pad(0) };
                poll(&mut auto, host, Some((1, hid))).unwrap().right_trigger
            };
            for _ in 0..lead {
                sample(0.05);
            }
            let seen = [1.0, fall, fall, fall, 0.0].map(sample);
            assert_eq!(seen[2..], [1.0, fall, 0.0], "lead {lead}, fall {fall}");
        }
    }
}

#[test]
fn rapid_trigger_taps_keep_the_release_between_distinct_peaks() {
    let mut auto = armed();
    let seen = [0.9, 0.0, 0.4, 0.35, 0.0].map(|rt| {
        let hid = PadState { right_trigger: rt, ..pad(0) };
        poll(&mut auto, Some(pad(0)), Some((1, hid))).unwrap().right_trigger
    });
    assert_eq!(seen, [0.0, 0.0, 0.9, 0.0, 0.4]);
}

#[test]
fn independent_squeeze_rearms_once_and_tracks_the_live_hold() {
    let mut auto = armed();
    let seen = [0.1, 0.2, 0.2, 0.4, 0.6, 0.8, 0.1, 0.9, 0.0].map(|rt| {
        let hid = PadState { right_trigger: rt, ..pad(0) };
        poll(&mut auto, Some(pad(0)), Some((1, hid))).unwrap().right_trigger
    });
    assert_eq!(seen, [0.0, 0.0, 0.2, 0.2, 0.2, 0.8, 0.1, 0.9, 0.0]);
}

#[test]
fn quick_trigger_release_replays_peak_without_carrying_it_into_the_next_tap() {
    let mut auto = armed();
    let seen = [1.0, 0.05, 0.0, 0.3, 0.0, 0.0].map(|lt| {
        let hid = PadState { left_trigger: lt, ..pad(0) };
        poll(&mut auto, Some(pad(0)), Some((1, hid))).unwrap().left_trigger
    });
    assert_eq!(seen, [0.0, 0.0, 1.0, 0.0, 0.0, 0.3]);
}

#[test]
fn independent_triggers_keep_live_levels_and_short_taps() {
    let mut auto = armed();
    let wheel = Some(PadState { left_trigger: 1.0, ..pad(0) });
    for (lt, rt, expected_lt, expected_rt) in [
        (0.1, 0.6, 0.0, 0.0),
        (0.4, 0.0, 0.0, 0.0),
        (0.7, 0.2, 0.0, 0.6), // LT crossed the activity threshold last poll.
        (0.3, 0.0, 0.7, 0.0), // First accepted LT sample retains its peak.
        (0.0, 0.0, 0.0, 0.2),
    ] {
        let hid = PadState { left_trigger: lt, right_trigger: rt, ..pad(0) };
        let routed = poll(&mut auto, wheel, Some((1, hid))).unwrap();
        assert_eq!((routed.left_trigger, routed.right_trigger), (expected_lt, expected_rt));
    }
    let lone = PadState { left_trigger: 0.1, right_trigger: 0.9, ..pad(A) };
    assert_eq!(poll(&mut auto, None, Some((2, lone))), Some(lone));
}

#[test]
fn already_held_host_owns_first_report_after_discovery_or_silence() {
    for recovering in [true, false] {
        let mut auto = armed();
        if recovering {
            poll(&mut auto, Some(pad(0)), Some((1, pad(0))));
        }
        for _ in 0..3 {
            poll(&mut auto, Some(pad(B)), None);
        }
        let seen = [B, B, B, 0, 0, 0].map(|host| {
            poll(&mut auto, Some(pad(host)), Some((1, pad(A)))).unwrap().buttons
        });
        assert_eq!(seen, [0; 6], "recovering {recovering}");
        poll(&mut auto, Some(pad(0)), Some((1, pad(0))));
        for buttons in [0, 0, A] {
            assert_eq!(poll(&mut auto, Some(pad(0)), Some((1, pad(A)))), Some(pad(buttons)));
        }
    }
}

#[test]
fn known_host_trigger_hold_only_blocks_controls_down_at_discovery() {
    let mut auto = armed();
    let host = Some(PadState { right_trigger: 0.8, ..pad(0) });
    poll(&mut auto, Some(pad(0)), None);
    for _ in 0..3 {
        poll(&mut auto, host, None);
    }
    let seen = [A, A | X, A | X, A | X].map(|buttons| {
        poll(&mut auto, host, Some((1, pad(buttons)))).unwrap().buttons
    });
    assert_eq!(seen, [0, 0, 0, X]);
}

#[test]
fn unplugging_host_between_two_taps_keeps_the_release() {
    // Poll by poll: the first tap is replayed once the host goes, then the
    // second press only after an up poll of its own, never joined to it.
    let mut auto = armed();
    let steps = [(true, A), (true, 0), (false, A), (false, 0), (false, 0)];
    let seen: Vec<u32> = steps
        .into_iter()
        .flat_map(|step| [step; STEP])
        .map(|(connected, hid)| poll_once(&mut auto, connected.then(|| pad(0)), pad(hid)).buttons)
        .collect();
    let presses = seen.windows(2).filter(|w| w[0] == 0 && w[1] == A).count();
    assert_eq!(presses, 2, "{seen:?}");
    assert!(seen[..2 * STEP].iter().all(|&b| b == 0), "held back while armed: {seen:?}");
    assert_eq!(*seen.last().unwrap(), 0);
}

#[test]
fn auto_preserves_small_analog_inputs_only_for_a_lone_pad() {
    let tiny = REST * 0.25;
    let ps = PadState {
        left_x: tiny,
        right_y: -tiny,
        left_trigger: tiny,
        ..pad(A)
    };
    let mut pads = [None; PADS];
    assert_eq!(joined_input(Mode::Auto, &pads, Some(ps)), ps);
    pads[0] = Some(pad(0));
    assert_eq!(joined_input(Mode::Auto, &pads, Some(ps)), pad(A));
}

#[test]
fn replacing_a_hid_pad_forgets_the_previous_pads_press_window() {
    let mut auto = AutoHid::default();
    let mut pads = [None; PADS];
    pads[0] = Some(pad(0));
    auto.route(&pads, Some(&mut (1, pad(A))));
    assert_ne!(auto.hid_recent, 0);
    auto.route(&pads, Some(&mut (2, pad(0))));
    assert_eq!(auto.hid_recent, 0);
    pads[0] = Some(pad(B));
    auto.route(&pads, Some(&mut (2, pad(0))));
    assert!(!auto.slots[0].armed);
}

#[test]
fn auto_keeps_the_stronger_stick_pair() {
    let center = 1.0 / 255.0;
    let mut auto = armed();
    for (lx, buttons) in [(0.6, A), (0.2, 0)] {
        let host = PadState { left_x: lx, ..pad(0) };
        let hid = PadState { left_x: center, left_y: -center, ..pad(buttons) };
        for _ in 0..3 {
            let routed = poll(&mut auto, Some(host), Some((1, hid)));
            let input = joined_input(Mode::Auto, &[Some(host); PADS], routed);
            assert_eq!((input.left_x, input.left_y), (lx, 0.0));
        }
    }
}

#[test]
fn unplugging_host_flushes_a_short_tap_once() {
    let mut auto = armed();
    let seen = [(Some(pad(0)), A), (None, 0), (None, 0), (None, 0)].map(|(host, hid)| {
        poll(&mut auto, host, Some((1, pad(hid)))).unwrap_or_default().buttons
    });
    assert_eq!(seen, [0, A, 0, 0]);
}

fn updates(old: &[MotorTarget], new: &[MotorTarget], request: Option<Motors>) -> Vec<(MotorTarget, Motors)> {
    let mut out = Vec::new();
    motor_updates(old, new, request, |target, command| out.push((target, command)));
    out
}

#[test]
fn auto_hid_takeover_stops_host_instead_of_duplicating_rumble() {
    use MotorTarget::{Hid, Host};
    let running = Feedback::default().motors(12, 34);
    let stop = Motors::default();
    assert_eq!(updates(&[Host(2)], &[Hid(5)], Some(running)), [(Host(2), stop), (Hid(5), running)]);
    assert_eq!(updates(&[Hid(5)], &[Host(2)], Some(running)), [(Hid(5), stop), (Host(2), running)]);
    assert_eq!(updates(&[Hid(5)], &[Hid(7)], None), [(Hid(5), stop)]);
    assert!(updates(&[Hid(7)], &[Hid(7)], None).is_empty());
}

#[test]
fn an_armed_idle_host_delays_hid_taps_but_not_axes() {
    let mut auto = armed();
    let idle = Some(pad(0));
    let moved = PadState { left_x: 0.8, ..pad(A) };
    let first = poll(&mut auto, idle, Some((1, moved))).unwrap();
    assert_eq!((first.left_x, first.buttons), (0.8, 0));
    assert_eq!(poll(&mut auto, idle, Some((1, pad(0)))), idle);
    assert_eq!(poll(&mut auto, idle, Some((1, pad(0)))), Some(pad(A)));
    assert_eq!(poll(&mut auto, idle, Some((1, pad(0)))), idle);
    let wheel = Some(PadState { left_trigger: 1.0, left_x: 0.4, ..pad(0) });
    let mut auto = armed();
    for _ in 0..2 {
        assert_eq!(poll(&mut auto, wheel, Some((1, pad(A)))), idle);
    }
    assert_eq!(poll(&mut auto, wheel, Some((1, pad(A)))), Some(pad(A)));
    assert_eq!(poll(&mut auto, wheel, Some((1, pad(0)))), idle);
    assert_eq!(auto.host, None); // A steady pedal cannot take rumble back.
}

#[test]
fn two_quick_presses_stay_separate_beside_a_held_host_button() {
    let mut auto = armed();
    let host = Some(pad(B));
    for _ in 0..3 {
        poll(&mut auto, host, Some((1, pad(0))));
    }
    let seen = [A, 0, A, 0, 0, 0].map(|buttons| {
        poll(&mut auto, host, Some((1, pad(buttons)))).unwrap().buttons
    });
    assert_eq!(seen, [0, 0, A, 0, A, 0]);
}

#[test]
fn remapped_press_wins_even_one_poll_apart_and_never_leaks_on_release() {
    for (host, hid) in [
        ([B, B, 0, 0, 0], [A, A, A, 0, 0]),
        ([0, B, B, 0, 0], [A, A, 0, 0, 0]),
        ([B, 0, 0, 0, 0], [0, A, 0, 0, 0]),
        ([0, B, 0, 0, 0], [A, 0, 0, 0, 0]),
    ] {
        let mut auto = armed();
        for (host, hid) in host.into_iter().zip(hid) {
            let routed = poll(&mut auto, Some(pad(host)), Some((1, pad(hid))));
            assert_eq!(routed.unwrap_or_default().buttons, 0);
            if host != 0 {
                assert_eq!(auto.host, Some(PADS - 1));
            }
        }
    }
}

#[test]
fn unrelated_overlap_rearms_without_disconnect_or_releasing_other_buttons() {
    let mut auto = armed();
    let idle = Some(pad(0));
    assert_eq!(poll(&mut auto, Some(pad(B)), Some((1, pad(A)))), idle);
    for _ in 0..2 {
        assert_eq!(poll(&mut auto, idle, Some((1, pad(A)))), idle);
    }
    for _ in 0..2 {
        assert_eq!(poll(&mut auto, idle, Some((1, pad(A | X)))), idle);
    }
    assert_eq!(poll(&mut auto, idle, Some((1, pad(A | X)))), Some(pad(X)));
    poll(&mut auto, idle, Some((1, pad(0))));
    for _ in 0..2 {
        assert_eq!(poll(&mut auto, idle, Some((1, pad(A)))), idle);
    }
    assert_eq!(poll(&mut auto, idle, Some((1, pad(A)))), Some(pad(A)));
}

#[test]
fn a_later_host_press_does_not_interrupt_an_accepted_hold() {
    let mut auto = armed();
    for host in [0, 0, 0, B, B, 0] {
        let hid = poll(&mut auto, Some(pad(host)), Some((1, pad(A))));
        if host == B {
            assert_eq!(hid, Some(pad(A)));
        }
    }
    assert_eq!(poll(&mut auto, Some(pad(0)), Some((1, pad(0)))), Some(pad(0)));
}

#[test]
fn reconnect_silence_and_slot_reuse_discard_stale_buttons() {
    let mut auto = armed();
    let idle = Some(pad(0));
    poll(&mut auto, idle, Some((1, pad(A))));
    for _ in 0..3 {
        assert_eq!(poll(&mut auto, idle, Some((2, pad(0)))), idle);
    }
    poll(&mut auto, idle, Some((2, pad(A))));
    assert_eq!(poll(&mut auto, idle, None), None);
    for _ in 0..3 {
        assert_eq!(poll(&mut auto, idle, Some((2, pad(0)))), idle);
    }
    assert_eq!(poll(&mut auto, Some(pad(B)), Some((2, pad(A)))), idle);
    assert_eq!(poll(&mut auto, None, Some((2, pad(A)))), Some(pad(A)));
    assert_eq!(poll(&mut auto, idle, Some((2, pad(A)))), Some(pad(A)));
    assert_eq!(poll(&mut auto, idle, Some((2, pad(A)))), Some(pad(A)));
}

#[test]
fn host_keeps_rumble_at_rest_until_independent_hid_activity() {
    let mut auto = armed();
    let mut pads = [None; PADS];
    pads[0] = Some(pad(0));
    pads[2] = Some(pad(B));
    use MotorTarget::{Hid, Host};
    let mut sample = |pads: &[_; PADS], state| {
        let reports = sample_step(&mut auto, pads, |out| out.extend([(1, state), (2, pad(0))]));
        let mut targets = Vec::new();
        auto.motor_targets(Mode::Auto, pads, &reports, &mut targets);
        targets
    };
    assert_eq!(sample(&pads, pad(A)), [Host(2)]);
    pads[2] = Some(pad(0));
    assert_eq!(sample(&pads, pad(0)), [Host(2)]);
    assert_eq!(sample(&pads, pad(0)), [Host(2)]);
    assert_eq!(sample(&pads, PadState { right_x: 0.8, ..pad(0) }), [Hid(1)]);
    assert_eq!(sample(&pads, pad(0)), [Hid(1)]);
    pads[2] = Some(pad(B));
    assert_eq!(sample(&pads, pad(A)), [Host(2)]);
    pads[2] = None; // A different idle slot remains.
    assert_eq!(sample(&pads, pad(0)), [Hid(1)]);
}

#[test]
fn the_playstation_pad_pressed_last_plays() {
    let drift = PadState { left_x: 0.9, ..pad(0) };
    for mode in [Mode::Auto, Mode::Both, Mode::Native] {
        let mut auto = AutoHid::default();
        let mut first = |one, two| {
            auto.sample(mode, &[None; PADS], &[false; PADS], |out| out.extend([(1, one), (2, two)]))[0]
        };
        // The second is held down as it connects: no press yet.
        assert_eq!(first(pad(0), pad(X)), (1, pad(0)));
        assert_eq!(first(pad(0), drift), (1, pad(0)));
        assert_eq!(first(pad(0), pad(A)).0, 2);
        assert_eq!(first(pad(0), pad(A)), (2, pad(A)));
        assert_eq!(first(drift, pad(0)), (2, pad(0)));
        assert_eq!(first(pad(B), pad(0)).0, 1);
        assert_eq!(first(pad(B), pad(0)), (1, pad(B)));
    }
    // The one that plays goes: the other one at once.
    let mut auto = AutoHid::default();
    auto.sample(Mode::Auto, &[None; PADS], &[false; PADS], |out| out.push((1, pad(0))));
    let left = auto.sample(Mode::Auto, &[None; PADS], &[false; PADS], |out| out.push((2, pad(0))));
    assert_eq!(left, [(2, pad(0))]);
}

#[test]
fn explicit_modes_and_sdl_do_not_replay_auto_buttons() {
    let mut auto = armed();
    let pads = [Some(pad(0)); PADS];
    for mode in [Mode::Native, Mode::Both, Mode::Off, Mode::Auto] {
        poll(&mut auto, Some(pad(0)), Some((1, pad(A))));
        let reports = auto.sample(mode, &pads, &[mode == Mode::Auto; PADS], |out| {
            out.extend([(1, pad(X)), (2, pad(Y))]);
        });
        if matches!(mode, Mode::Native | Mode::Both) {
            assert_eq!(reports, [(1, pad(X)), (2, pad(Y))]);
        } else {
            assert!(reports.is_empty());
        }
        for _ in 0..3 {
            assert_eq!(poll(&mut auto, Some(pad(0)), Some((1, pad(0)))), Some(pad(0)));
        }
    }
}

#[test]
fn native_takeover_stops_host_motors_once_and_respects_mute_on_fallback() {
    use MotorTarget::{Hid, Host};
    let auto = armed();
    let mut targets = Vec::new();
    let hosts = [Host(0), Host(1), Host(2), Host(3)];
    let pads = [Some(pad(0)); PADS];
    auto.motor_targets(Mode::Off, &pads, &[], &mut targets);
    assert_eq!(targets, hosts);
    auto.motor_targets(Mode::Native, &pads, &[(1, pad(0))], &mut targets);
    assert_eq!(targets, [Hid(1)]);
    let stop = Motors::default();
    assert_eq!(updates(&hosts, &targets, None), hosts.map(|host| (host, stop)));
    assert!(updates(&targets, &targets, None).is_empty());
    auto.motor_targets(Mode::Native, &pads, &[], &mut targets);
    assert_eq!(targets, hosts);
    let mut expected = vec![(Hid(1), stop)];
    expected.extend(hosts.map(|host| (host, stop)));
    assert_eq!(updates(&[Hid(1)], &targets, Some(stop)), expected);
    auto.motor_targets(Mode::Both, &pads, &[(1, pad(0)), (2, pad(0))], &mut targets);
    assert_eq!(targets, [Host(0), Host(1), Host(2), Host(3), Hid(1), Hid(2)]);
}
