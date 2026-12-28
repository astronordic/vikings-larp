use super::*;
use crate::modules::gameinput::{A, B, LEFT};

fn pad(buttons: u32) -> PadState {
    PadState {
        buttons,
        ..PadState::default()
    }
}

/// What the title sees reading `t` after a poll with `keys` at `now` ms.
fn read(t: &mut Taps, keys: PadState, now: u64) -> PadState {
    let pad = t.poll(keys, true, now * 1000);
    t.read(pad);
    pad
}

#[test]
fn a_16ms_press_reaches_a_30fps_reader_once_on_its_own_device() {
    let neutral = PadState::default();
    let held = PadState {
        buttons: A,
        right_trigger: 1.,
        ..neutral
    };
    let mut slots: [Taps; 2] = Default::default();
    for slot in &mut slots {
        slot.poll(held, true, 8_000);
        assert_eq!(slot.poll(neutral, true, 24_000), held);
    }
    slots[1].read(held);
    assert_eq!(slots[1].poll(neutral, true, 32_000), neutral);
    let read = slots[0].poll(neutral, true, 32_000);
    assert_eq!(read, held);
    slots[0].read(read);
    assert_eq!(slots[0].poll(neutral, true, 40_000), neutral);
}

#[test]
fn a_tap_waits_out_a_hitch_and_a_long_stall_drops_it() {
    let rest = PadState::default();
    let jump = PadState { buttons: A, ..rest };
    let mut t = Taps::default();
    t.poll(jump, true, 8_000);
    // Released 8 ms later; the title's next read comes after an 800 ms frame.
    for now in (16..800).step_by(8) {
        t.poll(rest, true, now * 1000);
    }
    assert_eq!(read(&mut t, rest, 808), jump);
    assert_eq!(read(&mut t, rest, 841), rest);
    // One the title does not read for longer than KEEP is gone.
    t.poll(jump, true, 900_000);
    t.poll(rest, true, 960_000);
    assert_eq!(t.poll(rest, true, 1_890_000), jump);
    assert_eq!(read(&mut t, rest, 1_910), rest);
}

#[test]
fn a_new_press_after_a_poll_stall_does_not_revive_expired_taps() {
    let mut taps = Taps::default();
    taps.poll(pad(A), true, 0);
    taps.poll(pad(0), true, 8_000);
    assert_eq!(read(&mut taps, pad(A), 1200), pad(A));
    assert_eq!(read(&mut taps, pad(0), 1216), pad(0));
    assert_eq!(read(&mut taps, pad(0), 1232), pad(0));
}

#[test]
fn presses_between_two_reads_reach_the_title_one_by_one() {
    let rest = PadState::default();
    let tap = PadState {
        buttons: LEFT,
        ..rest
    };
    let mut t = Taps::default();
    // Three wheel notches, a press each, before the title reads once.
    for now in [8, 24, 40] {
        t.poll(tap, true, now * 1000);
        t.poll(rest, true, (now + 8) * 1000);
    }
    let seen: Vec<bool> = (0..6)
        .map(|n| read(&mut t, rest, 60 + 33 * n).buttons & LEFT != 0)
        .collect();
    assert_eq!(seen, [true, false, true, false, true, false]);
}

#[test]
fn a_press_after_a_read_hold_shows_a_release_first() {
    let rest = PadState::default();
    let crouch = PadState {
        buttons: B,
        left_trigger: 1.,
        ..rest
    };
    let mut t = Taps::default();
    assert_eq!(read(&mut t, crouch, 8), crouch);
    // Let go and pressed again, held, before the next read.
    t.poll(rest, true, 16_000);
    assert_eq!(read(&mut t, crouch, 41), rest);
    assert_eq!(read(&mut t, crouch, 74), crouch);
    assert_eq!(read(&mut t, crouch, 107), crouch);
    assert_eq!(read(&mut t, rest, 140), rest);
}

#[test]
fn unread_presses_are_capped_and_capture_changes_discard_them() {
    let rest = PadState::default();
    let tap = PadState { buttons: A, ..rest };
    let mut t = Taps::default();
    for n in 0..10 {
        t.poll(tap, true, (8 + 16 * n) * 1000);
        t.poll(rest, true, (16 + 16 * n) * 1000);
    }
    let presses = (0..30)
        .filter(|n| read(&mut t, rest, 200 + 33 * n).buttons & A != 0)
        .count();
    assert_eq!(presses, usize::from(MOST));
    t.poll(tap, true, 2_000_000);
    assert_eq!(t.poll(rest, false, 2_008_000), rest);
    assert_eq!(t.poll(rest, true, 2_016_000), rest);
}

// From larpcity/larp#3596 (mihalij).
#[test]
fn a_physical_pad_does_not_hide_a_queued_keyboard_release() {
    let neutral = PadState::default();
    let held = pad(A);
    let mut taps = Taps::default();
    taps.poll(held, true, 8_000);
    let press = taps.poll(held, true, 16_000);
    taps.read(press);

    taps.poll(neutral, true, 24_000);
    let release = taps.poll(neutral, true, 32_000);
    assert_eq!(release.buttons & A, 0);
    taps.read(held); // The physical pad still holds A, so the release was not observed.
    let release = taps.poll(neutral, true, 40_000);
    assert_eq!(release.buttons & A, 0);
    taps.read(release);
}

// From the review of larpcity/larp#3364 (byburak3525): a keyboard tap at
// 200 ms while a pad holds the same button until `pad_release_ms`, the
// title reading every 32 ms. No read may go up -> down once the pad let go.
#[test]
fn a_keyboard_tap_inside_a_pad_hold_does_not_press_after_it() {
    for pad_release_ms in [400, 700, 1100] {
        let physical = |ms: u64| if ms < pad_release_ms { A } else { 0 };
        let mut taps = Taps::default();
        let mut was = false;
        for ms in (8..=pad_release_ms + 400).step_by(8) {
            let key = if (200..216).contains(&ms) { A } else { 0 };
            let keys = taps.poll(pad(key), true, ms * 1000);
            if ms % 32 == 0 {
                let merged = pad(keys.buttons | physical(ms));
                taps.read(merged);
                let down = merged.buttons & A != 0;
                assert!(
                    !(down && !was && ms >= pad_release_ms),
                    "a late press at {ms} ms (the pad let go at {pad_release_ms} ms)"
                );
                was = down;
            }
        }
    }
}

fn trigger(right_trigger: f32) -> PadState {
    PadState { right_trigger, ..PadState::default() }
}

/// Polls every 4 ms from `from` to before `to` ms with what `at` holds.
fn hold(t: &mut PadTaps, from: u64, to: u64, at: impl Fn(u64) -> PadState) -> PadState {
    (from..to).step_by(4).fold(PadState::default(), |_, ms| t.poll(at(ms), true, ms * 1000))
}

#[test]
fn a_pad_press_inside_a_long_frame_reaches_the_title() {
    for (tap, rest) in [(pad(A), pad(0)), (trigger(0.8), trigger(0.0))] {
        let mut t = PadTaps::default();
        // Read, then a frame of 150 ms with a 60 ms press in it.
        let before = hold(&mut t, 0, 20, |_| rest);
        t.read(before);
        let after = hold(&mut t, 20, 170, |ms| if (40..100).contains(&ms) { tap } else { rest });
        assert_eq!(after, tap);
        t.read(after);
        assert_eq!(hold(&mut t, 170, 200, |_| rest), rest, "one press, one read");
    }
}

#[test]
fn a_pad_hold_and_its_release_pass_at_once() {
    let mut t = PadTaps::default();
    assert_eq!(t.poll(pad(A), true, 0), pad(A));
    t.read(pad(A));
    assert_eq!(hold(&mut t, 4, 400, |_| pad(A)), pad(A));
    assert_eq!(t.poll(pad(0), true, 400_000), pad(0));
    // A held trigger tracks the finger, above and below half way.
    assert_eq!(t.poll(trigger(0.7), true, 404_000), trigger(0.7));
    t.read(trigger(0.7));
    for (n, level) in [0.9, 0.55, 0.45, 0.3, 0.52, 0.48, 0.6, 0.1, 0.0].into_iter().enumerate() {
        let now = 408_000 + 4_000 * n as u64;
        assert_eq!(t.poll(trigger(level), true, now), trigger(level));
        if n % 2 == 0 {
            t.read(trigger(level));
        }
    }
}

#[test]
fn two_pad_presses_inside_a_frame_stay_two() {
    let mut t = PadTaps::default();
    // Down at the read, let go to 0.1 and pulled again before the next.
    let first = t_poll(&mut t, 0.9, 0);
    t.read(first);
    t_poll(&mut t, 0.1, 4);
    assert_eq!(t_poll(&mut t, 0.7, 8), trigger(0.1));
    t.read(trigger(0.1));
    assert_eq!(t_poll(&mut t, 0.8, 12), trigger(0.8));
    t.read(trigger(0.8));
    assert_eq!(t_poll(&mut t, 0.0, 16), trigger(0.0));
}

fn t_poll(t: &mut PadTaps, level: f32, ms: u64) -> PadState {
    t.poll(trigger(level), true, ms * 1000)
}

#[test]
fn a_mashed_pad_button_stops_with_the_finger() {
    let mut t = PadTaps::default();
    // Ten presses in 800 ms while the title reads every 160 ms.
    let mash = |ms: u64| pad(if ms < 800 && ms % 80 < 40 { A } else { 0 });
    let mut late = 0;
    for n in 1..=12 {
        let seen = hold(&mut t, 160 * (n - 1), 160 * n, mash);
        t.read(seen);
        late += u32::from(160 * n > 800 && seen.buttons & A != 0);
    }
    assert!(late <= 2, "{late} presses after the last one");
}

#[test]
fn a_held_menu_or_pipeline_hold_drops_unread_pad_presses() {
    let mut t = PadTaps::default();
    t.poll(pad(A), true, 0);
    assert_eq!(t.poll(pad(0), false, 4_000), pad(0));
    assert_eq!(t.poll(pad(0), true, 8_000), pad(0));
}
