use super::*;

fn encode_point(active: bool, id: u8, x: u16, y: u16) -> [u8; 4] {
    [
        (if active { 0 } else { 0x80 }) | (id & 0x7F),
        (x & 0xFF) as u8,
        (((x >> 8) & 0x0F) as u8) | (((y & 0x0F) as u8) << 4),
        ((y >> 4) & 0xFF) as u8,
    ]
}

fn ds_usb_report(p0: Option<(u8, u16, u16)>, p1: Option<(u8, u16, u16)>) -> [u8; 64] {
    let mut r = [0u8; 64];
    r[0] = 0x01;
    r[33..37].copy_from_slice(&match p0 {
        Some((id, x, y)) => encode_point(true, id, x, y),
        None => encode_point(false, 0, 0, 0),
    });
    r[37..41].copy_from_slice(&match p1 {
        Some((id, x, y)) => encode_point(true, id, x, y),
        None => encode_point(false, 0, 0, 0),
    });
    r
}

fn ds_bt_report(p0: Option<(u8, u16, u16)>, p1: Option<(u8, u16, u16)>) -> [u8; 78] {
    let mut r = [0u8; 78];
    r[0] = 0x31;
    r[34..38].copy_from_slice(&match p0 {
        Some((id, x, y)) => encode_point(true, id, x, y),
        None => encode_point(false, 0, 0, 0),
    });
    r[38..42].copy_from_slice(&match p1 {
        Some((id, x, y)) => encode_point(true, id, x, y),
        None => encode_point(false, 0, 0, 0),
    });
    r
}

#[test]
fn parse_mode_handles_all_values_and_defaults_to_full() {
    assert_eq!(parse_mode(None), TouchpadMode::Full);
    assert_eq!(parse_mode(Some("")), TouchpadMode::Full);
    assert_eq!(parse_mode(Some("auto")), TouchpadMode::Full);
    assert_eq!(parse_mode(Some("1")), TouchpadMode::Full);
    assert_eq!(parse_mode(Some(" 0 ")), TouchpadMode::Off);
    assert_eq!(parse_mode(Some("OFF")), TouchpadMode::Off);
    assert_eq!(parse_mode(Some("map")), TouchpadMode::MapOnly);
    assert_eq!(parse_mode(Some("Split")), TouchpadMode::Split);
}

#[test]
fn parses_dualsense_usb_and_bluetooth_full_reports() {
    let usb = ds_usb_report(Some((7, 1234, 567)), Some((8, 1919, 1079)));
    let packets = parse_report(Sony::DualSense, &usb, false);
    assert_eq!(packets.as_slice().len(), 1);
    let f = packets.as_slice()[0];
    assert_eq!((f.width, f.height), (DS_WIDTH, DS_HEIGHT));
    assert_eq!(f.points[0], Some(TouchPoint { id: 7, x: 1234, y: 567 }));
    assert_eq!(f.points[1], Some(TouchPoint { id: 8, x: 1919, y: 1079 }));

    let bt = ds_bt_report(Some((3, 500, 200)), None);
    let packets_bt = parse_report(Sony::DualSense, &bt, true);
    assert_eq!(packets_bt.as_slice().len(), 1);
    assert_eq!(
        packets_bt.as_slice()[0].points,
        [Some(TouchPoint { id: 3, x: 500, y: 200 }), None]
    );

    // DualSense Bluetooth short 0x01 report carries no touch data.
    assert!(parse_report(Sony::DualSense, &[0x01; 10], true).as_slice().is_empty());
}

#[test]
fn parses_dualshock4_usb_and_bt_multi_packet_reports() {
    let mut usb = [0u8; 64];
    usb[0] = 0x01;
    usb[33] = 2; // 2 touch frames
    usb[35..39].copy_from_slice(&encode_point(true, 1, 100, 200));
    usb[39..43].copy_from_slice(&encode_point(false, 0, 0, 0));
    usb[44..48].copy_from_slice(&encode_point(true, 1, 400, 300));
    usb[48..52].copy_from_slice(&encode_point(true, 2, 1600, 942));

    let packets = parse_report(Sony::DualShock4, &usb, false);
    assert_eq!(packets.as_slice().len(), 2);
    assert_eq!(packets.as_slice()[0].points[0], Some(TouchPoint { id: 1, x: 100, y: 200 }));
    assert_eq!(packets.as_slice()[1].points[0], Some(TouchPoint { id: 1, x: 400, y: 300 }));
    assert_eq!(packets.as_slice()[1].points[1], Some(TouchPoint { id: 2, x: 1600, y: 942 }));

    let mut bt = [0u8; 78];
    bt[0] = 0x11;
    bt[35] = 1;
    bt[37..41].copy_from_slice(&encode_point(true, 5, 1919, 942));
    bt[41..45].copy_from_slice(&encode_point(false, 0, 0, 0));
    let packets_bt = parse_report(Sony::DualShock4, &bt, true);
    assert_eq!(packets_bt.as_slice().len(), 1);
    assert_eq!(packets_bt.as_slice()[0].points[0], Some(TouchPoint { id: 5, x: 1919, y: 942 }));

    // Full DS4 reports with count == 0 emit an explicit empty frame so cached
    // touch state resets; short 10-byte BT 0x01 reports still emit nothing.
    usb[33] = 0;
    assert_eq!(
        parse_report(Sony::DualShock4, &usb, false).as_slice(),
        &[TouchFrame {
            width: DS4_WIDTH,
            height: DS4_HEIGHT,
            points: [None, None],
        }]
    );
    bt[35] = 0;
    assert_eq!(
        parse_report(Sony::DualShock4, &bt, true).as_slice(),
        &[TouchFrame {
            width: DS4_WIDTH,
            height: DS4_HEIGHT,
            points: [None, None],
        }]
    );
    assert!(parse_report(Sony::DualShock4, &[0x01; 10], true).as_slice().is_empty());
}

#[test]
fn ds4_zero_count_clears_stale_right_half_touch_before_split_click() {
    let t0 = Instant::now();

    let ds4_usb = |touch: Option<(u8, u16, u16)>| {
        let mut r = [0u8; 64];
        r[0] = 0x01;
        if let Some((id, x, y)) = touch {
            r[33] = 1;
            r[35..39].copy_from_slice(&encode_point(true, id, x, y));
            r[39..43].copy_from_slice(&encode_point(false, 0, 0, 0));
        }
        r
    };
    let ds4_bt = |touch: Option<(u8, u16, u16)>| {
        let mut r = [0u8; 78];
        r[0] = 0x11;
        if let Some((id, x, y)) = touch {
            r[35] = 1;
            r[37..41].copy_from_slice(&encode_point(true, id, x, y));
            r[41..45].copy_from_slice(&encode_point(false, 0, 0, 0));
        }
        r
    };

    for bluetooth in [false, true] {
        let mut tracker = TouchpadTracker::new();
        let parse = |touch: Option<(u8, u16, u16)>| {
            if bluetooth {
                parse_report(Sony::DualShock4, &ds4_bt(touch), true)
            } else {
                parse_report(Sony::DualShock4, &ds4_usb(touch), false)
            }
        };

        // Touch right half without clicking, then lift via a zero-count report.
        let right_touch = parse(Some((1, 1500, 450)));
        assert!(
            !tracker
                .update(TouchpadMode::Split, &right_touch, false, false, false, t0)
                .click_as_menu
        );
        let zero_count = parse(None);
        assert!(
            !tracker
                .update(
                    TouchpadMode::Split,
                    &zero_count,
                    false,
                    false,
                    false,
                    t0 + Duration::from_millis(20),
                )
                .click_as_menu
        );

        // Subsequent physical click with no finger down must map to VIEW, not stale MENU.
        assert!(
            !tracker
                .update(
                    TouchpadMode::Split,
                    &zero_count,
                    true,
                    false,
                    false,
                    t0 + Duration::from_millis(40),
                )
                .click_as_menu,
            "bluetooth={bluetooth}: no-touch click after DS4 zero-count lift must stay VIEW"
        );

        // Releasing and clicking with an active right-half finger still maps to MENU.
        tracker.update(
            TouchpadMode::Split,
            &zero_count,
            false,
            false,
            false,
            t0 + Duration::from_millis(60),
        );
        let right_touch2 = parse(Some((2, 1500, 450)));
        assert!(
            tracker
                .update(
                    TouchpadMode::Split,
                    &right_touch2,
                    true,
                    false,
                    false,
                    t0 + Duration::from_millis(80),
                )
                .click_as_menu,
            "bluetooth={bluetooth}: active right-half click should map to MENU"
        );
    }
}

#[test]
fn gameplay_swipes_emit_dpad_pulses_and_reject_brushes_or_slow_drags() {
    let mut tracker = TouchpadTracker::new();
    let t0 = Instant::now();

    let step = |tracker: &mut TouchpadTracker, p0, now| {
        let packets = parse_report(Sony::DualSense, &ds_usb_report(p0, None), false);
        tracker.update(TouchpadMode::Full, &packets, false, false, false, now)
    };

    // Small accidental brush (10% width) does not trigger.
    assert_eq!(step(&mut tracker, Some((1, 200, 500)), t0).pulse_buttons, 0);
    assert_eq!(
        step(&mut tracker, Some((1, 390, 510)), t0 + Duration::from_millis(50)).pulse_buttons,
        0
    );
    // Lift.
    assert_eq!(step(&mut tracker, None, t0 + Duration::from_millis(60)).pulse_buttons, 0);

    // Crisp swipe right triggers RIGHT once, then stays consumed until finger lifts.
    let t1 = t0 + Duration::from_millis(100);
    assert_eq!(step(&mut tracker, Some((2, 300, 500)), t1).pulse_buttons, 0);
    assert_eq!(
        step(&mut tracker, Some((2, 950, 520)), t1 + Duration::from_millis(60)).pulse_buttons,
        RIGHT
    );
    assert_eq!(
        step(&mut tracker, Some((2, 1600, 520)), t1 + Duration::from_millis(100)).pulse_buttons,
        0
    );
    assert_eq!(step(&mut tracker, None, t1 + Duration::from_millis(120)).pulse_buttons, 0);

    // Crisp swipe up after cooldown (Y decreases toward top edge -> UP).
    let t2 = t1 + Duration::from_millis(400);
    assert_eq!(step(&mut tracker, Some((3, 960, 800)), t2).pulse_buttons, 0);
    assert_eq!(
        step(&mut tracker, Some((3, 970, 350)), t2 + Duration::from_millis(70)).pulse_buttons,
        UP
    );
    assert_eq!(step(&mut tracker, None, t2 + Duration::from_millis(90)).pulse_buttons, 0);

    // Slow drag exceeding SWIPE_MAX_DURATION is rejected.
    let t3 = t2 + Duration::from_millis(400);
    assert_eq!(step(&mut tracker, Some((4, 1500, 500)), t3).pulse_buttons, 0);
    assert_eq!(
        step(&mut tracker, Some((4, 400, 500)), t3 + Duration::from_millis(600)).pulse_buttons,
        0
    );
}

#[test]
fn map_mode_pans_with_one_finger_and_pinch_zooms_with_two_fingers() {
    let mut tracker = TouchpadTracker::new();
    let t0 = Instant::now();

    // Enter map open with no fingers down.
    let empty = parse_report(Sony::DualSense, &ds_usb_report(None, None), false);
    tracker.update(TouchpadMode::MapOnly, &empty, false, true, false, t0);

    // 1-finger pan past deadzone emits normalized pan delta.
    let p_start = parse_report(Sony::DualSense, &ds_usb_report(Some((1, 500, 500)), None), false);
    let out0 = tracker.update(TouchpadMode::MapOnly, &p_start, false, true, false, t0);
    assert_eq!(out0.map_pan, [0.0, 0.0]);

    let p_move = parse_report(Sony::DualSense, &ds_usb_report(Some((1, 884, 608)), None), false);
    let out1 = tracker.update(TouchpadMode::MapOnly, &p_move, false, true, false, t0);
    assert!(out1.map_pan[0] > 0.19 && out1.map_pan[0] < 0.21);
    assert!(out1.map_pan[1] > 0.09 && out1.map_pan[1] < 0.11);
    assert_eq!(out1.pulse_buttons, 0);

    // 2-finger pinch spread zooms in (positive wheel delta); pinch close zooms out.
    let pinch0 = parse_report(
        Sony::DualSense,
        &ds_usb_report(Some((1, 800, 540)), Some((2, 1120, 540))),
        false,
    );
    assert_eq!(tracker.update(TouchpadMode::MapOnly, &pinch0, false, true, false, t0).map_zoom, 0);

    let spread = parse_report(
        Sony::DualSense,
        &ds_usb_report(Some((1, 400, 540)), Some((2, 1520, 540))),
        false,
    );
    let out_in = tracker.update(TouchpadMode::MapOnly, &spread, false, true, false, t0);
    assert!(out_in.map_zoom > 300, "spread should zoom in, got {}", out_in.map_zoom);

    let close = parse_report(
        Sony::DualSense,
        &ds_usb_report(Some((1, 700, 540)), Some((2, 1220, 540))),
        false,
    );
    let out_out = tracker.update(TouchpadMode::MapOnly, &close, false, true, false, t0);
    assert!(out_out.map_zoom < -200, "pinch should zoom out, got {}", out_out.map_zoom);

    // Closing the map while fingers are still held suppresses accidental gameplay swipe until lift.
    let drag_after_close = parse_report(
        Sony::DualSense,
        &ds_usb_report(Some((1, 1600, 540)), None),
        false,
    );
    let out_close = tracker.update(TouchpadMode::Full, &drag_after_close, false, false, false, t0);
    assert!(out_close.clear_pulse);
    assert_eq!(out_close.pulse_buttons, 0);
}

#[test]
fn split_click_latches_right_half_as_menu_and_left_half_as_view() {
    let mut tracker = TouchpadTracker::new();
    let t0 = Instant::now();

    // Click on right half -> click_as_menu stays true even if finger slides left while held.
    let right = parse_report(Sony::DualSense, &ds_usb_report(Some((1, 1400, 500)), None), false);
    assert!(tracker.update(TouchpadMode::Split, &right, true, false, false, t0).click_as_menu);

    let slid_left = parse_report(Sony::DualSense, &ds_usb_report(Some((1, 200, 500)), None), false);
    assert!(tracker.update(TouchpadMode::Split, &slid_left, true, false, false, t0).click_as_menu);

    // Release click -> clears.
    assert!(!tracker.update(TouchpadMode::Split, &slid_left, false, false, false, t0).click_as_menu);

    // Click on left half -> stays VIEW (click_as_menu == false).
    assert!(!tracker.update(TouchpadMode::Split, &slid_left, true, false, false, t0).click_as_menu);

    // Full mode never redirects click to MENU even on the right half.
    assert!(!tracker.update(TouchpadMode::Full, &right, true, false, false, t0).click_as_menu);
}

#[test]
fn multitouch_lift_and_settings_menu_suppress_spurious_swipes() {
    let mut tracker = TouchpadTracker::new();
    let t0 = Instant::now();

    // Two fingers down in gameplay -> lifting one finger and moving the
    // remaining finger must not fire a single-finger swipe until full lift.
    let two = parse_report(
        Sony::DualSense,
        &ds_usb_report(Some((1, 400, 500)), Some((2, 1200, 500))),
        false,
    );
    assert_eq!(tracker.update(TouchpadMode::Full, &two, false, false, false, t0).pulse_buttons, 0);

    let one_moved = parse_report(Sony::DualSense, &ds_usb_report(Some((1, 1500, 500)), None), false);
    assert_eq!(
        tracker
            .update(TouchpadMode::Full, &one_moved, false, false, false, t0 + Duration::from_millis(40))
            .pulse_buttons,
        0
    );

    // Opening the F10 settings menu clears active pulses and suppresses swipes & split-click.
    let out_menu = tracker.update(TouchpadMode::Split, &one_moved, true, false, true, t0 + Duration::from_millis(60));
    assert!(out_menu.clear_pulse);
    assert!(!out_menu.click_as_menu);
    assert_eq!(out_menu.pulse_buttons, 0);
    assert_eq!(out_menu.map_pan, [0.0, 0.0]);
    assert_eq!(out_menu.map_zoom, 0);
}
