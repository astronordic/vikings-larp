/// An effect the title keeps on one trigger leaves the other trigger
/// to `SetRumble`'s level; a trigger with an effect of its own keeps it.
#[test]
fn an_effect_on_one_trigger_leaves_the_other_to_its_level() {
    use super::{Triggers, per_trigger};
    let mut weapon = [0u8; 11];
    weapon[..4].copy_from_slice(&[0x25, 0x44, 0x00, 0x07]);
    let mut level = [0u8; 11];
    level[0] = 0x26;
    level[9] = 40;
    let built = Triggers { left: [0; 11], right: weapon };
    let levels = Triggers { left: level, right: level };
    assert_eq!(per_trigger(built, levels), Triggers { left: level, right: weapon });
    assert_eq!(per_trigger(Triggers::default(), levels), levels, "no effect: the levels");
    assert_eq!(per_trigger(built, Triggers::default()), built, "no level: the effects");
}

#[test]
fn a_playstation_pad_is_found_by_its_device_path() {
    use super::{Sony, in_path};
    let usb = r"\\?\HID#VID_054C&PID_0CE6&MI_03#8&1a2b3c&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let bluetooth = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#9&2b3c4d&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let edge = r"\\?\HID#VID_054C&PID_0DF2#7&aa&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let ds4 = r"\\?\HID#VID_054C&PID_09CC#7&bb&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let xbox = r"\\?\HID#VID_045E&PID_0B13&IG_00#7&cc&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    let sony_other = r"\\?\HID#VID_054C&PID_1234#7&dd&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    assert_eq!(in_path(usb), Some(Sony::DualSense));
    assert_eq!(in_path(bluetooth), Some(Sony::DualSense));
    assert_eq!(in_path(edge), Some(Sony::DualSense));
    assert_eq!(in_path(ds4), Some(Sony::DualShock4));
    assert_eq!(in_path(xbox), None);
    assert_eq!(in_path(sony_other), None);
    // Sony headphones share the vendor id: not a pad.
    let headphones = r"\\?\hid#{0000111e-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0d58#a&2&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}";
    assert_eq!(in_path(headphones), None);
    assert_eq!(in_path("no ids here"), None);
}

use super::*;

#[test]
fn automatic_input_prefers_the_remapper_in_any_slot_and_falls_back_to_hid() {
    let physical = PadState {
        buttons: A,
        ..PadState::default()
    };
    let remapped = PadState {
        buttons: Y,
        ..PadState::default()
    };
    let mut auto = super::super::AutoHid::default();
    let none = [None; super::super::PADS];
    let xinput = [None, None, Some(remapped), None];
    let mut read = |host, id| {
        let reports = auto.sample(Mode::Auto, &host, &[false; super::super::PADS], |out| {
            out.push((id, physical));
        });
        super::super::joined_input(Mode::Auto, &host, Some(reports[0].1))
    };
    assert_eq!(read(none, 1), physical);
    for _ in 0..4 {
        assert_eq!(read(xinput, 2), remapped);
    }
    assert_eq!(read(none, 2), physical);
}

#[test]
fn a_surviving_hid_pad_keeps_its_slot_through_disconnect_and_reconnect() {
    let a = PadState {
        buttons: A,
        ..PadState::default()
    };
    let b = PadState {
        buttons: B,
        ..PadState::default()
    };
    let x = PadState {
        buttons: X,
        ..PadState::default()
    };
    let xinput = [None, Some(x), None, None];
    let mut assigned = [None; super::super::PADS];
    assert_eq!(
        slots(xinput, &mut assigned, || vec![(7, a), (8, b)]),
        [Some(a), Some(x), Some(b), None]
    );
    assert_eq!(
        slots(xinput, &mut assigned, || vec![(8, b)]),
        [None, Some(x), Some(b), None]
    );
    assert_eq!(
        slots(xinput, &mut assigned, || vec![(8, b), (9, a)]),
        [Some(a), Some(x), Some(b), None]
    );
}

#[test]
fn the_pairing_report_holds_the_address() {
    let mut pairing = [0u8; 20];
    pairing[0] = 0x09;
    pairing[1..7].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    assert_eq!(mac(&pairing), Some([1, 2, 3, 4, 5, 6]));
    // a pad that answered with nothing cannot be told apart
    assert_eq!(mac(&[0x09; 1]), None);
    assert_eq!(mac(&[0x09, 0, 0, 0, 0, 0, 0]), None);
}

#[test]
fn a_usb_report_reads_as_a_pad() {
    let mut report = [0u8; 64];
    report[0] = 0x01;
    report[1..5].copy_from_slice(&[0, 255, 128, 128]); // left stick: left, down
    report[5] = 255; // L2
    report[8] = 0x20 | 2; // cross, D-pad right
    report[9] = 0x20 | 0x01; // options, L1
    let pad = parse(Sony::DualSense, &report, false).unwrap();
    assert_eq!(pad.buttons, A | RIGHT | MENU | LEFT_SHOULDER);
    assert_eq!(
        (pad.left_x, pad.left_y, pad.left_trigger),
        (-1.0, -1.0, 1.0)
    );
    assert!(pad.right_x.abs() < 0.01 && pad.right_y.abs() < 0.01);
}

#[test]
fn bluetooth_reports_read_one_byte_further_in() {
    let mut report = [0u8; 78];
    report[0] = 0x31;
    report[2..6].copy_from_slice(&[128, 0, 255, 128]); // left up, right right
    report[7] = 255; // R2
    report[9] = 0x80 | 8; // triangle, D-pad centred
    let pad = parse(Sony::DualSense, &report, true).unwrap();
    assert_eq!(pad.buttons, Y);
    assert_eq!(
        (pad.left_y, pad.right_x, pad.right_trigger),
        (1.0, 1.0, 1.0)
    );
    // the same bytes over USB are not a pad report
    assert_eq!(parse(Sony::DualSense, &report, false), None);
}

#[test]
fn the_short_bluetooth_report_reads_too() {
    let mut report = [0u8; 78];
    report[0] = 0x01;
    report[1..5].copy_from_slice(&[128; 4]);
    report[5] = 0x40 | 4; // circle, D-pad down
    report[7] = 0x02; // touchpad click
    report[8] = 128; // L2 halfway
    let pad = parse(Sony::DualSense, &report, true).unwrap();
    assert_eq!(pad.buttons, B | DOWN | VIEW);
    assert!((pad.left_trigger - 0.5).abs() < 0.01);
}

#[test]
fn a_centred_stick_reads_exactly_zero_and_the_ends_reach_one() {
    assert_eq!(stick_axis(128), 0.0);
    assert_eq!((stick_axis(0), stick_axis(255)), (-1.0, 1.0));
    assert_eq!((stick_axis(64), stick_axis(192)), (-0.5, 64.0 / 127.0));
    // Monotonic, and symmetric in sign about the centre.
    for v in 0..255u8 {
        assert!(stick_axis(v) < stick_axis(v + 1), "{v}");
    }
    assert!((1..=127u8).all(|d| stick_axis(128 - d) < 0.0 && stick_axis(128 + d) > 0.0));
    let mut report = [0u8; 64];
    report[0] = 0x01;
    report[1..5].copy_from_slice(&[128; 4]);
    let pad = parse(Sony::DualSense, &report, false).unwrap();
    assert_eq!((pad.left_x, pad.left_y, pad.right_x, pad.right_y), (0.0, 0.0, 0.0, 0.0));
}

// Ported from VIscosity's hid.rs tests (commit d8db7a0), adapted to
// this reader: sticks centre at 128 here, which reads as exactly 0.

/// A DualSense USB report: sticks, triggers, counter, three button
/// bytes, the rest zero.
fn dualsense_usb(sticks: [u8; 4], triggers: [u8; 2], buttons: [u8; 3]) -> Vec<u8> {
    let mut r = vec![0u8; 64];
    r[0] = 0x01;
    r[1..5].copy_from_slice(&sticks);
    r[5..7].copy_from_slice(&triggers);
    r[8..11].copy_from_slice(&buttons);
    r
}

fn at_rest(v: f32) -> bool {
    v.abs() < 0.01
}

#[test]
fn a_dualsense_on_usb_reads_as_a_console_pad() {
    // Cross, R1, Options, D-pad down-left; left stick fully up and
    // left, right stick at rest, L2 full.
    let r = dualsense_usb([0, 0, 128, 128], [255, 0], [0x20 | 5, 0x02 | 0x20, 0]);
    let pad = parse(Sony::DualSense, &r, false).unwrap();
    assert_eq!(pad.buttons, A | RIGHT_SHOULDER | MENU | DOWN | LEFT);
    assert_eq!((pad.left_x, pad.left_y), (-1.0, 1.0));
    assert!(at_rest(pad.right_x) && at_rest(pad.right_y));
    assert_eq!((pad.left_trigger, pad.right_trigger), (1.0, 0.0));
}

#[test]
fn a_dualsense_on_bluetooth_reads_in_both_report_forms() {
    // The full report: the USB layout one byte later.
    let usb = dualsense_usb([255, 255, 0, 255], [0, 128], [0x80 | 8, 0x40, 0x02]);
    let mut full = vec![0x31, 0x00];
    full.extend(&usb[1..]);
    full.resize(78, 0);
    let pad = parse(Sony::DualSense, &full, true).unwrap();
    assert_eq!(pad, parse(Sony::DualSense, &usb, false).unwrap());
    assert_eq!(pad.buttons, Y | LEFT_STICK | VIEW);
    assert_eq!(
        (pad.left_x, pad.left_y, pad.right_x, pad.right_y),
        (1.0, -1.0, -1.0, -1.0)
    );
    // The short report before the full ones are asked for: buttons
    // before triggers.
    let short = [0x01, 128, 128, 128, 128, 0x10, 0x01, 0, 0, 255];
    let pad = parse(Sony::DualSense, &short, true).unwrap();
    assert_eq!(pad.buttons, X | UP | LEFT_SHOULDER);
    assert_eq!(pad.right_trigger, 1.0);
}

#[test]
fn a_dualshock_4_reads_on_usb_and_bluetooth() {
    let mut usb = vec![0u8; 64];
    usb[0] = 0x01;
    usb[1..5].copy_from_slice(&[128, 128, 255, 0]);
    usb[5] = 0x40 | 2; // circle, D-pad right
    usb[6] = 0x10 | 0x80; // share, R3
    usb[7] = 0x02; // touchpad click
    usb[8] = 0;
    usb[9] = 255;
    let pad = parse(Sony::DualShock4, &usb, false).unwrap();
    assert_eq!(pad.buttons, B | RIGHT | VIEW | RIGHT_STICK);
    assert_eq!(
        (pad.right_x, pad.right_y, pad.right_trigger),
        (1.0, 1.0, 1.0)
    );
    assert!(at_rest(pad.left_x) && at_rest(pad.left_y) && pad.left_trigger == 0.0);
    // The same 0x01 report on Bluetooth, before the full ones: the 10
    // bytes the pad sends then.
    assert_eq!(parse(Sony::DualShock4, &usb[..10], true), Some(pad));
    // The full Bluetooth report: two bytes further in.
    let mut bt = vec![0x11, 0xC0, 0x00];
    bt.extend(&usb[1..]);
    bt.resize(547, 0);
    assert_eq!(parse(Sony::DualShock4, &bt, true), Some(pad));
    // Reports that are not input state, or too short.
    assert_eq!(parse(Sony::DualShock4, &[0x05, 0, 0], false), None);
    assert_eq!(parse(Sony::DualShock4, &usb[..9], false), None);
    assert_eq!(parse(Sony::DualSense, &[], false), None);
    // A DualShock 4 report is not a DualSense's, nor the other way.
    assert_eq!(parse(Sony::DualSense, &bt, true), None);
    assert_eq!(parse(Sony::DualShock4, &[0x31; 78], true), None);
}

#[test]
fn the_adapter_without_a_pad_reads_as_no_pad() {
    let mut report = [0u8; 64];
    report[0] = 0x01;
    assert!(!dongle_empty(&report));
    report[31] = 0x04;
    assert!(dongle_empty(&report));
    // only the 64-byte USB report says so
    assert!(!dongle_empty(&report[..32]));
}

#[test]
fn a_bluetooth_serial_number_holds_the_address_last_byte_first() {
    let pairing = Some([0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB]);
    assert_eq!(serial_mac("abcdef123456"), pairing);
    assert_eq!(serial_mac("AB:CD:EF:12:34:56"), pairing);
    assert_eq!(serial_mac("ab-cd-ef-12-34-56"), pairing);
    assert_eq!(serial_mac("000000000000"), None);
    assert_eq!(serial_mac("abcdef12345"), None);
    assert_eq!(serial_mac("abcdef1234567"), None);
    assert_eq!(serial_mac("Wireless Controller"), None);
    assert_eq!(serial_mac(""), None);
}

#[test]
fn the_crc_is_ieee_crc_32() {
    assert_eq!(crc32(&[b"1234", b"56789"]), 0xCBF4_3926);
}

#[test]
fn rumble_reports_put_the_motors_where_sony_reads_them() {
    let r = rumble_report(Sony::DualSense, false, 48, 0xFF00, 0x8000, Triggers::default());
    assert_eq!(r.len(), 48);
    assert_eq!(&r[..5], &[0x02, 0x03, 0x00, 0x80, 0xFF]);
    let r = rumble_report(Sony::DualShock4, false, 32, 0x1000, 0x2000, Triggers::default());
    assert_eq!(r.len(), 32);
    assert_eq!(&r[..6], &[0x05, 0x01, 0x00, 0x00, 0x20, 0x10]);
    // Over Bluetooth the CRC ends the 78-byte report however long the
    // write is.
    for pad in [Sony::DualSense, Sony::DualShock4] {
        for length in [78, 547] {
            let r = rumble_report(pad, true, length, 0xFFFF, 0, Triggers::default());
            assert_eq!(r.len(), length);
            let crc = crc32(&[&[0xA2], &r[..74]]);
            assert_eq!(&r[74..78], &crc.to_le_bytes());
            assert!(r[78..].iter().all(|&b| b == 0));
        }
    }
    let r = rumble_report(Sony::DualSense, true, 547, 0xFFFF, 0, Triggers::default());
    assert_eq!(&r[..7], &[0x31, 0x00, 0x10, 0x03, 0x00, 0x00, 0xFF]);
    let r = rumble_report(Sony::DualShock4, true, 547, 0xFFFF, 0, Triggers::default());
    assert_eq!(&r[..8], &[0x11, 0xC0, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF]);
}

#[test]
fn dualsense_reports_carry_trigger_effects() {
    let triggers = Triggers {
        right: [0x06, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        left: [0x03, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    };
    let r = rumble_report(Sony::DualSense, false, 48, 0, 0, triggers);
    assert_eq!(r[1], 0x03 | 0x04 | 0x08);
    assert_eq!(&r[11..22], &triggers.right);
    assert_eq!(&r[22..33], &triggers.left);

    // Bluetooth moves the shared part three bytes in, so the effects do
    // too.
    let r = rumble_report(Sony::DualSense, true, 547, 0, 0, triggers);
    assert_eq!(r[3], 0x03 | 0x04 | 0x08);
    assert_eq!(&r[13..24], &triggers.right);
    assert_eq!(&r[24..35], &triggers.left);

    // The DualShock 4 has no adaptive triggers; only the motors.
    let r = rumble_report(Sony::DualShock4, false, 32, 0, 0, triggers);
    assert_eq!(r[1], 0x01);
    assert!(r[2..].iter().all(|&b| b == 0));
}

#[test]
fn trigger_levels_use_the_vibration_form_and_release_cleanly() {
    let eff = vibration(1.0);
    assert_eq!(eff[0], 0x26);
    assert_eq!(&eff[1..3], &[0xFF, 0x03]);
    assert_eq!(&eff[3..7], &[0xFF, 0xFF, 0xFF, 0x3F]);
    assert_eq!(eff[9], 80);
    assert_eq!(vibration(0.0), [0u8; 11]);

    let active = Triggers {
        left: eff,
        right: [0u8; 11],
    };
    let released = resolve_trigger_transition(active, Triggers::default());
    assert_eq!(released.left, effect_off());
    assert_eq!(released.right, [0u8; 11]);
}

#[test]
fn title_presets_encode_multi_position_and_lightbar() {
    let pistol = title_presets::resistance([1, 1, 1, 1, 1, 1, 1, 1, 2, 1]);
    assert_eq!(pistol[0], 0x21);
    assert_eq!(&pistol[1..3], &[0xFF, 0x03]);
    // Zone 8 has strength 2 (encoded 1), others have strength 1 (encoded 0).
    let packed = u32::from_le_bytes(pistol[3..7].try_into().unwrap());
    assert_eq!((packed >> (3 * 8)) & 0x7, 1);
    assert_eq!((packed >> (3 * 7)) & 0x7, 0);

    let brake = title_presets::resistance(title_presets::VEH_BRAKE_HEAVY);
    assert_eq!(brake[0], 0x21);
    // Zones 0..=2 disabled (0), zones 3..=9 enabled -> 0b11_1111_1000 = 0x03F8.
    assert_eq!(&brake[1..3], &[0xF8, 0x03]);

    let usb = rumble_report_with_lightbar(
        Sony::DualSense,
        false,
        48,
        0,
        0,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_MAGENTA),
    );
    assert_eq!(usb[2] & 0x04, 0x04);
    assert_eq!(usb[2] & 0x10, 0x10);
    assert_eq!(usb[44], 0x04);
    assert_eq!(&usb[45..48], &[0xF3, 0x30, 0xD9]);

    let bt = rumble_report_with_lightbar(
        Sony::DualSense,
        true,
        547,
        0,
        0,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_RED),
    );
    assert_eq!(bt[4] & 0x04, 0x04);
    assert_eq!(bt[46], 0x04);
    assert_eq!(&bt[47..50], &[0xFF, 0x00, 0x00]);
}

#[test]
fn dualshock4_lightbar_report_sets_rgb_over_usb_and_bluetooth_and_resets_on_exit() {
    // USB report 0x05: flags at [1] (0x01 rumble | 0x02 LED = 0x03), RGB at [6..9].
    let usb = rumble_report_with_lightbar(
        Sony::DualShock4,
        false,
        32,
        0x8000,
        0x4000,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_MAGENTA),
    );
    assert_eq!(usb[0], 0x05);
    assert_eq!(usb[1], 0x03);
    assert_eq!((usb[4], usb[5]), (0x40, 0x80));
    assert_eq!(&usb[6..9], &title_presets::LIGHTBAR_MAGENTA);

    // Bluetooth report 0x11: flags at [3] (0x03), RGB at [8..11], valid CRC-32 at [74..78].
    let bt = rumble_report_with_lightbar(
        Sony::DualShock4,
        true,
        547,
        0x2000,
        0x1000,
        Triggers::default(),
        Some(title_presets::LIGHTBAR_RED),
    );
    assert_eq!(bt[0], 0x11);
    assert_eq!(bt[1], 0xC0);
    assert_eq!(bt[3], 0x03);
    assert_eq!((bt[6], bt[7]), (0x10, 0x20));
    assert_eq!(&bt[8..11], &title_presets::LIGHTBAR_RED);
    let crc = crc32(&[&[0xA2], &bt[..74]]);
    assert_eq!(&bt[74..78], &crc.to_le_bytes());

    // Exit release with reset_lightbar = true restores default PlayStation blue.
    let reset_usb = release_report(Sony::DualShock4, false, 32, true);
    assert_eq!(reset_usb[1], 0x03);
    assert_eq!((reset_usb[4], reset_usb[5]), (0, 0));
    assert_eq!(&reset_usb[6..9], &LIGHTBAR_DEFAULT);

    // Without a lightbar colour, LED flag stays clear (0x01).
    let no_led = rumble_report(Sony::DualShock4, false, 32, 0x8000, 0, Triggers::default());
    assert_eq!(no_led[1], 0x01);
    assert_eq!(&no_led[6..9], &[0, 0, 0]);
}

#[test]
fn sony_pads_are_known_by_vendor_and_product() {
    assert_eq!(Sony::of(0x054C, 0x0CE6), Some(Sony::DualSense));
    assert_eq!(Sony::of(0x054C, 0x0DF2), Some(Sony::DualSense));
    assert_eq!(Sony::of(0x054C, 0x05C4), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x09CC), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x0BA0), Some(Sony::DualShock4));
    assert_eq!(Sony::of(0x054C, 0x0268), None); // DualShock 3
    assert_eq!(Sony::of(0x045E, 0x0B12), None);
}

#[test]
fn env_parsers_trim_cmd_trailing_spaces() {
    // Windows cmd `set VAR=0 && ...` leaves a trailing space on the value.
    assert_eq!(parse_trigger_setting(None), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("")), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("   ")), TriggerSetting::Auto);
    assert_eq!(parse_trigger_setting(Some("0")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("0 ")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some(" off ")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("FALSE")), TriggerSetting::Off);
    assert_eq!(parse_trigger_setting(Some("1 ")), TriggerSetting::ForceOn);
    assert_eq!(parse_trigger_setting(Some(" true ")), TriggerSetting::ForceOn);
    assert_eq!(parse_trigger_setting(Some("2 ")), TriggerSetting::Test);
    assert_eq!(parse_trigger_setting(Some(" 3 ")), TriggerSetting::Demo);

    assert_eq!(parse_dualsense_mode(None), Mode::Auto);
    assert_eq!(parse_dualsense_mode(Some("0 ")), Mode::Off);
    assert_eq!(parse_dualsense_mode(Some(" off ")), Mode::Off);
    assert_eq!(parse_dualsense_mode(Some("1 ")), Mode::Both);
    assert_eq!(parse_dualsense_mode(Some(" Native ")), Mode::Native);
    assert_eq!(parse_dualsense_mode(Some("oops")), Mode::Auto);

    assert!(parse_flag(Some("1")));
    assert!(parse_flag(Some("1 ")));
    assert!(parse_flag(Some(" true ")));
    assert!(!parse_flag(Some("0 ")));
    assert!(!parse_flag(None));

    assert!(parse_wall_mode(Some("wall")));
    assert!(parse_wall_mode(Some("wall ")));
    assert!(parse_wall_mode(Some(" WALL ")));
    assert!(!parse_wall_mode(Some("0 ")));
    assert!(!parse_wall_mode(None));

    let wall = vibration_for_mode(1.0, true);
    assert_eq!(wall[0], 0x21);
    assert_eq!(wall[9], 0);
    let vib = vibration_for_mode(1.0, false);
    assert_eq!(vib[0], 0x26);
    assert_eq!(vib[9], 80);
}

#[test]
fn exit_release_report_releases_both_triggers_and_stops_motors() {
    let usb = release_report(Sony::DualSense, false, 48, false);
    assert_eq!(usb[0], 0x02);
    assert_eq!(usb[1], 0x03 | 0x04 | 0x08);
    assert_eq!(usb[2] & 0x04, 0); // lightbar untouched
    assert_eq!((usb[3], usb[4]), (0, 0)); // motors off
    assert_eq!(&usb[11..22], &effect_off()); // R2 off (0x05)
    assert_eq!(&usb[22..33], &effect_off()); // L2 off (0x05)

    let bt = release_report(Sony::DualSense, true, 547, true);
    assert_eq!(bt[0], 0x31);
    assert_eq!(bt[3], 0x03 | 0x04 | 0x08);
    assert_eq!(bt[4] & 0x04, 0x04); // lightbar reset requested
    assert_eq!((bt[5], bt[6]), (0, 0));
    assert_eq!(&bt[13..24], &effect_off());
    assert_eq!(&bt[24..35], &effect_off());
    assert_eq!(bt[46], 0);
    assert_eq!(&bt[47..50], &LIGHTBAR_DEFAULT);
    let crc = crc32(&[&[0xA2], &bt[..74]]);
    assert_eq!(&bt[74..78], &crc.to_le_bytes());

    let ds4 = release_report(Sony::DualShock4, false, 32, false);
    assert_eq!(&ds4[..6], &[0x05, 0x01, 0x00, 0x00, 0x00, 0x00]);
}

fn pads() -> Vec<(u64, PadState)> {
    let mut out = Vec::new();
    pads_into(&mut out);
    out
}

/// With a pad connected: sends the fixed test effect (feedback on the
/// right trigger, a weapon stop on the left) for a few seconds. A pad that
/// takes it is easy to tell from one that does not.
#[test]
#[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_triggers -- --ignored --nocapture"]
fn connected_playstation_triggers() {
    use std::time::{Duration, Instant};
    // `test_mode` is read once, and nothing else has asked yet.
    // SAFETY: this test runs by itself; no other thread reads the environment.
    unsafe { std::env::set_var("LARP_DS_TRIGGERS", "2") };
    let found = Instant::now();
    while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
    }
    eprintln!("sending the fixed trigger effect for 8 seconds");
    std::thread::sleep(Duration::from_secs(8));
}

#[test]
fn zero_strength_vibration_releases_trigger_off() {
    // #875: mode 0x26 with strength 0 must emit effect_off (0x05), not an
    // all-zones-enabled payload with force=0 (which DualSense latches stiff).
    let zero_vib = super::super::ps5_trigger::encode(super::super::ps5_trigger::Trigger::Vibration {
        position: 0,
        amplitude: 0,
        frequency: 40,
    });
    assert_eq!(zero_vib, effect_off());
    // Sub-threshold scalar rumble rounding to force=0 must not emit mode 0x26/0x21.
    assert_eq!(vibration_for_mode(0.05, false), [0u8; 11]);
    assert_eq!(vibration_for_mode(0.05, true), [0u8; 11]);
    let active = Triggers {
        left: [0; 11],
        right: vibration(0.5),
    };
    let released = resolve_trigger_transition(active, Triggers::default());
    assert_eq!(released.right, effect_off());
}

#[test]
fn light_only_capture_skips_trigger_getters_and_preserves_trigger_state() {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: AtomicU32 = AtomicU32::new(0);
    unsafe extern "system" fn getter(object: *const c_void) -> i32 {
        CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the synthetic effect stores the type at offset 12.
        unsafe { object.cast::<u32>().add(3).read() as i32 }
    }
    static TABLE: [unsafe extern "system" fn(*const c_void) -> i32; 2] = [getter; 2];
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let base = (TABLE.as_ptr() as usize).min(getter as *const () as usize);
    let trigger = [TABLE.as_ptr() as usize, 2 | (1 << 32), 0, 0];
    let before = lock_triggers(&HOOKED);
    set_live_lightbar(Some("dynamic"));
    for ty in [1, 2] {
        let light = [TABLE.as_ptr() as usize, 4 | (ty << 32), 0x090807, 0];
        let objects = [trigger.as_ptr(), light.as_ptr()];
        let list = [objects.as_ptr() as usize, objects.len()];
        // SAFETY: local objects and static table match the title list layout.
        unsafe { capture(base, list.as_ptr().cast(), false) };
        assert_eq!(
            lightbar(),
            if ty == 1 { Some([7, 8, 9]) } else { None }
        );
        assert_eq!(lock_triggers(&HOOKED), before);
    }
    assert_eq!(CALLS.load(Ordering::Relaxed), 2);
    xbox_led::reset_live();
}

#[test]
fn lightbar_color_parser_supports_off_and_named_presets() {
    assert_eq!(parse_lightbar_color("off"), Some([0, 0, 0]));
    assert_eq!(parse_lightbar_color(" OFF "), Some([0, 0, 0]));
    assert_eq!(parse_lightbar_color("blue"), Some(LIGHTBAR_DEFAULT));
    assert_eq!(parse_lightbar_color("#FF0080"), Some([0xFF, 0x00, 0x80]));
    assert_eq!(parse_lightbar_color("red "), Some(title_presets::LIGHTBAR_RED));
    assert_eq!(parse_lightbar_color("invalid"), None);
}

static STATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn live_lightbar_override_updates_and_returns_to_dynamic() {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            xbox_led::reset_live();
        }
    }
    let _reset = Reset;

    set_live_lightbar(Some("off"));
    assert_eq!(lightbar(), Some([0, 0, 0]));
    set_live_lightbar(Some("magenta"));
    assert_eq!(lightbar(), Some(title_presets::LIGHTBAR_MAGENTA));
    set_live_lightbar(Some("blue"));
    assert_eq!(lightbar(), Some(LIGHTBAR_DEFAULT));
    set_live_lightbar(Some("dynamic"));
    assert_eq!(lightbar(), None);
    xbox_led::title(Some(title_presets::LIGHTBAR_RED));
    assert_eq!(lightbar(), Some(title_presets::LIGHTBAR_RED));
}

#[test]
fn an_open_pad_is_known_without_listing_the_devices() {
    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    host::insert_transport_test_pad(9100, true, false);
    let open = xbox_led::playstation_open();
    host::clear_pads_for_test();
    assert!(open);
    assert!(!xbox_led::playstation_open());
}

#[test]
fn live_trigger_intensity_scales_and_releases_active_effects() {
    use std::sync::atomic::Ordering;

    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            LIVE_TRIGGER_INTENSITY.store(0xFF, Ordering::Release);
            RELEASING.store(false, Ordering::Release);
            CONNECTED_NOW.store(false, Ordering::Release);
            sync_active_hooks();
            clear_effects();
        }
    }
    let _reset = Reset;

    CONNECTED_NOW.store(true, Ordering::Release);
    let weapon = super::super::ps5_trigger::encode(super::super::ps5_trigger::Trigger::Weapon {
        start: 2,
        end: 6,
        strength: 8,
    });
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers {
        left: [0; 11],
        right: weapon,
    };

    set_live_trigger_intensity("strong");
    assert_eq!(triggers().right[3], 7);
    set_live_trigger_intensity("medium");
    assert_eq!(triggers().right[3], 4);
    set_live_trigger_intensity("weak");
    assert_eq!(triggers().right[3], 2);
    set_live_trigger_intensity("off");
    assert_eq!(triggers(), Triggers::default());
    assert_eq!(
        resolve_trigger_transition(Triggers { left: [0; 11], right: weapon }, triggers()).right,
        effect_off()
    );
    // Switching back to strong restores the original full-strength effect immediately.
    set_live_trigger_intensity("strong");
    assert_eq!(triggers().right, weapon);
}

#[test]
fn shutdown_is_idempotent_uninitialized_and_through_disconnect_with_active_trigger() {
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RELEASING.store(false, Ordering::Release);
            CONNECTED_NOW.store(false, Ordering::Release);
            sync_active_hooks();
            clear_effects();
            super::super::haptics::reset_for_test();
        }
    }
    let _reset = Reset;

    // 1. Repeated shutdown when the PS5 backend was never initialized:
    //    idempotent, returns false, and never spawns the haptics thread.
    super::super::shutdown();
    super::super::shutdown();
    assert!(!stop_rumble());
    assert!(!super::super::haptics::player_started_for_test());
    assert_eq!(triggers(), Triggers::default());

    // Reset releasing flag for the active-trigger disconnect & shutdown scenarios.
    RELEASING.store(false, Ordering::Release);
    super::super::haptics::reset_for_test();

    // 2. Pad connects (partial init: state = None) while an adaptive trigger
    //    and dynamic lightbar are active, then disconnects mid-effect.
    let weapon = super::super::ps5_trigger::encode(super::super::ps5_trigger::Trigger::Weapon {
        start: 2,
        end: 6,
        strength: 8,
    });
    let active = Triggers {
        left: [0; 11],
        right: weapon,
    };
    host::insert_test_pad(9001, true);
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = active;
    xbox_led::title(Some(title_presets::LIGHTBAR_RED));
    assert_eq!(triggers(), active);
    assert_eq!(lightbar(), Some(title_presets::LIGHTBAR_RED));

    host::on_pad_disconnected(9001);
    assert!(!CONNECTED_NOW.load(Ordering::Acquire));
    assert_eq!(triggers(), Triggers::default());
    assert_eq!(lightbar(), Some(title_presets::LIGHTBAR_RED));
    // Any active trigger transitions cleanly to DualSense mode 0x05 (off).
    let transition = resolve_trigger_transition(active, triggers());
    assert_eq!(transition.right, effect_off());

    // Repeated shutdown after disconnect must remain a fast no-op.
    super::super::shutdown();
    super::super::shutdown();
    assert!(!stop_rumble());

    // 3. Concurrent disconnect during shutdown while a trigger is active
    //    (e.g. host_gpu_failed + PadReleaseGuard unwinding simultaneously):
    //    first shutdown wakes promptly on disconnect, second is a no-op.
    RELEASING.store(false, Ordering::Release);
    super::super::haptics::reset_for_test();
    host::insert_test_pad(9002, true);
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = active;
    let disconnector = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(15));
        let rel = release_report(Sony::DualSense, false, 48, true);
        assert_eq!(&rel[11..22], &effect_off());
        assert_eq!(&rel[22..33], &effect_off());
        host::on_pad_disconnected(9002);
    });
    let started = Instant::now();
    assert!(stop_rumble());
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "shutdown should wake promptly when the pad finishes releasing"
    );
    disconnector.join().unwrap();
    // Second and third shutdown calls (e.g. PadReleaseGuard drop) are idempotent.
    super::super::shutdown();
    assert!(!stop_rumble());
    // Late `set_levels` during shutdown must not repopulate trigger state.
    set_levels(super::super::Feedback::current(), 1.0, 1.0);
    assert_eq!(triggers(), Triggers::default());
}

/// With a pad connected: rumbles each PlayStation pad for a second, then
/// prints every change of state for `LARP_PAD_SECONDS` (default 20).
#[test]
#[ignore = "needs a pad: cargo test -p larp-hle connected_playstation_pads -- --ignored --nocapture"]
fn connected_playstation_pads() {
    use std::time::{Duration, Instant};
    let found = Instant::now();
    while pads().is_empty() && found.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(100));
    }
    let ids: Vec<u64> = pads().iter().map(|&(id, _)| id).collect();
    eprintln!("PlayStation pads: {ids:?}");
    for &id in &ids {
        rumble(id, super::super::Feedback::current().motors(0xFFFF, 0x8000));
    }
    std::thread::sleep(Duration::from_secs(1));
    for &id in &ids {
        rumble(id, super::super::Motors::default());
    }
    let seconds = std::env::var("LARP_PAD_SECONDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(20);
    let end = Instant::now() + Duration::from_secs(seconds);
    let mut last = Vec::new();
    while Instant::now() < end {
        let now = pads();
        if now != last {
            for (id, pad) in &now {
                eprintln!(
                    "pad {id}: buttons {:#06x} lt {:.2} rt {:.2} left ({:.2}, {:.2}) right ({:.2}, {:.2})",
                    pad.buttons,
                    pad.left_trigger,
                    pad.right_trigger,
                    pad.left_x,
                    pad.left_y,
                    pad.right_x,
                    pad.right_y
                );
            }
            last = now;
        }
        std::thread::sleep(Duration::from_millis(8));
    }
}

#[test]
fn haptics_mode_output_report_clears_vibration_bits() {
    let r = output_report(Sony::DualSense, false, 48, None, Triggers::default(), None);
    assert_eq!(r[0], 0x02);
    assert_eq!(r[1] & 0x03, 0x00);
    assert_eq!(r[3], 0);
    assert_eq!(r[4], 0);
    let bt = output_report(Sony::DualSense, true, 78, None, Triggers::default(), None);
    assert_eq!(bt[0], 0x31);
    assert_eq!(bt[3] & 0x03, 0x00);
    let expected_crc = crc32(&[&[0xA2], &bt[..74]]).to_le_bytes();
    assert_eq!(&bt[74..78], &expected_crc);
}

#[test]
fn bluetooth_haptics_report_encodes_header_samples_and_crc() {
    let mut samples = [0i8; HAPTICS_SAMPLES];
    samples[0] = 42;
    samples[HAPTICS_SAMPLES - 1] = -17;
    let r = haptics_report(5, &samples, 142);
    assert_eq!(r.len(), 142);
    assert_eq!(r[0], 0x32);
    assert_eq!(r[1], 5 << 4);
    assert_eq!(&r[2..11], &[0x91, 7, 0xFE, 0, 0, 0, 0, 0xFF, 5]);
    assert_eq!(r[11], 0x92);
    assert_eq!(r[12], HAPTICS_SAMPLES as u8);
    assert_eq!(r[13], 42u8);
    assert_eq!(r[13 + HAPTICS_SAMPLES - 1], (-17i8) as u8);
    let expected_crc = crc32(&[&[0xA2], &r[..138]]).to_le_bytes();
    assert_eq!(&r[138..142], &expected_crc);
}

#[test]
fn the_speaker_path_report_selects_the_pad_speaker_like_linux() {
    let mut r = release_report(Sony::DualSense, false, 48, false);
    let before = r.clone();
    with_audio_path(&mut r, Sony::DualSense, false, AudioPath::Speaker);
    assert_eq!(r[1], before[1] | 0x80 | 0x20);
    assert_eq!(r[1 + 5], 0x64);
    assert_eq!(r[1 + 7], 0x30);
    assert_eq!(r[2], before[2] | 0x80);
    assert_eq!(r[1 + 37], 0x02);
    assert_eq!(&r[3..5], &before[3..5]);
    assert_eq!(&r[11..33], &before[11..33]);
}

#[test]
fn the_jack_path_report_puts_the_pad_back_to_its_default() {
    let mut back = release_report(Sony::DualSense, false, 48, false);
    with_audio_path(&mut back, Sony::DualSense, false, AudioPath::Jack);
    assert_eq!(back[1] & 0x80, 0x80);
    assert_eq!(back[1] & 0x20, 0);
    assert_eq!(back[1 + 7], 0);
    assert_eq!(back[2] & 0x80, 0);
}

#[test]
fn only_a_dualsense_report_gets_an_audio_path() {
    for (pad, bluetooth, length) in [
        (Sony::DualShock4, false, 32),
        (Sony::DualShock4, true, 78),
    ] {
        let before = release_report(pad, bluetooth, length, false);
        let mut r = before.clone();
        with_audio_path(&mut r, pad, bluetooth, AudioPath::Speaker);
        assert_eq!(r, before, "{pad:?} bluetooth={bluetooth}");
    }
    let mut short_usb = vec![0x02; 32];
    with_audio_path(&mut short_usb, Sony::DualSense, false, AudioPath::Speaker);
    assert_eq!(short_usb, vec![0x02; 32]);
    let mut short_bt = vec![0x31; 70];
    with_audio_path(&mut short_bt, Sony::DualSense, true, AudioPath::Speaker);
    assert_eq!(short_bt, vec![0x31; 70]);
    let mut wrong_bt_id = vec![0x32; 78];
    with_audio_path(&mut wrong_bt_id, Sony::DualSense, true, AudioPath::Speaker);
    assert_eq!(wrong_bt_id, vec![0x32; 78]);
    let mut bt = output_report(Sony::DualSense, true, 547, None, Triggers::default(), None);
    with_audio_path(&mut bt, Sony::DualSense, true, AudioPath::Speaker);
    assert_eq!(bt[3] & 0xA0, 0xA0);
    assert_eq!(bt[4] & 0x80, 0x80);
    assert_eq!(bt[8], 0x64);
    assert_eq!(bt[10], 0x30);
    assert_eq!(bt[40], 0x02);
    assert_eq!(&bt[74..78], &crc32(&[&[0xA2], &bt[..74]]).to_le_bytes());
}

#[test]
fn should_send_audio_path_only_on_dualsense_changes() {
    assert!(should_send_audio_path(true, None, AudioPath::Jack));
    assert!(should_send_audio_path(true, None, AudioPath::Speaker));
    assert!(!should_send_audio_path(true, Some(AudioPath::Jack), AudioPath::Jack));
    assert!(should_send_audio_path(true, Some(AudioPath::Jack), AudioPath::Speaker));
    assert!(!should_send_audio_path(false, None, AudioPath::Speaker));
}

#[test]
fn headphones_in_the_pad_keep_its_jack() {
    let mut usb = vec![0u8; 64];
    usb[0] = 0x01;
    assert!(!headphones_in(Sony::DualSense, &usb, false));
    usb[54] = 0x01;
    assert!(headphones_in(Sony::DualSense, &usb, false));
    let mut bt = vec![0u8; 78];
    bt[0] = 0x31;
    bt[55] = 0x03;
    assert!(headphones_in(Sony::DualSense, &bt, true));
    assert!(!headphones_in(Sony::DualShock4, &usb, false));
    assert!(!headphones_in(Sony::DualSense, &usb[..40], false));
    assert_eq!(audio_path(true, false), AudioPath::Speaker);
    assert_eq!(audio_path(true, true), AudioPath::Jack);
    assert_eq!(audio_path(false, false), AudioPath::Jack);
}

#[test]
fn bt_audio_path_sets_common3_offsets_and_recomputes_crc() {
    let mut r = output_report(Sony::DualSense, true, 547, None, Triggers::default(), None);
    let before = r.clone();
    with_bt_audio_path(&mut r, AudioPath::Speaker, 0x64);
    assert_eq!(r.len(), 547);
    assert_eq!(r[3], before[3] | 0x80 | 0x20);
    assert_eq!(r[4], before[4] | 0x80);
    assert_eq!(r[8], 0x64);
    assert_eq!(r[10], 0x30);
    assert_eq!(r[40], 0x02);
    let expected_crc = crc32(&[&[0xA2], &r[..74]]).to_le_bytes();
    assert_eq!(&r[74..78], &expected_crc);
    assert!(r[78..].iter().all(|&b| b == 0));

    let mut jack = r.clone();
    with_bt_audio_path(&mut jack, AudioPath::Jack, 0x64);
    assert_eq!(jack[3] & 0x80, 0x80);
    assert_eq!(jack[10], 0x00);
    let expected_jack_crc = crc32(&[&[0xA2], &jack[..74]]).to_le_bytes();
    assert_eq!(&jack[74..78], &expected_jack_crc);
    assert!(jack[78..].iter().all(|&b| b == 0));
}

#[test]
fn bluetooth_audio_report_packs_0x35_and_0x36_tlvs_with_crc_and_padding() {
    let opus: Vec<u8> = (0u8..200).collect();
    let r35 = bluetooth_audio_report(0x35, 0x0A, 7, None, &opus, 547);
    assert_eq!(r35.len(), 547);
    assert_eq!(r35[0], 0x35);
    assert_eq!(r35[1], 0xA0);
    assert_eq!(&r35[2..11], &[0x91, 7, 0xFE, 0, 0, 0, 0, 0xFF, 7]);
    assert_eq!(r35[11], 0x93);
    assert_eq!(r35[12], 0xC8);
    assert_eq!(&r35[13..213], opus.as_slice());
    assert_eq!(
        &r35[330..334],
        &crc32(&[&[0xA2], &r35[..330]]).to_le_bytes()
    );
    assert!(r35[334..].iter().all(|&b| b == 0));

    let mut haptics = [0i8; HAPTICS_SAMPLES];
    haptics[0] = 33;
    haptics[HAPTICS_SAMPLES - 1] = -44;
    for (report_id, proto_len) in [(0x35u8, 334usize), (0x36u8, 398usize)] {
        let r = bluetooth_audio_report(report_id, 0x03, 9, Some(&haptics), &opus, 547);
        assert_eq!(r.len(), 547);
        assert_eq!(r[0], report_id);
        assert_eq!(r[1], 0x30);
        assert_eq!(&r[2..11], &[0x91, 7, 0xFE, 0, 0, 0, 0, 0xFF, 9]);
        assert_eq!(r[11], 0x92);
        assert_eq!(r[12], 0x40);
        assert_eq!(r[13], 33u8);
        assert_eq!(r[76], (-44i8) as u8);
        assert_eq!(r[77], 0x93);
        assert_eq!(r[78], 0xC8);
        assert_eq!(&r[79..279], opus.as_slice());
        let crc_at = proto_len - 4;
        assert_eq!(
            &r[crc_at..proto_len],
            &crc32(&[&[0xA2], &r[..crc_at]]).to_le_bytes()
        );
        assert!(r[proto_len..].iter().all(|&b| b == 0));
    }
}

#[test]
#[ignore = "needs a Bluetooth DualSense: cargo test -p larp-hle --lib bt_speaker_tone_poc -- --ignored --nocapture"]
fn bt_speaker_tone_poc() {
    use std::time::{Duration, Instant};
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::Media::{timeBeginPeriod, timeEndPeriod};
    use windows_sys::Win32::System::Threading::CreateEventW;

    struct TimerPeriod(u32);
    impl Drop for TimerPeriod {
        fn drop(&mut self) {
            // SAFETY: balances the `timeBeginPeriod` call made when constructing `self`.
            unsafe {
                timeEndPeriod(self.0);
            }
        }
    }

    let seconds: u64 = std::env::var("DS_BT_POC_SECONDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(3);
    let freq: f32 = std::env::var("DS_BT_POC_FREQ")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(440.0);
    let channels: usize = std::env::var("DS_BT_POC_CHANNELS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(1);
    let bitrate: i32 = std::env::var("DS_BT_POC_BITRATE")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(160_000);
    let report_id: u8 = std::env::var("DS_BT_POC_REPORT")
        .ok()
        .and_then(|s| {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u8::from_str_radix(hex, 16).ok()
            } else {
                t.parse().ok()
            }
        })
        .unwrap_or(0x35);
    assert!(
        matches!(report_id, 0x34 | 0x35 | 0x36),
        "DS_BT_POC_REPORT must be 0x34, 0x35, or 0x36 (got {report_id:#x})"
    );
    let mode = std::env::var("DS_BT_POC_MODE").unwrap_or_else(|_| "speaker".to_string());
    let combined = mode.trim().eq_ignore_ascii_case("combined");
    let volume: u8 = std::env::var("DS_BT_POC_VOLUME")
        .ok()
        .and_then(|s| {
            let t = s.trim();
            if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                u8::from_str_radix(hex, 16).ok()
            } else {
                t.parse().ok()
            }
        })
        .unwrap_or(0x64);
    let app_name = std::env::var("DS_BT_POC_APP").unwrap_or_else(|_| "lowdelay".to_string());
    let (app, app_label) = match app_name.trim().to_ascii_lowercase().as_str() {
        "lowdelay" => (larp_opus::Application::RestrictedLowDelay, "lowdelay"),
        "voip" => (larp_opus::Application::Voip, "voip"),
        _ => (larp_opus::Application::Audio, "audio"),
    };
    let period_us: u64 = std::env::var("DS_BT_POC_PERIOD_US")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(10_667);

    let mut found = None;
    for path in host::hid_paths() {
        let lower = String::from_utf16_lossy(&path).to_ascii_lowercase();
        if !lower.contains("054c") {
            continue;
        }
        let Some((handle, mut reports, pad, _dongle)) = host::open(&path) else {
            continue;
        };
        let bluetooth = lower.contains("{00001124-") || reports.input.len() > 64;
        if pad == Sony::DualSense && bluetooth && reports.output > 0 {
            if host::full_reports(handle, pad, &mut reports.feature) {
                found = Some((handle, reports, lower));
                break;
            }
        }
        // SAFETY: handle opened above and not retained.
        unsafe {
            CloseHandle(handle);
        }
    }

    let Some((handle, reports, device_path)) = found else {
        panic!(
            "No awake Bluetooth DualSense found — unplug USB, pair/connect DualSense over Bluetooth, and re-run."
        );
    };
    let input_len = reports.input.len();
    let output_len = reports.output;

    // SAFETY: unnamed manual-reset event; no security attributes.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    assert!(!event.is_null(), "CreateEventW failed");

    const RATE: u32 = 48_000;
    const FRAME_SIZE: usize = 480;
    let period = Duration::from_micros(period_us);
    const TAIL_FRAMES: u64 = 20;

    let mut encoder = larp_opus::Encoder::new(RATE, channels, app).unwrap();
    encoder.set_bitrate(bitrate).unwrap();
    encoder.set_vbr(false).unwrap();

    let mut enable_report =
        output_report(Sony::DualSense, true, output_len, None, Triggers::default(), None);
    with_bt_audio_path(&mut enable_report, AudioPath::Speaker, volume);
    let enable_ok = host::write(handle, event, &enable_report);
    eprintln!(
        "BT DualSense PoC: path={device_path} in={input_len} out={output_len} \
         report={report_id:#x} mode={} ch={channels} app={app_label} bitrate={bitrate} \
         period_us={period_us} freq={freq}Hz vol={volume:#x} enable_0x31={enable_ok}",
        if combined { "combined" } else { "speaker" }
    );
    std::thread::sleep(Duration::from_millis(20));

    // SAFETY: balanced by `_timer` drop.
    let _timer = {
        unsafe {
            timeBeginPeriod(1);
        }
        TimerPeriod(1)
    };

    let total_frames = seconds * 100;
    let mut pcm = vec![0.0f32; FRAME_SIZE * channels];
    let mut opus_buf = [0u8; 256];
    let mut haptics_buf = [0i8; HAPTICS_SAMPLES];
    let mut seq = 0u8;
    let mut counter = 0u8;
    let mut sent = 0u64;
    let mut failed = 0u64;
    let mut opus_min = usize::MAX;
    let mut opus_max = 0usize;
    let mut tocs = Vec::<u8>::new();
    let mut dt_min_us = u128::MAX;
    let mut dt_max_us = 0u128;
    let mut dt_sum_us = 0u128;
    let mut dt_count = 0u64;
    let mut sample_idx = 0u64;
    let mut haptic_idx = 0u64;
    let mut prev_send = None::<Instant>;
    let mut next = Instant::now();

    for frame_idx in 0..(total_frames + TAIL_FRAMES) {
        let now = Instant::now();
        if next > now {
            let rem = next - now;
            if rem > Duration::from_millis(1) {
                std::thread::sleep(rem - Duration::from_millis(1));
            }
            while Instant::now() < next {
                std::hint::spin_loop();
            }
        } else if now - next > period * 4 {
            next = now;
        }
        next += period;

        if frame_idx < total_frames {
            for i in 0..FRAME_SIZE {
                let t = sample_idx as f32 / RATE as f32;
                let s = 0.35 * (std::f32::consts::TAU * freq * t).sin();
                for ch in 0..channels {
                    pcm[i * channels + ch] = s;
                }
                sample_idx += 1;
            }
        } else {
            pcm.fill(0.0);
        }

        let len = encoder.encode_float(&pcm, FRAME_SIZE, &mut opus_buf).unwrap();
        opus_min = opus_min.min(len);
        opus_max = opus_max.max(len);
        if frame_idx < total_frames && len > 0 && !tocs.contains(&opus_buf[0]) {
            tocs.push(opus_buf[0]);
        }

        let haptics_opt = if combined && frame_idx < total_frames {
            for pair in haptics_buf.chunks_exact_mut(2) {
                let t = haptic_idx as f32 / 3_000.0;
                let h = (0.35 * 127.0 * (std::f32::consts::TAU * 60.0 * t).sin()).round() as i8;
                pair[0] = h;
                pair[1] = h;
                haptic_idx += 1;
            }
            Some(&haptics_buf)
        } else {
            None
        };

        let pkt = bluetooth_audio_report(
            report_id,
            seq,
            counter,
            haptics_opt,
            &opus_buf[..len],
            output_len,
        );
        let send_time = Instant::now();
        if let Some(prev) = prev_send {
            let dt_us = send_time.duration_since(prev).as_micros();
            dt_min_us = dt_min_us.min(dt_us);
            dt_max_us = dt_max_us.max(dt_us);
            dt_sum_us += dt_us;
            dt_count += 1;
        }
        prev_send = Some(send_time);

        if host::write(handle, event, &pkt) {
            sent += 1;
        } else {
            failed += 1;
        }
        seq = (seq + 1) & 0x0F;
        counter = counter.wrapping_add(1);
    }

    let mut restore_report =
        output_report(Sony::DualSense, true, output_len, None, Triggers::default(), None);
    with_bt_audio_path(&mut restore_report, AudioPath::Jack, volume);
    let restore_ok = host::write(handle, event, &restore_report);

    // SAFETY: owned exclusively by this test.
    unsafe {
        CloseHandle(event);
        CloseHandle(handle);
    }

    let avg_ms = if dt_count > 0 {
        (dt_sum_us as f64 / dt_count as f64) / 1000.0
    } else {
        0.0
    };
    let min_ms = if dt_count > 0 {
        dt_min_us as f64 / 1000.0
    } else {
        0.0
    };
    let max_ms = if dt_count > 0 {
        dt_max_us as f64 / 1000.0
    } else {
        0.0
    };
    eprintln!(
        "Summary: app={app_label} period_us={period_us} tocs={tocs:#04x?} \
         opus_bytes={opus_min}..={opus_max} sent={sent} failed={failed} \
         interval_ms={min_ms:.2}/{avg_ms:.2}/{max_ms:.2} (min/avg/max) restore_0x31={restore_ok}"
    );
}

#[test]
fn scan_prefers_usb_paths_and_reports_active_dualsense_transport() {
    let bt_path: Vec<u16> = r"\\?\hid#{00001124-0000-1000-8000-00805f9b34fb}_vid&0002054c_pid&0ce6#b&1&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}"
        .encode_utf16()
        .collect();
    let usb_path: Vec<u16> = r"\\?\hid#vid_054c&pid_0ce6&mi_03#8&1&0&0000#{4d1e55b2-f16f-11cf-88cb-001111000030}"
        .encode_utf16()
        .collect();
    let mut paths = vec![bt_path.clone(), usb_path.clone()];
    host::sort_paths_usb_first(&mut paths);
    assert_eq!(paths[0], usb_path);
    assert_eq!(paths[1], bt_path);

    let _guard = STATE_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    host::clear_pads_for_test();
    assert_eq!(host::dualsense_transport(), None);
    host::insert_transport_test_pad(7001, false, true);
    assert_eq!(host::dualsense_transport(), Some(true));
    host::insert_transport_test_pad(7002, true, false);
    assert_eq!(host::dualsense_transport(), Some(false));
    host::on_pad_disconnected(7002);
    assert_eq!(host::dualsense_transport(), Some(true));
    host::on_pad_disconnected(7001);
    assert_eq!(host::dualsense_transport(), None);
}
