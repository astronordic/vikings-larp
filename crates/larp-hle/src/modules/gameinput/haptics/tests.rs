use super::*;

#[test]
fn the_motors_hum_on_the_actuators_only_while_they_run() {
    let mut hum = Hum::default();
    let mut frames = [[0.0f32; 2]; 480];
    assert!(!hum.add(&mut frames, (0.0, 0.0), 1.0));
    assert!(frames.iter().all(|f| *f == [0.0, 0.0]));
    assert!(hum.add(&mut frames, (1.0, 0.0), 0.5));
    let peak = |c: usize| frames.iter().fold(0f32, |m, f| m.max(f[c].abs()));
    assert!((peak(0) - Hum::LEVEL * 0.5).abs() < 0.01);
    assert_eq!(peak(1), 0.0);
    assert_eq!(hum.t, 480 % (RATE / 20));
    assert!(!hum.add(&mut frames, (0.0, 0.0), 1.0));
    assert_eq!(hum.t, 0);
}

#[test]
fn set_motors_keeps_the_high_bytes_heavy_first() {
    set_motors((0xFF00, 0x8000));
    let (heavy, light) = motors();
    assert_eq!(heavy, 1.0);
    assert!((light - 128.0 / 255.0).abs() < 1e-6);
    set_motors((0, 0));
    assert_eq!(motors(), (0.0, 0.0));
}

#[test]
fn each_link_streams_on_its_own_flag() {
    BLUETOOTH_STREAMING.store(true, Ordering::Release);
    assert!(streaming(true));
    BLUETOOTH_STREAMING.store(false, Ordering::Release);
    assert!(!streaming(true));
}

#[test]
fn bluetooth_samples_are_band_limited_signed_bytes_every_sixteenth_frame() {
    let mut band = super::super::band::Band::new();
    let quiet = [[0.0f32; 2]; BT_BLOCK];
    assert_eq!(bluetooth_samples(&mut band, &quiet, 4.0), [0; super::super::playstation::HAPTICS_SAMPLES]);
    let loud = [[1.0f32, -1.0]; BT_BLOCK];
    let mut last = [0i8; super::super::playstation::HAPTICS_SAMPLES];
    for _ in 0..4 {
        last = bluetooth_samples(&mut band, &loud, 1.0);
    }
    assert!(last.chunks_exact(2).all(|pair| pair[0] >= 126 && pair[1] <= -126));
    assert_eq!(BT_BLOCK, 512);
}

#[test]
fn with_the_ps5_gain_in_the_title_ours_defaults_to_unity() {
    assert_eq!(default_gain_db(true), 0.0);
    assert_eq!(default_gain_db(false), DEFAULT_GAIN_DB);
    assert_eq!(decibels_to_gain(None, default_gain_db(true)), 1.0);
    assert!((decibels_to_gain(Some("6"), default_gain_db(true)) - 10f32.powf(0.3)).abs() < 1e-6);
}

#[test]
fn haptics_yield_to_the_mod_once_it_is_planned() {
    assert!(!yields_to_mod());
    defer_to_mod();
    assert!(yields_to_mod());
}

#[test]
fn the_mod_is_known_by_both_of_its_file_names() {
    assert!(DUALSENSE_MOD.contains(&"dualsense-ps5.dll"));
    assert!(DUALSENSE_MOD.contains(&"dualsense_ps5.dll"));
}

#[test]
fn the_saved_haptics_gain_reaches_the_pad_in_decibels() {
    assert_eq!(GAIN_DB_RANGE, -24.0..=24.0);
    assert_eq!(gain_from_text(Some("-6")), 10f32.powf(-6.0 / 20.0));
    assert_eq!(gain_from_text(Some("12")), 10f32.powf(12.0 / 20.0));
    assert_eq!(gain_from_text(Some("-30")), 10f32.powf(-24.0 / 20.0));
    assert_eq!(gain_from_text(Some("30")), 10f32.powf(24.0 / 20.0));
    assert_eq!(gain_from_text(None), 10f32.powf(DEFAULT_GAIN_DB / 20.0));
}

#[test]
fn ring_keeps_order_and_drops_oldest() {
    let mut r = Ring::new(4);
    r.push(&[1.0, 2.0, 3.0], &[-1.0, -2.0, -3.0]);
    r.push(&[4.0, 5.0], &[-4.0, -5.0]);
    assert_eq!(r.dropped, 1);
    assert_eq!(r.frames, 2);
    assert_eq!(r.peak, 5.0);
    let mut out = [[0.0; 2]; 8];
    assert_eq!(r.pop_into(&mut out), 4);
    assert_eq!(
        out[..4],
        [[2.0, -2.0], [3.0, -3.0], [4.0, -4.0], [5.0, -5.0]]
    );
    assert_eq!(r.pop_into(&mut out), 0);
    r.push(&[1.0, 2.0, 3.0], &[0.0; 3]);
    r.trim(1);
    assert_eq!(r.pop_into(&mut out), 1);
    assert_eq!(out[0], [3.0, 0.0]);
}

#[test]
fn interleaves_on_channels_3_and_4() {
    let mut out = [9.0f32; 8];
    interleave(&[[0.1, -0.2], [0.5, 0.9]], &[], 2.0, 1.0, 4, &mut out);
    assert_eq!(out, [0.0, 0.0, 0.2, -0.4, 0.0, 0.0, 1.0, 1.0]);
    // Fewer than 4 channels: nothing is played.
    let mut out = [9.0f32; 4];
    interleave(&[[0.1, 0.2], [0.3, 0.4]], &[], 1.0, 1.0, 2, &mut out);
    assert_eq!(out, [0.0; 4]);
}

#[test]
fn endpoint_names() {
    assert!(player::is_dualsense(
        "Speakers (DualSense Wireless Controller)"
    ));
    assert!(player::is_dualsense("Speakers (Wireless Controller)"));
    assert!(!player::is_dualsense("Speakers (Realtek(R) Audio)"));
}

#[test]
fn endpoint_selection_skips_failing_and_stereo_endpoints_to_reach_usb_4ch() {
    let candidates = vec![
        (0u32, "Speakers (Realtek(R) Audio)".to_owned()),
        (1u32, "Speakers (Wireless Controller)".to_owned()),
        (2u32, "Headset (Wireless Controller)".to_owned()),
        (3u32, "Speakers (DualSense Wireless Controller)".to_owned()),
    ];
    let picked = player::select_endpoint(candidates, |&id, _| match id {
        1 => Err("AUDCLNT_E_DEVICE_INVALIDATED"),
        2 => Ok(2),
        3 => Ok(4),
        other => panic!("non-DualSense endpoint {other} should not be probed"),
    });
    assert_eq!(
        picked,
        Some((3u32, "Speakers (DualSense Wireless Controller)".to_owned()))
    );

    // When every matching candidate fails or is non-4-channel, returns None cleanly.
    let none = player::select_endpoint(
        vec![
            (10u32, "Speakers (Wireless Controller)".to_owned()),
            (11u32, "Headset (DualSense Wireless Controller)".to_owned()),
        ],
        |&id, _| if id == 10 { Err("unavailable") } else { Ok(2) },
    );
    assert_eq!(none, None);
}

#[test]
fn wake_player_interrupts_reconnect_wait_promptly() {
    use std::time::{Duration, Instant};

    let seq = wake_seq();
    let waker = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(20));
        wake_player();
    });
    let started = Instant::now();
    wait_for_retry(seq, Duration::from_secs(3));
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "retry wait should wake promptly on USB reconnect or shutdown"
    );
    waker.join().unwrap();
}

#[test]
fn disabling_and_reenabling_haptics_updates_mixer_capture() {
    let old = ENABLED.load(Ordering::Acquire);
    for on in [false, true] {
        set_haptics(on);
        assert_eq!(ENABLED.load(Ordering::Acquire), on);
    }
    set_haptics(old);
}

#[test]
fn dualsense_off_disables_even_explicit_ps5_feel() {
    use super::super::playstation::Mode;

    assert!(!super::ps5_feel_enabled(Mode::Off, Some("1"), || panic!("no pad probe while disabled")));
    assert!(super::ps5_feel_enabled(Mode::Auto, Some("1"), || false));
    assert!(super::ps5_feel_enabled(Mode::Auto, None, || true));
    assert!(!super::ps5_feel_enabled(Mode::Auto, None, || false));
}

#[test]
fn haptics_env_parser_trims_whitespace() {
    assert_eq!(parse_haptics_setting(None), HapticsSetting::Auto);
    assert_eq!(parse_haptics_setting(Some("")), HapticsSetting::Auto);
    assert_eq!(parse_haptics_setting(Some("   ")), HapticsSetting::Auto);
    assert_eq!(parse_haptics_setting(Some("0")), HapticsSetting::Off);
    // Windows cmd `set LARP_DS_HAPTICS=0 && ...` leaves a trailing space.
    assert_eq!(parse_haptics_setting(Some("0 ")), HapticsSetting::Off);
    assert_eq!(parse_haptics_setting(Some(" off ")), HapticsSetting::Off);
    assert_eq!(parse_haptics_setting(Some("FALSE")), HapticsSetting::Off);
    assert_eq!(parse_haptics_setting(Some("1")), HapticsSetting::ForceOn);
    assert_eq!(parse_haptics_setting(Some("1 ")), HapticsSetting::ForceOn);
    assert_eq!(parse_haptics_setting(Some(" true ")), HapticsSetting::ForceOn);
}

#[test]
fn gain_from_text_clamps_to_safe_range_and_falls_back_on_invalid_input() {
    let db = |v: f32| 10f32.powf(v / 20.0);
    let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
    assert!(close(gain_from_text(Some("40")), db(24.0)));
    assert!(close(gain_from_text(Some("-100")), db(-24.0)));
    assert!(close(gain_from_text(Some(" 8 ")), db(8.0)));
    assert!(close(gain_from_text(Some("20")), db(20.0)));
    assert!(close(gain_from_text(Some("0")), 1.0));
    for junk in [None, Some(""), Some("x"), Some("NaN"), Some("inf")] {
        assert!(close(gain_from_text(junk), db(DEFAULT_GAIN_DB)), "{junk:?}");
    }
}

#[test]
fn title_slider_mutes_all_feedback_and_discards_pending_data() {
    use super::super::{Feedback, playstation};

    // Run in an isolated child process so global feedback generation, ring,
    // and trigger state never race parallel tests (#17).
    const CHILD: &str = "LARP_TEST_CONTROLLER_FEEDBACK";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1")
            .env("LARP_DS_TRIGGERS", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    let apply = |strength: u32| {
        let mut block = [0u8; larp_game::settings::BLOCK_SIZE];
        block[0x230..0x234].copy_from_slice(&strength.to_le_bytes());
        // SAFETY: private complete settings block, no title initialized.
        unsafe { crate::settings::applying(block.as_mut_ptr()) };
    };
    apply(10);
    let original = Feedback::current();
    let motors = original.motors(10, 20);
    assert_eq!(motors.speeds(), (10, 20));
    let mut ring = Ring::new(8);
    ring.push(&[1.0], &[1.0]);
    *lock() = Some(ring);
    playstation::set_levels(original, 1.0, 1.0);
    let active = playstation::triggers();
    assert_ne!(active, playstation::Triggers::default());

    // Dragging the in-game slider to 0 mutes motors, triggers, and flushes ring.
    apply(0);
    assert_eq!(motors.speeds(), (0, 0));
    assert_eq!(lock().as_ref().unwrap().len, 0);
    assert_eq!(playstation::triggers(), playstation::Triggers::default());
    playstation::set_levels(Feedback::current(), 1.0, 1.0);
    assert_eq!(playstation::triggers(), playstation::Triggers::default());

    // Moving back to 1 unmutes new requests while still rejecting stale pre-mute ones.
    apply(1);
    playstation::set_levels(original, 1.0, 1.0);
    assert_eq!(playstation::triggers(), playstation::Triggers::default());
    assert_eq!(motors.speeds(), (0, 0));
    let resumed = Feedback::current();
    assert_eq!(resumed.motors(10, 20).speeds(), (10, 20));
    playstation::set_levels(resumed, 1.0, 1.0);
    assert_eq!(playstation::triggers(), active);
}

#[test]
fn speaker_plays_on_channels_1_and_2_beside_the_haptics() {
    let mut out = [9.0f32; 12];
    interleave(
        &[[0.1, -0.2]],
        &[[0.25, 0.25], [-0.5, -0.5], [0.8, 0.8]],
        2.0,
        2.0,
        4,
        &mut out,
    );
    assert_eq!(
        out,
        [0.5, 0.5, 0.2, -0.4, -1.0, -1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    );
    let mut out = [9.0f32; 4];
    interleave(&[], &[[0.3, 0.3], [0.4, 0.4]], 1.0, 1.0, 2, &mut out);
    assert_eq!(out, [0.0; 4]);
}

#[test]
fn speaker_gain_defaults_to_unity_and_clamps() {
    let close = |a: f32, b: f32| (a - b).abs() < 1e-4;
    assert!(close(speaker_gain_from_text(None), 1.0));
    assert!(close(speaker_gain_from_text(Some("junk")), 1.0));
    assert!(close(speaker_gain_from_text(Some(" -6 ")), 10f32.powf(-6.0 / 20.0)));
    assert!(close(speaker_gain_from_text(Some("90")), 10f32.powf(24.0 / 20.0)));
}

#[repr(C, align(16))]
struct FakeGroup([u8; GROUP_SIZE]);

fn mono_from(channels: usize) -> Vec<[f32; 2]> {
    let buffers: Vec<Vec<f32>> = (0..channels)
        .map(|c| {
            (0..FRAME)
                .map(|i| {
                    let base = if c == 2 { 0.9 } else { 0.01 * (c as f32 + 1.0) };
                    base - i as f32 * 1e-4
                })
                .collect()
        })
        .collect();
    let mut group = Box::new(FakeGroup([0; GROUP_SIZE]));
    for (c, buffer) in buffers.iter().enumerate() {
        let at = GROUP_BUFFERS + c * 8;
        group.0[at..at + 8].copy_from_slice(&(buffer.as_ptr() as u64).to_le_bytes());
    }
    group.0[GROUP_CHANNELS..GROUP_CHANNELS + 4]
        .copy_from_slice(&(channels as u32).to_le_bytes());
    let mut ring = Ring::new(RING);
    unsafe { take_mono(group.0.as_ptr() as usize, &mut ring) };
    let mut out = vec![[0f32; 2]; RING];
    let got = ring.pop_into(&mut out);
    out.truncate(got);
    out
}

#[test]
fn pad_take_sends_channel_zero_to_both_sides_whatever_the_width() {
    for channels in [2, 6, 8] {
        let frames = mono_from(channels);
        assert_eq!(frames.len(), FRAME, "{channels} channels");
        for (i, frame) in frames.iter().enumerate() {
            let first = 0.01 - i as f32 * 1e-4;
            assert_eq!(*frame, [first, first], "{channels} channels, frame {i}");
        }
    }
}

#[test]
fn pad_take_skips_an_empty_group() {
    assert!(mono_from(0).is_empty());
    let mut group = Box::new(FakeGroup([0; GROUP_SIZE]));
    group.0[GROUP_CHANNELS..GROUP_CHANNELS + 4].copy_from_slice(&2u32.to_le_bytes());
    let mut ring = Ring::new(RING);
    unsafe { take_mono(group.0.as_ptr() as usize, &mut ring) };
    assert_eq!(ring.len, 0);
}

const ROUTE_AT: usize = 0x7ff6_1234_5670;
const SEND_AT: usize = 0x1_44de_7800;
const CASE_AT: usize = 0x1_44de_6fbc;

#[test]
fn selector_six_is_the_exact_send_sequence() {
    let c = selector_six(ROUTE_AT, SEND_AT, CASE_AT);
    let expected: Vec<u8> = [
        &[0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51][..],
        &[0x48, 0x83, 0xec, 0x48],
        &[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x20],
        &[0xc5, 0xf8, 0x11, 0x4c, 0x24, 0x30],
        &[0x48, 0xb8],
        &(ROUTE_AT as u64).to_le_bytes(),
        &[0x8b, 0x08],
        &[0xc5, 0xca, 0x58, 0xce],
        &[0x49, 0x89, 0xf8],
        &[0x45, 0x31, 0xc9],
        &[0x48, 0xb8],
        &(SEND_AT as u64).to_le_bytes(),
        &[0xff, 0xd0],
        &[0xc5, 0xf8, 0x10, 0x44, 0x24, 0x20],
        &[0xc5, 0xf8, 0x10, 0x4c, 0x24, 0x30],
        &[0x48, 0x83, 0xc4, 0x48],
        &[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58],
        &[0xff, 0x25, 0, 0, 0, 0],
        &(CASE_AT as u64).to_le_bytes(),
    ]
    .concat();
    assert_eq!(c.len(), SELECTOR_SIX_LEN);
    assert_eq!(c[..], expected[..]);
}

#[test]
fn selector_six_keeps_the_stack_and_registers_whole() {
    let c = selector_six(ROUTE_AT, SEND_AT, CASE_AT);
    let pushes = [&c[0..1], &c[1..2], &c[2..3], &c[3..5], &c[5..7]];
    let pops = [&c[73..75], &c[75..77], &c[77..78], &c[78..79], &c[79..80]];
    let reg = |code: &[u8], op: u8| match code {
        [r] => (false, r - op),
        [0x41, r] => (true, r - op),
        other => panic!("not a push or pop: {other:02x?}"),
    };
    let pushed: Vec<_> = pushes.iter().map(|code| reg(code, 0x50)).collect();
    let mut popped: Vec<_> = pops.iter().map(|code| reg(code, 0x58)).collect();
    popped.reverse();
    assert_eq!(pushed, popped);
    assert_eq!(
        pushed,
        [(false, 0), (false, 1), (false, 2), (true, 0), (true, 1)]
    );
    let frame = usize::from(c[10]);
    assert_eq!(c[7..10], [0x48, 0x83, 0xec]);
    assert_eq!(c[69..72], [0x48, 0x83, 0xc4]);
    assert_eq!(usize::from(c[72]), frame);
    assert_eq!((pushed.len() * 8 + frame) % 16, 0);
    for (save, load) in [(11, 57), (17, 63)] {
        assert_eq!(c[save + 2], 0x11);
        assert_eq!(c[load + 2], 0x10);
        assert_eq!(c[save + 3..save + 6], c[load + 3..load + 6]);
        let disp = usize::from(c[save + 5]);
        assert!(disp >= 0x20, "a save inside the callee's shadow space");
        assert!(disp + 16 <= frame, "a save outside the frame");
    }
    assert!(c[22].abs_diff(c[16]) >= 16);
    assert_eq!(i32::from_le_bytes(c[82..86].try_into().unwrap()), 0);
}

#[test]
fn route_six_branch_reaches_only_within_rel32() {
    let at = 0x1_44de_6bc0usize;
    assert_eq!(
        branch_to(at, 0x1_44de_6fbc),
        Some([0x0f, 0x84, 0xf6, 0x03, 0x00, 0x00])
    );
    assert_eq!(&ROUTE6_BRANCH_BYTES, &branch_to(0x4de_6bc0, ROUTE6_CASE).unwrap());
    let below = at - 0x4000_0000;
    let je = branch_to(at, below).unwrap();
    assert_eq!(je[..2], [0x0f, 0x84]);
    let rel = i32::from_le_bytes(je[2..].try_into().unwrap());
    assert_eq!(at as i64 + 6 + i64::from(rel), below as i64);
    assert!(branch_to(at, at + 6 + i32::MAX as usize + 1).is_none());
    assert!(branch_to(at, at + 6 - i32::MAX as usize - 2).is_none());
}

#[test]
fn radio_stub_is_laid_out_as_written() {
    let (at, flag, back) = (0x1_0000_0060usize, 0x1_0000_0048usize, 0x1_40b9_a3c6usize);
    let c = radio_stub(at, flag, back).unwrap();
    assert_eq!(c[..9], RADIO_GROUP_STORE_BYTES);
    let disp = i32::from_le_bytes(c[11..15].try_into().unwrap()) as i64;
    assert_eq!(at as i64 + 19 + disp, flag as i64);
    assert_eq!((c[19], 21 + c[20] as usize), (0x74, 30));
    assert_eq!(c[21..30], RADIO_ROUTE_STORE);
    assert_eq!(c[30..36], [0xff, 0x25, 0, 0, 0, 0]);
    assert_eq!(
        u64::from_le_bytes(c[36..44].try_into().unwrap()),
        back as u64
    );
    assert_eq!(RADIO_GROUP_STORE_NEXT, RADIO_GROUP_STORE + RADIO_GROUP_STORE_BYTES.len());
    assert!(radio_stub(0x1_0000_0000, 0x4_0000_0000, back).is_none());
}

#[test]
fn each_emitter_restarts_once_per_change() {
    let mut seen = Vec::new();
    assert!(!radio_needs_restart(&mut seen, 0x10, 0));
    assert!(radio_needs_restart(&mut seen, 0x10, 1));
    assert!(!radio_needs_restart(&mut seen, 0x10, 1));
    assert!(radio_needs_restart(&mut seen, 0x20, 1));
    assert!(radio_needs_restart(&mut seen, 0x10, 2));
    assert!(!radio_needs_restart(&mut seen, 0x10, 2));
    for e in 0..100 {
        radio_needs_restart(&mut seen, 0x1000 + e, 2);
    }
    assert_eq!(seen.len(), RADIO_SEEN_MAX);
}

#[test]
fn route_rewrite_and_jump_table_are_the_build_s() {
    assert_eq!(ROUTE_REWRITE_BYTES[0], 0xbf);
    assert_eq!(u32::from_le_bytes(ROUTE_REWRITE_BYTES[1..5].try_into().unwrap()), 2);
    let rel = i32::from_le_bytes(ROUTE_REWRITE_BYTES[6..].try_into().unwrap());
    assert_eq!(ROUTE_REWRITE as i64 + 10 + i64::from(rel), ROUTE_REWRITE_NEXT as i64);
    let rel = i32::from_le_bytes(PAD_HAPTICS_TAIL_BYTES[1..].try_into().unwrap());
    assert_eq!(PAD_HAPTICS_TAIL as i64 + 5 + i64::from(rel), REGISTER_GROUP as i64);
    assert_eq!((ROUTE_SPEAKER, ROUTE_HAPTICS), (6, 7));
}

static FAKE_CREATED: AtomicU32 = AtomicU32::new(0);
static FAKE_REGISTERED: AtomicUsize = AtomicUsize::new(0);
static FAKE_GROUPS: AtomicUsize = AtomicUsize::new(0);

const FAKE_PAD_ID: u32 = 23;

unsafe extern "system" fn fake_create(
    _manager: usize,
    name: *const u8,
    channels: u32,
    _a: u8,
    _b: u8,
    _c: i32,
) -> usize {
    let name = unsafe { std::ffi::CStr::from_ptr(name.cast()) };
    assert_eq!(name, c"Pad");
    assert_eq!(channels, 2);
    FAKE_CREATED.fetch_add(1, Ordering::SeqCst);
    FAKE_GROUPS.load(Ordering::SeqCst) + FAKE_PAD_ID as usize * GROUP_SIZE
}

unsafe extern "system" fn fake_register(_manager: usize, group: usize) -> usize {
    FAKE_REGISTERED.store(group, Ordering::SeqCst);
    0
}

fn fake_manager(count: u32, capacity: u32, groups: usize) -> Vec<u64> {
    let mut manager = vec![0u64; REGISTERED_COUNT / 8 + 1];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(manager.as_mut_ptr().cast::<u8>(), manager.len() * 8)
    };
    bytes[GROUP_CAPACITY..GROUP_CAPACITY + 4].copy_from_slice(&capacity.to_le_bytes());
    bytes[GROUP_COUNT..GROUP_COUNT + 4].copy_from_slice(&count.to_le_bytes());
    bytes[GROUPS..GROUPS + 8].copy_from_slice(&(groups as u64).to_le_bytes());
    manager
}

#[test]
fn pad_route_starts_unset_and_follows_the_pad_group() {
    const CHILD: &str = "LARP_TEST_PAD_ROUTE";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), u32::MAX);
    assert_eq!(PAD_CHANNELS, 2);
    let route_slot = AtomicU32::new(2);
    let radio_slot = AtomicU32::new(0);
    ROUTE_SLOT.store(std::ptr::from_ref(&route_slot) as usize, Ordering::SeqCst);
    RADIO_SLOT.store(std::ptr::from_ref(&radio_slot) as usize, Ordering::SeqCst);
    ACTIVE.store(true, Ordering::SeqCst);
    SPEAKER.store(true, Ordering::SeqCst);
    RADIO.store(true, Ordering::SeqCst);
    set_playing(true);
    assert_eq!(speaker_route(0, 6, 0), 0);
    assert_eq!(route_slot.load(Ordering::SeqCst), 2);
    assert_eq!(radio_slot.load(Ordering::SeqCst), 0);

    let groups = vec![0u8; (FAKE_PAD_ID as usize + 1) * GROUP_SIZE];
    let groups = groups.as_ptr() as usize;
    FAKE_GROUPS.store(groups, Ordering::SeqCst);
    let full = fake_manager(4, 4, groups);
    unsafe { make_pad_group(full.as_ptr() as usize, fake_create, fake_register) };
    assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 0);
    assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), u32::MAX);

    let manager = fake_manager(4, 64, groups);
    unsafe { make_pad_group(manager.as_ptr() as usize, fake_create, fake_register) };
    let group = groups + FAKE_PAD_ID as usize * GROUP_SIZE;
    assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 1);
    assert_eq!(FAKE_REGISTERED.load(Ordering::SeqCst), group);
    assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), FAKE_PAD_ID);
    assert_eq!(PAD_GROUP.load(Ordering::SeqCst), group);
    assert_eq!(speaker_route(0, 6, 0), FAKE_PAD_ID as i32);
    assert_eq!(route_slot.load(Ordering::SeqCst), 6);
    assert_eq!(radio_slot.load(Ordering::SeqCst), 1);

    unsafe { make_pad_group(manager.as_ptr() as usize, fake_create, fake_register) };
    assert_eq!(FAKE_CREATED.load(Ordering::SeqCst), 1);

    let generation = RADIO_GEN.load(Ordering::SeqCst);
    set_playing(false);
    assert_eq!(speaker_route(0, 6, 0), 0);
    assert_eq!(route_slot.load(Ordering::SeqCst), 2);
    assert_eq!(radio_slot.load(Ordering::SeqCst), 0);
    assert_ne!(RADIO_GEN.load(Ordering::SeqCst), generation);
    assert_eq!(PAD_ROUTE.load(Ordering::SeqCst), FAKE_PAD_ID);

    // BT speaker live enables route 6 and police radio independently of USB PLAYING.
    assert!(!speaker_live_for(false));
    assert!(!speaker_live_for(true));
    set_bt_speaker_live(true);
    assert!(!speaker_live_for(false));
    assert!(speaker_live_for(true));
    assert!(speaker_live());
    assert_eq!(route_six(), 6);
    assert!(radio_on());
    assert_eq!(route_slot.load(Ordering::SeqCst), 6);
    assert_eq!(radio_slot.load(Ordering::SeqCst), 1);
    set_bt_speaker_live(false);
    assert!(!speaker_live_for(true));
    assert!(!speaker_live());
    assert_eq!(route_six(), 2);
    assert!(!radio_on());
    assert_eq!(route_slot.load(Ordering::SeqCst), 2);
    assert_eq!(radio_slot.load(Ordering::SeqCst), 0);

    set_playing(true);
    SPEAKER.store(false, Ordering::SeqCst);
    assert_eq!(speaker_route(0, 6, 0), 0);
    assert_eq!(route_six(), 2);
    SPEAKER.store(true, Ordering::SeqCst);
    RADIO.store(false, Ordering::SeqCst);
    assert_eq!(route_six(), 6);
    assert!(!radio_on());
    RADIO.store(true, Ordering::SeqCst);
    ACTIVE.store(false, Ordering::SeqCst);
    assert_eq!(speaker_route(0, 6, 0), 0);
    assert_eq!(route_six(), 2);
    ROUTE_SLOT.store(0, Ordering::SeqCst);
    RADIO_SLOT.store(0, Ordering::SeqCst);
}

mod selector_six_runs;

#[test]
fn speaker_off_skips_pad_speaker_hook_and_mutes_radio_and_supports_plus_12db() {
    assert!(!should_hook_pad_speaker(false));
    assert!(should_hook_pad_speaker(true));
    // +12 dB speaker gain (#141): 10^(12/20) ~= 3.98107
    let gain_12 = speaker_gain_from_text(Some("12"));
    assert!((gain_12 - 10f32.powf(12.0 / 20.0)).abs() < 1e-4, "got {gain_12}");
    let gain_plus12 = speaker_gain_from_text(Some("+12.0"));
    assert!((gain_plus12 - gain_12).abs() < 1e-4);
    // When SPEAKER is off, interleave writes silence to channels 1 & 2 even if buffer has samples.
    let mut out = [99.0f32; 8];
    interleave(&[[0.25, -0.25], [0.5, -0.5]], &[[0.8, 0.8], [-0.8, -0.8]], 1.0, 0.0, 4, &mut out);
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[4], 0.0);
    assert_eq!(out[5], 0.0);
    assert_eq!(out[2], 0.25);
    assert_eq!(out[3], -0.25);
}

#[test]
fn speaker_resampler_preserves_pitch_and_boundary_continuity() {
    const FREQ: f32 = 440.0;
    let mut resampler = SpeakerResampler::default();
    let mut input = [0.0f32; BT_BLOCK];
    let mut output = [0.0f32; BT_SPEAKER_FRAMES];
    let mut all = Vec::with_capacity(10 * BT_SPEAKER_FRAMES);
    let mut sample_idx = 0usize;
    for _ in 0..10 {
        for s in &mut input {
            *s = 0.5 * (std::f32::consts::TAU * FREQ * sample_idx as f32 / RATE as f32).sin();
            sample_idx += 1;
        }
        resampler.process(&input, &mut output);
        all.extend_from_slice(&output);
    }
    // Skip first block while Catmull-Rom history warms up from zero.
    let mut max_err = 0.0f32;
    for (n, &got) in all.iter().enumerate().skip(BT_SPEAKER_FRAMES) {
        let src_pos = n as f32 * (16.0 / 15.0) - 1.0;
        let expected = 0.5 * (std::f32::consts::TAU * FREQ * src_pos / RATE as f32).sin();
        max_err = max_err.max((got - expected).abs());
    }
    assert!(max_err < 0.002, "max_err={max_err}");
}

#[test]
fn audio_transport_selection_prevents_usb_bt_split_brain() {
    use super::player::{AudioTransport, select_audio_transport};
    // BT pad active + USB charging cable exposing a 4-ch endpoint -> stay on BT.
    assert_eq!(select_audio_transport(Some(true), true, true), AudioTransport::Bluetooth);
    assert_eq!(select_audio_transport(Some(true), true, false), AudioTransport::None);
    // Wired USB pad active -> use USB (never steal another BT pad while wired).
    assert_eq!(select_audio_transport(Some(false), true, true), AudioTransport::Usb);
    assert_eq!(select_audio_transport(Some(false), false, true), AudioTransport::None);
    // SDL/no native HID DualSense -> prefer USB endpoint, else BT.
    assert_eq!(select_audio_transport(None, true, true), AudioTransport::Usb);
    assert_eq!(select_audio_transport(None, false, true), AudioTransport::Bluetooth);
    assert_eq!(select_audio_transport(None, false, false), AudioTransport::None);
}
