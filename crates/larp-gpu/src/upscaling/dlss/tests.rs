#[test]
fn the_jitter_is_negated_only_when_asked() {
    assert_eq!(super::signed_jitter([0.25, -0.5], false), [0.25, -0.5]);
    assert_eq!(super::signed_jitter([0.25, -0.5], true), [-0.25, 0.5]);
}

#[test]
fn upscalers_that_are_gone_are_the_default() {
    use super::{ASKED_UPSCALER, DEFAULT, Relaxed, ask_upscaler};
    // Private to a process: the choice is one for all tests.
    const CHILD: &str = "LARP_TEST_UPSCALERS_GONE";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1")
            .output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed;"), "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        return;
    }
    for (asked, kept) in [(Some(OWN), OWN), (Some(DLSS), DLSS), (Some(2), DEFAULT), (Some(3), DEFAULT), (None, DEFAULT)] {
        ask_upscaler(asked);
        assert_eq!(ASKED_UPSCALER.load(Relaxed), kept, "{asked:?}");
    }
}

#[test]
fn texture_states_take_reads_together_and_writes_alone() {
    use super::texture_legacy_state;
    for (state, legacy) in [
        (1, 0), (2, 0x8), (4, 0x40), (8, 0x80), (16, 0x800), (32, 0x400), (256, 0x4), (512, 0x10),
        (4 | 8, 0xC0), (4 | 16, 0x840), (4 | 8 | 16, 0x8C0),
    ] {
        assert_eq!(texture_legacy_state(state), Some(legacy), "{state:#x}");
    }
    for state in [0, 2 | 4, 1 | 4, 64, 128, 1024] {
        assert_eq!(texture_legacy_state(state), None, "{state:#x}");
    }
}

use super::{
    Console, DLSS, Duration, Instant, Mutex, OWN, QUALITY, SrBackoff,
    feature_request, scaled_size, native_allowed, perf_quality,
    resolved_scale, sanitize_pre_exposure,
};

#[test]
fn frame_history_forwards_the_evaluated_reset_across_gaps_and_switches() {
    use super::{AtomicU64, evaluate_with_history};
    let sr = AtomicU64::new(0);
    let rr = AtomicU64::new(0);
    // The caller supplies the title reset or a change of mode. A gap
    // in this feature's dispatch numbers can also force a reset.
    for (feature, dispatch, requested, expected) in [
        (&sr, 1, false, false),
        (&sr, 2, false, false),
        (&sr, 4, false, true),
        (&sr, 5, false, false),
        (&sr, 6, true, true),
        (&rr, 7, true, true),
        (&rr, 8, false, false),
        (&sr, 9, true, true),
        (&sr, 10, false, false),
    ] {
        let published = evaluate_with_history(feature, dispatch, requested, |reset| {
            assert_eq!(reset, expected, "NGX dispatch {dispatch}");
            1
        });
        assert_eq!(published, Ok(expected), "generation dispatch {dispatch}");
    }
}

#[test]
fn frame_history_only_publishes_the_successful_fallback() {
    use super::{AtomicU64, evaluate_with_history};
    const FAILED: u32 = 0xBAD0_0001;
    // A failed switch away from continuous SR must not reset SR.
    // Conversely, falling back from continuous RR must reset SR.
    for was_rr in [false, true] {
        let rr = AtomicU64::new(if was_rr { 5 } else { 4 });
        let sr = AtomicU64::new(if was_rr { 4 } else { 5 });
        let attempt = evaluate_with_history(&rr, 6, !was_rr, |reset| {
            assert_eq!(reset, !was_rr);
            FAILED
        });
        assert_eq!(attempt, Err(FAILED));
        assert_eq!(evaluate_with_history(&sr, 6, was_rr, |_| 1), Ok(was_rr));
        assert_eq!(evaluate_with_history(&sr, 7, false, |_| 1), Ok(false));
    }
    let sr = AtomicU64::new(5);
    assert_eq!(evaluate_with_history(&sr, 6, false, |_| FAILED), Err(FAILED));
    assert_eq!(evaluate_with_history(&sr, 7, false, |_| 1), Ok(true));
}

#[test]
fn reactive_mask_missing_or_invalid_does_not_bind_or_transition() {
    // None covers an opt-out, null resource or absent host copy. The
    // unsupported state must not accidentally turn into COMMON.
    for state in [None, Some(0), Some(1 << 7), Some(1 << 6), Some(0x8000_0004), Some(2 | 4)] {
        let (input, restore) = super::reactive_input::<u32, _>(
            state,
            false,
            |_, _| panic!("unexpected barrier"),
            || panic!("unexpected input"),
        );
        assert_eq!(input, None);
        assert!(restore.is_none());
    }
}

#[test]
fn reactive_mask_alias_keeps_the_copy_destination_in_common() {
    let (input, restore) = super::reactive_input(
        Some(super::STATE_UNORDERED_ACCESS),
        true,
        |_, _| panic!("producer state does not apply to the alias"),
        || Some(7),
    );
    assert_eq!(input, Some(7));
    assert!(restore.is_none());
}

#[test]
fn reactive_mask_compute_read_needs_no_transition() {
    for state in [4, 4 | 8, 4 | 16] {
        let (input, restore) = super::reactive_input(
            Some(state),
            false,
            |_, _| panic!("unexpected barrier"),
            || Some(7),
        );
        assert_eq!(input, Some(7));
        assert!(restore.is_none());
    }
}

#[test]
fn reactive_mask_scopes_both_evaluations_and_restores_on_early_exit() {
    use std::cell::RefCell;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Step { Barrier(u32, u32), Lookup, Rr, Sr }
    use Step::*;
    for (state, before) in [(1, 0), (2, 8), (8, 0x80), (16, 0x800), (32, 0x400), (256, 4), (512, 0x10)] {
        for (found, rr_ok, sr_ready) in [(false, false, false), (true, true, false), (true, false, false), (true, false, true)] {
            let trace = RefCell::new(Vec::new());
            let execute = || {
                let (input, restore) = super::reactive_input(
                    Some(state),
                    false,
                    |from, to| trace.borrow_mut().push(Barrier(from, to)),
                    || {
                        trace.borrow_mut().push(Lookup);
                        found.then_some(7)
                    },
                );
                if !found {
                    assert_eq!(input, None);
                    assert!(restore.is_none());
                    return;
                }
                assert_eq!(input, Some(7));
                trace.borrow_mut().push(Rr);
                if !rr_ok {
                    if !sr_ready {
                        return; // failure to create the fallback feature
                    }
                    trace.borrow_mut().push(Sr);
                }
                drop(restore);
            };
            execute();
            let mut expected = vec![Barrier(before, 0x40), Lookup];
            if found { expected.push(Rr); }
            if sr_ready { expected.push(Sr); }
            expected.push(Barrier(0x40, before));
            assert_eq!(trace.into_inner(), expected);
        }
    }
}

#[test]
fn auto_follows_the_profile_and_explicit_scales_survive_switches() {
    use super::{ASKED_SCALE, DEFAULT, Relaxed, TAKEN, ask_scale, render_size, request_for, upscaler_of};
    // Keep the process-wide console, live selection and mip bias private.
    const CHILD: &str = "LARP_TEST_UPSCALER_PROFILES";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CHILD, "1")
            .output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed;"), "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        return;
    }
    assert_eq!(ASKED_SCALE.load(Relaxed), DEFAULT);
    for console in [Console::SeriesX, Console::SeriesS, Console::SeriesX] {
        crate::console::set(console);
        let series_s = console == Console::SeriesS;
        // Supply DLSS as ready without loading its runtime.
        let take = || {
            let selection = request_for(console, DLSS, ASKED_SCALE.load(Relaxed), Some((1920, 1080)));
            assert_eq!(upscaler_of(selection), DLSS);
            TAKEN.store(selection, Relaxed);
            f32::from_bits(selection as u32)
        };
        assert_eq!(take(), QUALITY);
        let (w, h, expected) = if series_s {
            (1920, 1080, (1280, 720))
        } else {
            (3840, 2160, (2560, 1440))
        };
        assert_eq!(render_size(w, h), expected);
        for explicit in [0.77, 2.0 / 3.0, 0.58, 1.0 / 3.0, 0.5] {
            ask_scale(Some(explicit));
            assert_eq!(take(), explicit as f32);
        }
        assert_eq!(render_size(1920, 1080), (960, 544));
        assert_eq!(render_size(3440, 1440), (1728, 720));
        ask_scale(Some(1.0));
        assert_eq!(take(), 1.0);
        ask_scale(None);
        assert_eq!(take(), QUALITY);
        assert_eq!(render_size(w, h), expected);
    }
}

#[test]
fn both_profiles_default_to_quality_not_performance() {
    for console in [Console::SeriesS, Console::SeriesX] {
        assert_eq!(super::default_scale(console), QUALITY);
        let selection = super::request_for(console, DLSS, super::DEFAULT, Some((1920, 1080)));
        assert_eq!(f32::from_bits(selection as u32), QUALITY, "{console:?}");
    }
}

#[test]
fn taau_ignores_host_modes_even_across_profile_changes() {
    let own = super::request_for(Console::SeriesX, OWN, super::DEFAULT, None);
    assert_eq!(super::upscaler_of(own), OWN);
    assert_eq!(super::dlss_mip_scale(own, None), None);
    for console in [Console::SeriesS, Console::SeriesX] {
        for bits in [super::DEFAULT, QUALITY.to_bits(), 0.5_f32.to_bits(), 1.0_f32.to_bits()] {
            assert_eq!(super::request_for(console, OWN, bits, Some((1920, 1080))), own);
        }
    }
}

#[test]
fn aligned_dlss_sizes_and_ngx_modes_do_not_depend_on_capacity() {
    for (scale, expected, mode) in [
        (1.0, (1920, 1080), 5), (0.77, (1472, 832), 2), (QUALITY, (1280, 720), 2),
        (0.58, (1120, 624), 1), (0.5, (960, 544), 0), (1.0 / 3.0, (640, 368), 3),
    ] {
        let (w, h) = scaled_size(1920, 1080, scale, DLSS);
        assert_eq!((w, h), expected);
        for console in [Console::SeriesS, Console::SeriesX] {
            let request = feature_request(console, Some((1920, 1080)), [1920, 1088], [w as u32, h as u32], [1920, 1080], true);
            assert_eq!(request.quality, mode);
            assert_eq!(request.render, [1920, 1080]);
        }
    }
}

#[test]
fn scaled_reflection_buffers_have_no_partial_tiles() {
    assert_eq!(scaled_size(3440, 1440, 0.58, DLSS), (2000, 832));
    assert_eq!(scaled_size(2560, 1440, 0.58, DLSS), (1488, 832));
    assert_eq!(scaled_size(3440, 1440, 0.6003, DLSS), (2064, 864));
    for (width, height) in [(1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
        for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
            let (w, h) = scaled_size(width, height, scale, DLSS);
            assert_eq!((w % 16, h % 16), (0, 0));
            assert!(w <= width && h <= height);
        }
        assert_eq!(scaled_size(width, height, 1.0, DLSS), (width, height));
    }
}

#[test]
fn overlay_reads_one_complete_dispatch() {
    let sizes = [1707, 960, 2560, 1440];
    assert_eq!(super::unpack_sizes(super::pack_sizes(sizes)), sizes);
    assert_eq!(super::pack_sizes([1920, 0, 1920, 1080]), 0);
    assert_eq!(super::pack_sizes([65536, 720, 1920, 1080]), 0);
}

#[test]
fn series_s_native_requires_checked_pools_dlss_and_an_exact_supported_output() {
    let s = Console::SeriesS;
    for (w, h) in [(1280, 720), (1280, 800), (1664, 936), (1680, 1050), (1920, 1080), (1920, 1200), (2560, 1440)] {
        assert_eq!(resolved_scale(1.0, s, DLSS, Some((w, h))), 1.0);
        assert_eq!(scaled_size(w as i32, h as i32, 1.0, DLSS), (w as i32, h as i32));
    }
    for output in [None, Some((0, 0)), Some((2560, 1600)), Some((3840, 2160))] {
        assert!(!native_allowed(s, DLSS, output));
        assert_eq!(resolved_scale(1.0, s, DLSS, output), QUALITY);
    }
    let ok = Some((1280, 720));
    assert_eq!(resolved_scale(1.0, s, OWN, ok), QUALITY);
    for scale in [0.98, 0.99] {
        assert_eq!(resolved_scale(scale, s, DLSS, ok), QUALITY);
    }
    for scale in [0.77, QUALITY, 0.58, 0.5, 1.0 / 3.0] {
        assert_eq!(resolved_scale(scale, s, DLSS, None), scale);
    }
    assert_eq!(resolved_scale(1.0, Console::SeriesX, DLSS, None), 1.0);
}

#[test]
fn series_s_ngx_does_not_infer_dlaa_from_capacity_or_width_alone() {
    let output = [1280, 720];
    for render in [[1280, 704], [1264, 720], [848, 480]] {
        let request = feature_request(Console::SeriesS, Some((1280, 720)), output, render, output, false);
        assert_eq!(request.quality, 2);
    }
    for budget in [None, Some((1280, 800))] {
        let request = feature_request(Console::SeriesS, budget, output, output, output, false);
        assert_eq!(request.quality, 2);
    }
}

#[test]
fn early_mip_scale_tracks_only_dlss_then_uses_the_aligned_width() {
    let selected = |backend: u32| (u64::from(backend) << super::UPSCALER_SHIFT) | u64::from(QUALITY.to_bits());
    assert_eq!(super::dlss_mip_scale(selected(DLSS), None), Some(QUALITY));
    let measured = 848.0 / 1280.0;
    assert_eq!(super::dlss_mip_scale(selected(DLSS), Some(measured)), Some(measured));
    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(super::dlss_mip_scale(selected(DLSS), Some(invalid)), None);
    }
    assert_eq!(super::dlss_mip_scale(selected(OWN), None), None);
    assert_eq!(super::dlss_mip_scale(selected(OWN), Some(measured)), None);
}

#[test]
fn late_rr_creation_only_prepares_a_vacant_non_refused_sr_request() {
    let output = [1920, 1080];
    let sr = feature_request(Console::SeriesX, None, output, [1280, 720], output, true);
    for packed in [true, false] {
        let rr = super::FeatureRequest { packed: Some(packed), ..sr };
        assert!(super::standby_request(rr, false, None) == Some(sr));
        assert!(super::standby_request(rr, true, None).is_none());
        assert!(super::standby_request(rr, false, Some(sr)).is_none());
        let other = super::FeatureRequest { quality: 0, ..sr };
        let refused = Some(other);
        assert!(super::standby_request(rr, false, refused) == Some(sr));
        let mut slot = super::FeatureSlot { refused, ..Default::default() };
        slot.install_standby(&None);
        assert!(slot.feature.is_none() && slot.refused == refused);
        slot.install_standby(&Some(std::sync::Arc::new(sr)));
        assert!(slot.feature.as_deref() == Some(&sr));
        assert!(super::standby_request(other, false, slot.refused).is_none());
    }
}

#[test]
fn a_feature_made_ahead_is_the_one_the_dispatch_asks_for() {
    use super::{FFX_AUTO_EXPOSURE, FeatureRequest, feature_matches, request_ahead};
    let made = |r: FeatureRequest| {
        let mut feature = dummy_feature(r.render, r.output);
        (feature.quality, feature.auto_exposure, feature.packed) = (r.quality, r.auto_exposure, r.packed);
        feature
    };
    let output = [3840, 2160];
    for (console, native) in [(Console::SeriesX, None), (Console::SeriesS, None), (Console::SeriesS, Some((3840, 2160)))] {
        for render in [[3840, 2160], [2960, 1664], [2560, 1440], [2240, 1264], [1920, 1080], [1280, 720]] {
            for flags in [0, FFX_AUTO_EXPOSURE] {
                let ahead = request_ahead(console, native, flags, render, output);
                let asked = |auto_exposure| feature_request(console, native, render, render, output, auto_exposure);
                let first = asked(flags != 0);
                assert!(ahead == first, "{render:?}");
                for packed in [None, Some(false), Some(true)] {
                    let (ahead, first) = (FeatureRequest { packed, ..ahead }, FeatureRequest { packed, ..first });
                    assert!(feature_matches(&made(ahead), render, first));
                }
                // No flag and no exposure texture: made again at the dispatch.
                assert_eq!(feature_matches(&made(ahead), render, asked(true)), flags != 0);
            }
        }
    }
    // The title renders smaller than it said, of another mode.
    let ahead = request_ahead(Console::SeriesX, None, FFX_AUTO_EXPOSURE, [2560, 1440], output);
    let smaller = feature_request(Console::SeriesX, None, [2560, 1440], [1920, 1080], output, true);
    assert!(!feature_matches(&made(ahead), [1920, 1080], smaller));
}

#[test]
fn a_context_that_goes_leaves_a_feature_being_made_ahead_to_its_maker() {
    use std::sync::Arc;
    let slot = Mutex::new(super::FeatureSlot::<u32>::default());
    assert!(super::take_feature(&slot).is_none());
    {
        let mut making = slot.lock().unwrap();
        making.feature = Some(Arc::new(7));
        assert!(super::take_feature(&slot).is_none());
    }
    assert_eq!(super::take_feature(&slot).as_deref(), Some(&7));
    assert!(slot.lock().unwrap().feature.is_none());
}

#[test]
fn a_feature_is_made_ahead_only_with_room_on_the_card() {
    use super::{AHEAD_ROOM, room_ahead};
    let figures = |budget, used| Some(crate::cardmem::Figures { budget, system: budget, used });
    let budget = 14 << 30;
    assert!(room_ahead(figures(budget, budget - AHEAD_ROOM)));
    assert!(!room_ahead(figures(budget, budget - AHEAD_ROOM + 1)));
    assert!(!room_ahead(figures(budget, budget + 1)));
    assert!(!room_ahead(figures(0, 0)) && !room_ahead(None));
}

fn dummy_feature(render: [u32; 2], output: [u32; 2]) -> super::Feature {
    super::Feature {
        handle: 0,
        params: 0,
        render,
        output,
        quality: 2,
        auto_exposure: false,
        packed: None,
        last_evaluated: super::AtomicU64::new(0),
        idle_release: super::AtomicBool::new(false),
    }
}

const TEST_ASKED: super::FeatureRequest = super::FeatureRequest {
    render: [2560, 1440],
    output: [3840, 2160],
    quality: 2,
    auto_exposure: false,
    packed: None,
};

const TEST_RESIZED: super::FeatureRequest = super::FeatureRequest {
    render: [1920, 1080],
    ..TEST_ASKED
};

struct TestCtx<'a> {
    slot: Mutex<super::FeatureSlot>,
    backoff: &'a Mutex<SrBackoff>,
    dispatches: std::cell::Cell<u64>,
}

impl<'a> TestCtx<'a> {
    fn empty(backoff: &'a Mutex<SrBackoff>) -> Self {
        Self { slot: Mutex::new(super::FeatureSlot::default()), backoff, dispatches: std::cell::Cell::new(0) }
    }

    fn resident(backoff: &'a Mutex<SrBackoff>) -> Self {
        Self {
            slot: Mutex::new(super::FeatureSlot {
                feature: Some(std::sync::Arc::new(dummy_feature(TEST_ASKED.render, TEST_ASKED.output))),
                ..Default::default()
            }),
            backoff,
            dispatches: std::cell::Cell::new(0),
        }
    }

    fn next(&self) -> u64 {
        self.dispatches.set(self.dispatches.get() + 1);
        self.dispatches.get()
    }

    fn rr(&self, enabled: bool) -> Option<(std::sync::Arc<super::Feature>, u32)> {
        self.rr_in(enabled, super::SrRoom::Release)
    }

    fn rr_in(&self, enabled: bool, room: super::SrRoom) -> Option<(std::sync::Arc<super::Feature>, u32)> {
        super::detach_idle_sr(&self.slot, self.backoff, enabled, room, self.next())
    }

    fn rr_frames(&self, enabled: bool, frames: u32) -> u32 {
        self.rr_frames_in(super::SrRoom::Release, enabled, frames)
    }

    fn rr_frames_in(&self, room: super::SrRoom, enabled: bool, frames: u32) -> u32 {
        (0..frames).map(|_| u32::from(self.rr_in(enabled, room).is_some())).sum()
    }

    fn until_release(&self, limit: u32) -> Option<u32> {
        (1..=limit).find(|_| self.rr(true).is_some())
    }

    fn sr_at(&self, dispatch: u64, now: Instant, asked: super::FeatureRequest, made: bool) -> Option<super::SrRecreate> {
        let mut slot = self.slot.lock().unwrap();
        super::sr_dispatched(&mut slot, dispatch);
        if slot.feature.is_some() || slot.waits(asked, now) {
            return None;
        }
        let made = made.then(|| std::sync::Arc::new(dummy_feature(asked.render, asked.output)));
        super::install(&mut slot, false, asked, made, self.backoff, || now).1
    }

    fn sr(&self, now: Instant, asked: super::FeatureRequest, made: bool) -> Option<super::SrRecreate> {
        let dispatch = self.next();
        self.sr_at(dispatch, now, asked, made)
    }

    fn resident_now(&self) -> bool {
        self.slot.lock().unwrap().feature.is_some()
    }
}

#[test]
fn an_idle_sr_is_released_before_rr_is_made_and_an_in_flight_sr_defers_rr() {
    use std::sync::Arc;
    use super::{SR_DRAIN_MOST_DISPATCHES, SrHandoff, hand_off_sr, sr_still_draining};
    let mut feature = Some(Arc::new(7u32));
    let mut draining = None;
    let SrHandoff::Clear(Some(idle)) = hand_off_sr(&mut feature, &mut draining, 1) else {
        panic!("an idle SR is handed back to release before RR is made");
    };
    assert_eq!(Arc::strong_count(&idle), 1);
    assert!(feature.is_none() && draining.is_none());

    let sr = Arc::new(8u32);
    let held_by_submitted_list = Arc::clone(&sr);
    let mut feature = Some(sr);
    let SrHandoff::Draining(Some(retiring)) = hand_off_sr(&mut feature, &mut draining, 10) else {
        panic!("an SR a submitted list holds defers RR");
    };
    assert!(feature.is_none());
    drop(retiring);
    assert!(matches!(hand_off_sr(&mut feature, &mut draining, 11), SrHandoff::Draining(None)));
    assert!(sr_still_draining(&draining, 11), "no SR is made again while the old one drains");
    assert_eq!(Arc::strong_count(&held_by_submitted_list), 1);
    drop(held_by_submitted_list);
    assert!(!sr_still_draining(&draining, 12));
    assert!(matches!(hand_off_sr(&mut feature, &mut draining, 12), SrHandoff::Clear(None)));
    assert!(draining.is_none());

    let sr = Arc::new(9u32);
    let _held_forever = Arc::clone(&sr);
    let mut feature = Some(sr);
    let mut draining = None;
    assert!(matches!(hand_off_sr(&mut feature, &mut draining, 100), SrHandoff::Draining(Some(_))));
    assert!(sr_still_draining(&draining, 100 + SR_DRAIN_MOST_DISPATCHES - 1));
    assert!(!sr_still_draining(&draining, 100 + SR_DRAIN_MOST_DISPATCHES));
    assert!(matches!(hand_off_sr(&mut feature, &mut draining, 100 + SR_DRAIN_MOST_DISPATCHES), SrHandoff::Clear(None)));
}

#[test]
fn a_refused_sr_is_tried_again_after_a_wait_that_grows() {
    use super::SR_RETRY;
    let backoff = Mutex::new(SrBackoff::new());
    let ctx = TestCtx::empty(&backoff);
    let mut now = Instant::now();
    let waits = |asked, now| ctx.slot.lock().unwrap().waits(asked, now);
    for times in [1, 2, 4, 8, 16, 16] {
        assert!(!waits(TEST_ASKED, now));
        ctx.sr(now, TEST_ASKED, false);
        assert!(waits(TEST_ASKED, now + SR_RETRY * times - Duration::from_millis(1)));
        assert!(!waits(TEST_RESIZED, now), "another request does not wait");
        now += SR_RETRY * times;
    }
    // Another request begins anew, and so does one after a feature was made.
    ctx.sr(now, TEST_RESIZED, false);
    assert!(!waits(TEST_RESIZED, now + SR_RETRY));
    ctx.sr(now + SR_RETRY, TEST_RESIZED, true);
    assert!(ctx.resident_now() && !waits(TEST_RESIZED, now + SR_RETRY));
}

#[test]
fn rr_idle_grace_keeps_rr_resident_except_on_tight_vram_at_native() {
    assert_eq!(super::rr_idle_grace(false), 300);
    assert_eq!(super::rr_idle_grace(true), 8);
    assert!(super::vram_tight_for([3840, 2160], [3840, 2160], 16_303));
    assert!(super::vram_tight_for([3456, 1944], [3840, 2160], 12_282));
    assert!(!super::vram_tight_for([3840, 2160], [3840, 2160], 32_607), "a 32 GiB card is never tight");
    assert!(!super::vram_tight_for([2560, 1440], [3840, 2160], 16_303), "Quality mode is not near native");
    assert!(!super::vram_tight_for([3840, 2160], [3840, 2160], 0), "unknown VRAM keeps the long grace");
}

#[test]
fn idle_rr_detaches_on_mode_switch_or_after_sr_fallback_grace() {
    use std::sync::Arc;
    use super::{Relaxed, detach_idle_rr, rr_idle_grace};
    let slot = Mutex::new(super::FeatureSlot {
        feature: Some(Arc::new(dummy_feature([2560, 1440], [3840, 2160]))),
        ..Default::default()
    });
    let grace = rr_idle_grace(false);
    for _ in 1..grace {
        assert!(detach_idle_rr(&slot, true, false, grace).is_none());
    }
    let detached = detach_idle_rr(&slot, true, false, grace).expect("RR detached at grace");
    assert!(detached.idle_release.load(Relaxed));
    assert!(slot.lock().unwrap().feature.is_none());

    slot.lock().unwrap().feature = Some(detached);
    assert!(detach_idle_rr(&slot, false, true, grace).is_some());
    assert!(slot.lock().unwrap().feature.is_none());
}

#[test]
fn rr_creation_keeps_pinned_or_roomy_sr_resident_unless_tight_or_pressed() {
    use super::{SrRoom, sr_hand_off_on_rr_create};
    let backoff = Mutex::new(SrBackoff::new());
    assert!(!sr_hand_off_on_rr_create(&backoff, false, SrRoom::Resident));
    assert!(sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release));
    assert!(sr_hand_off_on_rr_create(&backoff, true, SrRoom::Resident));
    backoff.lock().unwrap().pinned = true;
    assert!(!sr_hand_off_on_rr_create(&backoff, false, SrRoom::Release));
    assert!(sr_hand_off_on_rr_create(&backoff, true, SrRoom::Release));
    assert!(sr_hand_off_on_rr_create(&backoff, false, SrRoom::Pressed));
}

#[test]
fn rr_frames_release_idle_sr_at_escalating_grace_and_pin_within_60s() {
    let backoff = Mutex::new(SrBackoff::new());
    let ctx = TestCtx::resident(&backoff);
    let start = Instant::now();
    assert_eq!(ctx.rr_frames(true, 179), 0);
    let (feature, grace) = ctx.rr(true).unwrap();
    assert_eq!(grace, 180);
    assert!(feature.idle_release.load(super::Relaxed));
    assert!(!ctx.resident_now());
    assert!(ctx.slot.lock().unwrap().idle.released);
    // Failed creation keeps the released marker and does not step grace.
    assert_eq!(ctx.sr(start, TEST_ASKED, false), None);
    assert_eq!(backoff.lock().unwrap().grace(), 180);
    assert_eq!(ctx.sr(start + Duration::from_secs(1), TEST_RESIZED, true), Some(super::SrRecreate::Stepped { grace: 600 }));
    assert_eq!(ctx.until_release(10_000), Some(600));
    assert_eq!(ctx.sr(start + Duration::from_secs(20), TEST_ASKED, true), Some(super::SrRecreate::Stepped { grace: 1800 }));
    assert_eq!(ctx.until_release(10_000), Some(1800));
    assert_eq!(ctx.sr(start + Duration::from_secs(40), TEST_ASKED, true), Some(super::SrRecreate::Pinned));
    assert!(backoff.lock().unwrap().pinned);
    assert_eq!(ctx.rr_frames(true, 100_000), 0);
    assert!(ctx.resident_now());
    assert!(ctx.rr_in(true, super::SrRoom::Pressed).is_some(), "pressure overrides the session pin");
    assert!(!ctx.resident_now());
}

#[test]
fn sr_recreates_more_than_60s_apart_never_pin_and_step_stops_at_1800() {
    let backoff = Mutex::new(SrBackoff::new());
    let ctx = TestCtx::resident(&backoff);
    let start = Instant::now();
    for at in [0, 61, 122, 183, 244] {
        assert!(ctx.until_release(10_000).is_some());
        assert!(matches!(ctx.sr(start + Duration::from_secs(at), TEST_ASKED, true), Some(super::SrRecreate::Stepped { .. })));
    }
    assert!(!backoff.lock().unwrap().pinned);
    assert_eq!(ctx.until_release(10_000), Some(1800));

    let mut edge = SrBackoff::new();
    edge.recreated(start);
    edge.recreated(start + Duration::from_secs(30));
    assert_eq!(edge.recreated(start + Duration::from_secs(60)), Some(super::SrRecreate::Pinned));
    let mut past = SrBackoff::new();
    past.recreated(start);
    past.recreated(start + Duration::from_secs(30));
    assert!(matches!(past.recreated(start + Duration::from_secs(61)), Some(super::SrRecreate::Stepped { .. })));
    assert!(!past.pinned);
}

#[test]
fn sr_evaluation_and_earlier_rr_dispatch_never_advance_idle_count() {
    let backoff = Mutex::new(SrBackoff::new());
    let ctx = TestCtx::empty(&backoff);
    let earlier = ctx.next();
    let later = ctx.next();
    assert_eq!(ctx.sr_at(later, Instant::now(), TEST_ASKED, true), None);
    assert!(super::detach_idle_sr(&ctx.slot, &backoff, true, super::SrRoom::Release, earlier).is_none());
    assert!(super::detach_idle_sr(&ctx.slot, &backoff, true, super::SrRoom::Release, later).is_none());
    assert_eq!(ctx.slot.lock().unwrap().idle.frames, 0);
    assert_eq!(ctx.rr_frames_in(super::SrRoom::Resident, true, 10_000), 0);
    assert_eq!(ctx.rr_frames_in(super::SrRoom::Release, true, 179), 0);
    assert_eq!(ctx.sr(Instant::now(), TEST_ASKED, true), None);
    assert_eq!(ctx.slot.lock().unwrap().idle.frames, 0);
    assert_eq!(ctx.until_release(10_000), Some(180));
}

#[test]
fn sr_room_requires_over_14_gib_verified_headroom_and_no_low_memory_or_tight_dlaa() {
    use super::{Headroom, SrRoom, sr_room, vram_tight_for};
    use crate::cardmem::Figures;
    const GIB: u64 = 1 << 30;
    let card = |budget: u64, used: u64| Figures { budget, system: budget, used };
    let roomy = card(32 * GIB, 16 * GIB);
    assert_eq!(Headroom::of(None), Headroom::Unreported);
    assert_eq!(Headroom::of(Some(card(0, 16 * GIB))), Headroom::Unreported);
    assert_eq!(Headroom::of(Some(card(32 * GIB, 0))), Headroom::Unreported);
    assert_eq!(Headroom::of(Some(roomy)), Headroom::Clear);
    assert_eq!(Headroom::of(Some(card(32 * GIB, roomy.target() - roomy.reserve() - 1))), Headroom::Clear);
    assert_eq!(Headroom::of(Some(card(32 * GIB, roomy.target() - roomy.reserve()))), Headroom::NearTarget);
    assert_eq!(Headroom::of(Some(card(32 * GIB, roomy.target() + 1))), Headroom::PastTarget);

    for (low_memory, dedicated_mib, headroom, tight, room) in [
        (false, 32_187, Headroom::Clear, false, SrRoom::Resident),
        (false, 16_303, Headroom::Clear, false, SrRoom::Resident),
        (false, 14_337, Headroom::Clear, false, SrRoom::Resident),
        (false, 14_336, Headroom::Clear, false, SrRoom::Release),
        (false, 12_282, Headroom::Clear, false, SrRoom::Release),
        (false, 8_188, Headroom::Clear, false, SrRoom::Release),
        (false, 0, Headroom::Clear, false, SrRoom::Release),
        (true, 32_187, Headroom::Clear, false, SrRoom::Release),
        (false, 32_187, Headroom::NearTarget, false, SrRoom::Release),
        (false, 32_187, Headroom::Unreported, false, SrRoom::Release),
        (false, 16_303, Headroom::Clear, true, SrRoom::Release),
        (false, 32_187, Headroom::PastTarget, false, SrRoom::Pressed),
        (true, 32_187, Headroom::PastTarget, false, SrRoom::Pressed),
        (false, 12_282, Headroom::PastTarget, false, SrRoom::Pressed),
        (false, 16_303, Headroom::PastTarget, true, SrRoom::Pressed),
    ] {
        assert_eq!(sr_room(low_memory, dedicated_mib, headroom, tight), room);
    }
    assert_eq!(sr_room(false, 16_303, Headroom::Clear, vram_tight_for([3840, 2160], [3840, 2160], 16_303)), SrRoom::Release);
    assert_eq!(sr_room(false, 16_303, Headroom::Clear, vram_tight_for([2560, 1440], [3840, 2160], 16_303)), SrRoom::Resident);
}

#[test]
fn idle_release_and_low_memory_flags_match_lmb_defaults() {
    use std::ffi::OsStr;
    for value in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes"), Some("maybe")] {
        assert!(super::sr_idle_release_flag(value.map(OsStr::new)), "{value:?}");
    }
    for value in ["0", "off", "false", "no", " OFF ", "No"] {
        assert!(!super::sr_idle_release_flag(Some(OsStr::new(value))), "{value:?}");
    }
    for value in ["1", "on", "true", "yes", " ON ", "Yes"] {
        assert!(super::low_memory_flag(Some(OsStr::new(value))), "{value:?}");
    }
    for value in [None, Some(""), Some("0"), Some("off"), Some("auto"), Some("maybe")] {
        assert!(!super::low_memory_flag(value.map(OsStr::new)), "{value:?}");
    }
}

#[test]
fn reap_completed_leases_releases_only_after_two_frames_and_submission_completion() {
    use std::sync::Arc;
    use super::{FeatureLeaseEntry, reap_completed_leases_in};
    let feature = Arc::new(42u32);
    let weak = Arc::downgrade(&feature);
    let lease = Arc::new(Mutex::new(Some(feature)));
    let list_holder = Arc::clone(&lease);
    let mut leases = vec![FeatureLeaseEntry { frame: 10, started_after: u64::MAX, lease }];

    // Before frame 12, started_after stays unstamped and lease stays alive.
    assert!(reap_completed_leases_in(&mut leases, 11, (5, 5)).is_empty());
    assert_eq!(leases.len(), 1);
    assert_eq!(leases[0].started_after, u64::MAX);

    // At frame 12, started_after is stamped to 7; not yet finished at 6.
    assert!(reap_completed_leases_in(&mut leases, 12, (7, 6)).is_empty());
    assert_eq!(leases.len(), 1);
    assert_eq!(leases[0].started_after, 7);

    // At finished == 7, the lease is reaped and the feature handed back to retire.
    let released = reap_completed_leases_in(&mut leases, 12, (8, 7));
    assert!(leases.is_empty());
    assert_eq!(released.len(), 1);
    assert!(list_holder.lock().unwrap().is_none());
    drop(released);
    assert!(weak.upgrade().is_none());

    // Dropped list holders are pruned cleanly even before completion.
    let dropped_lease = Arc::new(Mutex::new(Some(Arc::new(99u32))));
    let mut leases = vec![FeatureLeaseEntry { frame: 20, started_after: 50, lease: dropped_lease }];
    assert!(reap_completed_leases_in(&mut leases, 20, (50, 49)).is_empty());
    assert!(leases.is_empty());
}

#[test]
fn sr_standby_resumes_after_flip_window_and_keeps_budget_checks() {
    let start = Instant::now();
    let gb = 1u64 << 30;
    let allowed = |released_at, ms, used| {
        let mut backoff = SrBackoff::new();
        backoff.released_at = released_at;
        super::should_prewarm_sr(11 * gb, used, false, start + Duration::from_millis(ms), &Mutex::new(backoff))
    };
    assert!(allowed(None, 0, 9 * gb));
    assert!(!allowed(Some(start), 59_999, 9 * gb));
    assert!(allowed(Some(start), 60_000, 9 * gb));
    assert!(!allowed(Some(start), 60_000, 9 * gb + 1));
}

#[test]
fn sr_explicit_overrides_parse_and_standby_room_holds() {
    for (value, keep) in [
        ("1", true), (" true ", true), ("ON", true), ("Yes", true),
        ("0", false), ("False", false), ("off", false), (" no ", false),
    ] {
        assert_eq!(super::sr_override(value), Some(keep));
    }
    assert_eq!(super::sr_override(""), None);
    assert_eq!(super::sr_override("auto"), None);
    assert!(!super::prewarm_room(8 << 30, 1 << 30, false));
    assert!(!super::prewarm_room(11 << 30, 10 << 30, false));
    assert!(!super::prewarm_room(11 << 30, 12 << 30, false));
    assert!(super::prewarm_room(11 << 30, 9 << 30, false));
    // A 16 GB card at the world's first frame: 4 GB free, and spoken for.
    assert!(!super::prewarm_room(14 << 30, 10 << 30, true));
    assert!(super::prewarm_room(22 << 30, 10 << 30, true));
}

#[test]
fn sanitize_pre_exposure_guards_non_finite_and_non_positive() {
    assert_eq!(sanitize_pre_exposure(0.0), 1.0);
    assert_eq!(sanitize_pre_exposure(-0.0), 1.0);
    assert_eq!(sanitize_pre_exposure(-2.5), 1.0);
    assert_eq!(sanitize_pre_exposure(f32::NAN), 1.0);
    assert_eq!(sanitize_pre_exposure(f32::INFINITY), 1.0);
    assert_eq!(sanitize_pre_exposure(f32::NEG_INFINITY), 1.0);
    assert_eq!(sanitize_pre_exposure(f32::MIN_POSITIVE), f32::MIN_POSITIVE);
    assert_eq!(sanitize_pre_exposure(0.25), 0.25);
    assert_eq!(sanitize_pre_exposure(4.0), 4.0);
}

/// Each mode's render width on the title's grid, at the common output
/// widths, gives that mode's perf-quality value.
#[test]
fn perf_quality_by_mode_on_the_grid() {
    let modes = [(1.0, 5), (0.77, 2), (2.0 / 3.0, 2), (0.58, 1), (0.5, 0), (1.0 / 3.0, 3)];
    for output in [1280, 1920, 2560, 3440, 3840] {
        for (scale, expected) in modes {
            let lines = (f64::from(output) * scale / 16.0 + 0.5).floor() as i32;
            let width = lines.min(output / 16).max(1) * 16;
            assert_eq!(perf_quality(width as f32 / output as f32), expected, "{output} at {scale}");
        }
    }
}

#[test]
fn default_sr_preset_is_m_with_k_fallback_and_explicit_choices_stand() {
    use super::{PRESET_K, PRESET_M, parse_preset, preset_name, sr_presets};
    assert_eq!(PRESET_M, 13);
    assert_eq!(preset_name(PRESET_M), "M");
    assert_eq!(parse_preset(None), None);
    assert_eq!(parse_preset(Some(" m ")), Some(13));
    assert_eq!(parse_preset(Some("k")), Some(11));
    assert_eq!(parse_preset(Some("11")), Some(11));
    assert_eq!(parse_preset(Some("??")), None);
    // Unset: M, then K for a runtime without M. Explicit: only what was asked.
    assert_eq!(sr_presets(PRESET_M, false), vec![PRESET_M, PRESET_K]);
    assert_eq!(sr_presets(PRESET_M, true), vec![PRESET_M]);
    assert_eq!(sr_presets(PRESET_K, true), vec![PRESET_K]);
    assert_eq!(sr_presets(6, false), vec![6]);
}

#[test]
fn an_rtx_20_or_30_gets_k_unless_the_int8_kernels_are_there() {
    use super::{PRESET_K, PRESET_M, preset_by_card};
    assert_eq!(preset_by_card(false, false), PRESET_M);
    assert_eq!(preset_by_card(false, true), PRESET_M);
    assert_eq!(preset_by_card(true, false), PRESET_K);
    assert_eq!(preset_by_card(true, true), PRESET_M);
}

#[test]
fn ray_reconstruction_runs_e_from_balanced_up_and_f_below_unless_asked_otherwise() {
    use super::{RR_PRESET_E, RR_PRESET_F, performance_mode, perf_quality, rr_preset_hints, rr_render_preset};
    for (ratio, expected) in [(1.0, RR_PRESET_E), (0.667, RR_PRESET_E), (0.58, RR_PRESET_E), (0.5, RR_PRESET_F), (0.333, RR_PRESET_F)] {
        assert_eq!(rr_render_preset(0, performance_mode(perf_quality(ratio)), false), expected, "{ratio}");
        assert_eq!(rr_render_preset(0, performance_mode(perf_quality(ratio)), true), RR_PRESET_E, "{ratio}");
    }
    for asked in [4u32, 5, 6] {
        for performance in [false, true] {
            assert_eq!(rr_render_preset(asked, performance, false), asked);
            assert_eq!(rr_render_preset(asked, performance, true), asked.min(RR_PRESET_E));
        }
    }
    let hints = rr_preset_hints(0, false);
    assert_eq!(hints.iter().filter(|&&(_, v)| v == RR_PRESET_E).count(), 4);
    assert_eq!(hints.iter().filter(|&&(_, v)| v == RR_PRESET_F).count(), 2);
    assert!(rr_preset_hints(RR_PRESET_F, false).iter().all(|&(_, v)| v == RR_PRESET_F));
    assert_eq!(hints.iter().map(|&(mode, _)| mode).collect::<std::collections::HashSet<_>>().len(), 6);
}

#[test]
fn non_finite_dispatch_inputs_are_sanitized_before_evaluation() {
    use super::{Sanitized, sanitize_inputs};
    let sound = sanitize_inputs([0.25, -0.5], [2.0, -3.0], 8.3, 0.7);
    assert_eq!(sound, Sanitized { jitter: [0.25, -0.5], scale: [2.0, -3.0], frame_ms: 8.3, pre_exposure: 0.7 });
    let bad = sanitize_inputs([f32::NAN, f32::INFINITY], [f32::NAN, 0.0], f32::NAN, f32::NAN);
    assert_eq!(bad, Sanitized { jitter: [0.0, 0.0], scale: [1.0, 1.0], frame_ms: 16.667, pre_exposure: 1.0 });
    let worse = sanitize_inputs([f32::NEG_INFINITY, 0.0], [f32::INFINITY, f32::NEG_INFINITY], -1.0, 0.0);
    assert_eq!(worse, Sanitized { jitter: [0.0, 0.0], scale: [1.0, 1.0], frame_ms: 16.667, pre_exposure: 1.0 });
    assert_eq!(sanitize_inputs([0.0; 2], [1.0; 2], 0.0, -2.0).frame_ms, 0.0, "a 0 ms step is sound");
    assert_eq!(sanitize_inputs([0.0; 2], [1.0; 2], 0.0, f32::INFINITY).pre_exposure, 1.0);
}

#[test]
fn native_render_sizes_cap_the_long_side_at_4096() {
    use super::{DLSS, OWN, lit_scale, scaled_size};
    let rendered = |w: i32, h: i32, scale: f32, backend: u32| scaled_size(w, h, lit_scale(w, h, scale), backend);
    for (width, height, expected) in [
        (5120, 1440, (4096, 1152)),
        (5120, 2160, (4096, 1728)),
        (1440, 5120, (1152, 4096)),
        (5120, 5120, (4096, 4096)),
        (4096, 1440, (4096, 1440)),
    ] {
        let got = rendered(width, height, 1.0, OWN);
        assert_eq!(got, expected, "{width}x{height}");
        assert!(rendered(width, height, 1.0, DLSS).0 <= 4096 && rendered(width, height, 1.0, DLSS).1 <= 4096);
    }
    assert_eq!(rendered(7680, 2160, 2.0 / 3.0, OWN), (4096, 1152));
    // Below the cap nothing changes.
    assert_eq!(lit_scale(3840, 2160, 1.0), 1.0);
    assert_eq!(lit_scale(3840, 2160, 0.667), 0.667);
}

#[test]
fn rr_mask_views_require_readable_single_sample_textures_covering_render() {
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1920, Height: 1080, DepthOrArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Format: DXGI_FORMAT_R8_TYPELESS,
        ..Default::default()
    };
    let view = |d| super::rr_mask_format(&d, [1920, 1080]);
    assert_eq!(view(desc), Some(DXGI_FORMAT_R8_UNORM));
    for d in [
        D3D12_RESOURCE_DESC { Width: 1919, ..desc },
        D3D12_RESOURCE_DESC { Height: 720, ..desc },
        D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc },
        D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..desc },
        D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, ..desc },
        D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UINT, ..desc },
    ] {
        assert_eq!(view(d), None);
    }
}

#[test]
fn rr_mask_pair_never_replaces_an_unreadable_title_mask_with_glass() {
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};
    let view = |format| {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1280, Height: 720, DepthOrArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Format: format,
            ..Default::default()
        };
        super::rr_mask_format(&desc, [1280, 720])
    };
    let title = Some(DXGI_FORMAT_R16_FLOAT);
    let glass = Some(DXGI_FORMAT_R8_UNORM);
    let invalid = Some(DXGI_FORMAT_R8_UINT);
    assert_eq!(super::rr_mask_pair(invalid, glass, view), None);
    assert_eq!(super::rr_mask_pair(title, invalid, view), None);
    assert_eq!(super::rr_mask_pair(title, None, view), None);
    assert_eq!(super::rr_mask_pair(title, glass, view), Some([title, glass]));
    assert_eq!(super::rr_mask_pair(None, glass, view), Some([None, glass]));
}

#[test]
fn rr_miss_hold_only_takes_short_misses_while_sr_is_released() {
    let last = super::RrPicture { dispatch: 100, last_rr_present: 200, output: 1 };
    assert!(last.can_hold(8, 101, 201, 1, true, false));
    assert!(last.can_hold(8, 102, 202, 1, true, false));
    assert!(!last.can_hold(8, 103, 203, 1, true, false));
    // The next dispatch after 210 black/2D presents is still only one dispatch later.
    assert!(!last.can_hold(60, 101, 410, 1, true, false));
    assert!(!last.can_hold(8, 109, 201, 1, true, false));
    assert!(!last.can_hold(8, 101, 201, 2, true, false));
    assert!(!last.can_hold(8, 101, 201, 1, true, true));
    assert!(!last.can_hold(0, 101, 201, 1, true, false));
    assert!(!last.can_hold(8, 101, 201, 1, false, false));
    assert!(!last.can_hold(8, 101, 199, 1, true, false));
    // The first frames of a miss, whatever was presented meanwhile.
    assert!(last.missed_briefly(3, 101) && last.missed_briefly(3, 103));
    assert!(!last.missed_briefly(3, 104) && !last.missed_briefly(3, 100) && !last.missed_briefly(3, 99));
    assert!(!last.missed_briefly(0, 101));
}
