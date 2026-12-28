use super::*;

#[test]
fn vram_guard_defers_only_small_cards_under_fg_or_recovery() {
    const GIB: u64 = 1 << 30;
    let small = 9 * GIB + (300 << 20); // a 10 GB card's budget
    let big = 11 * GIB;
    assert!(vram_defers(false, small, true, false));
    assert!(vram_defers(false, small, false, true));
    assert!(vram_defers(false, 8 * GIB, true, true));
    assert!(!vram_defers(false, small, false, false), "idle small card keeps RR");
    assert!(!vram_defers(false, big, true, true), "12 GB+ cards keep RR");
    assert!(!vram_defers(false, RR_MIN_BUDGET, true, true), "9.5 GiB itself keeps RR");
    assert!(vram_defers(false, RR_MIN_BUDGET - 1, true, false));
    assert!(!vram_defers(false, 0, true, true), "unknown budget never defers");
    assert!(!vram_defers(true, small, true, true), "LARP_RR_FORCE=1 overrides");
}

#[test]
fn beer_needs_a_card_that_never_defers_ray_reconstruction() {
    const GIB: u64 = 1 << 30;
    assert!(too_small_for_beer(false, 8 * GIB));
    assert!(too_small_for_beer(false, 10 * GIB), "its budget is some 9.3 GiB");
    assert!(!too_small_for_beer(false, 11 * GIB));
    assert!(!too_small_for_beer(false, 0), "an unknown size refuses nothing");
    assert!(!too_small_for_beer(true, 8 * GIB), "LARP_RR_FORCE=1 overrides");
}

#[test]
fn ray_reconstruction_stays_on_until_the_restart_of_a_beer_boot() {
    assert!(!asked_with(1, false, || true));
    assert!(asked_with(1, true, || false));
    assert!(asked_with(2, false, || false));
    assert!(asked_with(0, false, || true) && !asked_with(0, false, || false));
}

#[test]
fn idle_guides_go_once_a_fallback_run_and_after_a_scene_change_only() {
    // Short fallbacks (a camera cut, a frame or two without the G-buffer)
    // keep the targets; a sustained run lets them go exactly once.
    let due: Vec<u64> = (1..=IDLE_GUIDES_AFTER * 3).filter(|&run| idle_guides_due(run)).collect();
    assert_eq!(due, [IDLE_GUIDES_AFTER]);
    assert!(!idle_guides_due(0));
    assert!(IDLE_GUIDES_AFTER >= 30, "never on a transient drop");
}

#[test]
fn released_guide_targets_are_not_released_twice() {
    // `release_unused_targets` only acts while targets may be live, and
    // a title frame reset (`reset_guides(None)`) clears that state.
    TARGETS_LIVE.store(true, Relaxed);
    reset_guides(None);
    assert!(!TARGETS_LIVE.load(Relaxed));
    release_unused_targets();
    assert!(!TARGETS_LIVE.load(Relaxed));
    // A camera cut keeps them.
    TARGETS_LIVE.store(true, Relaxed);
    reset_guides(Some(7));
    assert!(TARGETS_LIVE.load(Relaxed));
    TARGETS_LIVE.store(false, Relaxed);
}

#[test]
fn vram_deferral_holds_after_the_condition_clears() {
    // Starts deferred at t=1000.
    assert_eq!(defer_step(false, true, 1000, 0), (true, 1000));
    // Condition clears: held until the hold has passed since it last held.
    assert_eq!(defer_step(true, false, 1000 + RR_DEFER_HOLD_MS - 1, 1000), (true, 1000));
    assert_eq!(defer_step(true, false, 1000 + RR_DEFER_HOLD_MS, 1000), (false, 1000));
    // A condition that comes back refreshes the hold.
    assert_eq!(defer_step(true, true, 5000, 1000), (true, 5000));
    // Never deferred and nothing holds: stays on.
    assert_eq!(defer_step(false, false, 5000, 0), (false, 0));
}

#[test]
fn fade_override_can_only_shorten_the_guide_lifetime() {
    for value in ["", "invalid", "-1", "4", "30", "600"] {
        assert_eq!(guide_age_limit(value), 4);
    }
    assert_eq!(guide_age_limit(" 2 "), 2);
    assert_eq!(guide_age_limit("0"), 1);
}

#[test]
fn built_in_map_matches_default_gbuffer() {
    let map = Map::parse(BUILT_IN).unwrap();
    assert_eq!(map.pass, vec![29, 28, 28, 28, 34, 28]);
    assert_eq!((map.albedo, map.specular, map.normals), (0, 2, 1));
    assert_eq!((map.normals_kind, map.specular_kind, map.roughness), (Normals::Oct24, Specular::F0Squared, Roughness::Gloss(1)));
    assert!(map.converts());
    assert_eq!(map.roughness_slot(), 1);
}

#[test]
fn invalid_mapped_slots_are_rejected_including_optional_inputs() {
    for (suffix, expected) in [
        ("roughness:1", "roughness:1: null slot"),
        ("roughness:3gloss", "roughness:3: slot past pass length 3"),
        ("roughness:0a,specmv:1", "specmv:1: null slot"),
        ("roughness:0a,specmv:3", "specmv:3: slot past pass length 3"),
    ] {
        let spec = format!("pass:10/_/28,albedo:2,specular:2,normals:0,{suffix}");
        assert_eq!(Map::parse(&spec).unwrap_err(), expected);
    }
}

#[test]
fn switching_triggers_reset_only_when_changing_mode() {
    LAST_TAKEN.store(0, Relaxed);
    assert!(!has_evaluated());
    assert!(!switching(true) && !switching(false));
    took(false);
    assert!(has_evaluated());
    assert!(!switching(false));
    assert!(switching(true));
    took(true);
    assert!(has_evaluated());
    assert!(!switching(true));
    assert!(switching(false));
    LAST_TAKEN.store(0, Relaxed);
}

#[test]
fn an_unset_rr_preset_leaves_the_choice_to_dlss() {
    assert_eq!(preset(), 0);
    for auto in ["", " auto ", "DEFAULT", "0"] {
        assert_eq!(parse_preset(auto), 0, "{auto:?}");
    }
    assert_eq!(parse_preset("e"), 5);
    assert_eq!(parse_preset("F"), 6);
    assert_eq!(parse_preset("d"), 4);
    assert_eq!(parse_preset("6"), 6);
    assert_eq!(parse_preset("99"), 0);
    assert_eq!(parse_preset("zz"), 0);
}

#[test]
fn a_depth_guide_needs_planes_that_linearize() {
    let none = DepthGuide::of(None, [0.1, 1000.0], true);
    assert!(none.texture.is_none());
    assert_eq!((none.planes, none.inverted), ([0.1, 1000.0], true));
    let bad = DepthGuide::of(None, [f32::NAN, 1000.0], false);
    assert_eq!(bad.planes, [0.0, 0.0]);
    assert!(bad.input([1, 1]).is_none());
}

#[test]
fn view_world_to_view_maps_camera_position_to_origin() {
    // 90-deg yaw rotation around Z: view_to_world rows, world_to_view = transpose.
    let r = [
        [0.0f32, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let inv = [
        [0.0f32, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let pos = [12.5f32, -34.25, 7.75];
    let mut words = vec![0u32; 51];
    for row in 0..4 {
        for col in 0..4 {
            words[row * 4 + col] = r[row][col].to_bits();
            words[32 + row * 4 + col] = inv[row][col].to_bits();
        }
    }
    words[16] = 1.0f32.to_bits();
    words[21] = 1.0f32.to_bits();
    words[48] = (-pos[0]).to_bits();
    words[49] = (-pos[1]).to_bits();
    words[50] = (-pos[2]).to_bits();

    let view = View::of_constants(&words).expect("valid camera constants");
    let p = [pos[0], pos[1], pos[2], 1.0f32];
    let mut transformed = [0.0f32; 4];
    for j in 0..4 {
        transformed[j] = (0..4).map(|i| p[i] * view.world_to_view[i][j]).sum();
    }
    for (actual, expected) in transformed.iter().zip([0.0f32, 0.0, 0.0, 1.0]) {
        assert!((actual - expected).abs() < 1e-5, "got {transformed:?}");
    }
}

#[test]
fn denoising_hands_back_only_after_a_sustained_sr_run() {
    let mut runs = DenoiseRuns::new();
    for _ in 0..RR_STOCK_AFTER_FALLBACKS {
        assert!(runs.evaluated(false));
    }
    assert!(!runs.evaluated(false), "the fifth fallback in a row hands back");
    for _ in 1..RR_RAW_AFTER_RECONSTRUCTIONS {
        assert!(!runs.evaluated(true));
    }
    assert!(runs.evaluated(true), "sixteen reconstructions in a row take over again");
    let mut alternating = DenoiseRuns::new();
    for _ in 0..100 {
        assert!(alternating.evaluated(false) && alternating.evaluated(true), "RR and SR in turn stay RR");
    }
}
