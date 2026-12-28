use super::*;

#[test]
fn rain_fix_defaults_on_unless_explicitly_disabled() {
    assert!(rain_fix_default(None));
    for value in ["", "1", "on", "true", " On ", "unknown"] {
        assert!(rain_fix_default(Some(value)), "{value:?}");
    }
    for value in ["0", "off", "false", " 0 ", " OFF ", " FaLsE "] {
        assert!(!rain_fix_default(Some(value)), "{value:?}");
    }
}

#[test]
fn interp_and_missing_next_type_preserve_rain() {
    assert_eq!(sanitize_interp(f32::NAN), 0.0);
    assert_eq!(sanitize_interp(1.5), 1.0);
    assert_eq!(sanitize_interp(-0.2), 0.0);
    assert_eq!(blend_rain(0.75, -1, 0.0, 1.0), 0.75);
    assert_eq!(blend_rain(0.75, 8, 0.25, 0.5), 0.5);
}

#[test]
fn every_wet_kind_has_a_rainy_base_type() {
    for kind in [
        0x54A6_9840,
        0x7D71_0BF6,
        0xE726_79D5,
        0x995C_7F44,
        0x7C1C_4A13,
        0x6515_D1FA,
        0xB677_829F,
        0x606D_FA69,
    ] {
        assert!(
            rainy_base(kind).is_some_and(|b| (7..=12).contains(&b) && b != 9),
            "{kind:#x}"
        );
    }
    assert_eq!(rainy_base(0x614A_1F91), None); // Sunny
}

const WET: Blend = Blend {
    prev: 17,
    next: -1,
    interp: 1.0,
};
const DRY: Blend = Blend {
    prev: 0,
    next: -1,
    interp: 0.0,
};

// Synthetic title layout, including real pointers and the field offsets used by the hook.
struct World {
    records: [AtomicUsize; 19 * TYPE_STRIDE / 8],
    wet: [AtomicU32; 7],
    dry: [AtomicU32; 7],
    kind: AtomicU32,
    fx: AtomicU32,
}

impl World {
    fn new() -> Self {
        Self {
            records: std::array::from_fn(|_| AtomicUsize::new(0)),
            wet: std::array::from_fn(|_| AtomicU32::new(0.75f32.to_bits())),
            dry: std::array::from_fn(|_| AtomicU32::new(0)),
            kind: AtomicU32::new(0x54A6_9840),
            fx: AtomicU32::new((-1.0f32).to_bits()),
        }
    }

    fn init(&self) -> Types {
        let table = self.records.as_ptr() as usize;
        let types = Types::checked(table, 19).unwrap();
        for i in RAINY_BASE_TYPES {
            types
                .slot(i)
                .unwrap()
                .store(self.wet.as_ptr() as usize, Ordering::Relaxed);
        }
        for i in [17, 18] {
            self.records[(i * TYPE_STRIDE + TYPE_KIND) / 8]
                .store(self.kind.as_ptr() as usize, Ordering::Relaxed);
            types
                .slot(i)
                .unwrap()
                .store(self.dry.as_ptr() as usize, Ordering::Relaxed);
        }
        types
    }

    fn intensity(&self) -> f32 {
        f32::from_bits(self.fx.load(Ordering::Relaxed))
    }
}

#[test]
fn exact_build_and_checked_addresses_only() {
    let w = supported(IMAGE).unwrap();
    assert!(supported(&IMAGE[1..]).is_none());
    assert!(!valid_image(usize::MAX - 1, usize::MAX, &w));
    assert!(!valid_image(0x10000, 32, &w));
    for addr in [0, 1, 0x10000 - 8, usize::MAX - 7, usize::MAX] {
        assert!(Types::checked(addr, 19).is_none());
    }
    let world = World::new();
    let types = world.init();
    assert!(Types::checked(types.table, MAX_TYPES + 1).is_none());
    assert!(Types::checked(types.table, 17).is_none());
    assert!(Types::checked(types.table + 1, 19).is_none());
    assert!(types.record(usize::MAX).is_none());
    assert!(types.record(19).is_none());
    assert!(preset_rain(usize::MAX - 3).is_none());
}

#[test]
fn shower_precipitation_tags_pick_a_matching_base_and_amount() {
    // 100_rain: base RAIN (Rain 0.6) and intensity 1.0.
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2045_4440)), Some(8));
    // 60/80_rain -> RAIN; heavy rain from 60% -> THUNDERSTORM, below -> RAIN.
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x7534_96AE)), Some(8));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x341E_67D4)), Some(8));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x60CE_51BB)), Some(10));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0xF10E_1333)), Some(10));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0xE45B_8E26)), Some(8));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0xF959_E7D1)), Some(8));
    // 40_rain -> DRIZZLE (0.4); 20_rain and drizzle tags stay SHOWER.
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0xDAB7_C79C)), Some(7));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2F81_3006)), Some(12));
    assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2ADD_2736)), Some(12));
    assert_eq!(rainy_base_for(0xE726_79D5, None), Some(12));
    // Non-shower kinds keep their base whatever the tag says.
    assert_eq!(rainy_base_for(0x995C_7F44, Some(0x60CE_51BB)), Some(7));
    assert_eq!(precipitation(0x2045_4440), Some((Precip::Rain, 1.0)));
    assert_eq!(precipitation(0x03AB_85B6), Some((Precip::None, 0.0)));
    assert_eq!(precipitation(0), None);
}

#[test]
fn precipitation_tags_are_the_names_joaat_hashes() {
    fn joaat(s: &str) -> u32 {
        let mut h = 0u32;
        for b in s.bytes() {
            h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
            h = h.wrapping_add(h << 10);
            h ^= h >> 6;
        }
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }
    assert_eq!(joaat("w_mod_precip_0"), PRECIPITATION_TAGS[0].0);
    for &(hash, family, strength) in &PRECIPITATION_TAGS[1..] {
        let family = match family {
            Precip::Drizzle => "drizzle",
            Precip::Rain => "rain",
            Precip::HeavyRain => "heavyrain",
            Precip::None => unreachable!(),
        };
        let percent = (strength * 100.0).round() as u32;
        let name = format!("w_mod_precip_{percent}_{family}");
        assert_eq!(joaat(&name), hash, "{name}");
    }
    assert_eq!(joaat("w_mod_atmos_hipr"), 0x11B4_94D3);
}

const SHOWER: u32 = 0xE726_79D5;
const OWN_ATMOS: u32 = 0x11B4_94D3; // joaat("w_mod_atmos_hipr")

/// Writes a record word (`Mod*` axes, atmosphere) of type `index`.
fn set_word(types: Types, index: usize, offset: usize, value: u32) {
    let at = types.record(index).unwrap() + offset;
    // SAFETY: an aligned word inside the test's own record table.
    unsafe { AtomicU32::from_ptr(at as *mut u32) }.store(value, Ordering::Relaxed);
}

fn atmosphere_of(types: Types, index: usize) -> u32 {
    types.atmosphere(index).unwrap()
}

#[test]
fn precipitation_tag_raises_but_never_lowers_the_rain() {
    let world = World::new();
    world.kind.store(SHOWER, Ordering::Relaxed);
    let types = world.init();
    // 100_rain in the second Mod* word: base RAIN data (0.75) floored to 1.0.
    set_word(types, 17, TYPE_ATMOSPHERE + 4, 0x2045_4440);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(world.intensity(), 1.0);
    // 20_rain asks for 0.2: the data's own 0.75 stays.
    set_word(types, 17, TYPE_ATMOSPHERE + 4, 0x2F81_3006);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(world.intensity(), 0.75);
    // A tag in the atmosphere word is not a precipitation tag.
    set_word(types, 17, TYPE_ATMOSPHERE + 4, 0);
    set_word(types, 18, TYPE_ATMOSPHERE, 0x2045_4440);
    assert_eq!(types.precipitation_tag(18), None);
    state.update(Some(types), None, &world.fx);
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn game_rewritten_atmosphere_is_claimed_again_while_the_patch_holds() {
    let world = World::new();
    let types = world.init();
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0);
    // The game puts the type's own atmosphere back; the next tick re-claims it.
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0);
    assert_eq!(types.preset(17), types.preset(8));
    // A third value written by the game is left alone and the patch released.
    set_word(types, 17, TYPE_ATMOSPHERE, 0x1234_5678);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0x1234_5678);
    assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn raining_type_with_a_sunny_atmosphere_only_gets_the_atmosphere_synced() {
    let world = World::new();
    let types = world.init();
    let wet = world.wet.as_ptr() as usize;
    types.slot(17).unwrap().store(wet, Ordering::Relaxed);
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    // The game's own rain data stays; only the sunny atmosphere goes.
    assert_eq!(types.preset(17), Some(wet));
    assert_eq!(atmosphere_of(types, 17), 0);
    assert_eq!(world.intensity(), 0.75);
    state.update(Some(types), Some(DRY), &world.fx);
    assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
    assert_eq!(types.preset(17), Some(wet));
    assert_eq!(world.intensity(), -1.0);
    // Nothing to sync: no patch at all, the rain is still driven.
    set_word(types, 17, TYPE_ATMOSPHERE, 0);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(state.patches, [None; 2]);
    assert_eq!(world.intensity(), 0.75);
}

#[test]
fn swapped_type_moves_to_an_atmosphere_only_patch_when_its_own_data_rains() {
    let world = World::new();
    let types = world.init();
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    // The type's own data starts raining: give it back, keep the sky in step.
    world.dry[PRESET_RAIN / 4].store(0.5f32.to_bits(), Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    assert_eq!(atmosphere_of(types, 17), 0);
    assert_eq!(world.intensity(), 0.5);
    state.update(Some(types), None, &world.fx);
    assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
}

#[test]
fn wet_blend_keeps_the_rainy_atmosphere_when_the_game_restores_only_the_preset() {
    let world = World::new();
    let types = world.init();
    let dry = world.dry.as_ptr() as usize;
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(atmosphere_of(types, 17), 0);

    types.slot(17).unwrap().store(dry, Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(atmosphere_of(types, 17), 0);
    assert_eq!(world.intensity(), 0.75);

    state.update(Some(types), Some(DRY), &world.fx);
    assert_eq!(types.preset(17), Some(dry));
    assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn atmosphere_restores_even_after_the_game_put_the_preset_back() {
    let world = World::new();
    let types = world.init();
    let dry = world.dry.as_ptr() as usize;
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0);
    // The game restores the preset itself; the atmosphere must not stay rainy.
    types.slot(17).unwrap().store(dry, Ordering::Relaxed);
    state.update(Some(types), None, &world.fx);
    assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
    // A record that now holds some other preset keeps whatever it has.
    set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0);
    let other = world.wet.as_ptr() as usize + 4;
    types.slot(17).unwrap().store(other, Ordering::Relaxed);
    state.update(Some(types), None, &world.fx);
    assert_eq!(atmosphere_of(types, 17), 0);
    assert_eq!(types.preset(17), Some(other));
}

#[test]
fn wet_patch_syncs_base_atmosphere_and_restores_the_types_own() {
    let world = World::new();
    let types = world.init();
    let own = 0x11b4_94d3u32; // joaat("w_mod_atmos_hipr")
    let base = 0x0000_0042u32;
    types.atmosphere_slot(17).unwrap().store(own, Ordering::Relaxed);
    types.atmosphere_slot(8).unwrap().store(base, Ordering::Relaxed);
    let mut state = State::default();
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(types.atmosphere_slot(17).unwrap().load(Ordering::Relaxed), base);
    state.update(Some(types), None, &world.fx);
    assert_eq!(types.atmosphere_slot(17).unwrap().load(Ordering::Relaxed), own);
    // A wet type that already has no atmosphere override needs no atmosphere swap.
    types.atmosphere_slot(18).unwrap().store(base, Ordering::Relaxed);
    state.update(
        Some(types),
        Some(Blend { prev: 18, next: -1, interp: 0.0 }),
        &world.fx,
    );
    assert_eq!(types.atmosphere_slot(18).unwrap().load(Ordering::Relaxed), base);
    state.update(Some(types), None, &world.fx);
    assert_eq!(types.atmosphere_slot(18).unwrap().load(Ordering::Relaxed), base);
}

#[test]
fn wet_blend_releases_both_presets_and_fx_on_dry_or_disable() {
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    for stop in [Some(DRY), None] {
        state.update(
            Some(types),
            Some(Blend {
                next: 0,
                interp: 0.5,
                ..WET
            }),
            &world.fx,
        );
        assert_eq!(world.intensity(), 0.375);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.preset(18), Some(world.dry.as_ptr() as usize));
        state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
        assert_eq!(types.preset(18), types.preset(8));
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), stop, &world.fx);
        for index in [17, 18] {
            assert_eq!(types.preset(index), Some(world.dry.as_ptr() as usize));
        }
        assert_eq!(world.intensity(), -1.0);
    }
}

#[test]
fn load_rechecks_rebuilt_records_and_never_restores_into_another_table() {
    let a = World::new();
    let b = World::new();
    let mut state = State::default();
    let first = a.init();
    state.update(Some(first), Some(WET), &a.fx);
    a.init();
    state.update(Some(first), Some(WET), &a.fx);
    assert_eq!(first.preset(17), first.preset(8));
    let second = b.init();
    state.update(Some(second), Some(WET), &a.fx);
    assert_eq!(second.preset(17), second.preset(8));
    state.update(Some(second), None, &a.fx);
    assert_eq!(second.preset(17), Some(b.dry.as_ptr() as usize));
    assert_eq!(first.preset(17), first.preset(8));
    assert_eq!(a.intensity(), -1.0);
    state.update(Some(second), Some(WET), &a.fx);
    state.update(None, None, &a.fx);
    assert_eq!(a.intensity(), -1.0);
}

#[test]
fn shrunk_count_at_same_table_preserves_patch_until_recovery() {
    let world = World::new();
    let full = world.init();
    let mut state = State::default();
    // Patch index 18 at count = 19.
    state.update(Some(full), Some(Blend { prev: 18, next: -1, interp: 0.0 }), &world.fx);
    assert_eq!(full.preset(18), full.preset(8));
    assert_eq!(world.intensity(), 0.75);
    // Transiently shrunk count = 18 at the same table address hides index 18.
    let shrunk = Types::checked(full.table, 18).unwrap();
    state.update(Some(shrunk), None, &world.fx);
    assert_eq!(world.intensity(), -1.0);
    // Count recovers to 19 while disabled/in-mission: index 18 restores cleanly.
    state.update(Some(full), None, &world.fx);
    assert_eq!(full.preset(18), Some(world.dry.as_ptr() as usize));
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn transient_unavailable_table_preserves_patches_until_restore() {
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    // valid -> unavailable (None) -> same table -> off
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(world.intensity(), 0.75);
    state.update(None, Some(WET), &world.fx);
    assert_eq!(world.intensity(), -1.0);
    // Same table returns while Rain Fix is now disabled: original preset restores.
    state.update(Some(types), None, &world.fx);
    assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn new_game_owned_values_survive_release_and_wet_updates() {
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    // Pre-existing external or non-finite FX overrides are never stomped during wet weather.
    for special in [0.25f32, f32::INFINITY, f32::NAN] {
        let bits = special.to_bits();
        world.fx.store(bits, Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.fx.load(Ordering::Relaxed), bits);
        state.update(Some(types), None, &world.fx);
        assert_eq!(world.fx.load(Ordering::Relaxed), bits);
    }

    // Once the game clears its override back to -1.0, Rain Fix drives it,
    // then yields immediately if the game writes a new non-negative value mid-rain.
    world.fx.store((-1.0f32).to_bits(), Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(world.intensity(), 0.75);
    types.slot(17).unwrap().store(0, Ordering::Relaxed);
    world.fx.store(0.1f32.to_bits(), Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(world.intensity(), 0.1);
    state.update(Some(types), None, &world.fx);
    assert_eq!(types.preset(17), Some(0));
    assert_eq!(world.intensity(), 0.1);
    // Once the game resets FX back to -1.0, Rain Fix resumes cleanly.
    world.fx.store((-1.0f32).to_bits(), Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(world.intensity(), 0.75);
    state.update(Some(types), None, &world.fx);
    assert_eq!(world.intensity(), -1.0);
    assert_eq!(types.preset(17), Some(0));
}

#[test]
fn invalid_or_partial_weather_never_leaves_a_partial_patch() {
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    let bad = usize::MAX - 3;
    for index in [12, 18] {
        types.slot(index).unwrap().store(bad, Ordering::Relaxed);
        state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
        world.init();
    }
    state.update(Some(types), Some(WET), &world.fx);
    state.update(Some(types), Some(Blend { next: 19, ..WET }), &world.fx);
    assert_eq!(world.intensity(), -1.0);
    assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    world.wet[6].store(f32::NAN.to_bits(), Ordering::Relaxed);
    state.update(Some(types), Some(WET), &world.fx);
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn working_rain_is_left_in_place_and_particle_intensity_is_capped() {
    let world = World::new();
    let types = world.init();
    world.wet[6].store(1.5f32.to_bits(), Ordering::Relaxed);
    let mut state = State::default();
    state.update(Some(types), Some(Blend { prev: 8, ..WET }), &world.fx);
    assert_eq!(state.patches, [None; 2]);
    assert_eq!(world.intensity(), 1.0);
    state.update(Some(types), Some(DRY), &world.fx);
    assert_eq!(world.intensity(), -1.0);
}

#[test]
fn mission_and_cutscene_own_weather_while_forced_freeroam_stays_active() {
    use std::sync::atomic::AtomicU8;
    let mission = AtomicU8::new(0);
    let frozen = AtomicU8::new(1);
    let release_pending = AtomicU8::new(1);
    let manager = [AtomicU32::new(0), AtomicU32::new(0)];
    let mgr = AtomicUsize::new(manager.as_ptr() as usize);
    let force = AtomicU32::new(17);
    let over = AtomicU32::new(17);
    let override_type = AtomicU32::new(u32::MAX);
    let script = AtomicU32::new(17);
    let globals = WeatherGlobals {
        on_mission_flag: mission.as_ptr() as usize,
        freeze_weather: frozen.as_ptr() as usize,
        release_pending: release_pending.as_ptr() as usize,
        atmos_preset_mgr_ptr: mgr.as_ptr() as usize,
        force_type_idx: force.as_ptr() as usize,
        over_type_idx: over.as_ptr() as usize,
        override_type_idx: override_type.as_ptr() as usize,
        script_trans_prev: script.as_ptr() as usize,
        script_trans_next: script.as_ptr() as usize,
        ..supported(IMAGE).unwrap().globals
    };
    let site = Site {
        base: 0,
        globals,
        default_on: false,
    };
    // Trainer/player forced weather + freeze in free roam must NOT disable Rain Fix.
    assert!(!site.mission_or_cutscene());
    assert_eq!(
        site.active_blend(),
        Blend {
            prev: 17,
            next: -1,
            interp: 0.0,
        }
    );
    // Override takes precedence over force.
    override_type.store(18, Ordering::Relaxed);
    assert_eq!(
        site.active_blend(),
        Blend {
            prev: 18,
            next: -1,
            interp: 0.0,
        }
    );
    // End-to-end: forced regional wet type gets patched and drives FX override.
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    state.update(Some(types), Some(site.active_blend()), &world.fx);
    assert_eq!(types.preset(18), types.preset(8));
    assert_eq!(world.intensity(), 0.75);

    // Mission flag and cutscene atmosphere manager DO yield ownership.
    mission.store(1, Ordering::Relaxed);
    assert!(site.mission_or_cutscene());
    mission.store(0, Ordering::Relaxed);
    assert!(!site.mission_or_cutscene());

    manager[1].store(1, Ordering::Relaxed);
    assert!(site.mission_or_cutscene());
    manager[1].store(0, Ordering::Relaxed);
    assert!(!site.mission_or_cutscene());

    mgr.store(usize::MAX - 3, Ordering::Relaxed);
    assert!(site.mission_or_cutscene());
}

#[test]
fn shrink_and_blend_change_with_two_owned_patches_restores_in_bounds_slot() {
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    let orig_17 = types.preset(17);
    let orig_18 = types.preset(18);
    assert_ne!(orig_17, types.preset(8));
    assert_ne!(orig_18, types.preset(8));

    // Acquire two owned patches simultaneously: index 17 and index 18.
    state.update(
        Some(types),
        Some(Blend { prev: 17, next: 18, interp: 0.5 }),
        &world.fx,
    );
    assert_eq!(types.preset(17), types.preset(8));
    assert_eq!(types.preset(18), types.preset(8));

    // Same tick: table shrinks to hide index 18 while blend changes to keep
    // only index 17 wanted. Index 17 must be restored before bailing out,
    // and index 18 must remain tracked until the count recovers.
    let shrunk = Types { count: 18, ..types };
    state.update(
        Some(shrunk),
        Some(Blend { prev: 17, next: -1, interp: 0.0 }),
        &world.fx,
    );
    assert_eq!(types.preset(17), orig_17);
    assert_eq!(types.preset(18), types.preset(8));
    assert_eq!(world.intensity(), -1.0);

    // Once count recovers and weather clears, index 18 is restored too.
    state.update(
        Some(types),
        Some(Blend { prev: 0, next: -1, interp: 0.0 }),
        &world.fx,
    );
    assert_eq!(types.preset(17), orig_17);
    assert_eq!(types.preset(18), orig_18);
}

#[test]
fn all_region_probes_use_the_counted_call_site() {
    let calls = include_str!("../rain.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("fn VirtualQuery"))
        .map(|line| line.matches(concat!("VirtualQuery", "(")).count())
        .sum::<usize>();
    assert_eq!(calls, 1);
}

fn weather_site() -> (Vec<u64>, Site) {
    // Back just the span between the first and last fixed RVAs. Keep the
    // installed SITE and process-wide settings untouched during tests.
    let mut image = vec![0u64; (INTERP - RAIN_FX_OVERRIDE) / 8 + 1];
    let site = Site {
        base: image.as_mut_ptr() as usize - RAIN_FX_OVERRIDE,
        globals: WeatherGlobals {
            on_mission_flag: RAIN_FX_OVERRIDE + 4,
            atmos_preset_mgr_ptr: RAIN_FX_OVERRIDE + 8,
            force_type_idx: RAIN_FX_OVERRIDE + 16,
            override_type_idx: RAIN_FX_OVERRIDE + 20,
            ..supported(IMAGE).unwrap().globals
        },
        default_on: true,
    };
    // SAFETY: aligned, disjoint fields in image.
    let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
    field(WEATHER_TYPE_COUNT).store(19, Ordering::Relaxed);
    field(site.globals.force_type_idx).store(u32::MAX, Ordering::Relaxed);
    field(site.globals.override_type_idx).store(u32::MAX, Ordering::Relaxed);
    field(RAIN_FX_OVERRIDE).store((-1.0f32).to_bits(), Ordering::Relaxed);
    (image, site)
}

#[test]
fn disabled_wet_weather_logs_once_only_for_missing_free_roam_rain() {
    use std::sync::Arc;
    use tracing::{Event, Level, Metadata, Subscriber, span};

    struct CountInfo(Arc<AtomicUsize>);
    impl Subscriber for CountInfo {
        fn enabled(&self, meta: &Metadata<'_>) -> bool {
            *meta.level() == Level::INFO
        }
        fn event(&self, event: &Event<'_>) {
            event.record(
                &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                    if field.name() == "message"
                        && format!("{value:?}").contains("rain fix: disabled")
                    {
                        self.0.fetch_add(1, Ordering::Relaxed);
                    }
                },
            );
        }
        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }
        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}
    }

    let count = Arc::new(AtomicUsize::new(0));
    // While only one subscriber exists, an event first reached by another
    // test's thread, which has none, is switched off for every thread.
    let _second = tracing::Dispatch::new(CountInfo(Arc::default()));
    let _guard = tracing::subscriber::set_default(CountInfo(count.clone()));
    let (_image, site) = weather_site();
    let world = World::new();
    let types = world.init();
    let mut state = State::default();
    let manager = [AtomicU32::new(0), AtomicU32::new(0)];
    // SAFETY: the image, weather table and manager stay live for all ticks.
    let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
    unsafe {
        ((site.base + WEATHER_TYPES_PTR) as *mut usize).write(types.table);
        ((site.base + site.globals.atmos_preset_mgr_ptr) as *mut usize)
            .write(manager.as_ptr() as usize);
    }
    let tick = |state: &mut State, enabled| unsafe { tick_at(&site, state, enabled) };
    field(NEXT_TYPE_IDX).store(17, Ordering::Relaxed);
    tick(&mut state, false); // The wet record has zero weight.
    field(INTERP).store(0.5f32.to_bits(), Ordering::Relaxed);
    for owner in [field(site.globals.on_mission_flag), &manager[1]] {
        owner.store(1, Ordering::Relaxed);
        tick(&mut state, false);
        owner.store(0, Ordering::Relaxed);
    }
    world.dry[PRESET_RAIN / 4].store(0.5f32.to_bits(), Ordering::Relaxed);
    tick(&mut state, false);
    world.dry[PRESET_RAIN / 4].store(0, Ordering::Relaxed);
    assert_eq!(count.load(Ordering::Relaxed), 0);
    tick(&mut state, false);
    assert_eq!(count.load(Ordering::Relaxed), 1);
    tick(&mut state, false);
    tick(&mut state, true);
    tick(&mut state, false);
    assert_eq!(count.load(Ordering::Relaxed), 1);
    assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
}

#[test]
fn weather_ticks_probe_only_on_warmup_and_root_changes() {
    let world = World::new();
    let replacement = World::new();
    let table = world.init().table;
    let other_table = replacement.init().table;
    let managers = [const { [const { AtomicU32::new(0) }; 2] }; 2];
    let mgr = managers[0].as_ptr() as usize;
    let other_mgr = managers[1].as_ptr() as usize;
    let mut state = State::default();
    let (_image, site) = weather_site();
    // SAFETY: aligned, disjoint fields in the live test image.
    let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
    let mut run = |table: usize, manager: usize, prev: u32, next: u32, interp: f32, expected: f32| {
        field(PREV_TYPE_IDX).store(prev, Ordering::Relaxed);
        field(NEXT_TYPE_IDX).store(next, Ordering::Relaxed);
        field(INTERP).store(interp.to_bits(), Ordering::Relaxed);
        REGION_PROBES.set(0);
        unsafe {
            ((site.base + WEATHER_TYPES_PTR) as *mut usize).write(table);
            ((site.base + site.globals.atmos_preset_mgr_ptr) as *mut usize).write(manager);
            tick_at(&site, &mut state, true);
        }
        assert_eq!(field(RAIN_FX_OVERRIDE).load(Ordering::Relaxed), expected.to_bits());
        REGION_PROBES.get()
    };
    assert!(run(table, mgr, 17, 18, 0.5, 0.75) > 0);
    for _ in 0..32 {
        assert_eq!(run(table, mgr, 17, 18, 0.25, 0.75), 0);
        assert_eq!(run(table, mgr, 18, 0, 0.5, 0.375), 0);
        assert_eq!(run(table, mgr, 0, u32::MAX, 0.0, -1.0), 0);
        assert_eq!(run(table, mgr, 0, 17, 0.75, 0.5625), 0);
    }
    // Changing either root independently must invalidate even when the
    // new address lies inside an already cached region.
    for (table, manager) in [(other_table, mgr), (other_table, other_mgr), (other_table, 0), (other_table, mgr)] {
        assert!(run(table, manager, 17, 18, 0.5, 0.75) > 0);
        assert_eq!(run(table, manager, 17, 18, 0.5, 0.75), 0);
    }
    assert!(run(0, mgr, 17, 18, 0.5, -1.0) > 0);
    assert_eq!(run(0, 0, 17, 18, 0.5, -1.0), 0);
    assert!(run(other_table, mgr, 17, 18, 0.5, 0.75) > 0);
    assert_eq!(run(other_table, mgr, 17, 18, 0.5, 0.75), 0);

    // Keep both roots warm while ownership changes and patches are restored.
    let tick = |state: &mut State, enabled| {
        REGION_PROBES.set(0);
        // SAFETY: same live image, table and manager as above.
        unsafe { tick_at(&site, state, enabled) };
        assert_eq!(REGION_PROBES.get(), 0);
    };
    for owner in [field(site.globals.on_mission_flag), &managers[0][1]] {
        assert!(state.patches.iter().any(Option::is_some));
        owner.store(1, Ordering::Relaxed);
        for _ in 0..8 {
            tick(&mut state, true);
            assert_eq!(state.patches, [None; 2]);
            assert!(state.fx.is_none());
        }
        owner.store(0, Ordering::Relaxed);
        tick(&mut state, true);
    }

    // A temporarily hidden slot prevents the disabled fast path from
    // skipping the tick. Keep retrying, then restore it on count recovery.
    field(WEATHER_TYPE_COUNT).store(18, Ordering::Relaxed);
    for _ in 0..8 {
        tick(&mut state, false);
        assert!(state.patches.iter().flatten().any(|p| p.index == 18));
        assert!(state.fx.is_none());
    }
    field(WEATHER_TYPE_COUNT).store(19, Ordering::Relaxed);
    tick(&mut state, false);
    assert_eq!(state.patches, [None; 2]);
}

#[test]
fn mapped_cache_rechecks_permissions_and_cleared_regions() {
    let world = World::new();
    let types = world.init();
    REGION_PROBES.set(0);
    // Read-only cached region must not satisfy a write=true request without probing.
    let mut cache = MappedCache::new();
    cache.record(MappedRegion {
        base: types.table,
        end: types.table + 0x1000,
        writable: false,
    });
    assert!(cache.check(types.table, 8, false));
    assert_eq!(REGION_PROBES.get(), 0);
    assert!(cache.check(types.table, 8, true));
    assert_eq!(REGION_PROBES.get(), 1);

    // Invalid/unmapped addresses are never cached.
    assert!(!cache.check(0, 4, false));
    assert!(!cache.check(usize::MAX - 3, 4, false));

    // Clearing forces a fresh probe.
    let before_clear = REGION_PROBES.get();
    cache.clear();
    assert!(cache.check(types.table, 8, true));
    assert_eq!(REGION_PROBES.get(), before_clear + 1);
}
