use super::{
    AT, AtomicUsize, Duration, FREEROAM_TIMEOUT_SEC, HeldType, Hold, HoldWatch, IDLE_SCRIPT_SEC, Instant, KINDS,
    MAX_SUBSEASONS, MAX_WEATHER_TYPES, Note, Ordering, POST_MISSION_GRACE_SEC, POST_SAVE_GRACE_SEC,
    RuntimeSeasonMap, SET_AGAIN_WINDOW, STANDS_STILL_SEC, STORY_AFTER_MISSION_SEC, STORY_SEC, WeatherLog, held_by,
    hhmm, install_all_atomic, is_everyday, overtime_will_complete, parse_enabled, record_kind,
    should_fallback_unmapped_handoff, should_preserve_overtime_as_persist, should_reset_overrides_run,
    should_sync_season, watchdog_policy,
};

/// Weather fixes default ON when unset; explicit 0/off/false/no disables them.
#[test]
fn weather_fix_defaults_on_and_allows_opt_out() {
    assert!(parse_enabled(None));
    assert!(parse_enabled(Some("")));
    assert!(parse_enabled(Some("1")));
    assert!(parse_enabled(Some(" 1 ")));
    assert!(parse_enabled(Some("true")));
    assert!(parse_enabled(Some("classic")));
    assert!(!parse_enabled(Some("0")));
    assert!(!parse_enabled(Some("off")));
    assert!(!parse_enabled(Some("OFF")));
    assert!(!parse_enabled(Some("false")));
}

/// If any detour fails mid-install, every previously placed patch/detour
/// must be rolled back verbatim, every trampoline pointer cleared, and `AT`
/// left unset.
#[test]
fn partial_detour_failure_rolls_back_all_sites_and_leaves_at_unset() {
    let w = larp_game::hooks::hooks("b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93")
        .and_then(|h| h.weather)
        .expect("weather hook table");
    let origs: [AtomicUsize; 10] = std::array::from_fn(|_| AtomicUsize::new(0));
    let detours = [
        ("clear_weather_persist", w.clear_weather_persist, 1, &origs[0]),
        ("reset_weather_overrides", w.reset_weather_overrides, 2, &origs[1]),
        ("find_weather_in_season", w.find_weather_in_season, 3, &origs[2]),
        ("handoff_to_dynamic", w.handoff_to_dynamic, 4, &origs[3]),
        ("eval_offset_hours", w.eval_offset_hours, 5, &origs[4]),
        ("get_prev_day_pattern", w.get_prev_day_pattern, 6, &origs[5]),
        ("update_dynamic", w.update_dynamic, 7, &origs[6]),
        ("update_overtime", w.update_overtime, 8, &origs[7]),
        ("weather_clock_save", w.weather_clock_save, 9, &origs[8]),
        ("weather_clock_load", w.weather_clock_load, 10, &origs[9]),
    ];

    let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
        std::cell::RefCell::new(std::collections::BTreeMap::new());
    let mut detour_calls = 0usize;
    let result = install_all_atomic(
        w,
        0x1000_0000,
        &detours,
        |addr, _old, new| {
            patched.borrow_mut().insert(addr, new.to_vec());
            Ok(())
        },
        |addr, entry, _rip_rel, _hook, orig| {
            detour_calls += 1;
            if detour_calls == 4 {
                return Err("injected failure on detour #4".to_owned());
            }
            patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
            orig.store(0xDEAD_0000 + detour_calls, Ordering::Release);
            Ok(())
        },
        |addr, orig_bytes| {
            patched.borrow_mut().insert(addr, orig_bytes.to_vec());
        },
    );

    assert!(result.is_err(), "injected failure must fail installation");
    assert!(AT.get().is_none(), "AT must stay unset on failed install");
    let patched = patched.borrow();
    // Byte patch and detours #1..#3 must all have been restored to original bytes.
    assert_eq!(patched.get(&(0x1000_0000 + w.overtime_persist_patch.rva)).map(Vec::as_slice), Some(w.overtime_persist_patch.old));
    assert_eq!(patched.get(&(0x1000_0000 + w.clear_weather_persist.rva)).map(Vec::as_slice), Some(w.clear_weather_persist.entry));
    assert_eq!(patched.get(&(0x1000_0000 + w.reset_weather_overrides.rva)).map(Vec::as_slice), Some(w.reset_weather_overrides.entry));
    assert_eq!(patched.get(&(0x1000_0000 + w.find_weather_in_season.rva)).map(Vec::as_slice), Some(w.find_weather_in_season.entry));
    for orig in &origs {
        assert_eq!(orig.load(Ordering::Acquire), 0, "all trampoline pointers must be cleared on rollback");
    }
}

/// Scripted hurricane/mission overtime transitions started with `bPersist=0`
/// must be promoted back to persistent on completion unless explicitly cleared.
#[test]
fn hurricane_and_mission_overtime_preserved_unless_explicitly_cleared() {
    // Active mission with bPersist=0 (Fix 1) preserves even seasonal weather.
    assert!(should_preserve_overtime_as_persist(1, 0, 0, 0, 12, false, false));
    // Active atmosphere preset preserves hurricane weather even if on_mission == 0.
    assert!(should_preserve_overtime_as_persist(0, 1, 0, 0, 42, true, false));
    // Scripted-only non-seasonal weather (e.g. hurricane) is preserved even outside mission flag.
    assert!(should_preserve_overtime_as_persist(0, 0, 0, 0, 42, true, false));
    // Explicit CLEAR_WEATHER_TYPE_PERSIST mid-overtime always wins.
    assert!(!should_preserve_overtime_as_persist(1, 1, 0, 0, 42, true, true));
    // Release Stage-2 transitions (`rel_pending == 1`) or already-persistent transitions stay untouched.
    assert!(!should_preserve_overtime_as_persist(1, 0, 1, 0, 42, true, false));
    assert!(!should_preserve_overtime_as_persist(1, 0, 0, 1, 42, true, false));
    // Normal free-roam seasonal overtime with bPersist=0 is NOT forced persistent.
    assert!(!should_preserve_overtime_as_persist(0, 0, 0, 0, 5, false, false));
}

#[test]
fn overtime_completion_matches_title_threshold() {
    assert!(!overtime_will_complete(1000.0, 5000.0, 0.016));
    assert!(overtime_will_complete(16.0, 5000.0, 0.016));
    assert!(overtime_will_complete(10.0, 5000.0, 0.016));
    assert!(overtime_will_complete(0.0, 1.0, 0.0));
}

/// Unmapped `handoff_to_dynamic(type_idx, 0)` (called by Atmosphere Preset Manager
/// before applying a preset) must never spawn a rogue 45 s sunny overtime during
/// missions, presets, or scripted-only hurricane weather.
#[test]
fn handoff_fallback_respects_missions_presets_and_scripted_weather() {
    assert!(should_fallback_unmapped_handoff(0, 7, -1, 0, 0, false));
    assert!(!should_fallback_unmapped_handoff(0, 7, -1, 1, 0, false));
    assert!(!should_fallback_unmapped_handoff(0, 7, -1, 0, 2, false));
    assert!(!should_fallback_unmapped_handoff(0, 42, -1, 0, 0, true));
    assert!(!should_fallback_unmapped_handoff(1, 7, -1, 0, 0, false));
    assert!(!should_fallback_unmapped_handoff(0, -1, -1, 0, 0, false));
    assert!(!should_fallback_unmapped_handoff(0, 7, 3, 0, 0, false));
}

/// `_RESET_WEATHER_OVERRIDES` (Fix 5) skips clearing during active missions or presets.
#[test]
fn reset_overrides_skips_active_mission_or_preset() {
    assert!(should_reset_overrides_run(0, 0));
    assert!(!should_reset_overrides_run(1, 0));
    assert!(!should_reset_overrides_run(0, 1));
}

/// Season sync (Fix 6) skips special non-seasonal cycle sets (`cur_ci >= 4`) and
/// explicit weather overrides (`override_type >= 0`).
#[test]
fn season_sync_guards_special_cycles_and_overrides() {
    assert!(should_sync_season(1, -1, 0, 0, -1, 0, -1, false));
    assert!(!should_sync_season(4, -1, 0, 0, -1, 0, -1, false));
    assert!(!should_sync_season(1, 15, 0, 0, -1, 0, -1, false));
    assert!(!should_sync_season(1, -1, 1, 0, -1, 0, -1, false));
    assert!(!should_sync_season(1, -1, 0, 1, -1, 0, -1, false));
    assert!(!should_sync_season(1, -1, 0, 0, 3, 0, -1, false));
    assert!(!should_sync_season(1, -1, 0, 0, -1, 1, -1, false));
    assert!(!should_sync_season(1, -1, 0, 0, -1, 0, 4, false));
    assert!(!should_sync_season(1, -1, 0, 0, -1, 0, -1, true));
}

fn lock(force: i32) -> Hold {
    Hold { force, ..Hold::NONE }
}

/// The limit for a lock on a type of this sort in free roam, by how long ago a mission ended
/// (and whether the lock was there then) and whether the game was saved just now.
fn limit(held: HeldType, recent_mission: bool, there: bool, recent_save: bool, limits: bool) -> Option<f32> {
    watchdog_policy(1, 0, 0, false, &lock(42), held, recent_mission, there, recent_save, limits).map(|l| l.0)
}

/// Watchdog (Fix 7) never touches a hold that has an owner, or no hold at all.
#[test]
fn watchdog_leaves_owned_weather_alone() {
    for limits in [false, true] {
        let policy = |ci, mission, presets, in_flight, hold: &Hold| {
            watchdog_policy(ci, mission, presets, in_flight, hold, HeldType::Seasonal, true, true, true, limits)
        };
        assert!(policy(1, 0, 0, false, &lock(5)).is_some());
        assert_eq!(policy(1, 1, 0, false, &lock(5)), None);
        assert_eq!(policy(1, 0, 1, false, &lock(5)), None);
        assert_eq!(policy(4, 0, 0, false, &lock(5)), None);
        assert_eq!(policy(1, 0, 0, true, &lock(5)), None);
        assert_eq!(policy(1, 0, 0, false, &Hold::NONE), None);
    }
}

/// Seasonal locks keep the short timers; no other lock lasts for ever any more.
#[test]
fn every_lock_ends_some_time_in_free_roam() {
    use HeldType::{Everyday, Seasonal, Story};
    for limits in [false, true] {
        assert_eq!(limit(Seasonal, true, false, false, limits), Some(POST_MISSION_GRACE_SEC));
        assert_eq!(limit(Seasonal, false, false, true, limits), Some(POST_SAVE_GRACE_SEC));
        assert_eq!(limit(Seasonal, false, false, false, limits), Some(FREEROAM_TIMEOUT_SEC));
        // A change that the mission started and that ended after it locks its type as well.
        assert_eq!(limit(Everyday, true, false, false, limits), Some(POST_MISSION_GRACE_SEC));
    }
    assert_eq!(limit(Everyday, false, false, false, true), Some(IDLE_SCRIPT_SEC));
    assert_eq!(limit(Everyday, false, false, true, true), Some(IDLE_SCRIPT_SEC));
    // Left by a mission however long ago (the game was paused in between).
    assert_eq!(limit(Everyday, false, true, false, true), Some(POST_MISSION_GRACE_SEC));
    // The story's storm is not cut after 15 seconds, and does not stay for ever either.
    assert_eq!(limit(Story, true, true, false, true), Some(STORY_AFTER_MISSION_SEC));
    assert_eq!(limit(Story, false, true, false, true), Some(STORY_AFTER_MISSION_SEC));
    assert_eq!(limit(Story, true, false, false, true), Some(STORY_SEC));
    assert_eq!(limit(Story, false, false, false, true), Some(STORY_SEC));
    // As up to 0.5.2.
    assert_eq!(limit(Everyday, false, true, true, false), None);
    assert_eq!(limit(Story, false, true, false, false), None);
    assert_eq!(limit(Story, true, false, false, false), Some(POST_MISSION_GRACE_SEC));
}

#[test]
fn overrides_and_blends_get_the_longer_limit() {
    let policy = |hold: Hold, held, recent_mission| {
        watchdog_policy(1, 0, 0, false, &hold, held, recent_mission, false, false, true).map(|l| l.0)
    };
    let over = Hold { override_type: 3, ..Hold::NONE };
    let blend = Hold { blend: Some((3, 4, 0)), ..lock(5) };
    assert_eq!(policy(over, HeldType::Seasonal, true), Some(IDLE_SCRIPT_SEC));
    assert_eq!(policy(blend, HeldType::Seasonal, false), Some(IDLE_SCRIPT_SEC));
    assert_eq!(policy(over, HeldType::Story, false), Some(STORY_SEC));
}

#[test]
fn a_hold_counts_only_while_it_stands_and_the_clock_runs() {
    let now = Instant::now();
    let mut watch = HoldWatch::default();
    let tick = |watch: &mut HoldWatch, hold: Hold, limit, running| {
        watch.see(hold, now);
        watch.outlasted(limit, running, 1.0)
    };
    for _ in 0..9 {
        assert!(!tick(&mut watch, lock(5), Some(10.0), true));
    }
    assert!(!tick(&mut watch, lock(5), Some(10.0), false), "a stopped clock does not count");
    assert!(!tick(&mut watch, lock(6), Some(10.0), true), "another type starts anew");
    for _ in 0..8 {
        assert!(!tick(&mut watch, lock(6), Some(10.0), true));
    }
    assert!(!tick(&mut watch, lock(6), None, true), "an owner starts it anew");
    for _ in 0..9 {
        assert!(!tick(&mut watch, lock(6), Some(10.0), true));
    }
    assert!(tick(&mut watch, lock(6), Some(10.0), true));
    // A blend that a script moves never stands.
    for i in 0..50 {
        let hold = Hold { blend: Some((3, 4, i)), ..Hold::NONE };
        assert!(!tick(&mut watch, hold, Some(2.0), true));
    }
}

#[test]
fn a_running_script_keeps_its_weather() {
    let start = Instant::now();
    let at = |sec| start + Duration::from_secs(sec);
    let mut watch = HoldWatch::default();
    watch.see(lock(5), at(0));
    assert!(watch.outlasted(Some(1.0), true, 1.0));
    // Not gone: no script set it again, and it counts anew.
    watch.see(lock(5), at(1));
    assert!(watch.kept.is_none() && watch.outlasted(Some(1.0), true, 1.0));
    watch.let_go(at(1));
    // Set again a second later: it has an owner after all.
    watch.see(Hold::NONE, at(1));
    watch.see(lock(5), at(2));
    assert!(watch.kept.is_some());
    for sec in 2..60 {
        watch.see(lock(5), at(sec));
        assert!(!watch.outlasted(Some(1.0), true, 1.0));
    }
    // The script has ended: the next lock of the same type counts again.
    let gone = 60 + SET_AGAIN_WINDOW.as_secs();
    watch.see(Hold::NONE, at(gone));
    assert!(watch.kept.is_none());
    watch.see(lock(5), at(gone + 1));
    assert!(watch.outlasted(Some(1.0), true, 1.0));
    watch.let_go(at(gone + 1));
    // One that comes much later is a new one.
    watch.see(Hold::NONE, at(gone + 2));
    watch.see(lock(5), at(gone + 1) + SET_AGAIN_WINDOW);
    assert!(watch.kept.is_none());
}

#[test]
fn a_hold_set_after_the_mission_is_not_left_by_it() {
    let start = Instant::now();
    let end = start + Duration::from_secs(5);
    let mut watch = HoldWatch::default();
    assert!(!watch.there_at(Some(end)), "nothing holds the weather");
    watch.see(lock(11), start);
    assert!(watch.there_at(Some(end)) && !watch.there_at(None));
    watch.see(lock(11), end + Duration::from_secs(1));
    assert!(watch.there_at(Some(end)), "it was there before");
    watch.see(lock(12), end + Duration::from_secs(1));
    assert!(!watch.there_at(Some(end)));
}

#[test]
fn ordinary_weather_is_known_and_the_rest_is_the_storys() {
    fn joaat(name: &str) -> u32 {
        let mut h = name.bytes().fold(0u32, |h, b| {
            let h = h.wrapping_add(u32::from(b));
            let h = h.wrapping_add(h << 10);
            h ^ (h >> 6)
        });
        h = h.wrapping_add(h << 3);
        h ^= h >> 11;
        h.wrapping_add(h << 15)
    }
    // The title's 17 base types in their order, by name.
    let base = [
        "highpressure", "sunny", "misty", "fog", "clouds", "overcast", "dark_overcast", "drizzle", "rain",
        "thunder", "thunderstorm", "hurricane", "shower", "hail", "sandstorm", "clear", "am_overcast_light",
    ];
    for name in base {
        let story = matches!(name, "hurricane" | "hail" | "sandstorm");
        assert!(KINDS.iter().any(|k| k.0 == joaat(name)), "{name} is not known");
        assert_eq!(is_everyday(joaat(name)), !story, "{name}");
    }
    for kind in [0x320D_0951, 0x6515_D1FA, 0, 0xDEAD_BEEF] {
        assert!(!is_everyday(kind), "{kind:#x}");
    }
    for (i, a) in KINDS.iter().enumerate() {
        assert!(KINDS[..i].iter().all(|b| a.0 != b.0), "{} twice", a.1);
    }
}

#[test]
fn a_types_kind_is_read_without_trusting_the_table() {
    let sunny = 0x614A_1F91_u32;
    let mut record = [0u64; 7];
    record[0] = 0x0123_4567;
    let at = |r: &[u64; 7]| r.as_ptr() as usize;
    assert_eq!(record_kind(at(&record), true), Some(0x0123_4567), "a base type is its own kind");
    assert_eq!(record_kind(at(&record), false), None, "not filled in yet");
    record[6] = &raw const sunny as u64;
    assert_eq!(record_kind(at(&record), true), Some(sunny));
    assert_eq!(record_kind(at(&record), false), Some(sunny));
    // Pointers that lead nowhere: the first page, and above the user's half.
    for stale in [0x10, 0xFFFF_8000_0000_0000] {
        record[6] = stale;
        assert_eq!(record_kind(at(&record), true), None);
    }
    assert_eq!(record_kind(0x1000, true), None, "the table itself is gone");
}

#[test]
fn the_log_names_changes_and_long_standstills() {
    let mut log = WeatherLog::default();
    assert_eq!(log.step(7, true, 1.0), None);
    assert_eq!(log.step(7, true, 1.0), None);
    assert_eq!(log.step(7, true, 1.0), Some(Note::Changed { from: None, stood: 3.0 }));
    // A flicker is no change.
    assert_eq!(log.step(8, true, 2.0), None);
    assert_eq!(log.step(7, true, 1.0), None);
    assert_eq!(log.step(8, true, 2.0), None);
    assert_eq!(log.step(8, false, 1.0), Some(Note::Changed { from: Some(7), stood: 6.0 }));
    // Then at 20, 40, 80 minutes.
    let mut noted = Vec::new();
    for min in 1..=100 {
        if let Some(note) = log.step(8, min > 15, 60.0) {
            noted.push(note);
        }
    }
    let still = |stood, roamed| Note::StandsStill { stood, roamed };
    assert_eq!(noted, [still(STANDS_STILL_SEC, 300.0), still(2400.0, 1500.0), still(4800.0, 3900.0)]);
}

#[test]
fn the_log_says_what_holds_the_weather() {
    assert_eq!(held_by(&Hold::NONE, -1, 0, false), "the schedule");
    let hold = Hold { force: 1, frozen: 1, override_type: 3, blend: Some((4, 5, 0)) };
    assert_eq!(
        held_by(&hold, 8, 0, true),
        "a script's lock on #1, a script's freeze, a script's override with #3, a script's blend of #4 and #5, \
         a timed change to #8, a wait for the schedule to catch up"
    );
    assert_eq!(held_by(&Hold::NONE, 8, 1, false), "the way back to the schedule over #8");
    assert_eq!([hhmm(0.0), hhmm(0.5), hhmm(0.77), hhmm(1.0)], ["00:00", "12:00", "18:29", "24:00"]);
}

#[test]
fn season_map_distinguishes_seasonal_and_scripted_only_weather() {
    let mut map = RuntimeSeasonMap {
        b_to_a: [-1; MAX_WEATHER_TYPES],
        a_to_b: [[-1; MAX_SUBSEASONS]; MAX_WEATHER_TYPES],
        in_schedule: [false; MAX_WEATHER_TYPES],
        any_populated: false,
    };
    // Unpopulated map never falsely flags weather as scripted-only.
    assert!(!map.is_scripted_only_weather(42));
    map.in_schedule[3] = true;
    map.any_populated = true;
    assert!(!map.is_scripted_only_weather(3));
    assert!(map.is_scripted_only_weather(42));
    assert!(!map.is_scripted_only_weather(-1));
    assert!(!map.is_scripted_only_weather(MAX_WEATHER_TYPES as i32));
}
