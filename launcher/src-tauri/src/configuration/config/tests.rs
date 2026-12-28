#[test]
fn a_switched_off_replacement_is_no_folder() {
    use super::*;
    for off in ["", "0", "off", "OFF"] {
        assert_eq!(shader_replace_folder(Some(off.into())), PathBuf::new(), "{off}");
    }
    assert_eq!(shader_replace_folder(None), PathBuf::new());
    assert_eq!(shader_replace_folder(Some(r"D:\shaders".into())), PathBuf::from(r"D:\shaders"));
}

#[test]
fn inherited_series_s_moves_to_series_x_once_on_roomy_cards() {
    use super::*;
    let mut old: Config = serde_json::from_str(r#"{"launch":{"console":"series-s"}}"#).unwrap();
    assert!(!old.launch.console_reviewed);
    assert!(review_console(&mut old.launch, 12 << 30));
    // 8 and 10 GB cards keep Series S.
    let mut ten: Config = serde_json::from_str(r#"{"launch":{"console":"series-s"}}"#).unwrap();
    assert!(!review_console(&mut ten.launch, 10 << 30));
    assert_eq!((old.launch.console.as_str(), old.launch.console_reviewed), ("series-x", true));
    // An 8 GB card keeps Series S.
    let mut small: Config = serde_json::from_str(r#"{"launch":{"console":"series-s"}}"#).unwrap();
    assert!(!review_console(&mut small.launch, 8 << 30));
    assert_eq!(small.launch.console, "series-s");
    // A later explicit Series S survives a save and reload.
    old.launch.console = "series-s".into();
    let reloaded: Config = serde_json::from_str(&serde_json::to_string(&old).unwrap()).unwrap();
    assert!(reloaded.launch.console_reviewed);
    assert_eq!(reloaded.launch.console, "series-s");
}

use super::*;

#[test]
fn bias_and_preparation_round_trip_old_and_new_profiles() {
    let mut cfg = Config::default();
    assert_eq!(cfg.launch.prepare_mode, "fast");
    assert_eq!(cfg.launch.mip_bias_value(), "stable");
    for (input, expected) in [
        ("null", "stable"),
        ("-0.6", "-0.6"),
        (r#""0.75""#, "0.75"),
        (r#""auto-soft""#, "auto-soft"),
        (r#""off""#, "off"),
        (r#""auto""#, "auto"),
    ] {
        cfg = serde_json::from_str(&format!(r#"{{"launch":{{"mipBias":{input}}}}}"#)).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.launch.mip_bias_value(), expected);
        assert_eq!(
            serde_json::to_value(&cfg).unwrap()["launch"]["mipBias"],
            expected
        );
    }
    for (mode, preset) in [("fast", "N"), ("balanced", "O"), ("full", "default")] {
        cfg.launch.prepare_mode = mode.into();
        cfg.launch.dlss_preset = preset.into();
        cfg.validate().unwrap();
        assert_eq!(
            serde_json::from_value::<Config>(serde_json::to_value(&cfg).unwrap()).unwrap(),
            cfg
        );
    }
    cfg.launch.prepare_mode = "other".into();
    assert!(cfg.validate().is_err());
    for invalid in ["NaN", "inf", "1e80", "unknown"] {
        let cfg: Config =
            serde_json::from_value(serde_json::json!({"launch":{"mipBias":invalid}})).unwrap();
        assert!(cfg.validate().is_err());
    }
}

#[test]
fn quad_prewarm_respects_memory_and_explicit_preferences() {
    assert!(!prewarm_for_ram(0));
    assert!(!prewarm_for_ram(24 << 30));
    assert!(!prewarm_for_ram(32 << 30));
    assert!(!prewarm_for_ram((40 << 30) - 1));
    assert!(prewarm_for_ram(40 << 30));
    assert!(prewarm_for_ram(64 << 30));
    for enabled in [true, false] {
        let cfg: Config =
            serde_json::from_value(serde_json::json!({"launch":{"quadPrewarm":enabled}}))
                .unwrap();
        assert_eq!(cfg.launch.quad_prewarm, enabled);
    }
}

#[test]
fn inherited_quad_prewarm_follows_the_ram_threshold_once() {
    // A 0.4.0 profile on 32 GiB: prewarm saved on, no review marker.
    let mut old: Config =
        serde_json::from_str(r#"{"launch":{"quadPrewarm":true}}"#).unwrap();
    assert!(!old.launch.prewarm_reviewed);
    assert!(review_prewarm(&mut old.launch, 32 << 30));
    assert_eq!((old.launch.quad_prewarm, old.launch.prewarm_reviewed), (false, true));
    // 64 GiB keeps it on; an off profile there gets the new default once.
    let mut big: Config =
        serde_json::from_str(r#"{"launch":{"quadPrewarm":true}}"#).unwrap();
    assert!(!review_prewarm(&mut big.launch, 64 << 30));
    assert!(big.launch.quad_prewarm);
    // New profiles are reviewed already: a later explicit choice is kept.
    let new = LaunchOptions::default();
    assert!(new.prewarm_reviewed);
    let saved = serde_json::to_string(&Config::default()).unwrap();
    assert!(saved.contains("\"prewarmReviewed\":true"));
}

#[test]
fn weather_fix_defaults_on_for_new_profiles() {
    let new = LaunchOptions::default();
    assert!(new.weather_fix);
    assert!(new.weather_fix_reviewed);
    let saved = serde_json::to_string(&Config::default()).unwrap();
    assert!(saved.contains("\"weatherFix\":true"));
    assert!(saved.contains("\"weatherFixReviewed\":true"));
    // A file without the key gets the new default.
    let cfg: Config = serde_json::from_str(r#"{"launch":{}}"#).unwrap();
    assert!(cfg.launch.weather_fix);
}

#[test]
fn inherited_weather_fix_off_turns_on_once() {
    // A 0.4.3 profile: weatherFix saved off by default, no review marker.
    let mut old: Config =
        serde_json::from_str(r#"{"launch":{"weatherFix":false}}"#).unwrap();
    assert!(!old.launch.weather_fix_reviewed);
    assert!(review_weather_fix(&mut old.launch));
    assert_eq!((old.launch.weather_fix, old.launch.weather_fix_reviewed), (true, true));
    // An opted-in 0.4.3 profile stays on and is marked reviewed.
    let mut on: Config =
        serde_json::from_str(r#"{"launch":{"weatherFix":true}}"#).unwrap();
    assert!(!review_weather_fix(&mut on.launch));
    assert!(on.launch.weather_fix && on.launch.weather_fix_reviewed);
    // A later explicit choice to turn it off survives a save and reload.
    old.launch.weather_fix = false;
    let saved = serde_json::to_string(&old).unwrap();
    let reloaded: Config = serde_json::from_str(&saved).unwrap();
    assert!(reloaded.launch.weather_fix_reviewed);
    assert!(!reloaded.launch.weather_fix);
}

#[test]
fn cpu_profile_defaults_to_custom_and_rejects_unknown_ids() {
    // A 0.4.0 file has no cpuProfile: it stays on the manual settings.
    let mut cfg: Config =
        serde_json::from_str(r#"{"launch":{"subrenderWorkers":5}}"#).unwrap();
    assert_eq!(cfg.launch.cpu_profile, "custom");
    assert_eq!(cfg.launch.subrender_workers, 5);
    cfg.validate().unwrap();
    for id in ["auto", "x3d", "hybrid", "safe", "custom"] {
        cfg.launch.cpu_profile = id.into();
        cfg.validate().unwrap();
    }
    cfg.launch.cpu_profile = "turbo".into();
    assert!(cfg.validate().is_err());
    let saved = serde_json::to_string(&Config::default()).unwrap();
    assert!(saved.contains("\"cpuProfile\":\"custom\""));
}

#[test]
fn inherited_worker_counts_that_disable_async_compute_move_to_auto_once() {
    // A 0.2.0 profile: 8 saved by default, async compute on, no review marker.
    let mut old: Config =
        serde_json::from_str(r#"{"launch":{"subrenderWorkers":8,"asyncCompute":true}}"#).unwrap();
    assert!(!old.launch.workers_reviewed);
    assert!(review_workers(&mut old.launch));
    assert_eq!((old.launch.subrender_workers, old.launch.workers_reviewed), (0, true));
    // Coherent combinations are left alone.
    for (workers, async_compute) in [(5u8, true), (0, true), (8, false), (6, false)] {
        let mut l: Config = serde_json::from_str(&format!(
            r#"{{"launch":{{"subrenderWorkers":{workers},"asyncCompute":{async_compute}}}}}"#
        ))
        .unwrap();
        assert!(!review_workers(&mut l.launch));
        assert_eq!(l.launch.subrender_workers, workers);
    }
    // New profiles are reviewed already: a later explicit 8 is the user's choice.
    let mut new: Config = serde_json::from_str(r#"{"launch":{}}"#).unwrap();
    new.launch.workers_reviewed = LaunchOptions::default().workers_reviewed;
    assert!(new.launch.workers_reviewed);
    let saved = serde_json::to_string(&new).unwrap();
    assert!(saved.contains("\"workersReviewed\":true"));
}

#[test]
fn automatic_recording_is_only_the_default_for_new_profiles() {
    let mut config: Config = serde_json::from_str(r#"{"launch":{}}"#).unwrap();
    assert_eq!(config.launch.subrender_workers, 0);
    assert!(config.launch.async_compute);
    for n in 0..=9 {
        config.launch.subrender_workers = n;
        assert_eq!(config.validate().is_ok(), matches!(n, 0 | 5..=8));
    }
    let existing: Config = serde_json::from_str(r#"{"launch":{"subrenderWorkers":8}}"#).unwrap();
    assert_eq!(existing.launch.subrender_workers, 8);
}

#[test]
fn dlss_int8_defaults_to_off_and_validates_modes() {
    let mut config: Config =
        serde_json::from_str(r#"{"launch": {"dlssPreset": "K"}}"#).unwrap();
    assert_eq!(config.launch.dlss_int8, "off");
    for mode in [
        "off",
        "auto-precision",
        "auto-performance",
        "m-int8",
        "m-perf",
        "l-int8",
        "l-perf",
    ] {
        config.launch.dlss_int8 = mode.into();
        config.validate().unwrap();
    }
    config.launch.dlss_int8 = "unsupported".into();
    assert_eq!(
        config.validate().unwrap_err().to_string(),
        "Choose a supported DLSS INT8 mode"
    );
}

#[test]
fn the_retired_large_hybrid_profile_becomes_the_hybrid_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("launcher-config.json");
    std::fs::write(&path, r#"{"launch":{"cpuProfile":"hybrid_large","subrenderWorkers":6,"asyncCompute":false}}"#).unwrap();
    let loaded = Config::load(dir.path()).unwrap();
    // The choice itself is kept, not reset to Custom, and so are the manual values under it.
    assert_eq!(loaded.launch.cpu_profile, "hybrid");
    assert_eq!((loaded.launch.subrender_workers, loaded.launch.async_compute), (6, false));
    assert!(!std::fs::read_to_string(&path).unwrap().contains("hybrid_large"));
}

#[test]
fn invalid_saved_values_are_repaired_before_they_block_saves() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("launcher-config.json");
    // (With the byte order mark a Windows editor adds.)
    std::fs::write(
        &path,
        concat!(
            "\u{feff}",
            r##"{"launch":{"console":"series-z","consoleReviewed":true,"resolution":"9999x9999","prepareMode":"weird","dlssPreset":"Q","dlssInt8":"m-int4","mipBias":"blurry","cpuProfile":"warp","texturePolicy":"tiny","rainBarriers":"on","streamBudget":0,"cardBudget":18446744073709551615,"keptMipsMb":512,"dstorageCacheGb":18446744073709551615,"skipIntro":false},"theme":{"preset":"neon","colors":{"accent":"#xyzxyz","bg":"#123abc","obsolete":"#abcdef"}}}"##
        ),
    )
    .unwrap();
    let loaded = Config::load(dir.path()).unwrap();
    loaded.validate().unwrap();
    let (launch, defaults) = (&loaded.launch, LaunchOptions::default());
    assert_eq!(launch.console, defaults.console);
    assert_eq!(launch.resolution, DEFAULT);
    assert_eq!(launch.prepare_mode, defaults.prepare_mode);
    assert_eq!(launch.dlss_preset, DEFAULT);
    assert_eq!(launch.dlss_int8, "off");
    assert_eq!((launch.mip_bias, launch.mip_bias_mode.as_str()), (None, "stable"));
    assert_eq!(launch.cpu_profile, "custom");
    assert_eq!(launch.texture_policy, None);
    assert_eq!((launch.stream_budget, launch.card_budget, launch.dstorage_cache_gb), (None, None, None));
    // What was right stays.
    assert_eq!((launch.kept_mips_mb, launch.skip_intro), (Some(512), false));
    assert_eq!(loaded.theme.preset, "sunset");
    assert_eq!(loaded.theme.colors.iter().collect::<Vec<_>>(), [(&"bg".to_owned(), &"#123abc".to_owned())]);
    // The repair is in the file, and no copy was needed: the file did read.
    let text = std::fs::read_to_string(&path).unwrap();
    for stale in ["series-z", "9999x9999", "weird", "m-int4", "blurry", "warp", "tiny", "18446744073709551615", "xyzxyz", "obsolete"] {
        assert!(!text.contains(stale), "{stale} left in {text}");
    }
    assert_eq!(Config::load(dir.path()).unwrap(), loaded);
    assert!(!dir.path().join("launcher-config.json.bak").exists());
}

#[test]
fn an_unreadable_config_is_kept_beside_before_a_save_replaces_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("launcher-config.json");
    let backup = dir.path().join("launcher-config.json.bak");
    // No file: nothing to keep.
    Config::default().save(dir.path()).unwrap();
    assert!(!backup.exists());
    // One comma too many makes every path in it unreadable.
    let corrupt = br#"{"paths":{"gameDir":"D:\\Game"},}"#;
    std::fs::write(&path, corrupt).unwrap();
    assert!(Config::load(dir.path()).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), corrupt, "a load alone changes nothing");
    let config = Config::default();
    config.save(dir.path()).unwrap();
    assert_eq!(std::fs::read(&backup).unwrap(), corrupt);
    assert_eq!(Config::load(dir.path()).unwrap(), config);
    // It reads now: no copy more. Broken again (here no text at all), a second one, beside the first.
    config.save(dir.path()).unwrap();
    assert!(!dir.path().join("launcher-config.json.bak.1").exists());
    std::fs::write(&path, [0xff, 0xfe, b'{', 0x80]).unwrap();
    config.save(dir.path()).unwrap();
    assert_eq!(std::fs::read(&backup).unwrap(), corrupt);
    assert_eq!(std::fs::read(dir.path().join("launcher-config.json.bak.1")).unwrap(), [0xff, 0xfe, b'{', 0x80]);
}

#[test]
fn migrates_legacy_rt_off_to_hardware() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(
        dir.path().join("launcher-config.json"),
        r#"{"launch": {"rt": "off"}}"#,
    )
    .unwrap();
    let loaded = Config::load(dir.path()).unwrap();
    assert_eq!(loaded.launch.rt, "hardware");
}

#[test]
fn follows_the_engine_of_this_launchers_release() {
    let tmp = tempfile::tempdir().unwrap();
    let old_dir = tmp.path().join("old");
    let new_dir = tmp.path().join("new");
    fs::create_dir_all(&old_dir).unwrap();
    fs::create_dir_all(&new_dir).unwrap();
    let old = old_dir.join("vikings-larp.exe");
    let new = new_dir.join("vikings-larp.exe");
    fs::write(&old, b"old").unwrap();
    fs::write(&new, b"new").unwrap();
    let ids = |p: &Path| Some(if p.starts_with(&new_dir) { "NEW".to_owned() } else { "OLD".to_owned() });
    let mut paths = Paths { larp_exe: old.clone(), ..Paths::default() };
    assert!(follow_matching_engine(&mut paths, &new_dir, "NEW", ids));
    assert_eq!(paths.larp_exe, new);
    // Already on it: nothing to do.
    assert!(!follow_matching_engine(&mut paths, &new_dir, "NEW", ids));
    // The engine beside is from another release than the launcher: keep the saved one.
    let mut paths = Paths { larp_exe: old.clone(), ..Paths::default() };
    assert!(!follow_matching_engine(&mut paths, &new_dir, "OTHER", ids));
    assert_eq!(paths.larp_exe, old);
    // The saved engine already matches this launcher: keep it.
    let same = |_: &Path| Some("NEW".to_owned());
    let mut paths = Paths { larp_exe: old.clone(), ..Paths::default() };
    assert!(!follow_matching_engine(&mut paths, &new_dir, "NEW", same));
    assert_eq!(paths.larp_exe, old);
}

#[test]
fn moves_cache_dir_out_of_vodka_profile() {
    let dir = tempfile::tempdir().unwrap();
    let vodka_cache = dir.path().join("App.Skuza.Vodka").join("cache");
    fs::write(
        dir.path().join("launcher-config.json"),
        serde_json::to_vec(&serde_json::json!({"paths": {"cacheDir": vodka_cache}})).unwrap(),
    )
    .unwrap();
    let loaded = Config::load(dir.path()).unwrap();
    assert_eq!(loaded.paths.cache_dir, dir.path().join("cache"));
    // Persisted, so the next start does not move it again.
    assert_eq!(Config::load(dir.path()).unwrap().paths.cache_dir, dir.path().join("cache"));

    let mut own = Paths {
        cache_dir: PathBuf::from(r"D:\shaders\tequila-cache"),
        ..Paths::default()
    };
    assert!(!migrate_vodka_cache_dir(&mut own, dir.path()));
    assert_eq!(own.cache_dir, PathBuf::from(r"D:\shaders\tequila-cache"));
}

#[test]
fn migrates_legacy_larp_exe_to_tequila_exe() {
    let dir = tempfile::tempdir().unwrap();
    let legacy = dir.path().join("larp.exe");
    let tequila = dir.path().join("vikings-larp.exe");
    fs::write(&legacy, b"old").unwrap();
    fs::write(&tequila, b"new").unwrap();
    let mut paths = Paths {
        larp_exe: legacy,
        ..Paths::default()
    };
    assert!(migrate_core_exe(&mut paths, None));
    assert_eq!(paths.larp_exe, tequila);
}

#[test]
fn config_round_trips_paths_launch_and_palette() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = Config::initial(dir.path());
    config.launch.resolution = "2560x1440".into();
    config.launch.card_budget = Some(6144);
    config.theme.preset = "paper".into();
    config
        .theme
        .colors
        .insert("accent".into(), "#333333".into());
    config.save(dir.path()).unwrap();
    assert_eq!(Config::load(dir.path()).unwrap(), config);
    config
        .theme
        .colors
        .insert("accent".into(), "#xyzxyz".into());
    assert!(config.save(dir.path()).is_err());
    assert_eq!(
        Config::load(dir.path()).unwrap().theme.colors["accent"],
        "#333333"
    );
}

#[test]
fn discord_rpc_defaults_and_validates_client_id() {
    let mut config: Config = serde_json::from_str(r#"{}"#).unwrap();
    assert!(config.discord.enabled);
    assert!(config.discord.show_activity);
    assert_eq!(config.discord.client_id, "");
    config.validate().unwrap();

    config.discord.client_id = "123456789012345678".into();
    config.validate().unwrap();

    config.discord.client_id = "not-a-snowflake".into();
    assert!(config.validate().is_err());

    config.discord.client_id = "12345".into();
    assert!(config.validate().is_err());

    config.discord.client_id.clear();
    config.discord.config_url = "http://insecure.example/discord-rpc.json".into();
    assert!(config.validate().is_err());

    config.discord.config_url = "https://example.com/discord-rpc.json".into();
    config.validate().unwrap();
}
