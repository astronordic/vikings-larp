#[test]
fn every_setting_has_its_brazilian_portuguese_text() {
    let missing: Vec<_> = definitions()
        .iter()
        .flat_map(|def| [def.label, def.description])
        // A name such as HDR10 is the same in both.
        .filter(|text| text.contains(char::is_lowercase))
        .filter(|text| !crate::translated("pt-BR", text))
        .collect();
    assert!(missing.is_empty(), "add to launcher/src/i18n/locales/tequila/pt-BR.ts: {missing:#?}");
}

#[test]
fn console_presets_reset_quality_and_keep_display_choices() {
    let values = console_values("series-s");
    assert_eq!(values["upscaler_mode"], "balanced");
    assert_eq!(values["ray_reconstruction"], "off");
    assert_eq!(values["vehicle_max_texture_quality"], DEFAULT);
    assert_eq!(values["bvh_quality"], DEFAULT);
    let x = console_values("series-x");
    assert_eq!(x["upscaler_mode"], "quality");
    assert_eq!(x["ray_reconstruction"], DEFAULT);
    assert_eq!(x["vehicle_max_texture_quality"], "ultra");
    assert_eq!(x["bvh_quality"], DEFAULT);
    for key in PLAYERS_OWN.iter().chain(&["upscaler"]) {
        assert!(!values.contains_key(*key) && !x.contains_key(*key), "{key}");
    }
    // Every key and value is one rewrite accepts, and the three presets differ.
    rewrite("", &values).unwrap();
    rewrite("", &x).unwrap();
    assert_ne!(parse(&rewrite("", &x).unwrap()), parse(&rewrite("", &ps5_pro_values()).unwrap()));
    // Merged into a player's file: quality overrides go, other lines stay.
    let before = "hdr = on\r\nbvh_quality = ultra\r\nupscaler_mode = quality\r\n";
    let after = parse(&rewrite(before, &values).unwrap());
    assert_eq!(after.get("hdr").map(String::as_str), Some("on"));
    assert_eq!(after.get("upscaler_mode").map(String::as_str), Some("balanced"));
    assert!(after.get("bvh_quality").is_none_or(|v| v == DEFAULT));
    assert!(series_x_for_vram(12 << 30) && series_x_for_vram(11 << 30));
    assert!(!series_x_for_vram(10 << 30) && !series_x_for_vram(8 << 30) && !series_x_for_vram(0));
}

use super::*;

#[test]
fn no_setting_names_the_projects_this_one_comes_from() {
    for def in SETTINGS {
        let text = format!("{} {}", def.label, def.about).to_lowercase();
        assert!(!text.contains("vodka") && !text.contains("tequila"), "{}", def.key);
    }
}

#[test]
fn ps5_pro_preset_matches_title_choices_and_round_trips() {
    let changes = ps5_pro_values();
    assert_eq!(changes.len(), PS5_PRO_PRESET.len(), "duplicate preset key");
    assert!(!changes.contains_key("hdr"));
    assert_eq!(changes["global_illumination_quality"], "high");
    assert_eq!(changes["timecycle_quality"], "medium");
    assert_eq!(changes["volumetrics_quality"], "medium");
    assert_eq!(changes["volumetrics_lighting_quality"], "medium");
    assert!(!changes.contains_key("graphics_quality_preset"));
    assert_eq!(changes["draw_scale"], "100%");
    assert_eq!(changes["directional_screen_space_shadow_quality"], "0");
    assert_eq!(changes["local_shadow_quality"], "high");
    assert_eq!(changes["directional_shadow_quality"], "high");
    assert_eq!(changes["shadow_soft_shadows"], "high");
    assert_eq!(changes["async_compute_enabled"], "off");
    assert_eq!(changes["vrs_enabled"], "off");
    assert_eq!(changes["tree_tessellation_enabled"], "off");
    assert_eq!(changes["volumetrics_raymarch_resolution_unclamped"], "off");
    for &(key, value) in PS5_PRO_PRESET {
        let def = SETTINGS.iter().find(|def| def.key == key).unwrap();
        assert!(
            def.choices.iter().any(|choice| choice.text == value),
            "{key} = {value}"
        );
    }
    assert_eq!(parse(&rewrite("", &changes).unwrap()), changes);
}

#[test]
fn ps5_pro_replaces_stale_graphics_settings_at_vram_boundaries() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let stale = concat!(
        "[picture]\nhdr = on\nhdr_brightness = 100\nhdr_paper_white = 500\n",
        "hdr_peak_brightness = 4000\nhdr_black_level = 100\ngamma = 30\nexposure = 10\n",
        "neural_rendering = on\nupscaler = dlss\nray_reconstruction = on\n",
        "[untested]\nhdr = 1\nray_reconstruction = 1\ngraphics_quality_preset = 3\n",
        "global_illumination_quality = ultra\nvolumetrics_raymarch_resolution_unclamped = on\n",
    );
    for (vram_bytes, rr, streaming) in [
        (0, "off", "medium"),
        (10 << 30, "off", "medium"),
        ((11 << 30) - 1, "off", "medium"),
        (11 << 30, "on", "medium"),
        ((14 << 30) - 1, "on", "medium"),
        (14 << 30, "on", "high"),
    ] {
        atomic_write(&path(dir), stale.as_bytes()).unwrap();
        let values = apply_ps5_pro_preset_for(dir, vram_bytes).unwrap();
        assert_eq!(values, load(dir).unwrap());
        // The player's HDR with its calibration, gamma and exposure are kept.
        let screen =
            ["hdr", "hdr_peak_brightness", "hdr_black_level", "hdr_brightness", "hdr_paper_white", "gamma", "exposure"];
        let kept = parse(stale);
        for key in screen {
            assert_eq!(values.get(key), kept.get(key), "{key}");
        }
        let mut graphics = values.clone();
        graphics.retain(|key, _| !screen.contains(&key.as_str()));
        assert_eq!(graphics, ps5_pro_values_for(vram_bytes));
        assert_eq!(values["upscaler"], "dlss");
        assert_eq!(values["ray_reconstruction"], rr);
        assert_eq!(values["texture_streaming_quality"], streaming);
        assert_eq!(values["reflex"], "on");
        let text = read_optional(&path(dir)).unwrap();
        for key in graphics.keys() {
            assert_eq!(text.lines().filter_map(entry).filter(|(k, _)| k == key).count(), 1, "{key}");
        }
        for key in ["neural_rendering", "graphics_quality_preset"] {
            assert!(!text.contains(key), "{key}");
        }
        assert_eq!(fs::read(backup_path(dir)).unwrap(), stale.as_bytes());
    }
}

#[test]
fn upscalers_that_are_gone_read_as_the_default() {
    for gone in ["fsr", "xess", "FSR", "2", "3"] {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let text = format!("[picture]\r\nupscaler = {gone}\r\nupscaler_mode = quality\r\nframe_generator = {gone}\r\n");
        atomic_write(&path(dir), text.as_bytes()).unwrap();
        let kept = Values::from([("upscaler_mode".into(), "quality".into())]);
        assert_eq!(load(dir).unwrap(), kept, "{gone}");
        // The file can still be saved, and a new choice takes the place of the old one.
        let saved = save(dir, &Values::from([("upscaler".into(), "dlss".into())])).unwrap();
        assert_eq!(saved["upscaler"], "dlss");
        assert_eq!(read_optional(&path(dir)).unwrap().matches("upscaler = ").count(), 1);
    }
}

#[test]
fn ps5_pro_has_max_ray_tracing_beside_ray_reconstruction() {
    for vram in [11 << 30, 16 << 30, 32 << 30] {
        let pro = ps5_pro_values_for(vram);
        let picked = ["upscaler", "ray_reconstruction", "beer_rr"].map(|key| pro[key].as_str());
        assert_eq!(picked, ["dlss", "on", "on"]);
        assert!(pro.iter().all(|(key, value)| valid_choice(key, value)), "{pro:?}");
    }
    for vram in [0, 8 << 30] {
        let pro = ps5_pro_values_for(vram);
        assert_eq!((pro["ray_reconstruction"].as_str(), pro["beer_rr"].as_str()), ("off", "off"));
    }
    for console in ["series-s", "series-x"] {
        assert_eq!(console_values(console)["beer_rr"], DEFAULT);
    }
}

#[test]
fn ps5_pro_changes_graphics_options_only() {
    let vram = 16 << 30;
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    // One line for every option that is no graphics quality, none of them the preset's own.
    let own: Values = SETTINGS
        .iter()
        .filter(|def| !def.ini_only() && !def.at_launch())
        .filter(|def| def.page == Page::Picture && !PICTURE_QUALITY.contains(&def.key))
        .map(|def| {
            let preset = PS5_PRO_PRESET.iter().find(|(key, _)| *key == def.key).map(|&(_, value)| value);
            let choice = def.choices.iter().find(|choice| Some(choice.text) != preset).unwrap();
            (def.key.into(), choice.text.into())
        })
        .collect();
    for key in PLAYERS_OWN.iter().chain(&["hdr", "dark_edges", "vignette", "depth_of_field", "crowd_density"]) {
        assert!(own.contains_key(*key), "{key}");
    }
    let mut before = own.clone();
    before.extend([("tree_quality", "high"), ("upscaler", "off")].map(|(key, value)| (key.into(), value.into())));
    atomic_write(&path(dir), rewrite("; mine\r\nnewer_key = 1\r\n", &before).unwrap().as_bytes()).unwrap();
    let applied = apply_ps5_pro_preset_for(dir, vram).unwrap();
    for (key, value) in &own {
        assert_eq!(applied.get(key), Some(value), "{key} is the player's");
    }
    for (key, value) in ps5_pro_values_for(vram) {
        assert!(PLAYERS_OWN.contains(&key.as_str()) || applied[&key] == value, "{key}");
    }
    assert!(!applied.contains_key("tree_quality"), "a graphics quality the preset does not name");
    let text = read_optional(&path(dir)).unwrap();
    assert!(text.contains("; mine") && text.contains("newer_key = 1"));
    // A player without choices of their own gets the preset's: 60 FPS, Reflex on.
    atomic_write(&path(dir), b"").unwrap();
    assert_eq!(apply_ps5_pro_preset_for(dir, vram).unwrap(), ps5_pro_values_for(vram));
    assert!(ps5_pro_preset_values().unwrap().keys().all(|key| !PLAYERS_OWN.contains(&key.as_str())));
}

#[test]
fn ps5_pro_preset_replaces_overrides_and_restores_exact_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let original = concat!(
        "\u{feff}; custom settings\r\n[picture]\r\nhdr = on ; keep this\n",
        "frame_rate = 30\r\n[untested]\r\nalpha_transmission = ultra\r\n",
        "volumetrics_raymarch_resolution_unclamped = on\r\n",
        "unknown_key = untouched",
    );
    atomic_write(&path(dir), original.as_bytes()).unwrap();
    let backup = dir.join("7952987A/settings-old.ini");
    atomic_write(&backup, b"older backup").unwrap();
    // The player's HDR and frame rate, and every line that is no graphics option, are kept.
    let mut expected = ps5_pro_values();
    expected.extend([("hdr", "on"), ("frame_rate", "30")].map(|(key, value)| (key.into(), value.into())));
    assert_eq!(apply_ps5_pro_preset_for(dir, 16 << 30).unwrap(), expected);
    assert!(has_settings_backup(dir).unwrap());
    assert_eq!(fs::read(&backup).unwrap(), original.as_bytes());
    let text = fs::read_to_string(path(dir)).unwrap();
    for line in ["; custom settings", "hdr = on ; keep this", "unknown_key = untouched"] {
        assert!(text.contains(line), "{line}");
    }
    assert!(!text.contains("alpha_transmission"));
    let (picture, untested) = text.split_once("[untested]").unwrap();
    for (key, value) in &expected {
        let def = SETTINGS.iter().find(|def| def.key == key).unwrap();
        let section = if def.page == Page::Picture { picture } else { untested };
        assert!(section.lines().filter_map(entry).any(|line| line == (key.as_str(), value.as_str())), "{key}");
    }

    assert_eq!(restore_settings_backup(dir).unwrap(), parse(original));
    assert_eq!(fs::read(path(dir)).unwrap(), original.as_bytes());
    assert!(!backup.exists());
    assert!(!has_settings_backup(dir).unwrap());
}

#[test]
fn ps5_pro_preset_restores_defaults_when_no_settings_existed() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    assert!(!has_settings_backup(dir).unwrap());
    apply_ps5_pro_preset(dir).unwrap();
    assert!(has_settings_backup(dir).unwrap());
    assert!(fs::read(backup_path(dir)).unwrap().is_empty());
    assert!(restore_settings_backup(dir).unwrap().is_empty());
    assert!(fs::read(path(dir)).unwrap().is_empty());
    assert!(!has_settings_backup(dir).unwrap());
}

#[test]
fn ps5_pro_preset_leaves_settings_intact_if_backup_fails() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    atomic_write(&path(dir), b"original").unwrap();
    assert!(restore_settings_backup(dir).is_err());
    fs::create_dir(backup_path(dir)).unwrap();
    assert!(apply_ps5_pro_preset(dir).is_err());
    assert_eq!(fs::read(path(dir)).unwrap(), b"original");
}

#[test]
fn failed_restore_keeps_the_backup() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    atomic_write(&backup_path(dir), b"original").unwrap();
    fs::create_dir(path(dir)).unwrap();
    assert!(restore_settings_backup(dir).is_err());
    assert_eq!(fs::read(backup_path(dir)).unwrap(), b"original");
}

#[test]
fn upscaler_mode_native_loads_by_text_and_number() {
    for line in ["upscaler_mode = native\r\n", "upscaler_mode = 1.0\r\n"] {
        let temp = tempfile::tempdir().unwrap();
        let text = format!("[picture]\r\n{line}");
        atomic_write(&path(temp.path()), text.as_bytes()).unwrap();
        assert_eq!(load(temp.path()).unwrap()["upscaler_mode"], "native", "{line}");
    }
}

#[test]
fn round_trip_preserves_comments_sections_and_f10_edits() {
    let temp = tempfile::tempdir().unwrap();
    let original = concat!(
        "\u{feff}; header\r\n[picture]\r\n",
        "frame_rate = 40 ; cap\r\n",
        "frame_rate = 60 # active\r\n",
        "resolution = 1280x720 ; launch only\r\n",
        "taa = default ; existing note\r\n",
        "upscaler_mode = 0.5\r\n",
        "newer_key = setting\r\n",
        "[untested]\r\n",
        "water_quality = high\r\n",
    );
    atomic_write(&path(temp.path()), original.as_bytes()).unwrap();
    assert_eq!(load(temp.path()).unwrap()["upscaler_mode"], "performance");
    let edits = Values::from([
        ("frame_rate".into(), "30".into()),
        ("motion_blur".into(), "off".into()),
        ("vehicle_hd_count".into(), "4".into()),
    ]);
    let loaded = save(temp.path(), &edits).unwrap();
    let updated = fs::read_to_string(path(temp.path())).unwrap();
    assert!(updated.starts_with("\u{feff}; header\r\n[picture]"));
    for comment in ["; cap", "# active", "; launch only", "; existing note"] {
        assert!(updated.contains(comment));
    }
    assert!(updated.contains("newer_key = setting"));
    assert_eq!(loaded["water_quality"], "high");
    assert_eq!(loaded["frame_rate"], "30");
    assert_eq!(loaded, load(temp.path()).unwrap());
    assert!(!updated.contains("resolution ="));
    assert!(!updated.contains(" = default"));
    assert_eq!(rewrite(&updated, &edits).unwrap(), updated);
}

#[test]
fn removing_a_default_override_does_not_reactivate_a_duplicate() {
    let text = "taa = 1\ntaa = default\n";
    let cleaned = rewrite(text, &Values::new()).unwrap();
    assert!(parse(&cleaned).is_empty());
}

#[test]
fn screen_effect_toggles_round_trip_through_settings_ini() {
    let temp = tempfile::tempdir().unwrap();
    let edits = Values::from([
        ("depth_of_field".into(), "off".into()),
        ("vignette".into(), "off".into()),
        ("aim_vignette".into(), "off".into()),
        ("dark_edges".into(), "off".into()),
        ("heat_haze".into(), "off".into()),
    ]);
    let loaded = save(temp.path(), &edits).unwrap();
    for key in ["depth_of_field", "vignette", "aim_vignette", "dark_edges", "heat_haze"] {
        assert_eq!(loaded.get(key).map(String::as_str), Some("off"), "{key}");
    }
    assert!(rewrite("", &Values::from([("resolution".into(), "1920x1080".into())])).is_err());
}
