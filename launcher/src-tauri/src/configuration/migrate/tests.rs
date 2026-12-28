use super::*;
use crate::config::{LaunchOptions, Paths, Theme};

#[test]
fn inspect_and_import_preserves_source_and_tequila_identity() {
    let tmp = tempfile::tempdir().unwrap();
    let vodka_root = tmp.path().join("app.skuza.vodka");
    let vodka_data = vodka_root.join("data");
    let vodka_game = tmp.path().join("GameDir");
    let vodka_cache = tmp.path().join("SharedCache");
    fs::create_dir_all(&vodka_game).unwrap();
    fs::create_dir_all(&vodka_cache).unwrap();

    let save_slot = vodka_data
        .join(DEFAULT_TITLE)
        .join("saves")
        .join("0009000000000001")
        .join("t")
        .join("SARC0001~slot");
    let storage_dir = vodka_data.join(DEFAULT_TITLE).join("storage").join("slot0");
    fs::create_dir_all(&save_slot).unwrap();
    fs::create_dir_all(&storage_dir).unwrap();
    fs::write(save_slot.join("save.dat"), b"STORY_SAVE_BYTES").unwrap();
    fs::write(storage_dir.join("profile.bin"), b"STORAGE_BYTES").unwrap();
    fs::write(
        vodka_data.join(DEFAULT_TITLE).join("settings.ini"),
        b"[picture]\nhdr = on\n",
    )
    .unwrap();
    fs::write(vodka_root.join("bindings.ini"), b"[mouse]\nsensitivity = 1.5\n").unwrap();

    let vodka_cfg = Config {
        paths: Paths {
            game_dir: vodka_game.clone(),
            larp_exe: tmp.path().join("vodka.exe"),
            data_dir: vodka_data.clone(),
            cache_dir: vodka_cache.clone(),
            bindings: vodka_root.join("bindings.ini"),
            shader_replace: tmp.path().join("vodka-shaders"),
        },
        launch: LaunchOptions {
            console: "series-x".into(),
            ultrawide: true,
            mip_bias: Some(-0.6),
            kept_mips_mb: Some(2048),
            subrender_workers: 0,
            ..LaunchOptions::default()
        },
        theme: Theme {
            preset: "obsidian".into(),
            colors: Default::default(),
        },
        ..Config::default()
    };
    vodka_cfg.save(&vodka_root).unwrap();

    // Prepare existing TEQUILA profile
    let teq_base = tmp.path().join("app.vikings-larp.launcher");
    let teq_data = teq_base.join("data");
    let teq_exe = tmp.path().join("vikings-larp.exe");
    let teq_shaders = tmp.path().join("tequila-shaders");
    fs::create_dir_all(teq_data.join(DEFAULT_TITLE).join("saves")).unwrap();
    fs::write(teq_data.join(DEFAULT_TITLE).join("settings.ini"), b"[picture]\nhdr = off\n").unwrap();
    fs::write(teq_data.join(DEFAULT_TITLE).join("saves").join("old.dat"), b"OLD").unwrap();

    let teq_cfg = Config {
        paths: Paths {
            game_dir: PathBuf::new(),
            larp_exe: teq_exe.clone(),
            data_dir: teq_data.clone(),
            cache_dir: teq_base.join("cache"),
            bindings: PathBuf::new(),
            shader_replace: teq_shaders.clone(),
        },
        launch: LaunchOptions::default(),
        theme: Theme::default(), // sunset (default theme)
        ..Config::default()
    };
    teq_cfg.save(&teq_base).unwrap();

    // 1. Inspect (read-only)
    let preview = inspect_vodka_profile(&teq_base, &teq_data, Some(&vodka_root));
    assert!(preview.found);
    assert!(!preview.same_as_current);
    assert_eq!(preview.save_slots, 1);
    assert_eq!(preview.save_files, 2);
    assert!(preview.has_settings_ini);
    assert!(preview.has_bindings_ini);
    assert!(preview.has_launcher_config);
    assert!(preview.detected_options_summary.contains("Series X"));

    // 2. Import all 4 sections
    let report = import_from_vodka(
        &teq_base,
        teq_cfg,
        &vodka_root,
        &VodkaImportOptions {
            saves: true,
            settings: true,
            bindings: true,
            launcher_options: true,
        },
    )
    .unwrap();

    assert_eq!(report.files_copied, 4); // 2 saves + settings.ini + bindings.ini
    assert_eq!(report.imported_sections.len(), 4);
    assert!(report.backup_path.is_dir());
    assert!(report.backup_path.join("launcher-config.json").is_file());
    assert!(
        report
            .backup_path
            .join("data")
            .join(DEFAULT_TITLE)
            .join("settings.ini")
            .is_file()
    );
    assert!(
        report
            .backup_path
            .join("data")
            .join(DEFAULT_TITLE)
            .join("saves")
            .join("old.dat")
            .is_file()
    );

    // Verify TEQUILA identity was strictly preserved
    assert_eq!(report.config.paths.larp_exe, teq_exe);
    assert_eq!(report.config.paths.data_dir, teq_data);
    assert_eq!(report.config.paths.shader_replace, teq_shaders);
    assert_eq!(report.config.theme.preset, "sunset");

    // Verify VODKA paths & options were imported
    assert_eq!(report.config.paths.game_dir, vodka_game);
    assert_eq!(report.config.paths.cache_dir, teq_base.join("cache"));
    assert_eq!(report.config.launch.console, "series-x");
    assert_eq!(report.config.launch.subrender_workers, 0, "Auto stays Auto");
    assert!(report.config.launch.ultrawide);
    assert_eq!(report.config.launch.mip_bias, Some(-0.6));
    assert_eq!(report.config.paths.bindings, teq_base.join("bindings.ini"));

    // Verify copied data
    assert_eq!(
        fs::read(teq_data.join(DEFAULT_TITLE).join("settings.ini")).unwrap(),
        b"[picture]\nhdr = on\n"
    );
    assert_eq!(
        fs::read(
            teq_data
                .join(DEFAULT_TITLE)
                .join("storage")
                .join("slot0")
                .join("profile.bin")
        )
        .unwrap(),
        b"STORAGE_BYTES"
    );

    // Verify VODKA source files are completely untouched (copy-only!)
    assert_eq!(
        fs::read(save_slot.join("save.dat")).unwrap(),
        b"STORY_SAVE_BYTES"
    );
    assert_eq!(
        fs::read(vodka_root.join("bindings.ini")).unwrap(),
        b"[mouse]\nsensitivity = 1.5\n"
    );
    assert_eq!(
        fs::read(vodka_data.join(DEFAULT_TITLE).join("settings.ini")).unwrap(),
        b"[picture]\nhdr = on\n"
    );
}

#[test]
fn import_refuses_tequila_own_folder() {
    let tmp = tempfile::tempdir().unwrap();
    let teq_base = tmp.path().join("app.vikings-larp.launcher");
    let teq_data = teq_base.join("data");
    fs::create_dir_all(&teq_data).unwrap();
    let teq_cfg = Config::initial(&teq_base);
    let err = import_from_vodka(
        &teq_base,
        teq_cfg,
        &teq_base,
        &VodkaImportOptions {
            saves: true,
            settings: false,
            bindings: false,
            launcher_options: false,
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("already vikings-larp's own"));
}

#[test]
fn partial_import_only_copies_selected_sections() {
    let tmp = tempfile::tempdir().unwrap();
    let vodka_root = tmp.path().join("app.skuza.vodka");
    let vodka_data = vodka_root.join("data");
    fs::create_dir_all(vodka_data.join(DEFAULT_TITLE).join("saves")).unwrap();
    fs::write(vodka_data.join(DEFAULT_TITLE).join("saves").join("s1.bin"), b"S1").unwrap();
    fs::write(vodka_data.join(DEFAULT_TITLE).join("settings.ini"), b"[picture]\ngamma = 10\n").unwrap();

    let teq_base = tmp.path().join("app.vikings-larp.launcher");
    let teq_data = teq_base.join("data");
    fs::create_dir_all(&teq_data).unwrap();
    let mut teq_cfg = Config::initial(&teq_base);
    teq_cfg.paths.data_dir = teq_data.clone();
    teq_cfg.save(&teq_base).unwrap();

    let report = import_from_vodka(
        &teq_base,
        teq_cfg,
        &vodka_root,
        &VodkaImportOptions {
            saves: false,
            settings: true,
            bindings: false,
            launcher_options: false,
        },
    )
    .unwrap();

    assert_eq!(report.files_copied, 1);
    assert!(teq_data.join(DEFAULT_TITLE).join("settings.ini").is_file());
    assert!(!teq_data.join(DEFAULT_TITLE).join("saves").join("s1.bin").exists());
}
