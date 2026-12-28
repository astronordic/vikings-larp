use super::*;

#[test]
fn a_raised_shader_heap_is_not_said_to_be_at_its_default() {
    let not_raised = nvprofile_result(Some(2));
    assert!(not_raised.status == Status::Warn && not_raised.detail.contains("512 MB"));
    let folder_only = nvprofile_result(Some(4));
    assert!(folder_only.status == Status::Warn && !folder_only.detail.contains("512 MB"), "{}", folder_only.detail);
    assert_eq!((folder_only.fix, folder_only.admin), (Some("Apply NVIDIA profile"), true));
    assert!(nvprofile_result(Some(0)).status == Status::Ok && nvprofile_result(Some(1)).status == Status::Info);
}

#[test]
fn presets_follow_vram() {
    assert_eq!(recommended_preset(5.9), Some(("series-s", "2 levels down")));
    assert_eq!(recommended_preset(8.0), Some(("series-s", "default")));
    assert_eq!(recommended_preset(10.0), Some(("series-s", "default")));
    assert_eq!(recommended_preset(12.0), None);
    assert_eq!(recommended_preset(0.0), None);
}

#[test]
fn pagefile_values_are_read() {
    assert_eq!(parse_pagefile(r"?:\pagefile.sys"), Pagefile::Managed);
    assert_eq!(parse_pagefile(r"C:\pagefile.sys 0 0"), Pagefile::Managed);
    assert_eq!(parse_pagefile(r"C:\pagefile.sys 16 4096"), Pagefile::Custom(4096));
    assert_eq!(parse_pagefile(r"C:\pagefile.sys 1024 2048\0D:\pagefile.sys 8192 32768"), Pagefile::Custom(34816));
    assert_eq!(parse_pagefile(""), Pagefile::None);
    // Issue #236: configured non-C: managed pagefile drive is respected instead of assuming C:.
    assert_eq!(managed_pagefile_drives(r"g:\pagefile.sys 0 0", None, "C:"), vec!["G:"]);
    assert_eq!(
        managed_pagefile_drives(r"C:\pagefile.sys 1024 2048\0G:\pagefile.sys 0 0", None, "C:"),
        vec!["G:"]
    );
    assert_eq!(
        managed_pagefile_drives(r"?:\pagefile.sys", Some(r"\??\G:\pagefile.sys"), "C:"),
        vec!["G:"]
    );
    assert_eq!(managed_pagefile_drives(r"?:\pagefile.sys", None, "C:"), vec!["C:"]);
}

#[test]
fn low_commit_limits_warn_and_count_what_the_pagefile_can_grow_to() {
    const GB: u64 = 1024;
    let unread = || -> Option<u64> { panic!("only a managed pagefile grows with the disk") };
    // 16 GB of RAM and a pagefile that is 4 GB now.
    assert_eq!(commit_ceiling_mb(&Pagefile::Custom(8 * GB), 16 * GB, 20 * GB, unread), 24 * GB);
    assert_eq!(commit_ceiling_mb(&Pagefile::None, 16 * GB, 16 * GB, unread), 16 * GB);
    assert_eq!(commit_ceiling_mb(&Pagefile::Managed, 16 * GB, 20 * GB, || Some(5 * GB)), 25 * GB);
    assert_eq!(commit_ceiling_mb(&Pagefile::Managed, 16 * GB, 20 * GB, || Some(90 * GB)), 110 * GB);
    assert_eq!(commit_ceiling_mb(&Pagefile::Managed, 16 * GB, 20 * GB, || None), u64::MAX);
    // Several pagefiles: the largest alone is less than what Windows has already.
    assert_eq!(commit_ceiling_mb(&Pagefile::Custom(8 * GB), 16 * GB, 40 * GB, unread), 40 * GB);

    assert_eq!(low_commit(36 * GB), None);
    let warning = low_commit(24 * GB).unwrap();
    crate::assert_translated(&warning.replace("24 GB", "{0} GB").replace("36 GB", "{1} GB"));
}

#[test]
fn a_pc_without_an_nvidia_card_gets_an_error() {
    let check = |vendor, wine| check_gpu(&Facts { gpu: "Card".into(), vendor, vram_gb: 8.0, wine, ..Default::default() });
    assert_eq!(check(hardware::NVIDIA, false).status, Status::Ok);
    for (vendor, wine) in [(0x1002, false), (0x8086, false), (hardware::NVIDIA, true)] {
        let check = check(vendor, wine);
        assert_eq!(check.status, Status::Bad, "{vendor:#x} {wine}");
        assert!(check.detail.ends_with(hardware::REQUIREMENT), "{}", check.detail);
        crate::assert_translated(&check.detail.replace("Card · 8", "{0} · {1}"));
    }
    // Not read is no reason to say that the PC cannot run the game.
    assert_eq!(check_gpu(&Facts::default()).status, Status::Info);
}

#[test]
fn a_card_on_few_lanes_gets_a_warning() {
    let check = |lanes| check_pcie(&Facts { pcie_lanes: lanes, ..Default::default() });
    for lanes in [(16, 16), (8, 16), (8, 8), (4, 4)] {
        assert_eq!(check(Some(lanes)).unwrap().status, Status::Ok, "{lanes:?}");
    }
    for lanes in [(4, 16), (4, 8), (2, 8), (1, 16)] {
        assert_eq!(check(Some(lanes)).unwrap().status, Status::Warn, "{lanes:?}");
    }
    // Not read, or nonsense: nothing is said.
    for lanes in [None, Some((0, 16)), Some((16, 8))] {
        assert!(check(lanes).is_none(), "{lanes:?}");
    }
    crate::assert_translated("Graphics card connection");
    for (now, most) in [(8, 16), (2, 8)] {
        let detail = check(Some((now, most))).unwrap().detail;
        crate::assert_translated(&detail.replacen(&format!("{now} of {most}"), "{0} of {1}", 1));
    }
}

/// Prints what Windows says of this PC's own card.
#[test]
#[ignore = "needs a graphics card"]
fn the_lanes_of_this_pcs_card_are_read() {
    let facts = facts();
    println!("{}: {:?}", facts.gpu, facts.pcie_lanes);
    assert!(facts.pcie_lanes.is_some());
}

#[test]
fn drivers_with_reported_crashes_get_a_warning() {
    let check = |driver| check_driver(&Facts { nvidia_driver: Some(driver), ..Default::default() }).unwrap();
    for driver in [(621, 47), (621, 50), (630, 0)] {
        assert_eq!(check(driver).status, Status::Ok, "{driver:?}");
    }
    for driver in [(572, 16), (610, 88), (621, 46)] {
        let check = check(driver);
        assert_eq!(check.status, Status::Warn, "{driver:?}");
        assert!(check.detail.contains("621.47") && check.fix.is_some(), "{}", check.detail);
        crate::assert_translated(
            &check.detail.replacen(&format!("{}.{:02}", driver.0, driver.1), "{0}", 1).replace("621.47", "{1}"),
        );
    }
    assert!(check((566, 36)).detail.contains("Older than 572.16"));
}

#[test]
fn reg_query_output_is_parsed() {
    let text = "\r\nHKEY_LOCAL_MACHINE\\SYSTEM\\...\\GraphicsDrivers\r\n    HwSchMode    REG_DWORD    0x2\r\n\r\n";
    assert_eq!(parse_reg_value(text, "HwSchMode").as_deref(), Some("0x2"));
    assert_eq!(dword("0x2"), Some(2));
    let text = "    F:\\Games\\vodka.exe    REG_SZ    GpuPreference=2;\r\n";
    assert_eq!(parse_reg_value(text, "F:\\Games\\vodka.exe").as_deref(), Some("GpuPreference=2;"));
}

#[test]
fn a_registry_value_is_found_by_any_name() {
    let key = format!(r"Software\vikings-larp-test-{}", std::process::id());
    let name = "C:\\Jogos\\A\u{e7}\u{e3}o \u{130}\\vikings-larp.exe";
    let reg = |args: &[&str]| assert!(command("reg.exe").args(args).stdout(Stdio::null()).status().unwrap().success());
    let full = format!(r"HKCU\{key}");
    reg(&["add", &full, "/v", name, "/t", "REG_SZ", "/d", "GpuPreference=2;", "/f"]);
    let found = user_text(&key, name);
    reg(&["delete", &full, "/f"]);
    assert_eq!(found.as_deref(), Some("GpuPreference=2;"));
    assert_eq!(user_text(&key, name), None);
}

#[test]
fn a_query_that_hangs_is_ended_and_a_long_answer_is_read_whole() {
    let from = Instant::now();
    assert_eq!(run("ping.exe", &["-n", "60", "127.0.0.1"], Duration::from_millis(300)), None);
    assert!(from.elapsed() < Duration::from_secs(10));
    assert_eq!(run("no-such-program.exe", &[], HELPER_LIMIT), None);
    // What a program printed before it failed is not an answer.
    assert_eq!(run("cmd.exe", &["/d", "/c", "echo partial& exit 9"], HELPER_LIMIT), None);
    assert_eq!(run("wevtutil.exe", &["qe", "No-Such-Log", "/f:xml", "/c:5"], HELPER_LIMIT), None);
    // More than a pipe holds.
    let temp = tempfile::tempdir().unwrap();
    let long = temp.path().join("long.txt");
    fs::write(&long, vec![b'x'; 1 << 20]).unwrap();
    let text = run("cmd.exe", &["/d", "/c", "type", long.to_str().unwrap()], HELPER_LIMIT).unwrap();
    assert_eq!(text.len(), 1 << 20);
}

#[test]
fn free_space_is_that_of_the_nearest_folder() {
    let temp = tempfile::tempdir().unwrap();
    let there = free_gb(temp.path()).unwrap();
    let not_yet = free_gb(&temp.path().join("cache").join("shaders")).unwrap();
    assert!(there > 0.0 && (there - not_yet).abs() < 1.0, "{there} {not_yet}");
    assert_eq!(free_gb(Path::new("")), None);
}

#[test]
fn memory_modules_come_from_the_firmware_table() {
    let module = |size: u16, form: u8, texts: &str| {
        let mut record = vec![0u8; 0x28];
        (record[0], record[1], record[0x0e], record[0x10], record[0x11]) = (17, 0x28, form, 1, 2);
        record[0x0c..0x0e].copy_from_slice(&size.to_le_bytes());
        [&record, texts.as_bytes(), &[0, 0]].concat()
    };
    let table = |records: &[Vec<u8>]| {
        let data = records.concat();
        [&[0, 3, 3, 0], &(data.len() as u32).to_le_bytes()[..], &data].concat()
    };
    let other = [vec![1, 4, 0, 0], b"text\0".to_vec(), vec![0]].concat();
    let end = vec![127, 4, 0, 0, 0, 0];
    let raw = table(&[other, module(16384, 9, "DIMM 0\0P0 Channel A"), module(0, 2, "DIMM 1\0P0 Channel A"), module(0x7fff, 11, "x"), end]);
    let modules = parse_modules(&raw).unwrap();
    assert_eq!(modules.len(), 2);
    assert_eq!(modules[0], Module { slot: true, locator: "DIMM 0".into(), bank: "P0 CHANNEL A".into() });
    assert_eq!(modules[1], Module { slot: false, locator: "X".into(), bank: String::new() });
    for damaged in [&raw[..raw.len() - 3], &[][..], &[0; 8][..4], &table(&[module(0xffff, 9, "x")]), &table(&[vec![17, 2, 0, 0]])] {
        assert_eq!(parse_modules(damaged), None);
    }
}

#[test]
fn memory_behind_one_channel_is_told_only_when_it_is_clear() {
    let status = |modules: &[(&str, &str)]| {
        let modules: Vec<Module> = modules
            .iter()
            .map(|(locator, bank)| Module { slot: true, locator: locator.to_uppercase(), bank: bank.to_uppercase() })
            .collect();
        check_memory_channels(&modules).map(|check| {
            crate::assert_translated(check.title);
            crate::assert_translated(&check.detail);
            (check.status, check.detail)
        })
    };
    assert_eq!(status(&[("DIMM_A2", "BANK 1")]).unwrap().0, Status::Info);
    for one_channel in [
        [("DIMM_A1", "BANK 0"), ("DIMM_A2", "BANK 1")],
        [("DIMM 0", "P0 CHANNEL A"), ("DIMM 1", "P0 CHANNEL A")],
        [("ChannelA-DIMM0", "BANK 0"), ("ChannelA-DIMM1", "BANK 1")],
        [("Controller0-ChannelA-DIMM0", ""), ("Controller0-ChannelA-DIMM1", "")],
    ] {
        let (status, detail) = status(&one_channel).unwrap();
        assert!(status == Status::Warn && detail.contains("2 modules on channel A."), "{one_channel:?} {detail}");
    }
    for unclear_or_good in [
        &[][..],
        &[("DIMM_A2", "BANK 1"), ("DIMM_B2", "BANK 3")],
        &[("DIMM 1", "P0 CHANNEL A"), ("DIMM 1", "P0 CHANNEL B")],
        &[("Controller0-ChannelA-DIMM0", ""), ("Controller1-ChannelA-DIMM0", "")],
        &[("ChannelA-DIMM0", "Controller 0"), ("ChannelA-DIMM1", "Controller 1")],
        &[("DIMM 1", "BANK 0"), ("DIMM 2", "BANK 1")],
        &[("DIMM_A1", ""), ("DIMM_A1", "")],
        &[("DIMM_A1", ""), ("DIMM_A2", ""), ("DIMM_B1", "")],
    ] {
        assert_eq!(status(unclear_or_good), None, "{unclear_or_good:?}");
    }
    // Soldered chips beside a module are often a second channel.
    assert!(check_memory_channels(&[Module { locator: "DIMM_A1".into(), ..Module::default() }]).is_none());
}

#[test]
fn hardware_errors_are_those_of_the_processor_and_the_memory() {
    let event = |id: &str| format!("<Event><System><Provider Name='Microsoft-Windows-WHEA-Logger'/><EventID{id}</EventID></System></Event>");
    let xml: String = [">19", " Qualifiers='0'>19", ">17", ">47", ">18", ">46", ">x"].map(event).concat();
    assert_eq!(count_hardware_errors(&xml), 4);
    assert_eq!(count_hardware_errors(""), 0);
    for (count, status) in [(None, Status::Info), (Some(0), Status::Ok), (Some(13), Status::Warn)] {
        let check = check_hardware_errors(count);
        assert_eq!(check.status, status);
        crate::assert_translated(check.title);
        crate::assert_translated(&check.detail);
    }
}

#[test]
fn nvidia_versions_come_from_the_umd_version() {
    // 32.0.15.7216
    let umd = (32u64 << 48) | (15 << 16) | 7216;
    assert_eq!(nvidia_version(umd), (572, 16));
    // 32.0.16.2147 → 621.47
    assert_eq!(nvidia_version((32u64 << 48) | (16 << 16) | 2147), (621, 47));
}

#[test]
fn saves_import_keeps_a_backup() {
    let temp = tempfile::tempdir().unwrap();
    let larp = temp.path().join("larp").join("data");
    let slot = larp.join(TITLE).join("saves").join("0009000000000001").join("t").join("SARC0001~x").join("v1");
    fs::create_dir_all(&slot).unwrap();
    fs::write(slot.join("0"), b"save").unwrap();
    let vodka = temp.path().join("vodka");
    let own = vodka.join(TITLE).join("saves").join("old");
    fs::create_dir_all(&own).unwrap();

    let found = find_saves(&vodka, Some(&larp));
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].slots, 1);

    let message = import_saves(&larp, &vodka).unwrap();
    assert!(message.contains("Imported 1"), "{message}");
    assert!(vodka.join(TITLE).join("saves").join("0009000000000001").is_dir());
    let backups = fs::read_dir(vodka.join(TITLE)).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("saves-backup-")).count();
    assert_eq!(backups, 1);
}

#[test]
fn a_failed_saves_import_leaves_the_saves_as_they_were() {
    use std::os::windows::fs::OpenOptionsExt;
    let temp = tempfile::tempdir().unwrap();
    let (source, own) = (temp.path().join("larp"), temp.path().join("own"));
    let (from, title) = (source.join(TITLE).join("saves"), own.join(TITLE));
    fs::create_dir_all(&from).unwrap();
    fs::write(from.join("a"), b"new").unwrap();
    fs::write(from.join("b"), b"new").unwrap();
    fs::create_dir_all(title.join("saves")).unwrap();
    fs::write(title.join("saves").join("a"), b"own").unwrap();
    // Another program holds one of the files.
    let held = fs::OpenOptions::new().read(true).share_mode(0).open(from.join("b")).unwrap();
    assert!(import_saves(&source, &own).is_err());
    assert_eq!(fs::read(title.join("saves").join("a")).unwrap(), b"own");
    assert_eq!(fs::read_dir(&title).unwrap().count(), 1);
    drop(held);
    import_saves(&source, &own).unwrap();
    assert_eq!(fs::read(title.join("saves").join("b")).unwrap(), b"new");
    assert_eq!(fs::read_dir(&title).unwrap().count(), 2);
}

#[test]
fn mismatched_runtime_explains_how_to_restore_the_matching_release() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("shader-replace");
    fs::create_dir(&dir).unwrap();
    let missing = dir.join(SIDECARS[0].0);
    fs::write(missing.with_extension("dxil"), b"fixture").unwrap();
    let mut cfg = Config::default();
    cfg.paths.larp_exe = root.path().join("vikings-larp.exe");
    fs::write(
        &cfg.paths.larp_exe,
        b"MZ...TEQUILA-BUILD-ID:000000abcdef-20260101000000;",
    )
    .unwrap();

    let check = check_shader_replace(&cfg, root.path());
    assert_eq!(check.status, Status::Warn);
    assert!(check.detail.contains(&cfg.paths.larp_exe.display().to_string()));
    assert!(check.detail.contains("is from an older or different release"));
    assert!(check.detail.contains("vikings-larp-win64.zip"));
    assert!(check.detail.contains("including shader-replace/"));
    assert!(check.detail.contains("select the matching vikings-larp.exe"));
    assert!(!missing.exists());
}

#[test]
fn raw_folder_holds_only_release_raw_programs() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("shader-replace");
    fs::create_dir_all(dir.join("raw")).unwrap();
    for name in release_shaders() {
        fs::write(dir.join(name), b"fixture").unwrap();
    }
    for name in RAW_SHADERS {
        fs::write(dir.join("raw").join(name), b"raw").unwrap();
    }
    assert!(only_bundled_members(&dir));
    fs::write(dir.join("raw").join("0123456789abcdef.compute.dxil"), b"x").unwrap();
    assert!(!only_bundled_members(&dir));
}

#[test]
fn bundled_sidecars_require_a_matching_pack_and_runtime() {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("shader-replace");
    fs::create_dir_all(dir.join("nvidia-od")).unwrap();
    let mut names = release_shaders().to_vec();
    assert!(!names.contains(&"6697dff15287e544.compute.dxil"));
    assert!(!names.contains(&"5630e9f88a7bf24d.pixel.dxil"));
    assert_eq!(
        names
            .iter()
            .copied()
            .filter(|n| !n.ends_with(".dxil"))
            .collect::<Vec<_>>(),
        SIDECARS.iter().map(|(n, _)| *n).collect::<Vec<_>>()
    );
    names.push(SHADOW_OD);
    names.sort_unstable();
    for name in &names {
        let bytes = SIDECARS
            .iter()
            .find(|(n, _)| n == name)
            .map_or(&b"fixture"[..], |(_, b)| *b);
        fs::write(dir.join(name), bytes).unwrap();
    }
    let expected = shader_fingerprint_with(&dir, &names, |_| None).unwrap();
    let cfg = Config::default();
    for ext in ["cbvs", "srvs", "tsrvs", "tuavs", "views", "interface"] {
        let &(name, bytes) = SIDECARS
            .iter()
            .find(|(n, _)| n.ends_with(&format!(".{ext}")))
            .unwrap();
        let path = dir.join(name);
        fs::remove_file(&path).unwrap();
        let check = check_shader_replace(&cfg, root.path());
        assert_eq!(check.status, Status::Warn);
        assert!(
            check.fix.is_none()
                && check.detail.contains(name)
                && check.detail.contains("1 missing")
        );
        assert!(!path.exists());
        assert!(repair_bundled_sidecars_checked(&dir, || Ok(()), "wrong").is_err());
        assert!(!path.exists());
        assert_eq!(
            repair_bundled_sidecars_checked(&dir, || Ok(()), &expected).unwrap(),
            1
        );
        assert_eq!(fs::read(path).unwrap(), bytes);
    }
    assert_eq!(check_shader_replace(&cfg, root.path()).status, Status::Ok);
    fs::remove_file(dir.join(SIDECARS[0].0)).unwrap();
    fs::write(dir.join("notes.txt"), b"user file").unwrap();
    assert!(repair_bundled_sidecars_checked(&dir, || Ok(()), &expected).is_err());
    assert!(audit_shader_replace(&dir).foreign_files.is_empty());
    let mut custom = cfg;
    custom.paths.shader_replace = dir;
    assert_eq!(
        check_shader_replace(&custom, &root.path().join("elsewhere")).status,
        Status::Ok
    );
}

#[test]
fn shader_replace_audit_flags_and_removes_foreign_packs() {
    assert!(!SHIPPED_SHADERS.is_empty(), "build.rs should populate SHIPPED_SHADERS");
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("shader-replace");
    fs::create_dir_all(&dir).unwrap();
    let shipped = SHIPPED_SHADERS[0];
    fs::write(dir.join(shipped), b"vodka").unwrap();

    let mut cfg = Config::default();
    cfg.paths.shader_replace = dir.clone();
    let clean = check_shader_replace(&cfg, temp.path());
    assert_eq!(clean.status, Status::Ok);
    assert!(clean.fix.is_none());

    fs::write(dir.join(".shader-pack-version"), b"1").unwrap();
    fs::write(dir.join("a53a7977fe762268.compute.dxil"), b"foreign").unwrap();
    let dirty = check_shader_replace(&cfg, temp.path());
    assert_eq!(dirty.status, Status::Bad);
    assert_eq!(dirty.fix, Some("Remove foreign shaders"));
    assert!(dirty.detail.contains("Victory"), "{}", dirty.detail);

    let msg = apply("shaders", &cfg, temp.path()).unwrap();
    assert!(msg.contains("Removed 2"), "{msg}");
    assert!(dir.join(shipped).is_file(), "VODKA's shipped file must remain");
    assert!(!dir.join(".shader-pack-version").exists());
    assert!(!dir.join("a53a7977fe762268.compute.dxil").exists());

    let after = check_shader_replace(&cfg, temp.path());
    assert_eq!(after.status, Status::Ok);
}
