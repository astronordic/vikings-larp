use super::*;

#[test]
fn url_gate_accepts_valid_and_rejects_malformed_urls() {
    assert!(is_achievements_update_url(
        "https://achievements.xboxlive.com/users/xuid(2533274790395905)/achievements/00000000-0000-0000-0000-00007952987a/update"
    ));
    assert!(is_achievements_update_url(
        "HTTPS://ACHIEVEMENTS.XBOXLIVE.COM:443/users/xuid(1234)/achievements/scid-1/update"
    ));
    // Reject HTTP, wrong host, query, fragment, wrong path, traversal.
    assert!(!is_achievements_update_url(
        "http://achievements.xboxlive.com/users/xuid(1234)/achievements/scid-1/update"
    ));
    assert!(!is_achievements_update_url(
        "https://achievements.xboxlive.com:8443/users/xuid(1234)/achievements/scid-1/update"
    ));
    assert!(!is_achievements_update_url(
        "https://achievements.xboxlive.com/users/xuid(1234)/achievements/scid-1/update?foo=1"
    ));
    assert!(!is_achievements_update_url(
        "https://achievements.xboxlive.com/users/xuid(1234)/achievements/scid-1/update#frag"
    ));
    assert!(!is_achievements_update_url(
        "https://achievements.xboxlive.com/users//achievements/scid-1/update"
    ));
    assert!(!is_achievements_update_url(
        "https://evil.example.com/users/xuid(1234)/achievements/scid-1/update"
    ));
}

#[test]
fn strict_json_parser_handles_progress_updates_and_clamping() {
    let body = br#"{"action":"progressUpdate","serviceConfigId":"scid","titleId":2035456122,"achievements":[{"id":"1","percentComplete":100},{"id":14,"percentComplete":48.9},{"id":"0","percentComplete":100},{"id":"4097","percentComplete":100},{"id":"5","percentComplete":150},{"id":"6","percentComplete":-12},{"id":"7","percentComplete":99.8}]}"#;
    let parsed = parse_progress_update(body).expect("valid payload");
    assert_eq!(parsed, vec![(1, 100), (14, 48), (5, 100), (6, 0), (7, 99)]);

    // Reject wrong action, trailing garbage, leading zeros, unescaped control chars.
    assert!(parse_progress_update(br#"{"action":"other","achievements":[]}"#).is_none());
    assert!(
        parse_progress_update(br#"{"action":"progressUpdate","achievements":[]} trailing"#)
            .is_none()
    );
    assert!(
        parse_progress_update(
            br#"{"action":"progressUpdate","achievements":[{"id":01,"percentComplete":100}]}"#
        )
        .is_none()
    );
    assert!(
        parse_progress_update(b"{\"action\":\"progressUpdate\n\",\"achievements\":[]}")
            .is_none()
    );
}

#[test]
fn milestones_are_opt_in_quiet_and_mask_locked_secrets() {
    let mut store = AchievementStore::new(0x7952_987a, None, Catalog::builtin_primary());
    store.seeded_quiet_import = true;
    let t = Instant::now();
    let mut cfg = AchievementsConfig::default();
    assert!(
        store
            .apply_updates(&[(1, 25)], t, 1, &cfg, false)
            .notices
            .is_empty()
    );
    cfg.progress_toasts = true;
    let half = store.apply_updates(&[(1, 50)], t, 1, &cfg, false);
    assert_eq!(half.notices[0].title, "Secret achievement");
    assert_eq!(half.notices[0].badge, "50%");
    assert!(!half.notices[0].chime);
    assert!(
        store
            .apply_updates(&[(1, 73)], t, 1, &cfg, false)
            .notices
            .is_empty()
    );
    let unlocked = store.apply_updates(&[(1, 100)], t, 2, &cfg, false);
    assert_eq!(unlocked.notices[0].title, "Keys Arrival");
    assert!(unlocked.notices[0].chime);
    cfg.toasts = ToastsMode::Off;
    assert!(
        store
            .apply_updates(&[(2, 100)], t, 3, &cfg, false)
            .notices
            .is_empty()
    );
    assert_eq!(store.percent_of(2), 100);
}

#[test]
fn quiet_import_monotonic_dedup_and_platinum_auto_unlock() {
    let mut store = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
    let cfg = AchievementsConfig::default();
    let t0 = Instant::now();

    // First boot burst (< 60s): silently imported, zero toasts, zero chime.
    let r1 = store.apply_updates(&[(1, 100), (14, 40)], t0, 1_797_494_400, &cfg, false);
    assert!(r1.dirty);
    assert!(r1.notices.is_empty());

    assert!(!store.seeded_quiet_import);
    assert_eq!(
        store.entries[&1],
        AchievementEntry {
            percent: 100,
            unlocked_at: None,
            imported: true
        }
    );
    assert_eq!(
        store.entries[&14],
        AchievementEntry {
            percent: 40,
            unlocked_at: None,
            imported: true
        }
    );

    // Still inside 60s grace window at +30s -> still quiet.
    let r2 = store.apply_updates(
        &[(2, 100)],
        t0 + Duration::from_secs(30),
        1_797_494_430,
        &cfg,
        false,
    );
    assert!(r2.notices.is_empty());
    assert!(!store.seeded_quiet_import);

    // Monotonic guard: lower percent is ignored.
    let r_reg = store.apply_updates(
        &[(14, 20), (1, 100)],
        t0 + Duration::from_secs(35),
        1_797_494_435,
        &cfg,
        false,
    );
    assert!(!r_reg.dirty);
    assert_eq!(store.percent_of(14), 40);

    // After 60s: window closes, seeded_quiet_import flips true, fresh unlock produces toast + chime.
    let r3 = store.apply_updates(
        &[(3, 100)],
        t0 + Duration::from_secs(61),
        1_797_494_461,
        &cfg,
        false,
    );
    assert!(store.seeded_quiet_import);
    assert_eq!(r3.notices.len(), 1);
    assert_eq!(r3.notices[0].id, 3);
    assert_eq!(r3.notices[0].tier, AchievementTier::Bronze);
    assert_eq!(
        store.entries[&3],
        AchievementEntry {
            percent: 100,
            unlocked_at: Some(1_797_494_461),
            imported: false
        }
    );

    // Re-sending already-unlocked ID 1 or 3 produces zero repeat popups.
    let r_dup = store.apply_updates(
        &[(1, 100), (3, 100)],
        t0 + Duration::from_secs(65),
        1_797_494_465,
        &cfg,
        false,
    );
    assert!(!r_dup.dirty);
    assert!(r_dup.notices.is_empty());

    // Unlock remaining 4..=54 -> auto-unlocks Platinum 1000 right behind ID 54!
    let remaining: Vec<(u32, u8)> = (4..=54).map(|id| (id, 100)).collect();
    let r_all = store.apply_updates(
        &remaining,
        t0 + Duration::from_secs(70),
        1_797_494_470,
        &cfg,
        false,
    );
    assert_eq!(store.percent_of(PLATINUM_ID), 100);
    assert_eq!(store.entries[&PLATINUM_ID].unlocked_at, Some(1_797_494_470));
    assert!(!store.entries[&PLATINUM_ID].imported);
    assert_eq!(r_all.notices.last().map(|n| n.id), Some(PLATINUM_ID));
    assert_eq!(r_all.notices.last().unwrap().tier, AchievementTier::Mythic);

    // JSON schema v1 round-trip.
    let json_text = store.serialize_json();
    let mut reloaded = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
    assert!(reloaded.load_json_str(&json_text));
    assert!(reloaded.seeded_quiet_import);
    assert_eq!(reloaded.entries, store.entries);
}

#[test]
fn external_mod_yields_under_auto_but_not_under_on() {
    let mut store = AchievementStore::new(0x7952_987A, None, Catalog::builtin_primary());
    store.seeded_quiet_import = true;
    let t = Instant::now();

    let auto_cfg = AchievementsConfig::default();
    let r_auto = store.apply_updates(&[(19, 100)], t, 1_797_494_500, &auto_cfg, true);
    assert!(r_auto.dirty);
    assert!(r_auto.notices.is_empty());

    assert_eq!(store.percent_of(19), 100);

    let on_cfg = AchievementsConfig {
        toasts: ToastsMode::On,
        ..AchievementsConfig::default()
    };
    let r_on = store.apply_updates(&[(20, 100)], t, 1_797_494_510, &on_cfg, true);
    assert_eq!(r_on.notices.len(), 1);
    assert_eq!(r_on.notices[0].id, 20);
    assert_eq!(r_on.notices[0].tier, AchievementTier::Bronze);
}

#[test]
fn larpcity_achievements_txt_auto_imports_quietly() {
    let nonce = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-ach-import-{nonce}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("achievements.txt"),
        "1\t100\n14\t48\n14\t30\n# comment\n9999\t100\n",
    )
    .unwrap();

    let title = Title {
        id: 0x7952_987A,
        store_id: String::new(),
        storage: dir.join("storage"),
        storage_bytes: 0,
    };
    let store = AchievementStore::load_for_title(&title);
    assert_eq!(store.percent_of(1), 100);
    assert_eq!(store.entries[&1].unlocked_at, None);
    assert!(store.entries[&1].imported);
    assert_eq!(store.percent_of(14), 48);
    assert!(!store.entries.contains_key(&9999));

    let snap = store.summary();
    assert_eq!(snap.title, "1 of 54 unlocked");
    assert_eq!(snap.badge, "10G");
    assert!(!snap.chime);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn strip_ascii_prefix_handles_multibyte_utf8_without_panic() {
    // "€€€" is 9 bytes (3 bytes/char), so byte index 8 ("https://".len()) is NOT a char boundary.
    assert_eq!(strip_ascii_prefix("€€€", "https://"), None);
    assert_eq!(strip_ascii_prefix("€€€", "€"), Some("€€"));
    assert!(!is_achievements_update_url(
        "€€€/users/xuid(1)/achievements/scid/update"
    ));
    assert_eq!(
        strip_ascii_prefix("HTTPS://example", "https://"),
        Some("example")
    );
}

#[test]
fn corrupt_or_future_schema_json_is_backed_up_before_starting_clean() {
    let nonce = std::time::SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    for (label, payload) in [
        ("malformed", b"{not valid json".as_slice()),
        (
            "future-schema",
            br#"{"schema":2,"entries":{"1":{"percent":100}}}"#.as_slice(),
        ),
        (
            "utf8-bom",
            "\u{FEFF}{\"schema\":1,\"entries\":{\"1\":{\"percent\":100}}}".as_bytes(),
        ),
    ] {
        let dir = std::env::temp_dir().join(format!("larp-ach-corrupt-{label}-{nonce}"));
        std::fs::create_dir_all(&dir).unwrap();
        let json_path = dir.join("achievements.json");
        std::fs::write(&json_path, payload).unwrap();

        let title = Title {
            id: 0x7952_987A,
            store_id: String::new(),
            storage: dir.join("storage"),
            storage_bytes: 0,
        };
        let store = AchievementStore::load_for_title(&title);
        assert!(store.entries.is_empty(), "{label}: should start clean");
        assert!(
            !json_path.exists(),
            "{label}: corrupt json should be moved aside"
        );

        let backups: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("achievements.json.corrupt-")
            })
            .collect();
        assert_eq!(backups.len(), 1, "{label}: expected 1 corrupt backup");
        assert_eq!(
            std::fs::read(backups[0].path()).unwrap(),
            payload,
            "{label}: backup bytes"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
