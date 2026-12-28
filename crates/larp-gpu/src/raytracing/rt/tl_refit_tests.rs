use super::{
    ALLOW_COMPACTION, ALLOW_UPDATE, PERFORM_UPDATE, TlRefit, TlRefitCandidate, host_inputs, instance_activity,
    resolved_build_flags, tl_refit_every, tl_refit_every_from, tl_refit_flags, tl_refit_get, tl_refit_note,
    tl_refit_on_from, tl_refit_plan, update_compatible,
};

const DEST: u64 = 0x7700_0000;

fn eligible() -> TlRefitCandidate {
    TlRefitCandidate {
        state: Some(TlRefit { build: 41, updates: 0, frame: 100, activity: 0xAC7 }),
        activity: Some(0xAC7),
        frame: 101,
        every: 8,
        block: true,
        standing: Some((DEST, true, true, true)),
        dest: DEST,
        title_flags: 0x4,
        posts: false,
        scratch: (4096, 1024),
    }
}

#[test]
fn settings_default_off_and_an_explicit_on_wins() {
    assert!(!tl_refit_on_from(None));
    // Unrecognised values are the default.
    assert!(!tl_refit_on_from(Some("maybe")));
    assert!(!tl_refit_on_from(Some("")));
    for on in ["1", "on", " ON", "true", "yes"] {
        assert!(tl_refit_on_from(Some(on)), "{on}");
    }
    for off in ["0", "off", " OFF", "false", "no"] {
        assert!(!tl_refit_on_from(Some(off)), "{off}");
    }
    assert_eq!(tl_refit_every_from(None), 8);
    assert_eq!(tl_refit_every_from(Some("0")), 1);
    assert_eq!(tl_refit_every_from(Some("4")), 4);
    assert_eq!(tl_refit_every_from(Some("100000")), 1000);
    assert_eq!(tl_refit_every_from(Some("x")), 8);
}

#[test]
fn an_eligible_top_level_is_updated_then_rebuilt_every_n() {
    assert_eq!(tl_refit_plan(&eligible()), Some(1));
    let at = |updates| {
        TlRefitCandidate { state: Some(TlRefit { build: 41, updates, frame: 100, activity: 0xAC7 }), ..eligible() }
    };
    assert_eq!(tl_refit_plan(&at(6)), Some(7));
    // The 8th build is a full one again.
    assert_eq!(tl_refit_plan(&at(7)), None);
    assert_eq!(tl_refit_plan(&TlRefitCandidate { every: 1, ..eligible() }), None);
}

#[test]
fn every_unsafe_case_falls_back_to_a_full_build() {
    let refused = [
        ("no state: never built for refits, or another writer since", TlRefitCandidate { state: None, ..eligible() }),
        ("nothing standing", TlRefitCandidate { standing: None, ..eligible() }),
        ("in a slab", TlRefitCandidate { block: false, ..eligible() }),
        ("moved", TlRefitCandidate { standing: Some((DEST + 256, true, true, true)), ..eligible() }),
        ("a bottom level there", TlRefitCandidate { standing: Some((DEST, false, true, true)), ..eligible() }),
        ("built without ALLOW_UPDATE", TlRefitCandidate { standing: Some((DEST, true, false, true)), ..eligible() }),
        ("source not ordered before", TlRefitCandidate { standing: Some((DEST, true, true, false)), ..eligible() }),
        ("stale", TlRefitCandidate { frame: 103, ..eligible() }),
        ("frame went backwards", TlRefitCandidate { frame: 99, ..eligible() }),
        ("compaction", TlRefitCandidate { title_flags: 0x4 | ALLOW_COMPACTION, ..eligible() }),
        ("the title's own update", TlRefitCandidate { title_flags: 0x4 | PERFORM_UPDATE, ..eligible() }),
        ("compacted size asked", TlRefitCandidate { posts: true, ..eligible() }),
        ("update scratch larger", TlRefitCandidate { scratch: (1024, 4096), ..eligible() }),
        ("no update size", TlRefitCandidate { scratch: (1024, 0), ..eligible() }),
        ("instances made active or inactive", TlRefitCandidate { activity: Some(0xAC8), ..eligible() }),
        ("instances not read", TlRefitCandidate { activity: None, ..eligible() }),
    ];
    for (why, c) in refused {
        assert_eq!(tl_refit_plan(&c), None, "{why}");
    }
    // Two frames old is still recent.
    assert_eq!(tl_refit_plan(&TlRefitCandidate { frame: 102, ..eligible() }), Some(1));
}

#[test]
fn a_changed_description_is_never_updated() {
    // The planned update still passes the legality checks: another
    // instance count (signature) or other flags make it a full build.
    let built = tl_refit_flags(true, 0x4, true);
    assert_eq!(built, 0x4 | ALLOW_UPDATE);
    let source = Some((true, true, built, 64));
    let update = built | PERFORM_UPDATE;
    assert_eq!(resolved_build_flags(update, source, true, 64), update);
    assert_eq!(resolved_build_flags(update, source, true, 65) & PERFORM_UPDATE, 0);
    assert_eq!(resolved_build_flags(update | 0x8, source, true, 64) & PERFORM_UPDATE, 0);
    assert_eq!(resolved_build_flags(update, Some((true, false, 0x4, 64)), true, 64) & PERFORM_UPDATE, 0);
    assert_eq!(resolved_build_flags(update, Some((false, true, built, 64)), true, 64) & PERFORM_UPDATE, 0);
    assert!(update_compatible((true, true, built, 64), true, update, 64));
}

#[test]
fn top_levels_are_sized_and_built_with_allow_update_alike() {
    assert_eq!(tl_refit_flags(false, 0x4, true), 0x4);
    assert_eq!(tl_refit_flags(true, 0x4, false), 0x4);
    let on = tl_refit_every().is_some();
    let top = host_inputs(true, 0, 4, &[], 0x1000).Flags.0 as u32;
    assert_eq!(top & ALLOW_UPDATE != 0, on);
    // The prebuild and the build make the same inputs, so the title's
    // sizes are the build's.
    let updated = host_inputs(true, PERFORM_UPDATE, 4, &[], 0x2000).Flags.0 as u32;
    assert_eq!(updated & !PERFORM_UPDATE, top);
    assert_eq!(host_inputs(false, 0, 0, &[], 0).Flags.0 as u32 & ALLOW_UPDATE, 0);
}

#[test]
fn refit_state_is_kept_per_destination() {
    let dest = 0xF00D_0000;
    assert_eq!(tl_refit_get(dest), None);
    tl_refit_note(dest, Some((9, 77)), 0);
    assert_eq!(tl_refit_get(dest).map(|r| (r.build, r.updates, r.activity)), Some((9, 0, 77)));
    tl_refit_note(dest, Some((10, 78)), 3);
    assert_eq!(tl_refit_get(dest).map(|r| (r.build, r.updates, r.activity)), Some((10, 3, 78)));
    // An unknown active set: no later build updates it.
    tl_refit_note(dest, None, 0);
    assert_eq!(tl_refit_get(dest), None);
}

fn descs(bottoms: &[u64]) -> Vec<u8> {
    let mut out = vec![0u8; bottoms.len() * 64];
    for (d, b) in out.chunks_exact_mut(64).zip(bottoms) {
        d[..56].fill(0x5A);
        d[56..].copy_from_slice(&b.to_le_bytes());
    }
    out
}

#[test]
fn the_active_set_follows_what_the_translation_pass_finds() {
    // (title, host) pairs sorted by title address.
    let table = [0x1000, 0xA000, 0x2000, 0xB000, 0x3000, 0xC000];
    let base = instance_activity(&descs(&[0x1000, 0x2000, 0, 0x9000]), &table);
    // Other bottom levels of the table, the same set: an update may.
    assert_eq!(base, instance_activity(&descs(&[0x3000, 0x1000, 0, 0x8000]), &table));
    // A null made a known bottom level, a known one unknown, the table
    // losing one: each changes it.
    assert_ne!(base, instance_activity(&descs(&[0x1000, 0x2000, 0x3000, 0x9000]), &table));
    assert_ne!(base, instance_activity(&descs(&[0x1000, 0x7000, 0, 0x9000]), &table));
    assert_ne!(base, instance_activity(&descs(&[0x1000, 0x2000, 0, 0x9000]), &[0x1000, 0xA000, 0x3000, 0xC000]));
    assert_eq!(base, instance_activity(&descs(&[0x1000, 0x2000, 0, 0x9000]), &table[..4]));
    // The count is part of it, also for all-inactive sets past 64.
    assert_ne!(instance_activity(&descs(&[0; 64]), &table), instance_activity(&descs(&[0; 65]), &table));
    let mut many = vec![0x1000u64; 130];
    let full = instance_activity(&descs(&many), &table);
    many[129] = 0;
    assert_ne!(full, instance_activity(&descs(&many), &table));
    assert_eq!(instance_activity(&[], &[]), instance_activity(&[], &table));
}
