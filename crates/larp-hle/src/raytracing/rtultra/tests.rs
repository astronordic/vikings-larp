use super::*;

#[test]
fn preset_log_name_covers_all_parsed_modes() {
    for raw in ["off", "crisp", "max", "raw", "rr", "auto"] {
        let mode = parse_mode(Some(raw));
        assert_ne!(preset_log_name(mode), "unknown", "mode {mode} for {raw} missing name");
    }
    assert_eq!(preset_log_name(parse_mode(Some("auto"))), "auto (crisp)");
    let (light, _) = effective_tune(0, false, RrDenoiser::Light, true).unwrap();
    assert_eq!(preset_log_name(light), "rr light");
}

#[test]
fn the_presets_keep_the_values_in_range() {
    for t in [CRISP, MAX, RAW, RR_LIGHT] {
        assert!(t.ramp >= 1.0 && t.min_blend <= 0.5 && t.trace_scale <= 3.0);
        assert!(t.hyst.iter().all(|h| (0.5..1.0).contains(h)));
    }
    assert!(!RAW.denoise && RAW.spatial == 0);
    assert_eq!(CRISP.spatial, 2);
    assert_eq!(CRISP.trace_scale, 1.5);
    assert_eq!(CRISP.screen_hyst, 0.94);
}

#[test]
fn the_safe_vectors_are_finite_and_the_stock_one_is_not() {
    assert!(degenerate([1.0; 4]));
    for v in [SAFE_ROUGH, SAFE_REMAP] {
        assert!(!degenerate(v));
        assert!((1.0 / (v[1] - v[0])).is_finite());
    }
}

#[test]
fn gi_ultra_repaired_ranges_are_left_alone() {
    // `apps/larp/src/visuals/gi_ultra.rs` copies Medium's finite ranges over the Q3 remap rows
    // in the prepared image; the always-on guard must not rewrite them a second time.
    let medium = [0.75f32, 1.0, 0.75, 0.75];
    assert!(!degenerate(medium));
    assert_eq!((medium[1] - medium[0]).recip(), 4.0);
    // Shipped rows 0 and 2 are finite too.
    for row in [[0.5f32, 1.0, 0.5, 0.5], [0.0, 0.25, 0.0, 0.0]] {
        assert!(!degenerate(row));
    }
}

#[test]
fn the_guard_rewrites_only_degenerate_vectors() {
    // Layout: one degenerate and one finite vector; the guard's rule on each.
    let mut mem = [[1.0f32; 4], [0.75, 1.0, 0.75, 0.75]];
    let base = mem.as_mut_ptr() as usize;
    unsafe {
        for (rva, safe) in [(0usize, SAFE_ROUGH), (16, SAFE_ROUGH)] {
            if degenerate(read(base, rva)) {
                write(base, rva, safe);
            }
        }
    }
    assert_eq!(mem[0], SAFE_ROUGH);
    assert_eq!(mem[1], [0.75, 1.0, 0.75, 0.75]);
}

#[test]
fn writes_only_what_differs_and_reads_back() {
    let mut mem = vec![0u128; 4];
    let base = mem.as_mut_ptr() as usize;
    unsafe {
        write(base, 16, [1.0f32; 4]);
        assert_eq!(read::<[f32; 4]>(base, 16), [1.0; 4]);
        write(base, 16, SAFE_ROUGH);
        assert_eq!(read::<[f32; 4]>(base, 16), SAFE_ROUGH);
    }
}

#[test]
fn mode_selection_defaults_off_and_supports_all_modes() {
    assert_eq!(parse_mode(None), 0);
    assert_eq!(parse_mode(Some("")), 0);
    assert_eq!(parse_mode(Some("off")), 0);
    assert_eq!(parse_mode(Some("0")), 0);
    assert_eq!(parse_mode(Some("unknown")), 0);
    assert_eq!(parse_mode(Some("auto")), 4);
    assert_eq!(tune_for_mode(4), (1, CRISP));
    assert_eq!(parse_mode(Some("crisp")), 1);
    assert_eq!(parse_mode(Some("max")), 2);
    assert_eq!(tune_for_mode(2), (2, MAX));
    assert_eq!(parse_mode(Some("raw")), 3);
    assert_eq!(parse_mode(Some("rr")), 3);
    assert_eq!(tune_for_mode(3), (3, RAW));
}

#[test]
fn experimental_rt_defaults_off_unless_explicitly_opted_in() {
    for off in [None, Some(""), Some("default"), Some("auto"), Some("off"), Some("0"), Some("false"), Some("typo")] {
        assert!(!experimental_for(off));
    }
    for on in ["on", "1", "true", " ON "] {
        assert!(experimental_for(Some(on)));
    }
}

#[test]
fn probe_atlas_32_defaults_off_to_protect_interior_mirrors() {
    for off in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("16")] {
        assert!(!parse_probe_atlas_32(off), "{off:?}");
    }
    for on in [Some("1"), Some("on"), Some("ON"), Some("true"), Some(" 1 ")] {
        assert!(parse_probe_atlas_32(on), "{on:?}");
    }
}

#[test]
fn gi_rows_are_the_gi_ultra_table() {
    assert_eq!(GI_ROWS, 0x06B4_D760);
    assert_eq!(GI_ROWS + 2 * GI_ROW, Q2);
    assert_eq!(GI_ROWS + 3 * GI_ROW, Q3_PROBE_SPACING);
}

#[test]
fn spacing_drift_needs_a_lasting_mismatch_and_reports_once() {
    // NEAT's case: High asks for 32 while the latch kept Ultra's 8.
    assert!(spacing_drifted(32, 8));
    assert!(!spacing_drifted(32, 32));
    assert!(!spacing_drifted(0, 8));
    assert!(!spacing_drifted(32, 0));
    assert!(!spacing_drifted(-1, 8));

    let strikes = AtomicU32::new(0);
    let said = AtomicBool::new(false);
    // A reset caught mid-way (shorter than the strike window) never reports.
    for _ in 1..SPACING_STRIKES {
        assert!(!spacing_strike(true, &strikes, &said));
    }
    assert!(!spacing_strike(false, &strikes, &said));
    for _ in 1..SPACING_STRIKES {
        assert!(!spacing_strike(true, &strikes, &said));
    }
    assert!(spacing_strike(true, &strikes, &said));
    for _ in 0..3 * SPACING_STRIKES {
        assert!(!spacing_strike(true, &strikes, &said));
    }
}

#[test]
fn probe_latch_requires_the_exact_retail_instructions() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // SAFETY: isolated page, never executed. Exercise the same checked
    // patch and page-protection path used at install.
    unsafe {
        let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert!(!page.is_null());
        let site = page.cast::<[u8; 7]>();
        let mut wrong = PROBE_LATCH_OLD;
        wrong[6] ^= 1;
        site.write(wrong);
        patch_probe_latch(site as usize);
        assert_eq!(site.read(), wrong);
        site.write(PROBE_LATCH_OLD);
        patch_probe_latch(site as usize);
        assert_eq!(site.read(), [0x41, 0x39, 0xF7, 0x41, 0x89, 0xF7, 0x90]);
        patch_probe_latch(site as usize);
        assert_eq!(site.read(), PROBE_LATCH_NEW);
        VirtualFree(page, 0, MEM_RELEASE);
    }
}

#[test]
fn experimental_rows_keep_ssr_steps_independent_of_the_mirror_guard() {
    // Aligned backing for both quality rows through the spacing clamp.
    let mut rows = vec![0u32; (PROBE_CLAMP - Q2) / 4 + 1];
    let base = rows.as_mut_ptr() as usize - Q2;
    unsafe {
        write(base, Q2 + PROBE_ATLAS, 16i32);
        write_q2_row(base, false);
        assert_eq!(read::<i32>(base, Q2 + 0x40), 32);
        assert_eq!(read::<i32>(base, Q2 + PROBE_ATLAS), 16);
        write_q2_row(base, true);
        assert_eq!(read::<i32>(base, Q2 + PROBE_ATLAS), 32);
        write(base, Q3 + PROBE_ATLAS, 32i32);
        write(base, PROBE_CLAMP, 16i32);
        write_q3_row(base);
        let width = if probe_atlas_32_enabled() { 32 } else { 16 };
        assert_eq!(read::<i32>(base, Q3 + PROBE_ATLAS), width);
        assert_eq!(read::<i32>(base, Q3_PROBE_SPACING), q3_probes().0);
        assert_eq!(read::<i32>(base, PROBE_CLAMP), 16);

        // A denoiser transition must leave both the table layout and the
        // live spacing alone, including when another tier is active.
        write(base, Q3_PROBE_SPACING, 8i32);
        write(base, Q3 + PROBE_ATLAS, 32i32);
        write(base, Q3_CAPS[0], 16i32);
        write_q3_caps(base);
        assert_ne!(read::<i32>(base, Q3_CAPS[0]), 16);
        assert_eq!(read::<i32>(base, Q3_PROBE_SPACING), 8);
        assert_eq!(read::<i32>(base, Q3 + PROBE_ATLAS), 32);
        assert_eq!(read::<i32>(base, PROBE_CLAMP), 16);
    }
}

#[test]
fn returning_from_rr_restores_both_caps_and_all_stock_globals() {
    let mut mem = vec![0u32; (LS_BASE2 - GI_SCREEN_WEIGHT) / 4 + 1];
    let base = mem.as_mut_ptr() as usize - GI_SCREEN_WEIGHT;
    unsafe {
        apply_tune(base, CRISP);
        write(base, SR_CAP2, 17i32);
        let stock = read_stock_globals(base);
        for preset in [RAW, RR_LIGHT] {
            apply_tune(base, preset);
            assert_ne!(read_stock_globals(base), stock);
            write_globals(base, &stock);
            assert_eq!(read_stock_globals(base), stock);
        }
    }
}

#[test]
fn rr_keeps_the_stock_reflection_denoiser_unless_an_rr_denoiser_or_preset_is_asked() {
    for unset_or_off in [None, Some(""), Some("   "), Some("off"), Some("OFF"), Some("0"), Some("false")] {
        let (m, set) = (parse_mode(unset_or_off), explicit_env_set(unset_or_off));
        assert!(!set, "{unset_or_off:?}");
        assert_eq!(effective_tune(m, set, RrDenoiser::Stock, false), None);
        assert_eq!(effective_tune(m, set, RrDenoiser::Stock, true), None);
        assert_eq!(effective_tune(m, set, RrDenoiser::Light, false), None);
        assert_eq!(effective_tune(m, set, RrDenoiser::Light, true), Some((5, RR_LIGHT)));
        assert_eq!(effective_tune(m, set, RrDenoiser::Raw, false), None);
        assert_eq!(effective_tune(m, set, RrDenoiser::Raw, true), Some((3, RAW)));
    }

    for keep_stock in [Some("stock"), Some("STOCK"), Some("keep")] {
        let (m, set) = (parse_mode(keep_stock), explicit_env_set(keep_stock));
        assert!(set, "{keep_stock:?}");
        assert_eq!(m, 0);
        for rr in [RrDenoiser::Stock, RrDenoiser::Light, RrDenoiser::Raw] {
            assert_eq!(effective_tune(m, set, rr, true), None, "{keep_stock:?} {rr:?}");
        }
    }

    let explicit = |v: &str| (parse_mode(Some(v)), explicit_env_set(Some(v)));
    let (crisp, crisp_set) = explicit("crisp");
    let (max, max_set) = explicit("max");
    let (raw, raw_set) = explicit("raw");
    assert_eq!(effective_tune(crisp, crisp_set, RrDenoiser::Raw, true), Some((1, CRISP)));
    assert_eq!(effective_tune(max, max_set, RrDenoiser::Stock, false), Some((2, MAX)));
    assert_eq!(effective_tune(raw, raw_set, RrDenoiser::Stock, false), Some((3, RAW)));
}

#[test]
fn sr_fallback_restores_stock_and_only_new_reconstructions_rearm_rr() {
    let mut runs = RrRuns::default();
    let active = rr_counts("Active (42 upscalings, 3 SR fallbacks).");
    assert_eq!(active, Some((42, 3)));
    assert!(!runs.update(active));
    for _ in 0..20 {
        assert!(!runs.update(active));
    }
    assert!(!runs.update(Some((57, 3))));
    assert!(runs.update(Some((58, 3))));
    assert!(runs.update(Some((58, 7))));
    assert!(runs.update(Some((59, 7))));
    assert!(runs.update(Some((59, 11))));
    assert!(!runs.update(Some((59, 12))));
    assert!(!runs.update(Some((74, 12))));
    assert!(runs.update(Some((75, 12))));
    assert!(!runs.update(rr_counts("Deferred: VRAM budget under 9.5 GiB.")));
    assert!(!runs.update(Some((100, 12))));
    assert!(runs.update(Some((116, 12))));
    assert!(!runs.update(rr_counts("Fell back to DLSS SR after driver refusals.")));
    assert_eq!(rr_counts("Active (bad upscalings, 1 SR fallbacks)."), None);
}

#[test]
fn rr_denoiser_defaults_to_stock_and_parses_light_and_raw() {
    for stock in [None, Some(""), Some("stock"), Some("off"), Some("1"), Some("bogus")] {
        assert_eq!(parse_rr_denoiser(stock), RrDenoiser::Stock, "{stock:?}");
    }
    assert_eq!(parse_rr_denoiser(Some(" Light ")), RrDenoiser::Light);
    assert_eq!(parse_rr_denoiser(Some("RAW")), RrDenoiser::Raw);
}

#[test]
fn rr_light_keeps_the_reflection_resolve_running_over_stock_gi_and_local_shadows() {
    assert!(RR_LIGHT.denoise);
    assert!(RR_LIGHT.spatial > 0);
    assert_eq!((RR_LIGHT.screen_hyst, RR_LIGHT.screen_weight), (0.995, 8.0));
    assert_eq!(RR_LIGHT.hyst, [0.995, 0.95, 0.95]);
    assert_eq!((RR_LIGHT.iters, RR_LIGHT.batch, RR_LIGHT.trace_scale), (1, 8, 1.0));
    assert_eq!(RR_LIGHT.ls, STOCK_LS);
}
