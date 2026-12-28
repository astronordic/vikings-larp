use super::*;

fn build_test_pe(sections: &[(u32, u32, &[u8])], size_of_image: u32) -> Vec<u8> {
    let mut img = vec![0u8; size_of_image as usize];
    // DOS header
    img[0..2].copy_from_slice(&IMAGE_DOS_SIGNATURE.to_le_bytes());
    let nt: usize = 0x80;
    img[0x3C..0x40].copy_from_slice(&(nt as u32).to_le_bytes());
    // NT signature + COFF header
    img[nt..nt + 4].copy_from_slice(&IMAGE_NT_SIGNATURE.to_le_bytes());
    img[nt + 4..nt + 6].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    img[nt + 6..nt + 8].copy_from_slice(&(sections.len() as u16).to_le_bytes());
    let opt_size: u16 = 0xF0;
    img[nt + 20..nt + 22].copy_from_slice(&opt_size.to_le_bytes());
    // Optional header (PE32+)
    let opt = nt + 24;
    img[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    img[opt + 56..opt + 60].copy_from_slice(&size_of_image.to_le_bytes());
    img[opt + 60..opt + 64].copy_from_slice(&0x400u32.to_le_bytes());
    // Section headers
    let sec_table = opt + usize::from(opt_size);
    for (i, &(rva, chars, bytes)) in sections.iter().enumerate() {
        let s = sec_table + i * 40;
        let vsize = bytes.len() as u32;
        img[s + 8..s + 12].copy_from_slice(&vsize.to_le_bytes());
        img[s + 12..s + 16].copy_from_slice(&rva.to_le_bytes());
        img[s + 16..s + 20].copy_from_slice(&vsize.to_le_bytes());
        img[s + 36..s + 40].copy_from_slice(&chars.to_le_bytes());
        img[rva as usize..rva as usize + bytes.len()].copy_from_slice(bytes);
    }
    img
}

fn scan_pe_bytes(image: &[u8], seh_ok: bool) -> GateScanResult {
    let layout = parse_pe_layout(image).expect("valid test PE");
    let slices: Vec<ExecSlice<'_>> = layout
        .exec_sections
        .iter()
        .map(|sec| ExecSlice {
            rva: sec.rva,
            bytes: &image[sec.rva as usize..sec.rva as usize + sec.size as usize],
        })
        .collect();
    scan_and_validate_gate(
        &slices,
        layout.size_of_image,
        |target_rva| {
            let s = image.get(target_rva as usize..target_rva as usize + 4)?;
            Some([s[0], s[1], s[2], s[3]])
        },
        |_, _| seh_ok,
    )
}

fn gate_bytes_with(patched: bool, disp32: i32, max_gen: u8) -> [u8; 13] {
    let jcc = if patched {
        GATE_PATCHED_JMP
    } else {
        GATE_ORIG_JCC
    };
    let d = disp32.to_le_bytes();
    [
        0x84, 0xd2, jcc[0], jcc[1], d[0], d[1], d[2], d[3], 0xbe, max_gen, 0x00, 0x00, 0x00,
    ]
}

fn gate_bytes(patched: bool) -> [u8; 13] {
    gate_bytes_with(patched, 0x0103, 5)
}

#[test]
fn pe_gate_finder_unique_match_and_already_patched() {
    let mut text = vec![0x90u8; 0x400];
    let gate_off = 0x40usize;
    text[gate_off..gate_off + 13].copy_from_slice(&gate_bytes(false));
    let target_off = gate_off + 8 + 0x0103;
    text[target_off..target_off + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);

    let pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text)], 0x2000);
    assert_eq!(
        scan_pe_bytes(&pe, true),
        GateScanResult::Found(GateCandidate {
            rva: 0x1040,
            patch_rva: 0x1042,
            disp32: 0x0103,
            target_rva: 0x1040 + 8 + 0x0103,
            kind: GateKind::Unpatched,
            max_gen: 5,
        })
    );

    // Already patched [0xeb, 0x04] is recognized cleanly.
    let mut text_patched = text.clone();
    text_patched[gate_off..gate_off + 13].copy_from_slice(&gate_bytes(true));
    let pe_patched = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text_patched)], 0x2000);
    assert_eq!(
        scan_pe_bytes(&pe_patched, true),
        GateScanResult::Found(GateCandidate {
            rva: 0x1040,
            patch_rva: 0x1042,
            disp32: 0x0103,
            target_rva: 0x1040 + 8 + 0x0103,
            kind: GateKind::AlreadyPatched,
            max_gen: 5,
        })
    );
}

#[test]
fn pe_gate_finder_supports_4x_310_1_variants_custom_disp32_unaligned_and_seh_end_byte() {
    // 1) DLSS-G 310.1-310.6 (max_gen = 3), custom disp32 = 0x240, odd (unaligned) RVA!
    let mut text = vec![0x90u8; 0x500];
    let gate_off = 0x41usize; // patch_rva = 0x1043 (odd)
    let disp32 = 0x0240i32;
    text[gate_off..gate_off + 13].copy_from_slice(&gate_bytes_with(false, disp32, 3));
    let target_off = gate_off + 8 + disp32 as usize;
    text[target_off..target_off + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
    let pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &text)], 0x2000);

    let layout = parse_pe_layout(&pe).unwrap();
    let slices: Vec<ExecSlice<'_>> = layout
        .exec_sections
        .iter()
        .map(|sec| ExecSlice {
            rva: sec.rva,
            bytes: &pe[sec.rva as usize..sec.rva as usize + sec.size as usize],
        })
        .collect();
    let observed_seh_end = std::cell::Cell::new(0u32);
    let res = scan_and_validate_gate(
        &slices,
        layout.size_of_image,
        |target_rva| {
            let s = pe.get(target_rva as usize..target_rva as usize + 4)?;
            Some([s[0], s[1], s[2], s[3]])
        },
        |rva, seh_end| {
            assert_eq!(rva, 0x1041);
            observed_seh_end.set(seh_end);
            true
        },
    );
    let expected_target = 0x1041 + 8 + disp32 as u32;
    assert_eq!(observed_seh_end.get(), expected_target + 3);
    assert_eq!(
        res,
        GateScanResult::Found(GateCandidate {
            rva: 0x1041,
            patch_rva: 0x1043,
            disp32,
            target_rva: expected_target,
            kind: GateKind::Unpatched,
            max_gen: 3,
        })
    );

    // 2) Reject disp32 outside 0x10..=0x400 or unsupported max_gen (e.g. 7)
    let mut out_of_range = vec![0x90u8; 0x600];
    out_of_range[0x40..0x40 + 13].copy_from_slice(&gate_bytes_with(false, 0x0401, 5));
    out_of_range[0x100..0x100 + 13].copy_from_slice(&gate_bytes_with(false, 0x0008, 5));
    out_of_range[0x200..0x200 + 13].copy_from_slice(&gate_bytes_with(false, 0x0103, 7));
    let pe_bad = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &out_of_range)], 0x2000);
    assert_eq!(scan_pe_bytes(&pe_bad, true), GateScanResult::NotFound);
}

#[test]
fn pe_gate_finder_rejects_duplicates_bad_target_and_seh() {
    // 1) Missing gate -> NotFound (also verify non-executable section is ignored)
    let mut rdata = vec![0u8; 0x300];
    rdata[0x20..0x20 + 13].copy_from_slice(&gate_bytes(false));
    let pe_non_exec = build_test_pe(
        &[
            (0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100]),
            (0x2000, 0x4000_0000, &rdata), // IMAGE_SCN_MEM_READ only
        ],
        0x3000,
    );
    assert_eq!(scan_pe_bytes(&pe_non_exec, true), GateScanResult::NotFound);

    // 2) Duplicate matches -> Ambiguous(2)
    let mut dup_text = vec![0x90u8; 0x600];
    dup_text[0x20..0x20 + 13].copy_from_slice(&gate_bytes(false));
    dup_text[0x20 + 8 + 0x103..0x20 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
    dup_text[0x200..0x200 + 13].copy_from_slice(&gate_bytes(false));
    dup_text[0x200 + 8 + 0x103..0x200 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
    let pe_dup = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &dup_text)], 0x2000);
    assert_eq!(scan_pe_bytes(&pe_dup, true), GateScanResult::Ambiguous(2));

    // 3) Wrong instruction at branch target -> Invalid
    let mut bad_target = vec![0x90u8; 0x400];
    bad_target[0x40..0x40 + 13].copy_from_slice(&gate_bytes(false));
    let pe_bad_target = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &bad_target)], 0x2000);
    assert!(matches!(
        scan_pe_bytes(&pe_bad_target, true),
        GateScanResult::Invalid(_)
    ));

    // 4) SEH unwind mismatch -> Invalid
    let mut valid_text = vec![0x90u8; 0x400];
    valid_text[0x40..0x40 + 13].copy_from_slice(&gate_bytes(false));
    valid_text[0x40 + 8 + 0x103..0x40 + 8 + 0x103 + 4].copy_from_slice(&GATE_TARGET_CMP_R8D_1);
    let pe_seh_fail = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &valid_text)], 0x2000);
    assert!(matches!(
        scan_pe_bytes(&pe_seh_fail, false),
        GateScanResult::Invalid(_)
    ));
}

#[test]
fn dlssg_provider_path_matches_dll_and_ota_bin() {
    assert!(is_dlssg_provider_path(
        r"C:\Larp\bin\dlss\nvngx_dlssg.dll",
        "nvngx_dlssg.dll"
    ));
    assert!(is_dlssg_provider_path(
        r"C:\ProgramData\NVIDIA\NGX\models\dlssg\versions\190_E658703.bin",
        "190_E658703.bin"
    ));
    assert!(!is_dlssg_provider_path(
        r"C:\ProgramData\NVIDIA\NGX\models\dlss\versions\190_E658703.bin",
        "190_E658703.bin"
    ));
    assert!(!is_dlssg_provider_path(
        r"C:\Larp\bin\dlss\nvngx_dlss.dll",
        "nvngx_dlss.dll"
    ));
}

#[test]
fn provider_paths_exclude_lookalikes_and_unrelated_bins() {
    for path in [
        "other_nvngx_dlssg.dll",
        "nvngx_dlssg.dll.bak",
        "nvngx_dlssg.bin",
    ] {
        assert!(!is_dlssg_provider_path(path, path));
    }
    assert!(is_dlssg_provider_path(
        "NVNGX_DLSSG_310.DLL",
        "NVNGX_DLSSG_310.DLL"
    ));
}

#[test]
fn gate_displacement_bounds_are_inclusive_and_forward_only() {
    for disp in [i32::MIN, -1, 0, 0xf, 0x401, i32::MAX] {
        assert!(match_gate_window(&gate_bytes_with(false, disp, 5)).is_none());
    }
    for disp in [0x10, 0x400] {
        assert_eq!(
            match_gate_window(&gate_bytes_with(false, disp, 3)),
            Some((GateKind::Unpatched, disp, 3))
        );
    }
}

#[test]
fn gpu_architecture_classification() {
    assert_eq!(
        classify_adapter_description("NVIDIA GeForce RTX 5090"),
        Arch::Blackwell
    );
    assert_eq!(
        classify_adapter_description("nvidia geforce rtx 5070 ti"),
        Arch::Blackwell
    );
    assert_eq!(
        classify_adapter_description("NVIDIA RTX PRO 6000 Blackwell"),
        Arch::Blackwell
    );
    assert_eq!(
        classify_adapter_description("NVIDIA GeForce RTX 4090"),
        Arch::Ada
    );
    assert_eq!(
        classify_adapter_description("NVIDIA GeForce RTX 4060 Laptop GPU"),
        Arch::Ada
    );
    assert_eq!(
        classify_adapter_description("NVIDIA RTX 5000 Ada Generation"),
        Arch::Ada
    );
    assert_eq!(
        classify_adapter_description("NVIDIA RTX 6000 Ada"),
        Arch::Ada
    );
    assert_eq!(
        classify_adapter_description("NVIDIA RTX 2000 Ada Generation"),
        Arch::Ada
    );
    assert_eq!(classify_adapter_description("NVIDIA L40S"), Arch::Ada);
    assert_eq!(classify_adapter_description("NVIDIA L40"), Arch::Ada);
    assert_eq!(
        classify_adapter_description("NVIDIA GeForce RTX 3080"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("NVIDIA GeForce RTX 2080 Ti"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("NVIDIA RTX A5000"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("Quadro RTX 4000"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("Quadro RTX 6000"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("NVIDIA TITAN RTX"),
        Arch::AmpereTuring
    );
    assert_eq!(
        classify_adapter_description("Microsoft Basic Display Adapter"),
        Arch::Other
    );
}

#[test]
fn effective_max_generated_policy_states() {
    // Off: preserves native limit up to 6x (5 generated), including Blackwell native 6x
    assert_eq!(
        effective_max_generated_with(0, Arch::Blackwell, false, false, false, false, false, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, false, false, false, false, false, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(3, Arch::Blackwell, false, false, false, false, false, 5),
        3
    );
    assert_eq!(
        effective_max_generated_with(5, Arch::Blackwell, false, false, false, false, false, 5),
        5
    );

    // Blackwell enabled: respects native driver/DLL limit (4x DLL -> 3, 6x DLL -> 5)
    assert_eq!(
        effective_max_generated_with(1, Arch::Blackwell, true, false, false, false, false, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(3, Arch::Blackwell, true, false, false, false, false, 5),
        3
    );
    assert_eq!(
        effective_max_generated_with(5, Arch::Blackwell, true, false, false, false, false, 5),
        5
    );

    // Ada enabled: gate patched -> discovered gate_max (3 or 5); missing/rejected -> safe hold at 1 (2x)
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, true, false, true, false, false, 5),
        5
    );
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, true, false, true, false, false, 3),
        3
    );
    assert_eq!(
        effective_max_generated_with(3, Arch::Ada, true, false, false, true, false, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(3, Arch::Ada, true, false, false, false, true, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, true, false, false, false, false, 5),
        1
    );
    assert_eq!(
        effective_max_generated_with(3, Arch::Ada, true, false, false, false, false, 5),
        3
    );

    // External DLL loaded (Ampere/Turing, Ada even if missing/rejected gate, Other) -> 5 (6x)
    assert_eq!(
        effective_max_generated_with(1, Arch::AmpereTuring, true, true, false, false, false, 5),
        5
    );
    assert_eq!(
        effective_max_generated_with(
            1,
            Arch::AmpereTuring,
            false,
            true,
            false,
            false,
            false,
            5
        ),
        5
    );
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, true, true, false, true, false, 5),
        5
    );
    assert_eq!(
        effective_max_generated_with(1, Arch::Ada, true, true, false, false, true, 5),
        5
    );
    assert_eq!(
        effective_max_generated_with(
            1,
            Arch::AmpereTuring,
            true,
            false,
            false,
            false,
            false,
            5
        ),
        1
    );
    assert_eq!(
        effective_max_generated_with(
            5,
            Arch::AmpereTuring,
            true,
            false,
            false,
            false,
            false,
            5
        ),
        5
    );
}

#[test]
fn mode_parsing_separates_auto_from_explicit_on_and_off() {
    for on in ["1", " true ", "ON", "on"] {
        assert_eq!(parse_mode(Some(on)), Mode::On, "{on}");
    }
    for off in ["0", "false", " OFF "] {
        assert_eq!(parse_mode(Some(off)), Mode::Off, "{off}");
    }
    for auto in [
        None,
        Some(""),
        Some("  "),
        Some("auto"),
        Some("AUTO"),
        Some("yes"),
        Some("2"),
    ] {
        assert_eq!(parse_mode(auto), Mode::Auto, "{auto:?}");
    }
}

#[test]
fn auto_enables_the_builtin_unlocker_only_on_ada_without_a_winmm_proxy() {
    assert!(enabled_for(Mode::Auto, Arch::Ada, false));
    assert!(!enabled_for(Mode::Auto, Arch::Ada, true));
    for arch in [Arch::Blackwell, Arch::AmpereTuring, Arch::Other] {
        assert!(!enabled_for(Mode::Auto, arch, false), "{arch:?}");
    }
    for arch in [Arch::Ada, Arch::Blackwell, Arch::AmpereTuring, Arch::Other] {
        for proxy in [false, true] {
            assert!(enabled_for(Mode::On, arch, proxy), "{arch:?} {proxy}");
            assert!(!enabled_for(Mode::Off, arch, proxy), "{arch:?} {proxy}");
        }
    }
}

#[test]
fn ada_auto_lifts_a_live_2x_session_to_4x_once_the_gate_is_patched() {
    let on = enabled_for(Mode::Auto, Arch::Ada, false);
    let before_unlock =
        effective_max_generated_with(1, Arch::Ada, on, false, false, false, false, 5);
    assert_eq!(before_unlock, 1);
    let after_unlock =
        effective_max_generated_with(1, Arch::Ada, on, false, true, false, false, 5);
    let wanted_4x = 3;
    assert_eq!(wanted_4x.min(after_unlock), 3);
    assert_eq!(5u32.min(after_unlock), 5);

    let off = enabled_for(Mode::Off, Arch::Ada, false);
    assert_eq!(
        wanted_4x.min(effective_max_generated_with(
            1,
            Arch::Ada,
            off,
            false,
            true,
            false,
            false,
            5
        )),
        1
    );
    let ampere = enabled_for(Mode::Auto, Arch::AmpereTuring, false);
    assert_eq!(
        wanted_4x.min(effective_max_generated_with(
            1,
            Arch::AmpereTuring,
            ampere,
            false,
            false,
            false,
            false,
            5
        )),
        1
    );
    let blackwell = enabled_for(Mode::Auto, Arch::Blackwell, false);
    assert_eq!(
        5u32.min(effective_max_generated_with(
            5,
            Arch::Blackwell,
            blackwell,
            false,
            false,
            false,
            false,
            5
        )),
        5
    );
}

#[test]
fn provider_summary_holds_when_any_loaded_gate_stays_unpatched() {
    use ProviderVerdict::{GateMissing, PreMultiFrame, Rejected, Unlocked};
    let summary = |v: &[ProviderVerdict]| {
        summarize_providers(&v.iter().map(|&verdict| (None, verdict)).collect::<Vec<_>>())
    };
    let held = |missing, rejected| GateSummary {
        patched: false,
        missing,
        rejected,
        max_gen: 5,
    };

    assert_eq!(summary(&[]), None);
    assert_eq!(
        summary(&[Unlocked { max_gen: 5 }]),
        Some(GateSummary {
            patched: true,
            missing: false,
            rejected: false,
            max_gen: 5
        })
    );
    assert_eq!(
        summary(&[Unlocked { max_gen: 5 }, Unlocked { max_gen: 3 }]),
        Some(GateSummary {
            patched: true,
            missing: false,
            rejected: false,
            max_gen: 3
        })
    );
    assert_eq!(
        summary(&[PreMultiFrame, Unlocked { max_gen: 5 }, PreMultiFrame]),
        Some(GateSummary {
            patched: true,
            missing: false,
            rejected: false,
            max_gen: 5
        })
    );
    assert_eq!(
        summary(&[Unlocked { max_gen: 5 }, Rejected]),
        Some(held(false, true))
    );
    assert_eq!(
        summary(&[Rejected, Unlocked { max_gen: 5 }]),
        Some(held(false, true))
    );
    assert_eq!(
        summary(&[Unlocked { max_gen: 5 }, GateMissing]),
        Some(held(true, false))
    );
    assert_eq!(
        summary(&[PreMultiFrame]),
        Some(GateSummary {
            patched: false,
            missing: true,
            rejected: false,
            max_gen: 1
        })
    );
    assert_eq!(
        summary(&[GateMissing, Rejected]),
        Some(GateSummary {
            patched: false,
            missing: true,
            rejected: true,
            max_gen: 1
        })
    );

    for s in [
        summary(&[Unlocked { max_gen: 5 }, Rejected]),
        summary(&[Unlocked { max_gen: 5 }, GateMissing]),
    ]
    .into_iter()
    .flatten()
    {
        let cap = effective_max_generated_with(
            1,
            Arch::Ada,
            true,
            false,
            s.patched,
            s.missing,
            s.rejected,
            s.max_gen,
        );
        assert_eq!(cap, 1, "{s:?}");
    }
}

#[test]
fn only_the_newest_loaded_provider_version_decides_the_cap() {
    use ProviderVerdict::{GateMissing, Rejected, Unlocked};
    let current = Some([310, 9, 16, 0]);
    let cached = Some([310, 2, 1, 0]);
    let unlocked = |max_gen| GateSummary {
        patched: true,
        missing: false,
        rejected: false,
        max_gen,
    };

    assert_eq!(
        summarize_providers(&[(current, Unlocked { max_gen: 5 }), (cached, GateMissing)]),
        Some(unlocked(5))
    );
    assert_eq!(
        summarize_providers(&[(cached, Rejected), (current, Unlocked { max_gen: 5 })]),
        Some(unlocked(5))
    );
    assert_eq!(
        summarize_providers(&[
            (current, Unlocked { max_gen: 5 }),
            (cached, Unlocked { max_gen: 2 })
        ]),
        Some(unlocked(5))
    );
    assert_eq!(
        summarize_providers(&[
            (current, Unlocked { max_gen: 5 }),
            (current, Unlocked { max_gen: 3 })
        ]),
        Some(unlocked(3))
    );
    assert_eq!(
        summarize_providers(&[(cached, Unlocked { max_gen: 5 }), (current, GateMissing)]),
        Some(GateSummary {
            patched: false,
            missing: true,
            rejected: false,
            max_gen: 1
        })
    );
    assert_eq!(
        summarize_providers(&[(current, Unlocked { max_gen: 5 }), (None, GateMissing)]),
        Some(GateSummary {
            patched: false,
            missing: true,
            rejected: false,
            max_gen: 5
        })
    );
}

#[test]
fn only_a_gateless_provider_older_than_the_multi_frame_family_is_inert() {
    let missing = |version| ProviderVerdict::of(&PatchOutcome::GateMissing, version);
    assert_eq!(missing(Some([3, 8, 10, 0])), ProviderVerdict::PreMultiFrame);
    assert_eq!(missing(Some([310, 9, 16, 0])), ProviderVerdict::GateMissing);
    assert_eq!(missing(Some([311, 0, 0, 0])), ProviderVerdict::GateMissing);
    assert_eq!(missing(None), ProviderVerdict::GateMissing);
    assert_eq!(
        ProviderVerdict::of(&PatchOutcome::Rejected("x"), None),
        ProviderVerdict::Rejected
    );
    assert_eq!(
        ProviderVerdict::of(
            &PatchOutcome::AlreadyPatched { max_gen: 3 },
            Some([3, 8, 10, 0])
        ),
        ProviderVerdict::Unlocked { max_gen: 3 }
    );
    assert_eq!(
        ProviderVerdict::of(
            &PatchOutcome::Patched {
                rva: 0x1040,
                max_gen: 5
            },
            None
        ),
        ProviderVerdict::Unlocked { max_gen: 5 }
    );
}

#[test]
fn the_resource_directory_yields_the_provider_version() {
    let mut pe = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100])], 0x3000);
    let opt = 0x80 + 24;
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
    pe[opt + 128..opt + 132].copy_from_slice(&0x2000u32.to_le_bytes());
    pe[opt + 132..opt + 136].copy_from_slice(&0x200u32.to_le_bytes());
    let fixed: Vec<u8> = [0xFEEF_04BDu32, 0x0001_0000, (310 << 16) | 9, 16 << 16]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    pe[0x2040..0x2040 + fixed.len()].copy_from_slice(&fixed);

    let layout = parse_pe_layout(&pe).expect("valid test PE");
    assert_eq!(
        layout.resources,
        Some(ExecSection {
            rva: 0x2000,
            size: 0x200
        })
    );
    assert_eq!(module_version(pe.as_ptr(), &layout), Some([310, 9, 16, 0]));

    let bare = build_test_pe(&[(0x1000, IMAGE_SCN_MEM_EXECUTE, &[0x90u8; 0x100])], 0x3000);
    let bare_layout = parse_pe_layout(&bare).expect("valid test PE");
    assert_eq!(bare_layout.resources, None);
    assert_eq!(module_version(bare.as_ptr(), &bare_layout), None);
}

#[test]
fn status_notes() {
    assert_eq!(
        status_note_with(Arch::Blackwell, false, false, false, false, false, 5),
        None
    );
    assert_eq!(
        status_note_with(Arch::Ada, true, false, false, true, false, 5).as_deref(),
        Some(
            "MFG Unlocker: nvngx_dlssg.dll lacks multi-frame gate (update DLSS-G to 310.7+); held at 2x"
        )
    );
    assert!(
        status_note_with(Arch::Ada, true, false, false, false, true, 5)
            .as_deref()
            .is_some_and(|s| s.contains("rejected"))
    );
    assert_eq!(
        status_note_with(Arch::Ada, true, false, true, false, false, 5).as_deref(),
        Some("Built-in MFG Unlocker active (Ada gate patched, up to 6x).")
    );
    assert_eq!(
        status_note_with(Arch::Ada, true, false, true, false, false, 3).as_deref(),
        Some("Built-in MFG Unlocker active (Ada gate patched, up to 4x).")
    );
    assert!(status_note_with(Arch::Blackwell, true, false, false, false, false, 5).is_some());
    assert!(
        status_note_with(Arch::AmpereTuring, false, true, false, false, false, 5).is_some()
    );
}
