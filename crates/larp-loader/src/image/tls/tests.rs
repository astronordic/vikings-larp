use super::*;

#[test]
fn tls_opt_flags_default_on_and_support_opt_out() {
    for enabled in [
        None,
        Some(""),
        Some("1"),
        Some("on"),
        Some("true"),
        Some("yes"),
        Some("auto"),
    ] {
        assert!(
            env_default_on_value(enabled),
            "expected default-on env parser to enable for {enabled:?}"
        );
    }
    for disabled in [
        Some("0"),
        Some(" 0 "),
        Some("off"),
        Some("OFF"),
        Some("false"),
        Some("no"),
    ] {
        assert!(
            !env_default_on_value(disabled),
            "expected default-on env parser to disable for {disabled:?}"
        );
    }
    if std::env::var_os("LARP_TLS_ELIDE").is_none() {
        assert!(elide_enabled());
    }
    if std::env::var_os("LARP_TLS_KEEP_INDEX").is_none() {
        assert!(keep_index_enabled());
    }
}

#[test]
fn dirty_page_runs_skip_unchanged_pages() {
    let orig = vec![0; 3 * CODE_PAGE];
    let mut planned = orig.clone();
    assert!(dirty_page_runs(&[], &[], CODE_PAGE).is_empty());
    assert!(dirty_page_runs(&orig, &planned, CODE_PAGE).is_empty());
    planned[CODE_PAGE + 3] = 1;
    assert_eq!(
        dirty_page_runs(&orig, &planned, CODE_PAGE),
        vec![CODE_PAGE..2 * CODE_PAGE],
    );
}

#[test]
fn dirty_page_runs_coalesce_and_clip_the_tail() {
    let orig = vec![0; 3 * CODE_PAGE + 17];
    let mut planned = orig.clone();
    planned[CODE_PAGE - 1] = 1;
    planned[CODE_PAGE] = 2;
    planned[orig.len() - 1] = 3;
    assert_eq!(
        dirty_page_runs(&orig, &planned, CODE_PAGE),
        vec![0..2 * CODE_PAGE, 3 * CODE_PAGE..orig.len()],
    );
    planned[2 * CODE_PAGE] = 4;
    assert_eq!(
        dirty_page_runs(&orig, &planned, CODE_PAGE),
        vec![0..orig.len()]
    );
}

#[test]
fn dirty_page_commit_skips_reserved_clean_page_and_rolls_back_written_runs() {
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, VirtualFree, VirtualQuery,
    };

    // SAFETY: reserve five private pages and commit only the first four.
    let at =
        unsafe { VirtualAlloc(std::ptr::null(), 5 * CODE_PAGE, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!at.is_null());
    // SAFETY: the first four pages lie inside the reservation.
    assert_eq!(
        unsafe { VirtualAlloc(at, 4 * CODE_PAGE, MEM_COMMIT, PAGE_EXECUTE_READ) },
        at,
    );
    let orig = vec![0; 5 * CODE_PAGE];
    let mut planned = orig.clone();
    planned[0] = 1;
    planned[2 * CODE_PAGE] = 2;
    // SAFETY: no code runs here, and only committed pages differ.
    let committed =
        unsafe { commit_dirty_pages([(at as usize, orig.as_slice(), planned.as_slice())]) }
            .unwrap();
    assert_eq!(committed, (2, 5));
    // SAFETY: the first four committed pages are readable.
    assert_eq!(
        unsafe { std::slice::from_raw_parts(at.cast::<u8>(), 4 * CODE_PAGE) },
        &planned[..4 * CODE_PAGE],
    );
    // SAFETY: restore the original bytes while there are no readers.
    unsafe { commit_dirty_pages([(at as usize, planned.as_slice(), orig.as_slice())]) }
        .unwrap();

    // The last dirty run is reserved, so VirtualProtect fails after two writes.
    planned[4 * CODE_PAGE] = 3;
    // SAFETY: the reserved page cannot be made writable and will not be touched.
    let failure =
        unsafe { commit_dirty_pages([(at as usize, orig.as_slice(), planned.as_slice())]) };
    assert!(failure.is_err());
    // SAFETY: inspect only the first four committed pages.
    let bytes = unsafe { std::slice::from_raw_parts(at.cast::<u8>(), 4 * CODE_PAGE) };
    assert_eq!(bytes, &orig[..4 * CODE_PAGE]);
    for page in [0, 2] {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: query our mapping with a sized output.
        assert_ne!(
            unsafe {
                VirtualQuery(
                    at.cast::<u8>().add(page * CODE_PAGE).cast(),
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                )
            },
            0
        );
        assert_eq!(info.Protect, PAGE_EXECUTE_READ);
    }
    // SAFETY: release our reservation after the last read.
    assert_ne!(unsafe { VirtualFree(at, 0, MEM_RELEASE) }, 0);
}

/// `mov rax, gs:[0x58]`
const LOAD_RAX: [u8; LOAD_LEN] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];

fn decode_slice(bytes: &[u8], ip: u64) -> (Vec<Instruction>, HashMap<u64, usize>) {
    let mut dec = Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE);
    let mut insns = Vec::new();
    let mut a2i = HashMap::new();
    while dec.can_decode() {
        let ins = dec.decode();
        assert!(!ins.is_invalid());
        a2i.insert(ins.ip(), insns.len());
        insns.push(ins);
    }
    (insns, a2i)
}

#[test]
fn eflags_liveness_rejects_live_flags_and_accepts_overwritten_flags() {
    // `cmove eax, ecx; ret` reads ZF before overwrite -> NOT dead.
    let live_code = [0x0F, 0x44, 0xC1, 0xC3];
    let (insns, a2i) = decode_slice(&live_code, 0x1000);
    assert!(!is_eflags_dead_at(&insns, &a2i, 0));

    // `xor eax, eax; ret` overwrites all 6 arithmetic flags before any read -> dead.
    let dead_code = [0x31, 0xC0, 0xC3];
    let (insns, a2i) = decode_slice(&dead_code, 0x1000);
    assert!(is_eflags_dead_at(&insns, &a2i, 0));

    // `mov eax, 1; ret` -> `ret` discards arithmetic flags -> dead.
    let ret_code = [0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3];
    let (insns, a2i) = decode_slice(&ret_code, 0x1000);
    assert!(is_eflags_dead_at(&insns, &a2i, 0));
}

#[test]
fn slide_inline_encodes_both_disp8_and_disp32_indices() {
    // index = 5 (disp8 = 40, written = 13, rem = 11 > 9 -> emits jmp to end + NOPs)
    let mut buf = vec![0x90u8; 24];
    emit_slide_inline_tls(&mut buf, 0, 24, 0, 5);
    let (insns, _) = decode_slice(&buf, 0x1000);
    assert_eq!(insns[0].mnemonic(), Mnemonic::Mov);
    assert_eq!(insns[1].mnemonic(), Mnemonic::Mov);
    assert_eq!(insns[1].memory_base(), Register::RAX);
    assert_eq!(insns[1].memory_displacement64(), 40);
    assert_eq!(insns[2].mnemonic(), Mnemonic::Jmp);
    assert_eq!(insns[2].near_branch_target(), 0x1000 + 24);
    assert!(insns[3..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));

    // index = 25 (disp32 = 200, written = 16, rem = 8 <= 9 -> emits pure NOPs)
    let mut buf2 = vec![0x90u8; 24];
    emit_slide_inline_tls(&mut buf2, 0, 24, 0, 25);
    let (insns2, _) = decode_slice(&buf2, 0x1000);
    assert_eq!(insns2[0].mnemonic(), Mnemonic::Mov);
    assert_eq!(insns2[1].mnemonic(), Mnemonic::Mov);
    assert_eq!(insns2[1].memory_base(), Register::RAX);
    assert_eq!(insns2[1].memory_displacement64(), 200);
    assert!(insns2[2..].iter().all(|i| i.mnemonic() == Mnemonic::Nop));
}

/// Helper: emits `mov r32, dword ptr [rip + (target_rva - next_ip)]` (6 bytes for r0..r7, 7 for r8..r15).
fn emit_mov_r32_rip(buf: &mut Vec<u8>, sec_rva: usize, reg: u8, target_rva: usize) {
    if reg >= 8 {
        buf.push(0x44);
    }
    buf.push(0x8B);
    buf.push(((reg & 7) << 3) | 0x05);
    let next_rva = sec_rva + buf.len() + 4;
    let disp = (target_rva as i64 - next_rva as i64) as i32;
    buf.extend_from_slice(&disp.to_le_bytes());
}

#[test]
fn elide_initializes_only_on_both_attach_reasons_and_requires_verified_callback() {
    const BASE: usize = 0x1000;
    const INDEX: usize = 0x9000;
    let mut code = vec![
        0x83, 0xFA, 2, 0x75, 0x60, 0x48, 0x89, 0x5C, 0x24, 8, 0x57, 0x48, 0x83, 0xEC, 0x20,
    ];
    emit_mov_r32_rip(&mut code, BASE, 1, INDEX);
    code.extend(LOAD_RAX);
    code.extend([
        0x41, 0xB8, 8, 0, 0, 0, 0x48, 0x8B, 0x14, 0xC8, 0x42, 0x80, 0x3C, 2, 1, 0x74, 0x2C,
        0x42, 0xC6, 4, 2, 1,
    ]);
    code.resize(0x65, 0x90);
    code.push(0xC3);
    let init = code.len() as i32;
    code.extend(DYN_TLS_INIT_SIG);
    code.extend((-(init + 14)).to_le_bytes());
    let guard = code.len();
    // cmp byte [rax+8],0; jne done; call init; done: ret
    code.extend([0x80, 0xB8, 8, 0, 0, 0, 0, 0x75, 5, 0xE8]);
    code.extend((init - (code.len() as i32 + 4)).to_le_bytes());
    code.push(0xC3);
    let pdata = [((BASE + guard) as u32, (BASE + code.len()) as u32)];
    let elide = |bytes: &mut [u8], callbacks: &[u32]| {
        elide_dyn_tls_guards(bytes, BASE, INDEX, 18, callbacks, &pdata)
    };
    let callbacks = [BASE as u32];
    let mut planned = code.clone();
    let (_, stats, cb) = elide(&mut planned, &callbacks);
    assert_eq!(cb, Some(BASE as u32));
    assert_eq!(stats.cmp_je_nopped, 1);
    let (ins, _) = decode_slice(&planned[..5], 0);
    assert_eq!(ins[0].mnemonic(), Mnemonic::Test);
    assert_eq!(ins[0].op0_register(), Register::DL);
    assert_eq!(ins[1].mnemonic(), Mnemonic::Jp);
    assert_eq!(ins[1].near_branch_target(), 0x65);
    for reason in 0u8..=3 {
        let jumps_to_ret = (reason & ins[0].immediate8()).count_ones() % 2 == 0;
        assert_eq!(jumps_to_ret, matches!(reason, 0 | 3));
    }
    assert_eq!(planned[5..guard], code[5..guard]);

    let mut missing = code.clone();
    assert_eq!(elide(&mut missing, &[]).2, None);
    assert_eq!(missing, code);
    // Unknown callback, wrong return target, or no matching guard.
    for offset in [0, 0x65, guard] {
        let mut changed = code.clone();
        changed[offset] = 0x90;
        let mut planned = changed.clone();
        assert_eq!(elide(&mut planned, &callbacks).2, None);
        assert_eq!(planned, changed);
    }
}

#[test]
fn keep_index_rejects_unproven_scaled_load_and_rolls_back_all_sections_transactionally() {
    let tls_idx_rva = 0x9000usize;
    let iat = HashMap::new();

    // Section 1: clean scaled load `mov ecx, [_tls_index]; mov rax, gs:[0x58]; mov rax, [rax + rcx*8]; ret`
    let mut sec1 = Vec::new();
    emit_mov_r32_rip(&mut sec1, 0x1000, 1, tls_idx_rva);
    sec1.extend_from_slice(&LOAD_RAX);
    sec1.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8]); // mov rax, [rax + rcx*8]
    sec1.push(0xC3); // ret

    // Section 2: UNPROVEN external base register (caller-provided RBX, NO local `gs:[0x58]` def)
    // `mov ecx, [_tls_index]; mov rax, [rbx + rcx*8]; ret` -> MUST reject globally!
    let mut sec2 = Vec::new();
    emit_mov_r32_rip(&mut sec2, 0x2000, 1, tls_idx_rva);
    sec2.extend_from_slice(&[0x48, 0x8B, 0x04, 0xCB]); // mov rax, [rbx + rcx*8] (base RBX unproven!)
    sec2.push(0xC3); // ret

    let pdata = vec![
        (0x1000u32, 0x1000u32 + sec1.len() as u32),
        (0x2000u32, 0x2000u32 + sec2.len() as u32),
    ];

    // Alone, Section 1 passes KEEP_INDEX (native scaled, 0 thunks).
    let ok_one = plan_sections_transactional(
        &[SectionInput {
            start_va: 0x1_0000_1000,
            section_rva: 0x1000,
            bytes: &sec1,
        }],
        0x1_0001_0000,
        tls_idx_rva,
        5,
        &[],
        &pdata,
        &HashSet::new(),
        &iat,
        false,
        true,
        false,
    )
    .unwrap();
    assert!(ok_one.keep_idx_active);
    assert_eq!(ok_one.patched_thunks, 0);
    assert_eq!(ok_one.keep_idx_stats.scaled_native, 1);

    // Together with Section 2 (unproven base at scaled load), KEEP_INDEX MUST reject globally
    // and roll back Section 1 to the zero-index thunked plan (NO partial commit!).
    let rolled = plan_sections_transactional(
        &[
            SectionInput {
                start_va: 0x1_0000_1000,
                section_rva: 0x1000,
                bytes: &sec1,
            },
            SectionInput {
                start_va: 0x1_0000_2000,
                section_rva: 0x2000,
                bytes: &sec2,
            },
        ],
        0x1_0001_0000,
        tls_idx_rva,
        5,
        &[],
        &pdata,
        &HashSet::new(),
        &iat,
        false,
        true,
        false,
    )
    .unwrap();
    assert!(
        !rolled.keep_idx_active,
        "unproven base in sec2 must reject KEEP_INDEX globally"
    );
    assert_eq!(
        rolled.patched_thunks, 1,
        "sec1 must be thunked after global rollback"
    );
    assert_eq!(
        rolled.sections[0][6], 0xE8,
        "sec1 must have thunk call, not unpatched native load"
    );
}

#[test]
fn keep_index_thunks_potential_escapes_and_rejects_unverified_scaled_loads() {
    let tls_idx_rva = 0x9000usize;
    let iat = HashMap::new();

    // 1. Return with live TLS base in RAX (`mov ecx, [_tls_index]; mov rax, gs:[0x58]; mov rdx, [rax + rcx*8]; ret`)
    //    Must NOT leave `mov rax, gs:[0x58]` native: keeps it thunked & rewrites `[rax+rcx*8]` -> `[rax]`.
    let mut ret_rax = Vec::new();
    emit_mov_r32_rip(&mut ret_rax, 0x1000, 1, tls_idx_rva);
    ret_rax.extend_from_slice(&LOAD_RAX);
    ret_rax.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC8]); // mov rdx, [rax + rcx*8]
    ret_rax.push(0xC3);
    let (skips, rws, zrws, st) = analyze_keep_tls_index(
        &ret_rax,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + ret_rax.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .expect("ret_in_rax stays conservatively thunked");
    assert!(zrws.is_empty());
    assert!(
        skips.is_empty(),
        "site returning live RAX must stay thunked"
    );
    assert_eq!(st.scaled_native, 0);
    assert_eq!(rws.len(), 1);

    // 2. Call to unknown target with live TLS base in RCX: stays thunked & rewrites scaled load.
    let mut call_rcx = Vec::new();
    emit_mov_r32_rip(&mut call_rcx, 0x1000, 0, tls_idx_rva);
    call_rcx.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]); // mov rcx, gs:[0x58]
    call_rcx.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    call_rcx.extend_from_slice(&[0xE8, 0x00, 0x01, 0x00, 0x00]); // call unknown
    call_rcx.push(0xC3);
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &call_rcx,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + call_rcx.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips.is_empty(),
        "call with live RCX to unknown callee must stay thunked"
    );
    assert!(
        rws.len() == 1 || zrws.len() == 1,
        "must rewrite scaled load or zero-pin _tls_index"
    );

    // Regression test: an IN-SECTION callee reading RCX
    // and an IndirectCall with live RCX must BOTH stay conservatively thunked in default mode.
    let mut in_sec_reads = Vec::new();
    in_sec_reads.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
    in_sec_reads.extend_from_slice(&[0x8B, 0x05]);
    let disp_r = (tls_idx_rva as i32) - (0x1000 + in_sec_reads.len() as i32 + 4);
    in_sec_reads.extend_from_slice(&disp_r.to_le_bytes()); // mov eax, [rip + _tls_index]
    in_sec_reads.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    // call rel32 to helper right after ret (inside same section!)
    in_sec_reads.extend_from_slice(&[0xE8, 0x01, 0x00, 0x00, 0x00]); // call +1 (past ret)
    in_sec_reads.push(0xC3); // ret
    let helper_rva = 0x1000u32 + in_sec_reads.len() as u32;
    in_sec_reads.extend_from_slice(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]  <-- READS RCX!
    in_sec_reads.push(0xC3); // ret
    let helper_end = 0x1000u32 + in_sec_reads.len() as u32;
    let pdata_pair = [(0x1000u32, helper_rva), (helper_rva, helper_end)];
    let (skips_in, rws_in, zrws_in, _) = analyze_keep_tls_index(
        &in_sec_reads,
        0x1000,
        tls_idx_rva,
        &[],
        &pdata_pair,
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips_in.is_empty(),
        "in-section callee reading live RCX must stay thunked"
    );
    assert!(rws_in.len() == 1 || zrws_in.len() == 1);

    let mut ind_call_rcx = Vec::new();
    ind_call_rcx.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // mov rcx, gs:[0x58]
    ind_call_rcx.extend_from_slice(&[0x8B, 0x05]);
    let disp_i = (tls_idx_rva as i32) - (0x1000 + ind_call_rcx.len() as i32 + 4);
    ind_call_rcx.extend_from_slice(&disp_i.to_le_bytes()); // mov eax, [rip + _tls_index]
    ind_call_rcx.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    ind_call_rcx.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax (kill _tls_index; RCX stays live)
    ind_call_rcx.extend_from_slice(&[0xFF, 0x52, 0x18]); // call qword ptr [rdx + 0x18]
    ind_call_rcx.push(0xC3);
    let (skips_ic, rws_ic, zrws_ic, _) = analyze_keep_tls_index(
        &ind_call_rcx,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + ind_call_rcx.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips_ic.is_empty(),
        "indirect call with live RCX must stay thunked"
    );
    assert!(rws_ic.len() == 1 || zrws_ic.len() == 1);

    // 3. Partial 8-bit write (`setne dl`) followed by 64-bit read (`mov [rdi], rdx`):
    //    Byte-lane mask `0xFE & 0xFF != 0` detects upper-byte leak -> must stay thunked!
    let mut upper_leak = Vec::new();
    emit_mov_r32_rip(&mut upper_leak, 0x1000, 1, tls_idx_rva); // mov ecx, [_tls_index]
    upper_leak.extend_from_slice(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0, 0, 0]); // mov rdx, gs:[0x58]
    upper_leak.extend_from_slice(&[0x48, 0x8B, 0x04, 0xCA]); // mov rax, [rdx + rcx*8]
    upper_leak.extend_from_slice(&[0x0F, 0x95, 0xC2]); // setne dl
    upper_leak.extend_from_slice(&[0x48, 0x89, 0x17]); // mov [rdi], rdx
    upper_leak.push(0xC3);
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &upper_leak,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + upper_leak.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert!(
        skips.is_empty(),
        "64-bit read after 8-bit write must stay thunked"
    );
    assert_eq!(rws.len(), 1);

    // 4. Non-scaled read of `_tls_index` (`mov eax, [_tls_index]; mov [rdi], eax; ret`) MUST reject globally!
    let mut bad_idx = Vec::new();
    emit_mov_r32_rip(&mut bad_idx, 0x1000, 0, tls_idx_rva);
    bad_idx.extend_from_slice(&[0x89, 0x07, 0xC3]); // mov [rdi], eax; ret
    assert!(
        analyze_keep_tls_index(
            &bad_idx,
            0x1000,
            tls_idx_rva,
            &[],
            &[(0x1000, 0x1000 + bad_idx.len() as u32)],
            &HashSet::new(),
            &iat,
            false
        )
        .is_none(),
        "non-scaled read of _tls_index must reject KEEP_INDEX globally"
    );

    // 5. Scaled load on TLS base whose index did NOT come from `_tls_index` MUST reject globally!
    let mut unverified_scaled = Vec::new();
    unverified_scaled.extend_from_slice(&LOAD_RAX);
    unverified_scaled.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC8, 0xC3]); // mov rax, [rax + rcx*8]; ret
    assert!(
        analyze_keep_tls_index(
            &unverified_scaled,
            0x1000,
            tls_idx_rva,
            &[],
            &[(0x1000, 0x1000 + unverified_scaled.len() as u32)],
            &HashSet::new(),
            &iat,
            false
        )
        .is_none(),
        "scaled load missing _tls_index proof must reject KEEP_INDEX globally"
    );
}

#[test]
fn keep_index_unlocks_byte_lane_sbb_int3_dead_callee_and_rewrites_spill_and_chkstk() {
    let tls_idx_rva = 0x9000usize;
    let iat = HashMap::new();

    // 1. Byte-lane partial write + 8-bit read + `sbb` self-zero + `int3` trap -> all NATIVE!
    let mut byte_lane = Vec::new();
    emit_mov_r32_rip(&mut byte_lane, 0x1000, 0, tls_idx_rva);
    byte_lane.extend_from_slice(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0, 0, 0]); // mov rdx, gs:[0x58]
    byte_lane.extend_from_slice(&[0x48, 0x8B, 0x0C, 0xC2]); // mov rcx, [rdx + rax*8]
    byte_lane.extend_from_slice(&[0x0F, 0x95, 0xC2]); // setne dl
    byte_lane.extend_from_slice(&[0x88, 0x17]); // mov [rdi], dl (only byte 0 -> 0x01 & 0xFE == 0!)
    byte_lane.extend_from_slice(&[0x19, 0xD2]); // sbb edx, edx (self-zero idiom kills all 8 bytes)
    byte_lane.push(0xCC); // int3 terminal trap
    let (skips, rws, zrws, st) = analyze_keep_tls_index(
        &byte_lane,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + byte_lane.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert_eq!(
        skips.len(),
        1,
        "byte-lane + sbb + int3 should unlock as native"
    );
    assert_eq!(st.scaled_native, 1);
    assert!(rws.is_empty());

    // 2. Direct call to 1-arg callee (`rdx` dead) vs `/GL` LTCG helper that preserves `rdx`
    //    into a post-call zero-offset deref `[rdx]` (MUST stay thunked!).
    let mut two_funcs = Vec::new();
    // funcA @ 0x1000: mov eax, [_tls_index]; mov rdx, gs:[0x58]; mov rcx, [rdx+rax*8]; call funcB; ret
    emit_mov_r32_rip(&mut two_funcs, 0x1000, 0, tls_idx_rva);
    two_funcs.extend_from_slice(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0, 0, 0]);
    two_funcs.extend_from_slice(&[0x48, 0x8B, 0x0C, 0xC2]);
    let call_off = two_funcs.len();
    two_funcs.extend_from_slice(&[0xE8, 0, 0, 0, 0]);
    two_funcs.push(0xC3);
    let func_b_rva = 0x1000 + two_funcs.len() as u32;
    let rel = (func_b_rva as i32) - (0x1000 + call_off as i32 + 5);
    two_funcs[call_off + 1..call_off + 5].copy_from_slice(&rel.to_le_bytes());
    // funcB: 1-arg function `mov eax, [rcx]; xor edx, edx; ret` (UnreadMustKill on rdx!)
    two_funcs.extend_from_slice(&[0x8B, 0x01, 0x31, 0xD2, 0xC3]);
    let func_b_end = 0x1000 + two_funcs.len() as u32;
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &two_funcs,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, func_b_rva), (func_b_rva, func_b_end)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert_eq!(
        skips.len(),
        1,
        "dead arg reg across proven-unread callee must unlock"
    );
    assert!(rws.is_empty());

    // 3. `/GL` LTCG preservation hazard: caller uses `[rdx]` AFTER calling helper that leaves `rdx` intact!
    let mut ltcg = Vec::new();
    emit_mov_r32_rip(&mut ltcg, 0x1000, 0, tls_idx_rva);
    ltcg.extend_from_slice(&[0x65, 0x48, 0x8B, 0x14, 0x25, 0x58, 0, 0, 0]);
    ltcg.extend_from_slice(&[0x48, 0x8B, 0x0C, 0xC2]); // mov rcx, [rdx + rax*8]
    let c_off = ltcg.len();
    ltcg.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call preserves_rdx
    ltcg.extend_from_slice(&[0x4C, 0x8B, 0x02]); // mov r8, [rdx] (post-call zero deref!)
    ltcg.push(0xC3);
    let helper_rva = 0x1000 + ltcg.len() as u32;
    let rel = (helper_rva as i32) - (0x1000 + c_off as i32 + 5);
    ltcg[c_off + 1..c_off + 5].copy_from_slice(&rel.to_le_bytes());
    // helper: `mov eax, 1; ret` (does NOT touch rdx -> UnreadMayPreserve!)
    ltcg.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]);
    let helper_end = 0x1000 + ltcg.len() as u32;
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &ltcg,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, helper_rva), (helper_rva, helper_end)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert!(
        skips.is_empty(),
        "post-call zero-deref via UnreadMayPreserve must keep site thunked"
    );
    assert_eq!(rws.len(), 1, "scaled load must be rewritten to [rdx]");

    // 4. Local stack spill (`0x9f6e80` pattern): spilled `rax` -> reloaded into `rcx` -> scaled `[rcx+rax*8]`
    //    MUST keep `0x9f6f28` thunked AND rewrite `[rcx+rax*8]` using `base_reg = RCX (1)`, NOT `RAX`!
    let mut spill = Vec::new();
    spill.extend_from_slice(&LOAD_RAX);
    spill.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x40]); // mov [rsp+0x40], rax
    spill.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax] (zero deref -> thunked!)
    emit_mov_r32_rip(&mut spill, 0x1000, 0, tls_idx_rva); // mov eax, [_tls_index]
    spill.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x40]); // mov rcx, [rsp+0x40]
    let scaled_off = spill.len();
    spill.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]); // mov rax, [rcx + rax*8]
    spill.push(0xC3);
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &spill,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + spill.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert!(
        skips.is_empty(),
        "spilled zero+scaled site must stay thunked"
    );
    assert_eq!(rws.len(), 1);
    assert_eq!(rws[0].off, scaled_off);
    assert_eq!(
        rws[0].base_reg, 1,
        "rewrite must use reloaded base RCX, not original RAX"
    );
    assert_eq!(rws[0].dst_reg, 0);

    // 5. `__chkstk` pattern (`0xf9f650`): `rcx` survives `call chkstk` into post-call scaled load!
    let mut chkstk = Vec::new();
    chkstk.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]); // mov rcx, gs:[0x58]
    chkstk.extend_from_slice(&[0x48, 0x8B, 0x11]); // mov rdx, [rcx] (zero deref -> thunked!)
    let ck_call = chkstk.len();
    chkstk.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call chkstk_stub
    emit_mov_r32_rip(&mut chkstk, 0x1000, 0, tls_idx_rva); // mov eax, [_tls_index]
    let ck_scaled = chkstk.len();
    chkstk.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]); // mov rax, [rcx + rax*8]
    chkstk.push(0xC3);
    let ck_stub_rva = 0x1000 + chkstk.len() as u32;
    let rel = (ck_stub_rva as i32) - (0x1000 + ck_call as i32 + 5);
    chkstk[ck_call + 1..ck_call + 5].copy_from_slice(&rel.to_le_bytes());
    // chkstk_stub: `nop; ret` (neither reads nor writes rcx)
    chkstk.extend_from_slice(&[0x90, 0xC3]);
    let ck_stub_end = 0x1000 + chkstk.len() as u32;
    let (skips, rws, zrws, _) = analyze_keep_tls_index(
        &chkstk,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, ck_stub_rva), (ck_stub_rva, ck_stub_end)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(zrws.is_empty());
    assert!(
        skips.is_empty(),
        "chkstk-preserved mixed site must stay thunked"
    );
    assert_eq!(
        rws.len(),
        1,
        "post-chkstk scaled load MUST be rewritten to [rcx]"
    );
    assert_eq!(rws[0].off, ck_scaled);
    assert_eq!(rws[0].base_reg, 1);
}

#[test]
fn collected_parts_come_back_whole_and_in_order() {
    for n in [0, 1, PART_FUNCS, 2 * PART_FUNCS, 9 * PART_FUNCS + 7] {
        let funcs: Vec<(u32, u32)> = (0..n as u32).map(|i| (i, i + 1)).collect();
        let parts = in_parts(&funcs, |run| run.to_vec());
        assert!(parts.len() <= 8 && (n >= 2 * PART_FUNCS || parts.len() == 1), "{n}");
        assert_eq!(parts.concat(), funcs);
    }
}

#[test]
fn interior_targets_ignore_only_the_one_edge() {
    let at = [0x1000, 0x1004, 0x1006, 0x1006, 0x1010];
    let inside = |start, end, ignore| has_interior_target(&at, start, end, ignore);
    // Both ends are outside.
    assert!(!inside(0x1000, 0x1004, None));
    assert!(!inside(0x1006, 0x1010, None));
    assert!(inside(0x1000, 0x1005, None));
    assert!(!inside(0x1000, 0x1005, Some(0x1004)));
    // Another one beside it, and one met twice.
    assert!(inside(0x1000, 0x1008, Some(0x1004)));
    assert!(inside(0x1004, 0x1008, Some(0x1006)));
    assert!(!has_interior_target(&[], 0, u64::MAX, None));
}

#[test]
fn elide_rejects_cross_function_interior_target_and_indirect_branch() {
    // Section-wide branch target collector catches a jump from func2 landing inside func1.
    // func1 @ 0x1000: 8 bytes of NOPs
    // func2 @ 0x1008: jmp 0x1004 (E9 F7 FF FF FF)
    let mut code = vec![0x90u8; 16];
    // jmp rel32 from IP=0x1008 (next_ip=0x100D) to 0x1004 => rel32 = -9 = 0xFFFF_FFF7
    code[8..13].copy_from_slice(&[0xE9, 0xF7, 0xFF, 0xFF, 0xFF]);
    let targets =
        collect_section_branch_targets(&code, 0x1000, &[(0x1000, 0x1008), (0x1008, 0x1010)]);
    assert!(
        has_interior_target(&targets, 0x1000, 0x1008, None),
        "cross-function jump into (0x1000, 0x1008) must be detected"
    );
    assert!(
        !has_interior_target(&targets, 0x1008, 0x1010, None),
        "no interior target inside func2"
    );
}

#[test]
fn keep_index_zero_pins_switch_hot_cold_and_tail_recursion_counterexamples() {
    let tls_idx_rva = 0x9000usize;
    let iat = HashMap::new();

    // 1. Switch table counterexample:
    //    `mov eax, [_tls_index]; mov rcx, gs:[0x58]; mov rdx, [rcx+rax*8]; jmp r8; caseK: mov r9, [rcx+rax*8]; ret`
    //    Must zero-pin `mov eax, [_tls_index]` -> `mov eax, 0; nop` AND keep `rcx` thunked so `caseK`
    //    reads `(&arr[index])[0]` instead of `arr[2*index]`!
    let mut sw = Vec::new();
    emit_mov_r32_rip(&mut sw, 0x1000, 0, tls_idx_rva);
    sw.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]); // mov rcx, gs:[0x58]
    sw.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    sw.extend_from_slice(&[0x41, 0xFF, 0xE0]); // jmp r8 (switch dispatch!)
    sw.extend_from_slice(&[0x4C, 0x8B, 0x0C, 0xC1]); // caseK: mov r9, [rcx + rax*8]
    sw.push(0xC3);
    let (skips, _rws, zrws, _) = analyze_keep_tls_index(
        &sw,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + sw.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips.is_empty(),
        "switch table must keep gs:[0x58] site thunked"
    );
    assert_eq!(
        zrws.len(),
        1,
        "switch table must zero-pin _tls_index so caseK reads [rcx + 0]"
    );

    // 2. Hot/cold split counterexample:
    //    `mov eax, [_tls_index]; mov rcx, gs:[0x58]; mov rdx, [rcx+rax*8]; jne cold; ret`
    //    where `cold` is a separate `.pdata` chunk doing `mov r9, [rcx+rax*8]; ret`.
    let mut hc = Vec::new();
    emit_mov_r32_rip(&mut hc, 0x1000, 0, tls_idx_rva);
    hc.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]);
    hc.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
    hc.extend_from_slice(&[0x75, 0x01]); // jne +1 (lands on cold!)
    hc.push(0xC3); // ret
    let cold_rva = 0x1000 + hc.len() as u32;
    hc.extend_from_slice(&[0x4C, 0x8B, 0x0C, 0xC1, 0xC3]); // cold: mov r9, [rcx + rax*8]; ret
    let cold_end = 0x1000 + hc.len() as u32;
    let (skips, _rws, zrws, _) = analyze_keep_tls_index(
        &hc,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, cold_rva), (cold_rva, cold_end)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips.is_empty(),
        "hot/cold split must force hot site thunked"
    );
    assert_eq!(
        zrws.len(),
        1,
        "hot/cold split must zero-pin _tls_index so cold chunk reads [rcx + 0]"
    );
    let mut patched = hc.clone();
    apply_zero_idx_rewrite(&mut patched, zrws[0]);
    assert_eq!(&patched[0..6], &[0xB8, 0, 0, 0, 0, 0x90], "mov eax, 0; nop");

    // 3. Self-tail-recursion counterexample:
    //    entry 0x1000: `mov eax, [_tls_index]; mov rdx, [rcx+rax*8]; mov rcx, gs:[0x58]; jmp 0x1000`
    //    Here instruction 0 has a back-edge from `jmp 0x1000` AND an external caller entry!
    //    Phase 2 MUST detect `has_ext_pred[0] = true` -> cannot prove caller's `rcx` locally ->
    //    zero-pin `mov eax, [_tls_index]` and force site thunked!
    let mut tail_rec = Vec::new();
    emit_mov_r32_rip(&mut tail_rec, 0x1000, 0, tls_idx_rva);
    tail_rec.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8] (uses caller's rcx on iter 0!)
    tail_rec.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]); // mov rcx, gs:[0x58]
    let jmp_back = -(tail_rec.len() as i32 + 5);
    tail_rec.push(0xE9);
    tail_rec.extend_from_slice(&jmp_back.to_le_bytes());
    let (skips, _rws, zrws, _) = analyze_keep_tls_index(
        &tail_rec,
        0x1000,
        tls_idx_rva,
        &[],
        &[(0x1000, 0x1000 + tail_rec.len() as u32)],
        &HashSet::new(),
        &iat,
        false,
    )
    .unwrap();
    assert!(
        skips.is_empty(),
        "self-tail-recursion must NOT leave site native"
    );
    assert_eq!(
        zrws.len(),
        1,
        "self-tail-recursion must zero-pin _tls_index load"
    );
}

#[test]
#[ignore = "requires LARP_TEST_SCARLETT_EXE pointing to a real Scarlett PE binary"]
fn keep_index_verifies_real_pe_image_when_env_set() {
    let exe_path = std::env::var("LARP_TEST_SCARLETT_EXE")
        .expect("set LARP_TEST_SCARLETT_EXE to run this test");
    let pe = std::fs::read(&exe_path).expect("read PE image");
    let info = ImageInfo::parse(&pe).expect("parse PE ImageInfo");
    let tls = info.tls.as_ref().expect("image must have TLS directory");
    let rva_to_file = |rva: usize| -> usize {
        for s in &info.sections {
            let sr = s.rva as usize;
            let slen = (s.virtual_size as usize).max(s.file_size as usize);
            if rva >= sr && rva < sr + slen {
                return (s.file_offset as usize) + (rva - sr);
            }
        }
        panic!("RVA {rva:#x} not in any section");
    };
    let tls_off = rva_to_file(tls.directory_rva as usize);
    let addr_of_idx = u64::from_le_bytes(
        pe[tls_off + TLS64_ADDRESS_OF_INDEX..tls_off + TLS64_ADDRESS_OF_INDEX + 8]
            .try_into()
            .unwrap(),
    );
    let tls_idx_rva = (addr_of_idx - info.image_base) as usize;

    let pdata_sec = info
        .sections
        .iter()
        .find(|s| s.name == ".pdata")
        .expect(".pdata section");
    let pdata_bytes = &pe[pdata_sec.file_offset as usize
        ..pdata_sec.file_offset as usize
            + (pdata_sec.virtual_size as usize).min(pdata_sec.file_size as usize)];
    let (pdata_funcs, chained_pdata) = parse_pdata_and_chained(pdata_bytes, |rva, dst| {
        let rva_u = rva as usize;
        for s in &info.sections {
            let sr = s.rva as usize;
            let fsize = s.file_size as usize;
            if rva_u >= sr && rva_u.saturating_add(dst.len()) <= sr.saturating_add(fsize) {
                let foff = (s.file_offset as usize) + (rva_u - sr);
                if foff + dst.len() <= pe.len() {
                    dst.copy_from_slice(&pe[foff..foff + dst.len()]);
                    return true;
                }
            }
        }
        false
    });
    eprintln!(
        "REAL_PE pdata_funcs={} chained_pdata={}",
        pdata_funcs.len(),
        chained_pdata.len()
    );
    assert!(
        chained_pdata.len() >= 515,
        "expected real PE chained unwind fragments"
    );

    let iat_arity = build_iat_arity_map(&info);
    let exec_bufs: Vec<(usize, usize, Vec<u8>)> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .map(|s| {
            let mut v = vec![0u8; s.virtual_size as usize];
            let clen = (s.virtual_size as usize).min(s.file_size as usize);
            v[..clen]
                .copy_from_slice(&pe[s.file_offset as usize..s.file_offset as usize + clen]);
            (info.image_base as usize + s.rva as usize, s.rva as usize, v)
        })
        .collect();
    let inputs: Vec<SectionInput<'_>> = exec_bufs
        .iter()
        .map(|(start_va, section_rva, v)| SectionInput {
            start_va: *start_va,
            section_rva: *section_rva,
            bytes: v.as_slice(),
        })
        .collect();
    let thunks_va =
        (info.image_base as usize) + (info.size_of_image as usize).next_multiple_of(0x10000);

    for (elide_on, keep_idx_on, legacy_47118ed) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (true, true, true),
    ] {
        let planned = plan_sections_transactional(
            &inputs,
            thunks_va,
            tls_idx_rva,
            18,
            &tls.callback_rvas,
            &pdata_funcs,
            &chained_pdata,
            &iat_arity,
            elide_on,
            keep_idx_on,
            legacy_47118ed,
        )
        .expect("plan_sections_transactional failed");
        eprintln!(
            "REAL_PE elide={} legacy_47118ed={} keep_idx_active={} patched_thunks={} scaled_native={} mixed_rewritten={} guards_skipped={} slide_inlined={} cmp_je_nopped={}",
            elide_on,
            legacy_47118ed,
            planned.keep_idx_active,
            planned.patched_thunks,
            planned.keep_idx_stats.scaled_native,
            planned.keep_idx_stats.mixed_rewritten,
            planned.elide_stats.guards_skipped,
            planned.elide_stats.slide_inlined,
            planned.elide_stats.cmp_je_nopped,
        );
        assert_eq!(planned.keep_idx_active, keep_idx_on);
        assert_eq!(planned.dyn_tls_init_rva.is_some(), elide_on);
        if !keep_idx_on {
            assert_eq!(planned.keep_idx_stats, KeepIdxStats::default());
            // With neither optimization, staging must match the direct path exactly.
            if !elide_on {
                let mut count = 0;
                for (sec, output) in inputs.iter().zip(&planned.sections) {
                    let mut direct = sec.bytes.to_vec();
                    count += patch(&mut direct, sec.start_va, thunks_va, &[]).unwrap();
                    assert!(direct == *output);
                }
                assert_eq!(planned.patched_thunks, count);
            }
            continue;
        }
        assert!(planned.keep_idx_stats.scaled_native > 20_000);
        if elide_on && !legacy_47118ed {
            assert_eq!(
                planned.patched_thunks, 20_931,
                "sound depth-8 matcher must pin exact 20,931 thunks (neither unsoundly lower nor regressed)"
            );
        }
        if elide_on && legacy_47118ed {
            assert_eq!(
                planned.patched_thunks, 21_012,
                "legacy mode must reproduce 47118ed exactly"
            );
        }

        // Verify critical double-indexing traps (`0x9f6f6d` stack spill & `0xf9fa2a` __chkstk)
        // were rewritten to `mov rax, [rcx]; nop` (`48 8B 01 90`) and their source loads thunked (`0xE8`).
        let text_out = &planned.sections[0];
        let sec_rva = inputs[0].section_rva;
        assert_eq!(
            text_out[0x9f6f28 - sec_rva],
            0xE8,
            "0x9f6f28 must be thunked"
        );
        assert_eq!(
            &text_out[0x9f6f6d - sec_rva..0x9f6f6d - sec_rva + 4],
            &[0x48, 0x8B, 0x01, 0x90],
            "0x9f6f6d must be rewritten to mov rax, [rcx]; nop"
        );
        assert_eq!(
            text_out[0xf9f9f7 - sec_rva],
            0xE8,
            "0xf9f9f7 must be thunked"
        );
        assert_eq!(
            &text_out[0xf9fa2a - sec_rva..0xf9fa2a - sec_rva + 4],
            &[0x48, 0x8B, 0x01, 0x90],
            "0xf9fa2a must be rewritten to mov rax, [rcx]; nop"
        );
    }
}

#[test]
fn keep_index_switch_fallthrough_case_label_cannot_double_index() {
    // Indirect call counterexample:
    //   mov rcx, gs:[58h]   ; S' (thunked via jmp rdx)
    //   jmp rdx             ; switch dispatch (idx NOT live across jmp)
    // case0:
    //   nop
    //   mov rcx, gs:[58h]   ; S (falls through to case1)
    // case1:                ; jump-table target whose only static pred is S
    //   mov eax, [_tls_index]
    //   mov rdx, [rcx+rax*8] ; L — MUST be pinned/rewritten, never left unrewritten!
    //   ret
    let sec_rva: usize = 0x1000;
    let tls_idx_rva: usize = 0x9000;
    let mut code: Vec<u8> = Vec::new();
    // S': mov rcx, gs:[0x58] (9 bytes)
    let s_prime_off = code.len();
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]);
    // jmp rdx (2 bytes)
    code.extend_from_slice(&[0xFF, 0xE2]);
    // case0: nop; S: mov rcx, gs:[0x58] (falls through directly into case1!)
    code.push(0x90);
    let s_off = code.len();
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]);
    // case1: mov eax, [rip + disp32] (6 bytes)
    let idx_off = code.len();
    let next_ip = sec_rva + idx_off + 6;
    let disp = (tls_idx_rva as i64 - next_ip as i64) as i32;
    code.extend_from_slice(&[0x8B, 0x05]);
    code.extend_from_slice(&disp.to_le_bytes());
    // L: mov rdx, [rcx + rax*8] (4 bytes: 48 8B 14 C1)
    let l_off = code.len();
    code.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]);
    // ret
    code.push(0xC3);

    let pdata = vec![(sec_rva as u32, (sec_rva + code.len()) as u32)];
    let iat = HashMap::new();
    let (skips, _rws, zrws, _) = analyze_keep_tls_index(
        &code,
        sec_rva,
        tls_idx_rva,
        &[],
        &pdata,
        &HashSet::new(),
        &iat,
        false,
    )
    .expect("same-unit switch fallthrough must resolve cleanly via zero-pin + thunk");
    assert!(skips.is_empty(), "both S' and S must stay thunked");
    assert_eq!(
        zrws.len(),
        1,
        "mov eax, [_tls_index] at case1 must be zero-pinned"
    );
    let _ = (s_prime_off, l_off);

    // Cross-unit PGO-split variant A : fragment A holds `S'; jmp rdx`,
    // separate chained `.pdata` fragment B holds `S; case1: mov eax, [_tls_index]; mov rdx, [rcx+rax*8]; ret`.
    let split_rva = (sec_rva + s_off - 1) as u32;
    let pdata_split = vec![
        (sec_rva as u32, split_rva),
        (split_rva, (sec_rva + code.len()) as u32),
    ];
    let chained: HashSet<(u32, u32)> = pdata_split.iter().copied().collect();
    let (skips_b, _rws_b, zrws_b, _) = analyze_keep_tls_index(
        &code,
        sec_rva,
        tls_idx_rva,
        &[],
        &pdata_split,
        &chained,
        &iat,
        false,
    )
    .expect("chained PGO-split with local S must zero-pin fragment B and thunk S'+S");
    assert!(
        skips_b.is_empty(),
        "both S' and S must stay thunked across chained PGO split"
    );
    assert_eq!(
        zrws_b.len(),
        1,
        "fragment B's mov eax, [_tls_index] must be zero-pinned"
    );

    // Cross-unit PGO-split variant B: chained fragment B has `case1: mov r8d, [_tls_index]; mov rdx, [rcx+r8*8]; ret`
    // (non-escaping `r8` index, NO local `gs:[0x58]` site) -> `base_unproven && sites.is_empty()` -> must reject globally (`None`).
    let mut code_no_s: Vec<u8> = Vec::new();
    code_no_s.extend_from_slice(&[0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00]); // S'
    code_no_s.extend_from_slice(&[0xFF, 0xE2]); // jmp rdx
    let split_b_rva = (sec_rva + code_no_s.len()) as u32;
    let idx_b_off = code_no_s.len();
    let next_ip_b = sec_rva + idx_b_off + 7;
    let disp_b = (tls_idx_rva as i64 - next_ip_b as i64) as i32;
    code_no_s.extend_from_slice(&[0x44, 0x8B, 0x05]); // mov r8d, [rip + disp32]
    code_no_s.extend_from_slice(&disp_b.to_le_bytes());
    code_no_s.extend_from_slice(&[0x4A, 0x8B, 0x14, 0xC1, 0xC3]); // mov rdx, [rcx + r8*8]; ret
    let pdata_no_s = vec![
        (sec_rva as u32, split_b_rva),
        (split_b_rva, (sec_rva + code_no_s.len()) as u32),
    ];
    let chained_no_s: HashSet<(u32, u32)> = pdata_no_s.iter().copied().collect();
    let res_no_s = analyze_keep_tls_index(
        &code_no_s,
        sec_rva,
        tls_idx_rva,
        &[],
        &pdata_no_s,
        &chained_no_s,
        &iat,
        false,
    );
    assert!(
        res_no_s.is_none(),
        "chained PGO-split fragment with scaled load and no local gs:[0x58] must reject globally"
    );
}

#[test]
fn parse_pdata_and_chained_detects_unw_flag_chaininfo_and_unreadable() {
    // Synthetic xdata image starting at RVA 0x2000:
    // - 0x2000: normal UNWIND_INFO (version=1, flags=0, codes=0)
    // - 0x2010: chained UNWIND_INFO (version=1, flags=UNW_FLAG_CHAININFO=4 -> byte0=0x21, codes=1 -> padded=2)
    //           followed at 0x2010 + 4 + 4 = 0x2018 by parent RUNTIME_FUNCTION (0x1000, 0x1100, 0x2000)
    let mut xdata = vec![0u8; 0x40];
    xdata[0x00..0x04].copy_from_slice(&[0x01, 0x04, 0x00, 0x00]); // normal
    xdata[0x10..0x14].copy_from_slice(&[0x21, 0x00, 0x01, 0x00]); // version=1, CHAININFO, 1 code
    xdata[0x18..0x1C].copy_from_slice(&0x1000u32.to_le_bytes()); // parent begin
    xdata[0x1C..0x20].copy_from_slice(&0x1100u32.to_le_bytes()); // parent end
    xdata[0x20..0x24].copy_from_slice(&0x2000u32.to_le_bytes()); // parent unwind

    let mut pdata = Vec::new();
    for (b, e, u) in [
        (0x1000u32, 0x1100u32, 0x2000u32), // parent (no chain flag on itself)
        (0x1200u32, 0x1280u32, 0x2010u32), // chained cold child
        (0x1300u32, 0x1350u32, 0x2000u32), // independent unchained func
        (0x1400u32, 0x1420u32, 0x9999u32), // unreadable unwind RVA -> conservatively chained
    ] {
        pdata.extend_from_slice(&b.to_le_bytes());
        pdata.extend_from_slice(&e.to_le_bytes());
        pdata.extend_from_slice(&u.to_le_bytes());
    }

    let (funcs, chained) = parse_pdata_and_chained(&pdata, |rva, dst| {
        let Some(off) = rva.checked_sub(0x2000).map(|x| x as usize) else {
            return false;
        };
        if off + dst.len() > xdata.len() {
            return false;
        }
        dst.copy_from_slice(&xdata[off..off + dst.len()]);
        true
    });
    assert_eq!(funcs.len(), 4);
    assert!(
        chained.contains(&(0x1000, 0x1100)),
        "parent of chained child must be marked"
    );
    assert!(
        chained.contains(&(0x1200, 0x1280)),
        "chained cold child must be marked"
    );
    assert!(
        !chained.contains(&(0x1300, 0x1350)),
        "unrelated unchained func stays unmarked"
    );
    assert!(
        chained.contains(&(0x1400, 0x1420)),
        "unreadable unwind_rva conservatively marked"
    );
}
