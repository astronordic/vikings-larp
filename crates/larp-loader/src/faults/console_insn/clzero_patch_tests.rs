use super::*;

#[test]
fn clzero_writes_private_copy_without_zeroing_the_shared_view() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_COPY, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
    };

    // SAFETY: one anonymous page, with a shared view and a private copy.
    // Initialize the backing before the first access to the private view.
    let (shared, copy) = unsafe {
        let handle = CreateFileMappingW(
            INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, 4096, std::ptr::null(),
        );
        assert!(!handle.is_null());
        let shared = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, 4096);
        assert!(!shared.Value.is_null());
        shared.Value.cast::<u8>().write_bytes(0xa5, 128);
        let copy = MapViewOfFile(handle, FILE_MAP_COPY, 0, 0, 4096);
        CloseHandle(handle);
        assert!(!copy.Value.is_null());
        (shared, copy)
    };
    #[repr(align(64))]
    struct CodeBytes([u8; 64]);
    let mut code = CodeBytes([0xcc; 64]);
    code.0[..3].copy_from_slice(&[0x0f, 0x01, 0xfc]);
    // SAFETY: the context is plain data. Both views and the entire
    // instruction window remain live until after the emulated write.
    let (result, private, original) = unsafe {
        let mut ctx: CONTEXT = std::mem::zeroed();
        ctx.Rip = code.0.as_ptr() as u64;
        ctx.Rax = copy.Value as u64 + 17;
        let result = emulate(&mut ctx);
        let private = copy.Value.cast::<[u8; 128]>().read();
        let original = shared.Value.cast::<[u8; 128]>().read();
        UnmapViewOfFile(copy);
        UnmapViewOfFile(shared);
        (result, private, original)
    };
    assert_eq!(result, -1);
    assert_eq!(private[..64], [0; 64]);
    assert_eq!(private[64..], [0xa5; 64]);
    assert_eq!(original, [0xa5; 128]);
}

#[test]
fn zero_loop_thunks_decode_cleanly_for_all_limit_regs() {
    for with_stats in [false, true] {
        let stats_off = with_stats.then_some(THUNK_STATS_PAGE_OFFSET);
        for reg in 1..16u8 {
            if reg == 4 {
                continue;
            }
            let thunk_offset = usize::from(reg) * ZERO_THUNK_SIZE;
            let bytes = build_zero_loop_thunk(reg, thunk_offset, stats_off);
            assert!(bytes.len() <= ZERO_THUNK_SIZE);
            if with_stats {
                let base_ip = 0x10_0000u64;
                let mut dec = Decoder::with_ip(
                    64,
                    &bytes,
                    base_ip + thunk_offset as u64,
                    DecoderOptions::NONE,
                );
                let mut inc_targets = Vec::new();
                while dec.can_decode() {
                    let ins = dec.decode();
                    assert_ne!(dec.last_error(), DecoderError::InvalidInstruction);
                    if ins.code() == Code::Inc_rm64 && ins.has_lock_prefix() {
                        inc_targets.push(ins.ip_rel_memory_address() - base_ip);
                    }
                }
                assert_eq!(
                    inc_targets,
                    vec![
                        (THUNK_STATS_PAGE_OFFSET + THUNK_ALIGNED_HITS_OFFSET) as u64,
                        (THUNK_STATS_PAGE_OFFSET + THUNK_UNALIGNED_FALLBACKS_OFFSET) as u64,
                    ],
                    "reg={reg} stats counter targets"
                );
            }
            let clzero_pos = bytes
                .windows(3)
                .position(|w| w == [0x0F, 0x01, 0xFC])
                .expect("cold unaligned clzero loop present");
            let d = classify(&bytes[clzero_pos..], 0x1000 + clzero_pos as u64);
            assert_eq!(d.op, Some(Op::ZeroLoop { limit: usize::from(reg) }));
        }
    }
}

#[test]
fn find_and_patch_zero_loops_rewrites_matching_site_and_skips_clzerod() {
    let loop_bytes: [u8; 12] = [
        0x0F, 0x01, 0xFC,
        0x48, 0x83, 0xC0, 0x40,
        0x48, 0x39, 0xD0,
        0x72, 0xF4,
    ];
    let mut buf = vec![0x90u8; 64];
    buf[4] = 0x67;
    buf[5..17].copy_from_slice(&loop_bytes);
    buf[24..36].copy_from_slice(&loop_bytes);

    let at = 0x0000_7FF6_8000_0000usize;
    let thunks = 0x0000_7FF6_8010_0000usize;
    let sites = find_zero_loops(&buf, at);
    assert_eq!(sites, vec![(24, 12, 2)]);

    let count = patch_zero_loop_sites(&mut buf, at, thunks, &sites).unwrap();
    assert_eq!(count, 1);
    assert_eq!(buf[24], 0xE8);
    let expected_rel = (thunks + 2 * ZERO_THUNK_SIZE) as i64 - (at + 24 + 5) as i64;
    assert_eq!(&buf[25..29], &i32::try_from(expected_rel).unwrap().to_le_bytes());
    assert_eq!(&buf[29..36], &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(&buf[5..17], &loop_bytes);
}

#[test]
fn native_zero_thunk_executes_and_zeroes_aligned_range_preserving_regs() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
    };
    let page = unsafe {
        VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    } as *mut u8;
    assert!(!page.is_null());
    let base = emit_zero_thunks(page, false).unwrap();
    #[repr(C, align(64))]
    struct AlignedBuf([u8; 64 * 7]);
    let mut buf = AlignedBuf([0xA5; 64 * 7]);
    let start = buf.0.as_mut_ptr().wrapping_add(64) as u64;
    let limit = buf.0.as_mut_ptr().wrapping_add(64 * 6) as u64;
    let thunk_addr = base + 2 * ZERO_THUNK_SIZE;
    let end_rax: u64;
    let out_rdx: u64;
    let out_r8: u64;
    let zf_set: u8;
    unsafe {
        std::arch::asm!(
            "call {thunk}",
            "sete cl",
            thunk = in(reg) thunk_addr,
            inout("rax") start => end_rax,
            inout("rdx") limit => out_rdx,
            inout("r8") 0x1234_5678_9ABC_DEF0u64 => out_r8,
            out("cl") zf_set,
        );
    }
    assert_eq!(end_rax, limit);
    assert_eq!(out_rdx, limit);
    assert_eq!(out_r8, 0x1234_5678_9ABC_DEF0);
    assert_eq!(zf_set, 1, "final cmp rax, rdx should set ZF when equal");
    assert!(buf.0[..64].iter().all(|&b| b == 0xA5));
    assert!(buf.0[64..64 * 6].iter().all(|&b| b == 0));
    assert!(buf.0[64 * 6..].iter().all(|&b| b == 0xA5));
    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}

#[test]
fn forced_unaligned_thunk_clzero_emulates_through_emulate_on_any_cpu() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, VirtualAlloc, VirtualFree,
    };
    let page = unsafe {
        VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    } as *mut u8;
    assert!(!page.is_null());
    let base = emit_zero_thunks(page, false).unwrap();

    #[repr(C, align(64))]
    struct AlignedBuf([u8; 64 * 6]);
    let mut buf = AlignedBuf([0x5A; 64 * 6]);

    for &reg in &[2u8, 9, 12, 15] {
        let thunk_start = base + usize::from(reg) * ZERO_THUNK_SIZE;
        let thunk_bytes = unsafe {
            std::slice::from_raw_parts(thunk_start as *const u8, ZERO_THUNK_SIZE)
        };
        let clzero_off = thunk_bytes
            .windows(3)
            .position(|w| w == [0x0F, 0x01, 0xFC])
            .expect("cold clzero present in thunk");
        let clzero_rip = (thunk_start + clzero_off) as u64;

        for &(off, align_limit) in &[(1usize, false), (7, true), (63, false)] {
            buf.0.fill(0x5A);
            let start_u = buf.0.as_mut_ptr().wrapping_add(64 + off) as u64;
            let limit_u = if align_limit {
                buf.0.as_mut_ptr().wrapping_add(64 * 3) as u64
            } else {
                buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64
            };
            let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
            ctx.Rip = clzero_rip;
            ctx.Rax = start_u;
            *gpr(&mut ctx, usize::from(reg)).expect("valid limit reg") = limit_u;

            let emulated_before = EMULATED.load(Relaxed);
            let status = unsafe { emulate(&mut ctx) };
            assert_eq!(status, -1);
            assert!(EMULATED.load(Relaxed) > emulated_before);
            assert_eq!(unsafe { *(ctx.Rip as *const u8) }, 0xC3);
            let expected_rax = buf.0.as_mut_ptr().wrapping_add(64 * 3 + off) as u64;
            assert_eq!(ctx.Rax, expected_rax);
            assert_eq!(ctx.EFlags & CF, 0);
            assert_eq!(ctx.EFlags & ZF != 0, !align_limit);
            assert!(buf.0[..64].iter().all(|&b| b == 0x5A));
            assert!(buf.0[64..64 * 3].iter().all(|&b| b == 0));
            assert!(buf.0[64 * 3..].iter().all(|&b| b == 0x5A));
        }
    }
    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}
