use super::{EPILOG, PROLOG, SLOT, layout, site_bytes, span};

#[test]
fn a_site_becomes_a_call_and_a_nop_of_its_length() {
    assert_eq!(
        site_bytes(0x1234, 6),
        Some([0xE8, 0x34, 0x12, 0, 0, 0x90, 0, 0])
    );
    assert_eq!(
        site_bytes(-5, 7),
        Some([0xE8, 0xFB, 0xFF, 0xFF, 0xFF, 0x66, 0x90, 0])
    );
    assert_eq!(site_bytes(0, 5), None);
    assert_eq!(site_bytes(0, 8), None);
}

#[test]
fn a_span_holds_the_site_or_there_is_none() {
    assert_eq!(span(0x1000, 7), Some((0x1000, 8)));
    assert_eq!(span(0x1003, 6), Some((0x1000, 16)));
    assert_eq!(span(0x1006, 6), Some((0x1000, 16)));
    assert_eq!(span(0x100A, 6), Some((0x1008, 8)));
    assert_eq!(span(0x100B, 6), None);
}

#[test]
fn fields_past_bit_63_are_left_to_emulation() {
    assert!(layout(1, 2, 16, 56).is_none());
    assert!(layout(1, 2, 0, 1).is_none());
    assert!(layout(1, 2, 0, 0).is_some());
    assert!(layout(16, 2, 8, 0).is_none());
}

/// The unwind data says what the thunk does to the stack: 16 bytes
/// allocated by a 5-byte prolog, nothing at the `ret`.
#[test]
fn the_unwind_data_matches_the_prolog() {
    for (dst, src) in [(1, 2), (9, 14), (0, 0)] {
        let slot = layout(dst, src, 8, 0).expect("a thunk");
        assert_eq!(slot.bytes[..5], PROLOG);
        assert_eq!(slot.bytes[slot.ret], 0xC3);
        assert_eq!(slot.bytes[slot.ret - 5..slot.ret], EPILOG);
        assert_eq!(
            slot.bytes[slot.unwind..slot.unwind + 8],
            [0x01, 5, 1, 0, 5, 0x12, 0, 0]
        );
        assert_eq!(
            slot.bytes[slot.unwind_ret..slot.unwind_ret + 4],
            [0x01, 0, 0, 0]
        );
        assert_eq!(
            (slot.unwind % 4, slot.unwind_ret % 4, slot.functions % 4),
            (0, 0, 0)
        );
        assert!(slot.functions + 24 <= SLOT);
    }
}

/// Runs each thunk natively, for the title's fields and the edges, with
/// register pairs across xmm0..xmm15, against the emulator's `insertq`:
/// every other XMM register, the flags and the stack pointer unchanged.
#[test]
fn thunks_do_what_the_emulator_does_and_keep_everything_else() {
    use std::arch::x86_64::__m128i;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // The title's fields (1.0.2.1), a whole quadword, and the edges.
    let fields = [
        (8u8, 0u8),
        (0x18, 0),
        (0x10, 0x10),
        (0x10, 0x30),
        (8, 8),
        (8, 0x10),
        (8, 0x18),
        (0, 0),
        (1, 63),
        (63, 1),
    ];
    // (dst, src): the title's, src == dst, and REX on either side.
    let pairs = [
        (1usize, 2usize),
        (0, 0),
        (9, 7),
        (14, 13),
        (0, 1),
        (8, 12),
        (5, 5),
        (15, 0),
    ];
    let (d0, s0) = (0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210u64);
    // SAFETY: one RWX test page.
    let page = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as *mut u8;
    assert!(!page.is_null());
    let m = |v: [u64; 2]| -> __m128i {
        // SAFETY: both are 16 bytes of plain data.
        unsafe { std::mem::transmute(v) }
    };
    let back = |v: __m128i| -> [u64; 2] {
        // SAFETY: as above.
        unsafe { std::mem::transmute(v) }
    };
    for &(len, index) in &fields {
        for &(dst, src) in &pairs {
            let slot = layout(dst, src, len, index).expect("a thunk");
            // SAFETY: the slot fits the page.
            unsafe {
                std::ptr::copy_nonoverlapping(slot.bytes.as_ptr(), page, slot.bytes.len())
            };
            let mut regs = [[0u64; 2]; 16];
            for (r, v) in regs.iter_mut().enumerate() {
                *v = [0x0101_0101_0101_0101 * (r as u64 + 1), !(r as u64)];
            }
            regs[src] = [s0, 0x7777];
            if dst != src {
                regs[dst] = [d0, 0x5555];
            }
            let want = super::super::insertq(regs[dst][0], regs[src][0], len, index);
            let mut x = regs.map(m);
            let (flags_in, flags_out, rsp_in, rsp_out): (u64, u64, u64, u64);
            // SAFETY: the thunk is called, uses 16 bytes of stack below
            // its return address, and returns.
            unsafe {
                std::arch::asm!(
                    "stc",
                    "pushfq", "pop {fi}",
                    "mov {ri}, rsp",
                    "call {thunk}",
                    "mov {ro}, rsp",
                    "pushfq", "pop {fo}",
                    thunk = in(reg) page,
                    fi = out(reg) flags_in, fo = out(reg) flags_out,
                    ri = out(reg) rsp_in, ro = out(reg) rsp_out,
                    inout("xmm0") x[0], inout("xmm1") x[1], inout("xmm2") x[2], inout("xmm3") x[3],
                    inout("xmm4") x[4], inout("xmm5") x[5], inout("xmm6") x[6], inout("xmm7") x[7],
                    inout("xmm8") x[8], inout("xmm9") x[9], inout("xmm10") x[10], inout("xmm11") x[11],
                    inout("xmm12") x[12], inout("xmm13") x[13], inout("xmm14") x[14], inout("xmm15") x[15],
                );
            }
            for (r, v) in x.into_iter().map(back).enumerate() {
                let expected = if r == dst { [want, 0] } else { regs[r] };
                assert_eq!(
                    v, expected,
                    "xmm{r} after insertq xmm{dst}, xmm{src}, {len}, {index}"
                );
            }
            assert_eq!(flags_out, flags_in, "flags");
            assert_eq!(rsp_out, rsp_in, "stack pointer");
        }
    }
    // SAFETY: frees the test page.
    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}

#[test]
fn tried_table_updates_in_place_and_stops_at_capacity() {
    use super::host::{forget_patch_in, has_free_slot_in, remember_in, tried_in};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    let table = [const { AtomicU64::new(0) }; 4];
    let count_used = || table.iter().filter(|s| s.load(Relaxed) != 0).count();

    // Address 0 must never collide with the empty-slot sentinel.
    assert_eq!(tried_in(&table, 0), None);
    assert!(!remember_in(&table, 0, true));
    assert_eq!(count_used(), 0);

    // Simulate `replace_with` recording `patched = true`, rolling back on
    // `exchange` error (`forget_patch_in`), and `patch` recording `false`:
    // must reuse the same slot instead of consuming a second one.
    let addr1 = 0x1_4000_1000u64;
    assert!(remember_in(&table, addr1, true));
    assert_eq!(tried_in(&table, addr1), Some(true));
    assert_eq!(count_used(), 1);

    forget_patch_in(&table, addr1);
    assert_eq!(tried_in(&table, addr1), Some(false));
    assert_eq!(count_used(), 1);

    assert!(remember_in(&table, addr1, false));
    assert_eq!(tried_in(&table, addr1), Some(false));
    assert_eq!(count_used(), 1);

    // Fill remaining slots to capacity; a fifth address is rejected cleanly.
    for addr in [0x1_4000_2000u64, 0x1_4000_3000, 0x1_4000_4000] {
        assert!(has_free_slot_in(&table));
        assert!(remember_in(&table, addr, true));
    }
    assert!(!has_free_slot_in(&table));
    assert_eq!(count_used(), 4);
    assert!(!remember_in(&table, 0x1_4000_5000, true));
    assert_eq!(tried_in(&table, 0x1_4000_5000), None);
    // Existing entries remain intact and updatable in place.
    assert!(remember_in(&table, 0x1_4000_2000, false));
    assert_eq!(tried_in(&table, 0x1_4000_2000), Some(false));
}

#[test]
fn replace_rejects_full_table_and_bad_length_before_placing() {
    use super::host::{Pool, State, remember_in, replace_with};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    fn anchor() {}
    // 16-byte aligned address inside this image's executable `.text` page.
    let at = (anchor as *const () as usize as u64) & !0xF;

    // An 8-byte span fits `span(at, 8)` and passes `in_image_code` + `layout`,
    // but must fail length validation BEFORE allocating a thunk slot/page.
    let pool = Pool::new();
    let empty = [const { AtomicU64::new(0) }; 2];
    let state = State {
        pool: &pool,
        tried: &empty,
    };
    // SAFETY: `at` is inside this image's `.text`; fails before reading or writing it.
    let err = unsafe { replace_with(&state, at, at + 8, 1, 2, 8, 0) }.unwrap_err();
    assert_eq!(err, "not 6 or 7 bytes");
    assert_eq!(pool.page.load(Relaxed), 0);
    assert_eq!(pool.used.load(Relaxed), 0);

    // The original instruction must still match the faulting operands.
    // SAFETY: the aligned anchor is readable image code, not an INSERTQ.
    let err = unsafe { replace_with(&state, at, at + 6, 1, 2, 8, 0) }.unwrap_err();
    assert_eq!(err, "the instruction changed");
    assert_eq!(pool.page.load(Relaxed), 0);
    assert_eq!(pool.used.load(Relaxed), 0);

    // A full `tried` table must also bail BEFORE calling `place`, preventing
    // unbounded page and `RtlAddFunctionTable` leaks on sites past `SITES`.
    let full = [const { AtomicU64::new(0) }; 2];
    assert!(remember_in(&full, 0x1_4000_1000, true));
    assert!(remember_in(&full, 0x1_4000_2000, true));
    let full_state = State {
        pool: &pool,
        tried: &full,
    };
    // SAFETY: `at` is inside this image's `.text`; fails before placing or patching.
    let err = unsafe { replace_with(&full_state, at, at + 6, 1, 2, 8, 0) }.unwrap_err();
    assert_eq!(err, "no slot left to remember it");
    assert_eq!(pool.page.load(Relaxed), 0);
    assert_eq!(pool.used.load(Relaxed), 0);
}

/// Placing additional thunks into a live thunk page must never drop execute
/// permission from earlier thunks that another thread is actively calling.
#[test]
fn placing_more_thunks_keeps_existing_thunks_executable_concurrently() {
    use super::host::Pool;
    use std::arch::x86_64::__m128i;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        IMAGE_RUNTIME_FUNCTION_ENTRY, RtlDeleteFunctionTable,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, VirtualFree, VirtualQuery,
    };

    let protect_of = |addr: u64| -> u32 {
        // SAFETY: plain zeroed query struct.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: querying our live thunk page.
        let got = unsafe {
            VirtualQuery(
                addr as *const _,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        assert_ne!(got, 0);
        info.Protect
    };

    let anchor = placing_more_thunks_keeps_existing_thunks_executable_concurrently as *const ()
        as usize as u64;
    let pool = Pool::new();
    let slot0 = layout(1, 2, 8, 0x18).expect("slot0");
    // SAFETY: serialized access to `pool`.
    let thunk0 = unsafe { pool.place(anchor, &slot0) }.expect("first thunk");
    let page0 = pool.page.load(Ordering::Relaxed);
    assert_eq!(thunk0, page0);
    assert_eq!(protect_of(page0), PAGE_EXECUTE_READ);

    let mut registered =
        vec![(thunk0 + slot0.functions as u64) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY];

    let stop = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicU64::new(0));
    let worker_stop = Arc::clone(&stop);
    let worker_calls = Arc::clone(&calls);

    let worker = std::thread::spawn(move || {
        let d0 = 0x0123_4567_89AB_CDEFu64;
        let s0 = 0xFEDC_BA98_7654_3210u64;
        let want = super::super::insertq(d0, s0, 8, 0x18);
        while !worker_stop.load(Ordering::Acquire) {
            // SAFETY: plain 16-byte values.
            let mut x1: __m128i = unsafe { std::mem::transmute([d0, 0x5555u64]) };
            let x2: __m128i = unsafe { std::mem::transmute([s0, 0x7777u64]) };
            // SAFETY: `thunk0` stays live and executable until `worker` joins.
            unsafe {
                std::arch::asm!(
                    "call {thunk}",
                    thunk = in(reg) thunk0,
                    inout("xmm1") x1,
                    in("xmm2") x2,
                );
            }
            // SAFETY: plain 16-byte value.
            let got: [u64; 2] = unsafe { std::mem::transmute(x1) };
            assert_eq!(got, [want, 0]);
            worker_calls.fetch_add(1, Ordering::Relaxed);
        }
    });

    // Wait until the worker is actively hammering `thunk0` on `page0`.
    while calls.load(Ordering::Relaxed) < 1_000 {
        std::thread::yield_now();
    }

    // Fill the remaining 31 slots of `page0` while `worker` executes `thunk0`.
    for i in 1..(4096 / SLOT) {
        let before = calls.load(Ordering::Relaxed);
        let slot = layout(1, 2, 8, ((i % 7) * 8) as u8).expect("slot");
        // SAFETY: serialized access to `pool`.
        let thunk = unsafe { pool.place(anchor, &slot) }.expect("reuse thunk page");
        assert_eq!(thunk, page0 + (i * SLOT) as u64);
        assert_eq!(pool.page.load(Ordering::Relaxed), page0);
        assert_eq!(pool.used.load(Ordering::Relaxed), ((i + 1) * SLOT) as u64);
        assert_eq!(protect_of(page0), PAGE_EXECUTE_READ);
        registered.push((thunk + slot.functions as u64) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY);
        while calls.load(Ordering::Relaxed) == before {
            std::thread::yield_now();
        }
    }

    // The 33rd thunk rolls over cleanly to a second executable page.
    let slot_next = layout(1, 2, 16, 0).expect("rollover slot");
    // SAFETY: serialized access to `pool`.
    let thunk_next = unsafe { pool.place(anchor, &slot_next) }.expect("second thunk page");
    let page1 = pool.page.load(Ordering::Relaxed);
    assert_ne!(page1, page0);
    assert_eq!(thunk_next, page1);
    assert_eq!(pool.used.load(Ordering::Relaxed), SLOT as u64);
    assert_eq!(protect_of(page1), PAGE_EXECUTE_READ);
    registered
        .push((thunk_next + slot_next.functions as u64) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY);

    stop.store(true, Ordering::Release);
    worker.join().expect("worker executed thunk0 without fault");
    assert!(calls.load(Ordering::Relaxed) >= 1_000);

    // SAFETY: worker has joined; remove test function tables before freeing pages.
    unsafe {
        for table in registered {
            RtlDeleteFunctionTable(table);
        }
        VirtualFree(page0 as _, 0, MEM_RELEASE);
        VirtualFree(page1 as _, 0, MEM_RELEASE);
    }
}

/// Feed simultaneous stale faults through the real exception path, even
/// on an SSE4a host. Rerun with LARP_PATCH_INSERTQ=0 to check the opt-out.
#[test]
fn concurrent_faults_honor_the_switch_and_resume_at_registered_calls() {
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, RtlLookupFunctionEntry};

    // Private image code for an 8-byte and a 16-byte patch span. Never
    // call the fixture: each thread supplies its own synthetic context.
    #[unsafe(naked)]
    extern "system" fn fixture() {
        core::arch::naked_asm!(
            "int3",
            ".p2align 4",
            ".byte 0xf2,0x0f,0x78,0xca,8,24",
            "ret",
            ".p2align 4",
            "nop",
            "nop",
            "nop",
            ".byte 0xf2,0x0f,0x78,0xca,8,24",
            "ret",
        )
    }

    let _lock = super::super::wait_patch_exec_tests::waits_lock();
    super::configure();
    let enabled =
        std::env::var_os(super::SWITCH).is_none() || larp_core::switch::on(super::SWITCH);
    let first = (fixture as *const () as u64 + 1).next_multiple_of(16);
    for at in [first, first + 19] {
        let expected_patch =
            enabled && (at == first || std::arch::is_x86_feature_detected!("cmpxchg16b"));
        let fault = || {
            let mut ctx = CONTEXT {
                Rip: at,
                ..Default::default()
            };
            // SAFETY: initialized synthetic context with a readable image site.
            unsafe {
                ctx.Anonymous.FltSave.XmmRegisters[2].Low = 0xAB;
                assert_eq!(super::super::emulate(&mut ctx), -1);
                let low = ctx.Anonymous.FltSave.XmmRegisters[1].Low;
                if ctx.Rip == at {
                    assert!(expected_patch);
                    assert_eq!(low, 0);
                } else {
                    assert_eq!((ctx.Rip, low), (at + 6, 0xAB00_0000));
                }
            }
            ctx.Rip
        };
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    fault();
                });
            }
        });
        // A late fault must resume at the call, or keep emulating when off.
        assert_eq!(fault(), if expected_patch { at } else { at + 6 });
        assert_eq!(super::resumes(at), expected_patch);
        // SAFETY: all writers have finished. Both sites end with ret.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 7) };
        if expected_patch {
            assert_eq!((bytes[0], bytes[5], bytes[6]), (0xE8, 0x90, 0xC3));
            let rel = i32::from_le_bytes(bytes[1..5].try_into().unwrap());
            let target = (at + 5).wrapping_add_signed(i64::from(rel));
            let mut image = 0;
            // SAFETY: query the live thunk's registered unwind entry.
            let entry =
                unsafe { RtlLookupFunctionEntry(target, &mut image, std::ptr::null_mut()) };
            assert!(!entry.is_null());
        } else {
            assert_eq!(bytes, [0xF2, 0x0F, 0x78, 0xCA, 8, 24, 0xC3]);
        }
    }
}

/// What one `insertq` costs emulated (its `#UD` through a vectored
/// handler into `console_insn::emulate`, as in the title) and as a call
/// to its thunk, on this host. Only meaningful without SSE4a. Run with
/// `cargo test -p larp-loader --release -- --ignored --nocapture insertq_cost`.
#[test]
#[ignore = "a measurement, not a check"]
fn insertq_cost_emulated_and_as_a_thunk() {
    use std::time::Instant;
    use windows_sys::Win32::Foundation::EXCEPTION_ILLEGAL_INSTRUCTION;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
    };
    unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe {
            if (*(*info).ExceptionRecord).ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
                return 0;
            }
            super::super::emulate(&mut *(*info).ContextRecord)
        }
    }
    let _lock = super::super::wait_patch_exec_tests::waits_lock();
    let sse4a = std::arch::x86_64::__cpuid(0x8000_0001).ecx & 1 << 6 != 0;
    if sse4a {
        eprintln!("insertq cost: this host has SSE4a, nothing faults");
        return;
    }
    // SAFETY: one RWX test page.
    let page = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as *mut u8;
    assert!(!page.is_null());
    // The title's `insertq xmm1, xmm2, 8, 0x18` (as at +0x55B1811, there xmm1, xmm1), then `ret`.
    let site: [u8; 7] = [0xF2, 0x0F, 0x78, 0xCA, 0x08, 0x18, 0xC3];
    let slot = layout(1, 2, 8, 0x18).expect("a thunk");
    // SAFETY: both fit the page: the site at 0, the thunk at 0x100.
    unsafe {
        std::ptr::copy_nonoverlapping(site.as_ptr(), page, site.len());
        std::ptr::copy_nonoverlapping(slot.bytes.as_ptr(), page.add(0x100), slot.bytes.len());
    }
    let run = |target: u64, n: u32| -> f64 {
        let start = Instant::now();
        for _ in 0..n {
            // SAFETY: each target is a callable leaf ending in `ret`; xmm1 and xmm2 are declared clobbered.
            unsafe {
                std::arch::asm!("call {t}", t = in(reg) target, out("xmm1") _, out("xmm2") _);
            }
        }
        start.elapsed().as_secs_f64() * 1e9 / f64::from(n)
    };
    // SAFETY: first in the chain, removed below.
    let veh = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
    assert!(!veh.is_null());
    let (emulated, thunk) = (page as u64, page as u64 + 0x100);
    run(emulated, 1_000);
    run(thunk, 100_000);
    for round in 1..=5 {
        let e = run(emulated, 20_000);
        let t = run(thunk, 2_000_000);
        eprintln!(
            "insertq cost round {round}: emulated {e:.0} ns, thunk {t:.2} ns, {:.0}x",
            e / t
        );
    }
    // SAFETY: the handler added above; the test page.
    unsafe {
        RemoveVectoredExceptionHandler(veh);
        VirtualFree(page as _, 0, MEM_RELEASE);
    }
}
