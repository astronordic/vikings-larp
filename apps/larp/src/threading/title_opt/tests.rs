use super::*;
use std::cell::Cell;
use std::sync::atomic::{AtomicPtr, AtomicU16, AtomicU32};

#[test]
fn repeated_pso_hits_protect_the_recent_way_and_check_generation() {
    let mut cache = PsoCache::new();
    let key = PsoKey {
        prog_hash: 1, blend_hash: 2, ds_hash: 3, rs_hash: 4, tail_hi: 5, tail_lo_gen: 1 << 24,
    };
    // Generation bits do not participate in set selection.
    let newer = PsoKey { tail_lo_gen: 2 << 24, ..key };
    let newest = PsoKey { tail_lo_gen: 3 << 24, ..key };
    let set = key.set_index();
    assert_eq!(set, newer.set_index());
    cache.insert(set, &key, 11);
    cache.insert(set, &newer, 22);
    assert_eq!(cache.lookup(set, &newer), 22);
    assert_eq!(cache.lookup(set, &key), 11);
    assert_eq!(cache.lookup(set, &key), 11);
    cache.insert(set, &newest, 33);
    assert_eq!(cache.lookup(set, &newer), 0);
    assert_eq!(cache.lookup(set, &newest), 33);
    assert_eq!(cache.lookup(set, &key), 11);
}

#[repr(C)]
struct MockProg {
    _pad0: u64,
    prog8: *const u8,
    _pad1: [u8; 0x58],
    hash: u64,
}

#[repr(C)]
struct MockState {
    _hdr: u64,
    content_hash: u64,
}

#[repr(C)]
struct MockDesc {
    prog: *const u8,
    extra: *const u8,
    blend_slot: u16,
    ds_slot: u16,
    rs_slot: u8,
    b15: u8,
    b16: u8,
    b17: u8,
    rtv_and_dsv: [u8; 8],
}

const _: () = {
    assert!(std::mem::offset_of!(MockProg, prog8) == 0x08);
    assert!(std::mem::offset_of!(MockProg, hash) == 0x68);
    assert!(std::mem::offset_of!(MockState, content_hash) == 0x08);
    assert!(std::mem::offset_of!(MockDesc, blend_slot) == 0x10);
    assert!(std::mem::offset_of!(MockDesc, ds_slot) == 0x12);
    assert!(std::mem::offset_of!(MockDesc, rs_slot) == 0x14);
    assert!(std::mem::offset_of!(MockDesc, rtv_and_dsv) == 0x18);
    assert!(std::mem::size_of::<MockDesc>() == 0x20);
};

fn run_prod_lookup(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    cache: &mut PsoCache,
    desc: &MockDesc,
    orig: impl FnOnce(*const u8, u8) -> usize,
) -> usize {
    run_prod_lookup_opts(tables, pso_gen, was_nonempty, false, cache, desc, 0, orig)
}

#[allow(clippy::too_many_arguments)]
fn run_prod_lookup_opts(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    verify_parity: bool,
    cache: &mut PsoCache,
    desc: &MockDesc,
    sync_compile: u8,
    orig: impl FnOnce(*const u8, u8) -> usize,
) -> usize {
    let desc_ptr = (desc as *const MockDesc).cast::<u8>();
    let mut access = cache;
    unsafe {
        pso_lookup_with(
            tables,
            pso_gen,
            was_nonempty,
            verify_parity,
            &mut access,
            desc_ptr,
            sync_compile,
            orig,
        )
    }
}

#[test]
fn bit_exact_levers_default_on_and_fast_tanf_stays_off() {
    let from = |vars: &[(&str, &str)]| {
        LeverConfig::from_lookup(|name| {
            vars.iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        })
    };

    let defaults = from(&[]);
    assert_eq!(
        defaults,
        LeverConfig {
            pso_on: true,
            pso_verify: false,
            cas_on: true,
            div4_on: true,
            tanf_on: false,
            scan_on: true,
            rt_prefetch_on: false,
            priority_scan_on: false,
        }
    );
    assert!(defaults.any_enabled());

    // Independent `=0` (and false/off/no) opt-outs disable each default-ON lever.
    let all_off = from(&[
        ("LARP_PSO_CACHE", "0"),
        ("LARP_CAS_TO_LOCK_ADD", "off"),
        ("LARP_DIV4_PATCH", "false"),
        ("LARP_FAST_SCAN_4DA9EC0", " no "),
    ]);
    assert!(!all_off.pso_on);
    assert!(!all_off.cas_on);
    assert!(!all_off.div4_on);
    assert!(!all_off.scan_on);
    assert!(!all_off.tanf_on);
    assert!(!all_off.any_enabled());

    // Primary CAS var wins over alias; alias still disables when primary is unset.
    assert!(!from(&[("LARP_CAS_TO_LOCK_ADD", "0"), ("LARP_RAGE_REFCOUNT_PATCH", "1")]).cas_on);
    assert!(from(&[("LARP_CAS_TO_LOCK_ADD", "1"), ("LARP_RAGE_REFCOUNT_PATCH", "0")]).cas_on);
    assert!(!from(&[("LARP_RAGE_REFCOUNT_PATCH", "0")]).cas_on);

    // LARP_FAST_TANF ignores unparseable values and turns on only when explicitly opted in.
    assert!(!from(&[("LARP_FAST_TANF", "auto")]).tanf_on);
    assert!(!from(&[("LARP_FAST_TANF", "0")]).tanf_on);
    assert!(from(&[("LARP_FAST_TANF", "1")]).tanf_on);
    assert!(from(&[("LARP_FAST_TANF", " YES ")]).tanf_on);

    // Unparseable values on default-ON levers keep them ON; opt-in levers stay OFF.
    let unparseable = from(&[
        ("LARP_PSO_CACHE", "auto"),
        ("LARP_DIV4_PATCH", ""),
        ("LARP_FAST_SCAN_4DA9EC0", "maybe"),
        ("LARP_PSO_CACHE_VERIFY", "auto"),
        ("LARP_RT_COLLECTOR_PREFETCH", "auto"),
        ("LARP_FAST_SCAN_4D9D9F0", "auto"),
    ]);
    assert_eq!(unparseable, defaults);
}

#[test]
fn unknown_hash_and_all_off_never_touch_the_image() {
    // A base of 1 would fault on any read: neither path may read it.
    let info = larp_pe::ImageInfo {
        machine: 0,
        characteristics: 0,
        timestamp: 0,
        subsystem: 0,
        dll_characteristics: 0,
        image_base: 0,
        size_of_image: 0,
        entry_rva: 0,
        stack_reserve: 0,
        stack_commit: 0,
        sections: Vec::new(),
        imports: Vec::new(),
        delay_imports: Vec::new(),
        exports: Vec::new(),
        tls: None,
        has_relocations: false,
        has_exception_table: false,
        has_load_config: false,
        codeview: None,
    };
    install("0000", 1, &info);
    assert_eq!(TITLE_BASE.load(Ordering::Relaxed), 0);
}

#[test]
fn lifo_state_slot_recycle_misses_and_returns_new_pso() {
    let table_cap = AtomicU32::new(1024);
    let table_ptr = AtomicUsize::new(0xDEAD_BEE0);
    let ds_fallback = AtomicU16::new(0);

    let blend_a = MockState { _hdr: 0, content_hash: 0x1111_2222_3333_4444 };
    let blend_b = MockState { _hdr: 0, content_hash: 0xAAAA_BBBB_CCCC_DDDD };
    let ds_a = MockState { _hdr: 0, content_hash: 0x5555_6666_7777_8888 };
    let rs_a = MockState { _hdr: 0, content_hash: 0x9999_0000_1111_2222 };
    let rs_b = MockState { _hdr: 0, content_hash: 0xCAFE_BABE_DEAD_F00D };

    let blend_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
    let ds_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
    let rs_tbl: [AtomicPtr<u8>; 4] = [const { AtomicPtr::new(std::ptr::null_mut()) }; 4];
    blend_tbl[1].store((&blend_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
    ds_tbl[2].store((&ds_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
    rs_tbl[3].store((&rs_a as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);

    let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x7777_8888_9999_AAAA };
    let desc = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: std::ptr::null(),
        blend_slot: 1,
        ds_slot: 2,
        rs_slot: 3,
        b15: 0x12,
        b16: 0x34,
        b17: 0x56,
        rtv_and_dsv: [1, 2, 3, 4, 5, 6, 7, 1],
    };

    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr().cast(),
        ds_tbl: ds_tbl.as_ptr().cast(),
        rs_tbl: rs_tbl.as_ptr().cast(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let mut cache = PsoCache::new();
    let calls = Cell::new(0usize);

    let p1 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
        calls.set(calls.get() + 1);
        0x1000
    });
    assert_eq!(p1, 0x1000);
    assert_eq!(calls.get(), 1);

    let p2 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
        calls.set(calls.get() + 1);
        0x9999
    });
    assert_eq!(p2, 0x1000);
    assert_eq!(calls.get(), 1);

    blend_tbl[1].store((&blend_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
    let p3 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
        calls.set(calls.get() + 1);
        0x2000
    });
    assert_eq!(p3, 0x2000, "LIFO blend slot reuse must NOT return stale PSO_A");
    assert_eq!(calls.get(), 2);

    rs_tbl[3].store((&rs_b as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
    let p4 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
        calls.set(calls.get() + 1);
        0x3000
    });
    assert_eq!(p4, 0x3000, "LIFO rasterizer slot reuse must NOT return stale PSO");
    assert_eq!(calls.get(), 3);
}

#[test]
fn exact_scarlett_state_slot_bounds_delegate_without_oob_read() {
    let table_cap = AtomicU32::new(1024);
    let table_ptr = AtomicUsize::new(0x1111_0000);
    let ds_fallback = AtomicU16::new((DS_TBL_CAP - 1) as u16);

    let blend = MockState { _hdr: 0, content_hash: 0x10 };
    let ds = MockState { _hdr: 0, content_hash: 0x20 };
    let rs = MockState { _hdr: 0, content_hash: 0x30 };
    let mut blend_tbl = vec![std::ptr::null::<u8>(); BLEND_TBL_CAP];
    let mut ds_tbl = vec![std::ptr::null::<u8>(); DS_TBL_CAP];
    let mut rs_tbl = vec![std::ptr::null::<u8>(); RS_TBL_CAP];
    blend_tbl[BLEND_TBL_CAP - 1] = (&blend as *const MockState).cast();
    ds_tbl[DS_TBL_CAP - 1] = (&ds as *const MockState).cast();
    rs_tbl[RS_TBL_CAP - 1] = (&rs as *const MockState).cast();

    let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x40 };
    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr(),
        ds_tbl: ds_tbl.as_ptr(),
        rs_tbl: rs_tbl.as_ptr(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let mut cache = PsoCache::new();

    // Exact max valid indices (511, 269, 77) cache cleanly.
    let max_valid = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: std::ptr::null(),
        blend_slot: (BLEND_TBL_CAP - 1) as u16,
        ds_slot: (DS_TBL_CAP - 1) as u16,
        rs_slot: (RS_TBL_CAP - 1) as u8,
        b15: 0,
        b16: 0,
        b17: 0,
        rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
    };
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x4200), 0x4200);
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &max_valid, |_, _| 0x9999), 0x4200);

    // Out-of-bounds indices (512, 270, 78, and fallback == 270) MUST return None from extract_key
    // and delegate directly to orig without touching OOB memory.
    let oob_blend = MockDesc { blend_slot: BLEND_TBL_CAP as u16, ..max_valid };
    let oob_ds = MockDesc { ds_slot: DS_TBL_CAP as u16, ..max_valid };
    let oob_rs = MockDesc { rs_slot: RS_TBL_CAP as u8, ..max_valid };
    for (i, d) in [&oob_blend, &oob_ds, &oob_rs].into_iter().enumerate() {
        assert!(unsafe { tables.extract_key((d as *const MockDesc).cast(), 1) }.is_none(), "case {i}");
        assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, d, |_, _| 0x5000 + i), 0x5000 + i);
    }
    // Effective DS fallback slot == 270 (when desc[0x1f] == 0) must also be rejected before read!
    ds_fallback.store(DS_TBL_CAP as u16, Ordering::Relaxed);
    let oob_fb = MockDesc { rtv_and_dsv: [0; 8], ..max_valid };
    assert!(unsafe { tables.extract_key((&oob_fb as *const MockDesc).cast(), 1) }.is_none());
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &oob_fb, |_, _| 0x6000), 0x6000);
}

#[test]
fn teardown_generation_invalidates_even_under_table_address_aba_and_concurrent_miss() {
    let table_cap = AtomicU32::new(1024);
    let table_ptr = AtomicUsize::new(0xABCD_0000);
    let ds_fallback = AtomicU16::new(0);

    let blend = MockState { _hdr: 0, content_hash: 0x101 };
    let ds = MockState { _hdr: 0, content_hash: 0x202 };
    let rs = MockState { _hdr: 0, content_hash: 0x303 };
    let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
    let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
    let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

    let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x404 };
    let desc = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: std::ptr::null(),
        blend_slot: 0,
        ds_slot: 0,
        rs_slot: 0,
        b15: 0x05,
        b16: 0x06,
        b17: 0x07,
        rtv_and_dsv: [0; 8],
    };
    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr(),
        ds_tbl: ds_tbl.as_ptr(),
        rs_tbl: rs_tbl.as_ptr(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let mut cache = PsoCache::new();

    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xA001), 0xA001);

    bump_pso_gen(&pso_gen);
    bump_pso_gen(&pso_gen);
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xB002), 0xB002);

    bump_pso_gen(&pso_gen);
    let p3 = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
        bump_pso_gen(&pso_gen);
        0xDEAD_F001
    });
    assert_eq!(p3, 0xDEAD_F001);
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xC003), 0xC003);

    table_cap.store(0, Ordering::Relaxed);
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0), 0);
    table_cap.store(1024, Ordering::Relaxed);
    assert_eq!(run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| 0xD004), 0xD004);
}

#[test]
fn custom_vtx_decl_and_null_state_entries_delegate_without_caching() {
    let table_cap = AtomicU32::new(1024);
    let table_ptr = AtomicUsize::new(0x1234_0000);
    let ds_fallback = AtomicU16::new(0);

    let blend = MockState { _hdr: 0, content_hash: 0x11 };
    let ds = MockState { _hdr: 0, content_hash: 0x22 };
    let rs = MockState { _hdr: 0, content_hash: 0x33 };
    let blend_tbl = [AtomicPtr::new((&blend as *const MockState).cast::<u8>().cast_mut())];
    let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
    let rs_tbl = [(&rs as *const MockState).cast::<u8>()];

    let mut prog8_buf = [0u8; 0x60];
    prog8_buf[0x56] = 0x00;
    let prog = MockProg { _pad0: 0, prog8: prog8_buf.as_ptr(), _pad1: [0; 0x58], hash: 0x44 };
    let extra_dummy: u64 = 1;
    let mut desc = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: (&extra_dummy as *const u64).cast(),
        blend_slot: 0,
        ds_slot: 0,
        rs_slot: 0,
        b15: 0x81,
        b16: 0x02,
        b17: 0x03,
        rtv_and_dsv: [0, 0, 0, 0, 0, 0, 0, 1],
    };
    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr().cast(),
        ds_tbl: ds_tbl.as_ptr(),
        rs_tbl: rs_tbl.as_ptr(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let mut cache = PsoCache::new();
    let calls = Cell::new(0usize);

    for expected in [0x5001, 0x5002] {
        let p = run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            expected
        });
        assert_eq!(p, expected);
    }
    assert_eq!(calls.get(), 2);

    desc.extra = std::ptr::null();
    blend_tbl[0].store(std::ptr::null_mut(), Ordering::Relaxed);
    assert_eq!(
        run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x6001
        }),
        0x6001
    );
    assert_eq!(calls.get(), 3);

    blend_tbl[0].store((&blend as *const MockState).cast::<u8>().cast_mut(), Ordering::Relaxed);
    assert_eq!(
        run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x7001
        }),
        0x7001
    );
    assert_eq!(calls.get(), 4);
    desc.b15 = 0x01;
    assert_eq!(
        run_prod_lookup(&tables, &pso_gen, &was_nonempty, &mut cache, &desc, |_, _| {
            calls.set(calls.get() + 1);
            0x9999
        }),
        0x7001
    );
    assert_eq!(calls.get(), 4);
}

fn decode_all(code: &[u8], ip: u64) -> Vec<(u64, x86::Insn)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < code.len() {
        let ins = x86::decode(&code[pos..], ip + pos as u64)
            .unwrap_or_else(|| panic!("invalid instruction at {:#x}: {:02x?}", ip + pos as u64, &code[pos..]));
        out.push((ip + pos as u64, ins));
        pos += ins.len;
    }
    out
}

/// `nop`, `xchg ax, ax` (`66 90`) or `nop r/m` (`0F 1F /0`).
fn is_nop(ins: &x86::Insn) -> bool {
    (ins.map == 0 && ins.opcode == 0x90 && ins.rex & 1 == 0) || (ins.map == 1 && ins.opcode == 0x1f)
}

#[test]
fn decoder_reads_the_templates_it_guards() {
    // `lock cmpxchg [r13+0x00], edx` with a REX.B prefix.
    let c = x86::decode(&[0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00], 0).unwrap();
    assert_eq!((c.len, c.lock, c.map, c.opcode), (6, true, 1, 0xB1));
    assert_eq!(c.memory(&[0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00]), Some((Some(13), None, 1, 0)));
    // `jne -0x13`, `call rel32`, `jbe rel32`, `jmp rel8`, `loop`.
    assert_eq!(x86::decode(&[0x75, 0xED], 0x100).unwrap().target, Some(0x100 + 2 - 0x13));
    assert_eq!(x86::decode(&[0xE8, 0x10, 0, 0, 0], 0x100).unwrap().target, Some(0x115));
    assert_eq!(x86::decode(&[0x0F, 0x86, 0xF0, 0xFF, 0xFF, 0xFF], 0x100).unwrap().target, Some(0xF6));
    assert_eq!(x86::decode(&[0xEB, 0x00], 0x10).unwrap().target, Some(0x12));
    assert_eq!(x86::decode(&[0xE2, 0xFE], 0x10).unwrap().target, Some(0x10));
    // Not branches: `jmp [rip+0]`, `ret`, `mov rax, imm64`.
    assert_eq!(x86::decode(&[0xFF, 0x25, 0, 0, 0, 0], 0).unwrap().target, None);
    assert_eq!(x86::decode(&[0xFF, 0x25, 0, 0, 0, 0], 0).unwrap().len, 6);
    assert_eq!(x86::decode(&[0x48, 0xB8, 1, 2, 3, 4, 5, 6, 7, 8], 0).unwrap().len, 10);
    // Lengths: SIB+disp8, rip-rel, 66-prefixed imm16, F6 /0 vs /2, VEX/EVEX.
    assert_eq!(x86::decode(&[0x48, 0x8B, 0x44, 0x24, 0x20], 0).unwrap().len, 5);
    assert_eq!(x86::decode(&[0x48, 0x8B, 0x05, 0, 0, 0, 0], 0).unwrap().len, 7);
    assert_eq!(x86::decode(&[0x66, 0x81, 0xC1, 0x34, 0x12], 0).unwrap().len, 5);
    assert_eq!(x86::decode(&[0xF6, 0xC1, 0x01], 0).unwrap().len, 3);
    assert_eq!(x86::decode(&[0xF6, 0xD1], 0).unwrap().len, 2);
    assert_eq!(x86::decode(&[0xC5, 0xF8, 0x77], 0).unwrap().len, 3);
    assert_eq!(x86::decode(&[0xC4, 0xE3, 0x7D, 0x18, 0xC1, 0x01], 0).unwrap().len, 6);
    assert_eq!(x86::decode(&[0x62, 0xF1, 0x7C, 0x48, 0x10, 0x44, 0x24, 0x01], 0).unwrap().len, 8);
    assert_eq!(x86::decode(&[0x0F, 0x18, 0x4C, 0xF7, 0x60], 0).unwrap().len, 5);
    // Invalid in 64-bit mode, `mov Sreg` past gs, and truncation.
    assert_eq!(x86::decode(&[0x06], 0), None);
    assert_eq!(x86::decode(&[0x8E, 0xB2], 0), None);
    assert_eq!(x86::decode(&[0xE8, 0x10, 0], 0), None);
    assert_eq!(x86::decode(&[0x66; 15], 0), None);
}

#[test]
fn all_44_cas_sites_decode_cleanly_and_match_verified_templates() {
    assert_eq!(CAS_SITES.len(), 44);
    let (mut add_n, mut xadd_n, mut nocmp_n) = (0usize, 0usize, 0usize);
    for site in &CAS_SITES {
        let at = site.lea_rva;
        assert_eq!(site.expected.len(), site.patch.len(), "len mismatch at {at:#x}");
        assert!(site.delta == 0x0400_0000 || site.delta == -0x0400_0000);
        let span = site.span_rva as u64;
        // Decode expected span and verify it contains lock cmpxchg + jne.
        let exp = decode_all(site.expected, span);
        let exp_bytes = |ip: u64| &site.expected[(ip - span) as usize..];
        let &(cmpxchg_ip, cmpxchg) = exp
            .iter()
            .find(|(_, i)| i.map == 1 && i.opcode == 0xB1 && i.lock)
            .expect("expected lock cmpxchg");
        let &(lea_ip, lea) = exp
            .iter()
            .find(|(ip, i)| i.map == 0 && i.opcode == 0x8D && *ip == site.lea_rva as u64)
            .expect("expected lea at lea_rva");
        let &(_, jne) = exp.last().unwrap();
        assert_eq!((jne.map, jne.opcode), (0, 0x75), "jne at {at:#x}");
        assert_eq!(jne.target, Some(site.lea_rva as u64), "jne must jump back to lea_rva at {at:#x}");
        let cmpxchg_mem = cmpxchg.memory(exp_bytes(cmpxchg_ip)).unwrap();
        let lea_mem = lea.memory(exp_bytes(lea_ip)).unwrap();
        let lea_dst = ((lea.modrm(exp_bytes(lea_ip)).unwrap() >> 3) & 7) | ((lea.rex & 4) << 1);

        // Decode synthesized patch and verify exact template + trailing NOPs only!
        let pat = decode_all(site.patch, span);
        let pat_bytes = |ip: u64| &site.patch[(ip - span) as usize..];
        let reg = |(ip, i): (u64, x86::Insn)| ((i.modrm(pat_bytes(ip)).unwrap() >> 3) & 7) | ((i.rex & 4) << 1);
        let atomic = match site.kind {
            CasPatchKind::DirectAdd => {
                add_n += 1;
                let (ip, add) = pat[0];
                assert_eq!((add.map, add.opcode, add.lock), (0, 0x81, true), "lock add at {at:#x}");
                assert_eq!(reg(pat[0]), 0, "/0 = add at {at:#x}");
                assert_eq!(add.imm_len, 4);
                assert_eq!(add.imm(pat_bytes(ip)) as i32, site.delta);
                assert!(pat[1..].iter().all(|(_, i)| is_nop(i)), "trailing nops at {at:#x}");
                pat[0]
            }
            CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp => {
                let (ip0, mov) = pat[0];
                assert_eq!((mov.map, mov.opcode, mov.rex), (0, 0xB8, 0), "mov eax, imm32 at {at:#x}");
                assert_eq!(mov.imm(pat_bytes(ip0)) as i32, site.delta);
                let (_, xadd) = pat[1];
                assert_eq!((xadd.map, xadd.opcode, xadd.lock), (1, 0xC1, true), "lock xadd at {at:#x}");
                assert_eq!(reg(pat[1]), 0, "xadd source eax at {at:#x}");
                let (ip2, mov_ecx) = pat[2];
                assert_eq!((mov_ecx.map, mov_ecx.opcode, mov_ecx.rex), (0, 0x89, 0));
                assert_eq!(mov_ecx.modrm(pat_bytes(ip2)), Some(0xC1), "mov ecx, eax at {at:#x}");
                let (ip3, pat_lea) = pat[3];
                assert_eq!((pat_lea.map, pat_lea.opcode), (0, 0x8D));
                assert_eq!(reg(pat[3]), lea_dst, "lea dst reg mismatch at {at:#x}");
                assert_eq!(pat_lea.memory(pat_bytes(ip3)), Some(lea_mem), "lea operand mismatch at {at:#x}");
                let nops_from = if site.kind == CasPatchKind::XaddFull {
                    xadd_n += 1;
                    let (ip4, cmp) = pat[4];
                    assert_eq!((cmp.map, cmp.opcode, cmp.rex), (0, 0x39, 0));
                    assert_eq!(cmp.modrm(pat_bytes(ip4)), Some(0xC1), "cmp ecx, eax at {at:#x}");
                    5
                } else {
                    nocmp_n += 1;
                    assert_eq!(site.lea_rva, 0x0325_B229);
                    4
                };
                assert!(pat[nops_from..].iter().all(|(_, i)| is_nop(i)), "trailing nops at {at:#x}");
                pat[1]
            }
        };
        // The patched atomic addresses exactly the cmpxchg's memory operand.
        let (ip, ins) = atomic;
        assert_eq!(ins.memory(pat_bytes(ip)), Some(cmpxchg_mem), "mem operand mismatch at {at:#x}");
    }
    assert_eq!((add_n, xadd_n, nocmp_n), (12, 31, 1));
}

#[test]
fn sync_compile_bypasses_pso_cache_and_verify_mode_detects_parity() {
    let table_cap = AtomicU32::new(64);
    let table_ptr = AtomicUsize::new(0x1000_0000);
    let ds_fallback = AtomicU16::new(0);
    let blend = MockState { _hdr: 0, content_hash: 0xAA };
    let ds = MockState { _hdr: 0, content_hash: 0xBB };
    let rs = MockState { _hdr: 0, content_hash: 0xCC };
    let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
    let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
    let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
    let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0xDD };
    let desc = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: std::ptr::null(),
        blend_slot: 0,
        ds_slot: 0,
        rs_slot: 0,
        b15: 0,
        b16: 0,
        b17: 0,
        rtv_and_dsv: [0; 8],
    };
    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr(),
        ds_tbl: ds_tbl.as_ptr(),
        rs_tbl: rs_tbl.as_ptr(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let mut cache = PsoCache::new();
    let calls = Cell::new(0usize);

    // sync_compile == 1 must NEVER insert into cache.
    let s1 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
        assert_eq!(sc, 1);
        calls.set(calls.get() + 1);
        0x5501
    });
    assert_eq!(s1, 0x5501);
    assert_eq!(calls.get(), 1);

    // Async miss caches 0x4401.
    let a1 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 0, |_, sc| {
        assert_eq!(sc, 0);
        calls.set(calls.get() + 1);
        0x4401
    });
    assert_eq!(a1, 0x4401);
    assert_eq!(calls.get(), 2);

    // sync_compile == 1 must NEVER hit the cached async entry 0x4401.
    let s2 = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
        assert_eq!(sc, 1);
        calls.set(calls.get() + 1);
        0x5502
    });
    assert_eq!(s2, 0x5502);
    assert_eq!(calls.get(), 3);

    // verify_parity=true calls orig on hit and tracks matches & mismatches.
    let ok_before = PSO_PARITY_OK.load(Ordering::Relaxed);
    let mis_before = PSO_PARITY_MISMATCH.load(Ordering::Relaxed);
    let v_ok = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, true, &mut cache, &desc, 0, |_, _| 0x4401);
    assert_eq!(v_ok, 0x4401);
    assert_eq!(PSO_PARITY_OK.load(Ordering::Relaxed), ok_before + 1);

    let v_mis = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, true, &mut cache, &desc, 0, |_, _| 0x9999);
    assert_eq!(v_mis, 0x9999);
    assert_eq!(PSO_PARITY_MISMATCH.load(Ordering::Relaxed), mis_before + 1);

    // If the table becomes empty and the first lookup is sync_compile == 1,
    // `pso_gen` must still bump and clear `was_nonempty`, invalidating the prior
    // cached entry (`0x4401`) when the table is later recreated.
    let gen_before_empty = load_pso_gen(&pso_gen);
    table_cap.store(0, Ordering::Release);
    let s_empty = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 1, |_, sc| {
        assert_eq!(sc, 1);
        0x5503
    });
    assert_eq!(s_empty, 0x5503);
    assert!(!was_nonempty.load(Ordering::Acquire));
    assert!(load_pso_gen(&pso_gen) > gen_before_empty);

    // Recreate table at the same address: async lookup must MISS stale `0x4401`.
    table_cap.store(64, Ordering::Release);
    let a_after = run_prod_lookup_opts(&tables, &pso_gen, &was_nonempty, false, &mut cache, &desc, 0, |_, sc| {
        assert_eq!(sc, 0);
        0x6601
    });
    assert_eq!(a_after, 0x6601);
}

#[test]
fn nested_lookup_and_concurrent_teardown_never_panic_or_return_stale() {
    let table_cap = AtomicU32::new(128);
    let table_ptr = AtomicUsize::new(0x2000_0000);
    let ds_fallback = AtomicU16::new(0);
    let blend = MockState { _hdr: 0, content_hash: 0x101 };
    let ds = MockState { _hdr: 0, content_hash: 0x202 };
    let rs = MockState { _hdr: 0, content_hash: 0x303 };
    let blend_tbl = [(&blend as *const MockState).cast::<u8>()];
    let ds_tbl = [(&ds as *const MockState).cast::<u8>()];
    let rs_tbl = [(&rs as *const MockState).cast::<u8>()];
    let prog = MockProg { _pad0: 0, prog8: std::ptr::null(), _pad1: [0; 0x58], hash: 0x404 };
    let desc = MockDesc {
        prog: (&prog as *const MockProg).cast(),
        extra: std::ptr::null(),
        blend_slot: 0,
        ds_slot: 0,
        rs_slot: 0,
        b15: 0,
        b16: 0,
        b17: 0,
        rtv_and_dsv: [0; 8],
    };
    let tables = GuestPsoTables {
        table_cap: table_cap.as_ptr(),
        table_ptr: table_ptr.as_ptr(),
        blend_tbl: blend_tbl.as_ptr(),
        ds_tbl: ds_tbl.as_ptr(),
        rs_tbl: rs_tbl.as_ptr(),
        ds_fallback: ds_fallback.as_ptr(),
    };
    let pso_gen = AtomicU64::new(1);
    let was_nonempty = AtomicBool::new(false);
    let desc_ptr = (&desc as *const MockDesc).cast::<u8>();

    // 1. Nested/re-entrant lookup via TlsPsoCache inside `orig` must never panic.
    let outer = unsafe {
        pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, desc_ptr, 0, |d, sc| {
            let inner = pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, d, sc, |_, _| 0x7777);
            assert_eq!(inner, 0x7777);
            0x8888
        })
    };
    assert_eq!(outer, 0x8888);

    // 2. Concurrent teardown bumping PSO_GEN while workers hammer pso_lookup_with.
    struct SyncPtr<T>(*const T);
    unsafe impl<T> Send for SyncPtr<T> {}
    unsafe impl<T> Sync for SyncPtr<T> {}
    let t_ptr = SyncPtr(&tables);
    let d_ptr = SyncPtr(desc_ptr);
    let g_ptr = SyncPtr(&pso_gen);
    let w_ptr = SyncPtr(&was_nonempty);
    let stop = AtomicBool::new(false);
    let s_ptr = SyncPtr(&stop);

    let start_barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            let (t_ref, d_ref, g_ref, w_ref, s_ref, bar) = (&t_ptr, &d_ptr, &g_ptr, &w_ptr, &s_ptr, &start_barrier);
            scope.spawn(move || {
                let tables = unsafe { &*t_ref.0 };
                let pso_gen = unsafe { &*g_ref.0 };
                let was_nonempty = unsafe { &*w_ref.0 };
                let stop = unsafe { &*s_ref.0 };
                bar.wait();
                let mut iters = 0usize;
                while iters == 0 || !stop.load(Ordering::Acquire) {
                    let gen_before = load_pso_gen(pso_gen);
                    let got = unsafe {
                        pso_lookup_with(tables, pso_gen, was_nonempty, false, &mut TlsPsoCache, d_ref.0, 0, |_, _| {
                            (load_pso_gen(pso_gen) as usize) | 0x1_0000
                        })
                    };
                    let returned_gen = (got & !0x1_0000) as u64;
                    assert!(
                        returned_gen >= gen_before,
                        "stale cached generation returned under concurrent teardown: returned={returned_gen} < before={gen_before}"
                    );
                    iters += 1;
                }
                assert!(iters > 0);
            });
        }
        start_barrier.wait();
        for _ in 0..500 {
            bump_pso_gen(&pso_gen);
            std::thread::yield_now();
        }
        stop.store(true, Ordering::Release);
    });
    // After teardown quiesces, a lookup must observe the final generation (never a stale entry).
    let final_gen = load_pso_gen(&pso_gen);
    let post = unsafe {
        pso_lookup_with(&tables, &pso_gen, &was_nonempty, false, &mut TlsPsoCache, desc_ptr, 0, |_, _| {
            (load_pso_gen(&pso_gen) as usize) | 0x1_0000
        })
    };
    assert_eq!((post & !0x1_0000) as u64, final_gen);
}

#[test]
fn a_check_in_parts_covers_every_entry_and_returns_the_first_finding() {
    let entries: Vec<usize> = (0..CHECK_PART * 5 + 3).collect();
    let last = entries.len() - 1;
    let finds = |bad: &[usize]| {
        let seen = std::sync::atomic::AtomicUsize::new(0);
        let result = check_in_parts(&entries, |run| {
            for entry in run {
                seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if bad.contains(entry) {
                    return Err(format!("{entry}"));
                }
            }
            Ok(())
        });
        (result, seen.into_inner())
    };
    assert_eq!(finds(&[]), (Ok(()), entries.len()));
    assert_eq!(finds(&[last]).0, Err(format!("{last}")));
    assert_eq!(finds(&[last, CHECK_PART * 2, 7]).0, Err("7".into()));
    assert_eq!(finds(&[last, CHECK_PART * 2]).0, Err(format!("{}", CHECK_PART * 2)));
    assert_eq!(check_in_parts(&[] as &[usize], |_| Ok(())), Ok(()));
}

#[test]
fn cas_interior_branch_checker_rejects_external_jump_into_span() {
    let site = &CAS_SITES[0];
    let sec_rva = site.span_rva as u32;
    // Build a tiny synthetic section: [site.expected] followed by [jmp -> site.span_rva + 3]
    let mut sec = site.expected.to_vec();
    let jmp_ip = site.span_rva + sec.len();
    let target = site.span_rva + 3; // interior byte!
    let rel32 = (target as isize - (jmp_ip as isize + 5)) as i32;
    sec.push(0xE9);
    sec.extend_from_slice(&rel32.to_le_bytes());

    // Without the second function, only the site's own `jne -> lea_rva` targets inside -> OK!
    let clean_end = sec_rva + site.expected.len() as u32;
    assert!(
        verify_cas_spans_no_interior_targets(
            &[(sec_rva, &sec)],
            &[(sec_rva, clean_end, 0)],
            &[],
            std::slice::from_ref(site),
        )
        .is_ok()
    );

    // Including the external jump into span_rva + 3 -> MUST REJECT!
    let full_end = sec_rva + sec.len() as u32;
    assert!(
        verify_cas_spans_no_interior_targets(
            &[(sec_rva, &sec)],
            &[(sec_rva, clean_end, 0), (clean_end, full_end, 0)],
            &[],
            std::slice::from_ref(site),
        )
        .is_err()
    );

    // A function boundary or chained unwind entry inside the span -> MUST REJECT.
    let inside = sec_rva + 4;
    assert!(
        verify_cas_spans_no_interior_targets(&[(sec_rva, &sec)], &[(inside, clean_end, 0)], &[], std::slice::from_ref(site))
            .is_err()
    );
    assert!(
        verify_cas_spans_no_interior_targets(
            &[(sec_rva, &sec)],
            &[(sec_rva, clean_end, 0)],
            &[(inside, clean_end)],
            std::slice::from_ref(site)
        )
        .is_err()
    );
}

#[test]
fn all_44_cas_sites_execute_with_identical_memory_registers_and_flags() {
    use win32::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree};

    #[repr(C)]
    #[derive(Default, Debug, PartialEq, Eq)]
    struct ExecOut {
        eax: u32,
        ecx: u32,
        edx: u32,
        r8d: u32,
        eflags: u64,
    }

    // Emits `mov r64, imm64`
    fn emit_mov_r64_imm64(buf: &mut Vec<u8>, code: u8, val: u64) {
        buf.push(0x48 | ((code >> 3) & 1));
        buf.push(0xB8 + (code & 7));
        buf.extend_from_slice(&val.to_le_bytes());
    }

    // Executes `snippet` with `base_reg = base_val`, `ecx = init_ecx`, returning ExecOut.
    fn run_snippet(rwx: *mut u8, snippet: &[u8], base_reg: u8, base_val: u64, init_ecx: u32) -> ExecOut {
        let mut code = Vec::with_capacity(128 + snippet.len());
        // Win64 ABI: RCX = out: *mut ExecOut
        // Save callee-saved regs (8 pushes) + push rcx (out ptr) => 9 pushes (stack 16B aligned).
        code.extend_from_slice(&[
            0x53, 0x55, 0x56, 0x57, // push rbx, rbp, rsi, rdi
            0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, // push r12..r15
            0x51, // push rcx (out)
        ]);
        // Seed sentinel values in eax, ecx, edx, r8d before setting base_reg
        emit_mov_r64_imm64(&mut code, 0, 0xDEAD_BEEF);
        emit_mov_r64_imm64(&mut code, 1, u64::from(init_ecx));
        emit_mov_r64_imm64(&mut code, 2, 0x3333_4444);
        emit_mov_r64_imm64(&mut code, 8, 0x5555_6666);
        // Set base_reg (never RAX/RCX/RDX/R8 for [gfxContext+0x12198] sites, nor RSP/RIP)
        assert!(
            !matches!(base_reg, 0 | 1 | 2 | 4 | 8 | 16),
            "base_reg {base_reg} collided with CAS scratch reg"
        );
        emit_mov_r64_imm64(&mut code, base_reg, base_val);

        // Inline the exact machine code bytes under test!
        code.extend_from_slice(snippet);

        // Capture EFLAGS immediately before any flag-modifying op, then store outputs.
        code.extend_from_slice(&[
            0x9C, // pushfq
            0x41, 0x5B, // pop r11 (eflags)
            0x41, 0x5A, // pop r10 (out)
            0x41, 0x89, 0x02, // mov [r10 + 0], eax
            0x41, 0x89, 0x4A, 0x04, // mov [r10 + 4], ecx
            0x41, 0x89, 0x52, 0x08, // mov [r10 + 8], edx
            0x45, 0x89, 0x42, 0x0C, // mov [r10 + 12], r8d
            0x4D, 0x89, 0x5A, 0x10, // mov [r10 + 16], r11
            0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, // pop r15..r12
            0x5F, 0x5E, 0x5D, 0x5B, // pop rdi, rsi, rbp, rbx
            0xC3, // ret
        ]);
        assert!(code.len() <= 4096);
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), rwx, code.len());
            let func: extern "C" fn(*mut ExecOut) = std::mem::transmute(rwx);
            let mut out = ExecOut::default();
            func(&mut out);
            out
        }
    }

    let rwx = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as *mut u8;
    assert!(!rwx.is_null(), "VirtualAlloc RWX failed");

    // Backing buffer covering disp 0..0x20000 safely
    let mut backing = vec![0u8; 0x20000];
    const ARITH_FLAGS_MASK: u64 = 0x08D5; // CF(0) | PF(2) | AF(4) | ZF(6) | SF(7) | OF(11)
    let test_vals: [u32; 5] = [0x0000_0000, 0x1234_5678, 0xFC00_0000, 0x7FFF_FFFF, 0xFFFF_FFFF];

    for site in &CAS_SITES {
        let span = site.span_rva as u64;
        let insns = decode_all(site.expected, span);
        let bytes = |ip: u64| &site.expected[(ip - span) as usize..];
        let &(cmpxchg_ip, cmpxchg) = insns.iter().find(|(_, i)| i.map == 1 && i.opcode == 0xB1 && i.lock).unwrap();
        let &(lea_ip, lea) = insns.iter().find(|(ip, i)| i.map == 0 && i.opcode == 0x8D && *ip == site.lea_rva as u64).unwrap();
        let (base, index, _, disp) = cmpxchg.memory(bytes(cmpxchg_ip)).unwrap();
        assert_eq!(index, None);
        let base_reg = base.unwrap();
        let disp = disp as usize;
        assert!(disp + 4 <= backing.len(), "disp {disp:#x} too large for test buffer");
        let base_val = backing.as_ptr() as u64;
        let lea_dst = ((lea.modrm(bytes(lea_ip)).unwrap() >> 3) & 7) | ((lea.rex & 4) << 1);

        for &init in &test_vals {
            // Run expected
            backing[disp..disp + 4].copy_from_slice(&init.to_le_bytes());
            let out_exp = run_snippet(rwx, site.expected, base_reg, base_val, init);
            let mem_exp = u32::from_le_bytes(backing[disp..disp + 4].try_into().unwrap());

            // Run patch
            backing[disp..disp + 4].copy_from_slice(&init.to_le_bytes());
            let out_pat = run_snippet(rwx, site.patch, base_reg, base_val, init);
            let mem_pat = u32::from_le_bytes(backing[disp..disp + 4].try_into().unwrap());

            let expected_mem = init.wrapping_add(site.delta as u32);
            assert_eq!(mem_exp, expected_mem, "exp mem wrong at {:#x} init={init:#x}", site.lea_rva);
            assert_eq!(mem_pat, expected_mem, "pat mem mismatch at {:#x} init={init:#x}", site.lea_rva);

            if matches!(site.kind, CasPatchKind::XaddFull | CasPatchKind::XaddNoCmp) {
                assert_eq!(out_pat.eax, out_exp.eax, "EAX mismatch at {:#x} init={init:#x}", site.lea_rva);
                assert_eq!(out_pat.ecx, out_exp.ecx, "ECX mismatch at {:#x} init={init:#x}", site.lea_rva);
                match lea_dst {
                    2 => assert_eq!(out_pat.edx, out_exp.edx, "EDX mismatch at {:#x}", site.lea_rva),
                    8 => assert_eq!(out_pat.r8d, out_exp.r8d, "R8D mismatch at {:#x}", site.lea_rva),
                    other => panic!("unexpected lea dst {other} at {:#x}", site.lea_rva),
                }
            }
            if site.kind == CasPatchKind::XaddFull {
                assert_eq!(
                    out_pat.eflags & ARITH_FLAGS_MASK,
                    out_exp.eflags & ARITH_FLAGS_MASK,
                    "EFLAGS mismatch at {:#x} init={init:#x}",
                    site.lea_rva
                );
            }
        }
    }

    unsafe { VirtualFree(rwx.cast(), 0, MEM_RELEASE) };
}

#[test]
fn scan_4da9ec0_body_decodes_to_the_proven_loops() {
    let insns = decode_all(&SCAN_4DA9EC0_FULL_BODY, SCAN_4DA9EC0_RVA as u64);
    // The detour displaces exactly the first three instructions (push, push, sub).
    let mut displaced = 0;
    for (_, i) in insns.iter().take(3) {
        displaced += i.len;
        assert_eq!(i.target, None);
    }
    assert_eq!(displaced, SCAN_4DA9EC0_PROLOGUE.len());
    let calls: Vec<u64> = insns.iter().filter(|(_, i)| i.map == 0 && i.opcode == 0xE8).map(|(_, i)| i.target.unwrap()).collect();
    assert_eq!(calls, [SCAN_4DA9EC0_SETUP_RVA as u64, SCAN_4DA9EC0_CB_RVA as u64, SCAN_4DA9EC0_CB_RVA as u64]);
    // No branch leaves the body or enters the displaced prologue.
    let end = (SCAN_4DA9EC0_RVA + SCAN_4DA9EC0_FULL_BODY.len()) as u64;
    for (_, i) in &insns {
        if let Some(t) = i.target
            && i.opcode != 0xE8
        {
            assert!(t >= (SCAN_4DA9EC0_RVA + SCAN_4DA9EC0_PROLOGUE.len()) as u64 && t < end);
        }
    }
    assert_eq!(insns.last().unwrap().1.opcode, 0xC3);
}

#[test]
fn sparse_scan_matches_the_retail_loops() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    thread_local! {
        static SEEN: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
    }
    unsafe extern "system" fn record(gctx: *mut u8, val: usize) {
        SEEN.with(|s| s.borrow_mut().push((gctx as usize, val)));
    }
    let mut rng = 0x4da9_ec00_dead_beefu64;
    for density in [0u64, 1, 3, 17, 255] {
        let mut ctx = vec![0usize; 0x12200 / 8];
        let mut want = Vec::new();
        for slot in (0xdb40 / 8)..(0x12180 / 8) {
            rng = rng.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            if density != 0 && (rng >> 56) < density {
                ctx[slot] = (rng | 1) as usize;
                want.push(ctx[slot]);
            }
        }
        // Sentinels just outside the scanned range stay untouched.
        ctx[0xdb40 / 8 - 1] = 0x1111;
        ctx[0x12180 / 8] = 0x2222;
        let gctx = ctx.as_mut_ptr().cast::<u8>();
        SEEN.with(|s| s.borrow_mut().clear());
        unsafe { scan_sparse_qwords_avx2(gctx, record) };
        let seen: Vec<usize> = SEEN.with(|s| s.borrow().iter().map(|&(g, v)| {
            assert_eq!(g, gctx as usize);
            v
        }).collect());
        assert_eq!(seen, want, "density {density}");
        assert!(ctx[(0xdb40 / 8)..(0x12180 / 8)].iter().all(|&v| v == 0));
        assert_eq!((ctx[0xdb40 / 8 - 1], ctx[0x12180 / 8]), (0x1111, 0x2222));
    }
}

#[test]
fn fast_tanf_matches_f32_tan_within_1_ulp() {
    let mut max_ulp: u32 = 0;
    let mut samples: Vec<f32> = Vec::with_capacity(200_000);
    for i in -100_000i32..=100_000 {
        samples.push((i as f32) * 0.000_137);
    }
    for k in [-3i32, -1, 1, 3, 101, 50_001] {
        let pole = (k as f64 * std::f64::consts::FRAC_PI_2) as f32;
        let base_bits = pole.to_bits();
        for d in -20i32..=20 {
            samples.push(f32::from_bits(base_bits.wrapping_add(d as u32)));
        }
    }
    samples.extend([0.0f32, -0.0, 1e-30, -1e-30, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 99_999.5, -99_999.5]);
    for x in samples {
        let got = fast_tanf_core(x);
        let want = x.tan();
        if want == 0.0 && got == 0.0 {
            continue;
        }
        assert_eq!(got.is_sign_negative(), want.is_sign_negative(), "sign mismatch at x={x}");
        let ulp = got.to_bits().abs_diff(want.to_bits());
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert!(ulp <= 1, "x={x}: got={got} ({:#x}) want={want} ({:#x}) ulp={ulp}", got.to_bits(), want.to_bits());
    }
    assert!(max_ulp <= 1);
}

/// Every lever's guard against the real retail image: run with
/// `LARP_TITLE_OPT_TEST_IMAGE=<game_scarlett_master.exe> cargo test -p larp -- --ignored title_opt`.
#[test]
#[ignore = "requires LARP_TITLE_OPT_TEST_IMAGE pointing at the retail image"]
fn every_guard_matches_the_retail_image() {
    let path = std::env::var_os("LARP_TITLE_OPT_TEST_IMAGE").expect("retail image path");
    let raw = std::fs::read(path).expect("read retail image");
    assert_eq!(blake3::hash(&raw).to_hex().as_str(), TITLE_IMAGE_BLAKE3);
    let (info, mapped) = map_image_for_test(&raw);
    let base = mapped.as_ptr() as usize;
    let at = |rva: usize, len: usize| &mapped[rva..rva + len];

    assert_eq!(at(PSO_LOOKUP_RVA, 6), PSO_LOOKUP_PROLOGUE);
    assert_eq!(at(PSO_TEARDOWN_RVA, 6), PSO_TEARDOWN_PROLOGUE);
    assert_eq!(cas_sites_match(base), Ok(()));
    verify_image_cas_targets(base, &info).expect("CAS interior-branch/unwind proof");
    assert_eq!(at(SCAN_4DA9EC0_RVA, SCAN_4DA9EC0_FULL_BODY.len()), SCAN_4DA9EC0_FULL_BODY);
    assert!(div4_verified(base));
    assert_eq!(at(TANF_THUNK_RVA, TANF_THUNK.len()), TANF_THUNK);
    // The thunk's `jmp [rip+disp]` reads the tanf IAT slot.
    let disp = i32::from_le_bytes(TANF_THUNK[2..6].try_into().unwrap());
    assert_eq!((TANF_THUNK_RVA as i64 + 6 + i64::from(disp)) as usize, TANF_IAT_RVA);
    rt_collector::verify_loop(base, &info).expect("RT collector loop proof");
    assert!(priority_scan::code_matches(at(priority_scan::SCAN_RVA, priority_scan::CODE_LEN)));

    // One flipped byte of any CAS span refuses the whole patch.
    let mut bad = mapped.clone();
    bad[CAS_SITES[17].span_rva + 1] ^= 0xff;
    assert_eq!(cas_sites_match(bad.as_ptr() as usize), Err(CAS_SITES[17].lea_rva));
}
