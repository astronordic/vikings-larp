use super::*;

#[test]
fn a_changed_byte_in_any_entry_rejects_the_whole_group() {
    let mut entries = [
        TABLE.gpu_slabs_init,
        TABLE.frameheap_layout_init,
        TABLE.gpupool_count_lookup,
    ];
    let mut code = Vec::new();
    for f in &mut entries {
        f.rva = code.len();
        code.extend_from_slice(f.entry);
    }
    let base = code.as_ptr() as usize;
    assert!(image::verify_entries(base, &entries));
    for i in 0..code.len() {
        code[i] ^= 1;
        assert!(!image::verify_entries(base, &entries));
        code[i] ^= 1;
    }
    assert!(!image::verify_entries(0, &entries));
    assert!(!image::verify_entries(usize::MAX, &entries));
    assert!(!image::matches(1, 0, &[0]));
}

#[test]
fn allocation_failure_restores_both_sizes_before_retrying_at_stock() {
    let (mut r3, mut r4) = (100u64, 200u64);
    let (a, b) = (&raw mut r3, &raw mut r4);
    let grown = AtomicBool::new(false);
    let mut attempts = Vec::new();
    // SAFETY: local sizes, read by the simulated allocator between writes.
    let result = unsafe {
        init_slabs(a, b, &grown, || {
            attempts.push((a.read(), b.read()));
            // Only the low byte of the title's return indicates success.
            if attempts.len() == 1 { 0x100 } else { 0x101 }
        })
    };
    assert_eq!(result, 0x101);
    assert_eq!(
        attempts,
        [(100 + R3_EXTRA_BYTES, 200 + R4_EXTRA_BYTES), (100, 200)]
    );
    assert!(!grown.load(Ordering::Acquire));
    assert_eq!(unsafe { init_slabs(a, b, &grown, || 1) }, 1);
    assert!(grown.load(Ordering::Acquire));
    assert_eq!((r3, r4), attempts[0]);
}

#[test]
fn slab_headroom_limits_growth_to_complete_records() {
    assert_eq!(bounded_target(10, 30, 48, SLAB_HEADROOM_BYTES + 95), 11);
    assert_eq!(bounded_target(10, 30, 32, SLAB_HEADROOM_BYTES - 1), 10);
    assert_eq!(bounded_target(u32::MAX, 30, 32, u64::MAX), u32::MAX);
}

#[test]
fn env_config_parses_default_disable_and_clamped_explicit() {
    assert_eq!(parse_config(None), Ok(Some(PoolConfig::Default)));
    assert_eq!(parse_config(Some("")), Ok(Some(PoolConfig::Default)));
    assert_eq!(parse_config(Some("1")), Ok(Some(PoolConfig::Default)));
    assert_eq!(parse_config(Some("auto")), Ok(Some(PoolConfig::Default)));
    assert_eq!(parse_config(Some("0")), Ok(None));
    assert_eq!(parse_config(Some("off")), Ok(None));
    assert_eq!(parse_config(Some("FALSE")), Ok(None));
    assert_eq!(
        parse_config(Some("32000")),
        Ok(Some(PoolConfig::Explicit(32_000)))
    );
    assert_eq!(
        parse_config(Some("50000")),
        Ok(Some(PoolConfig::Explicit(40_000)))
    );
    assert_eq!(
        parse_config(Some("500")),
        Ok(Some(PoolConfig::Explicit(MIN_RECORD_COUNT)))
    );
    assert_eq!(
        parse_config(Some("999999")),
        Ok(Some(PoolConfig::Explicit(MAX_RECORD_COUNT)))
    );
    assert!(parse_config(Some("bogus")).is_err());
}

#[test]
fn targets_respect_u16_sentinel_and_slab_budgets() {
    // Hard invariants from the target title image:
    // 1. Sub-pool indices stored in u16 by gpupool_record48_rebuild_q (< 65,535).
    assert!(MAX_RECORD_COUNT < u32::from(u16::MAX));
    // 2. Free-list empty sentinel is 0x1FFFF.
    assert!(MAX_RECORD_COUNT < 0x1_FFFF);
    // 3. FUN_140cc0f80 checks byte_size < 0x60_0000 for g_heap_events_pool.
    assert!(u64::from(MAX_RECORD_COUNT) * RECORD48_STRIDE < 0x60_0000);

    // Zero stock stays zero.
    assert_eq!(record48_target_count(0, PoolConfig::Default), 0);
    assert_eq!(record32_target_count(0, PoolConfig::Default), 0);

    // Default expansion grows 20,000 -> 40,000 (matching the 40,000-slot BSS free ring).
    assert_eq!(MAX_RECORD_COUNT, 40_000);
    assert_eq!(record48_target_count(20_000, PoolConfig::Default), 40_000);
    assert_eq!(record32_target_count(20_000, PoolConfig::Default), 40_000);
    // Cap stays strictly at 40,000 (matching the 40,000-slot per-frame deferred-free ring).
    assert_eq!(record32_target_count(40_000, PoolConfig::Default), 40_000);
    // Never shrinks if stock already exceeds target.
    assert_eq!(record48_target_count(50_000, PoolConfig::Default), 50_000);
    // Explicit counts above 40,000 clamp to 40,000 and fit inside the 4 MiB R3/R4 slab growth budget.
    let r48 = record48_target_count(20_000, PoolConfig::Explicit(60_000));
    assert_eq!(r48, 40_000);
    assert!(u64::from(r48 - 20_000) * RECORD48_STRIDE <= R3_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
    let r32 = record32_target_count(16_384, PoolConfig::Explicit(65_000));
    assert_eq!(r32, 40_000);
    assert!(u64::from(r32 - 16_384) * RECORD32_STRIDE <= R4_EXTRA_BYTES - SLAB_HEADROOM_BYTES);
}

#[test]
fn partial_detour_failure_rolls_back_all_three_sites() {
    let rp = TABLE;
    let origs: [AtomicUsize; 3] = std::array::from_fn(|_| AtomicUsize::new(0));
    let detours = [
        ("gpu_slabs_init", rp.gpu_slabs_init, 1, &origs[0]),
        (
            "frameheap_layout_init",
            rp.frameheap_layout_init,
            2,
            &origs[1],
        ),
        (
            "gpupool_count_lookup",
            rp.gpupool_count_lookup,
            3,
            &origs[2],
        ),
    ];
    let patched: std::cell::RefCell<std::collections::BTreeMap<usize, Vec<u8>>> =
        std::cell::RefCell::new(std::collections::BTreeMap::new());
    let mut calls = 0usize;
    let res = install_all_atomic(
        0x2000_0000,
        &detours,
        |addr, entry, _rip, _hook, orig| {
            calls += 1;
            if calls == 3 {
                return Err("injected failure on detour #3".to_owned());
            }
            patched.borrow_mut().insert(addr, vec![0xE9; entry.len()]);
            orig.store(0xBEEF_0000 + calls, Ordering::Release);
            Ok(vec![0xE9; entry.len()])
        },
        |addr, jump, orig_bytes| {
            assert_eq!(patched.borrow()[&addr], jump);
            patched.borrow_mut().insert(addr, orig_bytes.to_vec());
            Ok(())
        },
    );
    assert!(res.is_err());
    assert!(AT.get().is_none());
    let patched = patched.borrow();
    assert_eq!(
        patched
            .get(&(0x2000_0000 + rp.gpu_slabs_init.rva))
            .map(Vec::as_slice),
        Some(rp.gpu_slabs_init.entry)
    );
    assert_eq!(
        patched
            .get(&(0x2000_0000 + rp.frameheap_layout_init.rva))
            .map(Vec::as_slice),
        Some(rp.frameheap_layout_init.entry)
    );
    for orig in &origs {
        assert_eq!(orig.load(Ordering::Acquire), 0);
    }
}
