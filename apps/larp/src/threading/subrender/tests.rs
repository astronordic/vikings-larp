use super::*;

#[test]
fn clearing_reused_record_preserves_cached_cells() {
    let entry = 0x1234_5680;
    let cells: [&AtomicU64; 6] = std::array::from_fn(|n| {
        // SAFETY: track_cell returns a cell in the record's leaked allocation.
        unsafe { &*track_cell(entry, BUILT + n / 2, n % 2) }
    });
    for cell in cells {
        cell.store(17, Ordering::Relaxed);
    }
    std::thread::spawn(move || track_made(entry, 0)).join().unwrap();
    for (n, cell) in cells.into_iter().enumerate() {
        assert_eq!(cell.load(Ordering::Relaxed), 0);
        assert_eq!(std::ptr::from_ref(cell), track_cell(entry, BUILT + n / 2, n % 2));
        cell.store(23, Ordering::Relaxed);
    }
    track_made(entry, 0);
    assert!(cells.iter().all(|cell| cell.load(Ordering::Relaxed) == 0));
}

#[test]
fn cached_shadow_view_is_copied_again_for_each_use() {
    let original = [1u8; 32];
    let replacement = [2u8; 32];
    let mut targets = [original.as_ptr() as usize];
    let target = targets.as_mut_ptr();
    let row = target as usize;
    let row = std::ptr::from_ref(&row) as usize;

    let view = shadow_view(row, BUILT * 16, 0);
    // SAFETY: shadow_view returns a live 32-byte view, read here by its owner.
    assert_eq!(unsafe { (view as *const [u8; 32]).read() }, original);
    // SAFETY: target points to the first slot of targets above.
    unsafe { target.write(replacement.as_ptr() as usize) };
    assert_eq!(shadow_view(row, BUILT * 16, 0), view);
    // SAFETY: the same view was refreshed by shadow_view.
    assert_eq!(unsafe { (view as *const [u8; 32]).read() }, replacement);
    assert_ne!(shadow_view(row, (BUILT + 1) * 16, 0), view);
}

#[test]
fn asked_with_expands_workers_even_if_stale_settings_had_async_compute_on() {
    // When expanded workers (>5) are selected, `place` patches `g_rdev_async_compute_enabled_q = 0`
    // AND `settings::force_async_compute_off()` holds the title settings block field `+0x4f0 = 0`,
    // so the title uses 1 context slot per worker (`1 + 8 = 9 <= 12`, zero RT BLAS drops) even if
    // an older `settings.ini` left `async_compute_enabled = on`.
    // Users can still explicitly request 5 workers (`LARP_SUBRENDER_WORKERS=5`), and `<16T` CPUs
    // pass `most = 5` so they naturally keep 5 workers with title async compute untouched.
    let title = Some(true);
    assert_eq!(asked_with(8, None, None, None, title), Some(8));
    assert_eq!(asked_with(8, Some("auto"), None, None, title), Some(8));
    assert_eq!(asked_with(8, Some("auto"), Some("0"), None, title), Some(8));
    assert_eq!(asked_with(8, Some("8"), None, None, title), Some(8));
    assert_eq!(asked_with(8, Some("6"), None, None, title), Some(6));
    assert_eq!(asked_with(8, Some("5"), None, None, title), None);
    assert_eq!(asked_with(5, None, None, None, title), None);
    assert_eq!(asked_with(5, Some("auto"), None, None, title), None);
}

#[test]
fn async_compute_active_only_when_explicitly_enabled() {
    assert!(!async_compute_active(None));
    assert!(async_compute_active(Some(true)));
    assert!(!async_compute_active(Some(false)));
}

#[test]
fn default_cap_scales_with_logical_processors() {
    assert_eq!(default_workers(8, 8), None);
    assert_eq!(default_workers(8, 12), None);
    assert_eq!(default_workers(8, 14), None);
    assert_eq!(default_workers(8, 15), None);
    assert_eq!(default_workers(8, 16), Some(8));
    assert_eq!(default_workers(8, 20), Some(8));
    assert_eq!(default_workers(5, 16), None);
}

#[test]
fn auto_takes_expanded_workers_when_async_compute_is_unset_or_off() {
    for title in [None, Some(false)] {
        assert_eq!(asked_with(8, Some("auto"), None, None, title), Some(8));
        assert_eq!(asked_with(8, Some("auto"), Some("1"), None, title), Some(8));
        assert_eq!(asked_with(8, Some("auto"), Some("0"), None, title), Some(8));
        assert_eq!(asked_with(8, None, Some("1"), None, title), Some(8));
        assert_eq!(asked_with(8, None, None, None, title), Some(8));
        assert_eq!(asked_with(8, None, None, Some("1"), title), Some(8));
        assert_eq!(asked_with(8, Some("6"), None, None, title), Some(6));
        assert_eq!(asked_with(8, Some("6"), Some("0"), None, title), Some(6));
        assert_eq!(asked_with(8, Some("12"), None, Some("1"), title), Some(8));
        assert_eq!(asked_with(8, Some("5"), None, None, title), None);
        assert_eq!(asked_with(8, Some("3"), None, None, title), None);
        assert_eq!(asked_with(8, Some("invalid"), None, None, title), Some(8));
        assert_eq!(asked_with(5, Some("auto"), None, None, title), None);
    }
}

#[test]
fn track_cell_4096_slot_cache_handles_many_distinct_records() {
    assert_eq!(TRACK_CACHE_LEN, 4096);
    let base_addr = 0x2000_0000usize;
    let ptrs: Vec<*const AtomicU64> = (0..512usize)
        .map(|i| {
            let entry = base_addr + i * 0x80;
            track_cell(entry, BUILT, 0)
        })
        .collect();
    for (i, &first_ptr) in ptrs.iter().enumerate() {
        let entry = base_addr + i * 0x80;
        assert_eq!(track_cell(entry, BUILT, 0), first_ptr);
        assert_ne!(track_cell(entry, BUILT, 1), first_ptr);
    }
}

#[test]
fn lpt_mode_and_hoist_dep_parsing_defaults_and_opt_out() {
    assert_eq!(parse_lpt_mode(None), LptMode::Dynamic);
    assert_eq!(parse_lpt_mode(Some("dynamic")), LptMode::Dynamic);
    assert_eq!(parse_lpt_mode(Some("dyn")), LptMode::Dynamic);
    assert_eq!(parse_lpt_mode(Some("auto")), LptMode::Dynamic);
    assert_eq!(parse_lpt_mode(Some("0")), LptMode::Off);
    assert_eq!(parse_lpt_mode(Some("off")), LptMode::Off);
    assert_eq!(parse_lpt_mode(Some("false")), LptMode::Off);
    assert_eq!(parse_lpt_mode(Some("all")), LptMode::All);
    assert_eq!(parse_lpt_mode(Some("top4")), LptMode::TopN(4));
    assert_eq!(parse_lpt_mode(Some("top6")), LptMode::TopN(6));
    assert_eq!(parse_lpt_mode(Some("10")), LptMode::TopN(10));
    assert_eq!(parse_lpt_mode(Some("99")), LptMode::TopN(32));
    assert_eq!(parse_lpt_mode(Some("garbage")), LptMode::Dynamic);

    assert_eq!(parse_hoist_dep_mode(None), (true, 6, "cap6"));
    assert_eq!(parse_hoist_dep_mode(Some("cap6")), (true, 6, "cap6"));
    assert_eq!(parse_hoist_dep_mode(Some("cap5")), (true, 5, "cap5"));
    assert_eq!(parse_hoist_dep_mode(Some("cap7")), (true, 7, "cap7"));
    assert_eq!(parse_hoist_dep_mode(Some("ready")), (true, 128, "ready"));
    assert_eq!(parse_hoist_dep_mode(Some("off")), (false, 128, "off"));
    assert_eq!(parse_hoist_dep_mode(Some("0")), (false, 128, "off"));
}

#[test]
fn dynamic_lpt_orders_heavy_descending_breaks_ties_fifo_and_never_hoists_unready() {
    // (task_ptr, weight_us, fifo_idx)
    // task 100: tiny (400 us), task 101: unready dep (0 us),
    // task 102: 5000 us, task 103: 9000 us, task 104: 5000 us (tie with 102),
    // task 105: 7500 us, task 106: 1200 us (exact threshold), task 107: 1199 us (below threshold).
    let tasks = [
        (100, 400, 0),
        (101, 0, 1),
        (102, 5_000, 2),
        (103, 9_000, 3),
        (104, 5_000, 4),
        (105, 7_500, 5),
        (106, 1_200, 6),
        (107, 1_199, 7),
    ];
    let mut out = [0usize; 8];

    // Dynamic with limit=4 (e.g. 6 workers -> hoist_room=4, keeping 2 FIFO workers):
    // Hoists 103 (9000), 105 (7500), 102 (5000, fifo 2), 104 (5000, fifo 4).
    // Remainder preserves exact FIFO order: 100, 101 (unready), 106, 107.
    let hoisted = lpt_schedule_wave(&tasks, LptMode::Dynamic, 4, &mut out);
    assert_eq!(hoisted, 4);
    assert_eq!(out, [103, 105, 102, 104, 100, 101, 106, 107]);

    // Dynamic with cap6 (limit=6, e.g. 8 workers): only 5 tasks meet >= 1200 us.
    let hoisted = lpt_schedule_wave(&tasks, LptMode::Dynamic, 6, &mut out);
    assert_eq!(hoisted, 5);
    assert_eq!(out, [103, 105, 102, 104, 106, 100, 101, 107]);

    // TopN(2): hoists top 2 strictly by weight with FIFO tie-breaking.
    let hoisted = lpt_schedule_wave(&tasks, LptMode::TopN(2), 2, &mut out);
    assert_eq!(hoisted, 2);
    assert_eq!(out, [103, 105, 100, 101, 102, 104, 106, 107]);

    // Off: strict FIFO identity.
    let hoisted = lpt_schedule_wave(&tasks, LptMode::Off, 6, &mut out);
    assert_eq!(hoisted, 0);
    assert_eq!(out, [100, 101, 102, 103, 104, 105, 106, 107]);
}

#[test]
fn p11_only_inherits_its_waiting_consumers_cost_until_release() {
    assert_eq!(p11_producer_weight(5_000, 9_000, false), 9_000);
    assert_eq!(p11_producer_weight(5_000, 9_000, true), 5_000);
    assert_eq!(p11_producer_weight(9_000, 5_000, false), 9_000);
    let mut out = [0; 3];
    // Only the producer is now ready. B stays blocked at zero weight.
    let tasks = [(1, 7_000, 0), (2, p11_producer_weight(2_000, 8_000, false), 1), (3, 0, 2)];
    assert_eq!(lpt_schedule_wave(&tasks, LptMode::Dynamic, 1, &mut out), 1);
    assert_eq!(out, [2, 1, 3]);
}

#[test]
fn wave_stops_at_sentinel_even_inside_carried_credits() {
    let ring = [10, 11, 12, 0, 14];
    for carried in 0..=ring.len() {
        let mut reads = 0;
        let tasks: Vec<_> = unpinned_wave(ring.len(), carried, |j| {
            reads += 1;
            ring[j]
        }).collect();
        assert_eq!(reads, 4);
        assert_eq!(tasks, &ring[carried.min(3)..3]);
    }
    assert_eq!(unpinned_wave(2, 1, |j| ring[j]).collect::<Vec<_>>(), [11]);
}

#[test]
fn already_ordered_wave_keeps_its_credits_and_fifo_tail() {
    let tasks = [(8, 3500, 0), (6, 3500, 1), (7, 0, 2), (5, 3200, 3)];
    let mut out = [0; 4];
    assert_eq!(lpt_schedule_wave(&tasks, LptMode::Dynamic, 2, &mut out), 2);
    assert_eq!(out, [8, 6, 7, 5]);
}

#[test]
fn bounded_wave_matches_stable_heavy_sort_across_the_full_ring() {
    let tasks: Vec<_> = (0..128).map(|i| (i, ((i * 13) % 17) as u32 * 500, i as u8)).collect();
    for limit in [0, 1, 4, 7, 128] {
        let mut expected: Vec<_> = tasks.iter().filter(|t| t.1 >= LPT_HEAVY_US).map(|t| t.0).collect();
        expected.sort_by_key(|&i| std::cmp::Reverse(tasks[i].1));
        expected.truncate(limit);
        let mut out = [0; 128];
        assert_eq!(lpt_schedule_wave(&tasks, LptMode::Dynamic, limit, &mut out), expected.len());
        let rest: Vec<_> = (0..128).filter(|i| !expected.contains(i)).collect();
        expected.extend(rest);
        assert_eq!(out.as_slice(), expected);
    }
}

#[test]
fn ema_timing_update_and_cold_start_weight_fallback() {
    // Cold start seeds directly with clamped sample.
    assert_eq!(ema_blend(0, 6_400), 6_400);
    assert_eq!(ema_blend(0, 120_000), LPT_EMA_CLAMP_US);

    // Steady-state 7/8 smoothing converges monotonically without overshoot.
    let mut ema = ema_blend(0, 8_000);
    assert_eq!(ema, 8_000);
    ema = ema_blend(ema, 4_000);
    assert_eq!(ema, 7_500); // (8000*7 + 4000) / 8
    for _ in 0..40 {
        ema = ema_blend(ema, 4_000);
    }
    assert!(ema <= 4_050 && ema >= 4_000);

    // A clipped wall-time sample uses ordinary smoothing. One hitch
    // must not make an 8 ms phase outrank a sustained 15 ms phase.
    for spike in [78_800, 220_700, 279_600, u32::MAX] {
        assert_eq!(ema_blend(8_000, spike), 13_250);
    }
    assert_eq!(ema_blend(2_000, 3_999), 2_249);
    let burst = ema_blend(400, 8_000);
    assert!(burst >= DYN_HEAVY_US);
    let mut out = [0; 3];
    let tasks = [(1, 0, 0), (2, 3_500, 1), (3, burst, 2)];
    assert_eq!(lpt_schedule_wave(&tasks, LptMode::Dynamic, 1, &mut out), 1);
    assert_eq!(out, [3, 1, 2]);

    // Cold-start fallback weights (ema == 0).
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, false, false, false, 1, 0x015b_4aa0), 23_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightA, false, false, false, 1, 0x015b_4aa0), 23_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightA, true, false, false, 1, 0x015b_4aa0), 11_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightA, true, true, false, 1, 0x015b_4aa0), 5_000);
    // A duplicate instance of the lighting function is weighed unsplit.
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, true, true, false, 1, 0x015b_4aa0), 23_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightA2, true, true, false, 1, 0), 6_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightB, false, false, false, 1, 0), 22_500);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightB, true, true, false, 1, 0), 7_500);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::LightC, true, true, false, 1, 0), 5_500);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, false, false, false, 11, 0x0125_8ad0), 10_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::P11A, false, false, true, 11, 0x0125_8ad0), 4_800);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::P11A, false, false, false, 11, 0x0125_8ad0), 10_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, false, false, true, 11, 0x0125_8ad0), 10_000);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::P11B, false, false, true, 11, 0), 5_200);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, false, false, false, 78, 0x0093_cd10), 7_900);
    assert_eq!(lpt_resolve_weight(0, PhaseSeedKind::Normal, false, false, false, 99, 0xDEAD_BEEF), 0);

    // Live non-zero EMA overrides cold-start seed weights.
    assert_eq!(lpt_resolve_weight(3_456, PhaseSeedKind::LightB, true, true, false, 1, 0), 3_456);
    assert_eq!(lpt_resolve_weight(9_876, PhaseSeedKind::Normal, false, false, false, 78, 0x0093_cd10), 9_876);
}

#[test]
fn byte_signature_verification_fails_closed_on_mismatched_bytes_and_non_retail_builds() {
    assert!(is_retail_1_0_2_1(RETAIL_1_0_2_1_BLAKE3, RETAIL_RUN_PHASES_RVA));
    assert!(is_retail_1_0_2_1(&RETAIL_1_0_2_1_BLAKE3.to_ascii_uppercase(), RETAIL_RUN_PHASES_RVA));
    assert!(!is_retail_1_0_2_1("0000000000000000000000000000000000000000000000000000000000000000", RETAIL_RUN_PHASES_RVA));
    assert!(!is_retail_1_0_2_1(RETAIL_1_0_2_1_BLAKE3, RETAIL_RUN_PHASES_RVA + 0x10));

    // Synthetic image buffer exercising `verify_call_sites` and `verify_byte_checks`.
    let mut image = vec![0x90u8; 0x100];
    let site_a = CallSitePatch { name: "site_a", rva: 0x10, expected: [0xE8, 0x11, 0x22, 0x33, 0x44] };
    let site_b = CallSitePatch { name: "site_b", rva: 0x30, expected: [0xE8, 0xAA, 0xBB, 0xCC, 0xDD] };
    image[0x10..0x15].copy_from_slice(&site_a.expected);
    image[0x30..0x35].copy_from_slice(&site_b.expected);
    image[0x50..0x57].copy_from_slice(&FREE_PHASE_ENTRY);
    let check = ByteCheck { name: "free_entry", rva: 0x50, expected: &FREE_PHASE_ENTRY };
    let base = image.as_ptr() as usize;

    // SAFETY: `image` covers offsets 0..0x100.
    unsafe {
        assert!(verify_call_sites(base, &[site_a, site_b]).is_ok());
        assert!(verify_byte_checks(base, &[check]).is_ok());
    }

    // Flip a single byte in the second call site: group check must fail closed cleanly.
    image[0x34] ^= 0x01;
    let err = unsafe { verify_call_sites(base, &[site_a, site_b]) }.unwrap_err();
    assert!(err.contains("site_b"), "unexpected error: {err}");
    assert!(err.contains("0x30"), "unexpected error: {err}");

    // Flip a single byte in the prologue check: must fail closed cleanly.
    image[0x53] ^= 0xFF;
    let err = unsafe { verify_byte_checks(base, &[check]) }.unwrap_err();
    assert!(err.contains("free_entry"), "unexpected error: {err}");
    assert!(err.contains("0x50"), "unexpected error: {err}");
}

#[test]
fn retail_call_site_displacements_resolve_to_expected_targets() {
    let target_of = |site: CallSitePatch| -> usize {
        assert_eq!(site.expected[0], 0xE8, "{} must be E8 call rel32", site.name);
        let rel = i32::from_le_bytes(site.expected[1..5].try_into().unwrap());
        (site.rva + 5).wrapping_add_signed(rel as isize)
    };
    assert_eq!(target_of(SITE_WAKE), 0x0000_5930);
    assert_eq!(target_of(SITE_LOCK), 0x04E9_B640);
    assert_eq!(target_of(SITE_POP_LOCK), 0x04E9_B640);
    assert_eq!(target_of(SITE_EXEC), 0x043C_4370);
    assert_eq!(target_of(SITE_WAVE_WAIT), WAVE_WAIT_RVA);
    assert_eq!(target_of(SITE_LIGHT_VP), 0x0500_3EE0);
    assert_eq!(target_of(SITE_LIGHT_3F), 0x0036_9A50);
    assert_eq!(target_of(SITE_LIGHT_5120), 0x050C_CB70);
    assert_eq!(target_of(SITE_MIRROR_WEIGHTS), MIRROR_UPLOAD.rva);
    assert_eq!(target_of(SITE_LIGHT_47), 0x0036_9A50);
    assert_eq!(target_of(SITE_LIGHT_48), 0x0036_9A50);
    assert_eq!(target_of(SITE_LIGHT_49), 0x0036_9A50);
    assert_eq!(target_of(SITE_LIGHT_49B), 0x0329_8510);
    assert_eq!(target_of(SITE_LIGHT_62EB), 0x0359_A320);
    assert_eq!(target_of(SITE_LIGHT_63B4), 0x052D_22E0);
    assert_eq!(target_of(SITE_LIGHT_4E), 0x0036_9A50);
    assert_eq!(target_of(SITE_P11_58), 0x0036_9A50);
    assert_eq!(target_of(SITE_P11_6D), 0x0036_9A50);
    let request = P11_TARGET_CHECKS.iter().find(|c| c.rva == 0x0125_9248).unwrap();
    let cleanup = P11_TARGET_CHECKS.iter().find(|c| c.rva == P11_CLEANUP).unwrap();
    let call_target = |check: &ByteCheck, offset: usize| {
        target_of(CallSitePatch {
            name: check.name,
            rva: check.rva + offset,
            expected: check.expected[offset..offset + 5].try_into().unwrap(),
        })
    };
    assert_eq!(call_target(cleanup, 0), 0x0200_F610);
    assert_eq!(call_target(request, 3), 0x0542_5710);
    assert_eq!(call_target(request, 0x48), 0x04DB_CE00);
}

#[test]
fn deferred_wakes_are_made_once_after_the_sentinels() {
    let (pending, deferred) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let events: [AtomicUsize; 16] = [const { AtomicUsize::new(0) }; 16];
    for (slot, event) in events.iter().zip([0x10, 0x20, 0, 0x40, 0x50, 0x60]) {
        slot.store(event, Ordering::Relaxed);
    }
    pending.store(6, Ordering::Relaxed);
    let mut woken = Vec::new();

    // The first sentinel's lock holds the wave's wakes back.
    assert_eq!(defer_wakes(&pending, &deferred), 6);
    // The later sentinels' locks find no pending wave and wake nobody.
    assert_eq!(pending.load(Ordering::Relaxed), 0);
    assert_eq!(take_wakes(&pending, &events, |event| woken.push(event)), 0);
    assert!(woken.is_empty());
    // The completion wait makes them all, in order, null events left out.
    assert_eq!(take_wakes(&deferred, &events, |event| woken.push(event)), 6);
    assert_eq!(woken, [0x10, 0x20, 0x40, 0x50, 0x60]);
    // Once: the waits for the wave's other tasks make none again.
    assert_eq!(take_wakes(&deferred, &events, |event| woken.push(event)), 0);
    assert_eq!(woken.len(), 5);
    // A length past the buffer cannot read past it.
    deferred.store(99, Ordering::Relaxed);
    assert_eq!(take_wakes(&deferred, &events, |_| {}), events.len());
}

#[test]
fn wake_deferral_falls_back_on_tight_malformed_or_uncertain_queues() {
    // Eight workers, forty tasks queued.
    assert!(may_defer_wake(8, 8, 40, 10, 50));
    assert!(may_defer_wake(8, 8, 30, 120, 22), "a wrapped ring");
    // The sentinels must all fit: the title drops one it has no room for.
    assert!(may_defer_wake(8, 8, 120, 0, 120));
    assert!(!may_defer_wake(8, 8, 121, 0, 121));
    assert!(may_defer_wake(6, 6, 122, 100, 94));
    assert!(!may_defer_wake(6, 6, 123, 100, 95));
    assert!(!may_defer_wake(1, 1, 128, 5, 5), "a full ring");
    // Indices that do not describe the ring.
    assert!(!may_defer_wake(8, 8, 40, 10, 51));
    assert!(!may_defer_wake(8, 8, 40, 128, 40));
    assert!(!may_defer_wake(8, 8, 40, 10, 178));
    assert!(!may_defer_wake(8, 8, u32::MAX as usize, 10, 9));
    // Buffered wakes that are not one for each of the wave's workers.
    assert!(!may_defer_wake(5, 8, 40, 10, 50));
    assert!(!may_defer_wake(8, 5, 40, 10, 50));
    assert!(!may_defer_wake(17, 17, 40, 10, 50), "wakes past the buffer were made at once");
}

#[test]
fn waves_without_workers_or_wakes_have_nothing_to_defer() {
    assert!(!may_defer_wake(0, 0, 40, 10, 50));
    assert!(!may_defer_wake(0, 8, 40, 10, 50));
    assert!(!may_defer_wake(8, 0, 40, 10, 50));
    let (pending, deferred) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let events: [AtomicUsize; 16] = [const { AtomicUsize::new(0x77) }; 16];
    assert_eq!(defer_wakes(&pending, &deferred), 0);
    assert_eq!(deferred.load(Ordering::Relaxed), 0);
    assert_eq!(take_wakes(&deferred, &events, |_| panic!("no worker to wake")), 0);
    // Nothing is ever held without the wait hook, and a wait with
    // nothing held is the title's wait alone.
    assert!(!DEFER_WAKE_READY.load(Ordering::Relaxed));
    assert_eq!(LPT_DEFERRED_LEN.load(Ordering::Relaxed), 0);
    lpt_flush_deferred_wakes();
    assert_eq!(DEFERRED_WAVES.load(Ordering::Relaxed), 0);
}

#[test]
fn defer_wake_checks_pin_the_sentinel_loop_and_its_queue_words() {
    let [entry, push, end, wait, wrapper] = &DEFER_WAKE_CHECKS;
    // The address a rip-relative operand or branch at `at` names, its
    // instruction ending `tail` bytes after the displacement.
    let rel32 = |check: &ByteCheck, at: usize, tail: usize| {
        let rel = i32::from_le_bytes(check.expected[at..at + 4].try_into().unwrap());
        (check.rva + at + 4 + tail).wrapping_add_signed(rel as isize)
    };
    // No workers: straight to the waits. Else the loop, which begins
    // with the hooked lock and is checked from right behind it.
    assert_eq!(rel32(entry, 2, 1), WAVE_WORKERS_RVA);
    assert_eq!(rel32(entry, 19, 0), wait.rva);
    assert_eq!(entry.rva + entry.expected.len(), SITE_LOCK.rva);
    assert_eq!(push.rva, SITE_LOCK.rva + 5);
    // Verify that the sentinel check overlaps Tequila's fallback hook.
    assert_eq!(push.rva + 80, SITE_UNLOCK.rva);
    assert_eq!(&push.expected[80..], &SITE_UNLOCK.expected);
    // The queue words `lpt_wake_wave` reads, and the ring's length.
    assert_eq!(rel32(push, 2, 0), 0x09C3_BE50);
    assert_eq!(push.expected[6..11], [0x3D, 0x80, 0x00, 0x00, 0x00]);
    assert_eq!(u32::from_le_bytes(push.expected[7..11].try_into().unwrap()) as usize, QUEUE_RING_LEN);
    assert_eq!(rel32(push, 19, 0), 0x09C3_BE48);
    assert_eq!(rel32(push, 51, 0), 0x09C3_BA30);
    assert_eq!(rel32(push, 76, 0), 0x09C3_BE50);
    // It leaves the mutex after every sentinel.
    assert_eq!(push.expected[80], 0xE8);
    assert_eq!(rel32(push, 81, 0), 0x04E9_B630);
    // One sentinel for each worker, then the waits.
    assert_eq!(rel32(end, 6, 0), WAVE_WORKERS_RVA);
    assert_eq!(rel32(end, 12, 0), SITE_LOCK.rva - 3);
    assert_eq!(rel32(end, 17, 0), wait.rva);
    assert_eq!(wait.rva + wait.expected.len(), SITE_WAVE_WAIT.rva);
    // The wait the hook goes on to: forever, on the event alone.
    assert_eq!(wrapper.expected[..5], [0xBA, 0xFF, 0xFF, 0xFF, 0xFF]);
    assert_eq!(rel32(wrapper, 8, 0), 0x0679_3B20);
}

#[test]
fn mirror_checks_reject_changed_helpers_and_caller_bytes() {
    let before = LIGHT_2WAY_TARGET_CHECKS.iter().find(|c| c.rva == 0x025E_851B).unwrap();
    let after = LIGHT_2WAY_TARGET_CHECKS.iter().find(|c| c.rva == 0x025E_8533).unwrap();
    // Together with the call itself, the checks cover the whole block.
    assert_eq!(before.rva + before.expected.len(), SITE_MIRROR_WEIGHTS.rva);
    assert_eq!(SITE_MIRROR_WEIGHTS.rva + 5, after.rva);
    assert_eq!(after.rva + after.expected.len(), 0x025E_854A);
    assert_eq!(after.expected[8], 0xE8);
    let rel = i32::from_le_bytes(after.expected[9..13].try_into().unwrap());
    assert_eq!((after.rva + 13).wrapping_add_signed(rel as isize), MIRROR_NOTIFY.rva);

    for helper in [&MIRROR_UPLOAD, &MIRROR_NOTIFY, before, after] {
        let check = LIGHT_2WAY_TARGET_CHECKS.iter().find(|c| c.rva == helper.rva).unwrap();
        let local = ByteCheck { rva: 0, ..*check };
        let mut image = helper.expected.to_vec();
        let verify = |bytes: &[u8]| {
            assert_eq!(bytes.len(), local.expected.len());
            // SAFETY: the fixture maps the entire range at offset zero.
            unsafe { verify_byte_checks(bytes.as_ptr() as usize, &[local]) }
        };
        verify(&image).unwrap();
        for i in 0..image.len() {
            image[i] ^= 1;
            assert!(verify(&image).unwrap_err().contains(helper.name));
            image[i] ^= 1;
        }
    }
}

#[test]
fn mirror_weights_are_shared_only_within_the_current_split() {
    for role in [1, 4] {
        let mut src = std::array::from_fn::<u8, MIRROR_BYTES, _>(|i| i as u8);
        let original = src;
        let pending = MirrorWeights::capture(role, 23, 9, &src);
        src.fill(0);
        let weights = MirrorWeights::for_epoch(pending, 23).unwrap();
        assert_eq!(weights.id, 9);
        assert_eq!(weights.bytes, original);
        assert!(MirrorWeights::for_epoch(pending, 24).is_none());
        assert_eq!(MirrorWeights::for_epoch(pending, 23).unwrap().bytes, original);
    }
    let data = [0; MIRROR_BYTES];
    for role in [0, 2, 3] {
        assert!(MirrorWeights::capture(role, 23, 9, &data).is_none());
    }
    assert!(MirrorWeights::capture(1, 23, 0, &data).is_none());
    assert!(MirrorWeights::capture(1, 23, u32::MAX, &data).is_none());
    assert!(MirrorWeights::capture(1, 23, 9, &data[..47]).is_none());
}

#[test]
fn mirror_weights_reupload_and_notify_the_consuming_context() {
    extern "system" fn upload(ctx: usize, id: u32, src: *const u8, size: usize) -> usize {
        // SAFETY: the fixture reserves the first 64 bytes for the call trace.
        unsafe {
            (ctx as *mut u32).write(id);
            if size == MIRROR_BYTES {
                std::ptr::copy_nonoverlapping(src, (ctx + 16) as *mut u8, size);
            }
        }
        ctx + 16
    }

    extern "system" fn notify(ctx: usize, id: u32, data: usize) {
        // SAFETY: as in upload, the trace is in the fixture's first 64 bytes.
        unsafe {
            ((ctx + 4) as *mut u32).write(id);
            ((ctx + 8) as *mut usize).write(data);
        }
    }

    let mut context = vec![u64::MAX; 0x7100 / 8];
    let ctx = context.as_mut_ptr() as usize;
    let weights = MirrorWeights::capture(4, 23, 9, &[0xAB; MIRROR_BYTES]).unwrap();
    // SAFETY: context covers the slot flags and is live throughout both calls.
    unsafe { weights.bind(ctx, upload, notify) };
    assert_eq!(context[0], 9 | (9 << 32));
    assert_eq!(context[1], (ctx + 16) as u64);
    assert_eq!(&context[2..8], &[0xABAB_ABAB_ABAB_ABAB; 6]);
    assert_eq!(context[0x70C0 / 8], 0xFFFF_0000_FFFF_FFFF);
}

struct Credits {
    active: AtomicU32,
    initial: AtomicU32,
    workers: AtomicU32,
    reserve: AtomicU32,
    pops: u32,
}

impl Credits {
    fn new() -> Self {
        Self {
            active: AtomicU32::new(0),
            initial: AtomicU32::new(0),
            workers: AtomicU32::new(8),
            reserve: AtomicU32::new(FIFO_RESERVE_DEFAULT),
            pops: 0,
        }
    }

    /// A wave with the legacy two-worker FIFO reserve.
    fn start_wave(&mut self, mode: LptMode, cap_hoist: usize, workers: u32, tracking: bool) -> usize {
        self.start_wave_reserving(mode, cap_hoist, workers, FIFO_RESERVE_DEFAULT, tracking)
    }

    fn start_wave_reserving(
        &mut self,
        mode: LptMode,
        cap_hoist: usize,
        workers: u32,
        reserve: u32,
        tracking: bool,
    ) -> usize {
        let (room, _) = begin_wave_credits(
            &self.active,
            &self.initial,
            &self.workers,
            &self.reserve,
            self.pops,
            workers,
            reserve,
            tracking,
        );
        self.pops = 0;
        let hoisted = initial_hoist_limit(mode, cap_hoist, room);
        grant_initial_credits(&self.active, &self.initial, hoisted as u32, tracking);
        hoisted
    }

    fn pop(&mut self, count: usize) -> PopCredit {
        let credit = pop_credit(
            self.pops,
            self.initial.load(Ordering::Relaxed),
            self.workers.load(Ordering::Relaxed),
            self.reserve.load(Ordering::Relaxed),
            self.active.load(Ordering::Acquire),
            count,
        );
        self.pops += 1;
        if credit == PopCredit::MayHoist {
            self.active.fetch_add(1, Ordering::AcqRel);
        }
        credit
    }

    fn finish_hoisted(&self) {
        release_credit(&self.active);
    }

    fn active(&self) -> u32 {
        self.active.load(Ordering::Acquire)
    }
}

#[test]
fn fifo_workers_cannot_hoist_while_initial_hoists_fill_room() {
    // 8 workers: cap6 leaves 2 FIFO workers.
    let mut c = Credits::new();
    assert_eq!(c.start_wave(LptMode::Dynamic, 6, 8, true), 6);
    for _ in 0..6 {
        assert_eq!(c.pop(40), PopCredit::InheritInitial);
    }
    assert_eq!(c.pop(34), PopCredit::Fifo);
    assert_eq!(c.pop(33), PopCredit::Fifo);
    assert_eq!(c.active(), 6);
    assert_eq!(hoist_room(8, 2, c.active()), 0);
    assert_eq!(c.pop(32), PopCredit::Fifo);
    assert_eq!(c.active(), 6);

    // 6 workers (6C/12T default): cap6 clamps to room=4, leaving 2 FIFO workers.
    let mut c6 = Credits::new();
    assert_eq!(c6.start_wave(LptMode::Dynamic, 6, 6, true), 4);
    for _ in 0..4 {
        assert_eq!(c6.pop(40), PopCredit::InheritInitial);
    }
    assert_eq!(c6.pop(36), PopCredit::Fifo);
    assert_eq!(c6.pop(35), PopCredit::Fifo);
    assert_eq!(c6.active(), 4);
    assert_eq!(hoist_room(6, 2, c6.active()), 0);
}

#[test]
fn finished_initial_hoist_frees_one_dynamic_hoist_and_unpopped_credits_carry() {
    let mut c = Credits::new();
    c.start_wave(LptMode::Dynamic, 6, 8, true);
    for _ in 0..8 {
        c.pop(40);
    }
    c.finish_hoisted();
    assert_eq!(c.active(), 5);
    assert_eq!(hoist_room(8, 2, c.active()), 1);
    assert_eq!(c.pop(30), PopCredit::MayHoist);
    assert_eq!(c.active(), 6);
    assert_eq!(c.pop(29), PopCredit::Fifo);
    assert_eq!(c.active(), 6);

    // Unpopped initial hoists keep their credits across wave boundaries.
    let mut u = Credits::new();
    u.start_wave(LptMode::Dynamic, 6, 8, true);
    for _ in 0..4 {
        assert_eq!(u.pop(40), PopCredit::InheritInitial);
    }
    u.finish_hoisted();
    u.finish_hoisted();
    assert_eq!(u.active(), 4);
    assert_eq!(u.start_wave(LptMode::Dynamic, 6, 8, true), 2);
    assert_eq!(u.active(), 6);
    assert_eq!(u.initial.load(Ordering::Relaxed), 4);
    for _ in 0..4 {
        assert_eq!(u.pop(40), PopCredit::InheritInitial);
    }
    for _ in 4..10 {
        assert_eq!(u.pop(30), PopCredit::Fifo);
    }
    assert_eq!(u.active(), 6);
}

#[test]
fn every_mode_and_worker_count_keeps_two_fifo_workers_for_cycle_safety() {
    let modes = [LptMode::TopN(4), LptMode::TopN(6), LptMode::TopN(32), LptMode::Dynamic, LptMode::All];
    for workers in 5..=8u32 {
        for mode in modes {
            for cap_hoist in [5, 6, 7, 128] {
                for tracking in [true, false] {
                    let mut c = Credits::new();
                    c.active.store(3, Ordering::Release);
                    let hoisted = c.start_wave(mode, cap_hoist, workers, tracking) as u32;
                    if tracking {
                        assert!(3 + hoisted <= workers - 2, "{mode:?} cap={cap_hoist} workers={workers}");
                    } else {
                        assert_eq!(hoisted, 0, "{mode:?} cap={cap_hoist} workers={workers}");
                    }
                    for _ in 0..3 * workers {
                        c.pop(60);
                        assert!(c.active() <= workers - 2, "{mode:?} cap={cap_hoist} workers={workers}");
                    }
                }
            }
        }
    }
    assert_eq!(wave_workers(3, 8), 3);
    assert_eq!(wave_workers(12, 6), 6);
    assert_eq!(initial_hoist_limit(LptMode::Off, 128, 6), 0);
    assert_eq!(initial_hoist_limit(LptMode::All, 128, 6), 6);

    // Release and wave boundary never underflow.
    let d = Credits::new();
    d.finish_hoisted();
    assert_eq!(d.active(), 0);
    d.active.store(1, Ordering::Release);
    d.finish_hoisted();
    d.finish_hoisted();
    assert_eq!(d.active(), 0);
}

#[test]
fn tail_pick_matches_fifo_ties_and_remaining_max_for_every_readiness_mask() {
    let weights = [800, 7_000, 1_200, 7_000, 4_000, 0, 9_000];
    for mask in 0..1usize << weights.len() {
        let mut tail = TailPick::default();
        for (i, &weight) in weights.iter().enumerate() {
            tail.consider(i + 1, 100 + i, mask & (1 << i) != 0, weight);
        }
        let best = weights.iter().enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, &w)| w).max().unwrap_or(0);
        let winner = (0..weights.len()).find(|&i| best > 0 && weights[i] == best && mask & (1 << i) != 0);
        assert_eq!(tail.weight, best);
        assert_eq!(tail.index, winner.map_or(0, |i| i + 1));
        assert_eq!(tail.phase, winner.map_or(0, |i| i + 100));
        for head in [500, 12_000] {
            for picked in 0..=weights.len() {
                let actual = std::iter::once(head).chain(weights).enumerate()
                    .filter(|&(i, _)| i != picked)
                    .map(|(_, w)| w).max().unwrap();
                let bound = tail.remaining_bound(picked, head);
                if picked == 0 || picked == tail.index {
                    assert_eq!(bound, actual);
                } else {
                    // Lighting may redirect a hoist to a lighter producer.
                    assert!(bound >= actual);
                }
            }
        }
    }
}

#[test]
fn rotating_the_only_heavy_task_allows_fast_fifo_pops() {
    let mut tail = TailPick::default();
    for i in 1..120 {
        tail.consider(i, i, true, if i == 119 { 24_000 } else { 700 });
    }
    assert_eq!(tail.index, 119);
    assert!(tail.remaining_bound(tail.index, 900) < DYN_HEAVY_US);
    // A blocked old head stays queued and can become runnable at any time.
    assert_eq!(tail.remaining_bound(tail.index, 14_000), 14_000);
}

#[test]
fn segment_bound_stops_at_wrapped_sentinel_and_producer_ordering_swaps_a2_first() {
    let bound = 42 << 30 | 126 << 23 | 3 << 16 | 2900;
    for head in [126, 127, 0, 1, 2] {
        assert_eq!(segment_prefix_bound(bound, 42, head), Some(2900));
    }
    for head in [125, 3, 4] {
        assert_eq!(segment_prefix_bound(bound, 42, head), None);
    }
    assert_eq!(segment_prefix_bound(bound, 43, 1), None);

    let mut tasks = [13, 22, 17, 12, 93];
    order_lighting_producer(&mut tasks, 12, 22);
    assert_eq!(tasks, [13, 12, 17, 22, 93]);
    order_lighting_producer(&mut tasks, 12, 27);
    assert_eq!(tasks, [13, 12, 17, 22, 93]);
}

#[test]
fn lighting_wave_orders_the_active_producer_before_c() {
    let source = 12;
    let c = PART_C_PHASE.addr();
    for (four_way, producer) in [(false, source), (true, PART_A2_PHASE.addr())] {
        let order = LightingOrder::new(true, four_way, source, false, false, ThreeWaySync::Past46).unwrap();
        let ready = [(11, source), (22, PART_A2_PHASE.addr()), (33, c)];
        let mut out = [33, 11, 22];
        order.order_wave(&mut out, ready.into_iter());
        assert_eq!(out, if producer == source { [11, 33, 22] } else { [22, 11, 33] });
    }
}

#[test]
fn lighting_worker_keeps_the_active_producer_ahead_of_c() {
    let source = 12;
    let c = PART_C_PHASE.addr();
    for (four_way, producer) in [(false, source), (true, PART_A2_PHASE.addr())] {
        for sync in [ThreeWaySync::Past46, ThreeWaySync::Past47, ThreeWaySync::Full] {
            let order = LightingOrder::new(true, four_way, source, false, false, sync).unwrap();
            assert_eq!(order.producer, producer);
            assert_eq!(order.producer_pick(Some(producer), c, 1, None), 0);
            assert_eq!(order.producer_pick(Some(c), 0, 0, Some(2)), 2);
            assert_eq!(order.producer_pick(Some(99), c, 1, Some(2)), 2);
            assert_eq!(order.producer_pick(Some(99), c, 1, None), 1);
        }
        assert!(LightingOrder::new(true, four_way, source, false, false, ThreeWaySync::None).is_none());
    }
    assert!(LightingOrder::new(true, false, 0, true, false, ThreeWaySync::Past46).is_none());
    assert!(LightingOrder::new(false, false, source, true, false, ThreeWaySync::Past46).is_none());
}

#[test]
fn a2_first_and_fast_pop_switches_default_on_with_opt_out() {
    for on in [None, Some("1"), Some("on"), Some("true"), Some("yes"), Some("garbage"), Some("")] {
        assert!(parse_default_on(on), "{on:?}");
    }
    for off in ["0", "off", "false", "no", " OFF ", "False"] {
        assert!(!parse_default_on(Some(off)), "{off}");
    }
}

#[test]
fn lighting_order_is_released_once_the_producer_signals_past_46() {
    let source = 12;
    let (a2, b, c) = (PART_A2_PHASE.addr(), PART_B_PHASE.addr(), PART_C_PHASE.addr());

    // Four-way, A2-first (the new default): both B and C are owed A2.
    let fresh = || LightingOrder::new(true, true, source, true, false, ThreeWaySync::Past46).unwrap();
    let order = fresh().pending(false, false).unwrap();
    assert_eq!(order.producer, a2);
    assert!(order.before_b && order.before_c);
    assert!(order.is_consumer(b) && order.is_consumer(c));
    // Each consumer is released independently (every C sync mode today
    // implies PAST_46, but `pending` does not rely on it).
    let order = fresh().pending(false, true).unwrap();
    assert!(order.before_b && !order.before_c);
    assert!(order.is_consumer(b) && !order.is_consumer(c));
    let order = fresh().pending(true, false).unwrap();
    assert!(!order.before_b && order.before_c);
    // PAST_46 reached for both: nothing is owed, the O(1) fast path reopens.
    assert!(fresh().pending(true, true).is_none());

    // Three-way: only C is ever owed Part A.
    let three = || LightingOrder::new(true, false, source, true, false, ThreeWaySync::Past46).unwrap();
    assert_eq!(three().pending(false, false).unwrap().producer, source);
    assert!(three().pending(true, false).unwrap().before_c);
    assert!(three().pending(false, true).is_none());

    // Four-way without C's sync: B alone, released by PAST_46.
    let four = LightingOrder::new(true, true, source, true, false, ThreeWaySync::None).unwrap();
    assert!(four.before_b && !four.before_c);
    assert!(LightingOrder::new(true, true, source, true, false, ThreeWaySync::None).unwrap().pending(true, false).is_none());
    // A2-first opted out keeps the previous behavior (no B constraint).
    assert!(LightingOrder::new(true, true, source, false, false, ThreeWaySync::None).is_none());
}

#[test]
fn four_way_wave_orders_a2_before_b_and_c_whatever_their_weights() {
    let (a2, b, c) = (PART_A2_PHASE.addr(), PART_B_PHASE.addr(), PART_C_PHASE.addr());
    let a1 = 12;
    let order = LightingOrder::new(true, true, a1, true, false, ThreeWaySync::Past46).unwrap();
    // Task ids 1..; LPT puts B (7.5 ms) ahead of A2 (6 ms).
    let tasks = [(1, 4_000, 0), (2, 7_500, 1), (3, 6_000, 2), (4, 5_000, 3), (5, 100, 4)];
    let phase_of = |task: usize| [a1, b, a2, c, 99][task - 1];
    let mut out = [0usize; 5];
    assert_eq!(lpt_schedule_wave(&tasks, LptMode::Dynamic, 4, &mut out), 4);
    assert_eq!(out, [2, 3, 4, 1, 5]);
    order.order_wave(&mut out, tasks.iter().map(|&(task, _, _)| (task, phase_of(task))));
    let at = |task: usize| out.iter().position(|&t| t == task).unwrap();
    assert!(at(3) < at(2), "A2 before B: {out:?}");
    assert!(at(3) < at(4), "A2 before C: {out:?}");
    // The worker pick never hands a credit to a consumer ahead of a ready A2.
    assert_eq!(order.producer_pick(Some(b), b, 0, Some(3)), 3);
    assert_eq!(order.producer_pick(Some(a2), b, 2, None), 0);
}

#[test]
fn fifo_reserve_keeps_one_fifo_worker_on_five_workers_and_lighting_waves() {
    assert_eq!(fifo_reserve(5, false, false), 1);
    assert_eq!(fifo_reserve(5, true, false), 1);
    assert_eq!(fifo_reserve(4, true, false), 1);
    assert_eq!(fifo_reserve(6, true, false), 1);
    assert_eq!(fifo_reserve(6, false, false), 2);
    assert_eq!(fifo_reserve(7, true, false), 2);
    assert_eq!(fifo_reserve(8, true, false), 2);
    assert_eq!(fifo_reserve(8, false, false), 2);
    assert_eq!(fifo_reserve(3, true, false), 2);
    // Legacy opt-out always keeps two.
    for workers in 1..=8 {
        for lighting in [false, true] {
            assert_eq!(fifo_reserve(workers, lighting, true), 2);
        }
    }
    assert!(!parse_fifo_reserve_legacy(None));
    assert!(!parse_fifo_reserve_legacy(Some("auto")));
    assert!(parse_fifo_reserve_legacy(Some("2")));
    assert!(parse_fifo_reserve_legacy(Some(" Legacy ")));
    assert!(parse_fifo_reserve_legacy(Some("off")));

    // 5 workers (async compute auto): room for all four lighting parts.
    assert_eq!(hoist_room(5, fifo_reserve(5, true, false), 0), 4);
    assert_eq!(hoist_room(5, 2, 0), 3);
    // A reserve of 0 still keeps one FIFO worker.
    assert_eq!(hoist_room(5, 0, 0), 4);
    assert_eq!(hoist_room(1, 1, 0), 0);
}

#[test]
fn every_reserve_keeps_at_least_one_fifo_worker_and_never_starves_fifo() {
    let modes = [LptMode::TopN(4), LptMode::TopN(32), LptMode::Dynamic, LptMode::All];
    for workers in 1..=8u32 {
        for lighting in [false, true] {
            let reserve = fifo_reserve(workers, lighting, false);
            assert!(reserve >= 1);
            for mode in modes {
                for cap_hoist in [4, 6, 128] {
                    for carried_active in [0, 2] {
                        let mut c = Credits::new();
                        c.active.store(carried_active, Ordering::Release);
                        let hoisted = c.start_wave_reserving(mode, cap_hoist, workers, reserve, true) as u32;
                        let fifo_floor = workers.saturating_sub(reserve);
                        assert!(carried_active + hoisted <= fifo_floor.max(carried_active), "{mode:?} w={workers}");
                        let mut fifo_pops = 0;
                        for _ in 0..3 * workers {
                            if c.pop(60) == PopCredit::Fifo {
                                fifo_pops += 1;
                            }
                            assert!(
                                c.active() <= fifo_floor.max(carried_active),
                                "{mode:?} cap={cap_hoist} w={workers} lighting={lighting}"
                            );
                        }
                        // Some pops of the wave always drain strict FIFO.
                        assert!(fifo_pops >= 1, "{mode:?} cap={cap_hoist} w={workers} lighting={lighting}");
                    }
                }
            }
        }
    }
}

/// Runs `ring` on `workers` workers in time steps of 100 us: an idle
/// worker pops the next task; a consumer (`waits_on`) that started before
/// its producer has run `signal_us` stays parked. Returns each task's
/// start time and the total time parked, or `None` if nothing can make
/// progress (deadlock).
fn simulate_wave(
    ring: &[usize],
    workers: usize,
    dur_us: impl Fn(usize) -> u32,
    waits_on: impl Fn(usize) -> Option<usize>,
    signal_us: u32,
) -> Option<(Vec<(usize, u32)>, u32)> {
    const STEP: u32 = 100;
    let mut next = 0;
    let mut running: Vec<Option<(usize, u32)>> = vec![None; workers]; // (task, work left)
    let mut started: Vec<(usize, u32)> = Vec::new();
    let mut done_us = std::collections::HashMap::new();
    let mut parked_us = 0;
    let mut now = 0u32;
    while next < ring.len() || running.iter().any(Option::is_some) {
        for slot in running.iter_mut() {
            if slot.is_none() && next < ring.len() {
                *slot = Some((ring[next], dur_us(ring[next])));
                started.push((ring[next], now));
                next += 1;
            }
        }
        let start_of = |task: usize, started: &[(usize, u32)]| started.iter().find(|s| s.0 == task).map(|s| s.1);
        let mut progressed = false;
        for slot in running.iter_mut() {
            let Some((task, left)) = *slot else { continue };
            let released = waits_on(task).is_none_or(|producer| {
                done_us.contains_key(&producer)
                    || start_of(producer, &started).is_some_and(|s| now >= s + signal_us)
            });
            if !released {
                parked_us += STEP;
                // Parked, but its producer may still be running or queued.
                let producer = waits_on(task).unwrap();
                if start_of(producer, &started).is_some() || next < ring.len() {
                    progressed = true;
                }
                continue;
            }
            progressed = true;
            if left <= STEP {
                *slot = None;
                done_us.insert(task, now + left);
            } else {
                *slot = Some((task, left - STEP));
            }
        }
        if !progressed {
            return None;
        }
        now += STEP;
        if now > 1_000_000 {
            return None;
        }
    }
    Some((started, parked_us))
}

#[test]
fn lighting_wave_starts_a1_first_inside_the_hoist_budget() {
    let source = 12;
    let (a2, b, c) = (PART_A2_PHASE.addr(), PART_B_PHASE.addr(), PART_C_PHASE.addr());
    let order = LightingOrder::new(true, true, source, false, true, ThreeWaySync::Past46).unwrap();
    assert_eq!(order.a1, Some(source));
    // A2 can finish first. Dynamic picks still owe C the queued A1.
    let late = LightingOrder::new(true, true, source, true, true, ThreeWaySync::Past46).unwrap();
    assert_eq!(late.pending(true, true).unwrap().a1, Some(source));
    // Six workers leave four hoists (two always drain FIFO).
    let mut credits = Credits::new();
    let limit = credits.start_wave(LptMode::Dynamic, 6, 6, true);
    assert_eq!(limit, 4);
    // (task, phase, weight) in FIFO order: four tasks outweigh A1.
    let fifo = [
        (1, 0xF0, 400),
        (2, 0xF1, 300),
        (3, source, 5_000),
        (4, a2, 6_000),
        (5, b, 7_500),
        (6, c, 5_500),
        (7, 76, 9_500),
        (8, 25, 9_200),
        (9, 78, 7_900),
    ];
    let wave = |order: Option<&LightingOrder>, limit| {
        let mut tasks = fifo.map(|(task, _, weight)| (task, weight, task as u8));
        let phases = fifo.map(|(_, phase, _)| phase);
        let mut out = [0; 9];
        let hoisted = lpt_order_wave(&mut tasks, &phases, order, LptMode::Dynamic, limit, &mut out);
        (hoisted, out)
    };
    // A1 is one of the four, not a fifth ahead of them: B, the lightest
    // of the four winners, stays in FIFO order behind A2.
    let (hoisted, out) = wave(Some(&order), limit);
    assert_eq!(hoisted, 4);
    assert_eq!(out, [3, 7, 8, 9, 1, 2, 4, 5, 6]);
    // The four credited pops take the hoists, and the two FIFO workers
    // the head of the untouched FIFO order.
    for _ in 0..hoisted {
        assert_eq!(credits.pop(9), PopCredit::InheritInitial);
    }
    assert_eq!([credits.pop(5), credits.pop(4)], [PopCredit::Fifo; 2]);
    assert_eq!(out[hoisted..hoisted + 2], [1, 2]);
    // Without an A1 to wait for, the four heaviest are the hoists.
    let plain = LightingOrder::new(true, true, source, false, false, ThreeWaySync::Past46).unwrap();
    assert_eq!(wave(Some(&plain), limit), (4, [7, 8, 9, 5, 1, 2, 3, 4, 6]));
    assert_eq!(wave(None, limit), (4, [7, 8, 9, 5, 1, 2, 3, 4, 6]));

    // Whatever the budget: never more hoists than it, A1 first whenever
    // there is one to give, and every task behind the hoists in FIFO order.
    for limit in 0..=7 {
        let (hoisted, out) = wave(Some(&order), limit);
        assert!(hoisted <= limit, "limit={limit}");
        assert_eq!(hoisted, limit.min(7), "limit={limit}");
        if limit > 0 {
            assert_eq!(out[0], 3, "limit={limit}");
        }
        assert!(out[hoisted..].is_sorted(), "limit={limit} out={out:?}");
        let mut all = out;
        all.sort_unstable();
        assert_eq!(all, [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    }
    // No hoist to give: FIFO, where injection has A1 ahead of C.
    assert_eq!(wave(Some(&order), 0), (0, [1, 2, 3, 4, 5, 6, 7, 8, 9]));

    // An A1 that is not ready in this wave takes no hoist.
    let mut tasks = fifo.map(|(task, phase, weight)| (task, if phase == source { 0 } else { weight }, task as u8));
    let phases = fifo.map(|(_, phase, _)| phase);
    let mut out = [0; 9];
    assert_eq!(lpt_order_wave(&mut tasks, &phases, Some(&order), LptMode::Dynamic, 4, &mut out), 4);
    assert_eq!(out, [7, 8, 9, 5, 1, 2, 3, 4, 6]);
    // Nor does one below four-way or without the switch exist.
    assert_eq!(LightingOrder::new(true, false, source, false, true, ThreeWaySync::Past46).unwrap().a1, None);
    assert_eq!(plain.a1, None);
}

#[test]
fn producer_taking_a_consumers_hoist_leaves_the_rest_in_fifo_order() {
    let source = 12;
    let (a2, b, c) = (PART_A2_PHASE.addr(), PART_B_PHASE.addr(), PART_C_PHASE.addr());
    // FIFO: A1, A2, B, C, X, Y.
    let phases = [source, a2, b, c, 76, 25];
    let wave = |order: &LightingOrder, weights: [u32; 6], limit| {
        let mut tasks: [(usize, u32, u8); 6] = std::array::from_fn(|j| (j + 1, weights[j], j as u8));
        let mut out = [0; 6];
        let hoisted = lpt_order_wave(&mut tasks, &phases, Some(order), LptMode::Dynamic, limit, &mut out);
        (hoisted, out)
    };
    let order = LightingOrder::new(true, true, source, false, true, ThreeWaySync::Past46).unwrap();
    // Six workers, four credits: A1, X, Y and C win. A2 takes C's hoist,
    // and C goes back behind B instead of into A2's place ahead of it.
    let (hoisted, out) = wave(&order, [5_000, 6_000, 7_500, 8_000, 9_500, 9_200], 4);
    assert_eq!(hoisted, 4);
    assert_eq!(out, [1, 5, 6, 2, 3, 4]);
    // Three-way: the source is the producer and takes C's hoist the same way.
    let three_way = LightingOrder::new(true, false, source, false, false, ThreeWaySync::Past46).unwrap();
    assert_eq!(wave(&three_way, [5_000, 6_000, 7_500, 8_000, 400, 300], 1), (1, [1, 2, 3, 4, 5, 6]));

    // Every order of these weights, every budget, with and without A2
    // before B: no more hoists than the budget, A1 first when it has
    // one, the producer ahead of its consumers, strict FIFO behind.
    let weights = [5_000, 6_000, 7_500, 8_000, 9_500, 9_200];
    for a2_first in [false, true] {
        let order = LightingOrder::new(true, true, source, a2_first, true, ThreeWaySync::Past46).unwrap();
        for n in 0..720usize {
            // The `n`th permutation, by its factorial digits.
            let mut left = weights.to_vec();
            let mut code = n;
            let permuted: [u32; 6] = std::array::from_fn(|j| {
                let radix = 6 - j;
                let pick = code % radix;
                code /= radix;
                left.remove(pick)
            });
            for limit in 0..=6 {
                let (hoisted, out) = wave(&order, permuted, limit);
                let at = |task| out.iter().position(|&t| t == task).unwrap();
                let case = format!("a2_first={a2_first} weights={permuted:?} limit={limit} out={out:?}");
                assert_eq!(hoisted, limit, "{case}");
                assert_eq!(at(1), 0, "{case}");
                assert!(at(2) < at(4), "{case}");
                assert!(!a2_first || at(2) < at(3), "{case}");
                assert!(out[hoisted..].is_sorted(), "{case}");
                let mut all = out;
                all.sort_unstable();
                assert_eq!(all, [1, 2, 3, 4, 5, 6], "{case}");
            }
        }
    }
}

#[test]
fn lighting_worker_never_starts_c_ahead_of_a_queued_a1() {
    let source = 12;
    let c = PART_C_PHASE.addr();
    let order = LightingOrder::new(true, true, source, false, true, ThreeWaySync::Past46).unwrap();
    // C is the weight pick or the head, A2 has gone, A1 is queued at 3.
    assert_eq!(order.worker_pick(Some(99), c, 1, None, Some(3)), 3);
    assert_eq!(order.worker_pick(Some(c), 0, 0, None, Some(3)), 3);
    // A1 at the head stays the pop even when C outweighs it.
    assert_eq!(order.worker_pick(Some(source), c, 2, None, None), 0);
    // A queued producer still goes first, and other picks are left alone.
    assert_eq!(order.worker_pick(Some(99), c, 1, Some(2), Some(3)), 2);
    assert_eq!(order.worker_pick(Some(99), 77, 1, None, Some(3)), 1);
    assert_eq!(order.worker_pick(Some(99), 0, 0, None, Some(3)), 0);
}

#[test]
fn five_worker_lighting_wave_launches_all_four_parts_without_parking_or_deadlock() {
    let (a2, b, c) = (PART_A2_PHASE.addr(), PART_B_PHASE.addr(), PART_C_PHASE.addr());
    let a1 = 12;
    // ids: 1 = A1, 2 = A2, 3 = B, 4 = C, 5 = P11, 6.. = light FIFO filler.
    let mut tasks = vec![(5usize, 3_500u32, 0u8)];
    for id in 6..=14usize {
        tasks.push((id, 300, tasks.len() as u8));
    }
    tasks.push((1, 5_000, tasks.len() as u8));
    tasks.push((3, 7_500, tasks.len() as u8));
    tasks.push((2, 6_000, tasks.len() as u8));
    tasks.push((4, 4_000, tasks.len() as u8));
    let phase_of = |task: usize| match task {
        1 => a1,
        2 => a2,
        3 => b,
        4 => c,
        _ => 1000 + task,
    };
    let dur = |task: usize| tasks.iter().find(|t| t.0 == task).unwrap().1;
    let waits_on = |task: usize| (task == 3 || task == 4).then_some(2);
    let order = LightingOrder::new(true, true, a1, parse_default_on(None), true, ThreeWaySync::Past46).unwrap();

    let schedule = |reserve: u32| {
        let room = hoist_room(5, reserve, 0);
        let mut out = vec![0usize; tasks.len()];
        let phases: Vec<_> = tasks.iter().map(|t| phase_of(t.0)).collect();
        let limit = initial_hoist_limit(LptMode::Dynamic, 128, room);
        let hoisted = lpt_order_wave(&mut tasks.clone(), &phases, Some(&order), LptMode::Dynamic, limit, &mut out);
        (out, hoisted)
    };

    // Cold-start weights, one FIFO worker, A1 first.
    let (ring, hoisted) = schedule(fifo_reserve(5, true, false));
    assert_eq!(hoisted, 4);
    assert_eq!(&ring[..4], &[1, 2, 3, 4], "A1 first, then A2 ahead of B and C");
    let (started, parked) = simulate_wave(&ring, 5, dur, waits_on, 1_000).expect("no deadlock");
    assert_eq!(started.len(), tasks.len());
    for part in [1, 2, 3, 4] {
        assert_eq!(started.iter().find(|s| s.0 == part).unwrap().1, 0, "part {part} launched at once");
    }
    // B and C only wait out A2's head start to Marker 0x46, never a whole part.
    assert!(parked <= 2 * 1_000, "parked {parked} us");

    // Legacy two-worker reserve: C is stranded behind FIFO.
    let (legacy_ring, legacy_hoisted) = schedule(2);
    assert_eq!(legacy_hoisted, 3);
    let (legacy_started, _) = simulate_wave(&legacy_ring, 5, dur, waits_on, 1_000).expect("no deadlock");
    assert!(legacy_started.iter().find(|s| s.0 == 4).unwrap().1 > 0);

    // Even with B popped ahead of A2 (A2-first opted out) the wave drains.
    let mut b_first = ring.clone();
    b_first.swap(1, 2);
    assert!(simulate_wave(&b_first, 5, dur, waits_on, 1_000).is_some());
    // With a single worker the producer-first order still drains.
    assert!(simulate_wave(&ring, 1, dur, waits_on, 1_000).is_some());
}

#[test]
fn weight_revision_bumps_only_on_meaningful_or_threshold_crossing_shifts() {
    assert!(!weight_shift_matters(5_000, 5_000));
    assert!(!weight_shift_matters(5_000, 5_099));
    assert!(!weight_shift_matters(5_000, 4_901));
    assert!(weight_shift_matters(5_000, 5_100));
    assert!(weight_shift_matters(5_000, 4_900));
    assert!(!weight_shift_matters(0, 50));
    assert!(weight_shift_matters(0, 5_000));
    // Small moves across a hoist threshold still invalidate cached bounds.
    assert!(weight_shift_matters(LPT_HEAVY_US - 10, LPT_HEAVY_US + 10));
    assert!(weight_shift_matters(LPT_HEAVY_US, LPT_HEAVY_US - 1));
    assert!(weight_shift_matters(DYN_HEAVY_US - 1, DYN_HEAVY_US));
    assert!(weight_shift_matters(DYN_HEAVY_US + 30, DYN_HEAVY_US - 30));
    // A steady 6 ms phase converges and then stops bumping.
    let mut ema = 0;
    let mut bumps = 0;
    for _ in 0..200 {
        let next = ema_blend(ema, 6_000);
        if next != ema && weight_shift_matters(ema, next) {
            bumps += 1;
        }
        ema = next;
    }
    assert_eq!(ema, 6_000);
    assert!(bumps <= 1, "bumps={bumps}");
    let mut ema = 4_000;
    let mut bumps = 0;
    for _ in 0..200 {
        let next = ema_blend(ema, 6_000);
        if next != ema && weight_shift_matters(ema, next) {
            bumps += 1;
        }
        ema = next;
    }
    assert!(ema >= 6_000 - 8 && ema <= 6_000, "ema={ema}");
    assert!(bumps < 20, "bumps={bumps}");
}

#[test]
fn default_boost_scope_raises_only_a2_or_producer_and_rt_phase_78() {
    assert_eq!(parse_boost_scope(None), BoostScope::Producers);
    assert_eq!(parse_boost_scope(Some("above")), BoostScope::Producers);
    assert_eq!(parse_boost_scope(Some("highest")), BoostScope::Producers);
    assert_eq!(parse_boost_scope(Some(" ALL ")), BoostScope::All);
    assert_eq!(parse_boost_priority(Some("all")), Some(THREAD_PRIORITY_ABOVE_NORMAL));

    let light = |light: u8| ExecKind { light, p11: 0, rt_bvh: false };
    let rt = ExecKind { light: 0, p11: 0, rt_bvh: true };
    let p = BoostScope::Producers;
    // Four-way: A2 boosts, A1 and B stay NORMAL, C never boosts.
    assert!(boost_wanted(light(5), 4, true, false, p));
    assert!(!boost_wanted(light(1), 4, true, false, p));
    assert!(!boost_wanted(light(2), 4, true, false, p));
    assert!(!boost_wanted(light(3), 4, true, false, p));
    // Without A2, Part A is the PAST_46 producer; unsplit lighting is the whole path.
    assert!(boost_wanted(light(1), 3, true, false, p));
    assert!(boost_wanted(light(1), 2, true, false, p));
    assert!(!boost_wanted(light(2), 3, true, false, p));
    assert!(boost_wanted(light(4), 0, true, false, p));
    assert!(boost_wanted(rt, 0, false, true, p));
    assert!(!boost_wanted(rt, 0, false, false, p));
    assert!(!boost_wanted(light(5), 4, false, false, p));
    assert!(!boost_wanted(ExecKind::default(), 0, false, false, p));
    // A four-way frame boosts at most two subrender threads by default.
    let four_way = [light(1), light(5), light(2), light(3), rt];
    let boosted = |scope| four_way.iter().filter(|&&k| boost_wanted(k, 4, k.light != 0, k.rt_bvh, scope)).count();
    assert_eq!(boosted(p), 2);
    // `all` restores the legacy scope: every part but C.
    assert_eq!(boosted(BoostScope::All), 4);
    assert!(boost_wanted(light(2), 4, true, false, BoostScope::All));
    assert!(!boost_wanted(light(3), 4, true, false, BoostScope::All));
}

#[test]
fn track_cache_two_way_set_keeps_aliasing_records_and_evicts_lru() {
    let set: TrackSet = [const { Cell::new((0, None)) }; TRACK_CACHE_WAYS];
    let cells: Vec<&'static TrackCells> =
        (0..3).map(|_| &*Box::leak(Box::new([const { AtomicU64::new(0) }; 6]))).collect();
    let misses = Cell::new(0);
    let look = |entry: usize| {
        track_cache_lookup(&set, entry, || {
            misses.set(misses.get() + 1);
            cells[entry - 1]
        })
    };
    // Two records alternating on one set both stay cached.
    for _ in 0..50 {
        assert!(std::ptr::eq(look(1), cells[0]));
        assert!(std::ptr::eq(look(2), cells[1]));
    }
    assert_eq!(misses.get(), 2);
    // A third evicts the least recently used (1); 2 stays.
    assert!(std::ptr::eq(look(3), cells[2]));
    assert_eq!(misses.get(), 3);
    assert!(std::ptr::eq(look(2), cells[1]));
    assert_eq!(misses.get(), 3);
    assert!(std::ptr::eq(look(1), cells[0]));
    assert_eq!(misses.get(), 4);
    // Hit in way 1 is promoted: 2 was LRU after 1's insert, 3 got evicted.
    assert!(std::ptr::eq(look(2), cells[1]));
    assert!(std::ptr::eq(look(1), cells[0]));
    assert_eq!(misses.get(), 4);
    // An empty slot never matches entry 0.
    let empty: TrackSet = [const { Cell::new((0, None)) }; TRACK_CACHE_WAYS];
    let hit = Cell::new(false);
    let got = track_cache_lookup(&empty, 0, || {
        hit.set(true);
        cells[0]
    });
    assert!(hit.get() && std::ptr::eq(got, cells[0]));
}

#[test]
fn track_cell_aliasing_records_in_one_set_return_stable_cells() {
    assert_eq!(TRACK_CACHE_SETS * TRACK_CACHE_WAYS, TRACK_CACHE_LEN);
    let base_addr = 0x3000_0000usize;
    let target = cache_slot((base_addr >> 4) as u64, TRACK_CACHE_SETS);
    let aliases: Vec<usize> = (0..1_000_000usize)
        .map(|i| base_addr + i * 0x10)
        .filter(|&e| cache_slot((e >> 4) as u64, TRACK_CACHE_SETS) == target)
        .take(3)
        .collect();
    assert_eq!(aliases.len(), 3);
    let first: Vec<*const AtomicU64> = aliases.iter().map(|&e| track_cell(e, BUILT, 0)).collect();
    for _ in 0..4 {
        for (n, &e) in aliases.iter().enumerate() {
            assert_eq!(track_cell(e, BUILT, 0), first[n]);
            assert_eq!(track_cell(e, BUILT + 2, 1), first[n].wrapping_add(5));
        }
    }
}

#[test]
fn lighting_49_target_accepts_original_and_tls_relocated_load_and_fails_closed_otherwise() {
    // The old 8-byte check began with the same strict 6-byte `mov eax, [rip + ..]`.
    assert_eq!(LIGHT_49_TARGET_CHECK.prefix, &[0x8B, 0x05, 0xEA, 0x2E, 0x85, 0x05]);
    let check = TlsLoadCheck { name: "light_49", rva: 0x10, prefix: LIGHT_49_TARGET_CHECK.prefix };
    let original = TLS_RCX_LOAD;
    let mut image = vec![0xCCu8; 0x80];
    image[0x10..0x16].copy_from_slice(check.prefix);
    image[0x16..0x1F].copy_from_slice(&original);
    // Valid `larp_loader::tls::thunks` entry for `rcx` (index = 2 -> disp = 16) at offset 0x40.
    let mut rcx_thunk = [0u8; TLS_RCX_THUNK_LEN];
    rcx_thunk[..TLS_LOAD_LEN].copy_from_slice(&TLS_RCX_LOAD);
    rcx_thunk[TLS_LOAD_LEN..TLS_LOAD_LEN + 3].copy_from_slice(&TLS_RCX_THUNK_LEA);
    rcx_thunk[12..16].copy_from_slice(&16u32.to_le_bytes());
    rcx_thunk[16] = 0xC3;
    image[0x40..0x40 + TLS_RCX_THUNK_LEN].copy_from_slice(&rcx_thunk);
    let at = |image: &Vec<u8>| image.as_ptr() as usize;

    // Unrelocated (TLS index 0): the retail `mov rcx, gs:[0x58]`.
    // SAFETY: `image` covers offsets 0..0x80 in every call below.
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_ok());

    // Relocated exactly as `larp_loader::tls::patch` rewrites it: `call thunks[rcx]; nop4`.
    let rel = ((0x40isize - (0x16isize + 5)) as i32).to_le_bytes();
    image[0x16] = 0xE8;
    image[0x17..0x1B].copy_from_slice(&rel);
    image[0x1B..0x1F].copy_from_slice(&TLS_LOAD_RELOCATED_TAIL);
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_ok());

    // Zero displacement must fail closed even with a valid tail.
    image[0x17..0x1B].copy_from_slice(&0i32.to_le_bytes());
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_err());

    // Relocated call targeting a wrong-register or zero-disp thunk must fail closed.
    image[0x17..0x1B].copy_from_slice(&rel);
    image[0x40 + 3] = 0x04; // `mov rax, gs:[0x58]` instead of `rcx`
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_err());
    image[0x40 + 3] = 0x0C;
    image[0x40 + 12..0x40 + 16].copy_from_slice(&0u32.to_le_bytes());
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_err());
    image[0x40 + 12..0x40 + 16].copy_from_slice(&16u32.to_le_bytes());
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_ok());

    // Corrupted relocation tail.
    image[0x1E] = 0x01;
    let err = unsafe { verify_tls_load_check(at(&image), &check) }.unwrap_err();
    assert!(err.contains("light_49") && err.contains("0x10"), "unexpected error: {err}");
    image[0x16..0x1F].copy_from_slice(&original);
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_ok());

    // Corrupted strict prefix.
    image[0x12] ^= 0x01;
    assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_err());
    image[0x12] ^= 0x01;

    // Wrong register (`mov rax, gs:[0x58]`) and other corrupt forms must fail closed.
    for bad in [
        [0x90; 9],
        [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00, 0x00],
        [0x65, 0x48, 0x8B, 0x0C, 0x25, 0x59, 0x00, 0x00, 0x00],
        [0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0x00, 0x00, 0x00],
        [0x65, 0x4C, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00],
        [0xE9, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
        [0xE8, 0x00, 0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90],
    ] {
        image[0x16..0x1F].copy_from_slice(&bad);
        assert!(unsafe { verify_tls_load_check(at(&image), &check) }.is_err(), "{bad:02x?}");
    }
    assert!(!is_tls_rcx_load_at(at(&image) + 0x16, &original[..8]));
}

#[test]
fn dependency_hoist_off_also_disables_hoisting_in_dynamic_pop() {
    let (allow_off, _, name) = parse_hoist_dep_mode(Some("off"));
    assert_eq!((allow_off, name), (false, "off"));
    let (allow_default, _, _) = parse_hoist_dep_mode(None);
    assert!(allow_default);

    let sem = AtomicI32::new(-1);
    let phase_with = |dep_sem: usize| RagePhase { dep_sem, fn_ptr: 0, this_ptr: 0, arg_u32: 0, phase_id: 78, _pad: [0; 4] };
    let dep = phase_with(std::ptr::from_ref(&sem) as usize);
    let free = phase_with(0);
    let dep_at = std::ptr::from_ref(&dep) as usize;
    let free_at = std::ptr::from_ref(&free) as usize;

    // SAFETY: both phases are live `RagePhase`s; `dep_sem` is 0 or `sem`.
    unsafe {
        // Ready dependent phase: runs normally, never hoisted with `off`.
        let (ready, hoistable, _) = lpt_eval_phase(dep_at, 0, false, false, allow_off);
        assert!(ready && !hoistable);
        let (ready, hoistable, _) = lpt_eval_phase(dep_at, 0, false, true, allow_off);
        assert!(ready && !hoistable);
        // Default cap mode may hoist it.
        let (ready, hoistable, _) = lpt_eval_phase(dep_at, 0, false, false, allow_default);
        assert!(ready && hoistable);
        // No dependency: hoistable either way.
        assert!(lpt_eval_phase(free_at, 0, false, false, allow_off).1);
        // Unready: neither.
        sem.store(0, Ordering::Release);
        let (ready, hoistable, _) = lpt_eval_phase(dep_at, 0, false, true, allow_default);
        assert!(!ready && !hoistable);
    }
    assert!(!dep_hoistable(true, true, false));
    assert!(dep_hoistable(true, true, true));
    assert!(dep_hoistable(true, false, false));
    assert!(!dep_hoistable(false, false, true));
}

#[test]
fn critical_path_boost_defaults_to_above_normal_and_never_lowers_or_restores_unknown() {
    assert_eq!(parse_boost_priority(None), Some(THREAD_PRIORITY_ABOVE_NORMAL));
    assert_eq!(parse_boost_priority(Some("garbage")), Some(THREAD_PRIORITY_ABOVE_NORMAL));
    assert_eq!(parse_boost_priority(Some("0")), None);
    assert_eq!(parse_boost_priority(Some(" off ")), None);
    assert_eq!(parse_boost_priority(Some(" Above ")), Some(THREAD_PRIORITY_ABOVE_NORMAL));
    assert_eq!(parse_boost_priority(Some("highest")), Some(THREAD_PRIORITY_HIGHEST));
    assert_eq!(parse_boost_priority(Some("2")), Some(THREAD_PRIORITY_HIGHEST));
    assert_eq!(parse_boost_priority(Some("critical")), Some(THREAD_PRIORITY_TIME_CRITICAL));
    assert!(THREAD_PRIORITY_ABOVE_NORMAL < THREAD_PRIORITY_HIGHEST);
    assert!(THREAD_PRIORITY_HIGHEST < THREAD_PRIORITY_TIME_CRITICAL);

    assert_eq!(boost_from(0, THREAD_PRIORITY_ABOVE_NORMAL), Some(0));
    assert_eq!(boost_from(-2, THREAD_PRIORITY_ABOVE_NORMAL), Some(-2));
    assert_eq!(boost_from(THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_ABOVE_NORMAL), None);
    assert_eq!(boost_from(THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_ABOVE_NORMAL), None);
    assert_eq!(boost_from(THREAD_PRIORITY_TIME_CRITICAL, THREAD_PRIORITY_HIGHEST), None);
    assert_eq!(boost_from(THREAD_PRIORITY_ERROR_RETURN, THREAD_PRIORITY_ABOVE_NORMAL), None);

    // A real boost on this thread restores exactly the old priority.
    {
        // SAFETY: pseudo-handle of the calling thread.
        let before = unsafe { GetThreadPriority(GetCurrentThread()) };
        let old = boost_current_thread_priority();
        restore_current_thread_priority(old);
        // SAFETY: as above.
        assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, before);
    }
}

#[test]
fn split_set_reuse_is_skipped_while_any_part_is_in_flight() {
    let in_flight = AtomicU32::new(0);
    assert!(claim_split_set(&in_flight, LIGHT_PART_A | LIGHT_PART_B | LIGHT_PART_C));
    assert!(!claim_split_set(&in_flight, LIGHT_PART_A | LIGHT_PART_B));
    release_split_part(&in_flight, LIGHT_PART_A);
    release_split_part(&in_flight, LIGHT_PART_A);
    release_split_part(&in_flight, LIGHT_PART_B);
    assert!(!claim_split_set(&in_flight, LIGHT_PART_A | LIGHT_PART_B), "Part C still running");
    assert_eq!(in_flight.load(Ordering::Relaxed), LIGHT_PART_C);
    release_split_part(&in_flight, LIGHT_PART_C);
    assert!(claim_split_set(&in_flight, LIGHT_PART_A | LIGHT_PART_B));
}

/// A fake `run_phases` list: the 128-entry ring at `+0x50`, its indices
/// at `+0x450..`, and the per-phase parallel flags at `[+0x530]`.
struct FakeList {
    words: Vec<u64>,
    flags: Vec<u32>,
}

impl FakeList {
    fn new(ring: &[usize]) -> Self {
        let mut list = Self { words: vec![0; 0x540 / 8], flags: vec![1; 128] };
        for (j, &phase) in ring.iter().enumerate() {
            list.words[0x50 / 8 + 1 + j] = phase as u64;
        }
        list.set_u32(0x450, ring.len() as u32);
        list.set_u32(0x454, 0);
        list.set_u32(0x458, ring.len() as u32);
        list.words[0x530 / 8] = list.flags.as_ptr() as u64;
        list
    }

    fn set_u32(&mut self, at: usize, v: u32) {
        let w = &mut self.words[at / 8];
        let shift = (at % 8) * 8;
        *w = *w & !(0xFFFF_FFFFu64 << shift) | u64::from(v) << shift;
    }

    fn addr(&self) -> usize {
        self.words.as_ptr() as usize
    }

    fn count(&self) -> usize {
        (self.words[0x458 / 8] & 0xFFFF_FFFF) as usize
    }

    fn ring(&self) -> Vec<usize> {
        (0..self.count()).map(|j| self.words[0x50 / 8 + 1 + j] as usize).collect()
    }
}

fn fake_phase(dep_sem: usize, fn_ptr: usize, phase_id: u32) -> Box<RagePhase> {
    Box::new(RagePhase { dep_sem, fn_ptr, this_ptr: 0x7700, arg_u32: 3, phase_id, _pad: [0; 4] })
}

// Both tests reset the process-wide lighting epoch.
static LIGHT_TEST: Mutex<()> = Mutex::new(());

#[test]
fn lighting_split_tracks_exact_source_instance_and_waits_for_drain() {
    let _guard = LIGHT_TEST.lock().unwrap();
    let base = 0x10_0000_0000usize;
    let light_fn = base + 0x015B_4AA0;
    let others: Vec<_> = (0..3).map(|n| fake_phase(0, base + 0x100 * n, 40 + n as u32)).collect();
    let first = fake_phase(0, light_fn, 1);
    let dup = fake_phase(0, light_fn, 1);
    let at = |p: &RagePhase| std::ptr::from_ref(p) as usize;
    let ring = [at(&others[0]), at(&first), at(&others[1]), at(&dup), at(&others[2])];

    let list = FakeList::new(&ring);
    assert_eq!(inject_lighting_split(list.addr(), base), (true, false, false));
    assert_eq!(list.ring(), [ring[0], ring[1], PART_B_PHASE.addr(), ring[2], ring[3], ring[4]]);
    assert_eq!(LIGHT_SRC_PHASE.load(Ordering::Acquire), at(&first));
    assert_eq!(LIGHT_IN_FLIGHT.load(Ordering::Acquire), LIGHT_PART_A | LIGHT_PART_B);
    assert_eq!(phase_seed_kind(at(&first)), PhaseSeedKind::LightA);
    assert_eq!(phase_seed_kind(at(&dup)), PhaseSeedKind::Normal);

    // The duplicate instance is not Part A: it runs unsplit.
    let kind = classify_exec_phase(at(&dup), 0x015B_4AA0, 1);
    assert_eq!(kind, ExecKind { light: 4, p11: 0, rt_bvh: false });
    assert_eq!(split_part_bits(kind), (0, 0));
    // The injected instance is Part A exactly once.
    let kind = classify_exec_phase(at(&first), 0x015B_4AA0, 1);
    assert_eq!(kind.light, 1);
    assert_eq!(split_part_bits(kind), (LIGHT_PART_A, 0));
    assert_eq!(classify_exec_phase(at(&first), 0x015B_4AA0, 1).light, 4);
    assert_eq!(classify_exec_phase(PART_B_PHASE.addr(), 0, 1).light, 2);

    // Part A finished, Part B still in flight: the next frame stays unsplit
    // and its ring is left alone.
    release_split_part(&LIGHT_IN_FLIGHT, LIGHT_PART_A);
    let next = FakeList::new(&ring);
    assert_eq!(inject_lighting_split(next.addr(), base), (false, false, false));
    assert_eq!(next.ring(), ring);
    assert_eq!(LIGHT_SRC_PHASE.load(Ordering::Acquire), 0);

    // Drained: the next frame splits again.
    release_split_part(&LIGHT_IN_FLIGHT, LIGHT_PART_B);
    assert_eq!(inject_lighting_split(next.addr(), base), (true, false, false));
    assert_eq!(LIGHT_SRC_PHASE.load(Ordering::Acquire), at(&first));
    assert!(take_split_source(&LIGHT_SRC_PHASE, at(&first)));
    LIGHT_IN_FLIGHT.store(0, Ordering::Release);
}

#[test]
fn lighting_c_observes_a1_and_its_own_markers_with_bounded_waits() {
    use std::sync::mpsc;
    use std::time::Duration;

    let _guard = LIGHT_TEST.lock().unwrap();
    let soon = Duration::from_millis(20);
    let late = Duration::from_secs(5);
    let waiter = |epoch, mode, timeout| {
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
            light_wait_part_c(mode, Some(timeout));
            tx.send(()).unwrap();
        });
        (worker, rx)
    };
    let reset = |pending| {
        let epoch = light_sync_reset(pending);
        TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
        epoch
    };

    // Neither A2 nor A1 reaching its redirect releases C before A1 exits.
    let epoch = reset(true);
    light_signal_past_46();
    light_claim_part_a1();
    let (worker, rx) = waiter(epoch, ThreeWaySync::Past46, soon);
    assert_eq!(rx.recv_timeout(soon * 2), Err(mpsc::RecvTimeoutError::Timeout));
    TLS_LIGHT_TIER.with(|c| c.set(4));
    TLS_LIGHT_ROLE.with(|c| c.set(1));
    assert_ne!(on_light_at_5120(), 0);
    assert_eq!(rx.recv_timeout(soon), Err(mpsc::RecvTimeoutError::Timeout));
    light_signal_part_a1_done();
    TLS_LIGHT_ROLE.with(|c| c.set(0));
    TLS_LIGHT_TIER.with(|c| c.set(0));
    rx.recv_timeout(late).unwrap();
    worker.join().unwrap();

    // A task returning early also signals A1, independently of A2 and B.
    let epoch = reset(true);
    light_signal_part_a1_done();
    let (worker, rx) = waiter(epoch, ThreeWaySync::Full, late);
    light_signal_part_a_done();
    assert_eq!(rx.recv_timeout(soon), Err(mpsc::RecvTimeoutError::Timeout));
    light_signal_part_b_done();
    rx.recv_timeout(late).unwrap();
    worker.join().unwrap();

    // A stale waiter must leave even when the next epoch also needs A1.
    let (worker, rx) = waiter(reset(true), ThreeWaySync::None, late);
    assert_eq!(rx.recv_timeout(soon), Err(mpsc::RecvTimeoutError::Timeout));
    let epoch = reset(true);
    rx.recv_timeout(late).unwrap();
    worker.join().unwrap();
    // An abandoned producer cannot strand C at shutdown.
    let (worker, rx) = waiter(epoch, ThreeWaySync::None, soon);
    rx.recv_timeout(late).unwrap();
    worker.join().unwrap();
    assert_eq!(LIGHT_MARKERS.load(Ordering::Acquire) & PART_A1_DONE, 0);
    reset(false);
    assert_ne!(LIGHT_MARKERS.load(Ordering::Acquire) & PART_A1_DONE, 0);
}

#[test]
fn lighting_releases_only_consumers_whose_complete_mask_is_ready() {
    let _guard = LIGHT_TEST.lock().unwrap();
    let epoch = light_sync_reset(true);
    TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
    let c = PART_A1_DONE | part_c_markers(ThreeWaySync::Past47);
    LIGHT_SYNC.lock().unwrap().waiting = [PAST_46, c];
    light_signal_past_46();
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [0, c]);
    light_signal_past_47();
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [0, c]);
    light_signal_part_a1_done();
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [0, 0]);
    // An early return supplies the skipped markers, but an old producer
    // cannot satisfy a new epoch's registration.
    let next = light_sync_reset(false);
    LIGHT_SYNC.lock().unwrap().waiting = [PAST_46, c];
    light_signal_part_a_done();
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [PAST_46, c]);
    TLS_LIGHT_EPOCH.with(|cell| cell.set(next));
    light_signal_part_a_done();
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [0, 0]);
}

#[test]
fn lighting_b_and_c_park_independently_until_their_markers() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let _guard = LIGHT_TEST.lock().unwrap();
    let epoch = light_sync_reset(true);
    TLS_LIGHT_EPOCH.with(|cell| cell.set(epoch));
    let (tx, rx) = mpsc::channel();
    let timeout = Duration::from_secs(5);
    let spawn = |role, need| {
        let tx = tx.clone();
        std::thread::spawn(move || {
            TLS_LIGHT_EPOCH.with(|cell| cell.set(epoch));
            light_wait(role, need, Some(timeout));
            tx.send(role).unwrap();
        })
    };
    let c_need = PART_A1_DONE | part_c_markers(ThreeWaySync::Past46);
    let b = spawn(WAITER_B, PAST_46);
    let c = spawn(WAITER_C, c_need);
    let start = Instant::now();
    while LIGHT_SYNC.lock().unwrap().waiting != [PAST_46, c_need] {
        assert!(start.elapsed() < timeout);
        std::thread::sleep(Duration::from_millis(1));
    }
    light_signal_past_46();
    assert_eq!(rx.recv_timeout(timeout).unwrap(), WAITER_B);
    assert_eq!(LIGHT_SYNC.lock().unwrap().waiting, [0, c_need]);
    light_signal_part_a1_done();
    assert_eq!(rx.recv_timeout(timeout).unwrap(), WAITER_C);
    b.join().unwrap();
    c.join().unwrap();
}

#[test]
fn only_part_b_waits_before_the_reflection_rays_and_only_for_its_producer() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    let _guard = LIGHT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let late = Duration::from_secs(5);
    let next_set = || {
        let epoch = light_sync_reset(false);
        TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
        epoch
    };
    let part = |role, epoch, sync| {
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            TLS_LIGHT_ROLE.with(|c| c.set(role));
            TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
            light_wait_at_62eb(sync);
            tx.send(()).unwrap();
        });
        (worker, rx)
    };

    // The producer's marker releases Part B, and so do the end of a
    // producer that never reached the marker, and the next split set.
    let releases: [fn(); 3] = [light_signal_past_46, light_signal_part_a_done, || {
        light_sync_reset(false);
    }];
    for release in releases {
        let (worker, rx) = part(2, next_set(), true);
        let start = Instant::now();
        while LIGHT_SYNC.lock().unwrap().waiting[WAITER_B] != PAST_46 {
            assert!(start.elapsed() < late, "Part B did not wait");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(rx.try_recv(), Err(mpsc::TryRecvError::Empty));
        release();
        rx.recv_timeout(late).unwrap();
        worker.join().unwrap();
    }

    // Marker still missing: an unsplit phase, A / A1, C and A2 go on, and
    // Part B does with the switch off. Marker passed: B does not wait.
    let epoch = next_set();
    let goes_on = |role, sync| {
        let (worker, rx) = part(role, epoch, sync);
        rx.recv_timeout(late).unwrap();
        worker.join().unwrap();
    };
    for (role, sync) in [(0, true), (1, true), (3, true), (4, true), (2, false)] {
        goes_on(role, sync);
    }
    assert_eq!(LIGHT_MARKERS.load(Ordering::Acquire) & PAST_46, 0);
    light_signal_past_46();
    goes_on(2, true);
}

#[test]
fn p11_split_tracks_exact_source_instance_and_waits_for_drain() {
    let base = 0x20_0000_0000usize;
    let p11_fn = base + 0x0125_8AD0;
    let others: Vec<_> = (0..3).map(|n| fake_phase(0, base + 0x100 * n, 50 + n as u32)).collect();
    let first = fake_phase(0, p11_fn, 0x0B);
    let dup = fake_phase(0, p11_fn, 0x0B);
    let at = |p: &RagePhase| std::ptr::from_ref(p) as usize;
    let ring = [at(&others[0]), at(&first), at(&others[1]), at(&dup), at(&others[2])];

    let list = FakeList::new(&ring);
    assert!(!inject_p11_split(list.addr(), base, false));
    assert_eq!(list.ring(), ring);
    assert!(inject_p11_split(list.addr(), base, true));
    assert_eq!(list.ring(), [ring[0], ring[1], P11_B_PHASE.addr(), ring[2], ring[3], ring[4]]);
    assert_eq!(P11_SRC_PHASE.load(Ordering::Acquire), at(&first));
    assert_eq!(P11_IN_FLIGHT.load(Ordering::Acquire), P11_PART_A | P11_PART_B);

    assert_eq!(classify_exec_phase(at(&dup), 0x0125_8AD0, 0x0B).p11, 3);
    assert_eq!(classify_exec_phase(at(&first), 0x0125_8AD0, 0x0B).p11, 1);
    assert_eq!(classify_exec_phase(at(&first), 0x0125_8AD0, 0x0B).p11, 3);
    assert_eq!(classify_exec_phase(P11_B_PHASE.addr(), 0, 0x0B).p11, 2);

    // P11 Part B still in flight: no reuse of `P11_B_PHASE` this frame.
    release_split_part(&P11_IN_FLIGHT, P11_PART_A);
    let next = FakeList::new(&ring);
    assert!(!inject_p11_split(next.addr(), base, true));
    assert_eq!(next.ring(), ring);

    release_split_part(&P11_IN_FLIGHT, P11_PART_B);
    assert!(inject_p11_split(next.addr(), base, true));
    assert!(take_split_source(&P11_SRC_PHASE, at(&first)));
    P11_IN_FLIGHT.store(0, Ordering::Release);
}

// Stands in for a title function whose `call larp_light_at_5120_target`
// was replaced by a `jmp` to the split stub (`SiteHook::Jump`): the stub
// must make the call itself, with the arguments and stack of the call
// site, and come back to the instruction after it with the result.
std::arch::global_asm!(
    "
        .globl larp_test_site_5120
    larp_test_site_5120:
        push rbx
        sub rsp, 0x20
        mov rbx, rsp
        jmp larp_light_at_5120
        .globl larp_test_resume_5120
    larp_test_resume_5120:
        cmp rbx, rsp
        jne 2f
        add rsp, 0x20
        pop rbx
        ret
    2:
        ud2
        "
);

unsafe extern "C" {
    fn larp_test_site_5120(a: u64, b: u64) -> u64;
    fn larp_test_resume_5120();
}

extern "C" fn fake_5120_callee(a: u64, b: u64) -> u64 {
    a.wrapping_mul(3) ^ b
}

#[test]
fn jumped_split_stub_makes_the_original_call_and_resumes_after_the_site() {
    LIGHT_5120_TARGET.store(fake_5120_callee as *const () as usize, Ordering::Release);
    LIGHT_5120_RESUME.store(larp_test_resume_5120 as *const () as usize, Ordering::Release);
    assert_eq!(TLS_LIGHT_TIER.with(Cell::get), 0);
    for (a, b) in [(1u64, 2u64), (0xDEAD_BEEF, 0x1234_5678_9ABC), (u64::MAX, 7)] {
        // SAFETY: the stub passes through (no split tier on this thread).
        assert_eq!(unsafe { larp_test_site_5120(a, b) }, a.wrapping_mul(3) ^ b);
    }
}

std::arch::global_asm!(
    "
        .globl larp_test_site_3f
    larp_test_site_3f:
        push rbx
        push rdi
        push rbp
        push r12
        sub rsp, 0x28
        mov rbp, rsp
        mov rbx, r8
        mov rdi, r9
        mov r12, r9
        jmp larp_light_at_3f
        .globl larp_test_resume_3f
    larp_test_resume_3f:
        cmp rbp, rsp
        jne 2f
        cmp rdi, r12
        jne 2f
        add rsp, 0x28
        pop r12
        pop rbp
        pop rdi
        pop rbx
        ret
    2:
        ud2
        "
);

unsafe extern "C" {
    fn larp_test_site_3f(a: u64, b: u64, fake_rbx: u64, fake_rdi: u64) -> u64;
    fn larp_test_resume_3f();
}

#[test]
fn light_3f_stub_passthrough_preserves_stack_and_rdi() {
    LIGHT_MARKER_TARGET.store(fake_5120_callee as *const () as usize, Ordering::Release);
    LIGHT_3F_RESUME.store(larp_test_resume_3f as *const () as usize, Ordering::Release);
    assert_eq!(TLS_LIGHT_ROLE.with(Cell::get), 0);
    for (a, b, rbx_v, rdi_v) in [
        (7u64, 11u64, 0x1000_0100, 0xCAFE_BABE_0000_0001),
        (0xDEAD_BEEF, 42, 0x2000_0000, 0x0),
    ] {
        // SAFETY: `TLS_LIGHT_ROLE == 0`, so `larp_light_at_3f` takes the passthrough path.
        assert_eq!(unsafe { larp_test_site_3f(a, b, rbx_v, rdi_v) }, a.wrapping_mul(3) ^ b);
    }
}

std::arch::global_asm!(
    "
        .globl larp_test_site_vp
    larp_test_site_vp:
        push rbx
        sub rsp, 0xa0
        mov rbx, rdx
        mov [rsp + 0x98], rcx
        call larp_light_vp
        mov rdx, [rsp + 0x98]
        mov [rbx], rdx
        add rsp, 0xa0
        pop rbx
        ret
        "
);

unsafe extern "C" {
    fn larp_test_site_vp(original: usize, saved: *mut usize) -> usize;
}

#[test]
fn lighting_viewport_stub_redirects_both_references_and_isolates_writes() {
    extern "system" fn fake_set_vp(vp: usize) -> usize {
        vp
    }
    LIGHT_SET_VP_TARGET.store(fake_set_vp as *const () as usize, Ordering::Release);
    let original = [0xABu8; LIGHT_VIEWPORT_SIZE];
    let source = original.as_ptr() as usize;
    let mut saved = 0;
    // SAFETY: the stub's caller has the checked stack layout and the
    // source covers a full viewport. Role zero must pass through.
    assert_eq!(unsafe { larp_test_site_vp(source, &mut saved) }, source);
    assert_eq!(saved, source);
    let mut copies = [0usize; 4];
    for role in 1..=4u8 {
        TLS_LIGHT_ROLE.with(|r| r.set(role));
        // SAFETY: this test alone invokes the stub with split roles.
        let vp = unsafe { larp_test_site_vp(source, &mut saved) };
        TLS_LIGHT_ROLE.with(|r| r.set(0));
        assert_eq!(vp, saved);
        assert_ne!(vp, source);
        assert_eq!(vp % 64, 0);
        copies[usize::from(role - 1)] = vp;
        // SAFETY: each role owns a full private viewport.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(vp as *const u8, LIGHT_VIEWPORT_SIZE), original);
            std::ptr::write_bytes(vp as *mut u8, role, LIGHT_VIEWPORT_SIZE);
        }
    }
    for (i, vp) in copies.into_iter().enumerate() {
        // SAFETY: static storage is retained after the stub returns.
        let copy = unsafe { std::slice::from_raw_parts(vp as *const u8, LIGHT_VIEWPORT_SIZE) };
        assert!(copy.iter().all(|&b| b == i as u8 + 1));
    }
    assert_eq!(original, [0xAB; LIGHT_VIEWPORT_SIZE]);
}

#[test]
fn p11_scene_tracking_uses_view_range_and_valid_texture_ids_only() {
    extern "system" fn record(ctx: usize, write: u8, tex: usize, range: *const u8, code: u16) {
        // SAFETY: the test context starts with four aligned scratch words.
        unsafe {
            let saved = ctx as *mut [usize; 4];
            *saved = [tex, write as usize, code as usize, range.cast::<u64>().read_unaligned() as usize];
        }
    }
    let mut context = vec![0usize; 0x12200 / 8];
    let ctx = context.as_mut_ptr() as usize;
    let mut texture = [0u16; 10];
    let tex = texture.as_mut_ptr() as usize;
    let mut view = [0usize, 0, 0x0605_0403_0201_FFFF];
    let vp = view.as_mut_ptr() as usize;
    // SAFETY: the fixtures cover every field in the verified request.
    unsafe {
        p11_track_scene_uav(ctx, 0, 7, record);
        p11_track_scene_uav(ctx, vp, 7, record);
        *((vp + 8) as *mut usize) = tex;
        for id in [0, 8, u16::MAX] {
            *((tex + 0x12) as *mut u16) = id;
            p11_track_scene_uav(ctx, vp, 7, record);
        }
        assert!(context.iter().all(|&word| word == 0));
        *((tex + 0x12) as *mut u16) = 7;
        p11_track_scene_uav(ctx, vp, 7, record);
        assert_eq!(context[..4], [tex, 1, 0x105, 0x0605_0403_0201]);
        assert_eq!(*((ctx + 0x121A4) as *const u8), 1);
    }
}

#[test]
fn p11_split_requires_explicit_opt_in() {
    assert!(!parse_p11_split(None));
    for value in ["", "0", "false", "off", "NO", "auto", "2"] {
        assert!(!parse_p11_split(Some(value)));
    }
    for value in ["1", "true", " ON ", "Yes"] {
        assert!(parse_p11_split(Some(value)));
    }
}

#[test]
fn mirror_snapshot_reaches_b_and_c_in_either_order_after_the_handoff() {
    let _guard = LIGHT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mode = ThreeWaySync::Past46;
    for (producer, order) in [(1, [2, 3]), (4, [3, 2])] {
        let epoch = light_sync_reset(true);
        TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
        let bytes = [producer; MIRROR_BYTES];
        record_mirror_weights(producer, 9, &bytes);
        assert!(!part_c_mirrors_ready(mode));
        light_signal_past_46();
        assert!(!part_c_mirrors_ready(mode));
        light_signal_part_a1_done();
        assert!(part_c_mirrors_ready(mode));
        for role in order {
            TLS_LIGHT_ROLE.with(|c| c.set(role));
            let weights = mirror_weights_for_worker().unwrap();
            assert_eq!((weights.epoch, weights.id, weights.bytes), (epoch, 9, bytes));
        }
        TLS_LIGHT_EPOCH.with(|c| c.set(epoch.wrapping_add(1)));
        assert!(!part_c_mirrors_ready(mode));
        assert!(mirror_weights_for_worker().is_none());
    }
    TLS_LIGHT_ROLE.with(|c| c.set(0));
}

#[test]
fn unsynchronized_part_c_is_never_injected() {
    for value in ["none", "0", "OFF"] {
        assert!(!allow_three_way(parse_three_way_sync(Some(value)), None));
    }
    for mode in [ThreeWaySync::Past46, ThreeWaySync::Past47, ThreeWaySync::Full] {
        assert!(allow_three_way(mode, None));
        assert!(!allow_three_way(mode, Some("0")));
        assert!(!allow_three_way(mode, Some(" off ")));
    }
}

#[test]
fn mirror_weights_survive_an_unsplit_frame_while_b_is_pending() {
    let _guard = LIGHT_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let in_flight = AtomicU32::new(0);
    let two = LIGHT_PART_A | LIGHT_PART_B;
    let three = two | LIGHT_PART_C;
    for (role, mask) in [(1, two), (1, three), (4, three | LIGHT_PART_A2)] {
        assert!(claim_split_set(&in_flight, mask));
        let epoch = light_sync_reset(false);
        TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
        TLS_LIGHT_ROLE.with(|c| c.set(role));
        record_mirror_weights(role, 9, &[role; MIRROR_BYTES]);
        light_signal_past_46();
        assert!(mirror_weights_for_worker().is_none(), "only B and C consume the weights");
        release_split_part(&in_flight, mask & !LIGHT_PART_B);

        // Delay B until the next frame has tried to split and uploaded
        // different weights on the unsplit path (role 0).
        assert!(!claim_split_set(&in_flight, mask));
        TLS_LIGHT_ROLE.with(|c| c.set(0));
        record_mirror_weights(0, 10, &[0xFF; MIRROR_BYTES]);
        let b = std::thread::spawn(move || {
            TLS_LIGHT_ROLE.with(|c| c.set(2));
            TLS_LIGHT_EPOCH.with(|c| c.set(epoch));
            mirror_weights_for_worker().unwrap()
        });
        let weights = b.join().unwrap();
        assert_eq!(weights.id, 9);
        assert_eq!(weights.bytes, [role; MIRROR_BYTES]);
        release_split_part(&in_flight, LIGHT_PART_B);
    }
}

#[test]
fn three_way_sync_defaults_to_past46_and_accepts_overrides() {
    assert_eq!(parse_three_way_sync(None), ThreeWaySync::Past46);
    assert_eq!(parse_three_way_sync(Some("")), ThreeWaySync::Past46);
    assert_eq!(parse_three_way_sync(Some("unknown")), ThreeWaySync::Past46);
    assert_eq!(parse_three_way_sync(Some("past46")), ThreeWaySync::Past46);
    assert_eq!(parse_three_way_sync(Some("46")), ThreeWaySync::Past46);
    assert_eq!(parse_three_way_sync(Some("past47")), ThreeWaySync::Past47);
    assert_eq!(parse_three_way_sync(Some("47")), ThreeWaySync::Past47);
    assert_eq!(parse_three_way_sync(Some("full")), ThreeWaySync::Full);
    assert_eq!(parse_three_way_sync(Some("all")), ThreeWaySync::Full);
    assert_eq!(parse_three_way_sync(Some("none")), ThreeWaySync::None);
    assert_eq!(parse_three_way_sync(Some("0")), ThreeWaySync::None);
    assert_eq!(parse_three_way_sync(Some("off")), ThreeWaySync::None);
}

#[test]
fn lighting_dil_snapshot_matches_retail_conjunction_and_null_falls_back() {
    let null_slot: usize = 0;
    // SAFETY: `null_slot` is a valid stack `usize` holding null.
    assert_eq!(unsafe { lighting_dil_snapshot(&null_slot) }, None);

    let mut backing = vec![0u64; 0x260 / 8];
    let slot: usize = backing.as_ptr() as usize;
    let bytes = backing.as_mut_ptr().cast::<u8>();
    // SAFETY: `backing` is 8-aligned and covers `+0x8` (u32) and `+0x248` (u64).
    unsafe {
        assert_eq!(lighting_dil_snapshot(&slot), Some(false));
        *(bytes.add(0x248) as *mut u64) = 0x1234;
        assert_eq!(lighting_dil_snapshot(&slot), Some(false));
        *(bytes.add(0x008) as *mut u32) = 1;
        assert_eq!(lighting_dil_snapshot(&slot), Some(true));
        *(bytes.add(0x248) as *mut u64) = 0;
        assert_eq!(lighting_dil_snapshot(&slot), Some(false));
    }
}

#[test]
fn deferred_mirror_cbv_layout_and_blend() {
    let flags = deferred_mirror_flags(0x1234_5678);
    assert_eq!(size_of_val(&flags), 16);
    assert_eq!(flags.0.as_ptr().align_offset(16), 0);
    assert_eq!(flags.0, [0x1234_5678, 0, 0, 0]);

    let weights = [0.125, 0.25, 0.5, 1.0, 2.0];
    let mut taus = [4.0, 2.0].into_iter();
    let blend = deferred_mirror_blend(weights, 1.0, || taus.next().unwrap(), f32::exp);
    assert_eq!(taus.next(), None);
    assert_eq!(size_of_val(&blend), 48);
    assert_eq!(blend.0.as_ptr().align_offset(16), 0);
    assert_eq!(&blend.0[..5], &weights);
    assert_eq!(&blend.0[5..8], &[0.0; 3]);
    assert_eq!(blend.0[8], (-0.25_f32).exp());
    assert_eq!(blend.0[9], (-1.0_f32).exp());
    assert_eq!(&blend.0[10..], &[0.0; 2]);
}

#[test]
fn clear_p11_rt_active_flag_clears_only_active_state() {
    // SAFETY: null is a safe no-op.
    unsafe { clear_p11_rt_active_flag(0) };

    let mut gctx = vec![0u8; 0x12380];
    let base = gctx.as_mut_ptr() as usize;
    // SAFETY: `gctx` covers offset `+0x1237c`.
    unsafe {
        gctx[0x1237C] = 1;
        clear_p11_rt_active_flag(base);
        assert_eq!(gctx[0x1237C], 0);
        // Non-1 sentinel values must stay untouched, matching `cmp byte [rcx+0x1237c], 1; jne`.
        gctx[0x1237C] = 2;
        clear_p11_rt_active_flag(base);
        assert_eq!(gctx[0x1237C], 2);
    }
}
