use super::*;

#[test]
fn scratch_covers_every_output_even_with_a_count_buffer() {
    let input = |kind, stride, records, flags| ClampInput {
        src_gpu: 0x1000,
        count_gpu: 0x2000,
        constants: [kind, stride, records, 0, flags, 0],
        bytes: validate_layout((kind, stride, records), 0, Some(0)).unwrap(),
    };
    assert_eq!(input(2, 12, 1, IN_PARTS | FINAL_GATHER).output_bytes(), SPLIT_BYTES);
    assert_eq!(input(2, 12, 1, IN_PARTS | PAIRED).output_bytes(), SPLIT_BYTES);
    for count in [0, 1] {
        for n in [1, 63, 64, 65, PART * RECORDS_PER_GROUP] {
            let records = u64::from(n);
            assert_eq!(input(2, 28, n, count).output_bytes(), records * 28);
            assert_eq!(input(0, 32, n, RECT_EXPAND_DRAW | count).output_bytes(), records * 32);
            assert_eq!(input(1, 24, n, RECT_EXPAND_INDEXED | count).output_bytes(), records * 16);
        }
    }
}

#[test]
fn batched_slots_are_disjoint_across_worker_handoffs() {
    let mut cursor = 0;
    let mut allocate = |bytes| {
        let at = cursor;
        cursor += bytes;
        Some(at)
    };
    let (a, len) = reserve(SPLIT_BYTES, true, &mut allocate).unwrap();
    let mut first = a..a + len;
    assert_eq!(take_range(&mut first, SPLIT_BYTES), Some(0));
    let (b, len) = reserve(16, true, &mut allocate).unwrap();
    let mut second = b..b + len;
    assert_eq!(first.end, second.start);
    for i in 1..16 {
        assert_eq!(take_range(&mut first, SPLIT_BYTES), Some(i * SPLIT_BYTES));
    }
    assert_eq!(take_range(&mut first, 4), None);
    for i in 0..72 {
        assert_eq!(take_range(&mut second, 16), Some(b + i * 16));
    }
    assert_eq!(take_range(&mut second, 16), None);
    assert_eq!(cursor, 2 * BATCH_BYTES);
}

#[test]
fn medium_clamps_share_whole_reservations_with_exact_fallback() {
    for bytes in [80, 96, 128, 160, BATCH_BYTES / 4] {
        let mut requests = Vec::new();
        let mut free = 0..0;
        let mut cursor = 0;
        for i in 0..32 {
            let at = take_range(&mut free, bytes).unwrap_or_else(|| {
                let (at, len) = reserve(bytes, true, |n| {
                    requests.push(n);
                    let at = cursor;
                    cursor += n;
                    Some(at)
                }).unwrap();
                free = at..at + len;
                take_range(&mut free, bytes).unwrap()
            });
            assert_eq!(at, i * bytes);
        }
        assert!(requests.len() <= 8);
        assert!(requests.iter().all(|n| *n <= BATCH_BYTES && n % bytes == 0));
        assert_eq!(reserve(bytes, true, |n| (n == bytes).then_some(0)), Some((0, bytes)));
    }
    let large = BATCH_BYTES / 4 + 4;
    assert_eq!(reserve(large, true, Some), Some((large, large)));
}

#[test]
fn failed_or_large_reservations_never_shorten_a_clamp() {
    let mut requests = Vec::new();
    let mut limited = |bytes| {
        requests.push(bytes);
        (bytes <= SPLIT_BYTES).then_some(128)
    };
    assert_eq!(reserve(16, true, &mut limited), Some((128, 16)));
    assert_eq!(reserve(16, false, &mut limited), Some((128, 16)));
    assert_eq!(reserve(BATCH_BYTES + 4, true, &mut limited), None);
    assert_eq!(requests, [BATCH_BYTES, 16, 16, BATCH_BYTES + 4]);
    assert_eq!(reserve::<()>(12, true, |_| None), None);
    let mut free = 16..88;
    for bad in [0, 1, 14, 76, u64::MAX - 3] {
        assert_eq!(take_range(&mut free, bad), None);
        assert_eq!(free, 16..88);
    }
    assert_eq!(take_range(&mut free, 72), Some(16));
}

#[test]
fn scratch_only_recording_still_charges_the_first_real_clamp_once() {
    let mut rec = Recording { id: crate::host::fresh_id(), budget: None, batch: true, scratch: None };
    for bad in [None, Some(0), Some(3)] {
        assert_eq!(rec.charge(|| bad), None);
        assert_eq!(rec.budget, None);
    }
    assert_eq!(rec.charge(|| Some(0x4000)), Some((0x4000, true)));
    assert_eq!(rec.charge(|| unreachable!()), Some((0x4000, false)));
}

#[test]
fn charged_budget_is_private_to_the_worker_and_recording() {
    let id = crate::host::fresh_id();
    let next = crate::host::fresh_id();
    LAST.set(Some(Recording { id, budget: Some(0x4000), batch: true, scratch: None }));
    std::thread::spawn(move || assert!(Recording::take(id).is_none())).join().unwrap();
    let hit = Recording::take(id).unwrap();
    assert_eq!(hit.budget, Some(0x4000));
    // A failed setup would leave the cache empty here.
    assert!(Recording::take(id).is_none());
    LAST.set(Some(hit));
    assert!(Recording::take(next).is_none());
    assert!(Recording::take(id).is_none());
}

#[test]
fn clamp_roots_rebase_only_ranges_crossing_the_shader_offset_limit() {
    let base = 0x4000;
    let boundary = 1u64 << 32;
    assert_eq!(clamp_address(0, 4, 12), None);
    assert_eq!(clamp_address(base, boundary + 2, 4), None);
    assert_eq!(clamp_address(base, boundary - 16, 12), Some((base, 0xfffffff0)));
    assert_eq!(clamp_address(base, boundary - 12, 12), Some((base + boundary - 12, 0)));
    assert_eq!(clamp_address(base, boundary + 4, 4), Some((base + boundary + 4, 0)));
    assert_eq!(clamp_address(base + 1, 0, 4), None);
    assert_eq!(clamp_address(base, u64::MAX - 3, 4), None);
    assert_eq!(clamp_address(u64::MAX - 7, 4, 4), None);
}

#[test]
fn aggregate_charge_matches_lane_saturation_even_on_budget_retries() {
    for shift in 0..=MOST_HEADROOM {
        let budget = BUDGET << shift;
        let work = RECORD_WORK << shift;
        for costs in [[0; 64], [1; 64], [work; 64], std::array::from_fn(|i| if i % 3 == 0 { work / 8 } else { 0 })] {
            let total = costs.iter().fold(0u32, |sum, &c| (sum + c).min(budget + 1));
            for before in [0, 1, budget / 2, budget - 64, budget - 1, budget] {
                let next = if total <= budget - before { before + total } else { budget };
                let by_lane = costs.iter().fold(before, |at, &c| (at + c).min(budget));
                assert_eq!(next, by_lane);
            }
        }
    }
}

#[test]
fn guarded_is_sorted_and_unique() {
    assert!(GUARDED.windows(2).all(|w| w[0] < w[1]), "GUARDED must be sorted for its binary search");
}

#[test]
fn every_guarded_program_is_found() {
    assert!(guarded("b58eb3ca6ee46427"));
    // Runs in parts, not cut.
    assert!(!guarded("3592426e3e9142d8") && OVER.contains(&"3592426e3e9142d8"));
    for h in GUARDED {
        assert!(guarded(h), "{h}");
    }
    assert!(!guarded("0000000000000000"));
}

#[test]
fn the_capped_program_is_in_no_other_list() {
    // In parts it would pass the cap; among the guarded it would wait for the variable.
    assert_eq!(bounded(CAPPED), Some(Bound::Unread));
    assert!(!guarded(CAPPED) && capped(CAPPED) && !capped("0000000000000000"));
}

#[test]
fn a_direct_dispatch_is_capped_as_the_clamp_caps_a_record() {
    assert!(SOURCE.contains("static const uint GROUPS = 1u << 20;"));
    assert_eq!(MOST_GROUPS, 1 << 20);
    for kept in [[0; 3], [1; 3], [PART, 1, 1], [1024, 1024, 1], [0, PART, PART]] {
        assert_eq!(cap_direct(kept), kept);
    }
    assert_eq!(cap_direct([PART + 1, 1, 1]), [PART, 1, 1]);
    assert_eq!(cap_direct([u32::MAX, 0, 1]), [PART, 0, 1]);
    for runaway in [[1024, 1024, 2], [1025, 1024, 1], [PART, 17, 1], [u32::MAX; 3]] {
        assert_eq!(cap_direct(runaway), [0; 3], "{runaway:?}");
    }
}

#[test]
fn indirect_shared_range_checks_the_farther_end_and_narrow_aliases() {
    let spec = (0, 16, 1);
    let args = Buffer { base: 0x1000, width: 20, offset: 0 };
    let count = Buffer { offset: 16, ..args };
    assert_eq!(records(spec, args, Some(count)).unwrap().counter, Some(0x1010));
    assert!(records(spec, args, Some(Buffer { width: 19, ..count })).is_none());
    assert!(records(spec, args, Some(Buffer { offset: u64::MAX - 3, ..count })).is_none());
    let high = Buffer { base: u64::MAX - 19, ..args };
    assert!(records(spec, high, Some(Buffer { offset: 16, ..high })).is_none());
    assert!(records(spec, high, Some(Buffer { offset: 12, ..high })).is_some());
}

#[test]
fn indirect_records_use_the_supplied_buffers_even_with_wider_aliases() {
    let args = Buffer { base: 0x10000, width: 76, offset: 64 };
    let count = Buffer { base: 0x20000, width: 8, offset: 4 };
    for kind in [2, 10] {
        let spec = (kind, 12, 1);
        let r = records(spec, args, Some(count)).unwrap();
        assert_eq!((r.address, r.bytes, r.counter), (0x10040, 12, Some(0x20004)));
        assert!(records(spec, Buffer { width: 75, ..args }, None).is_none());
        assert!(records(spec, Buffer { offset: 62, ..args }, None).is_none());
        assert!(records(spec, args, Some(Buffer { width: 7, ..count })).is_none());
        assert!(records(spec, args, Some(Buffer { offset: 2, ..count })).is_none());
        assert!(records((kind, 12, 2), args, Some(count)).is_none());
    }
    let end = Buffer { base: 0x2000, width: 16, offset: 16 };
    assert!(records((0, 16, 1), end, None).is_none());
    let empty = records((0, 16, 0), end, None).unwrap();
    assert_eq!((empty.address, empty.bytes), (0x2010, 0));
    assert!(records((0, 16, 0), Buffer { offset: 20, ..end }, None).is_none());
}

#[test]
fn indirect_records_check_both_ends_and_preserve_64_bit_ranges() {
    let args = Buffer { base: 4096, width: u64::MAX, offset: 0 };
    let spec = (1, 24, 2);
    assert_eq!(records(spec, args, None).unwrap().bytes, 48);
    assert!(records((1, 16, 1), args, None).is_none());
    assert!(records((1, 21, 1), args, None).is_none());
    assert!(records(spec, Buffer { offset: u64::MAX - 3, ..args }, None).is_none());
    assert!(records(spec, Buffer { base: u64::MAX - 15, ..args }, None).is_none());
    assert!(records(spec, Buffer { base: u64::MAX - 15, offset: 16, ..args }, None).is_none());
    assert!(records(spec, args, Some(Buffer { base: u64::MAX - 3, ..args })).is_none());
    let big = (2, 16, 1 << 28);
    assert_eq!(records(big, args, None).unwrap().bytes, 1 << 32);
    assert_eq!(validate_layout(big, 0, None), None);
}

#[test]
fn indirect_host_offsets_and_scratch_dispatch_must_fit() {
    assert!(aligned_offsets(0, Some(4)));
    assert!(!aligned_offsets(2, Some(4)));
    assert!(!aligned_offsets(4, Some(2)));
    let limit = PART * RECORDS_PER_GROUP;
    assert_eq!(validate_layout((2, 12, limit), 0, None), Some(u64::from(limit) * 12));
    assert_eq!(validate_layout((2, 12, limit + 1), 0, None), None);
    assert!(record_bytes((2, 12, limit + 1), 0, None).is_some());
}

#[test]
fn guarded_dispatch_layout_preserves_padding_and_checks_offsets() {
    assert_eq!(validate_layout((2, 12, 1), 0, None), Some(12));
    assert_eq!(validate_layout((2, 16, 3), 4, Some(8)), Some(48));
    assert_eq!(validate_layout((2, 8, 1), 0, None), None);
    assert_eq!(validate_layout((2, 12, 1), 0, Some(2)), None);
    assert_eq!(validate_layout((2, 16, u32::MAX), 0, None), None);
}

#[test]
fn guarded_programs_otherwise_run_unclamped() {
    // The guard matters only where `bounded` would run the record as made.
    for h in GUARDED {
        assert!(bounded(h).is_some(), "{h} is already executed in parts");
    }
}
