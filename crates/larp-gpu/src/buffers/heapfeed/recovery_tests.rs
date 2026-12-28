use super::*;

fn write(at: usize, len: u32, scratch_off: u32) -> SmallWrite {
    SmallWrite { at: at as u64, len, scratch_off }
}

#[test]
fn merged_sparse_draw_records_only_replay_verified_gap_bytes() {
    let mut known = known::Known::new();
    let mut previous = vec![0; 128 * 1024];
    known.seed(&previous);
    let mut snapshots = Vec::new();
    let mut writes = Vec::new();
    for i in (0..1024).rev() {
        let at = i * 128;
        let data = [i as u8; 92];
        known.replace(at + 96, &[7; 32]);
        previous[at + 96..at + 128].fill(7);
        writes.push(write(at, 92, snapshots.len() as u32));
        snapshots.extend(data);
        previous[at..at + 92].copy_from_slice(&data);
    }
    let mut blocks = Vec::new();
    plan_spans(&mut writes, 0, &[], 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks,
        |a, b| known.covers(a, b));
    assert_eq!(blocks.len(), 1);
    let mut out = Vec::new();
    assemble_block(0, blocks[0].end, &mut writes, &snapshots, &mut out, |at, dst| known.copy(at as usize, dst));
    assert_eq!(out, previous[..blocks[0].end as usize]);

    known.invalidate(4096, 1);
    let owned = [(92, 100)];
    plan_spans(&mut writes, 0, &owned, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks,
        |a, b| known.covers(a, b));
    assert_eq!(blocks[0].end, 92);
    // A record starting at 4096 may join the preceding block: the
    // gap ends at the page boundary and the record has a snapshot.
    // Only the unsnapshotted bytes between records need a known page.
    assert_eq!(blocks[1].end, 4096 + 92);
    assert!(blocks.iter().all(|b| b.end <= 4096 + 92 || b.start >= 8192 || b.count == 1));
    for b in &blocks {
        for pair in writes[b.first..b.first + b.count].windows(2) {
            let a = (pair[0].at + u64::from(pair[0].len)) as usize;
            assert!(known.covers(a, pair[1].at as usize));
        }
    }
}

#[test]
fn split_transient_snapshot_replays_the_tail_beyond_the_mid_size_limit() {
    let mut pending = [write(0, 180000, 0), write(170000, 130000, 180000)];
    let mut scratch = vec![1; 310000];
    scratch[180000..].fill(2);
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut pending, 0, &[], 0, MAX_SPAN_BYTES, 0, &mut blocks);
    assert_eq!(blocks.len(), 2);
    let mut out = Vec::new();
    for b in blocks {
        assemble_block(b.start, b.end, &mut pending, &scratch, &mut out, |_, _| unreachable!());
        assert!(out.iter().enumerate().all(|(i, &v)| v == if i + (b.start as usize) < 170000 { 1 } else { 2 }));
    }
}

#[test]
fn striped_large_uploads_merge_across_backlog_without_bridging_even_one_byte() {
    let mut held = direct::Held::new();
    let mut pending = vec![write(0, 64, 0), write(65536, 64, 64)];
    held.hold(0, 64);
    held.hold(65536, 65600);
    let joins = |a, b| joins_pending(&pending, &held, 0, 65600, a, b);
    assert!(!joins(65, 65535));
    assert!(joins(64, 65535));
    assert!(joins(65, 65536));
    assert!(joins(63, 65537));
    pending.push(write(64, 65536 - 64, 128));
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut pending, 0, &[], 0, MAX_SPAN_BYTES, 0, &mut blocks);
    assert_eq!(blocks.len(), 1);
    assert_eq!((blocks[0].start, blocks[0].end), (0, 65600));
}

#[test]
fn partial_recovery_preserves_snapshot_offsets_and_orders_the_staged_middle() {
    let mut held = direct::Held::new();
    let mut pending = vec![write(37, 164, 19), write(95, 34, 183)];
    let mut replayed = Vec::new();
    let n = recover_lines(&mut pending, &mut held, |w, held| {
        if w.at == 37 {
            Some(64..128)
        } else {
            assert!(held.holds(95, 96));
            Some(95..128)
        }
    }, |w| replayed.push(w));
    assert_eq!(n, 2);
    assert_eq!(replayed, [write(37, 27, 19), write(128, 73, 110), write(128, 1, 216)]);
    assert_eq!(pending, [write(64, 64, 46), write(95, 33, 183)]);
    assert!(held.holds(64, 128) && !held.holds(128, 201));
    let mut scratch: Vec<u8> = (0..217).collect();
    compact_pending_writes(&mut pending, &mut scratch);
    assert_eq!(scratch, (46..110).chain(183..216).collect::<Vec<_>>());
}

#[test]
fn cut_recovery_propagates_line_hazards_and_keeps_disjoint_neighbors() {
    let mut held = direct::Held::new();
    let mut pending = vec![write(63, 2, 0), write(127, 2, 2), write(191, 1, 4), write(192, 1, 5)];
    held.hold(0, 256);
    let mut replayed = Vec::new();
    let count = recover_lines(&mut pending, &mut held, |w, held| {
        let from = w.at as usize;
        let to = from + w.len as usize;
        (w.at == 63 || held.holds(from, to)).then_some(from..to)
    }, |w| replayed.push(w));
    assert_eq!(count, 1);
    assert_eq!(replayed, [write(192, 1, 5)]);
    assert_eq!(pending, [write(63, 2, 0), write(127, 2, 2), write(191, 1, 4)]);
    assert!(held.holds(0, 1) && held.holds(191, 192));
    assert!(!held.holds(192, 193));
}

#[test]
fn cut_recovery_matches_serial_writes_with_deferred_staging_and_both_drains() {
    const HEAP: usize = 1 << 20;
    let mut expected = vec![0; HEAP];
    let mut gpu = expected.clone();
    let mut queued = Vec::<SmallWrite>::new();
    let mut held = direct::Held::new();
    let mut staged = direct::Held::new();
    let mut seed = 31u32;
    let mut replayed = 0;
    for drain in 0..2 {
        let mut pending = Vec::new();
        for i in 0..1243 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let len = 1 + seed as usize % 1024;
            let at = (seed as usize >> 9) % (HEAP - len);
            let w = write(at, len as u32, drain * 1243 + i);
            expected[at..at + len].fill(w.scratch_off as u8);
            held.hold(at, at + len);
            pending.push(w);
        }
        replayed += recover_lines(&mut pending, &mut held, |w, held| {
            let at = w.at as usize;
            let end = at + w.len as usize;
            (w.scratch_off % 17 == 0 || staged.holds(at, end) || held.holds(at, end)).then_some(at..end)
        }, |w| {
            gpu[w.at as usize..][..w.len as usize].fill(w.scratch_off as u8);
        });
        for w in pending {
            staged.hold(w.at as usize, w.at as usize + w.len as usize);
            queued.push(w);
        }
    }
    assert!(replayed > 1243 && !queued.is_empty());
    // Adversarial ordering: the first drain's copies run after every
    // second-drain CPU store. All bytes still match capture order.
    for w in queued {
        gpu[w.at as usize..][..w.len as usize].fill(w.scratch_off as u8);
    }
    assert!(gpu == expected);
}

#[test]
fn recovery_needs_all_three_queue_fences_and_rejects_removal() {
    let ready = [(8, 9), (6, 6), (7, 10)];
    assert!(heap_idle(false, ready.into_iter()));
    assert!(!heap_idle(true, ready.into_iter()));
    assert!(!heap_idle(false, ready.into_iter().take(2)));
    let blocked = std::iter::once((5, 4)).chain(std::iter::from_fn(|| panic!("unneeded fence query")));
    assert!(!heap_idle(false, blocked));
    for i in 0..3 {
        let mut values = ready;
        values[i].1 = values[i].0 - 1;
        assert!(!heap_idle(false, values.into_iter()));
        values[i].1 = u64::MAX;
        assert!(!heap_idle(false, values.into_iter()));
    }
}

#[test]
fn early_staging_blocks_late_overlaps_but_not_neighbors_in_the_same_stripe() {
    let p = RECOVERY_PAGE;
    let mut staged = [0; 16];
    staged[destination_pages(0, p as u64)].fill(12);
    let mut pending = vec![write(p - 1, 4, 0), write(p + 1, 2, 4), write(2 * p, 8, 6)];
    let mut replayed = Vec::new();
    let recovered = recover_snapshots(&mut pending, &mut staged, 12, |_| true, |w| replayed.push(w));
    assert_eq!(recovered, 1);
    assert_eq!(replayed, [write(2 * p, 8, 6)]);
    assert_eq!(pending, [write(p - 1, 4, 0), write(p + 1, 2, 4)]);
    // A new drain number alone is insufficient. The caller must prove
    // retirement before entering recovery, and still excludes card data.
    assert_eq!(recover_snapshots(&mut pending, &mut staged, 13, |_| false, |_| unreachable!()), 0);
    assert_eq!(recover_snapshots(&mut pending, &mut staged, 14, |_| true, |_| {}), 2);
}

#[test]
fn mixed_recovery_matches_serial_uploads_across_both_drains() {
    // Deliberately keep the first drain's GPU writes deferred until
    // *after* both batches of CPU writes, as with a queued prelude.
    let mut staged = [0; 16];
    let mut expected = vec![0; DIRECT_STRIPE];
    let mut actual = expected.clone();
    let mut uploads = Vec::new();
    let mut state = 42u32;
    for drain in 0..2 {
        let mut batch = Vec::new();
        for i in 0..1000 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let len = (state % 256) + 1;
            let at = (state as usize >> 8) % (DIRECT_STRIPE - len as usize);
            let w = write(at, len, drain * 1000 + i);
            expected[at..at + len as usize].fill(w.scratch_off as u8);
            batch.push(w);
        }
        let eligible = |w: SmallWrite| w.scratch_off % 97 != 0;
        recover_snapshots(&mut batch, &mut staged, 9, eligible, |w| {
            actual[w.at as usize..][..w.len as usize].fill(w.scratch_off as u8);
        });
        uploads.extend(batch);
    }
    assert!(!uploads.is_empty() && uploads.len() < 2000);
    for w in uploads {
        actual[w.at as usize..][..w.len as usize].fill(w.scratch_off as u8);
    }
    assert_eq!(actual, expected);
}

#[test]
fn recovered_burst_preserves_snapshot_order_and_never_bridges_gaps() {
    const N: usize = 2828;
    let scratch: Vec<u8> = (0..N * 4).map(|i| i as u8).collect();
    let mut pending = Vec::new();
    let mut expected = vec![0xff; 4 * RECOVERY_PAGE];
    for i in 0..N {
        let at = (i % 1500) * 7;
        let offset = 4 * i;
        pending.push(write(at, 4, offset as u32));
        expected[at..at + 4].copy_from_slice(&scratch[offset..offset + 4]);
    }
    let mut actual = vec![0xff; expected.len()];
    let mut staged = [0; 4];
    let n = recover_snapshots(&mut pending, &mut staged, 11, |_| true, |w| {
        let at = w.at as usize;
        let offset = w.scratch_off as usize;
        actual[at..at + 4].copy_from_slice(&scratch[offset..offset + 4]);
    });
    assert_eq!(n, N);
    assert!(pending.is_empty());
    assert_eq!(actual, expected);
}

#[test]
fn heap_recover_defaults_off_and_accepts_opt_in_tokens() {
    for raw in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no"), Some("auto")] {
        assert!(!parse_heap_recover(raw), "expected off for {raw:?}");
    }
    for raw in ["1", " on ", "TRUE", "Yes"] {
        assert!(parse_heap_recover(Some(raw)), "expected on for {raw:?}");
    }
    assert!(!page_recovery());
}
