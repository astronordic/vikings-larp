use super::*;

#[test]
fn default_gate_keeps_busy_queue_whole_and_allows_opt_in_zero() {
    let lists = [(); 40].map(|_| Summary { weight: 8, ..Summary::default() });
    for setting in [None, Some(""), Some("junk")] {
        let default = parse_max_inflight(setting);
        assert_eq!(default, 1);
        assert!(should_split(0, default, || unreachable!()));
        assert!(should_split(14, default, || 14));
        assert!(!should_split(14, default, || 13));
        assert!(!should_split(14, default, || 0));
    }
    assert_eq!(parse_max_inflight(Some("0")), 0);
    assert!(should_split(14, parse_max_inflight(Some("0")), || unreachable!()));
    assert_eq!(cut_bounds_with(&lists, 3, 128, || false), Cuts::Split(vec![0, 10, 20, 40]));
    assert!(!should_split(14, parse_max_inflight(Some(" 2 ")), || 10));
}

#[test]
#[ignore = "requires an isolated D3D12 device and LARP_SEND_AS_PREPARED_MAX_INFLIGHT=0"]
fn native_detached_groups_signal_before_preparing_the_next_group() {
    use crate::host;
    use crate::queues::GRAPHICS;
    let device = host::offline_host().expect("D3D12 host");
    let seen = std::sync::Arc::new(Mutex::new(Vec::new()));
    let taken: Vec<_> = (0..40).map(|i| {
        let list = device.new_list().unwrap();
        list.note_gpu_barrier_work();
        host::global_uav_wait(&list.list);
        let seen = seen.clone();
        list.defer_host(move || {
            seen.lock().unwrap().push((i, device.signalled[GRAPHICS].load(Acquire)));
        });
        for _ in 0..6 {
            list.defer_host(|| {});
        }
        list.close();
        crate::list::Detached::own(list)
    }).collect();
    let order: Vec<_> = (0..taken.len()).collect();
    let counts = vec![1; taken.len()];
    let prep = prepare_ahead(&taken, &order, &counts);
    assert!(seen.lock().unwrap().is_empty());
    let AheadPreparation::Groups { bounds, .. } = &prep else { panic!("expected groups") };
    let bounds = bounds.clone();
    execute_ahead(device, taken, order, counts, GRAPHICS, Some(prep));
    host::settle_now(host::WHY_SYNC);
    let seen = seen.lock().unwrap();
    assert!(seen.iter().map(|&(i, _)| i).eq(0..40));
    for &cut in &bounds[1..bounds.len() - 1] {
        assert!(seen[cut - 1].1 < seen[cut].1);
    }
    assert_eq!(TOTAL[PREPARED_SPLITS].load(Relaxed), 1);
    assert_eq!(TOTAL[EARLY].load(Relaxed), (bounds.len() - 2) as u64);
    assert_eq!(TOTAL[ORDER_BAD].load(Relaxed), 0);
    assert_eq!(TOTAL[DEP_UNSENT].load(Relaxed), 0);
}

#[test]
fn translator_groups_match_detached_multipart_execution_and_restart_indices() {
    let counts = [2, 3, 1, 2, 1, 3, 2, 1];
    let order: Vec<_> = (0..counts.iter().sum()).collect();
    let taken: Vec<_> = order.iter().map(|i| 100 + i).collect();
    assert!(matches_detached(&counts, taken.len(), &order));
    let sums = [(); 8].map(|_| Summary { weight: 32, ..Summary::default() });
    for parts in 2..=MAX_PARTS {
        let (bounds, _) = group_bounds(sums.iter().map(|s| s.weight), 256, parts, |_| true);
        let Cuts::Split(live) = cut_bounds_with(&sums, parts, 128, || false) else { panic!() };
        assert_eq!(bounds, live);
        let mut remaining = taken.clone().into_iter();
        for ((group, local), pair) in predicted_groups(&taken, &order, &counts, &bounds).zip(live.windows(2)) {
            let (sent, runs) = take_group(&mut remaining, &counts[pair[0]..pair[1]]);
            assert_eq!(group, sent);
            assert_eq!(local, runs);
        }
        assert_eq!(remaining.len(), 0);
    }
}

#[test]
fn translator_predictions_never_override_a_live_dependency_or_readback() {
    let mut sums = [(); 8].map(|_| Summary { weight: 32, ..Summary::default() });
    let (bounds, _) = group_bounds(sums.iter().map(|s| s.weight), 256, 3, |_| true);
    let prediction = || AheadPreparation::Groups {
        bounds: bounds.clone(),
        groups: (1..bounds.len()).map(|_| super::super::Prepared::detached(&[], &[])).collect(),
        weight: 256,
    };
    assert_eq!(prediction().groups(&bounds).unwrap().len(), 3);
    sums[1].writes.push((1, 16, 32));
    sums[2].reads.push((2, 20, 24, K_REFRESH));
    let Cuts::Split(live) = cut_bounds_with(&sums, 3, 128, || false) else { panic!() };
    assert_eq!(live, [0, 3, 4, 8]);
    assert!(prediction().groups(&live).is_none());
    assert_eq!(cut_bounds_with(&sums, 3, 128, || true), Cuts::Whole);
    assert!(prediction().whole().is_none());
    let whole = AheadPreparation::Whole(super::super::Prepared::detached(&[], &[]));
    assert!(whole.groups(&live).is_none());
}

#[test]
fn explicit_gate_skips_split_when_gpu_queue_saturated() {
    assert!(!should_split(10, 2, || 8));
    assert!(!should_split(10, 2, || 0));
    assert!(should_split(10, 2, || 9));
    assert!(!should_split(10, 1, || 9));
    assert!(should_split(10, 3, || 8));
}

#[test]
fn shallow_queue_still_splits_long_preparation_at_closed_boundaries() {
    let lists = [512, 512].map(|weight| Summary { weight, ..Summary::default() });
    for done in [9, 10] {
        assert!(should_split(10, 2, || done));
        assert_eq!(cut_bounds_with(&lists, 2, 512, || false), Cuts::Split(vec![0, 1, 2]));
    }
}

#[test]
fn adaptive_gate_handles_legacy_mode_and_racing_completion() {
    assert!(should_split(u64::MAX, 0, || unreachable!()));
    assert!(should_split(1, 2, || unreachable!()));
    assert!(should_split(2, 2, || u64::MAX));
    assert!(!should_split(u64::MAX, u64::MAX, || 0));
}

#[test]
fn execute_ahead_rejects_missing_duplicate_and_reordered_recordings() {
    assert!(matches_detached(&[2, 1], 3, &[0, 1, 2]));
    assert!(!matches_detached(&[], 0, &[]));
    assert!(!matches_detached(&[2], 2, &[0, 1]));
    assert!(!matches_detached(&[1, 0, 2], 3, &[0, 1, 2]));
    assert!(!matches_detached(&[1, 2], 2, &[0, 1]));
    assert!(!matches_detached(&[1, 1], 2, &[0, 0]));
    assert!(!matches_detached(&[1, 1], 2, &[1, 0]));
    assert!(!matches_detached(&[1, 1], 2, &[0, 1, 0]));
}

#[test]
fn busy_and_shallow_queues_preserve_every_part_and_dependency() {
    // Multipart recordings with a dependency across each possible
    // boundary. Exercise both saturated and newly drained fences.
    let counts = [1, 2, 1, 3, 1, 1, 2, 1];
    let total = counts.iter().sum::<usize>();
    for parts in 2..=MAX_PARTS {
        for edge in 1..counts.len() {
            for completed in [8, 9, 10] {
                let mut sums = (0..counts.len())
                    .map(|_| Summary { weight: 32, ..Default::default() })
                    .collect::<Vec<_>>();
                sums[edge - 1].writes.push((1, 32, 64));
                sums[edge].reads.push((2, 48, 80, K_FILL));
                let bounds = if should_split(10, 2, || completed) {
                    match cut_bounds_with(&sums, parts, 128, || false) {
                        Cuts::Split(bounds) => bounds,
                        _ => panic!("room for another dependency-closed group"),
                    }
                } else {
                    vec![0, counts.len()]
                };
                assert!(!bounds.contains(&edge));
                assert_eq!(bounds.len() == 2, completed == 8);
                for &end in bounds.iter().skip(1) {
                    let mut prefix = Prefix::default();
                    prefix.take(&sums[..end], true);
                    assert_eq!(rest_reason(&prefix, &sums[end..]), None);
                }
                let mut remaining = (0..total).collect::<Vec<_>>().into_iter();
                let mut executed = Vec::new();
                let mut fences = Vec::new();
                send(
                    LIVE, bounds, &counts,
                    #[cfg(feature = "diagnostics")]
                    sums,
                    |range| take_group(&mut remaining, &counts[range]),
                    10u64,
                    |group, order, previous| {
                        executed.extend(order.iter().map(|&i| group[i]));
                        let fence = previous + 1;
                        fences.push(fence);
                        let sent = super::super::Sent {
                            number: fence, queue: 0, fence, copied: 0, card: None, back: Vec::new(),
                            closed: Vec::new(), backs: Vec::new(), writes: Vec::new(),
                            touch: None, layers: Vec::new(), sent_at: Default::default(),
                        };
                        sent_in_call(&sent, order.len());
                        fence
                    },
                );
                assert!(executed.into_iter().eq(0..total));
                assert!(fences.iter().copied().eq(11..11 + fences.len() as u64));
            }
        }
    }
    assert_eq!(TOTAL[ORDER_BAD].load(Relaxed), 0, "order_violations");
    assert_eq!(TOTAL[DEP_UNSENT].load(Relaxed), 0, "sent_with_unsent_dependency");
}

#[test]
fn execute_ahead_orders_multipart_dependencies_and_fences() {
    let counts = [2, 1, 3, 1, 2];
    for mode in [LIVE, REPORT] {
        let mut sums: Vec<_> = [64, 32, 32, 64, 64].map(|weight| Summary {
            weight,
            ..Summary::default()
        }).into();
        // A setup sync blocks the first cut. The following read must
        // stay together with the write, even across multiple host parts.
        sums[1].run = true;
        sums[1].writes.push((1, 64, 80));
        sums[2].reads.push((2, 72, 96, K_REFRESH));
        let bounds = cut_bounds(&sums, 3);
        assert_eq!(bounds, [0, 3, 5]);
        let mut remaining = (0..9).collect::<Vec<_>>().into_iter();
        let mut calls = Vec::new();
        let lock = Mutex::new(100u64);
        send(
            mode, bounds, &counts,
            #[cfg(feature = "diagnostics")]
            sums,
            |range| take_group(&mut remaining, &counts[range]),
            lock.lock().unwrap(),
            |group, order, mut guard| {
                assert!(lock.try_lock().is_err());
                assert!(order.iter().copied().eq(0..group.len()));
                calls.push(group);
                *guard += 1;
                let sent = super::super::Sent {
                    number: *guard, queue: 0, fence: *guard, copied: 0, card: None,
                    back: Vec::new(), closed: Vec::new(), backs: Vec::new(),
                    writes: Vec::new(), touch: None, layers: Vec::new(), sent_at: Default::default(),
                };
                CALL.with_borrow_mut(|call| {
                    let call = call.as_mut().unwrap();
                    call.prepared.clear();
                    let mut timed = Vec::new();
                    for i in 0..order.len() {
                        call.record_prepared(|| {
                            timed.push(i);
                            Instant::now()
                        });
                    }
                    if mode == LIVE {
                        assert_eq!(timed, [0, order.len() - 1]);
                    } else {
                        assert!(timed.into_iter().eq(0..order.len()));
                    }
                });
                sent_in_call(&sent, order.len());
                CALL.with_borrow(|call| {
                    let call = call.as_ref().unwrap();
                    if mode == LIVE {
                        assert_eq!(call.last_sent, Some((calls.len() - 1, *guard)));
                    } else {
                        assert_eq!(call.run_ends, [6, 9]);
                    }
                });
                guard
            },
        );
        assert!(CALL.with_borrow(Option::is_none));
        assert_eq!(remaining.len(), 0);
        if mode == LIVE {
            assert_eq!(calls, [vec![0, 1, 2, 3, 4, 5], vec![6, 7, 8]]);
        } else {
            assert_eq!(calls, [vec![0, 1, 2, 3, 4, 5, 6, 7, 8]]);
        }
        assert_eq!(TOTAL[ORDER_BAD].load(Relaxed), 0, "order_violations");
        assert_eq!(TOTAL[DEP_UNSENT].load(Relaxed), 0, "sent_with_unsent_dependency");
    }
}

#[test]
fn only_heavy_batches_are_split_at_title_list_boundaries() {
    let mut lists = [63, 64, 128].map(|weight| Summary { weight, ..Summary::default() });
    assert_eq!(cut_bounds(&lists, 3), [0, 3]);
    lists[0].weight += 1;
    assert_eq!(cut_bounds(&lists, 3), [0, 1, 2, 3]);
    assert_eq!(cut_bounds(&lists, 2), [0, 2, 3]);
}

#[test]
fn four_parts_send_an_eighth_first_and_keep_dependencies_together() {
    let mut sums: Vec<_> = [32; 8].map(|weight| Summary { weight, ..Summary::default() }).into();
    // An eighth, a quarter, a half, then the rest.
    assert_eq!(cut_bounds_with(&sums, 4, 128, || false), Cuts::Split(vec![0, 1, 2, 4, 8]));
    assert_eq!(cut_bounds_with(&sums, 3, 128, || false), Cuts::Split(vec![0, 2, 4, 8]));
    // A fill that reads what list 1 writes keeps lists 1 and 2 together.
    sums[1].writes.push((0, 100, 110));
    sums[2].reads.push((0, 100, 104, K_FILL));
    let Cuts::Split(bounds) = cut_bounds_with(&sums, 4, 128, || false) else { panic!() };
    assert_eq!(bounds, [0, 1, 3, 4, 8]);
    // Every accepted cut is closed against everything before it.
    for &cut in &bounds[1..bounds.len() - 1] {
        let mut prefix = Prefix::default();
        prefix.take(&sums[..cut], true);
        assert_eq!(rest_reason(&prefix, &sums[cut..]), None, "cut at {cut}");
    }
    let counts = [1usize; 8];
    let mut remaining = (0..8).collect::<Vec<_>>().into_iter();
    let mut calls = Vec::new();
    let lock = Mutex::new(0u64);
    send(
        LIVE, bounds, &counts,
        #[cfg(feature = "diagnostics")]
        sums,
        |range| take_group(&mut remaining, &counts[range]),
        lock.lock().unwrap(),
        |group, order, mut guard| {
            assert!(lock.try_lock().is_err());
            assert!(order.iter().copied().eq(0..group.len()));
            calls.push(group);
            *guard += 1;
            let sent = super::super::Sent {
                number: *guard, queue: 0, fence: *guard, copied: 0, card: None,
                back: Vec::new(), closed: Vec::new(), backs: Vec::new(),
                writes: Vec::new(), touch: None, layers: Vec::new(), sent_at: Default::default(),
            };
            sent_in_call(&sent, order.len());
            guard
        },
    );
    assert_eq!(calls, [vec![0], vec![1, 2], vec![3], vec![4, 5, 6, 7]]);
    assert_eq!(remaining.len(), 0);
    assert!(CALL.with_borrow(Option::is_none));
    assert_eq!(TOTAL[ORDER_BAD].load(Relaxed), 0, "order_violations");
    assert_eq!(TOTAL[DEP_UNSENT].load(Relaxed), 0, "sent_with_unsent_dependency");
}

#[test]
fn min_weight_defaults_to_128_and_keeps_explicit_values() {
    assert_eq!(parse_min_weight(None), 128);
    assert_eq!(parse_min_weight(Some("")), 128);
    assert_eq!(parse_min_weight(Some("junk")), 128);
    assert_eq!(parse_min_weight(Some(" 512 ")), 512);
    assert_eq!(parse_min_weight(Some("256")), 256);
    assert_eq!(parse_min_weight(Some("0")), 0);
}

#[test]
fn slivers_are_never_sent_as_their_own_group() {
    let sums = |w: &[u64]| w.iter().map(|&weight| Summary { weight, ..Summary::default() }).collect::<Vec<_>>();
    // A heavy list followed by a sliver: the cut would leave a 2-weight tail alone.
    assert_eq!(cut_bounds_with(&sums(&[10, 200, 2]), 3, 128, || unreachable!()), Cuts::Fallback);
    // A sliver between two halves joins the last group.
    assert_eq!(cut_bounds_with(&sums(&[100, 2, 100]), 3, 128, || false), Cuts::Split(vec![0, 1, 3]));
    // Balanced calls at the new 128 default still split three ways.
    assert_eq!(cut_bounds_with(&sums(&[32, 32, 64]), 3, 128, || false), Cuts::Split(vec![0, 1, 2, 3]));
    // Neither the call threshold nor its total raises the eight-unit minimum.
    for threshold in [128, 1024] {
        assert_eq!(cut_bounds_with(&sums(&[1017, 7]), 3, threshold, || unreachable!()), Cuts::Fallback);
        assert_eq!(cut_bounds_with(&sums(&[1016, 8]), 3, threshold, || false), Cuts::Split(vec![0, 1, 2]));
        assert_eq!(cut_bounds_with(&sums(&[504, 8, 512]), 3, threshold, || false), Cuts::Split(vec![0, 1, 2, 3]));
        assert_eq!(cut_bounds_with(&sums(&[505, 7, 512]), 3, threshold, || false), Cuts::Split(vec![0, 1, 3]));
    }
}

#[test]
fn readback_cancels_every_cut_but_only_checks_splittable_calls() {
    let lists = [64, 64, 128].map(|weight| Summary { weight, ..Summary::default() });
    for groups in [2, 3] {
        assert_eq!(cut_bounds_with(&lists, groups, 256, || true), Cuts::Whole);
        assert_eq!(cut_bounds_with(&lists, groups, 512, || unreachable!()), Cuts::Fallback);
    }
    let blocked = [128, 128].map(|weight| Summary { weight, run: true, ..Summary::default() });
    assert_eq!(cut_bounds_with(&blocked, 2, 256, || unreachable!()), Cuts::Fallback);
}

#[test]
fn readback_veto_retains_the_submission_instead_of_returning_it_to_the_caller() {
    let lists = [128, 128].map(|weight| Summary { weight, ..Summary::default() });
    assert_eq!(cut_bounds_with(&lists, 2, 256, || false), Cuts::Split(vec![0, 1, 2]));
    assert_eq!(cut_bounds_with(&lists, 2, 256, || true), Cuts::Whole);
    assert_eq!(cut_bounds_with(&lists, 2, 257, || unreachable!()), Cuts::Fallback);
}

#[test]
fn delayed_cut_consumes_all_targets_already_reached() {
    let mut lists = [65, 64, 64, 66].map(|weight| Summary {
        weight,
        ..Summary::default()
    });
    // The first boundary reaches the quarter but a setup sync blocks it.
    // The next reaches half (rounded down), satisfying both targets.
    lists[1].run = true;
    assert_eq!(cut_bounds(&lists, 3), [0, 2, 4]);
    assert_eq!(cut_bounds(&lists, 2), [0, 2, 4]);
    lists[1].run = false;
    assert_eq!(cut_bounds(&lists, 3), [0, 1, 2, 4]);
}

#[test]
fn duplicate_title_lists_keep_their_single_submission() {
    // The duplicate guard returns before the title lists are inspected.
    let list: This = std::ptr::dangling();
    assert_eq!(plan(&[list, list]).cuts, Cuts::Fallback);
}

#[test]
fn planner_reuses_storage_without_carrying_lists_or_flight_ranges() {
    let mut scratch = PlanScratch::default();
    let list: This = std::ptr::dangling();
    assert_eq!(plan_in(&[list, list], 512, &mut scratch).cuts, Cuts::Fallback);
    scratch.written.push((10, 20));
    scratch.by_copy.push((1, 10, 20));
    let capacities = (scratch.seen.capacity(), scratch.written.capacity(), scratch.by_copy.capacity());
    scratch.clear();
    assert!(scratch.seen.is_empty() && scratch.written.is_empty() && scratch.by_copy.is_empty());
    assert_eq!(capacities, (scratch.seen.capacity(), scratch.written.capacity(), scratch.by_copy.capacity()));
    assert!(scratch.seen.insert(list));
}

#[test]
fn two_hundred_lists_index_reads_only_for_later_title_writes() {
    let mut scratch = PlanScratch::default();
    scratch.sums.resize_with(200, Summary::default);
    for (i, s) in scratch.sums.iter_mut().enumerate() {
        s.weight = 1;
        s.reads.push((0, i * 16, i * 16 + 16, K_FILL));
    }
    let plan = |sums: &[Summary], prefix: &mut Prefix| {
        cut_bounds_in(sums, 3, 128, prefix, || false)
    };
    assert_eq!(plan(&scratch.sums, &mut scratch.prefix), Cuts::Split(vec![0, 50, 100, 200]));
    assert_eq!(scratch.prefix.read.capacity(), 0);
    scratch.sums[50].title_writes.push((0, 1));
    scratch.sums[99].writes.push((0, 1600, 1616));
    scratch.prefix = Prefix::default();
    assert_eq!(plan(&scratch.sums, &mut scratch.prefix), Cuts::Split(vec![0, 51, 101, 200]));
    assert_eq!(scratch.prefix.read, [(0, 800)]);
    let capacity = scratch.sums[0].reads.capacity();
    scratch.sums[1].run = true;
    scratch.clear();
    assert_eq!(scratch.sums[0].reads.capacity(), capacity);
    assert!(scratch.sums.iter().all(|s| !s.run && s.weight == 0 && s.reads.is_empty()
        && s.writes.is_empty() && s.title_writes.is_empty()));
    assert!(scratch.prefix.read.is_empty() && scratch.prefix.written.is_empty() && scratch.prefix.by_copy.is_empty());
}

#[test]
fn rejects_a_cut_with_a_dependency_in_either_direction() {
    let mut prefix = Prefix::default();
    prefix.take(&[Summary {
        reads: vec![(1, 10, 20, K_REFRESH)],
        writes: vec![(1, 30, 40)],
        ..Summary::default()
    }], true);
    assert_eq!(rest_reason(&prefix, &[Summary { run: true, ..Summary::default() }]), Some(CUT_RUN));
    let write = Summary { title_writes: vec![(19, 22)], ..Summary::default() };
    assert_eq!(rest_reason(&prefix, &[write]), Some(CUT_TITLE_WRITE));
    for (kind, reason) in [(K_REFRESH, CUT_READ_REFRESH), (K_FILL, CUT_READ_FILL), (K_HOST, CUT_READ_HOST), (K_COPY, CUT_READ_COPY)] {
        let read = Summary { reads: vec![(2, 35, 45, kind)], ..Summary::default() };
        assert_eq!(rest_reason(&prefix, &[read]), Some(reason));
    }
    let read = Summary { reads: vec![(1, 35, 45, K_REFRESH), (0, 40, 50, K_HOST)], ..Summary::default() };
    assert_eq!(rest_reason(&prefix, &[read]), None);
}
