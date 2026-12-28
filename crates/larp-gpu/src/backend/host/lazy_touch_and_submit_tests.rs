use super::*;
use std::sync::atomic::AtomicUsize;

#[test]
fn list_wait_covers_both_dependencies_and_prefers_shared_on_ties() {
    use crate::queues::{WHY_SHARED, WHY_UNTOLD};
    for shared in [0, 1, 7, u64::MAX] {
        for latest in [0, 1, 7, u64::MAX] {
            let untold = (latest != 0).then_some((latest, [1, 0]));
            let (value, why) = Host::list_wait(shared, untold);
            assert_eq!(value, shared.max(latest));
            let expected = if value == shared {
                WHY_SHARED
            } else {
                WHY_UNTOLD
            };
            assert_eq!(why, expected);
        }
    }
}

#[test]
fn completed_leases_detach_once_and_leave_in_flight_entries() {
    let mut pool = [(1, Some(11)), (3, Some(33)), (2, Some(22)), (0, None)];
    assert_eq!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 2), [11, 22]);
    assert!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 2).is_empty());
    assert_eq!(pool[1].1, Some(33));
    assert_eq!(completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 3), [33]);
}

#[test]
fn compare_pressure_only_settles_submissions_that_can_consume_flags() {
    assert!(!needs_compare_space::<bool>(&[], || panic!("no writes"), |v| *v));
    assert!(!needs_compare_space(&[true], || false, |_| panic!("room available")));
    assert!(!needs_compare_space(&[false, false], || true, |v| *v));
    assert!(needs_compare_space(&[false, true], || true, |v| *v));
}

#[test]
fn plan_recheck_groups_waits_by_list_and_keeps_disjoint_ranges() {
    let saved = PLANNED.take();
    PLANNED.with_borrow_mut(|p| {
        p.insert(1, Planned::Wait(2, 10, 20));
        p.insert(2, Planned::Wait(2, 30, 40));
        p.insert(3, Planned::Wait(4, 1, 2));
        p.insert(4, Planned::Refresh(Vec::new()));
    });
    let mut waits = FillWaits::default();
    assert!(!recheck_plan(&mut waits));
    assert_eq!(PLANNED.replace(saved).len(), 4);
    waits.get_mut(&2).unwrap().sort_unstable();
    assert_eq!(waits.len(), 2);
    assert_eq!(&waits[&2][..], &[(10, 20), (30, 40)]);
    assert_eq!(&waits[&4][..], &[(1, 2)]);
}

#[test]
fn prepared_steps_count_weight_without_running_host_work_or_reading_memory() {
    let mut prep = PreparedSteps::default();
    let mut batch = Batch::default();
    let mut by_shadow = FastMap::default();
    let steps = [
        Step::Host(Box::new(|| panic!("host hook ran early"))),
        Step::HostRead(0, 16, Box::new(|| panic!("title read ran early"))),
        Step::Fill(0, 0, 2 << 16, StepFrom::FillTable),
        Step::Copy(0, 0, (3 << 16) + 1, StepFrom::CopyRegion),
        Step::Run(Box::new(|| panic!("title write ran early"))),
    ];
    let step_count = steps.len() as u64;
    let mut deferred = Deferred::default();
    deferred.copies = steps.into();
    prep.record(&deferred, true, false, &mut batch, &mut by_shadow);
    deferred.copies.clear();
    deferred.ends_at_write = true;
    prep.record(&deferred, false, true, &mut batch, &mut by_shadow);
    assert_eq!(prep.weight, 2 + step_count + 5);
    assert_eq!(prep.refreshes.flushes.len(), 2);
    assert!(prep.runs[0].parked && !prep.runs[0].released);
    assert_eq!(prep.runs[0].refresh_only_end, None);
    assert!(!prep.runs[1].parked && prep.runs[1].released && !prep.runs[1].open_uses);
    assert_eq!(prep.runs[1].refresh_only_end, Some(true));
}

#[test]
fn prepared_refreshes_replay_sparse_writes_and_empty_flushes_in_order() {
    let mut plan = RefreshPlan::default();
    for _ in 0..2 {
        plan.record_write(None);
        plan.record_write(Some("first"));
        plan.flushes.push_back(vec!["other"]);
        plan.flushes.push_back(Vec::new());
        plan.record_write(Some("after copy"));
        plan.record_write(None);
    }
    plan.finish(vec!["tail"]);
    for _ in 0..2 {
        assert_eq!(plan.before_write(), None);
        assert_eq!(plan.before_write(), Some("first"));
        assert_eq!(plan.next_flush(), ["other"]);
        assert!(plan.next_flush().is_empty());
        assert_eq!(plan.before_write(), Some("after copy"));
        assert_eq!(plan.before_write(), None);
    }
    assert_eq!(plan.next_flush(), ["tail"]);
    assert!(plan.flushes.is_empty() && plan.writes.is_empty());
}

#[test]
fn detached_preparation_indexes_occurrences_before_the_flight_snapshot() {
    let a = [Step::Host(Box::new(|| panic!("host work ran ahead"))), Step::Copy(40, 10, 4, StepFrom::CopyRegion)];
    let b = [Step::Fill(80, 12, 8, StepFrom::FillTable), Step::HostRead(52, 8, Box::new(|| panic!("read ran ahead")))];
    let mut prepared = Prepared::detached(&[], &[]);
    let mut inline = SubmitCopies::default();
    inline.written.push((10, 16));
    for i in 0..268 {
        let steps = if i % 3 == 0 { &a } else { &b };
        prepared.0.gather_ahead(i, steps);
        inline.gather(i, steps);
    }
    let key = |t: &CardStep| (t.list, t.step_idx, t.at, t.kind, t.from, t.to, t.src);
    assert!(prepared.0.items.iter().map(key).eq(inline.items.iter().map(key)));
    let plan = FastMap::default();
    assert_eq!(blocked_by_steps(&[], &[], &prepared.0.items, &plan), None);
    for address in 0..64 {
        let written = [(address, address + 1)];
        assert_eq!(blocked_by_steps(&written, &[], &prepared.0.items, &plan),
            blocked_by_steps(&written, &[], &inline.items, &plan));
    }
    prepared.0.gather_ahead(268, &[Step::Run(Box::new(|| panic!("run ahead")))]);
    assert!(prepared.0.has_run);
    drop(prepared);
    let next = Prepared::detached(&[], &[]);
    assert!(!next.0.has_run && next.0.items.is_empty() && next.0.written.is_empty());
}

#[test]
fn repeated_list_waits_before_its_first_cpu_fill() {
    let steps = [Step::Fill(80, 12, 8, StepFrom::FillTable)];
    let mut copies = SubmitCopies::default();
    copies.written.push((16, 24));
    copies.gather(1, &steps);
    copies.gather(3, &steps);
    let mut plan = FastMap::default();
    for step in &copies.items {
        plan_cpu_fill(&mut plan, step);
    }
    // Both occurrences bypass the initial settle, so the shared wait
    // must cover the overlapping bytes before list 1 reads them.
    assert_eq!(blocked_by_steps(&copies.written, &[], &copies.items, &plan), None);
    assert_eq!(plan.len(), 1);
    assert!(matches!(plan.get(&copies.items[0].at), Some(Planned::Wait(1, 12, 20))));
}

#[test]
fn gathered_steps_match_recorded_order_and_blocking_across_repeated_lists() {
    let first = [
        Step::Host(Box::new(|| {})),
        Step::Copy(40, 10, 4, StepFrom::CopyRegion),
        Step::Fill(80, 12, 8, StepFrom::FillTable),
    ];
    let second = [Step::HostRead(42, 8, Box::new(|| {})), Step::Copy(20, 50, 2, StepFrom::CopyResource)];
    let run = [Step::Run(Box::new(|| {}))];
    let lists = [&first[..], &second[..], &first[..], &run[..]];
    let mut copies = SubmitCopies::default();
    for with_run in [false, true] {
        let lists = &lists[..if with_run { 4 } else { 3 }];
        copies.written.push((0, 64));
        for (i, steps) in lists.iter().enumerate() {
            copies.gather(i, steps);
        }
        let expected: Vec<_> = lists.iter().enumerate().flat_map(|(list, steps)| {
            steps.iter().enumerate().filter_map(move |(i, step)| {
                (!matches!(step, Step::Host(_))).then_some((list, i, step as *const Step as usize))
            })
        }).collect();
        assert_eq!(copies.items.iter().map(|t| (t.list, t.step_idx, t.at)).collect::<Vec<_>>(), expected);
        assert_eq!(copies.has_run, with_run);

        for mask in 0..8 {
            let mut planned = FastMap::default();
            for (i, step) in [&first[1], &first[2], &second[1]].into_iter().enumerate() {
                if mask & (1 << i) != 0 {
                    planned.insert(step as *const Step as usize, Planned::Wait(0, 0, 1));
                }
            }
            for address in 0..64 {
                let written = [(address, address + 1)];
                // Reference: walk the original lists directly, taking the
                // first conflicting read unless a later Run overrides it.
                let mut expected = None;
                for step in lists.iter().flat_map(|steps| steps.iter()) {
                    let hit = |a: usize, len: usize| (a..a + len).contains(&address);
                    let on_card = planned.contains_key(&(step as *const Step as usize));
                    match *step {
                        Step::Run(_) => expected = Some((WHY_RUN, None)),
                        Step::Copy(dst, src, len, _) if !on_card && (hit(dst, len) || hit(src, len)) => {
                            expected.get_or_insert((WHY_READ, Some(15)));
                        }
                        Step::Fill(_, src, len, _) if !on_card && hit(src, len) => {
                            expected.get_or_insert((WHY_READ, Some(16)));
                        }
                        Step::HostRead(src, len, _) if hit(src, len) => {
                            expected.get_or_insert((WHY_READ, Some(16)));
                        }
                        _ => {}
                    }
                }
                assert_eq!(blocked_by_steps(&written, &[], &copies.items, &planned), expected);
            }
        }
        copies.reset();
        assert!(copies.items.is_empty() && !copies.has_run);
    }
}

#[test]
fn exact_reads_remain_blocking_when_an_aliased_refresh_is_planned() {
    let refresh = CardStep {
        list: 0, step_idx: 0, at: 1, kind: CardKind::Refresh, from: 24, to: 32, src: 0, shadow_ptr: 7,
    };
    let exact = CardStep { step_idx: 1, at: 2, kind: CardKind::Read, ..refresh };
    let mut plan = FastMap::default();
    let check = |steps: &[CardStep], owner, plan: &FastMap<_, _>| {
        blocked_by_steps(&[(16, 32)], &[(owner, 16, 32)], steps, plan)
    };
    assert_eq!(check(&[refresh, exact], 7, &plan), None);
    assert_eq!(check(&[refresh], 8, &plan), Some((WHY_READ, Some(17))));
    plan.insert(1, Planned::Refresh(Vec::new()));
    assert_eq!(check(&[refresh], 8, &plan), None);
    assert_eq!(check(&[refresh, exact], 8, &plan), Some((WHY_READ, Some(17))));
    assert_eq!(check(&[exact], 0, &plan), Some((WHY_READ, Some(17))));
}

#[test]
fn touch_ranges_match_sorting_all_ranges_and_release_bridged_storage() {
    let choices = [(0, 5), (5, 8), (1, 2), (3, 3), (8, 13), (16, 20), (0, 20), (usize::MAX - 1, usize::MAX)];
    for mut code in 0..choices.len().pow(4) {
        let input: [_; 4] = std::array::from_fn(|_| {
            let range = choices[code % choices.len()];
            code /= choices.len();
            range
        });
        let mut ranges = TouchRanges::One(input[0]);
        for &range in &input[1..] {
            ranges.push(range);
        }
        ranges.join();
        let expected = crate::shadow::joined(input.to_vec());
        assert_eq!(&*ranges, expected.as_slice(), "{input:?}");
        assert_eq!(matches!(ranges, TouchRanges::One(_)), expected.len() == 1);
    }
}

#[test]
fn sorted_range_walk_matches_probing_each_interval() {
    let ranges = [(0, 4), (4, 5), (2, 2), (7, 9), (9, 12), (6, 22), (21, 26), (usize::MAX - 1, usize::MAX)];
    let sets: Vec<_> = (0..1usize << ranges.len())
        .map(|mask| {
            let mut selected = Vec::new();
            for (i, &range) in ranges.iter().enumerate() {
                if mask & (1 << i) != 0 {
                    selected.push(range);
                }
            }
            crate::shadow::joined(selected)
        })
        .collect();
    for a in &sets {
        for b in &sets {
            let expected = b.iter().any(|&(from, to)| touches(a, from, to));
            assert_eq!(ranges_meet(a, b), expected, "{a:?} vs {b:?}");
        }
    }
}

#[test]
fn range_conflicts_preserve_other_cross_queue_flags() {
    let mut a = Touch::default();
    let mut b = Touch::default();
    a.writes.insert(1, TouchRanges::One((0, 8)));
    b.reads.insert(1, TouchRanges::One((8, 16)));
    assert!(!meet(&a, &b).order);

    b.steps.insert(1, TouchRanges::One((7, 9)));
    let shared = meet(&a, &b);
    assert!(shared.order && !shared.ranges);

    b.writes.insert(2, TouchRanges::One((30, 50)));
    a.reads.insert(2, TouchRanges::Many(vec![(0, 20), (49, 70)]));
    a.held.insert(2);
    a.textures.insert(3, TexUse { write: false, bracket: false, unreached: false });
    b.textures.insert(3, TexUse { write: true, bracket: false, unreached: false });
    for shared in [meet(&a, &b), meet(&b, &a)] {
        assert!(shared.order && shared.ranges && shared.held && shared.textures);
    }
}

#[test]
fn dirty_masks_keep_every_field_until_the_recording_is_cleared() {
    let dirty = std::sync::atomic::AtomicU16::new(0);
    for (a, b) in [(DIRTY_NAMED, DIRTY_ENTRIES), (DIRTY_CARD_READS, DIRTY_CARD_CONSTANTS)] {
        for first in [a, b] {
            mark_fields(&dirty, DIRTY_SCRATCH);
            mark_fields(&dirty, first);
            mark_fields(&dirty, a | b);
            mark_fields(&dirty, a | b);
            // HostList::clear takes this mask after the last flight lands.
            assert_eq!(dirty.swap(0, Ordering::Relaxed), DIRTY_SCRATCH | a | b);
        }
    }
}

#[test]
fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt_work() {
    let none = Touch::default();
    let read = Touch { rt_read: true, ..Touch::default() };
    let write = Touch { rt_write: true, ..Touch::default() };
    let both = Touch { rt_read: true, rt_write: true, ..Touch::default() };

    // RT write meets RT read or RT write in either direction.
    assert!(meet(&write, &read).order);
    assert!(meet(&read, &write).order);
    assert!(meet(&write, &write).order);
    assert!(meet(&both, &read).order);
    assert!(meet(&read, &both).order);

    // Concurrent RT reads and non-RT compute still overlap freely.
    assert!(!meet(&read, &read).order);
    assert!(!meet(&write, &none).order);
    assert!(!meet(&none, &write).order);
    assert!(!meet(&read, &none).order);
    assert!(!meet(&none, &none).order);
}

fn linear_push_declared(out: &mut Vec<(usize, Vec<(usize, usize)>)>, key: usize, range: (usize, usize)) {
    match out.iter_mut().find(|(k, _)| *k == key) {
        Some((_, ranges)) => {
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        }
        None => out.push((key, vec![range])),
    }
}

#[test]
fn closed_join_matches_linear_reference() {
    type Entries = Vec<((usize, usize), Vec<(usize, usize)>)>;
    let linear = |entries: &mut Entries, key, range| match entries.iter_mut().find(|(k, _)| *k == key) {
        Some((_, ranges)) => {
            if !ranges.contains(&range) {
                ranges.push(range);
            }
        }
        None => entries.push((key, vec![range])),
    };
    let mut seed: u64 = 0xC105_ED00_D1CE_5EED;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n) as usize
    };
    let (mut fast, mut slow): (Entries, Entries) = Default::default();
    let mut join = ClosedJoin::default();
    for _ in 0..2_000 {
        let key = (next(6) * 0x40, next(3) * 0x40 + 0x1000);
        let at = next(32) * 0x100;
        let range = (at, at + 0x100 * (1 + next(2)));
        if let Some(i) = join.place(key, range, || {
            fast.push((key, Vec::new()));
            fast.len() - 1
        }) {
            fast[i].1.push(range);
        }
        linear(&mut slow, key, range);
    }
    assert_eq!(fast, slow);
}

#[test]
fn a_run_of_fills_copies_each_and_ends_at_one_it_cannot_make() {
    const VIEW: usize = 64 << 10;
    let bytes: Vec<u8> = (0..3 * VIEW).map(|i| (i % 253) as u8).collect();
    let start = bytes.as_ptr().align_offset(VIEW);
    let at = bytes[start..].as_ptr();
    crate::titleviews::title_memory_view(at as usize, VIEW, at as usize, 0);
    let mut to = vec![0u8; 4 * VIEW];
    let mut run = FillRun::default();
    let mut done = 0;
    for (from, len) in [(0, 256), (256, 64), (8192, 4096), (VIEW - 3, 3)] {
        // Another test's change of mapping can keep a hold off for a moment.
        while !run.copy(to[done..].as_mut_ptr(), at.wrapping_add(from), len, StepFrom::FillTable) {
            assert!(run.hold.is_none() && run.since.is_none(), "a fill not made ends the run");
            std::thread::yield_now();
        }
        assert!(run.hold.is_some());
        assert_eq!(to[done..done + len], bytes[start + from..start + from + len]);
        done += len;
    }
    // Memory of ours needs no hold, and leaves the run's alone.
    assert!(run.copy(to[done..].as_mut_ptr(), bytes.as_ptr(), 512, StepFrom::FillUpload));
    assert_eq!(to[done..done + 512], bytes[..512]);
    assert!(run.hold.is_some());
    assert_eq!(run.bytes, done as u64 + 512);
    // Nothing says that this can be read: left to the caller, with no
    // hold in its way and nothing counted.
    let unknown = vec![7u8; 64];
    assert!(!run.copy(to.as_mut_ptr(), unknown.as_ptr(), 64, StepFrom::FillRoot));
    assert!(run.hold.is_none() && run.since.is_none());
    assert!(!run.copy(to.as_mut_ptr(), at, 0, StepFrom::FillTable));
    assert_eq!(run.bytes, done as u64 + 512);
    crate::titleviews::views_gone(at as usize, VIEW);
}

#[test]
fn late_most_defaults_to_256_and_clamps_overrides() {
    assert_eq!(parse_late_most(None), 256);
    assert_eq!(parse_late_most(Some("junk")), 256);
    assert_eq!(parse_late_most(Some(" 384 ")), 384);
    assert_eq!(parse_late_most(Some("8")), 64);
    assert_eq!(parse_late_most(Some("100000")), 1024);
}

#[test]
fn declared_writes_dedup_matches_linear_reference() {
    let fixed = [
        (0x100usize, (0usize, 64usize)),
        (0x200, (128, 256)),
        (0x100, (0, 64)),
        (0x100, (0, 128)),
        (0x300, (64, 96)),
        (0x200, (128, 256)),
        (0x200, (512, 640)),
        (0x100, (256, 512)),
    ];
    let mut fast: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut by_key: FastMap<usize, usize> = FastMap::default();
    let mut linear: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for &(key, range) in &fixed {
        push_declared_range(&mut fast, &mut by_key, key, || key, range);
        linear_push_declared(&mut linear, key, range);
    }
    assert_eq!(fast, linear);

    let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
    let mut next = || -> usize {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize
    };
    let mut fast_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    let mut by_key_fuzz: FastMap<usize, usize> = FastMap::default();
    let mut linear_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for _ in 0..300 {
        let key = 0x1000 + (next() % 17) * 8;
        let addr = (next() % 12) * 64;
        let len = ((next() % 4) + 1) * 64;
        let range = (addr, addr + len);
        push_declared_range(&mut fast_fuzz, &mut by_key_fuzz, key, || key, range);
        linear_push_declared(&mut linear_fuzz, key, range);
    }
    assert_eq!(fast_fuzz, linear_fuzz);
}

#[test]
fn flight_touch_pending_materializes_lazily_and_caches() {
    let touch = FlightTouch::Pending {
        noted: PreludeNotes { moves: vec![11, 22], unreached: vec![22], read: vec![33, 44] },
        from: 42,
        built: std::sync::OnceLock::new(),
    };
    match &touch {
        FlightTouch::Pending { built, .. } => assert!(built.get().is_none()),
        FlightTouch::Ready(_) => panic!("expected Pending"),
    }
    let calls = AtomicUsize::new(0);
    let first = touch.get_or_build(|noted, from| {
        calls.fetch_add(1, Ordering::Relaxed);
        Touch::of(&[], None, noted, from)
    });
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(first.from, 42);
    assert!(first.textures.get(&11).is_some_and(|u| u.bracket && !u.write));
    assert!(first.textures.get(&22).is_some_and(|u| u.bracket && !u.write));
    assert!(first.textures.get(&11).is_some_and(|u| !u.unreached));
    assert!(first.textures.get(&22).is_some_and(|u| u.unreached));
    assert!(first.fills.contains(&33));
    assert!(first.fills.contains(&44));

    let second = touch.get_or_build(|_, _| panic!("builder must not run twice"));
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(std::ptr::eq(first, second));
}

fn bracketed_touch(keys: &[(usize, bool, bool)], from: u64) -> Touch {
    let mut t = Touch { from, ..Touch::default() };
    for &(key, write, unreached) in keys {
        t.textures.insert(key, TexUse { write, bracket: true, unreached });
    }
    t
}

#[test]
fn untold_leaves_out_moves_the_other_queue_cannot_reach() {
    let newest = Touch::default();
    // A texture moved and not written asks the wait; one the other
    // queue cannot reach in its layouts does not.
    assert_eq!(untold(&bracketed_touch(&[(1, false, false)], 0), &newest), 1);
    assert_eq!(untold(&bracketed_touch(&[(1, false, true)], 0), &newest), 0);
    assert_eq!(untold(&bracketed_touch(&[(1, false, false), (2, false, true)], 0), &newest), 1);
    // Written: the title's fences order it, as before.
    assert_eq!(untold(&bracketed_touch(&[(1, true, false)], 0), &newest), 0);
    // Named by the newest flight: meet orders it, as before.
    let named = bracketed_touch(&[(1, false, false)], 0);
    assert_eq!(untold(&bracketed_touch(&[(1, false, false)], 0), &named), 0);
}

#[test]
fn bracketed_leaves_out_moves_the_other_queue_cannot_reach() {
    let t = Touch::default();
    let f = bracketed_touch(&[(1, false, false), (2, true, false), (3, false, true), (4, true, true)], 10);
    // Behind none of f's marks: what f does not write (1); not 3.
    assert_eq!(bracketed(&t, &f, 0), 1);
    // Behind a mark inside f: what f writes too (1, 2); never 3 or 4.
    assert_eq!(bracketed(&t, &f, 11), 2);
}

#[test]
fn meet_still_orders_a_named_move_the_other_queue_cannot_reach() {
    let moved = bracketed_touch(&[(1, false, true)], 0);
    let mut reader = Touch::default();
    reader.textures.insert(1, TexUse { write: false, bracket: false, unreached: false });
    assert!(meet(&moved, &reader).order);
    assert!(meet(&reader, &moved).order);
}

#[test]
fn flight_touch_ready_returns_without_invoking_builder() {
    let touch = FlightTouch::Ready(Box::new(Touch { from: 99, ..Touch::default() }));
    let got = touch.get_or_build(|_, _| panic!("Ready touch must not invoke builder"));
    assert_eq!(got.from, 99);
}

#[test]
fn clone_step_shadow_returns_none_for_out_of_bounds() {
    assert!(clone_step_shadow(&[], 0, 0).is_none());
}
