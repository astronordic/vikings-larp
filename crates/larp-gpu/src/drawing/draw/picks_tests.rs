use std::sync::Arc;

use super::{HeldSplit, HoldKind, Picked, Picks, joined, setting_off};

/// Past the size of the most common watches' places.
const LONG: u64 = 4 << 20;

/// The outcome of a look at one slot, kept as a pass over many keeps it.
fn keep(picks: &mut Picks<u32>, slot: u32, found: Option<Picked<u32>>) {
    for part in &mut picks.parts() {
        part.keep(&[slot], std::slice::from_ref(&found));
    }
}

/// (entry, slot) of the slots under the entries the tests use.
fn pairs<T>(picks: &Picks<T>) -> std::collections::BTreeSet<(u32, u32)> {
    (0..64).flat_map(|entry| picks.entries.of(entry).map(move |slot| (entry, slot))).collect()
}

fn watches<T>(picks: &Picks<T>) -> Vec<(u64, u64)> {
    picks.watches.slots().map(|slot| picks.get(slot).unwrap().watch).collect()
}

fn snap_sorted(picks: &mut Picks<u32>) -> Vec<(u32, u64, u64)> {
    let mut out: Vec<(u32, u64, u64)> =
        picks.spans.published().iter().map(|(s, from, to)| (**s, *from, *to)).collect();
    out.sort_unstable();
    out
}

fn expected_from_slots(picks: &Picks<u32>) -> Vec<(u32, u64, u64)> {
    let mut by_id: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
    for picked in picks.watches.slots().filter_map(|slot| picks.get(slot)) {
        if let Some((shadow, from, to)) = &picked.copy {
            by_id
                .entry(**shadow)
                .and_modify(|(min_f, max_t)| {
                    *min_f = (*min_f).min(*from);
                    *max_t = (*max_t).max(*to);
                })
                .or_insert((*from, *to));
        }
    }
    by_id.into_iter().map(|(id, (f, t))| (id, f, t)).collect()
}

#[test]
fn joined_reuses_change_storage_and_keeps_gaps() {
    let changes = vec![
        (20, u64::MAX),
        (8, 10),
        (0, 4),
        (1, 2),
        (4, 8),
        (0, 4),
        (19, 21),
    ];
    let storage = changes.as_ptr();
    let joined = super::joined(changes);
    assert_eq!(joined, [(0, 10), (19, u64::MAX)]);
    assert_eq!(joined.as_ptr(), storage);
}

#[test]
fn bucketed_changes_match_a_full_scan_without_duplicate_slots() {
    let b = 1u64 << 20;
    let points = [0, 1, b - 3, b - 1, b, b + 2, b + 4, 2 * b + 1, 4 * b, 4 * b + 1, u64::MAX - 1, u64::MAX];
    let mut picks = Picks::<()>::default();
    let mut watches = Vec::new();
    for (i, &from) in points.iter().enumerate() {
        for &to in &points[i + 1..] {
            watches.push((from, to));
        }
    }
    watches.push((b - 1, b + 2));
    for (slot, &watch) in watches.iter().enumerate() {
        picks.update(slot as u32, Some(Picked { copy: None, watch, entry: None }));
    }

    // Each subset of the intervals between the endpoints is one pass.
    for mask in 0..1usize << (points.len() - 1) {
        let changes = super::joined(
            points.windows(2)
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, w)| (w[0], w[1]))
                .collect(),
        );
        let mut slots = vec![u32::MAX];
        picks.watches.meeting(&changes, &mut slots);
        let mut expected = vec![u32::MAX];
        for (slot, &(a, b)) in watches.iter().enumerate() {
            if changes.iter().any(|&(from, to)| a < to && b > from) {
                expected.push(slot as u32);
            }
        }
        slots[1..].sort_unstable();
        assert_eq!(slots, expected, "changes {changes:?}");
    }
}

#[test]
fn spatial_watches_cover_boundaries_and_keep_shared_ranges_until_the_last_slot() {
    let mut picks = Picks::<()>::default();
    let bucket = 1 << 20;
    let across = (bucket - 8, bucket + 8);
    for (slot, watch) in [(0, across), (1, across), (2, (0, LONG + 1)), (3, (bucket + 8, bucket + 16))] {
        picks.update(slot, Some(Picked { copy: None, watch, entry: None }));
    }

    let mut matching = Vec::new();
    picks.watches.meeting(&[(bucket - 3, bucket - 2), (bucket, bucket + 8)], &mut matching);
    matching.sort_unstable();
    assert_eq!(matching, [0, 1, 2]);

    picks.update(0, None);
    matching.clear();
    picks.watches.meeting(&[(bucket, bucket + 1)], &mut matching);
    matching.sort_unstable();
    assert_eq!(matching, [1, 2]);

    picks.update(1, None);
    picks.update(2, None);
    matching.clear();
    picks.watches.meeting(&[(bucket - 3, bucket + 8)], &mut matching);
    assert!(matching.is_empty());
    assert_eq!(watches(&picks), [(bucket + 8, bucket + 16)]);
}

#[test]
fn changed_watches_match_a_full_scan_while_slots_move_between_ranges() {
    let mut picks = Picks::<()>::default();
    let edge = 1 << 20;
    let ranges = [
        (0, 32),
        (edge - 8, edge + 8),
        (edge, edge + 16),
        (4, LONG + 5),
    ];
    let mut expected = [None; 80];
    let mut found = Vec::new();
    for round in 0..5 {
        for i in 0..expected.len() {
            let slot = i * 17 % expected.len();
            let next = match round {
                0 => Some(ranges[0]),
                1 | 3 => Some(ranges[(slot + round) % ranges.len()]),
                2 if slot < 4 => expected[slot],
                _ => None,
            };
            expected[slot] = next;
            picks.update(slot as u32, next.map(|watch| Picked { copy: None, watch, entry: None }));

            for changes in [
                &[(0, 4)][..],
                &[(edge, edge + 1)],
                &[(7, 16), (edge - 1, edge + 16)],
            ] {
                let wanted: Vec<_> = expected
                    .iter()
                    .enumerate()
                    .filter_map(|(id, watch)| {
                        watch
                            .filter(|&(a, b)| changes.iter().any(|&(l, r)| a < r && l < b))
                            .map(|_| id as u32)
                    })
                    .collect();
                found.clear();
                picks.watches.meeting(changes, &mut found);
                found.sort_unstable();
                assert_eq!(found, wanted);
            }
        }
    }
    assert!(watches(&picks).is_empty());
}

#[test]
fn delta_catch_up_readies_whole_spans_of_only_the_named_slots_copies() {
    // The ahead pass at Present: bones (copy 1) over two views, a mesh
    // (copy 2), and a slot with no copy.
    let mut picks = Picks::<u32>::default();
    let (bones, mesh, fresh) = (Arc::new(1u32), Arc::new(2u32), Arc::new(3u32));
    picks.update(1, Some(Picked { copy: Some((bones.clone(), 100, 200)), watch: (100, 200), entry: None }));
    picks.update(2, Some(Picked { copy: Some((bones.clone(), 300, 400)), watch: (300, 400), entry: None }));
    picks.update(3, Some(Picked { copy: Some((mesh.clone(), 0, 64)), watch: (0, 64), entry: None }));
    picks.update(4, Some(Picked { copy: None, watch: (900, 950), entry: None }));
    assert!(picks.spans.touched(&[]).is_empty());
    // After Present the title writes a bone view that widens the copy's
    // span and a skinning view of memory the ahead pass never saw.
    picks.update(5, Some(Picked { copy: Some((bones.clone(), 400, 512)), watch: (400, 512), entry: None }));
    picks.update(6, Some(Picked { copy: Some((fresh.clone(), 64, 128)), watch: (64, 128), entry: None }));
    let mut spans: Vec<_> = picks.spans.touched(&[5, 6, 4, 99]).iter().map(|(c, f, t)| (**c, *f, *t)).collect();
    spans.sort_unstable();
    // Each copy once over all its views' span; the untouched mesh, the
    // copyless slot and an unknown slot name nothing.
    assert_eq!(spans, [(1, 100, 512), (3, 64, 128)]);
    let mut twice: Vec<_> = picks.spans.touched(&[1, 2, 5]).iter().map(|(c, f, t)| (**c, *f, *t)).collect();
    twice.sort_unstable();
    assert_eq!(twice, [(1, 100, 512)]);
    // Every delta copy is one a full pass would make ready, with the
    // same span.
    let full = snap_sorted(&mut picks);
    assert!(spans.iter().all(|s| full.contains(s)));
    assert_eq!(full, expected_from_slots(&picks));
}

#[test]
fn a_pick_goes_with_its_view_and_is_replaced_when_its_slot_is_used_again() {
    let mut picks = Picks::<u32>::default();
    picks.update(7, Some(Picked { copy: Some((Arc::new(1), 100, 200)), watch: (80, 256), entry: Some(3) }));
    let now = Picked { copy: Some((Arc::new(2), 512, 576)), watch: (512, 576), entry: Some(4) };
    keep(&mut picks, 7, Some(now));
    assert_eq!(snap_sorted(&mut picks), [(2, 512, 576)]);
    assert_eq!(pairs(&picks), [(4, 7)].into());
    assert_eq!(watches(&picks), [(512, 576)]);

    keep(&mut picks, 7, None);
    assert_eq!(picks.spans.views(), 0);
    assert!(pairs(&picks).is_empty());
    assert!(watches(&picks).is_empty());
    assert!(picks.spans.published().is_empty());
}

#[test]
fn picks_cached_spans_skip_rebuild_on_unchanged_and_interior_updates() {
    let mut picks = Picks::<u32>::default();
    let a = Arc::new(1u32);
    let b = Arc::new(2u32);

    picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
    picks.update(1, Some(Picked { copy: Some((a.clone(), 200, 400)), watch: (200, 400), entry: Some(11) }));
    picks.update(2, Some(Picked { copy: Some((b.clone(), 0, 64)), watch: (0, 64), entry: None }));

    let first = picks.spans.published();
    assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
    assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

    picks.update(0, Some(Picked { copy: Some((a.clone(), 100, 500)), watch: (100, 500), entry: Some(10) }));
    picks.update(99, None);
    let second = picks.spans.published();
    assert!(Arc::ptr_eq(&first, &second));

    picks.update(1, Some(Picked { copy: Some((a.clone(), 250, 350)), watch: (250, 350), entry: Some(11) }));
    let third = picks.spans.published();
    assert!(Arc::ptr_eq(&first, &third));
    assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));

    picks.update(1, Some(Picked { copy: Some((a.clone(), 50, 600)), watch: (50, 600), entry: Some(11) }));
    let fourth = picks.spans.published();
    assert!(!Arc::ptr_eq(&first, &fourth));
    assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
    assert_eq!(snap_sorted(&mut picks), vec![(1, 50, 600), (2, 0, 64)]);

    picks.update(1, None);
    assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
    assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500), (2, 0, 64)]);

    picks.update(2, None);
    assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
    assert_eq!(snap_sorted(&mut picks), vec![(1, 100, 500)]);
    assert_eq!(picks.spans.views(), 1);

    picks.update(0, None);
    assert_eq!(snap_sorted(&mut picks), Vec::<(u32, u64, u64)>::new());
    assert_eq!(picks.spans.views(), 0);
    assert!(pairs(&picks).is_empty());
    assert!(watches(&picks).is_empty());
}

#[test]
fn picks_cached_spans_match_recomputation_across_churn() {
    let mut picks = Picks::<u32>::default();
    let copies: Vec<Arc<u32>> = (0..8u32).map(Arc::new).collect();
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };

    for _ in 0..2_000 {
        let slot = (next() % 64) as u32;
        let op = next() % 5;
        let now = if op == 0 {
            None
        } else if op == 1 {
            Some(Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(slot % 16) })
        } else {
            let c = &copies[(next() % copies.len() as u64) as usize];
            let from = (next() % 16) * 64;
            let len = ((next() % 16) + 1) * 64;
            Some(Picked {
                copy: Some((c.clone(), from, from + len)),
                watch: (from, from + len),
                entry: (next() % 2 == 0).then_some(slot % 16),
            })
        };
        picks.update(slot, now);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
    }
}

/// `LARP_FAST_HEAP_PASS` (adapted from larp-more-better v0.6.3,
/// GPL-3.0-or-later): the fast pass (bucket index, unchanged slots left
/// alone) and the pass of before (every watch tested, every slot taken
/// and put) keep the same slots, spans and named slots across churn.
#[test]
fn fast_heap_pass_matches_the_linear_pass_across_churn() {
    let mut fast = Picks::<u32>::default();
    let mut slow = Picks::<u32>::default();
    let copies: Vec<Arc<u32>> = (0..12u32).map(Arc::new).collect();
    let mut state: u64 = 0x0bad_cafe_f00d_1234;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };
    let mut found_fast = Vec::new();
    let mut found_slow = Vec::new();
    for round in 0..3_000 {
        let slot = (next() % 96) as u32;
        let now = match next() % 6 {
            0 => None,
            1 => Some(Picked { copy: None, watch: (0x1000, 0x2000), entry: Some(slot % 16) }),
            _ => {
                let c = &copies[(next() % copies.len() as u64) as usize];
                // Watches from 64 bytes to past the bucket index's large
                // limit, across 1 MiB buckets.
                let from = (next() % 64) << 16;
                let len = if next() % 8 == 0 { LONG + (next() % 4 << 20) } else { (next() % 32 + 1) << 12 };
                Some(Picked {
                    copy: Some((c.clone(), from, from + len)),
                    watch: (from, from + len),
                    entry: (next() % 2 == 0).then_some(slot % 16),
                })
            }
        };
        // The same pick twice in a row exercises the unchanged shortcut.
        let again = (next() % 3 == 0).then(|| now.as_ref().map(|p| Picked { copy: p.copy.clone(), ..*p }));
        fast.update(slot, now.as_ref().map(|p| Picked { copy: p.copy.clone(), ..*p }));
        slow.replace_always(slot, now);
        if let Some(again) = again {
            fast.update(slot, again.as_ref().map(|p| Picked { copy: p.copy.clone(), ..*p }));
            slow.replace_always(slot, again);
        }
        assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow), "round {round}");
        assert_eq!(fast.spans.views(), slow.spans.views());
        assert_eq!(pairs(&fast), pairs(&slow));
        // Changes named since the last pass: up to 4 random ranges.
        let changes = joined(
            (0..next() % 4 + 1)
                .map(|_| {
                    let at = (next() % 80) << 16;
                    (at, at + ((next() % 64 + 1) << 12))
                })
                .collect(),
        );
        found_fast.clear();
        found_slow.clear();
        fast.watches.meeting(&changes, &mut found_fast);
        fast.watches.meeting_linear(&changes, &mut found_slow);
        found_fast.sort_unstable();
        found_fast.dedup();
        found_slow.sort_unstable();
        found_slow.dedup();
        assert_eq!(found_fast, found_slow, "round {round}: {changes:x?}");
    }
}

/// A pass that keeps the parts of many slots apart, each part over all
/// of them, keeps what a plain record of every slot says.
#[test]
fn parts_kept_apart_match_a_plain_record_of_every_slot() {
    let copies: Vec<Arc<u32>> = (0..40u32).map(Arc::new).collect();
    let mut picks = Picks::<u32>::default();
    let mut plain = std::collections::BTreeMap::<u32, Picked<u32>>::new();
    let mut state: u64 = 0x5eed_0f_a_9a55;
    let mut next = move |most: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % most
    };
    for round in 0..200 {
        // Slots pages apart, some of them once more in the same place.
        let slots: Vec<u32> = (0..700).filter(|_| next(3) != 0).map(|slot| slot * 37).collect();
        let shift = next(5);
        let found: Vec<Option<Picked<u32>>> = slots
            .iter()
            .map(|&slot| match next(12) {
                0 | 1 => None,
                kind => {
                    // As the title moves its views to other slots: what
                    // a slot gets, another had.
                    let id = u64::from(slot) / 37 + shift;
                    let from = (id * 7919 % 90) << 18;
                    let len = [0, 64, 1 << 12, 1 << 20, 3 << 20, 20 << 20, 300 << 20][(id % 7) as usize];
                    let copy = (kind != 2).then(|| (copies[(id % 40) as usize].clone(), from, from + len));
                    let entry = (id % 3 != 0).then_some((id % 50) as u32);
                    Some(Picked { copy, watch: (from, from + len), entry })
                }
            })
            .collect();
        for part in &mut picks.parts() {
            part.keep(&slots, &found);
        }
        for (slot, found) in slots.into_iter().zip(found) {
            match found {
                None => drop(plain.remove(&slot)),
                Some(now) => drop(plain.insert(slot, now)),
            }
        }
        let mut kept: Vec<u32> = picks.watches.slots().collect();
        kept.sort_unstable();
        assert!(kept.iter().eq(plain.keys()), "round {round}");
        let entries: std::collections::BTreeSet<_> =
            plain.iter().filter_map(|(&slot, p)| Some((p.entry?, slot))).collect();
        assert_eq!(pairs(&picks), entries, "round {round}");
        let reads = plain.values().filter(|p| p.copy.is_some()).count();
        assert_eq!(picks.spans.views() as usize, reads);
        assert_eq!(snap_sorted(&mut picks), expected_from_slots(&picks));
        for (&slot, p) in &plain {
            let got = picks.get(slot).unwrap();
            assert_eq!((got.watch, got.entry), (p.watch, p.entry));
            let plain = |p: &Picked<u32>| p.copy.as_ref().map(|(c, from, to)| (**c, *from, *to));
            assert_eq!(plain(&got), plain(p));
        }
        for most in [1, 2, 9, 60] {
            let ranges = (0..most).map(|_| {
                let from = next(100 << 18);
                (from, from + [1, 4096, 1 << 20, 50 << 20][next(if most > 9 { 2 } else { 4 }) as usize])
            });
            let changes = joined(ranges.collect());
            let mut found = Vec::new();
            picks.watches.meeting(&changes, &mut found);
            found.sort_unstable();
            let meet = |w: (u64, u64)| w.0 < w.1 && changes.iter().any(|c| w.0 < c.1 && c.0 < w.1);
            let want: Vec<u32> = plain.iter().filter(|(_, p)| meet(p.watch)).map(|(&slot, _)| slot).collect();
            assert_eq!(found, want, "round {round}: {changes:x?}");
        }
    }
}

/// `LARP_HEAP_HELD_SNAP` (adapted from larp-more-better v0.6.3,
/// GPL-3.0-or-later): the split is the per-pass classification of the
/// published spans, shared until the span set changes.
#[test]
fn held_split_matches_classification_and_is_shared_until_spans_change() {
    let kind = |copy: &u32| match copy % 3 {
        0 => HoldKind::Held { note: false },
        1 => HoldKind::Held { note: true },
        _ => HoldKind::Refreshed,
    };
    let mut picks = Picks::<u32>::default();
    let copies: Vec<Arc<u32>> = (0..9u32).map(Arc::new).collect();
    for (slot, copy) in copies.iter().enumerate() {
        let from = slot as u64 * 0x100;
        picks.update(
            slot as u32,
            Some(Picked { copy: Some((copy.clone(), from, from + 0x80)), watch: (from, from + 0x80), entry: None }),
        );
    }
    let check = |picks: &mut Picks<u32>, split: &HeldSplit<u32>| {
        let spans = picks.spans.published();
        let mut held: Vec<_> = split.held.iter().map(|(c, f, t, n)| (**c, *f, *t, *n)).collect();
        let mut refreshed: Vec<_> = split.refreshed.iter().map(|(c, f, t)| (**c, *f, *t)).collect();
        let mut want_held = Vec::new();
        let mut want_refreshed = Vec::new();
        for (c, f, t) in spans.iter() {
            match kind(c) {
                HoldKind::Held { note } => want_held.push((**c, *f, *t, note)),
                HoldKind::Refreshed => want_refreshed.push((**c, *f, *t)),
            }
        }
        for v in [&mut held, &mut want_held] {
            v.sort_unstable();
        }
        refreshed.sort_unstable();
        want_refreshed.sort_unstable();
        assert_eq!(held, want_held);
        assert_eq!(refreshed, want_refreshed);
    };
    let first = picks.spans.held_split(kind);
    check(&mut picks, &first);
    assert_eq!(first.held.len() + first.refreshed.len(), 9);
    // No change: the same snapshot.
    assert!(Arc::ptr_eq(&first, &picks.spans.held_split(kind)));
    // An interior change of a span leaves the set as it was.
    picks.update(20, Some(Picked { copy: Some((copies[0].clone(), 0x10, 0x20)), watch: (0x10, 0x20), entry: None }));
    assert!(Arc::ptr_eq(&first, &picks.spans.held_split(kind)));
    // A copy gone: a new snapshot, and the old one's readers keep theirs.
    picks.update(4, None);
    let second = picks.spans.held_split(kind);
    assert!(!Arc::ptr_eq(&first, &second));
    assert_eq!(first.held.len() + first.refreshed.len(), 9);
    assert_eq!(second.held.len() + second.refreshed.len(), 8);
    check(&mut picks, &second);
    // An outer endpoint moved: a new snapshot with the new span.
    picks.update(21, Some(Picked { copy: Some((copies[2].clone(), 0x180, 0x400)), watch: (0x180, 0x400), entry: None }));
    let third = picks.spans.held_split(kind);
    assert!(!Arc::ptr_eq(&second, &third));
    check(&mut picks, &third);
    assert!(third.refreshed.iter().any(|(c, f, t)| **c == 2 && *f == 0x180 && *t == 0x400));
}

#[test]
fn heap_pass_settings_turn_off_only_when_asked() {
    assert!(!setting_off(None));
    assert!(!setting_off(Some("1")));
    assert!(!setting_off(Some("on")));
    for off in ["0", "off", " OFF ", "false", "no"] {
        assert!(setting_off(Some(off)), "{off}");
    }
}

#[test]
fn invalidating_spans_releases_the_cache_reference_but_preserves_active_readers() {
    let mut picks = Picks::<u32>::default();
    let copy = Arc::new(1);
    let weak = Arc::downgrade(&copy);
    picks.update(0, Some(Picked { copy: Some((copy, 10, 20)), watch: (10, 20), entry: None }));

    let reader = picks.spans.published();
    picks.update(0, None);
    assert!(picks.spans.published().is_empty());
    assert_eq!(*reader[0].0, 1);
    drop(reader);
    assert_eq!(weak.strong_count(), 0, "the invalidated cache still owns the removed copy");
}

#[test]
fn parallel_heap_pass_toggle_and_trace_ms_parsing() {
    use super::{parse_heap_pass_trace_us, parse_parallel_heap_pass};
    assert!(parse_parallel_heap_pass(None));
    assert!(parse_parallel_heap_pass(Some("")));
    assert!(parse_parallel_heap_pass(Some("1")));
    assert!(parse_parallel_heap_pass(Some("on")));
    assert!(parse_parallel_heap_pass(Some("true")));
    for off in ["0", "off", " OFF ", "false", "NO", " no "] {
        assert!(!parse_parallel_heap_pass(Some(off)), "{off}");
    }

    assert_eq!(parse_heap_pass_trace_us(None), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("0")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("-5")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("NaN")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("inf")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("bad")), 0);
    assert_eq!(parse_heap_pass_trace_us(Some("5")), 5_000);
    assert_eq!(parse_heap_pass_trace_us(Some(" 2.5 ")), 2_500);
}

#[test]
fn heap_pass_pool_matches_serial_across_sizes_epochs_and_concurrency() {
    use super::{HEAP_PASS_CHUNK, HeapPassPool};
    let pool = HeapPassPool::new(4);
    let compute = |epoch: usize, i: usize| -> u64 {
        ((epoch as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
    };
    for &len in &[0usize, 1, 63, 64, 192, 5_000] {
        let mut out = vec![u64::MAX; len];
        for epoch in 0..5 {
            let worked = pool.map_chunks(
                len,
                HEAP_PASS_CHUNK,
                &mut out,
                || epoch,
                |idx, ep| compute(*ep, idx),
            );
            let expected: Vec<u64> = (0..len).map(|i| compute(epoch, i)).collect();
            assert_eq!(out, expected, "len={len} epoch={epoch}");
            if len > HEAP_PASS_CHUNK {
                assert!(worked, "expected worker participation for len={len}");
            } else {
                assert!(!worked, "expected inline run for len={len}");
            }
        }
    }
    // Concurrent callers serialize cleanly on `dispatch` without losing or mixing results.
    std::thread::scope(|scope| {
        let pool_ref = &pool;
        let handles: Vec<_> = (0..6usize)
            .map(|caller| {
                scope.spawn(move || {
                    for round in 0..8usize {
                        let len = 192 + caller * 73 + round * 17;
                        let mut out = vec![0u64; len];
                        let tag = caller * 100 + round;
                        let worked = pool_ref.map_chunks(
                            len,
                            HEAP_PASS_CHUNK,
                            &mut out,
                            || tag,
                            |idx, t| compute(*t, idx),
                        );
                        assert!(worked);
                        for (idx, &val) in out.iter().enumerate() {
                            assert_eq!(val, compute(tag, idx), "caller={caller} round={round} idx={idx}");
                        }
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
    pool.shutdown();
}

#[test]
fn a_thread_waiting_for_the_heap_pass_takes_chunks_of_it() {
    use super::{HEAP_PASS_CHUNK, HeapPassPool};
    use std::sync::atomic::{AtomicBool, Ordering};
    let pool = HeapPassPool::new(1);
    // Nothing runs and nothing will: it gives up. A finished pass: at once.
    assert!(!pool.help(|| false));
    assert!(!pool.help(|| true));
    let (done, helped) = (AtomicBool::new(false), AtomicBool::new(false));
    std::thread::scope(|scope| {
        // One waits before the job starts, and finds it when it does.
        let early = scope.spawn(|| {
            let me = std::thread::current().id();
            (me, pool.help(|| done.load(Ordering::Acquire)))
        });
        while pool.helpers.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }
        let mut out = vec![(0usize, std::thread::current().id()); HEAP_PASS_CHUNK * 64];
        pool.map_chunks(out.len(), HEAP_PASS_CHUNK, &mut out, || (), |idx, ()| {
            if idx % HEAP_PASS_CHUNK == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            (idx + 1, std::thread::current().id())
        });
        done.store(true, Ordering::Release);
        let (helper, joined) = early.join().unwrap();
        assert!(out.iter().enumerate().all(|(i, &(n, _))| n == i + 1));
        assert!(joined);
        helped.store(out.iter().any(|&(_, by)| by == helper), Ordering::Relaxed);
    });
    assert!(helped.load(Ordering::Relaxed), "the helper took no chunk");
    // The pool runs its next job as before.
    let mut after = vec![0usize; 256];
    assert!(pool.map_chunks(after.len(), HEAP_PASS_CHUNK, &mut after, || (), |idx, ()| idx * 2));
    assert_eq!(after, (0..256).map(|i| i * 2).collect::<Vec<_>>());
    pool.shutdown();
}

#[test]
fn heap_pass_pool_recovers_cleanly_after_worker_panic() {
    use super::{HEAP_PASS_CHUNK, HeapPassPool};
    let pool = HeapPassPool::new(4);
    let mut out = vec![0usize; 512];
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.map_chunks(
            out.len(),
            HEAP_PASS_CHUNK,
            &mut out,
            || (),
            |idx, ()| {
                if idx == 300 {
                    panic!("intentional chunk panic");
                }
                idx + 1
            },
        );
    }));
    assert!(panicked.is_err());
    let mut after = vec![0usize; 256];
    let worked = pool.map_chunks(after.len(), HEAP_PASS_CHUNK, &mut after, || (), |idx, ()| idx * 3);
    assert!(worked);
    assert_eq!(after, (0..256).map(|i| i * 3).collect::<Vec<_>>());
    pool.shutdown();
}

#[test]
fn picks_update_inplace_preserves_span_watch_and_entry_invariants() {
    let mut fast = Picks::<u32>::default();
    let mut slow = Picks::<u32>::default();
    let copies: Vec<Arc<u32>> = (0..4u32).map(Arc::new).collect();

    // Same copy with shifted range, changed watch, and changed entry must
    // preserve `Arc` identity of `published_spans` for interior shifts and
    // match `replace_always` exactly on every step.
    let init = Picked { copy: Some((copies[0].clone(), 100, 500)), watch: (100, 500), entry: Some(1) };
    fast.update(0, Some(Picked { copy: init.copy.clone(), ..init }));
    slow.replace_always(0, Some(init));
    let outer = fast.spans.published();

    // Same copy & range, only entry and watch change.
    let step1 = Picked { copy: Some((copies[0].clone(), 100, 500)), watch: (64, 512), entry: Some(2) };
    fast.update(0, Some(Picked { copy: step1.copy.clone(), ..step1 }));
    slow.replace_always(0, Some(step1));
    assert!(Arc::ptr_eq(&outer, &fast.spans.published()));
    assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow));
    assert_eq!(pairs(&fast), pairs(&slow));
    assert_eq!(fast.spans.views(), slow.spans.views());
    assert_eq!(watches(&fast), [(64, 512)]);

    // Same copy, add second slot spanning [100, 500] so shifting slot 0
    // inward to [200, 400] keeps `outer` intact.
    let slot1 = Picked { copy: Some((copies[0].clone(), 100, 500)), watch: (100, 500), entry: Some(3) };
    fast.update(1, Some(Picked { copy: slot1.copy.clone(), ..slot1 }));
    slow.replace_always(1, Some(slot1));
    let outer = fast.spans.published();

    let step2 = Picked { copy: Some((copies[0].clone(), 200, 400)), watch: (64, 512), entry: None };
    fast.update(0, Some(Picked { copy: step2.copy.clone(), ..step2 }));
    slow.replace_always(0, Some(step2));
    assert!(Arc::ptr_eq(&outer, &fast.spans.published()));
    assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow));
    assert_eq!(pairs(&fast), pairs(&slow));
    assert_eq!(fast.spans.views(), slow.spans.views());

    // Same copy, shift slot 1 past outer bounds -> invalidates cache and updates min/max.
    let step3 = Picked { copy: Some((copies[0].clone(), 50, 600)), watch: (50, 600), entry: Some(3) };
    fast.update(1, Some(Picked { copy: step3.copy.clone(), ..step3 }));
    slow.replace_always(1, Some(step3));
    assert!(!Arc::ptr_eq(&outer, &fast.spans.published()));
    assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow));
    assert_eq!(fast.spans.views(), slow.spans.views());

    // Same copy, contract unique outer bounds -> updates min/max to slot 0's [200, 400].
    let step4 = Picked { copy: Some((copies[0].clone(), 250, 350)), watch: (250, 350), entry: Some(4) };
    fast.update(1, Some(Picked { copy: step4.copy.clone(), ..step4 }));
    slow.replace_always(1, Some(step4));
    assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow));
    assert_eq!(snap_sorted(&mut fast), vec![(0, 200, 400)]);
    assert_eq!(pairs(&fast), pairs(&slow));

    // Switch copy, drop to copy=None, and delete -> exact parity.
    let mut state: u64 = 0xfeed_face_cafe_babe;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        state >> 32
    };
    for _ in 0..2_000 {
        let slot = (next() % 32) as u32;
        let op = next() % 6;
        let pick = match op {
            0 => None,
            1 => Some(Picked { copy: None, watch: (0x100, 0x200), entry: (next() % 2 == 0).then_some(slot % 8) }),
            _ => {
                let c = &copies[(next() % copies.len() as u64) as usize];
                let from = (next() % 12) * 32;
                let len = ((next() % 12) + 1) * 32;
                let w_from = (next() % 12) * 32;
                let w_len = ((next() % 12) + 1) * 32;
                Some(Picked {
                    copy: Some((c.clone(), from, from + len)),
                    watch: (w_from, w_from + w_len),
                    entry: (next() % 2 == 0).then_some(slot % 8),
                })
            }
        };
        fast.update(slot, pick.as_ref().map(|p| Picked { copy: p.copy.clone(), ..*p }));
        slow.replace_always(slot, pick);
        assert_eq!(snap_sorted(&mut fast), snap_sorted(&mut slow));
        assert_eq!(fast.spans.views(), slow.spans.views());
        assert_eq!(pairs(&fast), pairs(&slow));
        let [mut a, mut b] = [watches(&fast), watches(&slow)];
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
    }
}
