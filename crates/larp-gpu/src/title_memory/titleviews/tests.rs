use super::*;
use std::sync::Barrier;

/// Maps `[at, at + len)` as a view of `section` from `offset`, as
/// [`title_memory_view`] does, without telling the write guards.
fn map(at: usize, len: usize, section: usize, offset: u64) {
    let mut v = views_write();
    if v.insert_view(at, len, section, offset).0 {
        SHOWN.publish(&v.spans);
    }
    HAS_VIEWS.store(!v.views.is_empty(), Release);
}

/// What [`aliases_of_range`] gives, as the blocks' own answers would.
fn by_block(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
    (at / ALIAS_BLOCK..(at + len).div_ceil(ALIAS_BLOCK))
        .flat_map(|b| {
            let aliases = aliases_of_block(b * ALIAS_BLOCK);
            if aliases.len() < fewer_than {
                aliases
            } else {
                Vec::new()
            }
        })
        .collect()
}

fn by_range(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
    let mut out = Vec::new();
    aliases_of_range(at, len, fewer_than, |a| out.push(a));
    out
}

#[test]
fn a_range_gives_what_its_blocks_give() {
    let (section, base) = (0x5ec7_1001, 0x7400_0000_0000);
    let b = ALIAS_BLOCK;
    // Two views of 8 blocks, the second an alias of the first's last 4
    // and 4 blocks of their own; a third view at an unaligned address;
    // and a hole between the views.
    map(base, 8 * b, section, 0);
    map(base + 16 * b, 8 * b, section, 4 * b as u64);
    map(base + 30 * b + 0x1000, 2 * b, section, 0);
    // A block shown at 5 other addresses: listed under 6, not under 5.
    for i in 0..5 {
        map(base + (40 + i) * b, b, section, 2 * b as u64);
    }
    for (at, len) in [
        (base, 8 * b),
        (base + 16 * b, 8 * b),
        (base + 4 * b + 0x10, 20 * b),
        (base, 46 * b),
        (base + 29 * b, 3 * b),
    ] {
        for fewer_than in [5, 6, 64] {
            assert_eq!(
                by_range(at, len, fewer_than),
                by_block(at, len, fewer_than),
                "at {at:#x} len {len:#x} under {fewer_than}"
            );
        }
    }
    // The second view's first 4 blocks show the first view's last 4.
    assert_eq!(
        by_range(base + 16 * b, 4 * b, 64),
        (4..8).map(|i| base + i * b).collect::<Vec<_>>()
    );
}

#[test]
fn a_range_no_view_holds_has_no_aliases() {
    assert!(by_range(0x7500_0000_0000, 8 * ALIAS_BLOCK, 64).is_empty());
}

#[test]
fn cuts_joins_and_address_reuse_match_a_page_grid() {
    use std::ops::Range;

    const BASE: usize = 0x7700_0000_0000;
    const BLOCKS: usize = 32;
    let (a, b) = (0x5ec7_1003, 0x5ec7_1004);
    let address = |i: usize| BASE + i * ALIAS_BLOCK;
    let mut mapped: Vec<(Range<usize>, usize, usize)> = Vec::new();
    let mut step = 0;
    let mut update = |range: Range<usize>, source: Option<(usize, usize)>| {
        step += 1;
        let at = address(range.start);
        let len = range.len() * ALIAS_BLOCK;
        if let Some((section, offset)) = source {
            map(at, len, section, (offset * ALIAS_BLOCK) as u64);
            mapped.retain(|(r, ..)| r.start != range.start);
            mapped.push((range, section, offset));
        } else {
            views_gone(at, len);
            // Even a partial cut retires the whole view until xmem
            // announces the surviving pieces separately.
            mapped.retain(|(r, ..)| r.end <= range.start || r.start >= range.end);
        }

        // Rebuild from scratch, without either of the two indexes.
        let mut pages = [None; BLOCKS];
        for (r, section, offset) in &mapped {
            for (delta, i) in r.clone().enumerate() {
                assert!(pages[i].replace((*section, *offset + delta)).is_none());
            }
        }
        let mut expected = Vec::new();
        for (i, &key) in pages.iter().enumerate() {
            let mut covered = true;
            for (j, page) in pages.iter().enumerate().skip(i) {
                covered &= page.is_some();
                assert_eq!(
                    shown(address(i), address(j + 1) - address(i)),
                    covered,
                    "step {step}, blocks {i}..={j}"
                );
            }
            let aliases: Vec<_> = (0..BLOCKS)
                .filter(|&j| j != i && key.is_some() && pages[j] == key)
                .map(address)
                .collect();
            assert_eq!(
                aliases_of_block(address(i)),
                aliases,
                "step {step}, block {i}"
            );
            expected.extend(aliases);
        }
        assert_eq!(
            by_range(BASE, BLOCKS * ALIAS_BLOCK, BLOCKS),
            expected,
            "step {step}"
        );
    };

    // Keep both sources visible so stale reverse entries are observable
    // even when the middle is empty. Insert enough scattered views to
    // exercise more than one tree node, then retire them in one sweep.
    update(0..8, Some((a, 0)));
    update(24..32, Some((b, 0)));
    for i in 0..16 {
        let start = 8 + (i * 5) % 16;
        update(start..start + 1, Some((if i < 8 { a } else { b }, i % 8)));
    }
    update(8..24, None);
    update(8..16, Some((a, 0)));
    for source in [(a, 2), (b, 2), (a, 3), (b, 3)] {
        update(10..13, None);
        update(8..10, Some((a, 0)));
        update(13..16, Some((a, 5)));
        update(10..13, Some(source));
        update(10..13, None);
        update(10..13, None);
        // xmem lifts both neighbours before publishing the joined view.
        update(8..10, None);
        update(13..16, None);
        update(8..16, Some((a, 0)));
    }
    // A shorter replacement at the same base must drop the old tail.
    update(8..11, Some((b, 4)));
    update(0..BLOCKS, None);
}

/// Not a check: how long the views of a frame reset take to look up, by
/// block and by range (`cargo test --release -p larp-gpu -- --ignored
/// --nocapture titleviews`). The shape measured in game: about 28,000
/// views, most of 5 to 33 or more blocks, most blocks shown at a few
/// other addresses.
#[test]
#[ignore]
fn time_a_frame_reset_of_views() {
    let (section, base) = (0x5ec7_1002, 0x7600_0000_0000);
    let b = ALIAS_BLOCK;
    let (views_n, blocks, shown_at) = (28_000usize, 24usize, 4usize);
    let mut ranges = Vec::new();
    for i in 0..views_n {
        let at = base + i * (blocks + 1) * b;
        // Every `shown_at` views show the same bytes.
        map(
            at,
            blocks * b,
            section,
            ((i / shown_at) * blocks * b) as u64,
        );
        ranges.push(at);
    }
    let t = std::time::Instant::now();
    let mut n = 0;
    for &at in &ranges {
        n += by_block(at, blocks * b, 64).len();
    }
    let old = t.elapsed();
    let t = std::time::Instant::now();
    let mut m = 0;
    for &at in &ranges {
        aliases_of_range(at, blocks * b, 64, |_| m += 1);
    }
    let new = t.elapsed();
    assert_eq!(n, m);
    println!(
        "{views_n} views of {blocks} blocks, each shown at {shown_at} addresses: by block {old:?}, by range {new:?} ({n} aliases)"
    );
}

#[test]
fn overlapping_size_classes_duplicates_and_retirement() {
    let mut v = Views::new();
    let b = ALIAS_BLOCK;
    let sec = 17;
    // A long view reaches the queried block behind several shorter
    // views. Two have identical offsets. One ends just before it.
    assert!(!v.insert_view(b, 63 * b, sec, 0).1);
    for (base, len, off) in [
        (80, 2, 61),
        (90, 3, 60),
        (100, 1, 62),
        (110, 1, 62),
        (120, 1, 61),
    ] {
        assert!(v.insert_view(base * b, len * b, sec, (off * b) as u64).1);
    }
    assert!(!v.insert_view(130 * b, b, sec, (63 * b) as u64).1);
    assert_eq!(
        v.aliases_of_block(63 * b),
        [81 * b, 92 * b, 100 * b, 110 * b]
    );
    assert_eq!(
        v.aliases_of_block(110 * b),
        [63 * b, 81 * b, 92 * b, 100 * b]
    );
    let mut got = Vec::new();
    v.aliases_of_range(61 * b, 3 * b, 4, |a| got.push(a));
    assert_eq!(got, [90 * b, 80 * b, 91 * b, 120 * b]);
    assert!(!v.remove_views(63 * b, 0));
    assert!(v.remove_views(81 * b + 1, 1));
    assert!(!v.contains_span(80 * b, 80 * b + 1));
    assert_eq!(v.insert_view(100 * b, b, sec + 1, 0), (false, false));
    assert_eq!(v.aliases_of_block(63 * b), [92 * b, 110 * b]);
    assert!(v.remove_views(b, 130 * b));
    assert!(v.by_section.is_empty() && v.spans.is_empty());
}

#[test]
fn partial_views_keep_guard_notifications_and_match_scalar_aliases() {
    let mut v = Views::new();
    let b = ALIAS_BLOCK;
    assert!(v.insert_view(b, b + 1, 1, 0).1);
    assert!(v.insert_view(4 * b, b, 1, b as u64).1);
    assert!(v.insert_view(6 * b + 4096, b, 1, 4096).1);
    assert_eq!(v.aliases_of_block(2 * b), [4 * b]);
    assert_eq!(v.aliases_of_block(7 * b), [4 * b]);
    let mut got = Vec::new();
    v.aliases_of_range(b, 7 * b, 2, |a| got.push(a));
    assert_eq!(got, [4 * b, 4 * b]);
    v.remove_views(b, 2 * b);
    v.remove_views(6 * b, 2 * b);
    assert!(!v.insert_view(b, b, 1, 0).1);
}

#[test]
fn fragmented_snapshot_falls_back_then_recovers() {
    let mut v = Views::new();
    let cache = ShownCache::new();
    let b = ALIAS_BLOCK;
    for i in 0..=SHOWN_INLINE {
        v.insert_view(2 * i * b, b, i, 0);
    }
    cache.publish(&v.spans);
    assert_eq!(cache.try_contains(0, b), None);
    assert!(v.contains_span(0, b));
    assert!(!v.contains_span(0, b + 1));
    v.insert_view(b, b, 99, 0);
    cache.publish(&v.spans);
    assert_eq!(cache.try_contains(0, 3 * b), Some(true));
    assert_eq!(cache.try_contains(0, 3 * b + 1), Some(false));
    assert_eq!(
        cache.try_contains(2 * SHOWN_INLINE * b, (2 * SHOWN_INLINE + 1) * b),
        Some(true)
    );
    assert!(!shown(usize::MAX - 1, 2));
    assert!(!shown(usize::MAX, 0));
}

#[test]
fn concurrent_publications_never_bridge_a_gap_or_lose_a_migrating_span() {
    // In A the last range lives in slot 1, in B in slot 0. A torn
    // start from A and end from B could cover the gap in both.
    let a = BTreeMap::from([(0, 4), (8, 12)]);
    let b = BTreeMap::from([(6, 10)]);
    let overflow = (0..=SHOWN_INLINE)
        .map(|i| (16 + i * 2, 17 + i * 2))
        .chain([(6, 10)])
        .collect::<BTreeMap<_, _>>();
    let cache = ShownCache::new();
    cache.publish(&a);
    let spans = RwLock::new(&a);
    let start = Barrier::new(6);
    let check = |at: usize, end: usize| {
        cache.try_contains(at, end).unwrap_or_else(|| {
            spans
                .read()
                .unwrap()
                .range(..=at)
                .next_back()
                .is_some_and(|(_, &e)| end <= e)
        })
    };
    std::thread::scope(|s| {
        for phase in 0..2 {
            let (start, spans, cache, a, b, overflow) =
                (&start, &spans, &cache, &a, &b, &overflow);
            s.spawn(move || {
                start.wait();
                for i in 0..2000 {
                    let mut current = spans.write().unwrap();
                    *current = match (i + phase) % 16 {
                        0 => overflow,
                        n if n % 2 == 0 => a,
                        _ => b,
                    };
                    cache.publish(&current);
                }
            });
        }
        for _ in 0..4 {
            s.spawn(|| {
                start.wait();
                for _ in 0..5000 {
                    assert!(!check(4, 6));
                    assert!(!check(2, 8));
                    assert!(check(8, 10));
                }
            });
        }
    });
}
