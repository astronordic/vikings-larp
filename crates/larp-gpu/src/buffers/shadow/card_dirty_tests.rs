use super::*;

#[test]
fn merge_scratch_keeps_cpu_bytes_between_gpu_writes_and_reuses_storage() {
    let old = [0u8; 80];
    let mut gpu = old;
    gpu[7] = 1;
    gpu[72] = 2;
    let mut title = Scratch::take(&MERGE_BYTES);
    let mut runs = Scratch::take(&MERGE_RUNS);
    let from = back_piece(&mut gpu, &old, &mut title, &mut runs, |first, dst| {
        assert_eq!(first, 7);
        dst.fill(3);
        let mut nested = Scratch::take(&MERGE_BYTES);
        nested.resize(200, 5);
        true
    });
    assert_eq!(from, Some(7));
    assert_eq!(runs.as_slice(), [(0, 1), (65, 1)]);
    assert_eq!((gpu[7], gpu[72]), (1, 2));
    assert!(gpu[8..72].iter().all(|&byte| byte == 3));
    let allocation = (title.as_ptr(), runs.as_ptr());
    drop((title, runs));
    let title = Scratch::take(&MERGE_BYTES);
    let runs = Scratch::take(&MERGE_RUNS);
    assert!(title.is_empty() && runs.is_empty());
    assert_eq!((title.as_ptr(), runs.as_ptr()), allocation);
}

#[test]
fn dirty_pages_match_a_clipped_scan_for_every_mask() {
    const BASE: usize = 5 * PAGE;
    let (from, to) = (BASE + 17, BASE + PAGE - 29);
    let mut reference = Vec::new();
    for mask in 0..=u16::MAX {
        let mut runs = Runs::new();
        push_dirty_pages(&mut runs, 5, mask, from, to);
        assert!(!runs.spilled());
        reference.clear();
        for i in 0..16 {
            if mask & (1 << i) != 0 {
                reference.push(((BASE + i * 4096).max(from), (BASE + (i + 1) * 4096).min(to)));
            }
        }
        reference = joined(reference);
        assert_eq!(runs.as_slice(), reference, "mask {mask:#06x}");
    }
    let mut runs = Runs::new();
    push_dirty_pages(&mut runs, 5, 0xc000, BASE, BASE + 2 * PAGE);
    push_dirty_pages(&mut runs, 6, 3, BASE, BASE + 2 * PAGE);
    assert_eq!(runs.as_slice(), [(BASE + PAGE - 8192, BASE + PAGE + 8192)]);
}

#[test]
fn dirty_tail_and_gaps_preserve_every_hole_in_any_order() {
    let mut seed = 13u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as usize
    };
    for count in 0..96 {
        let mut all = Vec::new();
        let mut dirty = Vec::new();
        for _ in 0..count {
            let a = next() % 256;
            let b = a + 1 + next() % 12;
            all.push((a, b));
            append_dirty(&mut dirty, a, b);
        }
        assert_eq!(joined(dirty), joined(all.clone()));
        let mut gaps = Runs::from_slice(&all);
        gaps_in_place(13, 244, &mut gaps);
        assert_eq!(gaps.as_slice(), outside(13, 244, all));
    }
    let mut dirty = vec![(0, 2), (4, 8), (10, 12)];
    append_dirty(&mut dirty, 2, 10);
    assert_eq!(dirty, [(0, 12)]);
}

#[test]
fn streaming_differences_are_exact_across_chunk_edges_and_tails() {
    let was = [0u8; 141];
    let now: [_; 149] = std::array::from_fn(|i| u8::from(matches!(i, 0 | 31..=33 | 64..=128 | 140..)));
    for len in 0..=now.len() {
        let n = len.min(was.len());
        let runs: Runs = changed_runs(&now[..len], &was).collect();
        assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0));
        let mut replayed = was;
        for (at, bytes) in runs {
            assert!(bytes > 0 && at + bytes <= n);
            assert!(now[at..at + bytes].iter().all(|&v| v != 0));
            replayed[at..at + bytes].copy_from_slice(&now[at..at + bytes]);
        }
        assert_eq!(&replayed[..n], &now[..n]);
    }
}

#[test]
fn pruning_sent_ranges_needs_no_dirty_lock() {
    let dirty = Mutex::new(Vec::new());
    let _held = dirty.lock().unwrap();
    let sent = Mutex::new(vec![(0, 4, 8), (4, 9, 9)]);
    let active = AtomicUsize::new(1);
    assert!(take_card_dirty(&dirty, &AtomicBool::new(false), &sent, &AtomicBool::new(true), &active, 8, 10).is_empty());
    assert_eq!(*sent.lock().unwrap(), [(4, 9, 9)]);
    assert_eq!(active.load(Ordering::Acquire), 1);
}

fn note_carded_in<T>(carded: &Mutex<Vec<std::sync::Weak<T>>>, shadow: &Arc<T>) {
    let mut carded = carded.lock().unwrap_or_else(|e| e.into_inner());
    carded.retain(|weak| weak.strong_count() > 0);
    carded.push(Arc::downgrade(shadow));
}

fn card_dirty_from<T>(
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    mut take: impl FnMut(&T) -> Vec<(usize, usize)>,
) -> Vec<(Arc<T>, Vec<(usize, usize)>)> {
    let carded = carded.lock().unwrap_or_else(|e| e.into_inner());
    carded
        .iter()
        .filter_map(|weak| weak.upgrade())
        .map(|shadow| {
            let ranges = take(&shadow);
            (shadow, ranges)
        })
        .filter(|(_, ranges)| !ranges.is_empty())
        .collect()
}

#[test]
fn take_card_dirty_tracks_dirty_sent_and_active_counter_lifecycle() {
    let dirty = Mutex::new(Vec::new());
    let has_dirty = AtomicBool::new(false);
    let sent = Mutex::new(Vec::new());
    let has_sent = AtomicBool::new(false);
    let active_sent = AtomicUsize::new(0);

    // Idle fast path: neither hint set -> returns empty and leaves counter 0.
    assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 1).is_empty());
    assert_eq!(active_sent.load(Ordering::Acquire), 0);

    // Mark dirty -> drains ranges, moves them to `sent` stamped with sent_as=5,
    // clears `has_dirty`, sets `has_sent`, and increments `active_sent` once.
    dirty.lock().unwrap().push((0, 64));
    dirty.lock().unwrap().push((128, 256));
    has_dirty.store(true, Ordering::Release);

    let drained = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 5);
    assert_eq!(drained, vec![(0, 64), (128, 256)]);
    assert!(!has_dirty.load(Ordering::Acquire));
    assert!(has_sent.load(Ordering::Acquire));
    assert_eq!(active_sent.load(Ordering::Acquire), 1);

    // Second dirty while `has_sent` is already true must NOT double-increment `active_sent`.
    dirty.lock().unwrap().push((256, 320));
    has_dirty.store(true, Ordering::Release);
    let drained2 = take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 4, 6);
    assert_eq!(drained2, vec![(256, 320)]);
    assert!(has_sent.load(Ordering::Acquire));
    assert_eq!(active_sent.load(Ordering::Acquire), 1);

    // Fetch advances to 5: entries at sent_as=5 expire, sent_as=6 remains -> active_sent stays 1.
    assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 5, 7).is_empty());
    assert_eq!(sent.lock().unwrap().len(), 1);
    assert!(has_sent.load(Ordering::Acquire));
    assert_eq!(active_sent.load(Ordering::Acquire), 1);

    // Fetch advances to 6: all `sent` entries expire -> clears `has_sent` and decrements back to 0.
    assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 6, 8).is_empty());
    assert!(sent.lock().unwrap().is_empty());
    assert!(!has_sent.load(Ordering::Acquire));
    assert_eq!(active_sent.load(Ordering::Acquire), 0);
}

/// [`card_sweep_pending`] answers as [`card_sweep_due`] does in every
/// state of the two hints, and never takes `any_dirty`: when it says
/// false, a sweep then finds nothing and leaves every hint as it was, so
/// skipping that sweep changes nothing; a range marked after it is still
/// noted for the next one.
#[test]
fn card_sweep_pending_agrees_with_sweep_due_and_takes_nothing() {
    for (dirty, sent) in [(false, 0), (true, 0), (false, 1), (true, 2)] {
        let any_dirty = AtomicBool::new(dirty);
        let active_sent = AtomicUsize::new(sent);
        let pending = card_sweep_pending(&any_dirty, &active_sent);
        assert_eq!(pending, dirty || sent != 0);
        // The test alone takes nothing, however often it is asked.
        assert_eq!(card_sweep_pending(&any_dirty, &active_sent), pending);
        assert_eq!(any_dirty.load(Ordering::Acquire), dirty);
        assert_eq!(active_sent.load(Ordering::Acquire), sent);
        // The sweep that would follow agrees, and only it clears the hint.
        assert_eq!(card_sweep_due(&any_dirty, &active_sent), pending);
        assert!(!any_dirty.load(Ordering::Acquire));
        assert_eq!(active_sent.load(Ordering::Acquire), sent);
    }

    // Clean: the skipped sweep would have found and changed nothing.
    let dirty = Mutex::new(Vec::new());
    let has_dirty = AtomicBool::new(false);
    let sent = Mutex::new(Vec::new());
    let has_sent = AtomicBool::new(false);
    let any_dirty = AtomicBool::new(false);
    let active_sent = AtomicUsize::new(0);
    assert!(!card_sweep_pending(&any_dirty, &active_sent));
    assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 1).is_empty());
    assert!(!has_dirty.load(Ordering::Acquire) && !has_sent.load(Ordering::Acquire));
    assert_eq!(active_sent.load(Ordering::Acquire), 0);

    // A mark after the skipped test is pending for the next sweep, and
    // taken by it.
    mark_card_dirty(&dirty, &has_dirty, &any_dirty, 0, 64);
    assert!(card_sweep_pending(&any_dirty, &active_sent));
    assert!(card_sweep_due(&any_dirty, &active_sent));
    assert_eq!(
        take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 0, 2),
        vec![(0, 64)]
    );
    // Sent but not yet merged: still pending with `any_dirty` clear.
    assert!(!any_dirty.load(Ordering::Acquire));
    assert!(card_sweep_pending(&any_dirty, &active_sent));
    // Merged: nothing pending again.
    assert!(take_card_dirty(&dirty, &has_dirty, &sent, &has_sent, &active_sent, 2, 3).is_empty());
    assert!(!card_sweep_pending(&any_dirty, &active_sent));
}

/// Writers on several threads mark disjoint ranges of several cards
/// ([`mark_card_dirty`], as `Shadow::card_changed`) while a sweeper runs
/// [`card_dirty`]'s steps ([`card_sweep_due`], then per-card
/// [`take_card_dirty`]) as often as it can. With one more sweep after the
/// writers are done, every range marked was taken exactly once: none was
/// left behind a hint cleared under it, none taken twice. When the fetches
/// catch up, the sent notes go and the counter with them.
#[test]
fn concurrent_marks_against_sweeps_lose_no_dirty_range() {
    struct TestCard {
        id: usize,
        dirty: Mutex<Vec<(usize, usize)>>,
        has_dirty: AtomicBool,
        sent: Mutex<Vec<(usize, usize, u64)>>,
        has_sent: AtomicBool,
    }
    const CARDS: usize = 4;
    const WRITERS: usize = 8;
    const MARKS: usize = 2_000;

    let any_dirty = AtomicBool::new(false);
    let active_sent = AtomicUsize::new(0);
    let cards: Vec<Arc<TestCard>> = (0..CARDS)
        .map(|id| {
            Arc::new(TestCard {
                id,
                dirty: Mutex::new(Vec::new()),
                has_dirty: AtomicBool::new(false),
                sent: Mutex::new(Vec::new()),
                has_sent: AtomicBool::new(false),
            })
        })
        .collect();
    let carded = Mutex::new(Vec::new());
    for card in &cards {
        note_carded_in(&carded, card);
    }
    // One sweep as `card_dirty` makes it, sent as `sent_as`, the fetches
    // merged up to the sweep before: (card, range) taken.
    let sweep = |sent_as: u64| -> Vec<(usize, (usize, usize))> {
        if !card_sweep_due(&any_dirty, &active_sent) {
            return Vec::new();
        }
        card_dirty_from(&carded, |c: &TestCard| {
            take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, sent_as - 1, sent_as)
        })
        .into_iter()
        .flat_map(|(c, ranges)| ranges.into_iter().map(move |r| (c.id, r)))
        .collect()
    };

    let done = AtomicBool::new(false);
    // Writers and sweeper start together.
    let start = std::sync::Barrier::new(WRITERS + 1);
    let (mut taken, mut sweeps) = std::thread::scope(|s| {
        let writers: Vec<_> = (0..WRITERS)
            .map(|w| {
                let (cards, any_dirty, start) = (&cards, &any_dirty, &start);
                s.spawn(move || {
                    start.wait();
                    for i in 0..MARKS {
                        let n = w * MARKS + i;
                        let c = &cards[n % CARDS];
                        mark_card_dirty(&c.dirty, &c.has_dirty, any_dirty, n * 64, n * 64 + 16);
                    }
                })
            })
            .collect();
        let sweeper = s.spawn(|| {
            let (mut taken, mut sweeps) = (Vec::new(), 1u64);
            start.wait();
            while !done.load(Ordering::Acquire) {
                sweeps += 1;
                taken.extend(sweep(sweeps));
            }
            (taken, sweeps)
        });
        for w in writers {
            w.join().expect("writer");
        }
        done.store(true, Ordering::Release);
        sweeper.join().expect("sweeper")
    });
    // The writers are done: the next sweep takes all that is left.
    sweeps += 1;
    taken.extend(sweep(sweeps));

    // Disjoint, non-touching ranges: none is joined with another.
    let mut expected: Vec<(usize, (usize, usize))> =
        (0..WRITERS * MARKS).map(|n| (n % CARDS, (n * 64, n * 64 + 16))).collect();
    expected.sort_unstable();
    taken.sort_unstable();
    assert_eq!(taken.len(), expected.len(), "ranges lost or taken twice");
    assert_eq!(taken, expected);
    assert!(!any_dirty.load(Ordering::Acquire));
    for c in &cards {
        assert!(!c.has_dirty.load(Ordering::Acquire));
        assert!(c.dirty.lock().unwrap().is_empty());
    }
    // Nothing was marked since: the next sweep finds nothing to take.
    assert!(sweep(sweeps + 1).is_empty());

    // Every fetch merged: the sent notes go, and the counter with them.
    assert!(
        card_dirty_from(&carded, |c: &TestCard| {
            take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, u64::MAX, u64::MAX)
        })
        .is_empty()
    );
    assert_eq!(active_sent.load(Ordering::Acquire), 0);
    assert!(cards.iter().all(|c| !c.has_sent.load(Ordering::Acquire) && c.sent.lock().unwrap().is_empty()));
}

#[test]
#[ignore]
fn benchmark_card_dirty_clean_and_sparse_sweep() {
    use std::hint::black_box;
    use std::time::Instant;

    struct BenchCard {
        dirty: Mutex<Vec<(usize, usize)>>,
        has_dirty: AtomicBool,
        sent: Mutex<Vec<(usize, usize, u64)>>,
        has_sent: AtomicBool,
    }

    const CARDS: usize = 128;
    const CLEAN_ITERS: usize = 200_000;
    const SPARSE_ITERS: usize = 50_000;

    let any_dirty = AtomicBool::new(false);
    let active_sent = AtomicUsize::new(0);
    let cards: Vec<Arc<BenchCard>> = (0..CARDS)
        .map(|_| {
            Arc::new(BenchCard {
                dirty: Mutex::new(Vec::new()),
                has_dirty: AtomicBool::new(false),
                sent: Mutex::new(Vec::new()),
                has_sent: AtomicBool::new(false),
            })
        })
        .collect();
    let carded = Mutex::new(Vec::new());
    for c in &cards {
        note_carded_in(&carded, c);
    }

    // 1. Clean submission sweep (0 dirty, 0 active sent): old always locked CARDED + 2*N card mutexes.
    let t0 = Instant::now();
    let mut old_clean = 0usize;
    for step in 0..CLEAN_ITERS {
        let fetched = step as u64;
        let sent_as = fetched + 1;
        let res = card_dirty_from(&carded, |c: &BenchCard| {
            let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let ranges = std::mem::take(&mut *dirty);
            let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.retain(|s| s.2 > fetched);
            sent.extend(ranges.iter().map(|&(a, b)| (a, b, sent_as)));
            ranges
        });
        old_clean += black_box(res.len());
    }
    let old_clean_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t1 = Instant::now();
    let mut new_clean = 0usize;
    for step in 0..CLEAN_ITERS {
        let fetched = step as u64;
        let sent_as = fetched + 1;
        let res = if !card_sweep_due(&any_dirty, &active_sent) {
            Vec::new()
        } else {
            card_dirty_from(&carded, |c: &BenchCard| {
                take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, fetched, sent_as)
            })
        };
        new_clean += black_box(res.len());
    }
    let new_clean_ms = t1.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(old_clean, new_clean);

    // 2. Sparse dirty sweep (2 of 128 cards marked dirty per submission): per-card hints skip 126 untouched cards.
    let t2 = Instant::now();
    let mut old_sparse = 0usize;
    for step in 1..=SPARSE_ITERS as u64 {
        for idx in [0usize, 64] {
            let mut dirty = cards[idx].dirty.lock().unwrap();
            dirty.push((0, 256));
        }
        let res = card_dirty_from(&carded, |c: &BenchCard| {
            let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let ranges = std::mem::take(&mut *dirty);
            let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.retain(|s| s.2 > step - 1);
            sent.extend(ranges.iter().map(|&(a, b)| (a, b, step)));
            ranges
        });
        old_sparse += black_box(res.len());
    }
    let old_sparse_ms = t2.elapsed().as_secs_f64() * 1000.0;

    for c in &cards {
        c.sent.lock().unwrap().clear();
    }

    let t3 = Instant::now();
    let mut new_sparse = 0usize;
    for step in 1..=SPARSE_ITERS as u64 {
        for idx in [0usize, 64] {
            mark_card_dirty(&cards[idx].dirty, &cards[idx].has_dirty, &any_dirty, 0, 256);
        }
        let res = if !card_sweep_due(&any_dirty, &active_sent) {
            Vec::new()
        } else {
            card_dirty_from(&carded, |c: &BenchCard| {
                take_card_dirty(&c.dirty, &c.has_dirty, &c.sent, &c.has_sent, &active_sent, step - 1, step)
            })
        };
        new_sparse += black_box(res.len());
    }
    let new_sparse_ms = t3.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(old_sparse, new_sparse);

    println!(
        "shadow card_dirty clean sweep ({CARDS} cards x {CLEAN_ITERS}): old={old_clean_ms:.2} ms -> new={new_clean_ms:.2} ms ({:.2}x)",
        old_clean_ms / new_clean_ms
    );
    println!(
        "shadow card_dirty sparse sweep (2/{CARDS} dirty x {SPARSE_ITERS}): old={old_sparse_ms:.2} ms -> new={new_sparse_ms:.2} ms ({:.2}x)",
        old_sparse_ms / new_sparse_ms
    );
}
