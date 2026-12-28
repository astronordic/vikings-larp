use super::*;

fn snapshot(ids: &[u64]) -> SparseHeaps {
    SparseHeaps {
        ids: ids.to_vec(),
        page: 0,
        revisions: [1; COMPACT_HEAPS],
        pressure: Pressure::default(),
    }
}

fn groups(sources: &[Arc<Hosted>]) -> Vec<Group> {
    sources.iter().enumerate().map(|(rank, hosted)| Group {
        rank,
        hosted: hosted.clone(),
        name: None,
        handles: Vec::new(),
    }).collect()
}

#[test]
fn expired_deadline_stops_after_one_failed_relocation() {
    let sources = [1, 2, 3, 4].map(Hosted::for_compaction_test);
    let limits = Limits { deadline: Some(std::time::Instant::now()), ..Limits::full() };
    let mut attempts = 0;
    let placed = place_limited(groups(&sources), limits, |_| {
        attempts += 1;
        Attempt::Refused
    });
    assert!(placed.is_empty());
    assert_eq!(attempts, 1);
}

#[test]
fn four_stuck_heaps_do_not_hide_the_next_texture() {
    let mut history = Refusals::default();
    let sparse = snapshot(&[1, 2, 3, 4, 5]);
    let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
    let attempt = |h: &Hosted| match h.heap() {
        5 => Ok(Attempt::Placed(Hosted::for_compaction_test(6), 1, 4096)),
        4 => Err(Refusal::Rejected),
        _ => Err(Refusal::NoFit),
    };
    assert!(history.place(groups(&sources), &sparse, 1, attempt).is_empty());
    assert_eq!(history.seen.len(), COMPACT_MOST_REFUSED as usize);
    let placed = history.place(groups(&sources), &sparse, 2, attempt);
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0].source.hosted.heap(), 5);
}

#[test]
fn alternating_pressure_keeps_separate_positions_on_the_same_page() {
    let mut history = Refusals::default();
    let mut sparse = snapshot(&[1, 2, 3, 4, 5]);
    let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
    for frame in 0..4 {
        sparse.pressure.over_target = frame % 2 == 1;
        let mut tried = Vec::new();
        let placed = history.place(groups(&sources), &sparse, frame, |h| {
            tried.push(h.heap());
            if h.heap() == 5 && sparse.pressure.over_target {
                Ok(Attempt::Placed(Hosted::for_compaction_test(6), 1, 4096))
            } else {
                Err(Refusal::NoFit)
            }
        });
        // Each state gets its own first pass. Both must reach the tail
        // on their next visit, even if only one can place it.
        if frame < 2 {
            assert_eq!(tried, [1, 2, 3, 4]);
        } else {
            assert_eq!(tried[0], 5);
        }
        assert_eq!(placed.len(), usize::from(frame == 3));
    }
}

#[test]
fn allocator_pages_reach_the_only_movable_heap_after_a_blocked_prefix() {
    // Two full pages, then a single candidate. Exercise both empty
    // handle lists and perpetual driver refusals on the earlier pages.
    let ids: Vec<_> = (1..=2 * COMPACT_HEAPS as u64 + 1).collect();
    let sources = ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
    for missing in [true, false] {
        let mut history = Refusals::default();
        let mut tried = Vec::new();
        let mut moved = Vec::new();
        for scan in 0..4 {
            // SAFETY: the allocator's page selector takes only scalar values.
            let page = unsafe { larp_d3d12ma_sparse_page(scan, ids.len() as u64, COMPACT_HEAPS as u64) } as usize;
            let start = page * COMPACT_HEAPS;
            let end = (start + COMPACT_HEAPS).min(ids.len());
            let mut sparse = snapshot(&ids[start..end]);
            sparse.page = page;
            let order = if missing && page < 2 { Vec::new() } else { groups(&sources[start..end]) };
            moved.extend(history.place(order, &sparse, scan, |h| {
                tried.push(h.heap());
                if h.heap() == *ids.last().unwrap() {
                    Ok(Attempt::Placed(Hosted::for_compaction_test(200), 1, 4096))
                } else {
                    Err(Refusal::Driver)
                }
            }));
        }
        assert_eq!(moved.len(), 1);
        assert_eq!(moved[0].source.hosted.heap(), *ids.last().unwrap());
        if !missing {
            assert_eq!(&tried[tried.len() - 4..], &[5, 6, 7, 8]);
        }
    }
}

#[test]
fn expired_heads_cannot_starve_a_tail_longer_than_the_retry_window() {
    let mut history = Refusals::default();
    let sparse = snapshot(&(1..=41).collect::<Vec<_>>());
    let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
    let mut tried = Vec::new();
    for frame in 0..=10 {
        history.place(groups(&sources), &sparse, frame, |h| {
            tried.push(h.heap());
            Err(Refusal::Rejected)
        });
    }
    assert_eq!(&tried[..41], sparse.ids);
}

#[test]
fn refusal_expiry_is_per_texture_and_driver_errors_are_never_cached() {
    let mut history = Refusals::default();
    let sparse = snapshot(&[1, 2, 3]);
    let sources = sparse.ids.iter().copied().map(Hosted::for_compaction_test).collect::<Vec<_>>();
    let mut visits = [Vec::new(), Vec::new(), Vec::new()];
    for frame in 0..=16 {
        history.place(groups(&sources), &sparse, frame, |h| {
            let i = h.heap() as usize - 1;
            visits[i].push(frame);
            Err([Refusal::NoFit, Refusal::Rejected, Refusal::Driver][i])
        });
    }
    assert_eq!(visits[0], [0, 16]);
    assert_eq!(visits[1], [0, 8, 16]);
    assert_eq!(visits[2].len(), 17);
}

#[test]
fn pool_mutations_invalidate_only_affected_refusals_and_pressure_reopens_all() {
    let mut history = Refusals::default();
    let mut sparse = snapshot(&[1, 2]);
    let sources = [Hosted::for_compaction_test(1), Hosted::for_compaction_test(2)];
    let mut probe = |sparse: &SparseHeaps, frame| {
        let mut tried = Vec::new();
        history.place(groups(&sources), sparse, frame, |h| {
            tried.push(h.heap());
            Err(Refusal::NoFit)
        });
        tried
    };
    assert_eq!(probe(&sparse, 0), [1, 2]);
    assert!(probe(&sparse, 1).is_empty());
    // Allocation, placement of a move and release all advance the
    // affected pool's revision, even if total bytes stay the same.
    for frame in 2..=4 {
        sparse.revisions[0] += 1;
        assert_eq!(probe(&sparse, frame), [1]);
    }
    sparse.pressure.level += 1;
    assert_eq!(probe(&sparse, 5), [1, 2]);
    sparse.pressure.over_target = true;
    assert_eq!(probe(&sparse, 6), [1, 2]);
    sparse.pressure.at_budget = true;
    assert_eq!(probe(&sparse, 7), [1, 2]);
}
