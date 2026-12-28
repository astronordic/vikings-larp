use super::*;

pub(in crate::api::descriptor) fn run_isolated_with(
    test: &str,
    configure: impl FnOnce(&mut std::process::Command),
) -> bool {
    const CHILD: &str = "TEST_LARP_STAGE_ISOLATED";
    if std::env::var_os(CHILD).is_some() {
        return false;
    }
    use std::io::Read;
    use std::process::{Command, Stdio};
    use std::time::{Duration, Instant};

    fn drain_pipe<R: Read + Send + 'static>(mut pipe: R) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut out = Vec::new();
            let _ = pipe.read_to_end(&mut out);
            out
        })
    }

    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", test])
        .env(CHILD, "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure(&mut cmd);
    let mut child = cmd.spawn().expect("isolated descriptor test subprocess started");
    let read_stdout = drain_pipe(child.stdout.take().expect("piped child stdout"));
    let read_stderr = drain_pipe(child.stderr.take().expect("piped child stderr"));
    // Only a hang takes this long. The first start of a new program took
    // more than 20 seconds with the antivirus reading it.
    let deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Ok(Some(status)),
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                break Ok(None);
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(err);
            }
        }
    };
    let stdout_bytes = read_stdout.join().unwrap_or_default();
    let stderr_bytes = read_stderr.join().unwrap_or_default();
    let stdout = String::from_utf8_lossy(&stdout_bytes);
    let stderr = String::from_utf8_lossy(&stderr_bytes);
    match status {
        Ok(Some(status)) => assert!(
            status.success() && (stdout.contains("1 passed;") || stderr.contains("1 passed;")),
            "isolated descriptor test subprocess failed ({status})\nstdout:\n{stdout}\nstderr:\n{stderr}"
        ),
        Ok(None) => panic!("isolated descriptor test subprocess timed out\nstdout:\n{stdout}\nstderr:\n{stderr}"),
        Err(err) => panic!("isolated descriptor test subprocess wait failed: {err}"),
    }
    true
}

#[test]
fn prefetch_skips_missing_pages_and_out_of_range_indices() {
    if run_isolated_with("api::descriptor::stage::tests::prefetch_skips_missing_pages_and_out_of_range_indices", |_| {}) {
        return;
    }
    let last = (PAGE * PAGES - 1) as u32;
    let mut record = Record { i: last, generation: 5, carried: [0; 5] };
    assert!(TABLE.made(last).is_none());
    prefetch_entry(&record);
    prefetch_entry(&Record { i: last + 1, ..record });
    prefetch_entry(&Record { i: u32::MAX, ..record });
    assert!(TABLE.made(last).is_none());
    let entry = TABLE.entry(last).unwrap();
    prefetch_entry(&record);
    assert_eq!(entry.key.load(Relaxed), 0);
    for kind in [PLACED, MIP] {
        record.generation = kind << KIND_SHIFT;
        record.carried = entry_words(&record, last, 1);
        prefetch_entry(&record);
        assert!(PLACED_TABLE.made(last).is_none());
        record.carried = entry_words(&record, u32::MAX, 1);
        prefetch_entry(&record);
    }
    record.carried = entry_words(&record, last, 1);
    let placed = PLACED_TABLE.entry(last).unwrap();
    prefetch_entry(&record);
    assert_eq!(placed.generation.load(Relaxed), 0);
}

#[test]
fn stand_prefetch_defaults_off_and_honors_enable() {
    let test = "api::descriptor::stage::tests::stand_prefetch_defaults_off_and_honors_enable";
    if run_isolated_with(test, |cmd| {
        cmd.env_remove("LARP_STAND_PREFETCH");
        cmd.env("TEST_EXPECT_PREFETCH", "0");
    }) {
        run_isolated_with(test, |cmd| {
            cmd.env("LARP_STAND_PREFETCH", "1");
            cmd.env("TEST_EXPECT_PREFETCH", "1");
        });
        return;
    }
    let expect = std::env::var("TEST_EXPECT_PREFETCH").is_ok_and(|v| v == "1");
    assert_eq!(stand_prefetch(), expect);
}

#[test]
fn exited_workers_return_unused_blocks_once_and_live_workers_keep_theirs() {
    let live = MINE.with(Arc::downgrade);
    let threads: Vec<_> = (0..8).map(|worker| std::thread::spawn(move || {
        with_mine(|m| m.slots.extend(worker * BLOCK..(worker + 1) * BLOCK));
        MINE.with(Arc::downgrade)
    })).collect();
    let exited: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    let mut returned = Vec::new();
    sweep_mines(0, |slots| returned.extend(slots));
    returned.sort_unstable();
    assert_eq!(returned, (0..8 * BLOCK).collect::<Vec<_>>());
    assert!(exited.iter().all(|m| m.upgrade().is_none()));
    assert!(live.upgrade().is_some());
    sweep_mines(0, |_| panic!("a block was returned twice"));
}

#[test]
fn a_loan_takes_only_slots_no_block_had_and_none_after_it() {
    let fresh = Fresh::new(64 * BLOCK);
    assert_eq!((0..45).filter_map(|_| fresh.block()).last(), Some(44 * BLOCK));
    assert_eq!(fresh.lend(16 * BLOCK, 4 * BLOCK), None);
    assert_eq!(fresh.lend(65 * BLOCK, 0), None);
    assert_eq!(fresh.lend(15 * BLOCK, 4 * BLOCK), Some(49 * BLOCK));
    assert_eq!((fresh.next(), fresh.end()), (45 * BLOCK, 49 * BLOCK));
    assert_eq!((0..9).filter_map(|_| fresh.block()).last(), Some(48 * BLOCK));
    assert_eq!((fresh.next(), fresh.block(), fresh.lend(1, 0)), (49 * BLOCK, None, None));
}

#[test]
fn numbered_in_checks_both_ends_without_overflow() {
    // Ported from VODKA v0.7.7 976bcc1 (GPL-3.0-or-later).
    for (base, slots) in [(10, 7), (10, 0), (u32::MAX - 5, 6)] {
        for index in [0, base - 1, base, base + 1, 16, 17, 18, u32::MAX] {
            let old = index.checked_sub(base).filter(|&n| n < slots).map(|n| n as usize);
            assert_eq!(numbered_in(base, slots, index), old);
        }
    }
}

#[test]
fn a_poisoned_entry_lock_is_taken() {
    let e = Entry::default();
    assert!(std::panic::catch_unwind(|| {
        let _held = e.kept.lock().unwrap();
        panic!("maker unwound");
    }).is_err());
    assert!(matches!(entry_turn(&e, 1, None), EntryTurn::Held(_)));
}

#[test]
fn a_busy_entry_is_answered_once_published_and_else_made_by_the_list() {
    if !entry_busy_direct() {
        return;
    }
    let e = Entry::default();
    let held = e.kept.lock().unwrap();
    // Held by a maker, nothing published: the list makes its own.
    assert!(matches!(entry_turn(&e, 3, None), EntryTurn::Busy));
    // Published while the maker still holds the lock: answered.
    let kept = fake_kept(3 << 32, None);
    e.view.store(Arc::as_ptr(&kept).cast_mut(), Release);
    e.key.store(3 << 32, Release);
    let EntryTurn::Answered(answer) = entry_turn(&e, 3, None) else { panic!("publication missed") };
    assert_eq!(answer, Arc::as_ptr(&kept));
    assert!(matches!(table_answer(&e, answer), Got::Staged(t) if t.index() == 0 && !t.made));
    // Another generation's record is not answered by it.
    assert!(matches!(entry_turn(&e, 4, None), EntryTurn::Busy));
    drop(held);
    assert!(matches!(entry_turn(&e, 3, None), EntryTurn::Held(_)));
    e.view.store(std::ptr::null_mut(), Release);
}

#[test]
fn a_busy_entry_gives_the_list_its_own_view() {
    assert!(matches!(busy_entry(Some(View::Shader(5, None))), Got::Direct(View::Shader(5, None))));
    assert!(matches!(busy_entry(Some(View::Constant(1, 2))), Got::Other(_)));
    assert!(matches!(busy_entry(None), Got::Gone));
}

#[test]
fn kept_view_keys_tell_views_of_per_frame_memory_apart() {
    let placed = |address: u32, elements: u32| {
        let resource = [1, 0, 0, 0, 4096, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let desc = [42, 1, 0x1688, 0, 0, 0, elements, 0, 0, 0, address, 0, 0, 0, 0, 0];
        View::Placed(false, resource, desc)
    };
    let a = placed(0x1000, 16);
    assert_eq!(kept_key(&a), kept_key(&a.clone()));
    assert_ne!(kept_key(&a), kept_key(&placed(0x1100, 16)));
    assert_ne!(kept_key(&a), kept_key(&placed(0x1000, 8)));
    let View::Placed(_, resource, desc) = a else { unreachable!() };
    assert_ne!(kept_key(&View::Placed(false, resource, desc)), kept_key(&View::Placed(true, resource, desc)));
    assert_eq!(kept_key(&View::Shader(1, None)), 0);
    // An emptied cache answers nothing.
    let empty = KeptView::default();
    assert!(empty.framed.is_none() && empty.key == 0 && empty.serial == 0);
}

#[test]
fn late_publication_starts_the_idle_window_after_construction() {
    let e = Entry::default();
    TEST_FRAME.set(Some(10));
    let started = now();
    let maker = e.kept.lock().unwrap();
    TEST_FRAME.set(Some(10 + IDLE_FRAMES + 1));
    let published = now();
    mark_published(&e.used);
    e.key.store(1, Release);
    drop(maker);
    let mut shared = Map::default();
    let used = Arc::new(AtomicU64::new(0));
    mark_published(&used);
    shared.insert(1, used);
    TEST_FRAME.set(None);
    assert!(started + IDLE_FRAMES < published);
    assert_eq!(e.used.load(Relaxed), published);
    assert!(claim_idle(&e, published, IDLE_FRAMES).is_none());
    assert!(claim_idle(&e, published + IDLE_FRAMES, IDLE_FRAMES).is_none());
    assert!(claim_idle(&e, published + IDLE_FRAMES + 1, IDLE_FRAMES).is_some());
    assert!(take_idle(&mut shared, published + IDLE_FRAMES, IDLE_FRAMES, |u| u.load(Relaxed)).is_empty());
    assert_eq!(take_idle(&mut shared, published + IDLE_FRAMES + 1, IDLE_FRAMES, |u| u.load(Relaxed)).len(), 1);
}

#[test]
fn idle_claim_rechecks_publication_and_late_touches_cannot_age_a_new_entry() {
    let e = Entry::default();
    let now = IDLE_FRAMES + 3;
    e.key.store(1, Release);
    e.used.store(1, Relaxed);
    // The sweep observed an idle entry just before a maker took it.
    let maker = e.kept.lock().unwrap();
    assert!(claim_idle(&e, now, IDLE_FRAMES).is_none());
    assert_eq!(e.key.load(Acquire), 1);
    e.used.store(now, Relaxed);
    e.key.store(2, Release);
    drop(maker);
    touch(&e.used, 1);
    assert_eq!(e.used.load(Relaxed), now);
    assert!(claim_idle(&e, now, IDLE_FRAMES).is_none());
    assert!(claim_idle(&e, now + IDLE_FRAMES, IDLE_FRAMES).is_none());
    assert_eq!(e.key.load(Acquire), 2);
    assert!(claim_idle(&e, now + IDLE_FRAMES + 1, IDLE_FRAMES).is_some());
    assert_eq!(e.key.load(Acquire), 0);
    // A revoked view can be retired immediately, even if recently used.
    assert!(claim_idle(&e, now, IDLE_FRAMES).is_some());
}

#[test]
fn idle_extraction_keeps_the_boundary_and_defers_release_until_retirement() {
    let mut shared = Map::default();
    for frame in 1..=3 {
        shared.insert(frame, Arc::new(frame));
    }
    let old = Arc::downgrade(&shared[&1]);
    let ended = take_idle(&mut shared, IDLE_FRAMES + 2, IDLE_FRAMES, |view| **view);
    assert_eq!(ended, [Arc::new(1)]);
    assert!(shared.contains_key(&2) && shared.contains_key(&3));
    assert!(old.upgrade().is_some());
    drop(ended);
    assert!(old.upgrade().is_none());
}

#[test]
fn dense_page_slices_cover_once_across_wrap_and_pressure_changes() {
    let mut seen = vec![0u8; PAGES];
    let mut first = 14;
    for count in [1, 4, 4, 3, 4] {
        let mut visits = vec![0; PAGES];
        for (page, slice) in (Sweep { first, count }).page_slices() {
            assert_eq!(slice.len(), PAGE / 4);
            assert_eq!(slice.start % (PAGE / 4), 0);
            assert!(slice.end <= PAGE);
            let bit = 1 << (slice.start / (PAGE / 4));
            assert_eq!(seen[page] & bit, 0);
            seen[page] |= bit;
            visits[page] += 1;
        }
        assert!(visits.iter().all(|&n| n <= 1));
        if count == 4 {
            assert!(visits.iter().all(|&n| n == 1));
        }
        first = (first + count) % SWEEP_FRAMES as usize;
    }
    assert!(seen.iter().all(|&mask| mask == 0b1111));
}

#[test]
fn striped_sweep_visits_each_page_shard_and_thread_set_once_per_cycle() {
    let swept = AtomicU64::new(0);
    for cycle in 0..3 {
        let mut pages = [0; PAGES];
        let mut shards = [0; SHARDS];
        let mut sets = 0;
        let mut set_frames = Vec::new();
        for n in 1..=SWEEP_FRAMES {
            let frame = cycle * SWEEP_FRAMES + n;
            let sweep = Sweep::claim(&swept, frame, true).unwrap();
            assert!(Sweep::claim(&swept, frame, true).is_none());
            for counts in [&mut pages[..], &mut shards[..]] {
                for (i, count) in counts.iter_mut().enumerate() {
                    *count += usize::from(sweep.visits(i));
                }
            }
            sets += usize::from(sweep.visits_sets());
            if sweep.visits_sets() {
                set_frames.push(frame);
            }
        }
        assert_eq!(pages, [1; PAGES]);
        assert_eq!(shards, [1; SHARDS]);
        // Idle threads' sets are still looked for every 4 frames.
        assert_eq!(sets as u64, SWEEP_FRAMES / SET_LOOK_FRAMES);
        assert!(set_frames.windows(2).all(|w| w[1] - w[0] == SET_LOOK_FRAMES));
    }
}

#[test]
fn striped_churn_bounds_retention_and_a_full_sweep_releases_all_idle_views() {
    let swept = AtomicU64::new(0);
    let mut shards: [Map<Arc<u64>>; SHARDS] = std::array::from_fn(|_| Map::default());
    for frame in 1..=100 {
        let sweep = Sweep::claim(&swept, frame, true).unwrap();
        let now = frame + 1;
        for (i, shard) in shards.iter_mut().enumerate() {
            shard.insert(frame, Arc::new(now));
            if sweep.visits(i) {
                drop(take_idle(shard, now, IDLE_FRAMES, |used| **used));
            }
            assert!(shard.contains_key(&frame));
            assert!(shard.len() as u64 <= IDLE_FRAMES + SWEEP_FRAMES);
        }
    }
    let last = Arc::downgrade(&shards[0][&100]);
    let full = Sweep::claim(&swept, 200, true).unwrap();
    let mut ended = Vec::new();
    for (i, shard) in shards.iter_mut().enumerate() {
        if full.visits(i) {
            ended.extend(take_idle(shard, 201, IDLE_FRAMES, |used| **used));
        }
        assert!(shard.is_empty());
    }
    assert!(last.upgrade().is_some());
    drop(ended);
    assert!(last.upgrade().is_none());
}

#[test]
fn skipped_frames_catch_up_across_wrap_and_long_gaps_sweep_everything() {
    let last = SWEEP_FRAMES as usize - 1;
    let swept = AtomicU64::new(SWEEP_FRAMES - 1);
    let sweep = Sweep::claim(&swept, SWEEP_FRAMES + 1, true).unwrap();
    assert!(sweep.visits(0) && sweep.visits(1));
    assert!(!sweep.visits(2) && !sweep.visits(last));
    assert!(Sweep::claim(&swept, SWEEP_FRAMES, true).is_none());
    let sweep = Sweep::claim(&swept, SWEEP_FRAMES + 3, true).unwrap();
    assert!(!sweep.visits(0) && !sweep.visits(1));
    assert!(sweep.visits(2) && sweep.visits(3));
    assert!(sweep.visits(2 + SWEEP_FRAMES as usize) && !sweep.visits(4));
    let full = Sweep::claim(&swept, 1000, true).unwrap();
    assert!((0..PAGES).all(|i| full.visits(i)));
    assert!(Sweep::claim(&swept, 1000, true).is_none());
}

#[test]
fn control_sweeps_all_at_once_and_only_one_submitter_claims_the_frame() {
    let swept = AtomicU64::new(0);
    assert!(Sweep::claim(&swept, SWEEP_FRAMES - 1, false).is_none());
    std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|_| scope.spawn(|| Sweep::claim(&swept, SWEEP_FRAMES, false)))
            .collect();
        let mut winners = threads.into_iter().filter_map(|t| t.join().unwrap());
        let full = winners.next().unwrap();
        assert!((0..PAGES).all(|i| full.visits(i)));
        assert!(winners.next().is_none());
    });
}

#[test]
fn striped_sweep_is_on_unless_turned_off() {
    assert!(striped_from(None));
    for on in ["1", "on", "yes", "", "2"] {
        assert!(striped_from(Some(on)), "{on:?}");
    }
    for off in ["0", "off", "OFF", " false ", "No"] {
        assert!(!striped_from(Some(off)), "{off:?}");
    }
}

#[test]
fn idle_window_defaults_to_32_frames_and_takes_a_sane_override() {
    assert_eq!(IDLE_FRAMES, 32);
    assert_eq!(SWEEP_FRAMES, 16);
    assert_eq!(idle_from(None), IDLE_FRAMES);
    assert_eq!(idle_from(Some("4")), 4);
    assert_eq!(idle_from(Some(" 64 ")), 64);
    assert_eq!(idle_from(Some("1")), 1);
    assert_eq!(idle_from(Some("1024")), 1024);
    for bad in ["0", "1025", "-3", "lots", ""] {
        assert_eq!(idle_from(Some(bad)), IDLE_FRAMES, "{bad:?}");
    }
}

#[test]
fn a_nearly_full_staged_region_falls_back_to_the_short_window() {
    let untouched = || -> usize { panic!("the free list is not looked at while a quarter is untouched") };
    assert!(!pressed(1000, 0, untouched));
    assert!(!pressed(1000, 750, untouched));
    assert!(!pressed(1000, 800, || 0)); // 200 left
    assert!(pressed(1000, 900, || 20)); // 120 left
    assert!(!pressed(1000, 900, || 25)); // 125 left
    // `next` overshoots the region while a block is refused.
    assert!(pressed(1000, 1256, || 0));
    assert!(!pressed(1000, 1256, || 900));
    let calm = CardPressure::default();
    assert_eq!(idle_now(None, IDLE_FRAMES, calm), IDLE_FRAMES);
    assert_eq!(idle_now(None, 2, calm), 2);
}

fn card(budget: u64, used: u64) -> Option<crate::cardmem::Figures> {
    Some(crate::cardmem::Figures { budget, system: budget, used })
}

#[test]
fn card_memory_pressure_shortens_the_window_and_speeds_the_sweep() {
    const GIB: u64 = 1 << 30;
    // No figures, or plenty of room: the configured window, a stripe a frame.
    for calm in [CardPressure::of(None, 0), CardPressure::of(card(7 * GIB, 4 * GIB), 0), CardPressure::of(card(0, 9 * GIB), 0)] {
        assert_eq!(calm, CardPressure::default());
        assert_eq!(idle_now(None, IDLE_FRAMES, calm), IDLE_FRAMES);
        assert_eq!(calm.stride(), 1);
    }
    // Past the target, short of the budget: short window, the usual pace.
    let near = CardPressure::of(card(7 * GIB, 7 * GIB - (64 << 20)), 0);
    assert!(near.pressed && !near.over);
    assert_eq!(idle_now(None, IDLE_FRAMES, near), PRESSED_IDLE_FRAMES);
    assert_eq!(near.stride(), 1);
    // The streaming pressure up: short window.
    let streamed = CardPressure::of(card(7 * GIB, 4 * GIB), 1);
    assert_eq!(idle_now(None, IDLE_FRAMES, streamed), PRESSED_IDLE_FRAMES);
    // Past the budget: short window and four stripes a frame.
    let over = CardPressure::of(card(7 * GIB, 7 * GIB + 1), 0);
    assert!(over.pressed && over.over);
    assert_eq!(idle_now(None, IDLE_FRAMES, over), PRESSED_IDLE_FRAMES);
    assert_eq!(over.stride(), PRESSED_SWEEP_STRIDE);
    // A window already shorter is kept.
    assert_eq!(idle_now(None, 2, over), 2);
}

#[test]
fn a_tight_card_defaults_to_a_short_window_unless_one_is_asked_for() {
    assert_eq!(idle_default(None, false), IDLE_FRAMES);
    assert_eq!(idle_default(None, true), TIGHT_IDLE_FRAMES);
    assert_eq!(idle_default(Some(64), true), 64);
    assert_eq!(idle_default(Some(3), false), 3);
    assert_eq!(idle_asked(Some("0")), None);
    assert_eq!(idle_asked(Some(" 12 ")), Some(12));
}

#[test]
fn a_strided_sweep_goes_round_in_a_quarter_of_the_frames() {
    let swept = AtomicU64::new(0);
    let stripes = AtomicU64::new(0);
    for cycle in 0..3u64 {
        let mut shards = [0; SHARDS];
        let frames = SWEEP_FRAMES / PRESSED_SWEEP_STRIDE;
        for n in 1..=frames {
            let frame = cycle * frames + n;
            let sweep = Sweep::claim_strided(&swept, &stripes, frame, true, PRESSED_SWEEP_STRIDE).unwrap();
            assert_eq!(sweep.count as u64, PRESSED_SWEEP_STRIDE);
            assert!(Sweep::claim_strided(&swept, &stripes, frame, true, PRESSED_SWEEP_STRIDE).is_none());
            for (i, count) in shards.iter_mut().enumerate() {
                *count += usize::from(sweep.visits(i));
            }
        }
        // Every shard once in a quarter of the cycle.
        assert_eq!(shards, [1; SHARDS]);
    }
    // Back to a stripe a frame: it carries on from where it was, no stripe skipped.
    let mut shards = [0; SHARDS];
    let start = 3 * SWEEP_FRAMES / PRESSED_SWEEP_STRIDE;
    for n in 1..=SWEEP_FRAMES {
        let sweep = Sweep::claim_strided(&swept, &stripes, start + n, true, 1).unwrap();
        for (i, count) in shards.iter_mut().enumerate() {
            *count += usize::from(sweep.visits(i));
        }
    }
    assert_eq!(shards, [1; SHARDS]);
    // A long gap under pressure is still one full pass.
    let full = Sweep::claim_strided(&swept, &stripes, 10_000, true, PRESSED_SWEEP_STRIDE).unwrap();
    assert!((0..PAGES).all(|i| full.visits(i)));
}

#[test]
fn frame_sets_hold_each_resource_once_with_or_without_the_index() {
    let mut seed = 0x0123_4567_89AB_CDEFu64;
    for distinct in [1u64, 3, HELD_LOOK as u64, HELD_LOOK as u64 + 1, 40, 500] {
        let mut items: Vec<Box<u64>> = Vec::new();
        let mut index = RawSet::default();
        let mut oracle = std::collections::BTreeSet::new();
        for _ in 0..4000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            // Runs of one resource, as a thread's views of one transient buffer.
            let value = if seed & 3 == 0 { seed % distinct } else { items.last().map_or(0, |b| **b) };
            // (The key stands for the resource's pointer; one not pushed is dropped.)
            let pushed = hold_once(&mut items, &mut index, Box::new(value), |b| **b as usize);
            assert_eq!(pushed, oracle.insert(value));
        }
        assert_eq!(items.len(), oracle.len());
        let unique: std::collections::BTreeSet<u64> = items.iter().map(|b| **b).collect();
        assert_eq!(unique, oracle);
        if items.len() > HELD_LOOK {
            assert_eq!(index.len(), items.len());
        } else {
            assert!(index.is_empty());
        }
    }
}

#[test]
fn slots_given_back_while_letting_go_wait_for_one_push() {
    assert!(defer([1u32]).is_some());
    let outer = Giving::begin();
    assert!(outer.outer);
    assert!(defer([1u32, 2]).is_none());
    {
        let inner = Giving::begin();
        assert!(!inner.outer);
        assert!(defer(vec![3u32]).is_none());
    }
    // The inner one leaves the batch to the outer one.
    let batch = GIVING.with_borrow_mut(|g| g.as_mut().map(std::mem::take));
    assert_eq!(batch, Some(vec![1, 2, 3]));
    drop(outer);
    assert!(GIVING.with_borrow(|g| g.is_none()));
    assert_eq!(defer([4u32]).map(|s| s.to_vec()), Some(vec![4]));
    // Letting go of nothing begins no batch.
    let_go(Vec::new());
    assert!(GIVING.with_borrow(|g| g.is_none()));
}

#[test]
fn unavailable_upload_returns_only_the_unpublished_slot_for_retry() {
    let mut slots = vec![3, 7];
    for _ in 0..2 {
        let slot = slots.pop().unwrap();
        let failed = Err::<Option<u32>, _>(crate::shadow::UploadUnavailable);
        let result = staged_upload(slot, failed, |s| slots.push(s));
        assert!(matches!(result, Err(Got::Unavailable)));
        assert_eq!(slots, [3, 7]);
    }
    let slot = slots.pop().unwrap();
    let retried = staged_upload(slot, Ok(Some(12)), |s| slots.push(s));
    assert!(matches!(retried, Ok(Some(12))));
    assert_eq!(slots, [3]);
    // The caller still owns the slot for its normal null/refusal path.
    let slot = slots.pop().unwrap();
    let refused = staged_upload(slot, Ok(None::<u32>), |s| slots.push(s));
    assert!(matches!(refused, Ok(None)));
    assert!(slots.is_empty());
}

#[test]
#[ignore = "requires D3D12 and an isolated staging heap; run with --ignored --exact"]
fn kept_drop_uses_the_retained_resource_without_title_data() {
    use crate::descriptor::host::{LAST_NULL_UAV, write_shift};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};

    let host = crate::host::host().expect("D3D12 device");
    let views = crate::descriptor::test_view_heap();
    views.host().expect("shader-visible view heap");
    // Staging alone must keep both heaps and the shift buffer alive
    // through construction and retirement, even after HostHeap drops.
    drop(views);
    let heap = heap().unwrap();
    let shifts = heap.shifts.as_deref().expect("raw view shifts");
    let buffer = host.uav_buffer(crate::hostmem::Pool::Bind, 256).unwrap();
    let mut texture = None;
    // SAFETY: a single-texel, single-mip UAV on the host device.
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut texture,
        )
    }
    .unwrap();

    for (resource, expected) in [
        (buffer, D3D12_UAV_DIMENSION_BUFFER),
        (texture.unwrap(), D3D12_UAV_DIMENSION_TEXTURE2D),
    ] {
        // #910: by Live::end only the staged host resource can be trusted.
        // With neither a title object nor a dimension, null_for always writes 2D.
        let (mut kept, _) = make_kept(View::Unordered(0, 0, None), 0).ok().unwrap();
        let Staged { slot, index, .. } = kept.staged;
        let at = target(heap, slot).visible.ptr;
        assert_eq!(
            LAST_NULL_UAV.take(),
            Some((at, D3D12_UAV_DIMENSION_TEXTURE2D))
        );
        Arc::get_mut(&mut kept).unwrap().staged.resource = Some(resource.into());
        write_shift(Some(shifts), index, 12);

        let mut live = Live::default();
        live.begin();
        retire(Ended::Kept(kept));
        assert_eq!(LAST_NULL_UAV.take(), None);
        assert_eq!(shifts.held_for_test(index), 12);
        assert!(!heap.free.lock().unwrap().contains(&slot));

        live.end();
        assert_eq!(LAST_NULL_UAV.take(), Some((at, expected)));
        assert_eq!(shifts.held_for_test(index), 0);
        let free = heap.free.lock().unwrap();
        assert_eq!(free.iter().filter(|&&s| s == slot).count(), 1);
    }
}

#[test]
fn batched_mip_index_matches_point_changes_for_sparse_and_reused_handles() {
    let base = crate::mips::HANDLE | (1 << 24);
    let next_generation = base + (1 << 24);
    let mut index = Ranged::<u32, u32>::default();
    index.insert(1, 1, 0x1000, 0x2000);
    index.insert(2, 2, base, base + 1);
    index.insert(3, 3, base, base + 1);
    index.insert(4, 4, base + 1, base + 2);
    index.insert(5, 5, next_generation, next_generation + 1);
    index.insert(6, 6, base, base + 1);
    index.insert(6, 7, base + 7, base + 8);
    index.remove(2);
    let handles = [next_generation, base + 6, base];
    let mut expected = Vec::new();
    for h in handles {
        index.meeting(h, h + 1, |id, &generation| expected.push((id, generation)));
    }
    let mut actual = Vec::new();
    index.meeting_mips(&handles, |id, &generation| actual.push((id, generation)));
    assert_eq!(actual, expected);
    assert_eq!(actual, [(5, 5), (3, 3)]);
}

#[test]
fn mip_exchange_catches_concurrent_making_without_flushing_buffer_history() {
    let handle = crate::mips::HANDLE | (1 << 24) | 37;
    let stamp = seq();
    let publication = published();
    let before = mip_version(handle).load(SeqCst);
    let neighbor = mip_version(handle + 1).load(SeqCst);
    mips_changed(&[handle]);
    assert_ne!(published(), publication);
    assert_eq!(seq(), stamp);
    assert!(met_while_made((handle, handle + 1), stamp, before));
    assert!(!met_while_made((handle + 1, handle + 2), stamp, neighbor));
    let after = mip_version(handle).load(SeqCst);
    assert!(!met_while_made((handle, handle + 1), stamp, after));
}

#[test]
fn range_filter_never_has_false_negatives_across_edges_and_wide_ranges() {
    let filter = RangeFilter::new();
    assert!(!filter.may_meet(0, u64::MAX));

    // Single-block and multi-block views (up to BLOOM_MAX_BLOCKS = 8).
    let recorded = [
        (0x10_0000u64, 0x10_0400u64),
        (0x20_F000, 0x22_1000), // spans 3 blocks
        (0x50_0000, 0x57_FFFF), // spans 8 blocks (max bloom)
    ];
    for &(a, b) in &recorded {
        filter.record(a, b);
    }
    assert!(!filter.wide.load(Relaxed));

    // Exact non-overlapping boundaries below min / above max must reject.
    assert!(!filter.may_meet(0x0F_0000, 0x10_0000));
    assert!(!filter.may_meet(0x57_FFFF, 0x60_0000));
    // Every recorded range and sub-range/overlap must match.
    for &(a, b) in &recorded {
        assert!(filter.may_meet(a, b));
        assert!(filter.may_meet(a.saturating_sub(16), a + 1));
        assert!(filter.may_meet(b - 1, b + 16));
        assert!(filter.may_meet((a + b) / 2, (a + b) / 2 + 1));
    }
    // Very wide query (> QUERY_MAX_BLOCKS) inside [min, max) must match.
    assert!(filter.may_meet(0x10_0000, 0x58_0000));

    // Disjoint hole in the middle that hashes to unset bloom bits should reject.
    let rejected = (0x30u64..0x4Fu64)
        .filter(|&blk| !filter.may_meet(blk << 16, (blk + 1) << 16))
        .count();
    assert!(rejected > 20, "expected bloom filter to reject most disjoint interior blocks, rejected {rejected}");

    // Adding a >8-block view triggers `wide` fallback while preserving zero false negatives.
    filter.record(0x80_0000, 0x90_0000);
    assert!(filter.wide.load(Relaxed));
    assert!(filter.may_meet(0x85_0000, 0x85_0100));
    assert!(!filter.may_meet(0x90_0000, 0xA0_0000));
}

#[test]
fn range_filter_matches_linear_oracle_under_random_queries() {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    for _ in 0..16 {
        let filter = RangeFilter::new();
        let mut ranges = Vec::new();
        for _ in 0..64 {
            let start = (next() & 0x0FFF_FFF0) + 0x1_0000_0000;
            let len = (next() % (256 * 1024)) + 1;
            let end = start + len;
            filter.record(start, end);
            ranges.push((start, end));
        }
        for _ in 0..500 {
            let q0 = (next() & 0x0FFF_FFF0) + 0x1_0000_0000;
            let q1 = q0 + (next() % (128 * 1024)) + 1;
            let overlaps = ranges.iter().any(|&(a, b)| a < q1 && q0 < b);
            if overlaps {
                assert!(filter.may_meet(q0, q1), "false negative for {q0:#x}..{q1:#x}");
            }
        }
    }
}

#[test]
fn range_filter_seqcst_protocol_never_misses_concurrent_change() {
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    let n = 4_000usize;
    let filter = Arc::new(RangeFilter::new());
    let ranges = Arc::new(Mutex::new(Vec::<(u64, u64, usize)>::with_capacity(n)));
    let seq = Arc::new(AtomicU64::new(0));
    let owners: Arc<Vec<AtomicU64>> = Arc::new((0..n).map(|_| AtomicU64::new(0)).collect());
    let started = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(2));
    let mut must_invalidate = vec![false; n];

    let (f2, r2, s2, o2, st2, b2) = (
        filter.clone(),
        ranges.clone(),
        seq.clone(),
        owners.clone(),
        started.clone(),
        barrier.clone(),
    );
    let changer = std::thread::spawn(move || {
        b2.wait();
        for i in 0..n {
            // Pace against the producer so both threads race head-to-head on iteration `i`.
            while st2.load(Acquire) <= i {
                std::hint::spin_loop();
            }
            let start = 0x1000_0000 + (i as u64) * 0x2_0000;
            let end = start + 0x1000;
            s2.fetch_add(1, SeqCst);
            if f2.may_meet(start, end) {
                let g = r2.lock().unwrap();
                for &(a, b, slot) in g.iter() {
                    if a < end && start < b {
                        let _ = o2[slot].compare_exchange(1, 0, AcqRel, Relaxed);
                    }
                }
            }
        }
    });

    barrier.wait();
    for (i, must) in must_invalidate.iter_mut().enumerate() {
        let start = 0x1000_0000 + (i as u64) * 0x2_0000;
        let end = start + 0x1000;
        let stamp = seq.load(SeqCst);
        // Release changer for iteration `i` right after taking `stamp` so
        // change `i` (seq `i + 1`) races directly with `record` + `push`.
        started.store(i + 1, Release);
        *must = stamp <= i as u64;
        filter.record(start, end);
        owners[i].store(1, Release);
        ranges.lock().unwrap().push((start, end, i));
        let now = seq.load(SeqCst);
        if now != stamp && stamp <= i as u64 && now > i as u64 {
            let _ = owners[i].compare_exchange(1, 0, AcqRel, Relaxed);
        }
    }
    changer.join().unwrap();

    let checked = must_invalidate.iter().filter(|&&m| m).count();
    let leaked = owners
        .iter()
        .enumerate()
        .filter(|&(i, o)| must_invalidate[i] && o.load(Acquire) != 0)
        .count();
    assert_eq!(checked, n, "every iteration must race after stamp");
    assert_eq!(leaked, 0, "{leaked} of {checked} slots missed invalidation under concurrent record/changed");
}

fn fake_kept(key: u64, range: Option<(u64, u64)>) -> Arc<Kept> {
    Arc::new(Kept {
        staged: Staged {
            slot: 0,
            index: 0,
            resource: None,
            #[cfg(feature = "diagnostics")]
            why: 0,
        },
        view: View::Shader(0, None),
        key,
        range,
        stamp: 0,
        buffer_stamp: None,
        met: AtomicBool::new(false),
        resolved: None,
        texture: None,
        is_texture: false,
        used: AtomicU64::new(0),
    })
}

fn put_entry(
    table: &Table,
    ranged: &Mutex<Option<Ranged<u32, u32>>>,
    idx: u32,
    used: u64,
    key_val: u64,
    range: Option<(u64, u64)>,
) {
    let (page, e) = table.entry_with_page(idx).expect("valid page index");
    e.used.store(used, Relaxed);
    if let Some((a, b)) = range {
        ranged
            .lock()
            .unwrap()
            .get_or_insert_with(Ranged::default)
            .insert(idx, (key_val >> 32) as u32, a, b);
    }
    let kept = fake_kept(key_val, range);
    // Write order matches `put_kept`: held entry, then `view`, then `key`.
    let view_ptr = Arc::as_ptr(&kept).cast_mut();
    if e.kept.lock().unwrap().replace(kept).is_none() {
        page.live.fetch_add(1, AcqRel);
    }
    e.view.store(view_ptr, Release);
    e.key.store(key_val, Release);
}

#[test]
fn forget_retires_a_changed_view_outside_views_lock_after_last_live_list() {
    // Production table, range index, and list order are process globals.
    const CHILD: &str = "TEST_LARP_FORGET_CHANGED_VIEW";
    if std::env::var_os(CHILD).is_none() {
        use std::io::Read;
        use std::process::{Command, Stdio};
        use std::time::{Duration, Instant};

        fn drain_pipe<R: Read + Send + 'static>(mut pipe: R) -> std::thread::JoinHandle<Vec<u8>> {
            std::thread::spawn(move || {
                let mut out = Vec::new();
                let _ = pipe.read_to_end(&mut out);
                out
            })
        }

        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "api::descriptor::stage::tests::forget_retires_a_changed_view_outside_views_lock_after_last_live_list",
            ])
            .env(CHILD, "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("isolated GPU test subprocess started");
        let read_stdout = drain_pipe(child.stdout.take().expect("piped child stdout"));
        let read_stderr = drain_pipe(child.stderr.take().expect("piped child stderr"));
        let timeout = Duration::from_secs(20);
        let deadline = Instant::now() + timeout;
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Ok(Some(status)),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Ok(None);
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(25)),
                Err(err) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(err);
                }
            }
        };
        let stdout_bytes = read_stdout.join().unwrap_or_default();
        let stderr_bytes = read_stderr.join().unwrap_or_default();
        let stdout = String::from_utf8_lossy(&stdout_bytes);
        let stderr = String::from_utf8_lossy(&stderr_bytes);
        match status {
            Ok(Some(status)) => assert!(
                status.success() && (stdout.contains("1 passed;") || stderr.contains("1 passed;")),
                "isolated GPU test subprocess failed ({status})\nstdout:\n{stdout}\nstderr:\n{stderr}"
            ),
            Ok(None) => panic!(
                "isolated GPU test subprocess timed out after {}s\nstdout:\n{stdout}\nstderr:\n{stderr}",
                timeout.as_secs()
            ),
            Err(err) => panic!(
                "waiting on isolated GPU test subprocess failed: {err}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            ),
        }
        return;
    }

    let token = Box::new(1u8);
    let resource = std::ptr::from_ref(token.as_ref()) as usize;
    let [idx, generation] = super::super::VIEWS.lock().unwrap().entry(View::Shader(resource, None));
    // The alias pool needs these keys before resource release calls forget.
    let key = u64::from(generation) << 32 | u64::from(idx);
    assert_eq!(super::super::pool_view_keys(resource), [key]);
    let range = (0x2000, 0x2100);
    let mut live = Live::default();
    live.begin();
    put_entry(&TABLE, &RANGED, idx, 1, u64::from(generation) << 32, Some(range));
    let (page, e) = TABLE.made_with_page(idx).unwrap();
    assert_eq!(page.live.load(Acquire), 1);
    let held = Arc::downgrade(e.kept.lock().unwrap().as_ref().unwrap());

    changed(range.0, range.1);
    assert_eq!(e.key.load(Acquire), 0);
    let old_count = super::super::ended_count();
    std::thread::scope(|scope| {
        let maker = e.kept.lock().unwrap();
        let release = scope.spawn(|| super::super::forget(resource));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        // A concurrent maker holding `e.kept` must still be able to lock `VIEWS`
        // while release retires the staged entry.
        let table_unlocked = loop {
            if super::super::ended_count() != old_count
                && let Ok(views) = super::super::VIEWS.try_lock()
            {
                break views.generation(idx) != generation;
            }
            if std::time::Instant::now() >= deadline {
                break false;
            }
            std::thread::yield_now();
        };
        drop(maker);
        release.join().unwrap();
        assert!(table_unlocked, "release held VIEWS while waiting for staged entry lock");
    });

    assert!(matches!(take_kept(idx, generation), Got::Gone));
    assert!(super::super::pool_view_keys(resource).is_empty());
    assert!(e.view.load(Acquire).is_null(), "released view pointer must be cleared");
    assert!(e.kept.lock().unwrap().is_none(), "released kept view must retire immediately, not wait for sweep");
    assert_eq!(page.live.load(Acquire), 0, "page live count must return to zero on retirement");
    assert!(!RANGED.lock().unwrap().as_ref().is_some_and(|r| r.by_id.contains_key(&idx)));
    assert!(held.upgrade().is_some(), "kept view must remain alive while a list is live");
    live.end();
    assert!(held.upgrade().is_none(), "kept view must drop once the last live list ends");
}

#[test]
fn forgot_retires_the_kept_view_at_once_instead_of_waiting_for_sweep() {
    let table = Table([const { OnceLock::new() }; PAGES]);
    let ranged = Mutex::new(None);
    let idx = 7u32;
    let generation = 3u32;
    let key_val = u64::from(generation) << 32;
    put_entry(&table, &ranged, idx, 10, key_val, Some((0x2000, 0x2100)));
    let (page, e) = table.made_with_page(idx).expect("page just initialized");
    assert_eq!(page.live.load(Acquire), 1);
    assert!(!e.view.load(Acquire).is_null(), "put_entry must leave a view in place");

    // Wrong generation leaves the entry, page live count, and range index intact.
    assert!(forgot_in(&table, &ranged, idx, generation + 1).is_none());
    assert_eq!(e.key.load(Acquire), key_val);
    assert_eq!(e.used.load(Relaxed), 10);
    assert_eq!(page.live.load(Acquire), 1);
    assert!(!e.view.load(Acquire).is_null());
    assert!(e.kept.lock().unwrap().is_some());
    assert_eq!(ranged.lock().unwrap().as_ref().map_or(0, |r| r.by_id.len()), 1);

    // Matching release retires the kept view immediately instead of waiting for sweep.
    let ended = forgot_in(&table, &ranged, idx, generation)
        .expect("matching generation should retire its kept view immediately");
    assert!(matches!(ended, Ended::Kept(_)));
    assert_eq!(e.key.load(Acquire), 0);
    assert_eq!(e.used.load(Relaxed), 0);
    assert_eq!(page.live.load(Acquire), 0);
    assert!(e.view.load(Acquire).is_null());
    assert!(e.kept.lock().unwrap().is_none());
    assert_eq!(ranged.lock().unwrap().as_ref().map_or(0, |r| r.by_id.len()), 0);

    // Idempotent once already retired.
    assert!(forgot_in(&table, &ranged, idx, generation).is_none());
    assert_eq!(page.live.load(Acquire), 0);

    // An entry whose published key was already cleared still retires its kept view.
    let idx2 = 8u32;
    put_entry(&table, &ranged, idx2, 12, key_val, Some((0x3000, 0x3100)));
    let (page2, e2) = table.made_with_page(idx2).expect("page already initialized");
    assert_eq!(page2.live.load(Acquire), 1);
    e2.key.store(0, Release);
    let ended2 = forgot_in(&table, &ranged, idx2, generation)
        .expect("cleared key must still retire held kept view");
    assert!(matches!(ended2, Ended::Kept(_)));
    assert_eq!(e2.used.load(Relaxed), 0);
    assert_eq!(page2.live.load(Acquire), 0);
    assert!(e2.view.load(Acquire).is_null());
    assert!(e2.kept.lock().unwrap().is_none());
    assert_eq!(ranged.lock().unwrap().as_ref().map_or(0, |r| r.by_id.len()), 0);
}

#[test]
fn forgot_preserves_reused_entry_of_newer_generation() {
    let table = Table([const { OnceLock::new() }; PAGES]);
    let ranged = Mutex::new(None);
    let idx = 9u32;
    let old_gen = 3u32;
    let new_gen = 4u32;
    let new_key = u64::from(new_gen) << 32;
    // Simulate slot `idx` already reused at `new_gen` before the stale `old_gen` retirement runs.
    put_entry(&table, &ranged, idx, 25, new_key, Some((0x4000, 0x4100)));
    let (page, e) = table.made_with_page(idx).expect("page just initialized");
    assert_eq!(page.live.load(Acquire), 1);

    assert!(forgot_in(&table, &ranged, idx, old_gen).is_none());
    assert_eq!(e.key.load(Acquire), new_key, "newer generation key must stay published");
    assert_eq!(e.used.load(Relaxed), 25, "newer generation used stamp must stay intact");
    assert_eq!(page.live.load(Acquire), 1, "newer generation live count must stay intact");
    assert!(!e.view.load(Acquire).is_null(), "newer generation view pointer must stay intact");
    assert!(
        e.kept.lock().unwrap().as_ref().is_some_and(|k| (k.key >> 32) as u32 == new_gen),
        "newer generation kept view must remain installed"
    );
    assert!(
        ranged.lock().unwrap().as_ref().is_some_and(|r| r.by_id.contains_key(&idx)),
        "newer generation range entry must stay indexed"
    );

    // Positive control: retiring the newer generation itself clears and returns it.
    let ended = forgot_in(&table, &ranged, idx, new_gen)
        .expect("matching newer generation must retire");
    assert!(matches!(ended, Ended::Kept(_)));
    assert_eq!(e.key.load(Acquire), 0);
    assert_eq!(e.used.load(Relaxed), 0);
    assert_eq!(page.live.load(Acquire), 0);
    assert!(e.view.load(Acquire).is_null());
    assert!(e.kept.lock().unwrap().is_none());
    assert!(!ranged.lock().unwrap().as_ref().is_some_and(|r| r.by_id.contains_key(&idx)));
}

#[test]
#[ignore = "benchmark"]
fn bench_frameset_changed_scan_vs_filter() {
    use std::hint::black_box;
    use std::time::Instant;

    // Simulate 8 recording threads, each with 16,384 framed views in distinct 4 MiB transient arenas.
    let sets = 8usize;
    let per_set = 16_384usize;
    let boxed: Vec<Vec<Arc<(u64, u64, u32)>>> = (0..sets)
        .map(|t| {
            let base = 0x1_0000_0000u64 + (t as u64) * 0x1000_0000;
            (0..per_set)
                .map(|i| {
                    let a = base + (i as u64) * 256;
                    Arc::new((a, a + 256, i as u32))
                })
                .collect()
        })
        .collect();
    let filters_and_ranges: Vec<(RangeFilter, Vec<(u64, u64, u32)>)> = boxed
        .iter()
        .map(|v| {
            let f = RangeFilter::new();
            let mut r = Vec::with_capacity(v.len());
            for item in v {
                f.record(item.0, item.1);
                r.push(**item);
            }
            (f, r)
        })
        .collect();

    let iters = 2_000usize;
    // 1. Disjoint change inside global [FRAMED_FROM, FRAMED_TO) (between arena 3 and arena 4).
    let (q_disjoint_a, q_disjoint_b) = (0x1_3800_0000u64, 0x1_3801_0000u64);
    let t0 = Instant::now();
    let mut hits_old = 0usize;
    for _ in 0..iters {
        for v in &boxed {
            for f in v {
                if f.0 < q_disjoint_b && q_disjoint_a < f.1 {
                    hits_old += 1;
                }
            }
        }
    }
    let dt_old_disjoint = t0.elapsed();

    let t1 = Instant::now();
    let mut hits_new = 0usize;
    for _ in 0..iters {
        for (filter, ranges) in &filters_and_ranges {
            if !filter.may_meet(q_disjoint_a, q_disjoint_b) {
                continue;
            }
            for &(a, b, _) in ranges {
                if a < q_disjoint_b && q_disjoint_a < b {
                    hits_new += 1;
                }
            }
        }
    }
    let dt_new_disjoint = t1.elapsed();
    assert_eq!(black_box(hits_old), black_box(hits_new));

    // 2. Overlapping change hitting 1 of 8 arenas.
    let (q_hit_a, q_hit_b) = (0x1_2000_4000u64, 0x1_2000_5000u64);
    let t2 = Instant::now();
    let mut hits_old2 = 0usize;
    for _ in 0..iters {
        for v in &boxed {
            for f in v {
                if f.0 < q_hit_b && q_hit_a < f.1 {
                    hits_old2 += 1;
                }
            }
        }
    }
    let dt_old_hit = t2.elapsed();

    let t3 = Instant::now();
    let mut hits_new2 = 0usize;
    for _ in 0..iters {
        for (filter, ranges) in &filters_and_ranges {
            if !filter.may_meet(q_hit_a, q_hit_b) {
                continue;
            }
            for &(a, b, _) in ranges {
                if a < q_hit_b && q_hit_a < b {
                    hits_new2 += 1;
                }
            }
        }
    }
    let dt_new_hit = t3.elapsed();
    assert_eq!(black_box(hits_old2), black_box(hits_new2));

    eprintln!(
        "stage::changed (8 sets x 16k): disjoint {:.1} us -> {:.3} us ({:.0}x) | 1-set hit {:.1} us -> {:.1} us ({:.1}x)",
        dt_old_disjoint.as_secs_f64() * 1e6 / iters as f64,
        dt_new_disjoint.as_secs_f64() * 1e6 / iters as f64,
        dt_old_disjoint.as_secs_f64() / dt_new_disjoint.as_secs_f64(),
        dt_old_hit.as_secs_f64() * 1e6 / iters as f64,
        dt_new_hit.as_secs_f64() * 1e6 / iters as f64,
        dt_old_hit.as_secs_f64() / dt_new_hit.as_secs_f64(),
    );
}
