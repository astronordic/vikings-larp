use super::*;

#[test]
fn sent_only_sweeps_wait_for_progress_unless_just_appended_a_retired_stamp() {
    assert_eq!(next_prune(7, 9, true), 8);
    assert_eq!(next_prune(7, 9, false), 8);
    assert_eq!(next_prune(7, 7, true), 7);
    assert_eq!(next_prune(0, 0, true), 0);
    assert_eq!(next_prune(0, 0, false), 1);
    assert_eq!(next_prune(u64::MAX, 0, false), u64::MAX);
}

#[test]
fn calm_batches_rotate_and_pressure_checks_the_whole_registry() {
    let live: Vec<_> = (0..CALM_PROBES * 3).map(Arc::new).collect();
    let cards: Vec<_> = live.iter().map(Arc::downgrade).collect();
    let next = AtomicUsize::new(0);
    let calm = CardIdle { ms: CARD_CALM_ROOMY_IDLE_MS, frames: CARD_CALM_ROOMY_IDLE_FRAMES };
    for i in 0..cards.len() / CALM_CANDIDATES {
        let batch = card_candidates(&cards, &next, calm, |v| Some(**v));
        assert_eq!(batch.len(), CALM_CANDIDATES);
        assert_eq!(batch[0].0, i * CALM_CANDIDATES);
    }
    let mut checked = 0;
    let empty = card_candidates(&cards, &next, calm, |_| { checked += 1; None::<()> });
    assert!(empty.is_empty());
    assert_eq!(checked, CALM_PROBES);
    assert_eq!(card_candidates(&cards, &next, CardIdle::ms(500), |_| Some(())).len(), cards.len());
}

#[test]
fn empty_window_sweep_refreshes_the_ram_gate_and_prunes_dead_cards() {
    let loose = RwLock::new(BTreeMap::<_, Arc<()>>::new());
    let live = Arc::new(());
    let dead = Arc::new(());
    let carded = Mutex::new(vec![Arc::downgrade(&dead), Arc::downgrade(&live)]);
    drop(dead);
    let mut sampled = false;
    let_go_idle_from(
        &loose,
        &carded,
        |have_windows| {
            assert!(!have_windows);
            assert!(loose.try_write().is_ok());
            assert!(carded.try_lock().is_ok());
            sampled = true;
            None
        },
        |_, _| panic!("checked an empty map"),
        |_| panic!("retired an empty batch"),
    );
    assert!(sampled);
    let cards = carded.lock().unwrap();
    assert_eq!(cards.len(), 1);
    assert!(cards[0].ptr_eq(&Arc::downgrade(&live)));
}

#[test]
fn handout_during_sampling_prevents_eviction_but_not_card_pruning() {
    let key = (1, 4);
    let loose = RwLock::new(BTreeMap::from([(key, Arc::new(4))]));
    let live = Arc::downgrade(&loose.read().unwrap()[&key]);
    let dead = Arc::new(0);
    let carded = Mutex::new(vec![Arc::downgrade(&dead), live.clone()]);
    drop(dead);
    let mut held = None;
    let_go_idle_from(
        &loose,
        &carded,
        |have_windows| {
            assert!(have_windows);
            held = Some(loose.try_write().unwrap()[&key].clone());
            Some(0)
        },
        |_, _| panic!("checked a window held by a second owner"),
        |_| panic!("retired a live window"),
    );
    assert!(Arc::ptr_eq(&loose.read().unwrap()[&key], &held.unwrap()));
    let cards = carded.lock().unwrap();
    assert_eq!(cards.len(), 1);
    assert!(cards[0].ptr_eq(&live));
}

#[test]
fn eligibility_is_locked_and_retirement_uses_one_unlocked_batch() {
    for (available, expected_ms) in [(None, 10_000), (Some(0), 2_000), (Some(3 << 30), 5_000)] {
        let loose = RwLock::new(BTreeMap::from([
            ((1, 4), Arc::new(4)),
            ((2, 8), Arc::new(8)),
            ((3, 20), Arc::new(20)),
        ]));
        let mut retired = Vec::new();
        let_go_idle_from(
            &loose,
            &Mutex::new(Vec::new()),
            |_| available,
            |window, idle_ms| {
                assert!(loose.try_read().is_err());
                assert_eq!(idle_ms, expected_ms);
                *window != 8
            },
            |gone| {
                let map = loose.try_write().unwrap();
                assert_eq!(map.len(), 1);
                assert!(map.contains_key(&(2, 8)));
                retired = gone;
            },
        );
        assert_eq!(retired, [Arc::new(4), Arc::new(20)]);
    }
}

#[test]
fn idle_sweep_skips_write_lock_when_pre_filter_finds_no_candidates() {
    let key = (1, 4);
    let loose = RwLock::new(BTreeMap::from([(key, Arc::new(4))]));
    let dead = Arc::new(0);
    let carded = Mutex::new(vec![Arc::downgrade(&dead)]);
    drop(dead);
    // Hold a shared read guard across the sweep: if `let_go_idle_with`
    // attempted `loose.write()`, this would deadlock; instead it skips
    // the write lock and still prunes dead entries from `carded`.
    let _reader = loose.read().unwrap();
    let_go_idle_with(
        &loose,
        &carded,
        |have_windows| {
            assert!(have_windows);
            Some(0)
        },
        |_, _| false,
        |_, _| panic!("write-locked idle check ran with no candidates"),
        |_| panic!("retired an empty batch"),
    );
    assert!(carded.lock().unwrap().is_empty());
    assert_eq!(loose.read().unwrap().len(), 1);
}

#[test]
fn card_pressure_past_sixty_percent_shortens_the_idle_time() {
    let card = |used, budget| Some(crate::cardmem::Figures { budget, system: budget, used });
    const GIB: u64 = 1 << 30;
    assert_eq!(idle_ms_on_card(10_000, None), 10_000);
    assert_eq!(idle_ms_on_card(10_000, card(6 * GIB, 10 * GIB)), 10_000);
    assert_eq!(idle_ms_on_card(10_000, card(6 * GIB + 1, 10 * GIB)), CARD_PRESSED_IDLE_MS);
    assert_eq!(idle_ms_on_card(5_000, card(10 * GIB, 16 * GIB)), CARD_PRESSED_IDLE_MS);
    // On <= 12 GiB past 70% used, idle time tightens further to CARD_TIGHT_IDLE_MS.
    assert_eq!(idle_ms_on_card(5_000, card(9 * GIB, 10 * GIB)), CARD_TIGHT_IDLE_MS);
    // Shorter RAM-pressed times stand.
    assert_eq!(idle_ms_on_card(1_000, card(9 * GIB, 10 * GIB)), 1_000);
    // No budget: no pressure signal.
    assert_eq!(idle_ms_on_card(10_000, card(9 * GIB, 0)), 10_000);
    assert_eq!(idle_ms_on_card(10_000, card(u64::MAX, u64::MAX - 1)), CARD_PRESSED_IDLE_MS);
}

#[test]
fn pressure_and_low_budget_tighten_copies_placement_and_reclaim() {
    let card = |used, budget| Some(crate::cardmem::Figures { budget, system: budget, used });
    const GIB: u64 = 1 << 30;

    // Pressure gates new optional carded/mapped Pool::Copies allocations.
    assert!(pressure_allows_card_alloc(0));
    assert!(!pressure_allows_card_alloc(1));
    assert!(!pressure_allows_card_alloc(3));

    // 12 GiB card past 70% tightens idle timeout to 2 s; pressure 1 -> 1 s; pressure 2+ -> 0.5 s.
    assert_eq!(idle_ms_on_card_with_pressure(10_000, card(9 * GIB, 12 * GIB), 0), CARD_TIGHT_IDLE_MS);
    assert_eq!(idle_ms_on_card_with_pressure(10_000, card(5 * GIB, 12 * GIB), 0), 10_000);
    assert_eq!(idle_ms_on_card_with_pressure(10_000, card(5 * GIB, 16 * GIB), 1), CARD_PRESSURE_IDLE_MS);
    assert_eq!(idle_ms_on_card_with_pressure(10_000, card(5 * GIB, 16 * GIB), 2), CARD_HIGH_PRESSURE_IDLE_MS);
    assert_eq!(idle_ms_on_card_with_pressure(250, card(5 * GIB, 16 * GIB), 2), 250);

    // Carded BUFFERS reclaim: short on <= 12 GiB, >60%, or pressure >= 1;
    // long (30 s and 600 frames) on roomy calm cards; off with no figures.
    let short = |ms| Some(CardIdle::ms(ms));
    let roomy = Some(CardIdle { ms: CARD_CALM_ROOMY_IDLE_MS, frames: CARD_CALM_ROOMY_IDLE_FRAMES });
    assert_eq!(carded_idle_ms(10_000, None, 0), None);
    assert_eq!(carded_idle_ms(10_000, card(5 * GIB, 0), 0), None);
    assert_eq!(carded_idle_ms(10_000, card(9 * GIB, 16 * GIB), 0), roomy);
    assert_eq!(carded_idle_ms(10_000, card(2 * GIB, 24 * GIB), 0), roomy);
    assert_eq!(carded_idle_ms(10_000, card(10 * GIB, 16 * GIB), 0), short(CARD_PRESSED_IDLE_MS));
    assert_eq!(carded_idle_ms(10_000, card(5 * GIB, 12 * GIB), 0), short(CARD_CALM_LOW_BUDGET_IDLE_MS));
    assert_eq!(carded_idle_ms(10_000, card(9 * GIB, 12 * GIB), 0), short(CARD_TIGHT_IDLE_MS));
    assert_eq!(carded_idle_ms(10_000, card(10 * GIB, 16 * GIB), 1), short(CARD_PRESSURE_IDLE_MS));
    assert_eq!(carded_idle_ms(10_000, card(10 * GIB, 16 * GIB), 3), short(CARD_HIGH_PRESSURE_IDLE_MS));
    // The roomy timeout is the longest of all: a calm card never lets a
    // mirror go sooner than a pressed one would.
    for (used, budget, pressure) in [(10, 16, 0), (5, 12, 0), (9, 12, 0), (10, 16, 1), (10, 16, 3)] {
        let idle = carded_idle_ms(10_000, card(used * GIB, budget * GIB), pressure).unwrap();
        assert!(idle.ms <= CARD_CALM_ROOMY_IDLE_MS && idle.frames <= CARD_CALM_ROOMY_IDLE_FRAMES);
    }

    // Eviction predicate rejects every non-mirror or in-flight/referenced state.
    assert!(card_evictable_state(false, false, false, false, false, false, true, false, false, false, || true, true));
    assert!(!card_evictable_state(
        false, false, false, false, false, false, true, false, false, false,
        || panic!("queried references of an active mirror"), false,
    ));
    for bit in 0..12 {
        let mut flags = [false, false, false, false, false, false, true, false, false, false, true, true];
        flags[bit] = !flags[bit];
        assert!(
            !card_evictable_state(
                flags[0], flags[1], flags[2], flags[3], flags[4], flags[5],
                flags[6], flags[7], flags[8], flags[9], || flags[10], flags[11],
            ),
            "flipping flag {bit} must prevent eviction"
        );
    }
}

#[test]
fn unmapped_memory_lets_go_of_windows_within_it_and_idle_ones_meeting_it() {
    const MIB: u64 = 1 << 20;
    // (idle, owned): the window's value says how it may go.
    let loose = RwLock::new(BTreeMap::from([
        ((0, 4 * MIB), Arc::new((true, false))),
        ((4 * MIB, 4 * MIB), Arc::new((false, false))),
        ((8 * MIB, 4 * MIB), Arc::new((false, false))),
        ((12 * MIB, 4 * MIB), Arc::new((true, false))),
        ((16 * MIB, 4 * MIB), Arc::new((true, true))),
        ((20 * MIB, 4 * MIB), Arc::new((true, false))),
    ]));
    let longest = AtomicU64::new(4 * MIB);
    // A list still holds the window at 8 MiB.
    let held = loose.read().unwrap()[&(8 * MIB, 4 * MIB)].clone();
    let may_go = |w: &(bool, bool), within: bool| !w.1 && (within || w.0);
    // Unmapped: [2 MiB, 18 MiB). Within it: 4, 8 (held), 12. Meeting
    // it: 0 (idle), 16 (owned); nothing from 18 MiB on is looked at.
    let gone = take_unmapped(&loose, &longest, 2 * MIB, 16 * MIB, may_go);
    let map = loose.read().unwrap();
    assert_eq!(map.keys().copied().collect::<Vec<_>>(), [(8 * MIB, 4 * MIB), (16 * MIB, 4 * MIB), (20 * MIB, 4 * MIB)]);
    assert_eq!(gone.len(), 3);
    drop(map);
    // A window that is not idle and only meets the range stays.
    let busy = RwLock::new(BTreeMap::from([((0, 4 * MIB), Arc::new((false, false)))]));
    assert!(take_unmapped(&busy, &longest, 2 * MIB, MIB, may_go).is_empty());
    assert_eq!(busy.read().unwrap().len(), 1);
    // Nothing meets an empty or a far range.
    assert!(take_unmapped(&busy, &longest, 2 * MIB, 0, |_, _| true).is_empty());
    assert!(take_unmapped(&busy, &longest, 64 * MIB, MIB, |_, _| true).is_empty());
    drop(held);
}

#[test]
fn unmapped_windows_need_no_lock_when_none_may_go() {
    let loose = RwLock::new(BTreeMap::from([((0, 4096), Arc::new(()))]));
    let _reader = loose.read().unwrap();
    // Would deadlock on `loose.write()` with a candidate.
    assert!(take_unmapped(&loose, &AtomicU64::new(4096), 0, 4096, |_, _| false).is_empty());
}
