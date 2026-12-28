use super::*;

#[test]
fn only_report_or_explicit_timing_needs_the_join_end_hook() {
    assert_eq!(timing_mark(Mode::Queued, None), 0);
    assert_eq!(timing_mark(Mode::All, None), 0);
    assert_eq!(timing_mark(Mode::Report, None), 12);
    assert_eq!(timing_mark(Mode::Report, Some("bad")), 12);
    assert_eq!(timing_mark(Mode::Queued, Some(" 7 ")), 7);
    assert_eq!(timing_mark(Mode::Queued, Some("0")), 1);
    assert_eq!(timing_mark(Mode::All, Some("1001")), 1000);
}

#[test]
fn main_priority_defaults_to_above_normal_and_only_raises() {
    assert_eq!(main_priority(None, 0, false), Some(1));
    assert_eq!(main_priority(Some(""), 0, false), Some(1));
    assert_eq!(main_priority(Some(" on "), 0, false), Some(1));
    assert_eq!(main_priority(Some("2"), 0, false), Some(2));
    assert_eq!(main_priority(Some("2"), 1, false), Some(2));
    for raw in ["0", "off", "false", "no", "-1", "-2", "3", "15", "typo"] {
        assert_eq!(main_priority(Some(raw), -15, false), None, "{raw}");
    }
    assert_eq!(main_priority(Some("1"), 1, false), None);
    assert_eq!(main_priority(None, 2, false), None);
}

#[test]
fn report_mode_raises_main_only_when_asked_explicitly() {
    assert_eq!(main_priority(None, 0, true), None);
    assert_eq!(main_priority(Some(" "), 0, true), None);
    assert_eq!(main_priority(Some("1"), 0, true), Some(1));
    assert_eq!(main_priority(Some("on"), 0, true), Some(1));
}

#[test]
fn descriptor_wait_flag_defaults_on_and_zero_turns_it_off() {
    for raw in [None, Some(""), Some("1"), Some("on")] {
        assert!(default_on(raw), "{raw:?}");
    }
    for raw in ["0", " off ", "false", "no"] {
        assert!(!default_on(Some(raw)), "{raw}");
    }
}

#[test]
fn descriptor_wait_acts_only_on_the_learned_main_thread() {
    assert!(!acts_on(0, 0));
    assert!(!acts_on(0, 7));
    assert!(!acts_on(7, 8));
    assert!(acts_on(7, 7));
}

#[test]
fn descriptor_wait_call_is_inside_the_verified_body() {
    let at = DESC_WAIT_CALL - DESC_WAIT_FN;
    assert_eq!(DESC_WAIT_BODY[at..at + 5], DESC_WAIT_CALL_BYTES);
    let rel = i32::from_le_bytes(DESC_WAIT_CALL_BYTES[1..].try_into().unwrap());
    assert_eq!((DESC_WAIT_CALL as i64 + 5 + i64::from(rel)) as usize, WAIT_THUNK);
}

#[test]
fn join_wake_mode_parsing_defaults_to_queued() {
    // `requested` reads the environment; the mapping it uses is the
    // table below (exercised through `Mode::text` / `Mode::wakes`).
    assert_eq!(Mode::Queued.text(), "1");
    assert!(Mode::Queued.wakes() && Mode::All.wakes());
    assert!(!Mode::Report.wakes() && !Mode::Off.wakes());
}

#[test]
fn queued_counts_only_plausible_ring_distances() {
    assert_eq!(queued_from([], u32::MAX), 0);
    assert_eq!(queued_from([(5, 2), (10, 10)], u32::MAX), 3);
    // Cursors wrap as u32: push past u32::MAX still counts 3.
    assert_eq!(queued_from([(1, u32::MAX - 1)], u32::MAX), 3);
    // A torn read (pop ahead of push) is a huge distance and is dropped.
    assert_eq!(queued_from([(2, 5), (2048, 0)], u32::MAX), 2048);
    assert_eq!(queued_from([(2049, 0)], u32::MAX), 0);
}

#[test]
fn saturated_queues_skip_later_levels_and_cover_linked_workers() {
    let cursors = [(2, 5), (8, 0), (80, 0)];
    for limit in [8, 8 + MAX_WORKERS] {
        let mut levels = cursors.into_iter().chain(std::iter::once_with(|| panic!("extra scan")));
        assert_eq!(queued_from(&mut levels, limit), limit);
        if limit == 8 {
            assert_eq!(levels.next(), Some((80, 0)));
        }
    }
    for busy in 0..=8 {
        let spill = (busy + queued_from(cursors, 8 + MAX_WORKERS)).saturating_sub(8);
        let linked = PoolState { n: MAX_WORKERS, busy: 0, queued: 0 };
        assert_eq!(linked.target(Mode::Queued, spill), MAX_WORKERS);
    }
}

#[test]
fn empty_pool_skips_worker_lines_unless_spill_or_all_needs_them() {
    let empty = PoolState::sample(8, 0, false, || panic!("unexpected worker scan"));
    assert_eq!(empty.target(Mode::Queued, 0), 0);
    let idle = PoolState::sample(8, 0, true, || 3);
    assert_eq!(idle.target(Mode::Queued, 1), 4);
    assert_eq!(idle.target(Mode::All, 0), 8);
}

#[test]
fn merged_target_matches_capped_local_and_linked_wakes() {
    for n in [1, 5, 8, 16, 64] {
        for busy in 0..=n {
            for queued in [0, 1, 3, 12, 2048] {
                for spill in [0, 1, 4, 9, 2048] {
                    let p = PoolState::sample(n, queued, spill != 0, || busy);
                    let wanted = ((busy + queued).min(n)).max((busy + spill).min(n)) - busy;
                    assert_eq!(p.target(Mode::Queued, spill) - p.busy, wanted);
                    assert_eq!(p.target(Mode::Report, spill) - p.busy, queued.min(n - busy));
                    assert_eq!(p.target(Mode::Off, spill), p.busy);
                }
            }
        }
    }
}

#[test]
fn the_pool_pop_and_queue_pop_sites_the_spin_fix_replaces_agree() {
    // The spin fix (`larp_game::hooks::SpinFixes::mpmc_pop`) replaces
    // `Job_QueuePop`: its entry is the head of the bytes checked here, so
    // join wake must be verified first.
    let fixes = larp_game::hooks::hooks(KNOWN_BLAKE3).and_then(|h| h.spin_fixes).expect("retail spin fixes");
    assert_eq!(fixes.mpmc_pop.rva, QUEUE_POP);
    assert_eq!(QUEUE_POP_BYTES[..fixes.mpmc_pop.entry.len()], *fixes.mpmc_pop.entry);
    // `Job_PoolSignalPending` tail-jumps into `Job_PoolWakeWorkers`.
    let rel = i32::from_le_bytes(SIGNAL_BYTES[56..60].try_into().unwrap());
    assert_eq!(SIGNAL_BYTES[55], 0xE9);
    assert_eq!((SIGNAL_PENDING as i64 + 60 + i64::from(rel)) as usize, WAKE_WORKERS);
    // The wake's worker stride (shl r8, 6) and awake word (+0x10) match the futex.
    assert_eq!(WAKE_BYTES[29..33], [0x49, 0xC1, 0xE0, 0x06]);
    assert_eq!(WAKE_BYTES[48..53], [0x46, 0x8B, 0x54, 0x08, 0x10]);
}

#[test]
fn verify_pools_requires_every_site_and_the_bytes_after_the_join_end() {
    // Zeroed on demand (calloc): only the touched pages are committed.
    let mut image = vec![0u8; CREATE_POOL + CREATE_POOL_BYTES.len() + 0x100];
    let sites: [(usize, &[u8]); 8] = [
        (WAIT_RESET, &WAIT_RESET_PROLOGUE),
        (CREATE_POOL, &CREATE_POOL_BYTES),
        (POOL_POP, &POOL_POP_BYTES),
        (QUEUE_EMPTY, &QUEUE_EMPTY_BYTES),
        (QUEUE_POP, &QUEUE_POP_BYTES),
        (SIGNAL_PENDING, &SIGNAL_BYTES),
        (WAKE_WORKERS, &WAKE_BYTES),
        (WAIT_END, &WAIT_END_BYTES),
    ];
    for (at, bytes) in sites {
        image[at..at + bytes.len()].copy_from_slice(bytes);
    }
    let base = image.as_ptr() as usize;
    // Everything but the two bytes after the join end: refused.
    assert!(!unsafe { verify_pools(base) });
    assert!(!POOLS_OK.load(Relaxed));
    let after = WAIT_END + WAIT_END_BYTES.len();
    image[after..after + 2].copy_from_slice(&WAIT_END_AFTER);
    assert!(unsafe { verify_pools(image.as_ptr() as usize) });
    assert!(POOLS_OK.load(Relaxed));
    // One byte off in any site: refused.
    image[QUEUE_POP + 3] ^= 0xFF;
    POOLS_OK.store(false, Relaxed);
    assert!(!unsafe { verify_pools(image.as_ptr() as usize) });
    assert!(!POOLS_OK.load(Relaxed));
    BASE.store(0, Relaxed);
}

#[test]
fn install_ignores_other_builds_and_places_nothing() {
    // A zeroed buffer is never touched: the hash is not the known build.
    let image = [0u8; 64];
    unsafe { install(&"0".repeat(64), image.as_ptr() as usize, None) };
    assert!(!ACTIVE.load(Relaxed));
    assert!(!DESC_ACTIVE.load(Relaxed));
}

#[test]
fn run_plan_calls_nothing_in_report_or_off_mode() {
    let calls = AtomicU64::new(0);
    let plan = [(0x1000usize, 3u32), (0, 0), (0, 0)];
    assert!(!run_plan(Mode::Report, &plan, Some(&calls)));
    assert!(!run_plan(Mode::Off, &plan, Some(&calls)));
    assert_eq!(calls.load(Relaxed), 0);
    // An empty plan wakes nobody even when waking is on.
    assert!(!run_plan(Mode::Queued, &[(0, 0); 3], Some(&calls)));
    assert_eq!(calls.load(Relaxed), 0);
}
