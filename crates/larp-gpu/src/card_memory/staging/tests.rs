use super::*;

thread_local! {
    static REFUSED: std::cell::RefCell<Option<Vec<u64>>> = const { std::cell::RefCell::new(None) };
}

pub(super) fn refuse(bytes: u64) -> bool {
    REFUSED.with_borrow_mut(|log| {
        let Some(log) = log else { return false };
        log.push(bytes);
        true
    })
}

#[test]
fn ordinary_make_retries_the_exact_size_without_a_device() {
    let mut staging = Staging::new("ordinary", |_, _| panic!("refused"));
    let want = staging.prepare_cut(4099).unwrap_err();
    REFUSED.set(Some(Vec::new()));
    let result = want.make();
    assert_eq!(REFUSED.take().unwrap(), [ARENA, 4099]);
    assert!(result.is_none());
}

#[test]
fn repeated_refusals_back_off_per_queue_and_probe_again() {
    let mut staging = Staging::new("busy", |_, _| {});
    for cut in 0..26 {
        let mut attempts = Vec::new();
        let want = staging.prepare_cut(17).unwrap_err();
        let bytes = want.make_with(|request| {
            attempts.push(request.bytes());
            request.own.then_some(request.bytes())
        }).unwrap();
        if matches!(cut, 0 | 1 | 9 | 17 | 25) {
            assert_eq!(attempts, [ARENA, 17]);
        } else {
            assert_eq!(attempts, [17]);
        }
        staging.accepted_dedicated(bytes);
        staging.accepted_dedicated(ARENA_PIECE_MOST + 1);
    }
    let mut other = Staging::new("other", |_, _| {});
    assert_eq!(other.prepare_cut(17).unwrap_err().bytes(), ARENA);
    let mut attempts = Vec::new();
    let want = staging.prepare_cut(17).unwrap_err();
    let recovered = want.make_with(|request| {
        attempts.push(request.bytes());
        (!request.own).then_some(request.bytes())
    });
    assert_eq!(attempts, [17, ARENA]);
    assert_eq!(recovered, Some(ARENA));
}

fn arena(id: usize, left: u64, waiting: u32, sent_in: u64) -> Option<Arena<usize>> {
    Some(Arena {
        buffer: id,
        data: std::ptr::null_mut(),
        used: ARENA - left,
        usage: Usage { waiting, sent_in, idle_since: None },
    })
}

#[test]
fn tightest_busy_tail_preserves_the_prefix_and_spares_the_free_arena() {
    let mut staging = Staging {
        arenas: vec![arena(0, 0, 0, 8), None, arena(2, 128, 1, 7), arena(3, 48, 0, 10)],
        current: Some(0),
        small_dedicated: 0,
        name: "tail test",
        made: |_, _| {},
    };
    let i = staging.next_arena(32, 8, true).unwrap();
    assert_eq!(i, 3);
    let tail = staging.arenas[i].as_mut().unwrap();
    assert_eq!(tail.append(32), ARENA - 48);
    assert_eq!(tail.append(16), ARENA - 16);
    assert_eq!(tail.used, ARENA);
    assert_eq!(tail.usage.waiting, 2);
    assert_eq!(tail.usage.sent_in, 10);
    assert_eq!(staging.arenas[0].as_ref().unwrap().used, ARENA);
    assert_eq!(staging.next_arena(128, 8, true), Some(2));
    assert_eq!(staging.next_arena(128, 8, false), Some(0));
    assert_eq!(staging.arenas[0].as_ref().unwrap().used, 0);
}

#[test]
fn tail_miss_only_rewinds_the_first_free_slot_and_ties_keep_the_last_fit() {
    let mut staging = Staging {
        arenas: vec![None, arena(1, 8, 0, 2), arena(2, 32, 0, 4), arena(3, 64, 0, 1), arena(4, 32, 1, 0)],
        current: None,
        small_dedicated: 0,
        name: "tail selection",
        made: |_, _| {},
    };
    assert_eq!(staging.next_arena(32, 2, true), Some(4));
    assert_eq!(staging.arenas[1].as_ref().unwrap().used, ARENA - 8);
    assert_eq!(staging.next_arena(48, 2, true), Some(1));
    assert_eq!(staging.arenas[1].as_ref().unwrap().used, 0);
    for (i, left) in [(2, 32), (3, 64), (4, 32)] {
        assert_eq!(staging.arenas[i].as_ref().unwrap().used, ARENA - left);
    }
}

#[test]
fn tail_waits_for_all_cuts_and_the_highest_fence_before_rewind_or_trim() {
    let mut staging = Staging {
        arenas: vec![arena(0, 32, 1, 12)],
        current: None,
        small_dedicated: 0,
        name: "tail test",
        made: |_, _| {},
    };
    assert_eq!(staging.next_arena(32, 12, true), Some(0));
    assert_eq!(staging.arenas[0].as_mut().unwrap().append(32), ARENA - 32);
    staging.taken(Some(0), 16);
    assert_eq!(staging.next_arena(16, 12, true), None);
    assert!(staging.trim(12, 0).is_empty());
    staging.taken(Some(0), 14);
    assert_eq!(staging.next_arena(16, 15, true), None);
    assert!(staging.trim(15, IDLE_MS).is_empty());
    assert_eq!(staging.arenas[0].as_ref().unwrap().used, ARENA);
    assert_eq!(staging.next_arena(16, 16, true), Some(0));
    let a = staging.arenas[0].as_mut().unwrap();
    assert_eq!(a.append(16), 0);
    staging.taken(Some(0), 17);
    assert!(staging.trim(17, IDLE_MS).is_empty());
    assert_eq!(staging.trim(17, 2 * IDLE_MS), [0]);
}

#[test]
fn busy_short_tail_and_failed_arena_retry_only_the_unpadded_bytes() {
    let mut staging = Staging {
        arenas: vec![arena(0, 0, 1, 0), arena(1, 16, 1, 0)],
        current: Some(0),
        small_dedicated: 0,
        name: "tail test",
        made: |_, _| {},
    };
    let want = staging.prepare_cut(17).unwrap_err();
    let mut attempts = Vec::new();
    let size = want.make_with(|request| {
        attempts.push(request.bytes());
        request.own.then_some(request.bytes())
    });
    assert_eq!(attempts, [ARENA, 17]);
    assert_eq!(size, Some(17));
    assert_eq!(staging.current, Some(0));
    assert_eq!(staging.arenas[1].as_ref().unwrap().used, ARENA - 16);
}

#[test]
fn upload_retries_only_a_failed_arena_at_exact_size() {
    const SMALL: u64 = 4099;
    const LARGE: u64 = ARENA_PIECE_MOST + 1;
    for (len, succeeds_on, expected) in [
        (SMALL, Some(1), &[(false, ARENA)][..]),
        (SMALL, Some(2), &[(false, ARENA), (true, SMALL)][..]),
        (SMALL, None, &[(false, ARENA), (true, SMALL)][..]),
        (LARGE, Some(1), &[(true, LARGE)][..]),
        (LARGE, None, &[(true, LARGE)][..]),
    ] {
        let mut staging = Staging::new("upload test", |_, _| {});
        let Err(want) = staging.cut(len) else {
            panic!("empty staging needs backing");
        };
        let mut attempts = Vec::new();
        let made = want.make_with(|request| {
            attempts.push((request.own, request.bytes()));
            (Some(attempts.len()) == succeeds_on).then_some(request.bytes())
        });
        assert_eq!(attempts, expected);
        assert_eq!(made, succeeds_on.map(|i| expected[i - 1].1));
    }
}

#[test]
fn a_spare_waits_for_every_piece_and_its_last_submission() {
    let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
    assert!(!usage.expired(12, 0, IDLE_MS));
    usage.waiting = 0;
    assert!(!usage.expired(11, 0, IDLE_MS));
    assert!(!usage.expired(12, 100, IDLE_MS));
    assert!(!usage.expired(12, 100 + IDLE_MS - 1, IDLE_MS));
    assert!(usage.expired(12, 100 + IDLE_MS, IDLE_MS));
}

#[test]
fn pressure_releases_the_current_arena_only_after_its_last_piece_finishes() {
    let mut staging = Staging {
        arenas: vec![arena(0, 16, 2, 0)],
        current: Some(0),
        small_dedicated: 0,
        name: "current",
        made: |_, _| {},
    };
    staging.taken(Some(0), 12);
    assert!(staging.trim_idle(12, 0, true).is_empty());
    assert!(staging.trim_idle(12, CURRENT_IDLE_MS, true).is_empty());
    staging.taken(Some(0), 14);
    assert!(staging.trim_idle(13, 2 * CURRENT_IDLE_MS, true).is_empty());
    assert!(staging.trim_idle(14, 3 * CURRENT_IDLE_MS, true).is_empty());
    let expires = 4 * CURRENT_IDLE_MS;
    assert!(staging.trim_idle(14, expires - 1, true).is_empty());
    assert_eq!(staging.trim_idle(14, expires, true), [0]);
    assert_eq!(staging.current, None);
    assert!(staging.arenas.is_empty());
    assert!(staging.prepare_cut(1).is_err());
}

#[test]
fn restart_after_pressure_can_use_a_dedicated_buffer() {
    let mut staging = Staging {
        arenas: vec![arena(0, 1 << 20, 0, 1)],
        current: Some(0),
        small_dedicated: 0,
        name: "restart",
        made: |_, _| {},
    };
    let len = 128 * 1024 + 1;
    assert!(staging.trim_idle(1, 0, true).is_empty());
    assert_eq!(staging.trim_idle(1, CURRENT_IDLE_MS, true), [0]);

    let want = staging.prepare_cut(len).unwrap_err();
    let mut attempts = Vec::new();
    let size = want.make_with(|request| {
        attempts.push(request.bytes());
        request.own.then_some(request.bytes())
    });
    assert_eq!(attempts, [ARENA, len]);
    assert_eq!(size, Some(len));
    assert_eq!(staging.current, None);
}

#[test]
fn new_cuts_and_pressure_recovery_restart_the_idle_period() {
    let mut staging = Staging {
        arenas: vec![arena(0, 32, 0, 0)],
        current: Some(0),
        small_dedicated: 0,
        name: "current",
        made: |_, _| {},
    };
    assert!(staging.trim_idle(0, 0, true).is_empty());
    staging.arenas[0].as_mut().unwrap().append(16);
    staging.taken(Some(0), 1);
    assert!(staging.trim_idle(1, CURRENT_IDLE_MS, true).is_empty());
    assert!(staging.trim_idle(1, 2 * CURRENT_IDLE_MS, false).is_empty());
    assert!(staging.trim_idle(1, 3 * CURRENT_IDLE_MS, true).is_empty());
    assert!(staging.has_room(16));
    assert_eq!(staging.trim_idle(1, 4 * CURRENT_IDLE_MS, true), [0]);
}

#[test]
fn a_full_spare_allowance_does_not_evict_a_warm_current_arena() {
    let mut staging = Staging {
        arenas: (0..=MAX_IDLE_ARENAS).map(|i| arena(i, 16, 0, 0)).collect(),
        current: Some(MAX_IDLE_ARENAS),
        small_dedicated: 0,
        name: "current",
        made: |_, _| {},
    };
    assert!(staging.trim_idle(0, 0, true).is_empty());
    let spares = staging.trim_idle(0, IDLE_MS, true);
    assert_eq!(spares, (0..MAX_IDLE_ARENAS).collect::<Vec<_>>());
    assert!(staging.has_room(16));
    let current = staging.trim_idle(0, CURRENT_IDLE_MS, true);
    assert_eq!(current, [MAX_IDLE_ARENAS]);
}

#[test]
fn expiring_the_current_arena_keeps_other_slots_stable() {
    let mut staging = Staging {
        arenas: vec![arena(0, 16, 0, 2), arena(1, 16, 1, 0)],
        current: Some(0),
        small_dedicated: 0,
        name: "current",
        made: |_, _| {},
    };
    assert!(staging.trim_idle(2, 0, true).is_empty());
    assert_eq!(staging.trim_idle(2, CURRENT_IDLE_MS, true), [0]);
    assert_eq!(staging.current, None);
    assert!(!staging.has_room(16));
    staging.taken(Some(1), 3);
    assert_eq!(staging.next_arena(16, 2, false), None);
    assert_eq!(staging.next_arena(16, 3, false), Some(1));
}

#[test]
fn trim_evicts_excess_idle_arenas_and_pops_trailing_none() {
    let make_arena = |id: usize, waiting: u32, sent_in: u64, idle_since: Option<u64>| {
        Some(Arena {
            buffer: id,
            data: std::ptr::null_mut(),
            used: ARENA,
            usage: Usage { waiting, sent_in, idle_since },
        })
    };
    let mut staging = Staging {
        arenas: vec![
            None,
            make_arena(1, 1, 5, Some(0)),
            make_arena(2, 0, 11, Some(0)),
            make_arena(3, 0, 5, Some(0)),
            make_arena(4, 0, 5, Some(0)),
            make_arena(5, 0, 5, Some(IDLE_MS)),
            make_arena(6, 0, 5, Some(IDLE_MS)),
            make_arena(7, 0, 5, Some(IDLE_MS)),
            make_arena(8, 0, 5, Some(IDLE_MS)),
            make_arena(9, 0, 5, Some(IDLE_MS)),
            make_arena(10, 0, 5, Some(IDLE_MS)),
            None,
        ],
        current: Some(3),
        small_dedicated: 0,
        name: "test upload",
        made: |_, _| {},
    };
    let released = staging.trim_idle(10, IDLE_MS + 1, false);
    assert_eq!(released, vec![4, 9, 10]);
    assert_eq!(staging.arenas.len(), 9);
    assert!(staging.arenas[0].is_none());
    assert!(staging.arenas[4].is_none());
}
