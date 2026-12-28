use super::*;

#[cfg(not(feature = "diagnostics"))]
#[test]
fn a_large_buffer_answers_for_its_whole_slot_and_only_until_the_slot_ends() {
    if crate::texevents::registry_tests::run_isolated(
        "title_memory::pieces::tests::a_large_buffer_answers_for_its_whole_slot_and_only_until_the_slot_ends",
    ) {
        return;
    }
    const BASE: u64 = 1 << 40;
    // No range yet, then the ends of it.
    assert!(staying(BASE + LARGE).is_none());
    let Some([large, own]) = open_for_test(BASE, 4) else { return };
    assert!(staying(BASE - 1).is_none() && staying(BASE + 4 * LARGE).is_none());
    for address in [BASE + LARGE, BASE + LARGE + 0x1234, BASE + 2 * LARGE - 1] {
        let (copy, from, until) = staying(address).expect("a large buffer's");
        assert!(Arc::ptr_eq(copy, &large) && Arc::ptr_eq(copy, &answer(address).unwrap()));
        assert_eq!((from, until), (BASE + LARGE, BASE + 2 * LARGE));
    }
    // Its own buffer can go with its piece: only [`answer`] gives it.
    assert!(staying(BASE + 2 * LARGE).is_none());
    assert!(Arc::ptr_eq(&answer(BASE + 2 * LARGE).unwrap(), &own));
    assert!(staying(BASE).is_none() && answer(BASE).is_none());
}

#[test]
fn chunk_size_for_selects_2mib_on_tight_and_honors_valid_overrides() {
    for (tight, default) in [(true, 2 << 20), (false, 4 << 20)] {
        assert_eq!(chunk_size_for(tight, None), default);
        for (raw, mib) in [("1", 1), ("2", 2), ("4", 4), (" 2 ", 2)] {
            let chunk = chunk_size_for(tight, parse_chunk_override(raw));
            assert_eq!(chunk, mib << 20);
            assert!(chunk.is_multiple_of(64 << 10) && LARGE.is_multiple_of(chunk));
        }
        for invalid in ["", "0", "3", "8", "16", "-1", "2MB"] {
            assert_eq!(parse_chunk_override(invalid), None);
            assert_eq!(chunk_size_for(tight, parse_chunk_override(invalid)), default);
        }
    }
}

#[test]
fn upload_cursor_rechecks_after_racing_refill_and_preserves_alignment() {
    let mut bytes = vec![0_u8; UPLOAD as usize];
    let data = bytes.as_mut_ptr();
    let cursor = Mutex::new(None);
    let make = |buffer| Upload { buffer, data, used: 0 };
    let (buffer, offset, ptr) = cut_upload(&cursor, 17, || {
        let first = cut_upload(&cursor, 1, || Some(make(1))).unwrap();
        assert_eq!(first, (1, 0, data));
        Some(make(2))
    }).unwrap();
    assert_eq!((buffer, offset, ptr), (1, 16, data.wrapping_add(16)));
    assert_eq!(cursor.lock().unwrap().as_ref().unwrap().used, 48);
    cursor.lock().unwrap().as_mut().unwrap().used = UPLOAD - 16;
    assert!(cut_upload(&cursor, 17, || None).is_none());
    assert_eq!(cut_upload(&cursor, 16, || unreachable!()).unwrap().1, UPLOAD - 16);
    assert_eq!(cut_upload(&cursor, 1, || Some(make(3))).unwrap(), (3, 0, data));
}

#[test]
fn late_submission_pins_geometry_until_its_own_fence() {
    let mut grace = RecordingGrace::default();
    grace.released(10, 2);
    grace.released(10, 2);
    grace.released(11, 3);
    assert_eq!(grace.ready(12, (60, 60)), 0);
    // A previously recorded list reached submission in the grace window.
    assert_eq!(grace.ready(13, (63, 60)), 0);
    assert_eq!(grace.ready(14, (70, 62)), 0);
    assert_eq!(grace.ready(15, (72, 63)), 2);
    assert_eq!(grace.ready(16, (80, 70)), 1);
    assert_eq!(grace.ready(17, (90, 90)), 0);
    grace.released(18, 8);
    assert_eq!(grace.ready(25, (95, 95)), 0);
    assert_eq!(grace.ready(26, (96, 96)), 1);
}

fn piece(address: u64, system: usize, used: usize) -> Piece {
    Piece {
        id: address,
        slot: 0,
        offset: address,
        len: (used as u64).max(1).next_multiple_of(UNIT),
        system,
        used,
        object: address as usize,
        bind: 0,
        kind: Kind::Placed,
        written: false,
        span: None,
        #[cfg(feature = "diagnostics")]
        bound: false,
    }
}

fn insert(s: &mut State, bounds: &LiveBounds, address: u64, system: usize, used: usize) {
    bounds.insert(&mut s.pieces, address, piece(address, system, used));
    s.by_object.insert(address as usize, address);
    for part in system / REACH..=(system + used.max(1) - 1) / REACH {
        s.by_system.entry(part).or_default().push(address);
    }
}

#[test]
fn live_bounds_follow_both_edges_and_reopen_after_empty() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    assert!(!bounds.may_hold(0));
    for i in [4, 1, 8] {
        insert(&mut s, &bounds, i * UNIT, 0, 2 * UNIT as usize);
    }
    assert!(!bounds.may_hold(UNIT - 1));
    assert!(bounds.may_hold(UNIT));
    assert!(bounds.may_hold(10 * UNIT - 1));
    assert!(!bounds.may_hold(10 * UNIT));
    assert!(bounds.may_hold(3 * UNIT) && s.at(3 * UNIT).is_none());
    for i in [1, 8, 8] {
        bounds.remove(&mut s.pieces, i * UNIT);
    }
    assert_eq!(bounds.count.load(Relaxed), 1);
    assert!(!bounds.may_hold(4 * UNIT - 1));
    assert!(!bounds.may_hold(6 * UNIT));
    bounds.remove(&mut s.pieces, 4 * UNIT);
    assert!(!bounds.may_hold(4 * UNIT));
    insert(&mut s, &bounds, 0, 0, 0);
    assert!(bounds.may_hold(UNIT - 1));
    assert!(!bounds.may_hold(UNIT));
}

#[test]
fn concurrent_edge_churn_never_rejects_a_live_piece() {
    let bounds = LiveBounds::new();
    let mut s = State::default();
    insert(&mut s, &bounds, 4 * UNIT, 0, 1);
    let table = Mutex::new(s);
    let start = std::sync::Barrier::new(6);
    std::thread::scope(|scope| {
        for i in 1..=6 {
            let (table, bounds, start) = (&table, &bounds, &start);
            scope.spawn(move || {
                start.wait();
                for _ in 0..512 {
                    let at = i * UNIT;
                    if i != 4 {
                        bounds.insert(&mut table.lock().unwrap().pieces, at, piece(at, 0, 1));
                    }
                    assert!(bounds.may_hold(at));
                    assert!(bounds.may_hold(at + UNIT - 1));
                    assert!(bounds.may_hold(4 * UNIT));
                    assert!(!bounds.may_hold(7 * UNIT));
                    if i != 4 {
                        let mut s = table.lock().unwrap();
                        bounds.remove(&mut s.pieces, at).unwrap();
                    }
                }
            });
        }
    });
    assert_eq!(bounds.count.load(Relaxed), 1);
    assert!(!bounds.may_hold(4 * UNIT - 1));
    assert!(!bounds.may_hold(5 * UNIT));
}

#[test]
fn spanning_piece_meets_partial_queries_once_and_mutation_respects_gaps() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    insert(&mut s, &bounds, UNIT, 100, 5 * REACH);
    let next = 8 * REACH as u64;
    insert(&mut s, &bounds, next, 3 * REACH, 0);
    let found = s.meeting(2 * REACH + 17, 5 * REACH);
    assert_eq!(found.as_slice(), [UNIT, next]);
    assert!(!found.spilled());
    let end = UNIT + 5 * REACH as u64;
    s.at_mut(end - 1).unwrap().written = true;
    assert!(s.at(UNIT).unwrap().1.written);
    assert!(s.at_mut(end).is_none());
    assert!(!s.at_mut(next).unwrap().written);
}

#[test]
fn a_fill_without_upload_memory_goes_up_later_unless_its_piece_is_gone() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    insert(&mut s, &bounds, 0x1_0000, 0x10_0000, 0x1000);
    insert(&mut s, &bounds, 0x2_0000, 0x20_0000, 0x1000);
    let table = Mutex::new(Some(s));
    let owed = Mutex::new(Owed::new());
    let mut asked = Vec::new();
    let mut nowhere = |address, _, from, n, at| {
        asked.push((address, from, n, at));
        Went::Nowhere
    };
    fill(&table, &owed, 0x10_0100, 0x100, &mut nowhere);
    fill(&table, &owed, 0x10_0400, 0x100, &mut nowhere);
    fill(&table, &owed, 0x20_0000, 0x1000, &mut nowhere);
    assert_eq!(asked.len(), 3);
    // Still no memory: one try, and everything stays owed.
    asked.clear();
    send_owed(&table, &owed, |address, _, from, n, at| {
        asked.push((address, from, n, at));
        Went::Nowhere
    });
    assert_eq!(asked, [(0x1_0000, 0x10_0100, 0x400, 0x100)]);
    // The second piece ends, and its address goes to another making.
    {
        let mut g = table.lock().unwrap();
        let s = g.as_mut().unwrap();
        s.release(0x2_0000, &bounds);
        insert(s, &bounds, 0x2_0000, 0x30_0000, 0x1000);
        s.pieces.get_mut(&0x2_0000).unwrap().id = 7;
    }
    for expected in [&[(0x1_0000, 0x10_0100, 0x400, 0x100)][..], &[]] {
        asked.clear();
        send_owed(&table, &owed, |address, _, from, n, at| {
            asked.push((address, from, n, at));
            Went::Up
        });
        assert_eq!(asked, expected);
    }
}

#[test]
fn a_reservation_at_the_bound_is_refused_where_nobody_may_wait() {
    let pending = Mutex::new(PendingUploads::<u64, ()>::new());
    let drained = Condvar::new();
    let most = reserve_now(&pending, &drained, MOST).expect("nothing waits yet");
    assert!(reserve_now(&pending, &drained, 1).is_none());
    assert_eq!(pending.lock().unwrap().preparing, MOST, "a refusal charges nothing");
    drop(most);
    assert!(reserve_now(&pending, &drained, 1).is_some());
    assert_eq!(pending.lock().unwrap().preparing, 0);
}

#[test]
fn a_piece_made_without_its_bytes_is_not_kept() {
    for went in [Went::Up, Went::Nowhere, Went::Zeros] {
        assert_eq!(went.keeps(true), went == Went::Up);
        assert!(went.keeps(false), "off: kept as before");
    }
}

#[test]
fn only_the_piece_that_was_made_is_given_back() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    insert(&mut s, &bounds, UNIT, 0, 4096);
    insert(&mut s, &bounds, 32 * UNIT, 4096, 4096);
    // (The tests' pieces have their address for an id.)
    s.give_back(UNIT, 32 * UNIT, &bounds);
    s.give_back(2 * UNIT, 2 * UNIT, &bounds);
    assert_eq!((s.pieces.len(), s.resting.len()), (2, 0));
    s.give_back(UNIT, UNIT, &bounds);
    assert!(s.at(UNIT).is_none() && s.at(32 * UNIT).is_some());
    assert_eq!((s.by_object.len(), s.resting.len()), (1, 1));
    // Its space rests like any released piece's: recorded lists may name it.
    assert_eq!(s.by_system[&0], [32 * UNIT]);
    s.give_back(UNIT, UNIT, &bounds);
    assert_eq!(s.resting.len(), 1);
}

#[test]
fn whole_pages_are_taken_once_in_address_order() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    insert(&mut s, &bounds, 3 * UNIT, REACH - 1, 2);
    insert(&mut s, &bounds, UNIT, 2 * REACH - 1, 2);
    insert(&mut s, &bounds, 2 * UNIT, 2 * REACH, 0);
    insert(&mut s, &bounds, 4 * UNIT, 3 * REACH, 1);
    let expected = s.meeting(REACH, 3 * REACH);
    assert_eq!(expected.as_slice(), [UNIT, 2 * UNIT, 3 * UNIT]);
    let taken = s.take_for_release(REACH, 3 * REACH);
    assert_eq!(taken, expected.as_slice());
    assert!(!s.by_system.contains_key(&1));
    assert!(!s.by_system.contains_key(&2));
    assert_eq!(s.by_system[&0], [3 * UNIT]);
    for address in taken {
        s.release(address, &bounds);
    }
    assert!(!s.by_system.contains_key(&0));
    assert_eq!(s.by_system[&3], [4 * UNIT]);
    assert_eq!(s.by_object.len(), 1);
    let units: Vec<_> = s
        .resting
        .iter()
        .map(|rest| match rest {
            Rest::Units(_, first, _, _) => *first,
            Rest::Own(_) => panic!("expected a piece of the shared buffer"),
        })
        .collect();
    assert_eq!(units, [1, 2, 3]);
}

#[test]
fn partial_page_release_preserves_unrelated_pieces() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    insert(&mut s, &bounds, UNIT, 0, 4096);
    insert(&mut s, &bounds, 32 * UNIT, 4096, 4096);
    insert(&mut s, &bounds, 64 * UNIT, 8192, 4096);
    assert_eq!(s.take_for_release(0, 4096), [UNIT]);
    assert_eq!(s.take_for_release(8192, REACH), [64 * UNIT]);
    assert_eq!(s.take_for_release(4096, 8192), [32 * UNIT]);
    assert_eq!(s.by_system[&0], [UNIT, 32 * UNIT, 64 * UNIT]);
}

#[test]
fn dense_and_empty_pages_select_the_same_pieces_as_meeting() {
    let mut s = State::default();
    let bounds = LiveBounds::new();
    for i in (0..2048).rev() {
        insert(&mut s, &bounds, (i as u64 + 1) * UNIT, REACH + 32 * i, 32);
    }
    let expected = s.meeting(0, 3 * REACH);
    assert_eq!(expected.len(), 2048);
    assert_eq!(s.take_for_release(0, 3 * REACH), expected.as_slice());
    assert!(s.by_system.is_empty());
    for address in expected {
        s.release(address, &bounds);
    }
    assert_eq!(s.resting.len(), 2048);
    assert!(s.take_for_release(0, 3 * REACH).is_empty());
}
