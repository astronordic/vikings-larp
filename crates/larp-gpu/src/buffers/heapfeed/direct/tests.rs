use super::{COPY_SPAN, Held, Marks, PAGE, PENDING, SPAN, Verdict, mapped_heap_allowed, may_write};

#[test]
fn idle_probe_never_releases_an_open_cut_or_either_drain_of_this_submission() {
    for (cut, executed) in [(8, 7), (9, 9), (10, 10)] {
        assert_eq!(super::confirmed_cut(9, cut, executed, || panic!("no probe")), None);
    }
    assert_eq!(super::confirmed_cut(9, 8, 8, || false), None);
    let done = super::confirmed_cut(9, 8, 8, || true).unwrap();
    assert_eq!(done, 8);
    assert!(super::may_write(8, 8, done, 8));
    assert!(!super::may_write(9, 8, done, 8));
    assert!(!super::may_write(super::PENDING, 8, done, 8));
}

#[test]
fn partial_replay_keeps_unfinished_generations_held_lines_and_whole_viewer_stripes() {
    let m = Marks::new(3 * SPAN);
    m.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
    let mut held = Held::new();
    for n in 1..=10 {
        let a = n * 128;
        m.queued(a, a + 1, 0);
        m.sent([(a as u64, 1)].into_iter(), n as u64);
    }
    held.hold(PAGE + 10, PAGE + 11);
    m.wrote(SPAN + 1, SPAN + 2, 8);
    for done in 0..=10 {
        let end = 2 * SPAN + 9;
        let blocked = m.conflict_span(37, end, done, 10, &held).unwrap();
        assert_eq!(blocked.end, if done < 9 { 2 * SPAN } else { PAGE + COPY_SPAN });
        for at in (0..end).step_by(COPY_SPAN) {
            let a = at.max(37);
            let b = (at + COPY_SPAN).min(end);
            if m.check(a, b, done, 10) != Verdict::InPlace || held.holds(a, b) {
                assert!(blocked.start <= a && b <= blocked.end);
            }
        }
    }
    held.clear();
    assert_eq!(m.conflict_span(3, 3 * SPAN, 10, 10, &held), None);
}

/// What [`super::post_cut_by_marks`] rests on: to the marks a submission is
/// in flight from its cut, whether the card has it yet or not.
#[test]
fn a_submission_cut_and_not_executed_is_in_flight_to_the_marks() {
    let m = Marks::new(4 * SPAN);
    m.sent([(0, 4 * SPAN as u64)].into_iter(), 0);
    // For submission 4: written in place, and by a queued copy it takes.
    m.wrote(100, 192, 3);
    m.queued(SPAN, SPAN + 92, 3);
    m.sent([(SPAN as u64, 92)].into_iter(), 4);
    assert_eq!(m.check(100, 192, 3, 4), Verdict::InFlight);
    assert_eq!(m.check(SPAN, SPAN + 92, 3, 4), Verdict::CopyPending);
    // Written behind its cut: first seen by 5, and held back from 5's cut on.
    assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 3, 4), Verdict::InPlace);
    m.wrote(2 * SPAN, 2 * SPAN + 92, 4);
    assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 3, 4), Verdict::InPlace);
    assert_eq!(m.check(2 * SPAN, 2 * SPAN + 92, 4, 5), Verdict::InFlight);
    for s in 0..3 {
        assert_eq!(m.check(s * SPAN, s * SPAN + 192, 5, 5), Verdict::InPlace);
    }
}

#[test]
fn by_lines_a_cut_holds_back_the_lines_written_and_not_the_rest_of_their_stripe() {
    let (stripes, lined) = (Marks::with(3 * SPAN, false), Marks::with(3 * SPAN, true));
    let held = Held::new();
    for m in [&stripes, &lined] {
        m.sent([(0, 3 * SPAN as u64)].into_iter(), 0);
        // Records of 92 bytes, 600 apart: submission 4 is the first to see them.
        for at in (0..SPAN / 2).step_by(600) {
            assert_eq!(m.check(at, at + 92, 0, 3), Verdict::InPlace);
            m.wrote_after(at, at + 92, 0, 3);
        }
        // Written again before the cut of 4, after it, and once 4 is done.
        assert_eq!(m.check(600, 692, 0, 3), Verdict::InPlace);
        assert_eq!(m.check(600, 692, 0, 4), Verdict::InFlight);
        assert_eq!(m.check(600, 692, 4, 4), Verdict::InPlace);
    }
    let queued = |m: &Marks| {
        (SPAN / 2..SPAN - 92).step_by(600).filter(|&at| m.check(at, at + 92, 0, 4) != Verdict::InPlace).count()
    };
    assert_eq!((queued(&stripes), queued(&lined)), (55, 0));
    // Bytes beside a record but on its line stay with it, the next line does not.
    assert_eq!(lined.check(600 + 92, 703, 0, 4), Verdict::InFlight);
    assert_eq!(lined.check(704, 720, 0, 4), Verdict::InPlace);
    assert_eq!(lined.conflict_span(500, 900, 0, 4, &held), Some(576..704));
    // Whole stripes and their partial ends.
    lined.wrote_after(SPAN - 64, 2 * SPAN + 100, 4, 4);
    assert_eq!(lined.check(SPAN + 9000, SPAN + 9001, 4, 5), Verdict::InFlight);
    assert_eq!(lined.check(SPAN - 1, SPAN, 4, 5), Verdict::InFlight);
    assert_eq!(lined.check(SPAN - 128, SPAN - 64, 4, 5), Verdict::InPlace);
    assert_eq!(lined.check(2 * SPAN + 127, 2 * SPAN + 128, 4, 5), Verdict::InFlight);
    assert_eq!(lined.check(2 * SPAN + 128, 3 * SPAN, 4, 5), Verdict::InPlace);
    assert_eq!(lined.check(0, 3 * SPAN, 5, 5), Verdict::InPlace);
}

/// Against the first viewer of every single line: a write is held back
/// exactly when a submission in flight is the first to see one of its lines.
#[test]
fn by_lines_the_guess_is_exact_for_every_write_in_place() {
    let m = Marks::with(3 * SPAN, true);
    m.sent([(0, 3 * SPAN as u64)].into_iter(), 0);
    let mut viewer = vec![0u64; 3 * SPAN / COPY_SPAN];
    let mut seed = 0x51f1_5e2d_u32;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n
    };
    let (mut done, mut cut, mut placed, mut held_back) = (0u64, 0u64, 0, 0);
    for turn in 0..60_000 {
        if turn % 40 == 39 {
            cut += 1;
            // At most seven unfinished, as many as a page tells apart.
            done = done.max(cut.saturating_sub(1 + next(7) as u64));
        }
        let len = if next(500) == 0 { SPAN + next(SPAN) } else { 1 + next(400) };
        let at = next(3 * SPAN - len);
        let touched = at / COPY_SPAN..(at + len).div_ceil(COPY_SPAN);
        let busy = viewer[touched.clone()].iter().any(|&v| v > done && v <= cut);
        let expected = if busy { Verdict::InFlight } else { Verdict::InPlace };
        assert_eq!(m.check(at, at + len, done, cut), expected, "turn {turn}");
        if busy {
            held_back += 1;
        } else {
            placed += 1;
            m.wrote_after(at, at + len, done, cut);
            viewer[touched].fill(cut + 1);
        }
    }
    assert!(placed > 10_000 && held_back > 1_000, "{placed} {held_back}");
}

#[test]
fn partial_replays_match_serial_captures_despite_deferred_overlapping_drains() {
    use super::super::{SmallWrite, recover_lines};
    let m = Marks::new(3 * SPAN);
    m.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
    m.wrote(SPAN, SPAN + 1, 4);
    let mut seed = 0x9135a83du32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize
    };
    let mut expected = vec![0; 3 * SPAN];
    let mut card = expected.clone();
    let mut scratch = Vec::new();
    let mut staged = Vec::new();
    let mut partial = 0;
    for _ in 0..2 {
        let mut pending = Vec::new();
        for _ in 0..400 {
            let len = 1 + next() % 1500;
            let at = next() % (card.len() - len);
            let offset = scratch.len();
            scratch.extend((0..len).map(|_| next() as u8));
            expected[at..at + len].copy_from_slice(&scratch[offset..]);
            pending.push(SmallWrite { at: at as u64, len: len as u32, scratch_off: offset as u32 });
        }
        let mut held = Held::new();
        recover_lines(&mut pending, &mut held, |w, held| {
            let a = w.at as usize;
            let b = a + w.len as usize;
            if next() % 10 == 0 {
                return Some(a..b);
            }
            let busy = m.conflict_span(a, b, 4, 5, held);
            partial += usize::from(busy.as_ref().is_some_and(|r| r.len() < b - a));
            busy
        }, |w| {
            let n = w.len as usize;
            card[w.at as usize..][..n].copy_from_slice(&scratch[w.scratch_off as usize..][..n]);
        });
        for w in pending {
            m.queued(w.at as usize, w.at as usize + w.len as usize, 4);
            m.sent([(w.at, w.len as u64)].into_iter(), 6);
            staged.push(w);
        }
    }
    assert!(partial > 0);
    for w in staged {
        let n = w.len as usize;
        card[w.at as usize..][..n].copy_from_slice(&scratch[w.scratch_off as usize..][..n]);
    }
    assert!(card == expected);
}

#[test]
fn hot_page_retires_each_cut_even_with_two_drains_and_constant_backlog() {
    let m = Marks::new(PAGE);
    m.sent([(0, PAGE as u64)].into_iter(), 0);
    for cut in 1..=128u64 {
        let done = cut.saturating_sub(6);
        for i in 0..2 {
            let line = (cut as usize * 2 + i) % 64;
            let from = line * COPY_SPAN;
            m.queued(from, from + 1, done);
            m.sent([(from as u64, 1)].into_iter(), cut);
        }
        for age in 0..cut.min(32) {
            let from = ((cut - age) as usize * 2 % 64) * COPY_SPAN;
            let want = if age >= 6 { Verdict::InPlace } else { Verdict::CopyPending };
            assert_eq!(m.check(from, from + 2 * COPY_SPAN, done, cut), want, "cut {cut}, age {age}");
        }
    }
}

#[test]
fn overflowing_history_keeps_every_unfinished_line() {
    let m = Marks::new(PAGE);
    m.sent([(0, PAGE as u64)].into_iter(), 0);
    for n in 1..=64 {
        let at = (n - 1) * COPY_SPAN;
        m.queued(at, at + 1, 0);
        m.sent([(at as u64, 1)].into_iter(), n as u64);
    }
    for n in 1..=64 {
        let at = (n - 1) * COPY_SPAN;
        assert_eq!(m.check(at, at + 1, n as u64 - 1, 64), Verdict::CopyPending);
    }
    assert_eq!(m.check(0, PAGE, 64, 64), Verdict::InPlace);
}

#[test]
fn recovery_drops_stale_fill_but_keeps_both_drains_and_pending_staging() {
    let m = Marks::new(PAGE);
    m.sent([(0, PAGE as u64)].into_iter(), 1);
    let p = &m.copy[0];
    p.recovered(1, 2, 1);
    p.recovered(2, 2, 1);
    assert!(!p.holds(4, 1));
    assert!(p.holds(1, 1) && p.holds(2, 1));
    p.queued(4, 1);
    p.recovered(8, 2, 1);
    assert!(p.holds(4, 2) && p.holds(8, 2));
    p.sent(4, 2);
    assert!(p.holds(8, 1) && !p.holds(u64::MAX, 2));
}

#[test]
fn normal_suffix_can_retry_while_open_cut_snapshots_still_wait() {
    let m = Marks::new(SPAN * 2);
    m.sent([(0, (SPAN * 2) as u64)].into_iter(), 0);
    m.wrote(SPAN, SPAN + 92, 3);
    assert_eq!(m.check(SPAN, SPAN + 92, 3, 7), Verdict::InFlight);
    assert_eq!(super::replay_prefix(7, 7, 4, 92), 92);
    assert_eq!(m.check(SPAN, SPAN + 92, 4, 7), Verdict::InPlace);
    assert_eq!(super::replay_prefix(7, 6, 7, 92), 92);
    assert_eq!(super::replay_prefix(7, 7, 7, 92), 0);
}

#[test]
fn replay_beside_a_live_copy_keeps_its_own_retirement_number() {
    let m = Marks::new(PAGE);
    m.sent([(0, PAGE as u64)].into_iter(), 0);
    m.queued(0, 1, 0);
    m.sent([(0, 1)].into_iter(), 5);
    m.copy[0].recovered(2, 8, 4);
    assert_eq!(m.check(0, 1, 4, 8), Verdict::CopyPending);
    assert_eq!(m.check(0, 1, 5, 8), Verdict::InPlace);
    assert_eq!(m.check(64, 65, 7, 8), Verdict::CopyPending);
    assert_eq!(m.check(64, 65, 8, 8), Verdict::InPlace);
}

#[test]
fn disjoint_marks_never_justify_an_open_or_unfinished_cut() {
    let marks = Marks::new(3 * SPAN);
    marks.sent([(0, (3 * SPAN) as u64)].into_iter(), 0);
    marks.wrote(0, 64, 8);
    // An indirect bind reads a line that has not been written for
    // many submissions. Its stripes give no evidence of this read.
    let range = (SPAN + 64, SPAN + 128);
    assert_eq!(marks.check(range.0, range.1, 8, 9), Verdict::InPlace);
    assert!(!super::retired(9, 8, 8));
    assert!(!super::retired(9, 8, 9));
    assert!(!super::retired(9, 9, 8));
    assert!(super::retired(9, 9, 9));
    // A prior drain of submission 10 still owns both boundary lines.
    marks.queued(SPAN + 127, SPAN + 129, 9);
    marks.sent([((SPAN + 127) as u64, 2)].into_iter(), 10);
    assert_eq!(marks.check(range.0, range.1, 9, 9), Verdict::CopyPending);
    assert_eq!(marks.check(SPAN + 191, SPAN + 192, 9, 9), Verdict::CopyPending);
    assert_eq!(marks.check(SPAN + 192, SPAN + 193, 9, 9), Verdict::InPlace);
}

#[test]
fn held_stripes_cover_every_stripe_a_scratch_write_touches() {
    let mut held = Held::new();
    assert!(!held.holds(0, 1), "empty holds nothing");
    held.hold(COPY_SPAN - 8, COPY_SPAN + 8);
    assert!(held.holds(0, 1) && held.holds(COPY_SPAN, COPY_SPAN + 1) && held.holds(2 * COPY_SPAN - 1, 2 * COPY_SPAN));
    assert!(!held.holds(2 * COPY_SPAN, 2 * COPY_SPAN + 4), "the next stripe is free");
    // Past 64 stripes (a second word), and a range over the word's edge.
    held.hold(64 * COPY_SPAN - 1, 64 * COPY_SPAN + 1);
    assert!(held.holds(63 * COPY_SPAN, 63 * COPY_SPAN + 1) && held.holds(64 * COPY_SPAN + 9, 64 * COPY_SPAN + 10));
    assert!(!held.holds(65 * COPY_SPAN, 65 * COPY_SPAN + 1));
    // Far past anything held: no word there, not held.
    assert!(!held.holds(1000 * COPY_SPAN, 1000 * COPY_SPAN + 1));
    // A candidate over several stripes is held by any of them.
    assert!(held.holds(10 * COPY_SPAN, 64 * COPY_SPAN));
    held.clear();
    for s in [0, 1, 63, 64, 65, 1000] {
        assert!(!held.holds(s * COPY_SPAN, s * COPY_SPAN + 1), "cleared stripe {s}");
    }
    // Reusable after a clear.
    held.hold(3 * COPY_SPAN, 3 * COPY_SPAN + 1);
    assert!(held.holds(3 * COPY_SPAN, 3 * COPY_SPAN + 1) && !held.holds(0, 1));
}

/// Two feeds over the same announcements, sends and finishes: the one
/// before C-O12 flushed its scratch (marking every write in it queued)
/// before testing an in-place candidate; the other holds the scratch's
/// stripes ([`Held`]) and flushes it at the send alone. Every decision,
/// in place or queued, is the same, and so are the marks at each send;
/// the second cuts its scratch into far fewer flushes.
#[test]
fn holding_the_scratch_decides_as_flushing_it_before_every_candidate_did() {
    let heap = 6 * SPAN;
    let (old, new) = (Marks::new(heap), Marks::new(heap));
    old.sent([(0, heap as u64)].into_iter(), 0);
    new.sent([(0, heap as u64)].into_iter(), 0);
    let mut held = Held::new();
    let (mut old_pending, mut old_queued, mut new_pending) = (Vec::new(), Vec::new(), Vec::new());
    let (mut old_flushes, mut new_flushes, mut in_place, mut queued) = (0u32, 0u32, 0u32, 0u32);
    let (mut cut, mut finished) = (0u64, 0u64);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..50_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        match x % 32 {
            // A send: the scratch flushed, every queued copy taken by the cut.
            0 => {
                cut += 1;
                for &(a, b) in &old_pending {
                    old.queued(a, b, finished);
                }
                old_flushes += u32::from(!old_pending.is_empty());
                old_queued.append(&mut old_pending);
                old.sent(old_queued.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
                for &(a, b) in &new_pending {
                    new.queued(a, b, finished);
                }
                new_flushes += u32::from(!new_pending.is_empty());
                new.sent(new_pending.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
                old_queued.clear();
                new_pending.clear();
                held.clear();
                use std::sync::atomic::Ordering::Relaxed;
                for (o, n) in old.copy.iter().zip(&new.copy) {
                    for (o, n) in [(&o.newest, &n.newest), (&o.older, &n.older)] {
                        assert_eq!(o.submission.load(Relaxed), n.submission.load(Relaxed));
                        assert_eq!(o.lines.load(Relaxed), n.lines.load(Relaxed));
                    }
                }
                for (o, n) in old.direct.iter().zip(&new.direct) {
                    assert_eq!(o.load(Relaxed), n.load(Relaxed));
                }
                // Compare flush policies with the same completion snapshot.
                // A later flush can otherwise retire extra completed bits.
                finished = finished.max(cut.saturating_sub((x >> 8) % 4));
            }
            _ => {
                let len = 1 + (x >> 8) as usize % 4096;
                let a = (x >> 24) as usize % (heap - len);
                let b = a + len;
                // Before: a candidate failing the test with a scratch is
                // queued; otherwise the scratch is flushed, then tested.
                let old_in_place = if !old_pending.is_empty() && old.check(a, b, finished, cut) != Verdict::InPlace {
                    false
                } else {
                    if !old_pending.is_empty() {
                        for &(p, q) in &old_pending {
                            old.queued(p, q, finished);
                        }
                        old_flushes += 1;
                        old_queued.append(&mut old_pending);
                    }
                    old.check(a, b, finished, cut) == Verdict::InPlace
                };
                if old_in_place {
                    old.wrote(a, b, cut);
                } else {
                    old_pending.push((a, b));
                }
                // Now: a held stripe queues it; else the same test.
                let new_in_place = !held.holds(a, b) && new.check(a, b, finished, cut) == Verdict::InPlace;
                if new_in_place {
                    new.wrote(a, b, cut);
                } else {
                    new_pending.push((a, b));
                    held.hold(a, b);
                }
                assert_eq!(old_in_place, new_in_place, "announcement [{a:#x}, {b:#x}) at cut {cut}, finished {finished}");
                if new_in_place {
                    in_place += 1;
                } else {
                    queued += 1;
                }
            }
        }
    }
    assert!(in_place > 1000 && queued > 1000, "both outcomes exercised: {in_place} in place, {queued} queued");
    assert!(new_flushes * 2 < old_flushes, "flushes: {new_flushes} now, {old_flushes} before");
}

#[test]
fn overlapping_submissions_hold_each_generation_until_it_finishes() {
    let m = Marks::new(3 * PAGE);
    m.sent([(0, (3 * PAGE) as u64)].into_iter(), 1);
    m.queued(PAGE - 1, 2 * PAGE + 1, 1);
    m.sent([((PAGE - 1) as u64, (PAGE + 2) as u64)].into_iter(), 2);
    m.queued(0, 32, 1);
    assert_eq!(m.check(32, 64, 1, 2), Verdict::CopyPending);
    assert_eq!(m.check(64, PAGE - 64, 1, 2), Verdict::InPlace);
    assert_eq!(m.check(PAGE - 64, PAGE, 1, 2), Verdict::CopyPending);
    assert_eq!(m.check(PAGE, 2 * PAGE, 1, 2), Verdict::CopyPending);
    assert_eq!(m.check(2 * PAGE, 2 * PAGE + 1, 1, 2), Verdict::CopyPending);
    m.sent([(0, 32)].into_iter(), 3);
    assert_eq!(m.check(PAGE - 1, PAGE, 1, 3), Verdict::CopyPending);
    assert_eq!(m.check(0, 1, 2, 3), Verdict::CopyPending);
    // The older generation's copy (cut by 2) has run once 2 finished,
    // though the page's newest (3) has not: its line goes.
    assert_eq!(m.check(PAGE - 1, PAGE, 2, 3), Verdict::InPlace);
    assert_eq!(m.check(PAGE, 3 * PAGE, 2, 3), Verdict::InPlace);
    m.queued(128, 192, 3);
    assert_eq!(m.check(0, 128, 3, 3), Verdict::InPlace);
    assert_eq!(m.check(128, 192, 3, 3), Verdict::CopyPending);
    assert_eq!(m.check(192, PAGE, 3, 3), Verdict::InPlace);
}

#[test]
fn scratch_reservation_survives_a_partial_drain_and_reuses_sparse_pages() {
    let mut held = Held::new();
    let m = Marks::new(2 * PAGE);
    m.sent([(0, (2 * PAGE) as u64)].into_iter(), 0);
    held.hold(0, 32);
    held.hold(128, 160);
    assert_eq!(held.dirty.len(), 1);
    assert!(!held.holds(64, 128));
    m.queued(0, 32, 0);
    m.queued(128, 160, 0);
    m.sent([(0, 32)].into_iter(), 1);
    held.clear();
    held.hold(128, 160);
    // Recovery re-reserves the unsent suffix before releasing FEED.
    m.queued(128, 160, 0);
    assert!(held.holds(128, 160));
    assert!(!held.holds(0, 32));
    assert_eq!(m.check(128, 160, 1, 1), Verdict::CopyPending);
    assert_eq!(m.check(64, 128, 1, 1), Verdict::InPlace);
    m.sent([(128, 32)].into_iter(), 2);
    assert_eq!(m.check(128, 160, 1, 2), Verdict::CopyPending);
    assert_eq!(m.check(128, 160, 2, 2), Verdict::InPlace);
}

#[test]
fn extending_a_staged_copy_marks_the_next_stripe_until_completion() {
    let marks = Marks::new(2 * SPAN);
    marks.sent([(0, (2 * SPAN) as u64)].into_iter(), 0);
    let at = SPAN - 6;
    let mut len = 5u64;
    marks.queued(at, at + len as usize, 4);
    assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::InPlace);
    let offset = super::super::extend_staged(at as u64, &mut len, 16, (SPAN - 2) as u64, 3, |a, b| marks.queued(a, b, 4));
    assert_eq!((offset, len), (Some(4), 7));
    assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::CopyPending);
    marks.sent([(at as u64, len)].into_iter(), 5);
    assert_eq!(marks.check(SPAN, SPAN + 1, 4, 5), Verdict::CopyPending);
    assert_eq!(marks.check(SPAN, SPAN + 1, 5, 5), Verdict::InPlace);
}

#[test]
fn a_small_copy_holds_only_its_lines_and_the_in_flight_guess_keeps_its_span() {
    let m = Marks::new(2 * SPAN);
    m.sent([(0, 2 * SPAN as u64)].into_iter(), 0);
    m.queued(100, 310, 4);
    assert_eq!(m.check(300, 320, 4, 4), Verdict::CopyPending, "a byte of the copy");
    assert_eq!(m.check(0, COPY_SPAN, 4, 4), Verdict::InPlace, "previous line");
    assert_eq!(m.check(310, 320, 4, 4), Verdict::CopyPending, "partial last line");
    assert_eq!(m.check(320, PAGE, 4, 4), Verdict::InPlace, "same page");
    assert_eq!(m.check(SPAN - 32, SPAN, 4, 4), Verdict::InPlace, "the rest of the old stripe");
    assert_eq!(m.check(COPY_SPAN - 8, COPY_SPAN + 8, 4, 4), Verdict::CopyPending, "over the line's edge");
    // Cut by 5: pending until 5 has finished.
    m.sent([(100, 210)].into_iter(), 5);
    assert_eq!(m.check(100, 310, 4, 5), Verdict::CopyPending);
    assert_eq!(m.check(100, 310, 5, 5), Verdict::InPlace);
    // A write in place first seen by 6, cut and running: its whole SPAN
    // stripe is guessed read, pages away included; the next stripe is not.
    m.wrote(100, 132, 5);
    assert_eq!(m.check(SPAN - 32, SPAN, 5, 6), Verdict::InFlight);
    assert_eq!(m.check(SPAN, SPAN + 32, 5, 6), Verdict::InPlace);
    assert_eq!(m.check(SPAN - 32, SPAN, 6, 6), Verdict::InPlace);
    // A pending copy still wins over the in-flight reason, page by page.
    m.queued(COPY_SPAN * 3, COPY_SPAN * 3 + 64, 5);
    assert_eq!(m.check(COPY_SPAN * 3, COPY_SPAN * 3 + 8, 5, 6), Verdict::CopyPending);
    assert_eq!(m.check(COPY_SPAN * 4, COPY_SPAN * 4 + 8, 5, 6), Verdict::InFlight);
}

/// D-O12: a title-like stream through the feed's decision exactly as
/// `Feed::put_direct` makes it (a held stripe queues; else the marks
/// decide), with the drain's flush (touching and overlapping writes
/// merged, no gap bridged), sends, and a card a frame behind. Shaped
/// after the live steady lines: large frame writes marching
/// through three frame regions in turn (mostly written in place), and
/// small (~210-byte) writes clustered in a table of long-lived slots
/// (mostly queued). Compare the old 64 KiB and 4 KiB policies with
/// cache lines. Every write in place is checked byte by byte against a model of
/// the copies (no copy not yet run, or not yet cut, covers any of its
/// bytes, so nothing can overwrite it with older bytes) and of the first
/// viewers (no submission in flight is the first to see a write in place
/// in its `SPAN` stripe: the in-flight guess is unchanged; with
/// [`super::by_lines`], on its cache lines).
#[test]
fn line_copy_marks_queue_less_and_never_let_a_copy_overwrite_a_write_in_place() {
    const FRAME: usize = 16 * SPAN;
    const TABLE: usize = 3 * FRAME;
    const HEAP: usize = TABLE + 32 * SPAN;
    /// In place, queued for a pending copy, queued for a submission in
    /// flight, copies sent.
    fn run(unit: usize, by_lines: bool) -> [u32; 4] {
        let round = |a: usize, b: usize| (a / unit * unit, b.next_multiple_of(unit).min(HEAP));
        let view = if by_lines { COPY_SPAN } else { SPAN };
        let marks = Marks::with(HEAP, by_lines);
        marks.sent([(0, HEAP as u64)].into_iter(), 0);
        let mut held = Held::new();
        // The model: per byte, the submission whose cut took the newest
        // copy over it (`u32::MAX` before its cut); per `view` bytes, the
        // first submission to see their newest write in place.
        let mut copy_of = vec![0u32; HEAP];
        let mut viewer = vec![0u64; HEAP / view];
        let mut pending: Vec<(usize, usize)> = Vec::new();
        let (mut cut, mut finished) = (0u64, 0u64);
        let (mut cursor, mut near, mut burst) = (0usize, TABLE, 0u32);
        let mut counts = [0u32; 4];
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for step in 1..=120_000u32 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if step.is_multiple_of(100) {
                cut += 1;
                pending.sort_unstable();
                let mut copies: Vec<(usize, usize)> = Vec::new();
                for &(a, b) in &pending {
                    match copies.last_mut() {
                        Some(last) if a <= last.1 => last.1 = last.1.max(b),
                        _ => copies.push((a, b)),
                    }
                }
                counts[3] += copies.len() as u32;
                for &(a, b) in &copies {
                    let (ra, rb) = round(a, b);
                    marks.queued(ra, rb, finished);
                    copy_of[a..b].fill(cut as u32);
                }
                marks.sent(copies.iter().map(|&(a, b)| round(a, b)).map(|(a, b)| (a as u64, (b - a) as u64)), cut);
                pending.clear();
                held.clear();
                // Four sends a frame; the card about a frame behind.
                finished = finished.max(cut.saturating_sub(4 + (x >> 40) % 2));
                continue;
            }
            let (a, b) = if (x >> 20) % 10 < 7 {
                // The frame's next allocation: 0.5 to 8 KiB.
                let len = 512 * (1 + (x >> 8) as usize % 16);
                let base = (cut / 4) as usize % 3 * FRAME;
                if cursor < base || cursor + len > base + FRAME {
                    cursor = base;
                }
                let a = cursor;
                cursor += len;
                (a, a + len)
            } else {
                // A long-lived slot: 32 to 416 bytes, in bursts near one
                // another.
                let len = 32 * (1 + (x >> 8) as usize % 13);
                if burst == 0 {
                    near = TABLE + ((x >> 24) as usize % ((HEAP - TABLE - 2 * PAGE) / 32)) * 32;
                    burst = 1 + (x >> 50) as u32 % 6;
                }
                burst -= 1;
                let a = near + ((x >> 32) as usize % 32) * 32;
                (a, a + len)
            };
            let verdict = if held.holds(a, b) { Verdict::CopyPending } else { marks.check(a, b, finished, cut) };
            match verdict {
                Verdict::InPlace => {
                    assert!(
                        copy_of[a..b].iter().all(|&c| u64::from(c) <= finished),
                        "[{a:#x}, {b:#x}) written in place under a copy not yet run (cut {cut}, finished {finished})"
                    );
                    for v in &mut viewer[a / view..=(b - 1) / view] {
                        assert!(!(*v > finished && *v <= cut), "[{a:#x}, {b:#x}) seen by submission {v} in flight");
                        *v = (*v).max(cut + 1);
                    }
                    marks.wrote_after(a, b, finished, cut);
                    counts[0] += 1;
                }
                queued => {
                    pending.push((a, b));
                    let (ra, rb) = round(a, b);
                    held.hold(ra, rb);
                    copy_of[a..b].fill(u32::MAX);
                    counts[if queued == Verdict::CopyPending { 1 } else { 2 }] += 1;
                }
            }
        }
        counts
    }
    let coarse = run(SPAN, false);
    let before = run(PAGE, false);
    let now = run(COPY_SPAN, false);
    let viewed = run(COPY_SPAN, true);
    eprintln!("64 KiB {coarse:?}, page {before:?}, line {now:?}, viewers by line {viewed:?}");
    let queued = |c: [u32; 4]| c[1] + c[2];
    assert!(queued(viewed) * 2 < queued(now) && viewed[3] * 4 < now[3], "{viewed:?} by lines, {now:?} now");
    assert!(queued(before) * 3 < queued(coarse) * 2);
    assert!(before[3] * 10 < coarse[3] * 9);
    assert!(before[0] > 10_000 && queued(before) > 10_000, "both outcomes exercised before: {before:?}");
    assert!(queued(now) * 10 < queued(before) * 9, "queued: {now:?} now, {before:?} before");
    assert!(now[3] < before[3], "copies: {} now, {} before", now[3], before[3]);
}

/// The earlier page mark: one mask with the newest submission.
struct OnePage {
    submission: u64,
    lines: u64,
}

impl OnePage {
    fn queued(&mut self, lines: u64, finished: u64) {
        let prior = if self.submission > finished { self.lines } else { 0 };
        self.lines = prior | lines;
        self.submission = PENDING;
    }
}

/// A page the title writes into every submission, with the card
/// a few submissions behind and partial drains (the rest re-marked, as
/// `send`'s recovery does). Every candidate the two-generation marks
/// let through is checked line by line against a model of the copies
/// (no copy not yet run or not yet cut covers it); every candidate the
/// old single mask let through is let through now too, and more are.
#[test]
fn two_generations_never_release_a_line_before_its_copy_has_run() {
    const PAGES: usize = 6;
    const HEAP: usize = PAGES * PAGE;
    let m = Marks::new(HEAP);
    m.sent([(0, HEAP as u64)].into_iter(), 0);
    let mut old: Vec<OnePage> = (0..PAGES).map(|_| OnePage { submission: 0, lines: u64::MAX }).collect();
    // Per line, the newest submission whose cut took a copy over it.
    let mut model = vec![0u64; HEAP / COPY_SPAN];
    let mut pending: Vec<(usize, usize)> = Vec::new();
    let (mut cut, mut finished) = (0u64, 0u64);
    let (mut now_in_place, mut old_in_place, mut queued) = (0u32, 0u32, 0u32);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let queue = |a: usize, b: usize, finished: u64, old: &mut Vec<OnePage>, model: &mut Vec<u64>| {
        m.queued(a, b, finished);
        for s in super::stripes_of(a, b, PAGE) {
            old[s].queued(super::lines(s, a, b), finished);
        }
        model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].fill(PENDING);
    };
    for step in 1..=200_000u32 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        if step.is_multiple_of(40) {
            // A cut: a prefix of the pending copies taken, the rest
            // re-marked for the next one.
            cut += 1;
            let take = if x.is_multiple_of(3) { pending.len() / 2 } else { pending.len() };
            let rest = pending.split_off(take);
            m.sent(pending.iter().map(|&(a, b)| (a as u64, (b - a) as u64)), cut);
            for &(a, b) in &pending {
                for s in super::stripes_of(a, b, PAGE) {
                    old[s].submission = cut;
                }
                model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].fill(cut);
            }
            for &(a, b) in &rest {
                queue(a, b, finished, &mut old, &mut model);
            }
            pending = rest;
            finished = finished.max(cut.saturating_sub(1 + (x >> 40) % 4));
            continue;
        }
        let len = 32 * (1 + (x >> 8) as usize % 13);
        let a = ((x >> 24) as usize % ((HEAP - len) / 32)) * 32;
        let b = a + len;
        // About one in four queued whatever the copy marks say (a
        // submission in flight, the post-cut window).
        let forced = (x >> 56) % 4 == 0;
        let now = !forced && m.check(a, b, finished, cut) == Verdict::InPlace;
        let was = !forced
            && super::stripes_of(a, b, PAGE)
                .all(|s| !(old[s].submission > finished && old[s].lines & super::lines(s, a, b) != 0));
        assert!(!was || now, "[{a:#x}, {b:#x}) was written in place before, queued now");
        if now {
            assert!(
                model[a / COPY_SPAN..=(b - 1) / COPY_SPAN].iter().all(|&c| c <= finished),
                "[{a:#x}, {b:#x}) written in place under a copy not yet run (cut {cut}, finished {finished})"
            );
            now_in_place += 1;
            old_in_place += u32::from(was);
        } else {
            queue(a, b, finished, &mut old, &mut model);
            pending.push((a, b));
            queued += 1;
        }
    }
    eprintln!("in place: {now_in_place} now, {old_in_place} with one mask; {queued} queued");
    assert!(queued > 10_000 && now_in_place > 10_000, "both outcomes exercised");
    assert!(old_in_place * 20 < now_in_place * 19, "{now_in_place} now, {old_in_place} with one mask");
}

/// A copy whose queued mark was already retired (its page's newest
/// generation finished before its cut) is still held by its own cut:
/// `sent` puts its lines back in the newest generation.
#[test]
fn a_sent_copy_holds_its_own_lines_even_if_its_queued_mark_retired() {
    let m = Marks::new(PAGE);
    m.sent([(0, PAGE as u64)].into_iter(), 1);
    m.queued(0, 64, 1);
    m.sent([(0, 64)].into_iter(), 2);
    // A queue at finished 2 retires the line of 0..64.
    m.queued(256, 320, 2);
    assert_eq!(m.check(0, 64, 2, 2), Verdict::InPlace);
    // A later cut (3) takes a copy into 0..64 again (from the scratch, say).
    m.sent([(0, 64)].into_iter(), 3);
    assert_eq!(m.check(0, 64, 2, 3), Verdict::CopyPending);
    assert_eq!(m.check(256, 320, 2, 3), Verdict::CopyPending);
    assert_eq!(m.check(64, 256, 2, 3), Verdict::InPlace);
    assert_eq!(m.check(0, 320, 3, 3), Verdict::InPlace);
}

#[test]
fn a_pending_copy_keeps_the_stripe_queued() {
    // Copy cut by submission 10; 9 finished: not yet run.
    assert!(!may_write(10, 0, 9, 9));
    assert!(!may_write(10, 0, 9, 12));
    // 10 finished: the copy has run.
    assert!(may_write(10, 0, 10, 12));
    // Not cut yet: never landed, whatever has finished.
    assert!(!may_write(PENDING, 0, u64::MAX - 1, u64::MAX - 1));
}

#[test]
fn a_submission_in_flight_that_sees_the_stripe_keeps_it_queued() {
    // Written in place for submission 7, which is cut (7) and not finished (6).
    assert!(!may_write(0, 7, 6, 7));
    // Not yet cut (waiting in submit-ahead's line, say): more writes for it are fine.
    assert!(may_write(0, 7, 6, 6));
    // Finished: fine.
    assert!(may_write(0, 7, 7, 9));
}

#[test]
fn untouched_stripes_are_written_in_place() {
    assert!(may_write(0, 0, 0, 0));
    assert!(may_write(3, 2, 5, 8));
}

#[test]
fn a_copy_not_cut_yet_holds_past_finished_submissions() {
    let m = Marks::new(4 * SPAN);
    m.sent([(0, 4 * SPAN as u64)].into_iter(), 10);
    m.queued(SPAN + 5, SPAN + 9, 10);
    assert_eq!(m.check(SPAN, SPAN + 16, 11, 11), Verdict::CopyPending);
    assert_eq!(m.check(0, 16, 11, 11), Verdict::InPlace);
    m.sent([((SPAN + 5) as u64, 4)].into_iter(), 12);
    assert_eq!(m.check(SPAN, SPAN + 16, 11, 12), Verdict::CopyPending);
    assert_eq!(m.check(SPAN, SPAN + 16, 12, 12), Verdict::InPlace);
    // A range over two stripes is held by either.
    assert_eq!(m.check(SPAN - 4, SPAN + 4, 11, 12), Verdict::CopyPending);
}

#[test]
fn the_first_fill_holds_every_stripe_until_it_has_run() {
    let m = Marks::new(3 * SPAN + 1);
    assert_eq!(m.check(0, 1, 50, 50), Verdict::CopyPending);
    assert_eq!(m.check(3 * SPAN, 3 * SPAN + 1, 50, 50), Verdict::CopyPending);
    m.sent([(0, (3 * SPAN + 1) as u64)].into_iter(), 51);
    assert_eq!(m.check(0, 3 * SPAN + 1, 50, 51), Verdict::CopyPending);
    assert_eq!(m.check(0, 3 * SPAN + 1, 51, 51), Verdict::InPlace);
    // Past the heap: not in place.
    assert_eq!(m.check(4 * SPAN, 4 * SPAN + 1, 51, 51), Verdict::CopyPending);
}

#[test]
fn a_write_in_place_holds_its_stripe_while_its_first_viewer_runs() {
    let m = Marks::new(2 * SPAN);
    m.sent([(0, 2 * SPAN as u64)].into_iter(), 1);
    // Written with submissions cut up to 7: 8 sees it first.
    m.wrote(10, 20, 7);
    // 8 not cut (its call waits in submit-ahead's line): still in place.
    assert_eq!(m.check(0, 30, 7, 7), Verdict::InPlace);
    // 8 cut and running: queued.
    assert_eq!(m.check(0, 30, 7, 8), Verdict::InFlight);
    // The other stripe is free.
    assert_eq!(m.check(SPAN, SPAN + 30, 7, 8), Verdict::InPlace);
    // 8 finished.
    assert_eq!(m.check(0, 30, 8, 9), Verdict::InPlace);
    // A copy queued meanwhile wins over the in-flight reason.
    m.wrote(10, 20, 9);
    m.queued(0, 4, 9);
    assert_eq!(m.check(0, 30, 9, 10), Verdict::CopyPending);
}

#[test]
fn the_first_viewer_is_the_queued_copys_submission_under_submit_ahead() {
    let m = Marks::new(SPAN);
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let (mut cut, mut calls) = (0u64, 0u64);
    let mut line: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
    let mut waiting: Vec<(u64, Option<u64>)> = Vec::new();
    let mut seen_by_waiting_call = 0;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        match x % 7 {
            0 | 1 => {
                calls += 1;
                line.push_back(calls);
            }
            2..=4 if !line.is_empty() || x.is_multiple_of(5) => {
                let call = line.pop_front();
                cut += 1;
                for (marked, oldest) in waiting.drain(..) {
                    assert_eq!(marked, cut, "the queued copy would go with cut {cut}");
                    if oldest.is_some() {
                        assert_eq!(call, oldest, "a call made before the write gets its bytes");
                        seen_by_waiting_call += 1;
                    }
                }
            }
            _ => {
                m.wrote(0, 8, cut);
                waiting.push((m.direct[0].load(std::sync::atomic::Ordering::Relaxed), line.front().copied()));
            }
        }
    }
    assert!(seen_by_waiting_call > 0);
}

#[test]
fn direct_is_on_by_default_and_keeps_its_opt_out() {
    assert!(super::requested(None), "unset: on");
    for value in ["auto", "1", "on", " TRUE ", "yes"] {
        assert!(super::requested(Some(value)), "{value}");
    }
    for value in ["0", "off", " false ", "OFF", "no", " No "] {
        assert!(!super::requested(Some(value)), "{value}");
    }
}

#[test]
fn direct_switch_follows_its_variable() {
    let asked = std::env::var("LARP_HEAP_DIRECT").ok();
    assert_eq!(super::wanted(), super::requested(asked.as_deref()));
}

#[test]
fn no_upload_heaps_falls_back_to_the_copy_queue() {
    assert!(!mapped_heap_allowed(false));
    assert!(mapped_heap_allowed(true));
}

#[test]
fn post_cut_window_and_epoch_wait() {
    use std::sync::atomic::Ordering::Relaxed;
    // P0: CUT past EXECUTED reads as post-cut until the execute fires.
    // (Kept in one test so no other test can interleave on the globals.)
    let cut = super::CUT.load(Relaxed).max(super::EXECUTED.load(Relaxed)) + 1;
    super::cut_locked(cut);
    assert!(super::post_cut(), "a cut without an execute must read as post-cut");
    super::executed(cut);
    assert!(!super::post_cut(), "the execute must close the window");
    // P2: the shared epoch carries an in-flight write past a cut: the
    // cut's waited epoch is the entered one, and its wait blocks until
    // the bytes land. (This is the exact pattern `objdirect::written`
    // and `heapfeed::cut` use.)
    let epoch = super::writing(1);
    let waited = super::cut_locked(super::CUT.load(Relaxed) + 1);
    assert_eq!(waited, epoch);
    std::thread::scope(|s| {
        let waiter = s.spawn(|| super::wait_written(waited));
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(!waiter.is_finished(), "the cut must wait for the entered write's bytes");
        super::written(epoch, 1);
        waiter.join().unwrap();
    });
    // Leave no trace: close the second cut's window again.
    super::executed(super::CUT.load(Relaxed));
    assert!(!super::post_cut());
}
