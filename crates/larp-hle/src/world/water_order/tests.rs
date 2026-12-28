use super::*;
fn mode_said(value: &str) -> Mode {
    mode_of(Some(value))
}

#[test]
fn the_switch_reads_off_on_and_probe() {
    for off in ["0", "off", "false", "no", " OFF "] {
        assert_eq!(mode_said(off), Mode::Off, "{off:?}");
    }
    for on in ["1", "on", "true", "yes", " On\t"] {
        assert_eq!(mode_said(on), Mode::On, "{on:?}");
    }
    for probe in ["probe", " PROBE ", "Probe"] {
        assert_eq!(mode_said(probe), Mode::Probe, "{probe:?}");
    }
    assert_eq!(mode_of(None), UNSET, "unset");
    assert_eq!(mode_said(""), UNSET, "empty");
    // Decoys: near misses of the words ask for it.
    assert_eq!(mode_said("probes"), Mode::On);
    assert_eq!(mode_said("2"), Mode::On);
}

#[test]
fn a_branch_decodes_to_where_its_displacement_points() {
    // Worked by hand: a zero displacement reaches the next instruction,
    // -5 reaches the branch itself.
    let at = |bytes: [u8; 5]| Site { at: 0x1000, bytes, to: 0 }.decoded();
    assert_eq!(at([0xe8, 0x00, 0x00, 0x00, 0x00]), 0x1005);
    assert_eq!(at([0xe9, 0xfb, 0xff, 0xff, 0xff]), 0x1000);
    assert_eq!(at([0xe8, 0x00, 0x01, 0x00, 0x00]), 0x1105);
}

#[test]
fn every_hooked_branch_reaches_the_function_it_is_said_to() {
    let calls = [PASS_SITE, SWAP_SITE, COUNT_LOCKED_SITE].into_iter().chain(SUBMIT_SITES).chain(COUNT_UNLOCKED_SITES);
    for site in calls {
        assert_eq!(site.bytes[0], 0xe8, "{site:x?} must be a call");
        assert_eq!(site.decoded(), site.to, "{site:x?}");
    }
    for site in [ROUTE_TAIL, ROTATE_TAIL] {
        assert_eq!(site.bytes[0], 0xe9, "{site:x?} must be a jump");
        assert_eq!(site.decoded(), site.to, "{site:x?}");
    }
    assert_eq!(sites().count(), 15, "every site is placed and checked");
    // Control: one byte of displacement off reaches somewhere else.
    let mut off = PASS_SITE;
    off.bytes[1] ^= 1;
    assert_ne!(off.decoded(), off.to);
}

#[test]
fn image_bytes_stay_inside_the_image() {
    let image = [1u8, 2, 3, 4];
    let base = image.as_ptr() as usize;
    // SAFETY: `image` is 4 readable bytes at `base`.
    unsafe {
        assert_eq!(image_bytes(base, 4, 1, 3), Some(&image[1..]));
        assert_eq!(image_bytes(base, 4, 1, 4), None, "one past the end");
        assert_eq!(image_bytes(base, 4, usize::MAX, 2), None, "offset overflow");
    }
}

fn synced() -> Ledger {
    let mut l = Ledger::new();
    assert_eq!(l.rotated(1, [1, 1]), Rotated::Idle);
    l
}

#[test]
fn before_the_first_rotation_the_title_order_is_kept() {
    let mut l = Ledger::new();
    assert_eq!(l.pass_end(1, 0, 0, None), End::Native(Why::Unsynced));
}

#[test]
fn a_late_pass_appends_now_and_owns_the_generation() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now, "the same pass keeps its generation");
}

#[test]
fn an_early_pass_waits_for_the_rotation_and_then_owns_it() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(2, 2, 2, None), End::Defer, "generation already holds pass 1");
    assert_eq!(l.rotated(2, [0, 0]), Rotated::Replay);
    assert_eq!(l.pass_end(3, 2, 2, None), End::Defer, "pass 2 owns the new generation");
}

#[test]
fn a_second_waiting_set_takes_the_title_order() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
    assert_eq!(l.pass_end(3, 1, 1, None), End::Native(Why::Extra));
    assert_eq!(l.rotated(2, [0, 0]), Rotated::Replay, "the first waiting set still replays");
}

#[test]
fn a_late_rotation_replays_the_waiting_set_instead_of_dropping_it() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
    assert_eq!(l.rotated(3, [0, 0]), Rotated::ReplayStale);
    assert_eq!(l.pass_end(3, 3, 3, None), End::Defer, "the replayed pass 2 owns the generation");
}

#[test]
fn stopped_rotations_flush_the_waiting_set_before_the_new_one() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
    assert_eq!(l.pass_end(3, 3, 3, None), End::Stalled { flush_waiting: true });
    assert_eq!(l.pass_end(4, 3, 3, None), End::Stalled { flush_waiting: false }, "nothing waits any more");
    assert_eq!(l.rotated(3, [0, 0]), Rotated::Idle, "the stall already appended the waiting set");
}

#[test]
fn a_rotation_by_someone_else_flushes_the_waiting_set_without_owning_it() {
    let mut l = synced();
    assert_eq!(l.pass_end(1, 1, 1, None), End::Now);
    assert_eq!(l.pass_end(2, 1, 1, None), End::Defer);
    assert_eq!(l.rotated(2, [1, 1]), Rotated::FlushForeign, "the selectors did not flip");
    assert_eq!(l.pass_end(3, 2, 2, None), End::Now, "the generation is free for the next late pass");
    // Control: with nothing waiting a foreign rotation does nothing.
    assert_eq!(l.rotated(3, [1, 1]), Rotated::Idle);
}

#[test]
fn an_overflowing_set_is_appended_at_once_and_owns_the_generation() {
    let mut l = synced();
    let step = l.overflow_write(1, 1);
    assert_eq!(step, OverflowWrite { generation: 1, flush_waiting: false });
    assert_eq!(l.pass_end(1, 1, 1, Some(step.generation)), End::Native(Why::Overflow));
    assert_eq!(l.pass_end(2, 1, 1, None), End::Defer, "the overflowed pass owns the generation");
}

#[test]
fn stalled_waiter_keeps_its_slot_on_both_sides_of_set_cap() {
    fn tagged(tag: u32) -> Record {
        let mut bytes = [0u8; RECORD];
        bytes[..4].copy_from_slice(&tag.to_le_bytes());
        Record(bytes)
    }
    fn tag_of(rec: &Record) -> u32 {
        u32::from_le_bytes(rec.0[..4].try_into().expect("4 bytes"))
    }
    struct Sim {
        ledger: Ledger,
        spare: Option<Box<Set>>,
        attempted: Vec<u32>,
        rejected: Vec<u32>,
        recovered: u64,
        bank_free: usize,
    }
    impl Sim {
        fn append_tag(&mut self, tag: u32) {
            self.attempted.push(tag);
            if self.bank_free > 0 {
                self.bank_free -= 1;
            } else {
                self.rejected.push(tag);
            }
        }
        fn append_set(&mut self, s: &Set) {
            for e in &s.entries {
                self.append_tag(tag_of(&e.record));
            }
        }
        fn drain_spare(&mut self) {
            if let Some(mut w) = self.spare.take() {
                self.append_set(&w);
                w.entries.clear();
                self.spare = Some(w);
            }
            self.recovered += 1;
        }
    }

    // Test both 128 records (no overflow) and 129 records (overflow) with
    // a 129-slot bank: tag 1 (the stalled waiter) must always land first.
    for new_count in [SET_CAP, SET_CAP + 1] {
        let mut p1 = Set::new();
        p1.reset(1, 2);
        p1.entries.push(Entry { manager: Manager::B, record: tagged(1) });
        let mut sim = Sim {
            ledger: synced(), // rotate at swap 1
            spare: None,
            attempted: Vec::new(),
            rejected: Vec::new(),
            recovered: 0,
            bank_free: SET_CAP + 1, // 129 slots
        };
        // Pass 1 defers tag 1 at swap 2.
        assert_eq!(sim.ledger.pass_end(p1.pass, p1.began, 2, p1.written_gen), End::Defer);
        sim.spare = Some(p1);

        // Pass 2 submits tags 2..=(1 + new_count) at swap 3 with no further rotation.
        let mut p2 = Set::new();
        p2.reset(2, 3);
        for tag in 2..=(1 + new_count as u32) {
            let rec = tagged(tag);
            if !p2.overflow && p2.entries.len() < SET_CAP {
                p2.entries.push(Entry { manager: Manager::B, record: rec });
            } else {
                flush_overflow(
                    &mut sim,
                    &mut p2,
                    OverflowInput { manager: Manager::B, record: rec.0.as_ptr() as usize, swaps: 3 },
                    |s, pass, sw| s.ledger.overflow_write(pass, sw),
                    Sim::drain_spare,
                    Sim::append_set,
                    |s, _m, ptr| {
                        // SAFETY: `rec` is live on the stack for this call.
                        let r = unsafe { &*(ptr as *const Record) };
                        s.append_tag(tag_of(r));
                    },
                );
            }
        }
        match sim.ledger.pass_end(p2.pass, p2.began, 3, p2.written_gen) {
            End::Stalled { flush_waiting } => {
                if flush_waiting {
                    sim.drain_spare();
                }
                sim.append_set(&p2);
            }
            other => panic!("new_count={new_count}: expected Stalled, got {other:?}"),
        }

        let expected_order: Vec<u32> = (1..=(1 + new_count as u32)).collect();
        assert_eq!(sim.attempted, expected_order, "new_count={new_count}: waiter must precede new records");
        assert_eq!(sim.recovered, 1, "new_count={new_count}: waiter recovered once");
        if new_count == SET_CAP {
            assert_eq!(sim.rejected, Vec::<u32>::new(), "128 new + 1 waiter fit in 129 slots");
        } else {
            assert_eq!(sim.rejected, vec![(1 + new_count) as u32], "newest record rejected, not waiter tag 1");
        }
    }
}

#[test]
fn overflow_followed_by_rotation_before_close_leaves_new_generation_open() {
    // Case A: all 129 records land in generation 1, rotation opens
    // generation 2 before close -> generation 2 stays unowned, so the
    // next three late passes land in generations 2, 3, 4.
    let mut l = synced(); // gen 1 at swap 1
    let mut set = Set::new();
    set.reset(1, 1);
    for _ in 0..SET_CAP {
        set.entries.push(Entry { manager: Manager::B, record: Record([0; RECORD]) });
    }
    flush_overflow(
        &mut l,
        &mut set,
        OverflowInput { manager: Manager::B, record: 0, swaps: 1 },
        |ledger, pass, sw| ledger.overflow_write(pass, sw),
        |_| panic!("nothing waiting"),
        |_, _| {},
        |_, _, _| {},
    );
    assert_eq!(set.written_gen, Some(1));
    assert_eq!(l.rotated(2, [0, 0]), Rotated::Idle); // gen 2 at swap 2 before close
    assert_eq!(l.pass_end(set.pass, set.began, 2, set.written_gen), End::Native(Why::Overflow));

    let mut sel = 0u32;
    for (pass, swap, expected_gen) in [(2u64, 2u64, 2u64), (3, 3, 3), (4, 4, 4)] {
        if swap > 2 {
            sel ^= 1;
            assert_eq!(l.rotated(swap, [sel, sel]), Rotated::Idle);
        }
        assert_eq!(l.rotations, expected_gen);
        assert_eq!(
            l.pass_end(pass, swap, swap, None),
            End::Now,
            "late pass {pass} must land directly in generation {expected_gen}"
        );
    }

    // Case B: a pass-through tail write after rotation 2 DOES land in
    // generation 2 and claims it; rotating to 3 before close leaves 3 open.
    let mut l2 = synced();
    let mut s2 = Set::new();
    s2.reset(1, 1);
    for _ in 0..SET_CAP {
        s2.entries.push(Entry { manager: Manager::B, record: Record([0; RECORD]) });
    }
    flush_overflow(
        &mut l2,
        &mut s2,
        OverflowInput { manager: Manager::B, record: 0, swaps: 1 },
        |l, p, sw| l.overflow_write(p, sw),
        |_| {},
        |_, _| {},
        |_, _, _| {},
    );
    assert_eq!(s2.written_gen, Some(1));
    assert_eq!(l2.rotated(2, [0, 0]), Rotated::Idle); // gen 2
    flush_overflow(
        &mut l2,
        &mut s2,
        OverflowInput { manager: Manager::B, record: 0, swaps: 2 },
        |l, p, sw| l.overflow_write(p, sw),
        |_| {},
        |_, _| {},
        |_, _, _| {},
    );
    assert_eq!(s2.written_gen, Some(2), "tail write landed in generation 2");
    assert_eq!(l2.pass_end(2, 2, 2, None), End::Defer, "generation 2 is owned by the tail write");
    assert_eq!(l2.rotated(3, [1, 1]), Rotated::Replay); // pass 2 replays into gen 3
    assert_eq!(l2.rotated(4, [0, 0]), Rotated::Idle); // gen 4 opens before s2 closes
    assert_eq!(l2.pass_end(s2.pass, s2.began, 4, s2.written_gen), End::Native(Why::Overflow));
    assert_eq!(l2.pass_end(3, 4, 4, None), End::Now, "generation 4 received no write and stays open");
}

/// Every order of 12 passes that each run just before or just after
/// their frame's rotation (one pass per frame, one rotation per swap)
/// yields exactly one pass's set in every generation from the second on,
/// and keeps pass order. The control below shows the title's own order
/// failing it.
#[test]
fn every_early_late_history_gives_one_set_per_generation() {
    const FRAMES: u32 = 12;
    for history in 0u32..(1 << FRAMES) {
        let mut l = Ledger::new();
        let mut sel = 0u32;
        let mut gens: Vec<Vec<u64>> = vec![Vec::new()];
        let mut waiting: Option<u64> = None;
        for f in 0..u64::from(FRAMES) {
            let swaps = f + 1;
            let pass = f + 1;
            let early = history & (1 << f) != 0;
            let run_pass = |l: &mut Ledger, gens: &mut Vec<Vec<u64>>, waiting: &mut Option<u64>| {
                match l.pass_end(pass, swaps, swaps, None) {
                    End::Defer => *waiting = Some(pass),
                    End::Now | End::Native(Why::Unsynced) => gens.last_mut().expect("a generation").push(pass),
                    other => panic!("history {history:#b}: unexpected {other:?}"),
                }
            };
            if early {
                run_pass(&mut l, &mut gens, &mut waiting);
            }
            sel ^= 1;
            gens.push(Vec::new());
            match l.rotated(swaps, [sel, sel]) {
                Rotated::Replay => gens.last_mut().expect("a generation").push(waiting.take().expect("a waiting set")),
                Rotated::Idle => {}
                other => panic!("history {history:#b}: unexpected {other:?}"),
            }
            if !early {
                run_pass(&mut l, &mut gens, &mut waiting);
            }
        }
        // Generation 0 is before the first rotation (the title's order),
        // and generation 1 is empty when pass 1 went that way. From
        // generation 2 on, every closed generation holds exactly one
        // pass, in order.
        let closed = &gens[2..gens.len() - 1];
        let mut last = 0;
        for (i, g) in closed.iter().enumerate() {
            assert_eq!(g.len(), 1, "history {history:#b}: generation {} holds {g:?}", i + 2);
            assert!(g[0] > last, "history {history:#b}: order broken at {g:?}");
            last = g[0];
        }
    }
}

/// The title's own order: each pass lands in whatever generation is
/// current. Closed generations (from the first rotation on) and the
/// passes in each, for a 12-frame `history` (bit set: early).
fn native_generations(history: u32, frames: u32) -> Vec<u64> {
    let mut gens = vec![0u64];
    for f in 0..frames {
        let early = history & (1 << f) != 0;
        if early {
            *gens.last_mut().expect("a generation") += 1;
        }
        gens.push(0);
        if !early {
            *gens.last_mut().expect("a generation") += 1;
        }
    }
    gens[1..gens.len() - 1].to_vec()
}

/// The control for the ledger's property: the title's own order breaks
/// as soon as early and late passes mix, so the property is not
/// trivially true.
#[test]
fn the_titles_own_order_breaks_mixed_histories() {
    assert_eq!(native_generations(0b0000, 4), vec![1, 1, 1], "all late: fine");
    assert_eq!(native_generations(0b1111, 4), vec![1, 1, 1], "all early: fine");
    assert_eq!(native_generations(0b0010, 4), vec![2, 0, 1], "late, early, late: a doubled and an empty generation");
}

#[test]
fn the_probe_counts_the_titles_own_doubled_and_empty_generations() {
    const FRAMES: u32 = 12;
    for history in 0u32..(1 << FRAMES) {
        let mut p = ProbeLedger::new();
        for f in 0..u64::from(FRAMES) {
            let swaps = f + 1;
            let early = history & (1 << f) != 0;
            if early {
                let opened = p.pass_begin(swaps);
                p.pass_end(opened, 3);
            }
            p.rotated(swaps);
            if !early {
                let opened = p.pass_begin(swaps);
                p.pass_end(opened, 3);
            }
        }
        let expected = native_generations(history, FRAMES).iter().filter(|&&n| n != 1).count() as u64;
        assert_eq!(p.anomalous, expected, "history {history:#b}");
        assert_eq!(p.closed, u64::from(FRAMES) - 1, "history {history:#b}");
        assert_eq!(p.passes, u64::from(FRAMES));
        assert_eq!(p.records, 3 * u64::from(FRAMES));
        // Frame 0's early pass comes before any rotation and is not judged.
        let judged_early = u64::from((history & !1).count_ones());
        assert_eq!(p.early, judged_early, "history {history:#b}");
        assert_eq!(p.late, u64::from(FRAMES - history.count_ones()), "history {history:#b}");
        assert_eq!(p.split, 0);
    }
    let mut all_late = ProbeLedger::new();
    let mut all_early = ProbeLedger::new();
    for f in 0..12 {
        let o = all_early.pass_begin(f + 1);
        all_early.pass_end(o, 1);
        all_early.rotated(f + 1);
        all_late.rotated(f + 1);
        let o = all_late.pass_begin(f + 1);
        all_late.pass_end(o, 1);
    }
    assert_eq!((all_late.anomalous, all_early.anomalous), (0, 0));
    let mut mixed = ProbeLedger::new();
    // late, early, late: generation 1 gets two passes, generation 2 none.
    mixed.rotated(1);
    let o1 = mixed.pass_begin(1);
    mixed.pass_end(o1, 1);
    let o2 = mixed.pass_begin(2);
    mixed.pass_end(o2, 1);
    mixed.rotated(2);
    mixed.rotated(3);
    let o3 = mixed.pass_begin(3);
    mixed.pass_end(o3, 1);
    mixed.rotated(4);
    assert_eq!((mixed.closed, mixed.anomalous), (3, 2), "{mixed:?}");
}

#[test]
fn the_probe_counts_a_pass_a_rotation_ran_inside() {
    let mut p = ProbeLedger::new();
    p.rotated(1);
    let opened = p.pass_begin(1);
    p.rotated(2);
    p.pass_end(opened, 1);
    assert_eq!(p.split, 1);
    assert_eq!((p.early, p.late), (0, 0), "a split pass is counted as split, not late");
    // A stall (two swaps between rotations) closes no judged generation.
    p.rotated(4);
    assert_eq!((p.closed, p.anomalous), (1, 0));
}

#[test]
fn a_split_pass_does_not_skew_generation_anomalies() {
    // Case A: steady 1-pass-per-generation stream where pass 1 begins in
    // gen 1 before rotation 2 and finishes in gen 2. Both generations had
    // one pass begin, so anomalous stays 0 and split is disjoint from late.
    let mut p = ProbeLedger::new();
    p.rotated(1);
    let o1 = p.pass_begin(2);
    p.rotated(2);
    p.pass_end(o1, 1);
    let o2 = p.pass_begin(3);
    p.pass_end(o2, 1);
    p.rotated(3);
    assert_eq!(
        (p.closed, p.anomalous, p.split, p.early, p.late),
        (2, 0, 1, 1, 0),
        "{p:?}"
    );

    // Case B: gen 1's pass splits into gen 2, and gen 2 genuinely has no
    // pass start in it -> gen 1 is normal (1 start), gen 2 is anomalous
    // (0 starts; not masked by gen 1's return).
    let mut missing = ProbeLedger::new();
    missing.rotated(1);
    let m1 = missing.pass_begin(2);
    missing.rotated(2);
    missing.pass_end(m1, 1);
    missing.rotated(3);
    assert_eq!((missing.closed, missing.anomalous, missing.split), (2, 1, 1), "{missing:?}");

    // Case C: a pass opened before the first rotation that returns after
    // rotation 1 is not judged and does not pollute gen 1.
    let mut pre = ProbeLedger::new();
    let p0 = pre.pass_begin(1);
    pre.rotated(1);
    pre.pass_end(p0, 1);
    let p1 = pre.pass_begin(1);
    pre.pass_end(p1, 1);
    pre.rotated(2);
    assert_eq!(
        (pre.passes, pre.records, pre.closed, pre.anomalous, pre.split, pre.early, pre.late),
        (2, 2, 1, 0, 0, 0, 1),
        "{pre:?}"
    );
}

#[test]
fn the_reader_cache_keeps_each_managers_count_apart() {
    let mut c = ReaderCache::ENTERED;
    c.record(Manager::A, 5);
    assert_eq!(c.resolve(Manager::B, 7, true), Read { value: 7, hit: false, tear: false }, "B was not read under its lock");
    assert_eq!(c.resolve(Manager::A, 5, true), Read { value: 5, hit: true, tear: false });
    c.record(Manager::B, 9);
    assert_eq!(c.resolve(Manager::B, 9, true), Read { value: 9, hit: true, tear: false });
    assert_eq!(c.resolve(Manager::A, 5, true).value, 5, "B's read leaves A's");
}

#[test]
fn a_second_locked_read_replaces_the_first() {
    let mut c = ReaderCache::ENTERED;
    c.record(Manager::A, 5);
    c.record(Manager::A, 8);
    assert_eq!(c.resolve(Manager::A, 8, true), Read { value: 8, hit: true, tear: false });
}

#[test]
fn a_torn_read_gets_the_locked_count_when_on_and_the_live_one_when_probing() {
    let mut c = ReaderCache::ENTERED;
    c.record(Manager::A, 5);
    assert_eq!(c.resolve(Manager::A, 3, true), Read { value: 5, hit: true, tear: true });
    assert_eq!(c.resolve(Manager::A, 3, false), Read { value: 3, hit: true, tear: true });
}

#[test]
fn outside_a_pass_the_live_count_is_returned() {
    let mut c = ReaderCache::IDLE;
    c.record(Manager::A, 5);
    assert_eq!(c, ReaderCache::IDLE, "no pass: nothing is kept");
    assert_eq!(c.resolve(Manager::A, 3, true), Read { value: 3, hit: false, tear: false });
    let entered = ReaderCache::ENTERED;
    assert_eq!(entered.resolve(Manager::A, 3, true), Read { value: 3, hit: false, tear: false }, "before the locked read");
}

#[test]
fn the_reader_scope_clears_on_exit_and_restores_an_outer_pass() {
    assert_eq!(READER_CACHE.get(), ReaderCache::IDLE);
    {
        let _outer = ReaderScope::enter();
        let mut c = READER_CACHE.get();
        c.record(Manager::A, 5);
        READER_CACHE.set(c);
        {
            let _inner = ReaderScope::enter();
            assert_eq!(READER_CACHE.get(), ReaderCache::ENTERED, "a nested pass starts clean");
            let mut c = READER_CACHE.get();
            c.record(Manager::A, 8);
            READER_CACHE.set(c);
        }
        assert_eq!(READER_CACHE.get().resolve(Manager::A, 5, true).value, 5, "the outer pass's count is back");
    }
    assert_eq!(READER_CACHE.get(), ReaderCache::IDLE, "cleared when the pass returns");
}

#[test]
fn checks_accept_the_locks_tls_load_before_and_after_redirection() {
    const IMAGE_SIZE: usize = MANAGERS[1] + SELECTOR + 4;
    const REDIRECTED: [u8; 9] = [0xe8, 0x12, 0x34, 0x56, 0x00, 0x0f, 0x1f, 0x40, 0x00];
    const BAD_NOP: [u8; 9] = [0xe8, 0x12, 0x34, 0x56, 0x00, 0x90, 0x90, 0x90, 0x90];

    let all_sites: Vec<Site> = sites().collect();
    let run = |tls_bytes: &[u8], tls_redirected: bool| {
        checks_with(IMAGE_SIZE, tls_redirected, |at, len| {
            if at == LOCK_TLS_LOAD_AT && len == tls_bytes.len() {
                return Some(tls_bytes);
            }
            if let Some((_, want, _)) = VERIFY.iter().find(|&&(v_at, w, _)| v_at == at && w.len() == len) {
                return Some(want);
            }
            (len == 5).then(|| all_sites.iter().find(|s| s.at == at).map(|s| s.bytes.as_slice())).flatten()
        })
    };

    assert_eq!(run(&LOCK_TLS_LOAD_RAW, false), Ok(()));
    assert_eq!(run(&REDIRECTED, true), Ok(()));
    assert!(run(&REDIRECTED, false).is_err(), "redirected bytes must fail when unredirected");
    assert!(run(&LOCK_TLS_LOAD_RAW, true).is_err(), "raw bytes must fail when redirected");
    assert!(run(&BAD_NOP, true).is_err(), "non-nop4 tail must fail when redirected");
}

#[test]
fn hooks_keep_their_title_target_signatures() {
    let _: extern "system" fn(usize) -> usize = water_pass_outer;
    let _: extern "system" fn(usize, usize) -> usize = route;
}

struct MockState {
    waiting: bool,
}

impl HasWaiting for MockState {
    fn has_waiting(&self) -> bool {
        self.waiting
    }
}

#[test]
fn shared_gate_poisoned_mutex_latches_off_and_rejects_reentry() {
    struct StdSink {
        latched: AtomicUsize,
        dropped: AtomicUsize,
    }
    impl GateSink for StdSink {
        fn on_latch_off(&self, _why: &str) {
            self.latched.fetch_add(1, Relaxed);
        }
        fn on_dropped(&self) {
            self.dropped.fetch_add(1, Relaxed);
        }
    }

    let gate = SharedGate::new(
        Mutex::new(MockState { waiting: false }),
        AtomicU8::new(0),
        StdSink { latched: AtomicUsize::new(0), dropped: AtomicUsize::new(0) },
    );
    gate.activate();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut g = gate.enter(true).expect("initial enter");
        g.state().waiting = true;
        panic!("simulated hook panic");
    }));
    assert!(panicked.is_err());
    // Mirrors `guarded()`: unwind calls `latch_off` after the guard dropped.
    gate.latch_off("a hook panicked");

    assert!(!gate.is_active());
    assert_eq!(gate.sink.latched.load(Relaxed), 1);
    assert_eq!(gate.sink.dropped.load(Relaxed), 1);
    // Subsequent enter observes `LockFail::Poisoned`, returns `None`, and
    // neither re-warns nor double-counts the dropped waiting set.
    assert!(gate.enter(true).is_none());
    assert_eq!(gate.sink.latched.load(Relaxed), 1);
    assert_eq!(gate.sink.dropped.load(Relaxed), 1);
}

#[test]
fn try_lock_probe_skips_when_held_and_recovers_after_poison() {
    let mutex = Mutex::new(ProbeLedger::new());
    {
        let _held = mutex.lock().expect("initial lock");
        assert!(
            try_lock_probe(&mutex).is_none(),
            "contended probe mutex must skip instead of blocking a title thread"
        );
    }
    assert!(try_lock_probe(&mutex).is_some(), "uncontended probe mutex must acquire");

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut g = mutex.lock().expect("lock before panic");
        g.rotated(1);
        panic!("simulated probe panic");
    }));
    assert!(panicked.is_err());
    let recovered = try_lock_probe(&mutex).expect("advisory poison must still allow non-blocking reads");
    assert_eq!(recovered.rotations, 1);
}
