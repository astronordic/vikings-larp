use super::*;

struct Rig {
    pages: Range<usize>,
    copied: Vec<u64>,
    verified: Vec<u64>,
    written: Written,
    asked: u64,
}

type Walk = (Vec<Range<usize>>, usize);

impl Rig {
    fn new(base: usize, pages: usize) -> Self {
        Rig {
            pages: base..base + pages,
            copied: vec![0; pages],
            verified: Vec::new(),
            written: Written::new(),
            asked: 0,
        }
    }

    fn ask(&mut self) -> u64 {
        self.asked += 1;
        self.asked
    }

    fn write(&mut self, page: usize) {
        let asking = self.ask();
        self.written.note(page, asking, true);
    }

    fn refresh(&mut self, first: usize, last: usize, skip: bool) -> Walk {
        let now = self.ask();
        self.refresh_at(now, first, last, skip, |_| true)
    }

    fn refresh_at(
        &mut self,
        now: u64,
        first: usize,
        last: usize,
        skip: bool,
        whole: impl Fn(usize) -> bool,
    ) -> Walk {
        let mut marks = Vec::new();
        let mut noted = Vec::new();
        self.written
            .extend_noted(first, last + 1, skip.then_some(&mut marks), &mut noted);
        let written: BTreeMap<_, _> = noted.into_iter().collect();
        let mut chunks =
            skip.then(|| Chunks::new(&mut self.verified, self.pages.clone(), &marks));
        let (mut runs, mut run, mut passed) = (Vec::new(), None, 0);
        for span in spans(first, last) {
            if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
                runs.extend(run.take().map(|a| a..span.start));
                passed += span.len();
                continue;
            }
            let mut all_fresh = true;
            for page in span.clone() {
                let write = written.get(&page).copied().unwrap_or(0);
                let at = &mut self.copied[page - self.pages.start];
                if !fresh(*at, write) {
                    if whole(page) {
                        *at = now;
                    }
                    all_fresh &= fresh(*at, write);
                    run.get_or_insert(page);
                } else {
                    runs.extend(run.take().map(|a| a..page));
                }
            }
            if let Some(chunks) = chunks.as_mut() {
                chunks.walked(&span, all_fresh);
            }
        }
        runs.extend(run.map(|a| a..last + 1));
        (runs, passed)
    }
}

#[test]
fn periodic_pruning_preserves_dirty_pages_for_overlapping_and_cold_readers() {
    let base = 950 * CHUNK_PAGES;
    let mut rig = Rig::new(base, 2 * CHUNK_PAGES);
    let old = JournalPins::new(base + CHUNK_PAGES - 1, 2);
    let other = JournalPins::new(base, 2 * CHUNK_PAGES);
    rig.refresh(base, base + 63, true);
    rig.write(base + 31);
    rig.write(base + 32);
    drop(other);
    // An unpinned chunk can expire. Both sides of the live range
    // must keep the writes and marks even after thousands of new notes.
    rig.write(base + 64);
    rig.asked += KEEP_ASKS + 1;
    for page in base + 96..base + 96 + PRUNE_FROM + PRUNE_BATCH {
        rig.write(page);
    }
    if !prune_enabled() {
        assert!(rig.written.any(base + 64, base + 65, |_, _| true));
        assert_eq!(rig.refresh(base, base + 63, true).0, [base + 31..base + 33]);
        return;
    }
    assert!(!rig.written.any(base + 64, base + 65, |_, _| true));
    assert!(!rig.written.marks.contains_key(&(base / CHUNK_PAGES + 2)));
    assert!(rig.written.any(base + 96, base + 97, |_, _| true));
    assert_eq!(rig.refresh(base, base + 63, true).0, [base + 31..base + 33]);
    drop(old);
    rig.written.prune_at = base;
    rig.written.prune(rig.asked);
    assert!(!rig.written.any(base, base + 64, |_, _| true));
    // A newly created shadow has no prior timestamps or verified chunks.
    rig.copied.fill(0);
    rig.verified.clear();
    assert_eq!(rig.refresh(base, base + 63, true).0, [base..base + 64]);
}

#[test]
fn merged_snapshot_preserves_same_asking_whole_writes_and_previous_ask() {
    let mut journal = Written::new();
    journal.record(1, 9, None);
    journal.record(1, 9, Some(4));
    journal.record(2, 4, Some(2));
    journal.record(2, 9, Some(8));
    journal.record(2, 9, None);
    journal.record(2, 9, Some(16));
    journal.record(3, 7, None);
    journal.record(3, 10, Some(1));
    journal.record(3, 10, Some(4));
    let mut subs = Vec::new();
    let mut writes = Vec::new();
    let newest = journal.extend_snapshot(1, 4, None, &mut writes, Some(&mut subs));
    assert_eq!(newest, 10);
    assert_eq!(writes, [(1, 9), (2, 9), (3, 10)]);
    assert_eq!(subs, [(2, 9, 4, u16::MAX), (3, 10, 7, 5)]);
}

#[test]
fn spans_are_cut_where_chunks_begin() {
    assert_eq!(spans(5, 5).collect::<Vec<_>>(), [5..6]);
    assert_eq!(
        spans(31, 64).collect::<Vec<_>>(),
        [31..32, 32..64, 64..65]
    );
}

#[test]
fn the_first_walk_takes_all_and_the_next_passes_over_all() {
    let mut r = Rig::new(40, 100);
    assert_eq!(r.refresh(40, 139, true), (vec![40..140], 0));
    assert_eq!(r.refresh(40, 139, true), (vec![], 100));
}

#[test]
fn a_write_has_its_chunk_walked_and_no_other() {
    let mut r = Rig::new(0, 128);
    r.refresh(0, 127, true);
    r.write(70);
    assert_eq!(r.refresh(0, 127, true), (vec![70..71], 96));
    assert_eq!(r.refresh(0, 127, true), (vec![], 128));
}

#[test]
fn a_chunk_walked_in_part_is_not_remembered() {
    let mut r = Rig::new(0, 64);
    r.refresh(0, 39, true);
    assert_eq!(r.refresh(0, 63, true), (vec![40..64], 32));
}

#[test]
fn a_page_taken_in_part_keeps_its_chunk_walked() {
    let mut r = Rig::new(0, 32);
    let now = r.ask();
    r.refresh_at(now, 0, 31, true, |p| p != 5);
    assert_eq!(r.refresh(0, 31, true), (vec![5..6], 0));
}

#[test]
fn a_write_numbered_after_the_standing_asking_keeps_its_chunk_walked() {
    let mut r = Rig::new(0, 32);
    r.refresh(0, 31, true);
    let standing = r.ask();
    r.write(3);
    for _ in 0..2 {
        assert_eq!(
            r.refresh_at(standing, 0, 31, true, |_| true),
            (vec![3..4], 0)
        );
    }
    assert_eq!(r.refresh(0, 31, true), (vec![3..4], 0));
    assert_eq!(r.refresh(0, 31, true), (vec![], 32));
}

#[test]
fn a_passed_over_chunk_ends_a_run_where_it_starts() {
    let mut r = Rig::new(0, 96);
    r.refresh(32, 63, true);
    assert_eq!(r.refresh(0, 95, true), (vec![0..32, 64..96], 32));
}

#[test]
fn the_same_runs_with_and_without_the_skip() {
    let (mut on, mut off) = (Rig::new(17, 300), Rig::new(17, 300));
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    };
    let (mut standing, mut passed) = (None, 0);
    for _ in 0..20_000 {
        match next(8) {
            0 | 1 => {
                let p = 17 + next(300);
                on.write(p);
                off.write(p);
            }
            2 => {
                let asking = on.ask();
                assert_eq!(asking, off.ask());
                standing = Some(asking);
            }
            3 => standing = None,
            _ => {
                let a = 17 + next(300);
                let b = (a + next(200)).min(316);
                let new = on.ask();
                assert_eq!(new, off.ask());
                let now = standing.unwrap_or(new);
                let (head, tail) = (next(2) == 0, next(2) == 0);
                let whole = move |p| !(p == a && head || p == b && tail);
                let (runs_on, skipped) = on.refresh_at(now, a, b, true, whole);
                let (runs_off, none) = off.refresh_at(now, a, b, false, whole);
                assert_eq!(runs_on, runs_off);
                assert_eq!(on.copied, off.copied);
                assert_eq!(none, 0);
                passed += skipped;
            }
        }
    }
    assert!(passed > 0);
}

#[test]
fn every_note_moves_its_chunks_mark_and_none_while_off() {
    let mut w = Written::new();
    w.note(3, 9, false);
    let mut marks = Vec::new();
    let mut noted = Vec::new();
    w.extend_noted(0, 64, Some(&mut marks), &mut noted);
    assert_eq!(noted, [(3, 9)]);
    assert!(marks.is_empty());
    w.note(3, 9, true);
    w.note(33, 9, true);
    noted.clear();
    w.extend_noted(0, 64, Some(&mut marks), &mut noted);
    assert_eq!(marks, [(0, 1), (1, 2)]);
    w.note(3, 9, true);
    marks.clear();
    noted.clear();
    w.extend_noted(0, 32, Some(&mut marks), &mut noted);
    assert_eq!(marks, [(0, 3)]);
    assert!(w.any(33, 34, |p, ask| (p, ask) == (33, 9)));
}
