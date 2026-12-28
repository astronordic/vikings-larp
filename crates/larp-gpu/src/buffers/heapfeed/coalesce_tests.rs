#[test]
fn the_cards_own_ranges_are_looked_at_again_for_every_try() {
    let own = std::cell::RefCell::new((0u64, Vec::<(usize, usize)>::new()));
    let publish = |ranges: &[(usize, usize)]| {
        let mut own = own.borrow_mut();
        own.0 += 1;
        own.1 = ranges.to_vec();
    };
    let first = |at, to| {
        let own = own.borrow();
        (own.0, outside(at, to, &own.1).first().copied())
    };
    let (mut tries, mut done) = (Vec::new(), Vec::new());
    let refused = put_outside(
        (100, 900),
        first,
        |piece, seen, made: &mut Option<()>| {
            tries.push(piece);
            if tries.len() == 2 {
                publish(&[(300, 400), (500, 600)]);
            }
            if own.borrow().0 != seen {
                return Put::OwnMoved;
            }
            if made.take().is_none() && tries.len() == 1 {
                return Put::Want(());
            }
            done.push(piece);
            Put::Done
        },
        |()| {
            publish(&[(300, 400)]);
            Some(())
        },
    );
    assert_eq!(tries, [(100, 900), (100, 300), (100, 300), (400, 500), (600, 900)]);
    assert_eq!(done, [(100, 300), (400, 500), (600, 900)]);
    assert_eq!(refused, 200);
    // All of it the card's by now, and no upload memory to be had.
    let all = |_, _| (0, None);
    assert_eq!(put_outside((100, 900), all, |_, _, _: &mut Option<()>| Put::Want(()), |()| None), 800);
    let whole = |at, to| (0, Some((at, to)));
    assert_eq!(put_outside((100, 900), whole, |_, _, _: &mut Option<()>| Put::Want(()), |()| None), 0);
}

#[test]
fn missed_ranges_are_announced_until_one_is_missed_again() {
    let ranges = crate::copyback::joined(vec![(500, 600), (100, 200), (150, 300), (800, 900)]);
    let mut said = Vec::new();
    let left = until_missed(ranges.clone(), |from, to| {
        said.push((from, to));
        false
    });
    assert_eq!(said, [(100, 300), (500, 600), (800, 900)]);
    assert!(left.is_empty());
    // The one that is missed again is noted by its own announcement.
    let mut tries = 0;
    let left = until_missed(ranges, |_, _| {
        tries += 1;
        tries == 2
    });
    assert_eq!((tries, left), (2, vec![(800, 900)]));
    assert!(until_missed(Vec::new(), |_, _| unreachable!()).is_empty());
}

use super::*;

#[derive(Default)]
struct TestArena {
    most: Option<usize>,
    bytes: Vec<std::mem::MaybeUninit<u8>>,
    cuts: Vec<usize>,
    waiting: usize,
    sent_in: u64,
}

impl ChunkStaging for TestArena {
    fn cut(&mut self, bytes: usize) -> Option<ChunkCut<'_>> {
        assert!(bytes <= CHUNK_BUDGET && bytes.is_multiple_of(16));
        let offset = self.bytes.len();
        let index = self.cuts.len();
        if self.most == Some(index) { return None; }
        self.cuts.push(bytes);
        self.waiting += 1;
        self.bytes.resize(offset + bytes, std::mem::MaybeUninit::new(0xee));
        Some(ChunkCut { index, offset: offset as u64, arena: Some(3), data: &mut self.bytes[offset..] })
    }

    fn taken(&mut self, arena: Option<usize>, number: u64) {
        assert_eq!(arena, Some(3));
        assert_eq!(self.waiting, 1);
        self.waiting -= 1;
        self.sent_in = self.sent_in.max(number);
    }
}

impl TestArena {
    fn contents(&self, copy: &Queued) -> Vec<u8> {
        let start = copy.offset as usize;
        self.bytes[start..start + copy.len as usize].iter().map(|byte| {
            // SAFETY: cut initializes even the padding before staging.
            unsafe { byte.assume_init() }
        }).collect()
    }
}

#[test]
fn packed_snapshots_match_serial_writes_across_shards_and_wraps() {
    const SIZE: usize = 4096;
    let mut scratch = [Vec::new(), Vec::new()];
    let mut pool = [Vec::new(), Vec::new()];
    let mut expected = [0u8; SIZE];
    let mut at = 0;
    for seq in 0..3072u64 {
        let shard = (seq as usize / 11) % 2;
        let len = 8 + (seq as usize % 23);
        if seq % 29 == 0 {
            at = (seq as usize * 37) % SIZE;
        }
        if at + len > SIZE {
            at = 0;
        }
        let buf = &mut scratch[shard];
        let w = ShardedSmallWrite {
            at: at as u64, seq, scratch_off: buf.len() as u32, len: len as u16, shard: shard as u8,
        };
        push_snapshot(&mut pool[shard], w, 128);
        buf.resize(buf.len() + len, seq as u8);
        expected[at..at + len].fill(seq as u8);
        at += len;
    }
    let mut writes = Vec::new();
    collect_snapshots(&mut pool, &mut writes);
    assert!(writes.len() < 1024);
    let mut arena = TestArena::default();
    let mut queued = Vec::new();
    flush_sharded_batch(
        &mut writes, false, &scratch, 0, &[], 0, 42,
        &mut arena, &mut Vec::new(), &mut Vec::new(), &mut queued,
    );
    let mut actual = [0u8; SIZE];
    for q in &queued {
        actual[q.at as usize..(q.at + q.len) as usize].copy_from_slice(&arena.contents(q));
    }
    assert_eq!(actual, expected);
    assert_eq!(arena.waiting, 0);
}

#[test]
fn chunk_preserves_shard_snapshots_gaps_overlap_order_and_cut_accounting() {
    let heap = [0xadu8; 128];
    let base = heap.as_ptr() as usize;
    let mut expected = heap;
    let mut writes = Vec::new();
    let mut scratches = [Vec::new(), Vec::new()];
    // The first two blocks have a protected gap between them. Within
    // the first, bridge a readable gap and preserve touching snapshots.
    for (i, (at, len)) in [(31, 8), (9, 5), (26, 10), (2, 4), (81, 1), (80, 3), (29, 3), (14, 4)]
        .into_iter().enumerate()
    {
        let seq = i as u64 + 1;
        let shard = i % 2;
        let buf = &mut scratches[shard];
        writes.push(ShardedSmallWrite {
            at: at as u64,
            seq,
            scratch_off: buf.len() as u32,
            len: len as u16,
            shard: shard as u8,
        });
        buf.resize(buf.len() + len, seq as u8);
        expected[at..at + len].fill(seq as u8);
    }
    let mut arena = TestArena::default();
    let mut queued = Vec::new();
    flush_sharded_batch(
        &mut writes, false, &scratches, base, &[(base + 20, base + 21)], 12, 42,
        &mut arena, &mut Vec::new(), &mut Vec::new(), &mut queued,
    );
    assert_eq!(arena.cuts, [48]);
    assert_eq!((arena.waiting, arena.sent_in), (0, 42));
    assert_eq!(
        queued.iter().map(|q| (q.at, q.len, q.seq, q.offset, q.pieces)).collect::<Vec<_>>(),
        [(2, 16, 8, 0, 1), (26, 13, 7, 16, 0), (80, 3, 6, 32, 0)],
    );
    queued.sort_unstable_by_key(|q| q.seq);
    for q in &queued {
        assert!(matches!(q.source, Upload::Chunk(0)));
        assert_eq!(q.offset % 16, 0);
        assert_eq!(arena.contents(q), expected[q.at as usize..(q.at + q.len) as usize]);
    }
}

fn queued_range(at: u64, len: u64, seq: u64) -> Queued {
    Queued { at, len, seq, source: Upload::Chunk(0), offset: 0, arena: None, pieces: 1, room: len }
}

#[test]
fn partition_reports_only_an_actual_sort_and_borrows_unobstructed_card_ranges() {
    let mut writes = [32, 8, 24].map(|at| ShardedSmallWrite { at, seq: at, len: 4, ..Default::default() }).to_vec();
    let mut overlap = Vec::new();
    for (lo, hi, sorted) in [(64, 80, false), (16, 20, false), (8, 10, true), (0, 48, false)] {
        assert_eq!(partition_overlapping_small_writes(
            [(lo, hi, 7)].into_iter(), &mut writes, 8, 36, &mut overlap, &mut Vec::new(), &mut Vec::new(),
        ), sorted);
        if sorted {
            assert_eq!(writes.iter().map(|w| w.at).collect::<Vec<_>>(), [24, 32]);
        }
    }
    assert!(writes.is_empty());
    let cards = [(110, 112), (130, 140)];
    let mut out = Vec::new();
    let far = [queued_range(0, 4, 1), queued_range(40, 20, 2)];
    let barriers = build_skip_ranges(&cards, 100, &far, &[], (8, 36), 4, &mut out);
    assert!(std::ptr::eq(barriers, cards.as_slice()));
    assert_eq!(out.capacity(), 0);
    let extra = [ShardedSmallWrite { at: 18, len: 2, ..Default::default() }];
    assert_eq!(
        build_skip_ranges(&cards, 100, &far, &extra, (8, 36), 4, &mut out),
        [(110, 112), (118, 120), (130, 140)],
    );
}

#[test]
fn sharded_gap_fault_keeps_the_two_adjacent_snapshots() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    // SAFETY: private reservation, with only its first page committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), PAGE * 2, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!base.is_null());
    // SAFETY: the first page lies within the reservation above.
    unsafe {
        assert_eq!(VirtualAlloc(base, PAGE, MEM_COMMIT, PAGE_READWRITE), base);
        base.cast::<u8>().write_bytes(0xab, PAGE);
    }
    let start = PAGE as u64 - 4;
    let writes = [
        ShardedSmallWrite { at: start, seq: 5, len: 2, ..Default::default() },
        ShardedSmallWrite { at: start + 6, seq: 3, scratch_off: 2, len: 2, ..Default::default() },
    ];
    let mut dst = [std::mem::MaybeUninit::new(0xee); 8];
    assert_eq!(stage_disjoint(start, &writes, &[vec![1, 2, 3, 4]], base as usize, &mut dst), 5);
    // SAFETY: release the reservation after the read.
    assert_ne!(unsafe { VirtualFree(base, 0, MEM_RELEASE) }, 0);
    // SAFETY: all eight bytes were initialized before staging.
    assert_eq!(dst.map(|b| unsafe { b.assume_init() }), [1, 2, 0, 0, 0, 0, 3, 4]);
}

#[test]
fn sharded_staging_matches_full_barriers_and_chronological_replay() {
    // The reference always sorts and includes every barrier. Build each
    // expected payload from title bytes, then replay snapshots in order.
    let heap: Vec<_> = (0..8192).map(|i| (i * 37 + 11) as u8).collect();
    let base = heap.as_ptr() as usize;
    let cards = [(base + 728, base + 740), (base + 2420, base + 2456)];
    let mut seed = 0x5e6f_fd21_a930_1b47u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as usize % n
    };
    let mut buf = Vec::new();
    for round in 0..2048 {
        let space = [256, 1024, 6000][round % 3];
        let gap = [0, 4, 64, 512][round % 4];
        let mut scratches = vec![Vec::new(); 8];
        let mut writes = Vec::new();
        for i in 0..1 + next(64) {
            let (at, len, shard) = (512 + next(space), 1 + next(80), next(8));
            if intersects_sorted(base + at, base + at + len, &cards) {
                continue;
            }
            let scratch = &mut scratches[shard];
            writes.push(ShardedSmallWrite {
                at: at as u64, seq: (2 * i + 1) as u64, len: len as u16,
                shard: shard as u8, scratch_off: scratch.len() as u32,
            });
            scratch.extend((0..len).map(|_| next(256) as u8));
        }
        writes.sort_by_key(|w| w.shard);
        let bounds = writes.iter().fold((u64::MAX, 0), |(lo, hi), w| {
            (lo.min(w.at), hi.max(w.at + u64::from(w.len)))
        });
        let queued: Vec<_> = (0..next(10)).map(|i| {
            let at = if i % 3 == 0 { 7500 } else { 512 + next(space) };
            queued_range(at as u64, 1 + next(256) as u64, (2 * next(64)) as u64)
        }).collect();
        let (mut overlap, mut boundaries) = (Vec::new(), Vec::new());
        let sorted = partition_overlapping_small_writes(
            queued.iter().map(|q| (q.at, q.at + q.len, q.seq)), &mut writes, bounds.0, bounds.1,
            &mut overlap, &mut boundaries, &mut Vec::new(),
        );
        let mut all = cards.to_vec();
        all.extend(queued.iter().map(|q| (base + q.at as usize, base + (q.at + q.len) as usize)));
        all.extend(overlap.iter().map(|w| (base + w.at as usize, base + w.at as usize + usize::from(w.len))));
        let all = crate::shadow::joined(all);
        let mut skip = Vec::new();
        let barriers = build_skip_ranges(&cards, base, &queued, &overlap, bounds, gap, &mut skip);
        let mut check = |batch: &mut [ShardedSmallWrite], sorted, barriers: &[(usize, usize)], gap| {
            let mut reference = batch.to_vec();
            let mut blocks = Vec::new();
            coalesce_spans_into(&mut reference, base, &all, gap, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
            let (mut arena, mut copies) = (TestArena::default(), Vec::new());
            let lost = flush_sharded_batch(
                batch, sorted, &scratches, base, barriers, gap, 42, &mut arena, &mut Vec::new(), &mut buf, &mut copies,
            );
            assert!(lost.is_empty());
            assert_eq!(copies.len(), blocks.len(), "round {round}");
            let mut offset = 0u64;
            for (q, block) in copies.iter().zip(blocks) {
                let group = &mut reference[block.first..block.first + block.count];
                group.sort_unstable_by_key(|w| w.seq);
                let mut bytes = heap[block.start as usize..block.end as usize].to_vec();
                for w in group.iter() {
                    let at = (w.at - block.start) as usize;
                    bytes[at..at + usize::from(w.len)].copy_from_slice(shard_bytes(&scratches, w));
                }
                let len = block.end - block.start;
                assert_eq!((q.at, q.len, q.seq), (block.start, len, group.last().unwrap().seq), "round {round}");
                assert_eq!((q.offset, q.room, q.pieces), (offset, len.next_multiple_of(16), u32::from(offset == 0)));
                assert!(matches!(q.source, Upload::Chunk(0)) && q.arena == Some(3));
                assert_eq!(arena.contents(q), bytes, "round {round}, block {block:?}");
                offset += q.room;
            }
            assert_eq!(arena.bytes.len(), offset as usize);
            assert_eq!(arena.waiting, 0);
        };
        check(&mut writes, sorted, barriers, gap);
        overlap.sort_unstable_by_key(|w| w.seq);
        let mut tail = overlap.as_mut_slice();
        for seq in boundaries {
            let (epoch, rest) = tail.split_at_mut(tail.partition_point(|w| w.seq < seq));
            check(epoch, false, &cards, 0);
            tail = rest;
        }
        check(tail, false, &cards, 0);
    }
}

#[test]
fn chunk_budget_splits_at_padded_boundary_and_disjoint_writes_bypass_scratch() {
    let scratches = [vec![0x77; SMALL_MAX]];
    let mut writes: Vec<_> = (0..CHUNK_BUDGET / SMALL_MAX + 1)
        .map(|i| ShardedSmallWrite {
            at: (i * (SMALL_MAX + 8)) as u64,
            seq: 100 - i as u64,
            len: (SMALL_MAX - 1) as u16,
            ..Default::default()
        }).collect();
    let mut arena = TestArena::default();
    let mut queued = Vec::new();
    let mut buf = Vec::new();
    flush_sharded_batch(
        &mut writes, false, &scratches, 0, &[], 0, 41, &mut arena, &mut Vec::new(), &mut buf, &mut queued,
    );
    assert_eq!(buf.capacity(), 0);
    assert_eq!(arena.cuts, [CHUNK_BUDGET, SMALL_MAX]);
    assert_eq!((arena.waiting, arena.sent_in), (0, 41));
    assert_eq!(queued.len(), writes.len());
    assert_eq!(queued.iter().map(|q| q.pieces).sum::<u32>(), 2);
    queued.sort_unstable_by_key(|q| q.seq);
    assert!(matches!(queued[0].source, Upload::Chunk(1)));
    assert_eq!(queued[0].offset, CHUNK_BUDGET as u64);
    for (q, w) in queued.iter().rev().zip(&writes) {
        assert_eq!((q.seq, q.at, q.len), (w.seq, w.at, u64::from(w.len)));
        assert_eq!(arena.contents(q), &scratches[0][..SMALL_MAX - 1]);
    }
    let mut untouched = Vec::new();
    flush_sharded_batch(
        &mut writes[..1], false, &scratches, 0, &[], 0, 42, &mut arena, &mut Vec::new(), &mut untouched, &mut queued,
    );
    assert_eq!(untouched.capacity(), 0);
    assert_eq!(arena.contents(queued.last().unwrap()), &scratches[0][..SMALL_MAX - 1]);
    assert_eq!((arena.waiting, arena.sent_in), (0, 42));
}

/// The chunks behind the first one without upload memory do not go up, and
/// are told apart from those that do: only these clear their stripes.
#[test]
fn small_writes_without_upload_memory_are_told_apart() {
    const AT: usize = SMALL_MAX + 8;
    let scratches = [vec![0x77; SMALL_MAX]];
    let fits = CHUNK_BUDGET / SMALL_MAX;
    let mut writes: Vec<_> = (0..2 * fits + 1)
        .map(|i| ShardedSmallWrite { at: (i * AT) as u64, seq: i as u64, len: SMALL_MAX as u16, ..Default::default() })
        .collect();
    for most in 0..=3 {
        let mut arena = TestArena { most: Some(most), ..Default::default() };
        let mut queued = Vec::new();
        let lost = flush_sharded_batch(
            &mut writes, false, &scratches, 0, &[], 0, 5, &mut arena, &mut Vec::new(), &mut Vec::new(), &mut queued,
        );
        let sent = (most * fits).min(writes.len());
        let range = |i: usize| ((i * AT) as u64, SMALL_MAX as u64);
        assert_eq!(queued.iter().map(|q| (q.at, q.len)).collect::<Vec<_>>(), (0..sent).map(range).collect::<Vec<_>>());
        assert_eq!(lost, (sent..writes.len()).map(range).collect::<Vec<_>>());
    }
    // Only the writes' own bytes, not the gap one copy would bridge, and
    // once each where the blocks of a chain share them.
    let mut arena = TestArena { most: Some(0), ..Default::default() };
    let mut lost_of = |writes: &[(u64, u16)], gap| {
        let mut writes: Vec<_> = writes
            .iter()
            .enumerate()
            .map(|(i, &(at, len))| ShardedSmallWrite { at, seq: i as u64, len, ..Default::default() })
            .collect();
        flush_sharded_batch(
            &mut writes, false, &scratches, 0, &[(1 << 40, 1 << 41)], gap, 5, &mut arena, &mut Vec::new(),
            &mut Vec::new(), &mut Vec::new(),
        )
    };
    assert_eq!(lost_of(&[(0, 16), (40, 8), (8, 16)], 64), [(0, 24), (40, 8)]);
    let chain: Vec<_> = (0..40).map(|i| (i * 4000, 4096)).collect();
    assert_eq!(lost_of(&chain, 0), [(0, 39 * 4000 + 4096)]);
}

#[test]
fn split_overlap_stages_in_capture_order_and_retries_only_the_unstaged_tail() {
    let stride = SMALL_MAX - 17;
    let count = CHUNK_BUDGET / stride + 4;
    let end = (count - 1) * stride + SMALL_MAX;
    let mut expected = vec![0; end];
    let mut writes = Vec::new();
    let mut scratch = Vec::new();
    for i in (0..count).rev() {
        let at = i * stride;
        writes.push(ShardedSmallWrite {
            at: at as u64, seq: (count - i) as u64, scratch_off: scratch.len() as u32,
            len: SMALL_MAX as u16, shard: 0,
        });
        scratch.resize(scratch.len() + SMALL_MAX, i as u8);
        expected[at..at + SMALL_MAX].fill(i as u8);
    }
    let heap = vec![0xa5u8; end];
    let base = heap.as_ptr() as usize;
    let pool = [scratch];
    let mut buf = Vec::new();
    for most in [Some(1), None] {
        let mut arena = TestArena { most, ..Default::default() };
        let mut queued = Vec::new();
        let lost = flush_sharded_batch(
            &mut writes, false, &pool, base, &[], 0, 42, &mut arena, &mut Vec::new(), &mut buf, &mut queued,
        );
        let sent = if most.is_some() { CHUNK_BUDGET } else { end };
        if most.is_some() {
            assert_eq!(lost, [(sent as u64, (end - sent) as u64)]);
        } else {
            assert!(lost.is_empty());
        }
        assert_eq!(arena.waiting, 0);
        assert!(queued.iter().all(|q| q.seq == count as u64 && q.pieces == 1));
        assert_eq!(queued.iter().flat_map(|q| arena.contents(q)).collect::<Vec<_>>(), expected[..sent]);
        assert!(buf.capacity() <= CHUNK_BUDGET);
    }
}

/// What had no upload memory goes up with a later take as title memory has
/// it then, above every copy of the same bytes made since.
#[test]
fn lost_small_writes_are_taken_again_with_numbers_of_now() {
    let title: Vec<u8> = (0..3 * SMALL_MAX).map(|i| (i / 7) as u8).collect();
    let base = title.as_ptr() as usize;
    let own = [(base + 100, base + 200)];
    let before = next_seq();
    let mut lost = vec![(40, 100), (120, 8), (300, 2 * SMALL_MAX as u64)];
    let (mut scratch, mut writes, mut bounds) = (vec![9; 5], Vec::new(), (70, 80));
    retake(&mut lost, base, &own, 8, &mut scratch, &mut writes, &mut bounds);
    assert!(lost.is_empty());
    assert_eq!(
        writes.iter().map(|w| (w.at as usize, usize::from(w.len))).collect::<Vec<_>>(),
        [(40, 60), (300, SMALL_MAX), (300 + SMALL_MAX, SMALL_MAX)],
    );
    assert_eq!(bounds, (40, 300 + 2 * SMALL_MAX as u64));
    assert!(writes[0].seq > before && writes.is_sorted_by(|a, b| a.seq < b.seq));
    for w in &writes {
        let bytes = &scratch[w.scratch_off as usize..][..usize::from(w.len)];
        assert_eq!((w.shard, bytes), (8, &title[w.at as usize..][..usize::from(w.len)]));
    }
}

#[test]
fn coalesces_overlapping_touching_and_nearby_outside_cards_own() {
    let heap_start = 0x1000_0000usize;
    let cards_own = vec![(heap_start + 500, heap_start + 600)];
    let mut writes = vec![
        SmallWrite { at: 0, scratch_off: 0, len: 64 },
        // Overlaps first write (later scratch_off wins)
        SmallWrite { at: 32, scratch_off: 64, len: 64 },
        // Gap of 128 bytes (<= 512, outside cards_own) -> merges
        SmallWrite { at: 224, scratch_off: 128, len: 64 },
        // Gap crosses cards_own [500, 600) -> MUST NOT merge
        SmallWrite { at: 620, scratch_off: 192, len: 32 },
        // Touching [620, 652) -> merges
        SmallWrite { at: 652, scratch_off: 224, len: 32 },
        // Gap > 512 -> separate block
        SmallWrite { at: 2000, scratch_off: 256, len: 16 },
    ];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &cards_own, 512, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 3);
    assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 288, true));
    assert_eq!(
        writes[blocks[0].first..blocks[0].first + blocks[0].count]
            .iter()
            .map(|w| w.scratch_off)
            .collect::<Vec<_>>(),
        vec![0, 64, 128]
    );
    assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (620, 684, false));
    assert_eq!(
        writes[blocks[1].first..blocks[1].first + blocks[1].count]
            .iter()
            .map(|w| w.scratch_off)
            .collect::<Vec<_>>(),
        vec![192, 224]
    );
    assert_eq!((blocks[2].start, blocks[2].end, blocks[2].has_overlap), (2000, 2016, false));
}

#[test]
fn zero_gap_mode_merges_touching_and_overlapping_with_zero_gap_reads() {
    // Ported from VODKA v0.7.7 d9ea23e (GPL-3.0-or-later).
    // Capture order differs from address order. The final write wins
    // across the middle of two touching snapshots, leaving byte 8 alone.
    let mut writes = [
        SmallWrite { at: 4, scratch_off: 0, len: 4 },
        SmallWrite { at: 0, scratch_off: 4, len: 4 },
        SmallWrite { at: 9, scratch_off: 8, len: 2 },
        SmallWrite { at: 11, scratch_off: 10, len: 2 },
        SmallWrite { at: 2, scratch_off: 12, len: 4 },
    ];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, 0, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 2);
    let mut bytes = Vec::new();
    for (block, (start, expected)) in blocks.iter().zip([(0, &b"abWXYZgh"[..]), (9, &b"ijkl"[..])]) {
        assert_eq!((block.start, block.end), (start, start + expected.len() as u64));
        assemble_block(
            block.start,
            block.end,
            &mut writes[block.first..block.first + block.count],
            b"efghabcdijklWXYZ",
            &mut bytes,
            |_, _| panic!("zero-gap coalescing must never read heap memory"),
        );
        assert_eq!(bytes, expected);
    }
}

#[test]
fn heap_scatter_switch_matches_host_opt_in_and_gap_follows_it() {
    for on in ["1", "on", " TRUE ", "yes"] {
        assert!(heap_scatter_switch(Some(on)), "{on}");
    }
    for off in ["0", "off", "false", "no", "", "maybe"] {
        assert!(!heap_scatter_switch(Some(off)), "{off}");
    }
    assert!(!heap_scatter_switch(None), "graphics scatter stays opt-in");
    assert_eq!(default_gap(None, true), 0, "scatter drains are zero-gap");
    assert_eq!(default_gap(None, false), COALESCE_GAP, "copy queue keeps gap bridging");
    assert_eq!(default_gap(Some(512), true), 512, "LARP_HEAP_GAP always wins");
    assert_eq!(default_gap(Some(0), false), 0);
}

#[test]
fn heap_scatter_failure_latches_off() {
    note_heap_scatter_failed();
    assert!(!heap_scatter_enabled());
    assert_eq!(coalesce_gap(), std::env::var("LARP_HEAP_GAP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(COALESCE_GAP));
}

#[test]
fn assemble_block_replays_snapshots_chronologically_and_bridges_gaps() {
    let heap_start = 0x2000_0000usize;
    // Simulated CPU title memory (mutated after snapshots to prove snapshot isolation).
    let mut title_mem = vec![0xAAu8; 64];
    // cards_own covers [40, 48): must never be bridged or read.
    let cards_own = vec![(heap_start + 40, heap_start + 48)];
    let mut scratch = Vec::new();
    let mut push_write = |at: u64, bytes: &[u8]| -> SmallWrite {
        let off = scratch.len() as u32;
        scratch.extend_from_slice(bytes);
        SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
    };
    // 0: [0..8) = 0x11
    let w0 = push_write(0, &[0x11; 8]);
    // 1: [4..12) = 0x22 (overlaps w0 on [4..8), must win)
    let w1 = push_write(4, &[0x22; 8]);
    // gap [12..20) in CPU title_mem = 0x77 (outside cards_own)
    title_mem[12..20].fill(0x77);
    // 2: [20..28) = 0x33
    let w2 = push_write(20, &[0x33; 8]);
    // 3: late write landing inside the gap [14..18) = 0x44 (must override gap read!)
    let w3 = push_write(14, &[0x44; 4]);
    // Touching write [28..32) = 0x55
    let w4 = push_write(28, &[0x55; 4]);
    // Separate write after cards_own [50..54) = 0x66
    let w5 = push_write(50, &[0x66; 4]);

    // Mutate title_mem at snapshotted offsets to prove snapshots (not live memory) win.
    title_mem[0..12].fill(0xEE);
    title_mem[14..18].fill(0xEE);
    title_mem[20..32].fill(0xEE);

    let mut writes = vec![w0, w1, w2, w3, w4, w5];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &cards_own, 64, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 2, "cards_own must split the two blocks");
    assert_eq!((blocks[0].start, blocks[0].end), (0, 32));
    assert_eq!((blocks[1].start, blocks[1].end), (50, 54));

    let mut out = Vec::new();
    let mut gap_reads = Vec::new();
    let group = &mut writes[blocks[0].first..blocks[0].first + blocks[0].count];
    assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |at, dst| {
        gap_reads.push((at, at + dst.len() as u64));
        dst.copy_from_slice(&title_mem[at as usize..at as usize + dst.len()]);
    });
    // Only uncovered gaps [12..14) and [18..20) are read from title_mem (never [40..48)).
    assert_eq!(gap_reads, vec![(12, 14), (18, 20)]);
    let mut expected = Vec::new();
    expected.extend_from_slice(&[0x11; 4]); // [0..4)
    expected.extend_from_slice(&[0x22; 8]); // [4..12) w1 overwrote w0 on [4..8)
    expected.extend_from_slice(&[0x77; 2]); // [12..14) bridged gap from title_mem
    expected.extend_from_slice(&[0x44; 4]); // [14..18) w3 snapshot wins over title_mem
    expected.extend_from_slice(&[0x77; 2]); // [18..20) bridged gap from title_mem
    expected.extend_from_slice(&[0x33; 8]); // [20..28) w2
    expected.extend_from_slice(&[0x55; 4]); // [28..32) w4 touching
    assert_eq!(out, expected);
}

#[test]
fn caps_coalesced_span_and_total_bridged_gap_budget() {
    let heap_start = 0x3000_0000usize;
    // 2,000 sparse 1-byte writes separated by COALESCE_GAP (512 B):
    // without caps this would amplify 2 KiB of scratch into a ~1 MiB single span!
    let mut writes: Vec<SmallWrite> = (0..2000u32)
        .map(|i| SmallWrite { at: u64::from(i) * (COALESCE_GAP + 1), scratch_off: i, len: 1 })
        .collect();
    let max_span = 64 << 10;
    let max_total_gap = 128 << 10;
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &[], COALESCE_GAP, max_span, max_total_gap, &mut blocks);
    let mut total_gap = 0u64;
    for b in &blocks {
        assert!(b.end - b.start <= max_span, "span {} exceeded cap {}", b.end - b.start, max_span);
        let group = &writes[b.first..b.first + b.count];
        let payload: u64 = group.iter().map(|w| u64::from(w.len)).sum();
        total_gap += (b.end - b.start).saturating_sub(payload);
    }
    assert!(total_gap <= max_total_gap, "total bridged gap {total_gap} exceeded budget {max_total_gap}");
    assert!(blocks.len() > 2, "sparse writes must split once span/gap caps are hit");
}

#[test]
fn retry_after_partial_flush_preserves_chronological_order() {
    let heap_start = 0x4000_0000usize;
    let mut scratch = Vec::new();
    let mut pending = Vec::new();
    let push = |pending: &mut Vec<SmallWrite>, scratch: &mut Vec<u8>, at: u64, bytes: &[u8]| {
        let off = scratch.len() as u32;
        scratch.extend_from_slice(bytes);
        pending.push(SmallWrite { at, scratch_off: off, len: bytes.len() as u32 });
    };
    // 3 early blocks that will "flush" before Err(want)
    push(&mut pending, &mut scratch, 0, &[0x01; 16]);
    push(&mut pending, &mut scratch, 2000, &[0x02; 16]);
    push(&mut pending, &mut scratch, 4000, &[0x03; 16]);
    // 2 later blocks that stay pending after Err(want)
    push(&mut pending, &mut scratch, 10_000, &[0xAA; 16]);
    push(&mut pending, &mut scratch, 20_000, &[0xBB; 16]);

    let mut blocks = Vec::new();
    coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 5);
    // Simulate Err(want) on block index 3: keep remaining tail [3..].
    retain_unflushed_writes(&mut pending, blocks[3].first, blocks[3].start);
    assert_eq!(pending.len(), 2);

    // While the Feed lock is dropped for want.make(), another thread writes
    // newer bytes overlapping the pending write at 10_000.
    push(&mut pending, &mut scratch, 10_000, &[0xCC; 16]);

    coalesce_spans_into(&mut pending, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 2);
    assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (10_000, 10_016, true));

    let mut out = Vec::new();
    let group = &mut pending[blocks[0].first..blocks[0].first + blocks[0].count];
    assemble_block(blocks[0].start, blocks[0].end, group, &scratch, &mut out, |_, _| unreachable!());
    assert_eq!(out, vec![0xCCu8; 16], "newer write arriving during retry must beat older pending snapshot");
}

#[test]
fn overlapping_writes_across_max_span_boundary_keep_last_writer_wins() {
    let heap_start = 0x5000_0000usize;
    let max_span = 128u64;
    let mut scratch = Vec::new();
    let mut push = |at: u64, bytes: &[u8]| -> SmallWrite {
        let off = scratch.len() as u32;
        scratch.extend_from_slice(bytes);
        SmallWrite { at, scratch_off: off, len: bytes.len() as u32 }
    };
    // Older write straddling the max_span boundary [104..144) = 0x11
    let w_old = push(104, &[0x11; 40]);
    // Leading write [0..96) = 0x22
    let w_head = push(0, &[0x22; 96]);
    // Newer write [96..120) = 0x99 (touching w_head, overlapping w_old on [104..120))
    let w_new = push(96, &[0x99; 24]);

    let mut writes = vec![w_old, w_head, w_new];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);

    // Emitted blocks must be strictly disjoint so copy_runs never reorders overlaps.
    for pair in blocks.windows(2) {
        assert!(pair[0].end <= pair[1].start, "emitted blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
    }

    // Apply all blocks sequentially to a simulated GPU buffer and verify byte-for-byte result.
    let mut gpu = vec![0u8; 160];
    let mut out = Vec::new();
    for b in &blocks {
        let group = &mut writes[b.first..b.first + b.count];
        assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
        gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
    }
    assert_eq!(&gpu[0..96], &[0x22; 96]);
    assert_eq!(&gpu[96..120], &[0x99; 24], "newer write must win over older write on [104..120)");
    assert_eq!(&gpu[120..144], &[0x11; 24]);

    let next = blocks.iter().find(|block| block.start == 128).unwrap();
    retain_unflushed_writes(&mut writes, next.first, next.start);
    compact_pending_writes(&mut writes, &mut scratch);
    assert_eq!(writes, [SmallWrite { at: 128, scratch_off: 0, len: 16 }]);
    assert_eq!(scratch, [0x11; 16]);
}

#[test]
fn zero_max_gap_merges_only_overlapping_and_touching() {
    let heap_start = 0x6000_0000usize;
    let mut writes = vec![
        SmallWrite { at: 0, scratch_off: 0, len: 32 },
        SmallWrite { at: 16, scratch_off: 32, len: 32 },  // overlaps -> merges
        SmallWrite { at: 48, scratch_off: 64, len: 16 },  // touching -> merges
        SmallWrite { at: 65, scratch_off: 80, len: 16 },  // 1-byte gap -> MUST NOT merge when max_gap == 0
    ];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &[], 0, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 2);
    assert_eq!((blocks[0].start, blocks[0].end, blocks[0].has_overlap), (0, 64, true));
    assert_eq!((blocks[1].start, blocks[1].end, blocks[1].has_overlap), (65, 81, false));
}

#[test]
fn compact_pending_reclaims_flushed_scratch_and_preserves_order() {
    let mut scratch = Vec::new();
    scratch.extend_from_slice(&[0xFF; 100]); // dead flushed bytes [0..100)
    let off1 = scratch.len() as u32;
    scratch.extend_from_slice(&[0x11; 8]);
    scratch.extend_from_slice(&[0xEE; 50]); // dead flushed bytes
    let off2 = scratch.len() as u32;
    scratch.extend_from_slice(&[0x22; 12]);

    // Unsorted by scratch_off (e.g. after coalesce_spans_into sorted by `at`)
    let mut pending = vec![
        SmallWrite { at: 10, scratch_off: off2, len: 12 },
        SmallWrite { at: 500, scratch_off: off1, len: 8 },
    ];
    compact_pending_writes(&mut pending, &mut scratch);
    assert_eq!(scratch.len(), 20);
    assert_eq!(pending[0], SmallWrite { at: 500, scratch_off: 0, len: 8 });
    assert_eq!(pending[1], SmallWrite { at: 10, scratch_off: 8, len: 12 });
    assert_eq!(&scratch[0..8], &[0x11; 8]);
    assert_eq!(&scratch[8..20], &[0x22; 12]);
}

#[test]
fn pending_conflicts_skips_disjoint_large_writes_and_catches_overlap_or_gap() {
    let pending = vec![
        SmallWrite { at: 1000, scratch_off: 0, len: 64 },
        SmallWrite { at: 5000, scratch_off: 64, len: 32 },
    ];
    // Far away in both directions -> no flush needed (O(1) envelope skip)
    assert!(!pending_conflicts(&pending, 1000, 5032, 20_000, 30_000, 512));
    assert!(!pending_conflicts(&pending, 1000, 5032, 0, 400, 512));
    // Strictly outside pad (1064 + 512 = 1576) -> no conflict
    assert!(!pending_conflicts(&pending, 1000, 5032, 1576, 4488, 512));
    // Within pad of [1000, 1064) -> conflict
    assert!(pending_conflicts(&pending, 1000, 5032, 1500, 4000, 512));
    // Direct overlap with [5000, 5032) even with pad == 0 -> conflict
    assert!(pending_conflicts(&pending, 1000, 5032, 5016, 12_000, 0));
}

#[test]
fn clipped_pairs_match_capture_order_across_every_retry_boundary() {
    for (first, second) in [((5, 10), (0, 9)), ((0, 15), (0, 4)), ((0, 10), (6, 9)), ((0, 5), (9, 6))] {
        let mut data = Vec::new();
        let mut original = Vec::new();
        let mut expected = [0xAA; 15];
        for (at, len) in [first, second] {
            let off = data.len();
            data.extend((off..off + len).map(|i| i as u8));
            expected[at..at + len].copy_from_slice(&data[off..]);
            original.push(SmallWrite { at: at as u64, len: len as u32, scratch_off: off as u32 });
        }
        original.sort_unstable_by_key(|w| w.at);
        for cut in 1..=15 {
            let mut writes = original.clone();
            let mut scratch = data.clone();
            let mut buf = Vec::new();
            assemble_block(0, cut, &mut writes, &scratch, &mut buf, |_, dst| dst.fill(0xAA));
            assert_eq!(buf, expected[..cut as usize]);
            if cut == 15 {
                continue;
            }
            retain_unflushed_writes(&mut writes, 0, cut);
            compact_pending_writes(&mut writes, &mut scratch);
            // A new snapshot arriving during retry must win over the clipped tails.
            writes.push(SmallWrite { at: cut, scratch_off: scratch.len() as u32, len: 1 });
            scratch.push(0xFF);
            let mut blocks = Vec::new();
            coalesce_spans_into(&mut writes, 0, &[], 4, 15, 4, &mut blocks);
            assert_eq!(blocks.len(), 1);
            assemble_block(cut, 15, &mut writes, &scratch, &mut buf, |_, dst| dst.fill(0xAA));
            assert_eq!(buf[0], 0xFF);
            assert_eq!(buf[1..], expected[cut as usize + 1..]);
        }
    }
}

#[test]
fn overlap_sweep_matches_transitive_closure_and_exact_queue_boundaries() {
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut overlap, mut boundaries, mut spans) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..400 {
        let space = [64, 512, 4096, 65536][round % 4];
        let mut writes: Vec<_> = (0..1 + next() % 80)
            .map(|seq| ShardedSmallWrite {
                at: next() % space,
                seq,
                len: 1 + (next() % 128) as u16,
                scratch_off: seq as u32 * 128,
                shard: (seq % 8) as u8,
            })
            .collect();
        let queued: Vec<_> = (0..next() % 20)
            .map(|_| {
                let at = next() % space;
                (at, at + 1 + next() % (space / 4), next() % 10)
            })
            .collect();
        let end = |w: &ShardedSmallWrite| w.at + u64::from(w.len);
        let min = writes.iter().map(|w| w.at).min().unwrap();
        let max = writes.iter().map(end).max().unwrap();
        // Independent fixed point: expand from directly conflicting byte
        // ranges until no remaining snapshot overlaps a marked range.
        let mut marks = Vec::new();
        let mut expected_seqs = std::collections::BTreeSet::new();
        for &(lo, hi, seq) in &queued {
            if writes.iter().any(|w| w.at < hi && end(w) > lo) {
                marks.push((lo, hi));
                expected_seqs.insert(seq);
            }
        }
        let mut clean = writes.clone();
        let mut moved = Vec::new();
        loop {
            let before = clean.len();
            clean.retain(|w| {
                let hit = marks.iter().any(|&(lo, hi)| w.at < hi && end(w) > lo);
                if hit {
                    marks.push((w.at, end(w)));
                    moved.push(*w);
                }
                !hit
            });
            if clean.len() == before {
                break;
            }
        }
        partition_overlapping_small_writes(
            queued.into_iter(), &mut writes, min, max, &mut overlap, &mut boundaries, &mut spans,
        );
        writes.sort_unstable_by_key(|w| w.seq);
        overlap.sort_unstable_by_key(|w| w.seq);
        moved.sort_unstable_by_key(|w| w.seq);
        assert_eq!(writes, clean, "clean writes in round {round}");
        assert_eq!(overlap, moved, "overlaps in round {round}");
        assert!(boundaries.iter().copied().eq(expected_seqs), "boundaries in round {round}");
    }
}

#[test]
fn fully_covered_burst_releases_excess_capacity_after_the_swap() {
    let mut writes = Vec::with_capacity(131_072);
    writes.push(ShardedSmallWrite { at: 8, seq: 2, scratch_off: 0, len: 16, shard: 0 });
    let mut overlap = Vec::with_capacity(16);
    let mut boundaries = Vec::new();
    partition_overlapping_small_writes(
        [(0, 24, 3), (8, 25, 1)].into_iter(),
        &mut writes,
        8,
        24,
        &mut overlap,
        &mut boundaries,
        &mut Vec::new(),
    );
    assert_eq!(boundaries, [1, 3]);
    assert!(writes.is_empty());
    assert_eq!(overlap.len(), 1);
    assert!(overlap.capacity() >= 131_072);
    clear_submit_batch(&mut writes);
    clear_submit_batch(&mut overlap);
    assert_eq!(writes.capacity(), 16);
    assert!(overlap.is_empty());
    assert_eq!(overlap.capacity(), 65_536);
}

#[test]
fn newest_snapshot_is_borrowed_only_for_fully_covered_windows() {
    let scratches = [vec![1u8; 16], (0u8..16).collect()];
    let mut writes = [
        ShardedSmallWrite { at: 4, seq: 9, scratch_off: 2, len: 10, shard: 1 },
        ShardedSmallWrite { at: 0, seq: 3, scratch_off: 0, len: 16, shard: 0 },
    ];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, 0, &[], 0, 4, 0, &mut blocks);
    let mut sequence = GroupSequence::default();
    let mut buf = Vec::new();
    let mut expected = [1; 16];
    expected[4..14].copy_from_slice(&scratches[1][2..12]);
    assert_eq!(blocks.len(), 4);
    for block in &blocks {
        buf.resize((block.end - block.start) as usize, 0);
        let (seq, bytes) = sequence.overlap_bytes(block, &mut writes, &scratches, &mut buf, |_, _| {
            panic!("unexpected gap")
        });
        let bytes = bytes.unwrap_or(&buf);
        let start = block.start as usize;
        assert_eq!(seq, 9);
        assert_eq!(bytes, &expected[start..start + 4]);
        if start == 4 || start == 8 {
            assert_eq!(bytes.as_ptr(), scratches[1][start - 2..].as_ptr());
        }
    }
}

#[test]
fn mid_sized_threshold_defaults_on_and_clamps_to_the_small_and_mid_bounds() {
    assert_eq!(small_max_from(None), MID_MAX);
    assert_eq!(small_max_from(Some("garbage")), MID_MAX);
    assert_eq!(small_max_from(Some(" 8192 ")), 8192);
    assert_eq!(small_max_from(Some("1")), SMALL_MAX);
    assert_eq!(small_max_from(Some("1000000")), MID_MAX);
    // Every length the coalescer can be given fits a sharded write's `u16`.
    assert!(u16::try_from(small_max_from(Some("65536"))).is_ok());
}

#[test]
fn mid_sized_writes_coalesce_and_replay_byte_exact_in_announcement_order() {
    // Shard 0 holds an 8 KiB and a 12 KiB snapshot, shard 1 a small one
    // that lands inside the first, announced last: it must win.
    let heap_start = 0x3000_0000usize;
    let big_a: Vec<u8> = (0..8192u32).map(|i| (i % 251) as u8).collect();
    let big_b: Vec<u8> = (0..12288u32).map(|i| (i % 239) as u8 ^ 0x5A).collect();
    let small = vec![0xEEu8; 64];
    let mut shard0 = big_a.clone();
    shard0.extend_from_slice(&big_b);
    let scratches = vec![shard0, small.clone()];
    let mut writes = vec![
        ShardedSmallWrite { at: 0, seq: 1, scratch_off: 0, len: 8192, shard: 0 },
        // 1 KiB gap outside `cards_own`: bridged from title memory.
        ShardedSmallWrite { at: 8192 + 1024, seq: 2, scratch_off: 8192, len: 12288, shard: 0 },
        ShardedSmallWrite { at: 4096, seq: 3, scratch_off: 0, len: 64, shard: 1 },
    ];
    let cards_own = vec![(heap_start + (1 << 20), heap_start + (2 << 20))];
    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &cards_own, COALESCE_GAP, MAX_SPAN_BYTES, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert_eq!(blocks.len(), 1, "three mid and small writes make one copy");
    let block = blocks[0];
    assert_eq!((block.start, block.end), (0, 8192 + 1024 + 12288));
    let mut buf = vec![0; (block.end - block.start) as usize];
    let group = &mut writes[block.first..block.first + block.count];
    let (seq, bytes) = GroupSequence::default().overlap_bytes(&block, group, &scratches, &mut buf, |at, dst| {
        dst.iter_mut().enumerate().for_each(|(i, b)| *b = ((at as usize + i) % 7) as u8 | 0x80);
    });
    let bytes = bytes.unwrap_or(&buf);
    assert_eq!(seq, 3);
    let mut want = vec![0u8; bytes.len()];
    want[..8192].copy_from_slice(&big_a);
    for (i, b) in want[8192..9216].iter_mut().enumerate() {
        *b = ((8192 + i) % 7) as u8 | 0x80;
    }
    want[9216..].copy_from_slice(&big_b);
    want[4096..4160].copy_from_slice(&small);
    assert_eq!(bytes, &want[..]);
}

#[test]
fn mid_sized_write_reaches_across_a_split_window_from_more_than_4k_back() {
    let mut writes = [
        SmallWrite { at: 0, len: MID_MAX as u32, scratch_off: 0 },
        SmallWrite { at: 12000, len: 8, scratch_off: MID_MAX as u32 },
    ];
    let mut scratch = vec![0x37; MID_MAX + 8];
    scratch[MID_MAX..].fill(0x52);
    let mut out = Vec::new();
    assemble_block(8192, MID_MAX as u64, &mut writes, &scratch, &mut out, |_, _| {
        panic!("a snapshot covers every byte of this window")
    });
    let mut expected = vec![0x37; 8192];
    expected[3808..3816].fill(0x52);
    assert_eq!(out, expected);
}

#[test]
fn split_windows_keep_the_shared_group_searchable_across_shards() {
    let cap = 2 * SMALL_MAX;
    let mut writes = Vec::new();
    let mut scratches = [Vec::new(), Vec::new()];
    let mut expected = vec![0xAA; cap * 3];
    // Start out of address order. Bridge one gap, then cross each
    // boundary with a snapshot and overwrite part of it from the other shard.
    let ranges = [
        (cap - 1, SMALL_MAX),
        (0, 16),
        (32, SMALL_MAX),
        (SMALL_MAX, SMALL_MAX),
        (cap, 8),
        (cap + SMALL_MAX - 2, SMALL_MAX),
        (2 * cap - 3, 40),
        (2 * cap - 3, 5),
    ];
    for (i, (at, len)) in ranges.into_iter().enumerate() {
        let shard = i % 2;
        let seq = i as u64 + 1;
        let buf = &mut scratches[shard];
        writes.push(ShardedSmallWrite {
            at: at as u64,
            seq,
            scratch_off: buf.len() as u32,
            len: len as u16,
            shard: shard as u8,
        });
        buf.resize(buf.len() + len, seq as u8);
        expected[at..at + len].fill(seq as u8);
    }

    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, 0, &[], 16, cap as u64, 16, &mut blocks);
    assert_eq!(blocks.len(), 3);
    let mut out = Vec::new();
    let mut gaps = Vec::new();
    let mut sequence = GroupSequence::default();
    for block in &blocks {
        let group = &mut writes[block.first..block.first + block.count];
        assert!(group.is_sorted_by_key(|w| w.at));
        out.resize((block.end - block.start) as usize, 0);
        let (seq, bytes) = sequence.overlap_bytes(block, group, &scratches, &mut out, |at, dst| {
            gaps.push((at, dst.len()));
            dst.fill(0xAA);
        });
        let bytes = bytes.unwrap_or(&out);
        assert_eq!(seq, 8);
        assert_eq!(bytes, &expected[block.start as usize..block.end as usize]);
    }
    assert_eq!(gaps, [(16, 16)]);
    // A following group of the same size must not inherit the previous maximum.
    for w in &mut writes {
        w.seq += 10;
    }
    assert_eq!(sequence.latest(writes.len(), &writes).seq, 18);
    assert_eq!(sequence.latest(2 * writes.len(), &writes[..1]).seq, writes[0].seq);
}

#[test]
fn long_overlap_chain_stays_within_max_span_and_preserves_order() {
    let heap_start = 0x7000_0000usize;
    let max_span = 128u64;
    let mut scratch = Vec::new();
    let mut writes = Vec::new();
    let mut expected = vec![0u8; 512];

    // Build an overlapping staircase [0..448) > 3 * max_span, then add an
    // older write straddling a split boundary followed by a newer override.
    for i in 0..27u64 {
        let at = i * 16;
        let val = (i as u8).wrapping_add(1);
        let bytes = [val; 32];
        let off = scratch.len() as u32;
        scratch.extend_from_slice(&bytes);
        writes.push(SmallWrite { at, scratch_off: off, len: 32 });
        expected[at as usize..at as usize + 32].fill(val);
    }
    // Newer write straddling the 128-byte and 256-byte boundaries ([120..264)).
    let override_bytes = [0xFEu8; 144];
    let off = scratch.len() as u32;
    scratch.extend_from_slice(&override_bytes);
    writes.push(SmallWrite { at: 120, scratch_off: off, len: 144 });
    expected[120..264].fill(0xFE);

    let mut blocks = Vec::new();
    coalesce_spans_into(&mut writes, heap_start, &[], 0, max_span, MAX_BRIDGED_GAP_BYTES, &mut blocks);
    assert!(blocks.len() >= 4, "long overlap chain must split into <= max_span windows");
    for pair in blocks.windows(2) {
        assert!(pair[0].end <= pair[1].start, "split blocks overlapped: {:?} vs {:?}", pair[0], pair[1]);
    }

    let mut gpu = vec![0u8; 512];
    let mut out = Vec::new();
    for b in &blocks {
        assert!(b.end - b.start <= max_span, "span {} exceeded cap {max_span}", b.end - b.start);
        let group = &mut writes[b.first..b.first + b.count];
        assemble_block(b.start, b.end, group, &scratch, &mut out, |_, _| unreachable!());
        gpu[b.start as usize..b.end as usize].copy_from_slice(&out);
    }
    assert_eq!(gpu, expected);
}

/// Announces title bytes `[at, at + len)` through shard `index`.
fn announce(shards: &mut [Shard], index: usize, title: &[u8], at: usize, len: usize) {
    let base = title.as_ptr() as usize;
    assert!(shards[index].snapshot(index, base, base + at, len, Event::WriteBack));
}

/// A large copy of `bytes` to `at`, numbered now.
fn large(arena: &mut TestArena, at: usize, bytes: &[u8]) -> Queued {
    let room = bytes.len().next_multiple_of(16);
    let ChunkCut { index, offset, arena: id, data } = arena.cut(room).unwrap();
    for (dst, byte) in data.iter_mut().zip(bytes) {
        dst.write(*byte);
    }
    arena.taken(id, 0);
    Queued {
        seq: next_seq(),
        source: Upload::Chunk(index),
        offset,
        arena: id,
        at: at as u64,
        len: bytes.len() as u64,
        pieces: 1,
        room: room as u64,
    }
}

/// Every small write of `shards`, coalesced as a submission does.
fn drain<'a>(shards: impl Iterator<Item = &'a mut Shard>, arena: &mut TestArena, queued: &mut Vec<Queued>) {
    let (mut writes, mut scratches) = (Vec::new(), Vec::new());
    for shard in shards {
        writes.append(&mut shard.pending_small);
        scratches.push(std::mem::take(&mut shard.scratch));
    }
    flush_sharded_batch(&mut writes, false, &scratches, 0, &[], 0, 7, arena, &mut Vec::new(), &mut Vec::new(), queued);
}

/// The copies of one submission, applied to `card` by their numbers.
fn apply(arena: &TestArena, queued: &mut [Queued], card: &mut [u8]) {
    queued.sort_unstable_by_key(|q| q.seq);
    for q in queued {
        card[q.at as usize..(q.at + q.len) as usize].copy_from_slice(&arena.contents(q));
    }
}

/// Another thread writes and announces the same bytes just after this
/// announcement has read them: the newer bytes must have the later number.
#[test]
fn a_write_announced_while_a_snapshot_reads_is_numbered_after_it() {
    let mut title = vec![1u8; 16];
    let base = title.as_ptr() as usize;
    let [mut old, mut new] = [Shard::new(), Shard::new()];
    assert!(old.snapshot_with(0, base, base, 16, Event::WriteBack, |scratch| {
        scratch.extend_from_slice(&title);
        title.fill(2);
        assert!(new.snapshot(1, base, base, 16, Event::WriteBack));
        0
    }));
    assert!(old.pending_small[0].seq < new.pending_small[0].seq);
    let (mut queued, mut arena, mut card) = (Vec::new(), TestArena::default(), [0; 16]);
    drain([&mut old, &mut new].into_iter(), &mut arena, &mut queued);
    apply(&arena, &mut queued, &mut card);
    assert_eq!(card, [2; 16]);
}

/// A worker finds the range unpublished, and the fill finishes before it
/// gets the feed's lock. It must not take its bytes there, unnumbered,
/// while another thread announces newer ones through a shard.
#[test]
fn bytes_announced_across_the_first_fill_never_beat_a_newer_shard_write() {
    let mut title = vec![1u8; 64];
    let base = title.as_ptr() as usize;
    let range = [AtomicU64::new(0), AtomicU64::new(0)];
    let feed = Mutex::new(());
    let mut shards = [Shard::new(), Shard::new()];
    let mut looks = 0;
    let held = route(
        &range,
        base,
        base + 16,
        |start, stop| {
            assert_eq!((start, stop), (base, base + 64));
            assert!(feed.try_lock().is_ok(), "a shard is taken with the feed's lock let go");
            announce(&mut shards, 0, &title, 0, 16);
            true
        },
        || {
            looks += 1;
            let held = feed.lock().unwrap();
            range[0].store(base as u64, Ordering::Release);
            range[1].store(base as u64 + 64, Ordering::Release);
            held
        },
    );
    // The feed's way: the bytes are taken now, numbered by the cut.
    let unnumbered = held.map(|_held| title[..16].to_vec());
    assert_eq!(looks, 1);
    title[..16].fill(2);
    announce(&mut shards, 1, &title, 0, 16);

    let (mut queued, mut arena) = (Vec::new(), TestArena::default());
    if let Some(bytes) = unnumbered {
        queued.push(large(&mut arena, 0, &bytes));
    }
    drain(shards.iter_mut(), &mut arena, &mut queued);
    let mut card = vec![0; 64];
    apply(&arena, &mut queued, &mut card);
    assert_eq!(card[..16], [2; 16]);
}

#[test]
fn an_announcement_takes_the_feeds_way_before_the_fill_and_with_the_shards_off() {
    let range = [AtomicU64::new(0), AtomicU64::new(0)];
    // Nothing published, also not once the lock is held: dropped and counted there.
    assert_eq!(route(&range, 100, 116, |_, _| panic!("no range yet"), || 1), Some(1));
    // Published on the way to the lock, with the shards off: asked once, then the lock again.
    let (mut asked, mut locked) = (0, 0);
    let publish = || {
        range[0].store(96, Ordering::Release);
        range[1].store(200, Ordering::Release);
        locked += 1;
        locked
    };
    let off = |_, _| {
        asked += 1;
        false
    };
    assert_eq!(route(&range, 100, 116, off, publish), Some(2));
    assert_eq!((asked, locked), (1, 2));
    // Outside the range, it is nobody's.
    for (address, end) in [(80, 96), (200, 216)] {
        assert_eq!(route(&range, address, end, |_, _| panic!("outside"), || panic!("outside")), None::<()>);
    }
}

/// Threads write one title word and announce it through shards of their
/// own while submissions are cut. Each announcement carries the word as it
/// is then, so the last one applied must hold its last value. The word
/// leads a long snapshot, which holds the moment between reading it and
/// queuing it open.
#[test]
fn concurrent_snapshots_never_leave_older_bytes_on_the_card() {
    const THREADS: usize = 4;
    const ROUNDS: usize = 4000;
    let memory: Vec<AtomicU64> = (0..SMALL_MAX / 8).map(|_| AtomicU64::new(0)).collect();
    let title = &memory[0];
    let base = title.as_ptr() as usize;
    let shards: [Mutex<Shard>; THREADS] = std::array::from_fn(|_| Mutex::new(Shard::new()));
    let busy = std::sync::atomic::AtomicUsize::new(0);
    let start = std::sync::Barrier::new(THREADS + 1);
    // Told after the threads are done: a panic here would leave them
    // waiting for the next round.
    let mut stale = 0;
    std::thread::scope(|s| {
        for t in 0..THREADS {
            let (memory, shards, busy, start) = (&memory, &shards, &busy, &start);
            s.spawn(move || {
                for _ in 0..ROUNDS {
                    start.wait();
                    for _ in 0..3 {
                        title.fetch_add(1, Ordering::Relaxed);
                        let mut shard = shards[t].lock().unwrap();
                        // Word by word: the other threads are writing the first.
                        assert!(shard.snapshot_with(t, base, base, SMALL_MAX, Event::WriteBack, |scratch| {
                            let off = scratch.len();
                            for word in memory {
                                scratch.extend_from_slice(&word.load(Ordering::Relaxed).to_ne_bytes());
                            }
                            off
                        }));
                    }
                    busy.fetch_sub(1, Ordering::Release);
                    start.wait();
                }
            });
        }
        for _ in 0..ROUNDS {
            busy.store(THREADS, Ordering::Relaxed);
            start.wait();
            let mut card = [0u8; SMALL_MAX];
            loop {
                let last = busy.load(Ordering::Acquire) == 0;
                let (mut queued, mut arena) = (Vec::new(), TestArena::default());
                // All shards held at once, as a submission's cut does.
                let mut held = shards.each_ref().map(|shard| shard.lock().unwrap());
                drain(held.iter_mut().map(|shard| &mut **shard), &mut arena, &mut queued);
                drop(held);
                apply(&arena, &mut queued, &mut card);
                if last {
                    break;
                }
            }
            let word = u64::from_ne_bytes(card[..8].try_into().unwrap());
            stale += usize::from(word != title.load(Ordering::Relaxed));
            start.wait();
        }
    });
    assert_eq!(stale, 0, "rounds of {ROUNDS} that ended with older bytes");
}
