use super::cold_skip;
use super::{MARKS_SCRATCH, Scratch, WATCH_SCRATCH, wide_for_each};
use crate::watch::PAGE;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn clean_check_runs_unlocked_and_does_not_overwrite_a_newer_refresh() {
    let key = (123, 456);
    let cache = std::sync::Mutex::new(super::CleanSpans::default());
    cache.lock().unwrap().insert(key, (true, 10, 1));
    assert!(super::clean_hit(&cache, key, |guarded, ask, epoch| {
        assert_eq!((guarded, ask, epoch), (true, 10, 1));
        cache.try_lock().expect("unlocked during watch").insert(key, (false, 12, 3));
        Some(2)
    }));
    assert_eq!(cache.lock().unwrap()[&key], (false, 12, 3));
    assert!(super::clean_hit(&cache, key, |_, _, _| Some(4)));
    assert!(!super::clean_hit(&cache, key, |_, _, _| None));
    assert_eq!(cache.lock().unwrap()[&key], (false, 12, 4));
}

#[test]
fn clean_eviction_keeps_newer_half_even_with_one_shared_asking() {
    use super::{CLEAN_LIMIT, CleanSpans, remember_clean};
    for tied in [false, true] {
        let mut spans = CleanSpans::default();
        for i in 0..CLEAN_LIMIT {
            remember_clean(&mut spans, (i, i + 1), (false, if tied { 1 } else { i as u64 }, 1));
        }
        remember_clean(&mut spans, (1, 2), (true, 1, 2));
        assert_eq!(spans.len(), CLEAN_LIMIT);
        remember_clean(&mut spans, (0, 2), (false, 10_000, 1));
        assert_eq!(spans.len(), CLEAN_LIMIT / 2 + 1);
        assert!(spans.contains_key(&(0, 2)));
        if !tied {
            assert!(spans.values().all(|v| v.1 >= (CLEAN_LIMIT / 2) as u64));
        }
    }
}

#[test]
fn a_scratch_list_comes_back_empty_with_its_memory() {
    let mut list = Scratch::take(&WATCH_SCRATCH);
    list.extend((0..100).map(|i| (i, 1)));
    let (at, capacity) = (list.as_ptr(), list.capacity());
    drop(list);
    for _ in 0..3 {
        let mut list = Scratch::take(&WATCH_SCRATCH);
        assert!(list.is_empty());
        assert_eq!((list.as_ptr(), list.capacity()), (at, capacity));
        list.push((7, 7));
    }
    // The marks' list is another.
    let mut marks = Scratch::take(&MARKS_SCRATCH);
    marks.push((1, 2));
    assert!(Scratch::take(&WATCH_SCRATCH).is_empty());
}

#[test]
fn a_scratch_list_used_inside_its_own_use_is_another_list() {
    let mut outer = Scratch::take(&WATCH_SCRATCH);
    outer.push((1, 10));
    {
        let mut inner = Scratch::take(&WATCH_SCRATCH);
        assert!(inner.is_empty());
        inner.push((2, 20));
        assert_eq!(outer[..], [(1, 10)]);
    }
    outer.push((3, 30));
    assert_eq!(outer[..], [(1, 10), (3, 30)]);
    drop(outer);
    assert!(Scratch::take(&WATCH_SCRATCH).is_empty());
}

#[test]
fn a_scratch_list_is_usable_after_an_unwind() {
    let unwound = std::panic::catch_unwind(|| {
        let mut list = Scratch::take(&WATCH_SCRATCH);
        list.push((1, 1));
        panic!("inside a use");
    });
    assert!(unwound.is_err());
    assert!(Scratch::take(&WATCH_SCRATCH).is_empty());
}

#[test]
fn a_scratch_list_grown_by_one_large_range_gives_its_memory_back() {
    let most = crate::host::KEEP_BYTES / std::mem::size_of::<(usize, u64)>();
    let mut list = Scratch::take(&WATCH_SCRATCH);
    list.reserve_exact(most);
    assert_eq!(list.capacity(), most);
    drop(list);
    let mut list = Scratch::take(&WATCH_SCRATCH);
    assert_eq!(list.capacity(), most);
    list.reserve_exact(most + 1);
    drop(list);
    assert_eq!(Scratch::take(&WATCH_SCRATCH).capacity(), 0);
}

#[test]
fn refresh_buffers_are_empty_reusable_and_reentrant() {
    let pointers = super::with_refresh_scratch(|s| {
        s.marks.push((1, 2));
        s.written.push((3, 4));
        s.subs.push((5, 6, 7, 8));
        super::with_refresh_scratch(|other| assert!(other.written.is_empty()));
        assert_eq!(s.written[..], [(3, 4)]);
        (s.marks.as_ptr(), s.written.as_ptr(), s.subs.as_ptr())
    });
    super::with_refresh_scratch(|s| {
        assert!(s.marks.is_empty() && s.written.is_empty() && s.subs.is_empty());
        assert_eq!(pointers, (s.marks.as_ptr(), s.written.as_ptr(), s.subs.as_ptr()));
    });
}

#[test]
fn copy_groups_split_medium_bursts_without_holes_or_overlaps() {
    use super::{WIDE_JOB, copy_groups, copy_target};
    // Small bursts stay on one thread.
    assert_eq!(copy_target(2 * PAGE, 6), WIDE_JOB);
    assert_eq!(copy_target(8 * PAGE - 1, 4), WIDE_JOB);
    assert_eq!(copy_target(8 * PAGE, 8), PAGE);
    assert_eq!(copy_target(8 * PAGE, 6), 8 * PAGE / 6);
    assert_eq!(copy_target(12 * PAGE, 4), 3 * PAGE);
    assert_eq!(copy_target(10 * WIDE_JOB, 6), WIDE_JOB);
    let small = copy_groups(&[(1, 21, 35), (80, 100, 4 * PAGE - 35)]);
    assert_eq!(small.len(), 1, "a burst under 512 KiB is one group");
    let groups = copy_groups(&[(1, 21, 35), (0, 0, 0), (80, 100, 16 * PAGE - 35)]);
    if crate::optimization("LARP_SHADOW_DYNAMIC_COPY") {
        assert!(groups.len() >= 2);
    }
    let mut total = 0;
    for (src, dst, n) in groups.into_iter().flatten() {
        assert_eq!(src, if total == 0 { 1 } else { 80 + total - 35 });
        assert_eq!(dst, src + 20);
        assert!(n > 0);
        total += n;
    }
    assert_eq!(total, 16 * PAGE);
}

#[test]
fn wide_workers_stay_off_the_frame_cores_on_small_machines() {
    // 8P+8E (24 threads with HT on the P-cores bound to 16 frame
    // threads) and 8C/16T: the OS spreads the wide workers.
    for threads in [4, 8, 12, 16] {
        assert!(!super::pin_wide_workers(threads, None), "{threads}");
    }
    for threads in [17, 24, 32] {
        assert!(super::pin_wide_workers(threads, None), "{threads}");
    }
    // `LARP_WIDE_PIN` says it for the run.
    assert!(super::pin_wide_workers(8, Some("1")));
    assert!(!super::pin_wide_workers(32, Some("0")));
    assert!(!super::pin_wide_workers(32, Some(" off ")));
    assert!(super::pin_wide_workers(32, Some("lots")));
    assert!(!super::pin_wide_workers(8, Some("lots")));
}

#[test]
fn find_pieces_keeps_scan_and_page_order_with_split_unaligned_ranges() {
    let n = 3 * super::WIDE_JOB + 10;
    let old = vec![0u8; n];
    let mut data = old.clone();
    for at in [2, PAGE, super::WIDE_JOB, n - 1] {
        data[at] = 1;
    }
    let (a, b) = (data.as_ptr() as usize, old.as_ptr() as usize);
    let found = super::find_pieces(vec![(a, b, 3, 2, n), (a, a, 0, 0, n), (a, b, 0, 0, 5), (0, 0, 0, 0, 0)]);
    assert_eq!(found, vec![
        vec![(2, PAGE - 5), (PAGE - 3, PAGE), (super::WIDE_JOB - 3, PAGE), (n - 13, 13)],
        vec![], vec![(0, 5)], vec![],
    ]);
}

#[test]
fn wide_for_each_handles_empty_single_and_large_batches() {
    let sum = Arc::new(AtomicU64::new(0));
    let s = sum.clone();
    wide_for_each(Vec::<u64>::new(), move |v| {
        s.fetch_add(v, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 0);

    let s = sum.clone();
    wide_for_each(vec![42u64], move |v| {
        s.fetch_add(v, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 42);

    sum.store(0, Ordering::Relaxed);
    let items: Vec<u64> = (1..=512).collect();
    let s = sum.clone();
    wide_for_each(items, move |v| {
        s.fetch_add(v, Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), 512 * 513 / 2);
}

#[test]
fn wide_for_each_supports_concurrent_callers_without_losing_items() {
    let handles: Vec<_> = (0..4u64)
        .map(|batch_idx| {
            std::thread::spawn(move || {
                let sum = Arc::new(AtomicU64::new(0));
                let items: Vec<u64> = (1..=200).map(|x| x + batch_idx * 1000).collect();
                let expected: u64 = items.iter().sum();
                let s = sum.clone();
                wide_for_each(items, move |v| {
                    s.fetch_add(v, Ordering::Relaxed);
                });
                assert_eq!(sum.load(Ordering::Relaxed), expected);
            })
        })
        .collect();
    for h in handles {
        h.join().expect("caller thread panicked");
    }
}

#[test]
fn plan_stale_spans_copies_only_contiguous_dirty_4k_runs_and_falls_back_safely() {
    const KERNEL_PAGE: usize = 4096;
    let base_page = 0x10_000usize;
    let start = base_page * PAGE;
    let len = 2 * PAGE;
    let mut copied = vec![0u64; 2];

    // First copy (taken == 0): must copy full range even if `subs` is present.
    let p0 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        10,
        &[(base_page, 10)],
        &[(base_page, 10, 0, 0x0002)],
        None,
    );
    assert_eq!(p0.runs.as_slice(), vec![(start, start + len)]);
    assert_eq!(copied, vec![10, 10]);

    // Sparse dirty 4 KiB bits (1, 2 coalesced -> 8 KiB; 5 -> 4 KiB) with prev_ask <= taken.
    let mask0 = (1u16 << 1) | (1u16 << 2) | (1u16 << 5);
    let p1 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        20,
        &[(base_page, 20)],
        &[(base_page, 20, 5, mask0)],
        None,
    );
    assert_eq!(
        p1.runs.as_slice(),
        vec![
            (start + KERNEL_PAGE, start + 3 * KERNEL_PAGE),
            (start + 5 * KERNEL_PAGE, start + 6 * KERNEL_PAGE),
        ]
    );
    assert_eq!(p1.runs.iter().map(|&(a, b)| b - a).sum::<usize>(), 3 * KERNEL_PAGE);

    // Trailing subpage 15 of page 0 + leading subpage 0 of page 1 merge cleanly across 64 KiB boundary.
    let p2 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        30,
        &[(base_page, 30), (base_page + 1, 30)],
        &[(base_page, 30, 15, 1u16 << 15), (base_page + 1, 30, 10, 1u16 << 0)],
        None,
    );
    assert_eq!(
        p2.runs.as_slice(),
        vec![(start + 15 * KERNEL_PAGE, start + 17 * KERNEL_PAGE)]
    );

    // prev_ask > taken -> conservatively falls back to full 64 KiB page.
    let p3 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        40,
        &[(base_page, 40)],
        &[(base_page, 40, 35, 1u16 << 1)],
        None,
    );
    assert_eq!(p3.runs.as_slice(), vec![(start, start + PAGE)]);

    // Promoted u16::MAX (e.g. guard/manual write) -> conservatively copies full 64 KiB page.
    let p4 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        50,
        &[(base_page, 50)],
        &[(base_page, 50, 40, u16::MAX)],
        None,
    );
    assert_eq!(p4.runs.as_slice(), vec![(start, start + PAGE)]);

    // Empty `subs` (guarded view / disabled 4k mode) -> conservatively copies full 64 KiB page.
    let p5 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        None,
        start,
        start + len,
        60,
        &[(base_page + 1, 60)],
        &[],
        None,
    );
    assert_eq!(p5.runs.as_slice(), vec![(start + PAGE, start + 2 * PAGE)]);
}

#[test]
fn plan_stale_piece_spans_copies_only_dirty_4k_runs_clipped_to_pieces() {
    const KERNEL_PAGE: usize = 4096;
    let base_page = 0x20_000usize;
    let start = base_page * PAGE;
    let len = 2 * PAGE;
    let mut copied = vec![10u64; 2];
    let pieces = [
        (start + 2 * KERNEL_PAGE, start + 7 * KERNEL_PAGE),
        (start + 12 * KERNEL_PAGE, start + 20 * KERNEL_PAGE),
    ];
    // Page 0 has dirty bits 0 (outside pieces), 3, 4 (inside piece 0), 12 (inside piece 1);
    // Page 1 has bit 1 (offset 17 * 4K inside piece 1).
    let (runs, _) = super::plan_stale_piece_spans(
        start,
        len,
        &mut copied,
        &pieces,
        (start, start + len),
        20,
        &[(base_page, 20), (base_page + 1, 20)],
        &[
            (base_page, 20, 10, (1u16 << 0) | (1u16 << 3) | (1u16 << 4) | (1u16 << 12)),
            (base_page + 1, 20, 10, 1u16 << 1),
        ],
    );
    assert_eq!(
        runs.as_slice(),
        vec![
            (start + 3 * KERNEL_PAGE, start + 5 * KERNEL_PAGE),
            (start + 12 * KERNEL_PAGE, start + 13 * KERNEL_PAGE),
            (start + 17 * KERNEL_PAGE, start + 18 * KERNEL_PAGE),
        ]
    );

    // Conservative 0xFFFF promotion copies exact piece-clipped whole pages.
    let (fallback, _) = super::plan_stale_piece_spans(
        start,
        len,
        &mut copied,
        &pieces,
        (start, start + len),
        30,
        &[(base_page, 30)],
        &[(base_page, 30, 20, u16::MAX)],
    );
    assert_eq!(
        fallback.as_slice(),
        vec![
            (start + 2 * KERNEL_PAGE, start + 7 * KERNEL_PAGE),
            (start + 12 * KERNEL_PAGE, start + PAGE),
        ]
    );
}

#[test]
fn cold_skip_skips_untouched_2mib_chunks_and_catches_new_writes() {
    let base_page = 0x40_000usize; // chunk-aligned (divisible by 32)
    let chunk_pages = cold_skip::CHUNK_PAGES;
    assert_eq!(base_page % chunk_pages, 0);
    let pages = 2 * chunk_pages; // 4 MiB = 2 chunks
    let start = base_page * PAGE;
    let len = pages * PAGE;
    let mut copied = vec![0u64; pages];
    let mut verified = vec![0u64; 2];

    let mut journal = cold_skip::Written::new();
    journal.insert(base_page + 3, 10);

    let mut written = Vec::new();
    let mut marks = Vec::new();
    journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);

    // First walk: copied == 0 everywhere, so both chunks are walked (64 pages) and stamped fresh.
    let p1 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        Some(&mut verified),
        start,
        start + len,
        10,
        &written,
        &[],
        Some(&marks),
    );
    assert_eq!(p1.runs.as_slice(), vec![(start, start + len)]);
    assert_eq!(p1.walked, 64);
    assert_eq!(p1.passed, 0);

    // Second walk with unchanged journal marks: both 2 MiB chunks are skipped in O(1).
    written.clear();
    marks.clear();
    journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
    let p2 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        Some(&mut verified),
        start,
        start + len,
        11,
        &written,
        &[],
        Some(&marks),
    );
    assert!(p2.runs.is_empty());
    assert_eq!(p2.walked, 0);
    assert_eq!(p2.passed, 64);

    // Write a page inside chunk 1: chunk 0 is skipped (32 pages passed) while chunk 1 catches the write.
    let dirty_page = base_page + chunk_pages + 5;
    journal.insert(dirty_page, 12);
    written.clear();
    marks.clear();
    journal.extend_noted(base_page, base_page + pages, Some(&mut marks), &mut written);
    let p3 = super::plan_stale_spans(
        start,
        len,
        &mut copied,
        Some(&mut verified),
        start,
        start + len,
        12,
        &written,
        &[],
        Some(&marks),
    );
    assert_eq!(p3.passed, 32);
    assert_eq!(p3.walked, 32);
    assert_eq!(p3.runs.as_slice(), vec![(dirty_page * PAGE, (dirty_page + 1) * PAGE)]);
}
