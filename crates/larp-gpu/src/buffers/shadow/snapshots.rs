//! Bytes taken from title memory, and the plan of what to take again.

use super::*;

/// The merge of what the card wrote in a stretch of a copy. `now` is what
/// the card's memory holds there, read once; `was` is the copy's reference
/// for the stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `was`) goes into `title`; every other byte of
/// `title` keeps what was read, so a byte the title wrote and the card did
/// not keeps the title's value. The runs of changed bytes that title memory
/// did not already hold are added to `runs`, as (offset in the stretch plus
/// `at`, bytes): those, and only those, are stored into title memory
/// ([`store_runs`]). A byte between them is not stored, not even with the
/// value just read: a title thread may write it between the read and the
/// store, and nothing excludes it (title writes to write-watched memory
/// fault nowhere), so the store would undo the title's write.
///
/// Nothing is stored into `now`'s source here, and the relay's callers
/// store nothing there: the card may be writing it for a later flight at
/// this moment, and a store there, even of the value just read, could undo
/// that write. Each caller sets the reference itself. (The merge of a
/// waited-for submission stores the merged stretch back into the copy.)
pub(super) fn merge_piece(now: &[u8], was: &[u8], title: &mut [u8], at: usize, runs: &mut Vec<(usize, usize)>) {
    for (a, n) in changed_runs(now, was) {
        let (card, title) = (&now[a..a + n], &mut title[a..a + n]);
        if title != card {
            title.copy_from_slice(card);
            runs.push((at + a, n));
        }
    }
}

/// Stores the runs of a merge ([`merge_piece`]) into title memory: `runs`
/// are (offset, bytes) in `bytes`, whose offset 0 is title address `start`,
/// in order. One [`crate::watch::our_write`] over the runs' cover, from the
/// first run's first byte to the last run's last: the notices of a layer
/// write (final ranges, buffer objects, the title's textures, the fed heap)
/// and the opening of the guarded blocks are made once for the cover, under
/// one hold of the guards' lock, and the runs are written one by one
/// inside it. The notices over the cover are more than was stored, never
/// less: each only makes its consumer take title memory again. The bytes
/// between runs are not written, so the kernel's write watch marks only
/// the pages of runs; a title write between them marks its own.
///
/// What it costs: one kernel write (`crate::host::write_mapped`) per run,
/// all of them inside the one hold of the guards' lock, which a title
/// write to a guarded block anywhere waits for. A stretch of values the
/// card changed in some bytes and not others (floats whose high byte
/// stays) is a run every few bytes ([`STORED`] counts them). The bytes
/// stored; the runs not wholly stored (title memory not writable there,
/// `crate::host::write_mapped`) are added to `failed`, in order.
pub(super) fn store_runs(start: usize, bytes: &[u8], runs: &[(usize, usize)], failed: &mut Vec<(usize, usize)>) -> usize {
    let (Some(&(first, _)), Some(&(last, n))) = (runs.first(), runs.last()) else {
        return 0;
    };
    let mut stored = 0;
    crate::watch::our_write(start + first, last + n - first, || {
        for &(a, n) in runs {
            if crate::host::write_mapped((start + a) as *mut u8, bytes[a..a + n].as_ptr(), n) {
                stored += n;
            } else {
                failed.push((a, n));
            }
        }
    });
    #[cfg(feature = "diagnostics")]
    for (count, v) in STORED.iter().zip([1, runs.len(), last + n - first, stored]) {
        count.fetch_add(v as u64, Ordering::Relaxed);
    }
    stored
}

/// A relay's reference (`held`, the stretch of the copy's reference that
/// starts at offset `from` of the merged stretch) takes what the card wrote
/// (`now`), except where a run of the merge could not be stored (`failed`,
/// offsets in the merged stretch, in order): there it keeps what it held,
/// so the card's bytes still differ from it and the next merge stores them
/// again (larp #5122).
pub(super) fn take_stored(held: &mut [u8], now: &[u8], from: usize, failed: &[(usize, usize)]) {
    let end = from + held.len();
    let mut at = from;
    for &(a, n) in failed {
        let (a, b) = (a.max(from), (a + n).min(end));
        if a >= b {
            continue;
        }
        if at < a {
            held[at - from..a - from].copy_from_slice(&now[at - from..a - from]);
        }
        at = at.max(b);
    }
    if at < end {
        held[at - from..].copy_from_slice(&now[at - from..]);
    }
}

/// Diagnostics, since the last frame-rate line, of [`store_runs`]: stores,
/// their runs, the bytes from each store's first run to its last, and the
/// bytes stored ([`back_line`] says them).
#[cfg(feature = "diagnostics")]
pub(super) static STORED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside(from: usize, to: usize, skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    outside_ranges(&[(from, to)], skip)
}

// Tequila v0.2.0 (#641). `cut` returns disjoint requests in address order,
// so a pending write need only be sorted once and retired at its right edge.
pub(super) fn outside_ranges(ranges: &[Span], mut skip: impl AsMut<[Span]>) -> Vec<Span> {
    let skip = skip.as_mut();
    skip.sort_unstable();
    let mut pending: &[Span] = skip;
    let mut out = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges {
        let mut at = from;
        while let Some(&(a, b)) = pending.first() {
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
            if b > to {
                // The same write may also cover the next request.
                break;
            }
            pending = &pending[1..];
        }
        if at < to {
            out.push((at, to));
        }
    }
    out
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
pub(super) static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in one run).
pub(super) fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let found = fit.map(|i| pool.swap_remove(i));
    drop(pool);
    let mut v = found.unwrap_or_else(|| Vec::with_capacity(n));
    v.clear();
    v
}

/// Maximum total capacity (64 MiB) and single-buffer ceiling retained in [`POOL`].
pub(super) const SNAPSHOT_POOL_KEPT: usize = 64 << 20;

/// Returns a snapshot buffer to the pool: refuses zero-capacity buffers and
/// single buffers larger than [`SNAPSHOT_POOL_KEPT`], keeps at most 8 buffers
/// totaling at most [`SNAPSHOT_POOL_KEPT`] bytes, and drops evictions outside
/// [`POOL`]'s lock.
pub(super) fn give_back(v: Vec<u8>) {
    if v.capacity() == 0 || v.capacity() > SNAPSHOT_POOL_KEPT {
        return;
    }
    let dropped = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.push(v);
        pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
        let mut dropped = if pool.len() > 8 {
            pool.drain(8..).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut total = 0usize;
        let mut i = 0;
        while i < pool.len() {
            let next = total.saturating_add(pool[i].capacity());
            if next <= SNAPSHOT_POOL_KEPT {
                total = next;
                i += 1;
            } else {
                dropped.push(pool.remove(i));
            }
        }
        dropped
    };
    drop(dropped);
}

pub(super) const NOT_WATCHED: u8 = 2;
pub(super) const WATCHED_GUARDED: u8 = 3;

/// Whether `copy_stale` skips 2 MiB chunks with unchanged journal marks
/// (`LARP_COLD_SKIP=0` disables, `LARP_COLD_SKIP=alt` alternates; on by default).
pub(super) fn cold_skip() -> bool {
    match cold_skip::mode() {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20)
                .is_multiple_of(2);
            static LAST: AtomicU8 = AtomicU8::new(2);
            if LAST.swap(u8::from(on), Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "refreshes pass over chunks with no write since from now (LARP_COLD_SKIP=alt): {}",
                    if on {
                        "ON"
                    } else {
                        "off, every page looked at as usual"
                    }
                );
            }
            on
        }
    }
}

/// With [`cold_skip`], since the last log: pages looked at one by one, pages
/// passed over without walking.
pub(super) static COLD_SKIP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`cold_skip`] stats alongside periodic frame metrics when active.
#[cfg(feature = "diagnostics")]
pub(super) fn cold_skip_log(frames: f64) {
    let [walked, passed] = COLD_SKIP.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if walked + passed == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "refreshes with LARP_COLD_SKIP per frame: {:.0} pages of 64 KiB passed over, {:.0} looked at ({:.1}% passed over)",
        passed as f64 / frames,
        walked as f64 / frames,
        passed as f64 * 100.0 / (walked + passed) as f64
    );
}

// Most refreshes touch just one run, or a handful of dirty 4 KiB pages.
pub(super) type Runs = smallvec::SmallVec<[(usize, usize); 8]>;

// The end of each busy interval can produce at most one gap before it.
// Replace already-consumed entries, then append the tail if there is one.
pub(super) fn gaps_in_place(from: usize, to: usize, busy: &mut Runs) {
    busy.sort_unstable();
    let mut at = from;
    let mut write = 0;
    for i in 0..busy.len() {
        let (a, b) = busy[i];
        if a >= to {
            break;
        }
        if a > at {
            busy[write] = (at, a);
            write += 1;
        }
        at = at.max(b);
    }
    busy.truncate(write);
    if at < to {
        busy.push((at, to));
    }
}

pub(super) struct StalePlan {
    pub(super) runs: Runs,
    #[cfg(feature = "diagnostics")]
    pub(super) why: Vec<(usize, usize, bool)>,
    pub(super) walked: usize,
    pub(super) passed: usize,
}

#[derive(Clone, Copy)]
pub(super) enum PiecePage {
    Clean,
    Whole,
    Sub(u16),
}

pub(super) fn push_contiguous_run(runs: &mut Runs, a: usize, b: usize) {
    if a >= b {
        return;
    }
    if let Some(last) = runs.last_mut()
        && a <= last.1
    {
        last.1 = last.1.max(b);
    } else {
        runs.push((a, b));
    }
}

// One bit per kernel page. Widen before shifting past bit 15.
pub(super) fn push_dirty_pages(runs: &mut Runs, page: usize, bits: u16, from: usize, to: usize) {
    const KERNEL_PAGE: usize = 4096;
    const _: () = assert!(PAGE == KERNEL_PAGE * u16::BITS as usize);
    let mut bits = u32::from(bits);
    while bits != 0 {
        let first = bits.trailing_zeros();
        let end = first + (bits >> first).trailing_ones();
        let a = page * PAGE + first as usize * KERNEL_PAGE;
        let b = page * PAGE + end as usize * KERNEL_PAGE;
        push_contiguous_run(runs, a.max(from), b.min(to));
        bits &= u32::MAX << end;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_stale_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    verified: Option<&mut Vec<u64>>,
    from: usize,
    to: usize,
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
    marks: Option<&[(usize, u64)]>,
) -> StalePlan {
    let base = start / PAGE;
    let end = start + len;
    let pages = base..base + copied.len();
    let mut chunks = marks
        .zip(verified)
        .map(|(marks, v)| cold_skip::Chunks::new(v, pages, marks));
    let mut writes = written.iter().peekable();
    let mut sub_iter = subs.iter().peekable();
    let (mut runs, mut run) = (Runs::new(), None::<usize>);
    #[cfg(feature = "diagnostics")]
    let mut why = Vec::new();
    let (mut walked, mut passed) = (0usize, 0usize);
    let last = (to - 1) / PAGE;
    for span in cold_skip::spans(from / PAGE, last) {
        if chunks.as_ref().is_some_and(|c| c.unchanged(&span)) {
            if let Some(first) = run.take() {
                push_contiguous_run(&mut runs, (first * PAGE).max(from), (span.start * PAGE).min(to));
            }
            passed += span.len();
            continue;
        }
        walked += span.len();
        let mut all_fresh = true;
        for page in span.clone() {
            while writes.peek().is_some_and(|w| w.0 < page) {
                writes.next();
            }
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            while sub_iter.peek().is_some_and(|s| s.0 < page) {
                sub_iter.next();
            }
            let sub = sub_iter
                .peek()
                .filter(|s| s.0 == page && s.1 == write && write != 0)
                .map(|s| (s.2, s.3));
            let at = &mut copied[page - base];
            let taken = *at;
            if taken == 0 || write > taken {
                #[cfg(feature = "diagnostics")]
                {
                    let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    why.push((x, y, taken == 0));
                }
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some((prev_ask, bits)) = sub
                    && taken != 0
                    && prev_ask <= taken
                    && bits != 0
                    && bits != u16::MAX
                {
                    if let Some(first) = run.take() {
                        push_contiguous_run(&mut runs, (first * PAGE).max(from), (page * PAGE).min(to));
                    }
                    push_dirty_pages(&mut runs, page, bits, from, to);
                } else {
                    run.get_or_insert(page);
                }
            } else {
                all_fresh &= cold_skip::fresh(*at, write);
                if let Some(first) = run.take() {
                    push_contiguous_run(&mut runs, (first * PAGE).max(from), (page * PAGE).min(to));
                }
            }
        }
        if let Some(chunks) = chunks.as_mut() {
            chunks.walked(&span, all_fresh);
        }
    }
    if let Some(first) = run {
        push_contiguous_run(&mut runs, (first * PAGE).max(from), ((last + 1) * PAGE).min(to));
    }
    StalePlan {
        runs,
        #[cfg(feature = "diagnostics")]
        why,
        walked,
        passed,
    }
}

pub(super) fn plan_stale_piece_spans(
    start: usize,
    len: usize,
    copied: &mut [u64],
    pieces: &[(usize, usize)],
    span: (usize, usize),
    now: u64,
    written: &[(usize, u64)],
    subs: &[(usize, u64, u64, u16)],
) -> (Runs, Vec<(usize, usize, bool)>) {
    let base = start / PAGE;
    let end = start + len;
    let first = pieces[0].0 / PAGE;
    let last = (pieces[pieces.len() - 1].1 - 1) / PAGE;
    let mut writes = written.iter().skip_while(|&&(p, _)| p < first).peekable();
    let mut sub_iter = subs.iter().skip_while(|s| s.0 < first).peekable();
    let mut stale = smallvec::SmallVec::<[(PiecePage, bool); 16]>::with_capacity(last + 1 - first);
    for page in first..=last {
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => {
                writes.next();
                w
            }
            _ => 0,
        };
        while sub_iter.peek().is_some_and(|s| s.0 < page) {
            sub_iter.next();
        }
        let sub = sub_iter
            .peek()
            .filter(|s| s.0 == page && s.1 == write && write != 0)
            .map(|s| (s.2, s.3));
        let at = &mut copied[page - base];
        let taken = *at;
        if taken == 0 || write > taken {
            let entry = if let Some((prev_ask, bits)) = sub
                && taken != 0
                && prev_ask <= taken
                && bits != 0
                && bits != u16::MAX
            {
                PiecePage::Sub(bits)
            } else {
                PiecePage::Whole
            };
            stale.push((entry, taken == 0));
            if (page * PAGE).max(start) >= span.0 && ((page + 1) * PAGE).min(end) <= span.1 {
                *at = now;
            }
        } else {
            stale.push((PiecePage::Clean, false));
        }
    }
    let mut runs = Runs::new();
    let mut why = Vec::new();
    for &(a, b) in pieces {
        let mut run: Option<usize> = None;
        let (lo, hi) = (a / PAGE, (b - 1) / PAGE);
        for page in lo..=hi {
            let (kind, first_copy) = stale[page - first];
            match kind {
                PiecePage::Clean => {
                    if let Some(r) = run.take() {
                        push_contiguous_run(&mut runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                }
                PiecePage::Whole => {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    if cfg!(feature = "diagnostics") && x < y {
                        why.push((x, y, first_copy));
                    }
                    run.get_or_insert(page);
                }
                PiecePage::Sub(bits) => {
                    let (x, y) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(b));
                    if cfg!(feature = "diagnostics") && x < y {
                        why.push((x, y, first_copy));
                    }
                    if let Some(r) = run.take() {
                        push_contiguous_run(&mut runs, (r * PAGE).max(a), (page * PAGE).min(b));
                    }
                    push_dirty_pages(&mut runs, page, bits, a, b);
                }
            }
        }
        if let Some(r) = run {
            push_contiguous_run(&mut runs, (r * PAGE).max(a), ((hi + 1) * PAGE).min(b));
        }
    }
    (runs, why)
}
