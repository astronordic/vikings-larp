//! Refreshes of host copies that pass over title memory nothing was written in
//! (`LARP_COLD_SKIP=0` disables, `LARP_COLD_SKIP=alt` alternates; on by default).
//!
//! A refresh walks every 64 KiB page of its range and compares the asking the
//! copy last took the page at with the asking that last found it written
//! (`crate::shadow::Shadow::copy_stale`). A large copy that many submissions
//! refresh is walked whole each time, mostly to find nothing.
//!
//! Each journal shard keeps, per 2 MiB chunk (`CHUNK_PAGES` 64 KiB pages,
//! aligned inside each 64 MiB shard), a monotonic mark of its last write note.
//! A copy keeps per chunk the mark seen when a walk of the whole chunk left
//! every page [`fresh`]. While that mark has not moved, no page of the chunk
//! can be stale, so the chunk is skipped in O(1).

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pages of a chunk: 2 MiB of 64 KiB pages.
pub(crate) const CHUNK_PAGES: usize = 32;

/// `LARP_COLD_SKIP`: 0 off, 1 on (default), 2 alternating (`alt`).
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let val = std::env::var("LARP_COLD_SKIP").ok();
        match val.as_deref().map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "false" | "off" | "no") => 0,
            Some("alt") => 2,
            _ => 1,
        }
    })
}

/// Whether a page taken at asking `taken` (0: never) holds its last write,
/// found at asking `write` (0: none).
pub(crate) fn fresh(taken: u64, write: u64) -> bool {
    taken != 0 && write <= taken
}

// A shadow can keep an old per-page timestamp even after its clean-span
// entry is evicted. Pin every chunk it can read, from construction until
// the last Arc dies. Hash collisions only keep extra history alive.
const PIN_BUCKETS: usize = 1 << 16;
static PINS: [AtomicUsize; PIN_BUCKETS] = [const { AtomicUsize::new(0) }; PIN_BUCKETS];

fn prune_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_WATCH_PRUNE"))
}

pub(super) struct JournalPins(Range<usize>);

impl JournalPins {
    pub(super) fn new(first: usize, pages: usize) -> Self {
        if pages == 0 || !prune_enabled() {
            return Self(0..0);
        }
        let start = first / CHUNK_PAGES;
        let end = (first + pages).div_ceil(CHUNK_PAGES);
        let chunks = start..end.min(start + PIN_BUCKETS);
        for c in chunks.clone() {
            PINS[c % PIN_BUCKETS].fetch_add(1, Ordering::AcqRel);
        }
        Self(chunks)
    }
}

impl Drop for JournalPins {
    fn drop(&mut self) {
        for c in self.0.clone() {
            PINS[c % PIN_BUCKETS].fetch_sub(1, Ordering::AcqRel);
        }
    }
}

const PRUNE_FROM: usize = 4096;
const PRUNE_BATCH: usize = 64;
const KEEP_ASKS: u64 = 65_536;

/// Whether at asking `now` the journal still has every write noted after
/// asking `since`, pinned or not. Half of what `Written::prune` keeps: other
/// threads may have asked again, and pruned, before the caller reads.
pub(crate) fn kept(since: u64, now: u64) -> bool {
    now.saturating_sub(since) <= KEEP_ASKS / 2
}

#[derive(Default)]
struct PageWrite {
    asking: u64,
    previous: u64,
    // None until the kernel reports subpages. A whole-page note then
    // promotes an existing mask, including within the same asking.
    mask: Option<u16>,
}

pub(crate) type Subpage = (usize, u64, u64, u16);

/// One tree traversal supplies page timestamps and their matching masks.
pub(crate) struct Written {
    pages: BTreeMap<usize, PageWrite>,
    marks: BTreeMap<usize, u64>,
    notes: u64,
    prune_at: usize,
    since_prune: usize,
}

impl Written {
    pub(crate) const fn new() -> Self {
        Written {
            pages: BTreeMap::new(),
            marks: BTreeMap::new(),
            notes: 0,
            prune_at: 0,
            since_prune: 0,
        }
    }

    pub(crate) fn insert(&mut self, page: usize, asking: u64) {
        self.record(page, asking, None);
    }

    pub(crate) fn record(&mut self, page: usize, asking: u64, mask: Option<u16>) -> u64 {
        self.note_masked(page, asking, mode() != 0, mask)
    }

    #[cfg(test)]
    fn note(&mut self, page: usize, asking: u64, mark: bool) {
        self.note_masked(page, asking, mark, None);
    }

    /// Clears tracked pages and chunk marks overlapping `[first, last)` in tests.
    #[cfg(test)]
    pub(crate) fn clear_range(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        let keys: Vec<usize> = self.pages.range(first..last).map(|(&p, _)| p).collect();
        for p in keys {
            self.pages.remove(&p);
        }
        let chunks = first / CHUNK_PAGES..last.div_ceil(CHUNK_PAGES);
        let mark_keys: Vec<usize> = self.marks.range(chunks).map(|(&c, _)| c).collect();
        for c in mark_keys {
            self.marks.remove(&c);
        }
    }

    fn note_masked(&mut self, page: usize, asking: u64, mark: bool, mask: Option<u16>) -> u64 {
        if mark {
            self.notes += 1;
            self.marks.insert(page / CHUNK_PAGES, self.notes);
        }
        let entry = self.pages.entry(page).or_default();
        let before = entry.asking;
        if before == asking {
            if let Some(bits) = &mut entry.mask {
                *bits |= mask.unwrap_or(u16::MAX);
            }
        } else {
            entry.previous = before;
            entry.asking = asking;
            entry.mask = mask.or_else(|| entry.mask.map(|_| u16::MAX));
        }
        if before == 0 && self.pages.len() >= PRUNE_FROM && prune_enabled() {
            self.since_prune += 1;
            // Advance faster than a stream of ascending new pages.
            if self.since_prune >= PRUNE_BATCH / 2 {
                self.since_prune = 0;
                self.prune(asking);
            }
        }
        before
    }

    // Bounded work under the shard write lock. A racing new shadow starts
    // with all pages untaken and must acquire this shard before its first
    // snapshot. A shadow that already read it has published its pins via
    // that lock. Never discard an entry on age alone.
    fn prune(&mut self, asking: u64) {
        let cutoff = asking.saturating_sub(KEEP_ASKS);
        let mut expired = smallvec::SmallVec::<[usize; PRUNE_BATCH]>::new();
        let mut next = 0;
        for (&page, entry) in self.pages.range(self.prune_at..).take(PRUNE_BATCH) {
            next = page + 1;
            if entry.asking < cutoff && PINS[page / CHUNK_PAGES % PIN_BUCKETS].load(Ordering::Acquire) == 0 {
                expired.push(page);
            }
        }
        self.prune_at = next;
        for pages in expired.chunk_by(|a, b| a / CHUNK_PAGES == b / CHUNK_PAGES) {
            for page in pages {
                self.pages.remove(page);
            }
            let chunk = pages[0] / CHUNK_PAGES;
            if self.pages.range(chunk * CHUNK_PAGES..(chunk + 1) * CHUNK_PAGES).next().is_none() {
                self.marks.remove(&chunk);
            }
        }
    }

    pub(crate) fn any(&self, first: usize, last: usize, mut pred: impl FnMut(usize, u64) -> bool) -> bool {
        self.pages.range(first..last).any(|(&p, w)| pred(p, w.asking))
    }

    #[cfg(test)]
    pub(crate) fn extend_noted(
        &self,
        first: usize,
        last: usize,
        marks: Option<&mut Vec<(usize, u64)>>,
        out: &mut Vec<(usize, u64)>,
    ) {
        self.extend_snapshot(first, last, marks, out, None);
    }

    /// Append a coherent snapshot, reporting writes newer than the asking
    /// so the caller can decline to cache a standing (older) answer.
    pub(crate) fn extend_snapshot(
        &self,
        first: usize,
        last: usize,
        marks: Option<&mut Vec<(usize, u64)>>,
        out: &mut Vec<(usize, u64)>,
        mut subs: Option<&mut Vec<Subpage>>,
    ) -> u64 {
        if let Some(marks) = marks {
            let chunks = first / CHUNK_PAGES..last.div_ceil(CHUNK_PAGES);
            marks.extend(self.marks.range(chunks).map(|(&c, &m)| (c, m)));
        }
        let mut newest = 0;
        for (&page, w) in self.pages.range(first..last) {
            newest = newest.max(w.asking);
            out.push((page, w.asking));
            if let (Some(subs), Some(mask)) = (&mut subs, w.mask) {
                subs.push((page, w.asking, w.previous, mask));
            }
        }
        newest
    }
}

/// Pages `[first, last]` split at 2 MiB chunk boundaries.
pub(crate) fn spans(first: usize, last: usize) -> impl Iterator<Item = Range<usize>> {
    (first / CHUNK_PAGES..=last / CHUNK_PAGES).map(move |chunk| {
        (chunk * CHUNK_PAGES).max(first)..((chunk + 1) * CHUNK_PAGES).min(last + 1)
    })
}

/// Per-chunk verification cursor for a single `copy_stale` pass.
pub(crate) struct Chunks<'a> {
    pages: Range<usize>,
    verified: &'a mut Vec<u64>,
    marks: &'a [(usize, u64)],
}

impl<'a> Chunks<'a> {
    /// Initializes a chunk cursor over `pages` using `verified` and journal `marks`.
    pub(crate) fn new(
        verified: &'a mut Vec<u64>,
        pages: Range<usize>,
        marks: &'a [(usize, u64)],
    ) -> Self {
        let count = pages
            .end
            .div_ceil(CHUNK_PAGES)
            .saturating_sub(pages.start / CHUNK_PAGES);
        verified.resize(count, 0);
        Chunks {
            pages,
            verified,
            marks,
        }
    }

    fn of(&self, page: usize) -> (usize, u64) {
        let chunk = page / CHUNK_PAGES;
        let mark = self
            .marks
            .binary_search_by_key(&chunk, |m| m.0)
            .map_or(0, |i| self.marks[i].1);
        (chunk.saturating_sub(self.pages.start / CHUNK_PAGES), mark)
    }

    /// True if every page of `span` was verified fresh and its chunk mark has
    /// not advanced since.
    pub(crate) fn unchanged(&self, span: &Range<usize>) -> bool {
        let (at, mark) = self.of(span.start);
        self.verified.get(at).is_some_and(|&v| v != 0 && mark < v)
    }

    /// Records completion of `span`: stores `mark + 1` if all pages in the
    /// copy's slice of this chunk were walked and left fresh.
    pub(crate) fn walked(&mut self, span: &Range<usize>, all_fresh: bool) {
        let chunk = span.start / CHUNK_PAGES;
        let whole = span.start <= (chunk * CHUNK_PAGES).max(self.pages.start)
            && span.end >= ((chunk + 1) * CHUNK_PAGES).min(self.pages.end);
        if all_fresh && whole {
            let (at, mark) = self.of(span.start);
            if let Some(slot) = self.verified.get_mut(at) {
                *slot = mark + 1;
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests;
