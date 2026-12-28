//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], [`aliases_of_range`],
//! for the write guards).
//!
//! Adapted from Mae McConigly and vanya890, larpcity/larp#1260 (d1393cc2).

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};

/// The unit of [`Views::by_section`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

/// Maximum number of coalesced contiguous spans published in the lock-free
/// [`SHOWN`] cache. Beyond this, [`shown`] falls back to [`VIEWS`]'s read lock.
const SHOWN_INLINE: usize = 64;

#[inline]
fn is_whole_aligned(at: usize, len: usize, offset: u64) -> bool {
    at.is_multiple_of(ALIAS_BLOCK)
        && offset.is_multiple_of(ALIAS_BLOCK as u64)
        && len.is_multiple_of(ALIAS_BLOCK)
}

#[inline]
fn aligned_blocks(at: usize, len: usize, offset: u64) -> Option<(u64, usize)> {
    if !at.is_multiple_of(ALIAS_BLOCK) || !offset.is_multiple_of(ALIAS_BLOCK as u64) {
        return None;
    }
    let blocks = len / ALIAS_BLOCK;
    (blocks > 0).then_some((offset / ALIAS_BLOCK as u64, blocks))
}

/// View-level index of one section's block-aligned mappings, bucketed by
/// power-of-two block count (`block_count.ilog2()`).
#[derive(Default)]
struct SectionIndex {
    /// Active size classes sorted by `class = block_count.ilog2()`, each
    /// mapping `(section_block, view_base) -> block_count`.
    classes: Vec<(u8, BTreeMap<(u64, usize), usize>)>,
    count: usize,
    /// Active non-empty views in this section not fully covered by `classes`
    /// (unaligned base/offset or non-block-multiple length). While > 0,
    /// `insert_view` conservatively keeps `watch::views_mapped` enabled.
    unindexed: usize,
    /// True once any two indexed views in this section overlap in section-block
    /// space; cleared whenever `count <= 1`.
    has_overlap: bool,
}

impl SectionIndex {
    fn is_empty(&self) -> bool {
        self.count == 0 && self.unindexed == 0
    }

    // A class-k view has at most 2^(k+1)-1 blocks. Include every start
    // that could still reach the query, even behind shorter, later views
    // or another mapping at the same section offset.
    fn each_overlapping(&self, start: u64, end: u64, mut f: impl FnMut(u64, u64, usize) -> bool) {
        debug_assert!(start < end);
        for &(class, ref map) in &self.classes {
            let max_len = (1u64 << (u32::from(class) + 1)) - 1;
            let lo = start.saturating_sub(max_len - 1);
            for (&(v_blk, v_at), &v_cnt) in map.range((lo, 0)..(end, 0)) {
                let v_end = v_blk.saturating_add(v_cnt as u64);
                if v_end > start && !f(v_blk, v_end, v_at) {
                    return;
                }
            }
        }
    }

    /// Inserts an aligned view and returns whether it overlapped an existing one.
    fn insert(&mut self, sec_block: u64, view_at: usize, block_count: usize) -> bool {
        debug_assert!(block_count > 0);
        let mut overlaps = false;
        if self.count > 0 {
            self.each_overlapping(
                sec_block,
                sec_block.saturating_add(block_count as u64),
                |_, _, _| {
                    overlaps = true;
                    false
                },
            );
            self.has_overlap |= overlaps;
        }
        let class = block_count.ilog2() as u8;
        let inserted = match self.classes.binary_search_by_key(&class, |&(c, _)| c) {
            Ok(i) => self.classes[i]
                .1
                .insert((sec_block, view_at), block_count)
                .is_none(),
            Err(i) => {
                self.classes.insert(
                    i,
                    (class, BTreeMap::from([((sec_block, view_at), block_count)])),
                );
                true
            }
        };
        self.count += usize::from(inserted);
        overlaps
    }

    fn remove(&mut self, sec_block: u64, view_at: usize, block_count: usize) {
        let class = block_count.ilog2() as u8;
        if let Ok(i) = self.classes.binary_search_by_key(&class, |&(c, _)| c)
            && self.classes[i].1.remove(&(sec_block, view_at)).is_some()
        {
            self.count -= 1;
            if self.classes[i].1.is_empty() {
                self.classes.remove(i);
            }
            if self.count <= 1 {
                self.has_overlap = false;
            }
        }
    }

    fn aliases_at(&self, sec_block: u64, exclude_at: usize) -> Vec<usize> {
        let mut out = Vec::new();
        self.each_overlapping(sec_block, sec_block + 1, |v_blk, _, v_at| {
            let alias = v_at + ((sec_block - v_blk) as usize) * ALIAS_BLOCK;
            if alias != exclude_at {
                out.push(alias);
            }
            true
        });
        // Each disjoint virtual view contributes at most one address.
        out.sort_unstable();
        out
    }
}

/// Lock-free seqlock cache of coalesced `[start, end)` mapped spans for [`shown`].
///
/// Adjacent views (e.g. hundreds of 4 MiB views across a 6.1 GiB region)
/// coalesce into a handful of contiguous spans. Readers verify an even
/// sequence number with zero locks and zero atomic RMWs, falling back to
/// [`VIEWS`]'s read lock while a writer updates or if `spans.len() > SHOWN_INLINE`.
///
/// The first acquire pairs with the previous even publication. If any
/// relaxed payload load observes a later write, the release/acquire fences
/// synchronize through that slot (or count), so the final sequence load
/// must see at least that writer's odd value. All slots are atomic and
/// permanently allocated, even when a reader discards a mixed snapshot.
#[repr(align(64))]
struct ShownCache {
    seq: AtomicUsize,
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); SHOWN_INLINE],
}

impl ShownCache {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; SHOWN_INLINE],
        }
    }

    /// Publishes `spans` into the lock-free snapshot (caller holds `VIEWS` write lock).
    fn publish(&self, spans: &BTreeMap<usize, usize>) {
        let n = spans.len();
        if n > SHOWN_INLINE && self.count.load(Relaxed) == usize::MAX {
            return;
        }
        let s = self.seq.load(Relaxed);
        self.seq.store(s.wrapping_add(1), Relaxed);
        std::sync::atomic::fence(Release);
        if n <= SHOWN_INLINE {
            for (i, (&start, &end)) in spans.iter().enumerate() {
                self.slots[i].0.store(start, Relaxed);
                self.slots[i].1.store(end, Relaxed);
            }
            self.count.store(n, Relaxed);
        } else {
            self.count.store(usize::MAX, Relaxed);
        }
        self.seq.store(s.wrapping_add(2), Release);
    }

    #[inline]
    fn try_contains(&self, at: usize, end: usize) -> Option<bool> {
        let s1 = self.seq.load(Acquire);
        let count = self.count.load(Relaxed);
        if s1 & 1 != 0 || count > SHOWN_INLINE {
            return None;
        }
        let (mut lo, mut hi) = (0usize, count);
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            if self.slots[mid].0.load(Relaxed) <= at {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let found = lo > 0 && {
            let (b, e) = (
                self.slots[lo - 1].0.load(Relaxed),
                self.slots[lo - 1].1.load(Relaxed),
            );
            b <= at && end <= e
        };
        std::sync::atomic::fence(Acquire);
        (self.seq.load(Relaxed) == s1).then_some(found)
    }
}

struct Views {
    /// xmem lifts a virtual view before replacing any part of it. Virtual
    /// ranges are disjoint, but their section ranges can overlap arbitrarily.
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// Maximal coalesced contiguous non-empty `[start, end)` spans of `views`.
    spans: BTreeMap<usize, usize>,
    /// By section handle: block-aligned views of that section (e.g. Bink's
    /// video planes mapped at more than one address for [`aliases_of_block`]).
    by_section: BTreeMap<usize, SectionIndex>,
}

static VIEWS: RwLock<Views> = RwLock::new(Views::new());
static SHOWN: ShownCache = ShownCache::new();
static HAS_VIEWS: AtomicBool = AtomicBool::new(false);

impl Views {
    const fn new() -> Self {
        Self {
            views: BTreeMap::new(),
            spans: BTreeMap::new(),
            by_section: BTreeMap::new(),
        }
    }

    fn add_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) -> bool {
        if len == 0 {
            return false;
        }
        let index = self.by_section.entry(section).or_default();
        if !is_whole_aligned(at, len, offset) {
            index.unindexed += 1;
        }
        let overlaps =
            aligned_blocks(at, len, offset).is_some_and(|(blk, n)| index.insert(blk, at, n));
        overlaps || index.unindexed > 0
    }

    fn remove_index(&mut self, at: usize, (len, section, offset): (usize, usize, u64)) {
        if len == 0 {
            return;
        }
        if let Some(index) = self.by_section.get_mut(&section) {
            if !is_whole_aligned(at, len, offset) {
                index.unindexed = index.unindexed.saturating_sub(1);
            }
            if let Some((sec_block, blocks)) = aligned_blocks(at, len, offset) {
                index.remove(sec_block, at, blocks);
            }
            if index.is_empty() {
                self.by_section.remove(&section);
            }
        }
    }

    /// Join the at most two adjacent spans of a newly mapped virtual range.
    fn add_span(&mut self, at: usize, end: usize) {
        let mut start = at;
        if let Some((&left, &stop)) = self.spans.range(..at).next_back()
            && stop == at
        {
            self.spans.remove(&left);
            start = left;
        }
        let stop = self.spans.remove(&end).unwrap_or(end);
        self.spans.insert(start, stop);
    }

    /// Removes the entire view and splits its covering span at both edges.
    fn retire(&mut self, base: usize) {
        let view = self.views.remove(&base).unwrap();
        self.remove_index(base, view);
        let end = base + view.0;
        let (&left, &right) = self.spans.range(..=base).next_back().unwrap();
        self.spans.remove(&left);
        if left < base {
            self.spans.insert(left, base);
        }
        if end < right {
            self.spans.insert(end, right);
        }
    }

    /// Inserts or replaces a view and returns (coverage changed, notify guards).
    fn insert_view(&mut self, at: usize, len: usize, section: usize, offset: u64) -> (bool, bool) {
        let Some(end) = at.checked_add(len).filter(|&end| end > at) else {
            return (false, false);
        };
        let view = (len, section, offset);
        // A same-size replacement changes reverse lookups but not coverage.
        if let Some(old) = self.views.get_mut(&at).filter(|old| old.0 == len) {
            let old = std::mem::replace(old, view);
            self.remove_index(at, old);
            return (false, self.add_index(at, view));
        }
        // Normally xmem has already retired these. Handle address reuse
        // here too, so no replaced tail survives in either index.
        self.remove_views(at, len);
        self.views.insert(at, view);
        self.add_span(at, end);
        (true, self.add_index(at, view))
    }

    /// Forget every touching view, including one starting before the cut.
    fn remove_views(&mut self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        if at >= end || self.views.is_empty() {
            return false;
        }
        let mut changed = false;
        // Walk backwards so the common single-view cut needs no allocation.
        while let Some((&base, &(bytes, ..))) = self.views.range(..end).next_back() {
            if base + bytes <= at {
                break;
            }
            self.retire(base);
            changed = true;
            if base <= at {
                break;
            }
        }
        changed
    }

    fn contains_span(&self, at: usize, end: usize) -> bool {
        self.spans
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &span_end)| end <= span_end)
    }

    fn aliases_of_block(&self, block: usize) -> Vec<usize> {
        let Some((&base, &(len, section, offset))) = self.views.range(..=block).next_back() else {
            return Vec::new();
        };
        if block - base >= len {
            return Vec::new();
        }
        let index = &self.by_section[&section];
        if !index.has_overlap && index.unindexed == 0 {
            return Vec::new();
        }
        let Some(off) = offset.checked_add((block - base) as u64) else {
            return Vec::new();
        };
        if !off.is_multiple_of(ALIAS_BLOCK as u64) {
            return Vec::new();
        }
        index.aliases_at(off / ALIAS_BLOCK as u64, block)
    }

    fn aliases_of_range(
        &self,
        at: usize,
        len: usize,
        fewer_than: usize,
        mut each: impl FnMut(usize),
    ) {
        if len == 0 || fewer_than == 0 {
            return;
        }
        let first = at / ALIAS_BLOCK * ALIAS_BLOCK;
        let end = at.saturating_add(len);
        let start = self
            .views
            .range(..=first)
            .next_back()
            .map_or(first, |(&base, _)| base);
        let mut overlaps = smallvec::SmallVec::<[(u64, u64, usize); 4]>::new();
        let mut aliases = smallvec::SmallVec::<[usize; 4]>::new();
        for (&base, &(bytes, section, offset)) in self.views.range(start..end) {
            let index = &self.by_section[&section];
            if !index.has_overlap && index.unindexed == 0 {
                continue;
            }
            let from = base.max(first).div_ceil(ALIAS_BLOCK);
            let to = (base + bytes).min(end).div_ceil(ALIAS_BLOCK);
            if from >= to {
                continue;
            }
            // Unaligned sources can still name an aligned section block.
            // Match the scalar query for these and for partial tails.
            if !is_whole_aligned(base, bytes, offset) {
                for b in from..to {
                    let found = self.aliases_of_block(b * ALIAS_BLOCK);
                    if found.len() < fewer_than {
                        found.into_iter().for_each(&mut each);
                    }
                }
                continue;
            }
            // Query the section once per source view. The threshold is per
            // block, since each alias can cover a different part of the run.
            let sec = offset / ALIAS_BLOCK as u64 + (from - base / ALIAS_BLOCK) as u64;
            overlaps.clear();
            index.each_overlapping(sec, sec + (to - from) as u64, |s, e, addr| {
                if addr != base {
                    overlaps.push((s, e, addr));
                }
                true
            });
            if overlaps.is_empty() {
                continue;
            }
            for i in 0..to - from {
                let cur = sec + i as u64;
                aliases.clear();
                for &(s, e, addr) in &overlaps {
                    if s <= cur && cur < e {
                        aliases.push(addr + (cur - s) as usize * ALIAS_BLOCK);
                        if aliases.len() == fewer_than {
                            break;
                        }
                    }
                }
                if aliases.len() < fewer_than {
                    aliases.sort_unstable();
                    aliases.iter().copied().for_each(&mut each);
                }
            }
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    if !HAS_VIEWS.load(Acquire) {
        return Vec::new();
    }
    views_read().aliases_of_block(block)
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range.
pub(crate) fn aliases_of_range(at: usize, len: usize, fewer_than: usize, each: impl FnMut(usize)) {
    if !HAS_VIEWS.load(Acquire) {
        return;
    }
    views_read().aliases_of_range(at, len, fewer_than, each);
}

fn views_read() -> std::sync::RwLockReadGuard<'static, Views> {
    VIEWS.read().unwrap_or_else(|e| e.into_inner())
}

fn views_write() -> std::sync::RwLockWriteGuard<'static, Views> {
    VIEWS.write().unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_mapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    let needs_notify = {
        let mut v = views_write();
        let (spans_changed, notify) = v.insert_view(at, len, section, offset);
        if spans_changed {
            SHOWN.publish(&v.spans);
        }
        HAS_VIEWS.store(!v.views.is_empty(), Release);
        notify
    };
    if needs_notify {
        // Writable from now on: guarded blocks at other addresses of these
        // bytes are noted written (`crate::watch`; not under our lock, which
        // the guards take after their own).
        crate::watch::views_mapped(at, len);
    }
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    if len == 0 || !HAS_VIEWS.load(Acquire) {
        return;
    }
    let mut v = views_write();
    if v.remove_views(at, len) {
        SHOWN.publish(&v.spans);
        HAS_VIEWS.store(!v.views.is_empty(), Release);
    }
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let Some(end) = at.checked_add(len.max(1)) else {
        return false;
    };
    SHOWN
        .try_contains(at, end)
        .unwrap_or_else(|| views_read().contains_span(at, end))
}

#[cfg(test)]
mod tests;
