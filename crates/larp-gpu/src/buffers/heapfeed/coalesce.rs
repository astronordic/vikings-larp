//! Small writes joined into larger copies.

use super::*;

/// The legacy threshold and the largest snapshot supported by window replay.
pub(super) const SMALL_MAX: usize = 4096;
pub(super) const MID_MAX: usize = 16 << 10;
const _: () = assert!(MID_MAX <= u16::MAX as usize && SMALL_MAX <= MID_MAX);

/// The largest announcement taken by the small-write coalescer: [`MID_MAX`],
/// or [`SMALL_MAX`] with `LARP_HEAPFEED_COALESCE=0`;
/// `LARP_HEAPFEED_SMALL_MAX=<bytes>` sets it within those two.
pub(super) fn small_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        if !crate::optimization("LARP_HEAPFEED_COALESCE") {
            return SMALL_MAX;
        }
        small_max_from(std::env::var("LARP_HEAPFEED_SMALL_MAX").ok().as_deref())
    })
}

/// [`small_max`] from `LARP_HEAPFEED_SMALL_MAX`'s value (switch on).
pub(super) fn small_max_from(var: Option<&str>) -> usize {
    var.and_then(|v| v.trim().parse::<usize>().ok()).map_or(MID_MAX, |v| v.clamp(SMALL_MAX, MID_MAX))
}

/// Copy-queue default maximum byte gap between two small fed-heap writes that may be
/// bridged (from CPU title memory, only when outside `cards_own`) into a single
/// sequential staging write and `CopyBufferRegion`.
/// City-spin `LARP_CARD_TIMES` showed ~2,000–3,100 fed-heap copies/frame with
/// ~593 B average gap (`> 512 B`), stalling the graphics queue 0.73 ms behind
/// the copy queue; 2048 B + 1 MiB budget cuts copy-queue waits nearly in half.
pub(super) const COALESCE_GAP: u64 = 2048;
/// Maximum cached-RAM scratch buffered before forcing a flush to upload staging.
pub(super) const SCRATCH_CAP: usize = 4 << 20;
/// Maximum cached-RAM scratch buffered per shard between submissions before
/// falling back to the unlocked direct staging path for that piece.
pub(super) const SHARD_SCRATCH_CAP: usize = 1 << 20;
/// Maximum length of a single coalesced upload span (caps both `block_buf` and
/// per-block upload staging allocation even under sparse 1-byte writes).
pub(super) const MAX_SPAN_BYTES: u64 = 256 << 10;
pub(super) const CHUNK_BUDGET: usize = MAX_SPAN_BYTES as usize;
/// Maximum total gap bytes bridged across one flush batch.
pub(super) const MAX_BRIDGED_GAP_BYTES: u64 = 1024 << 10;

// Ported from VODKA v0.7.7 d9ea23e ("zero-gap heapfeed, single drain"),
// GPL-3.0-or-later. Copyright (C) skuzadev and VODKA contributors.
pub(super) static HEAP_SCATTER_FAILED: AtomicBool = AtomicBool::new(false);

/// Records that the graphics-queue `HeapScatter` could not be made (or was
/// lost), so [`heap_scatter_enabled`] answers `false` from then on and the
/// feed goes back to bridging gaps for the copy queue. For `crate::host`'s
/// scatter setup (VODKA calls it where `HeapScatter::init` fails).
#[cfg(test)]
pub(crate) fn note_heap_scatter_failed() {
    HEAP_SCATTER_FAILED.store(true, Ordering::Release);
}

/// Parses `LARP_HEAP_SCATTER` the way `crate::host` (`heap_scatter_on`)
/// does. Tequila keeps graphics scatter opt-in (`1`/`on`/`true`/`yes`), so
/// the switch stays one switch: graphics scatter, drain scheduling and the
/// coalescing gap default all follow it.
pub(super) fn heap_scatter_switch(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// One switch for graphics scatter, drain scheduling and the gap default
/// (VODKA `heapfeed::heap_scatter_enabled`): on when `LARP_HEAP_SCATTER`
/// asks for it and the scatter shader has not failed.
pub(crate) fn heap_scatter_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| heap_scatter_switch(std::env::var("LARP_HEAP_SCATTER").ok().as_deref()));
    on && !HEAP_SCATTER_FAILED.load(Ordering::Acquire)
}

/// The gap default: graphics scatter entries are cheap, so with scatter on
/// the feed bridges nothing (zero-gap: touching and overlapping writes still
/// merge, but no unwritten title bytes are read or staged). The copy queue
/// keeps [`COALESCE_GAP`], where fewer `CopyBufferRegion`s win.
pub(super) fn default_gap(explicit: Option<u64>, scatter: bool) -> u64 {
    explicit.unwrap_or(if scatter { 0 } else { COALESCE_GAP })
}

pub(super) fn coalesce_gap() -> u64 {
    static EXPLICIT: OnceLock<Option<u64>> = OnceLock::new();
    let explicit = *EXPLICIT.get_or_init(|| {
        std::env::var("LARP_HEAP_GAP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    default_gap(explicit, heap_scatter_enabled())
}

pub(super) fn parallel_direct() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_HEAP_DIRECT_STRIPES")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")))
}

pub(super) fn parse_heap_recover(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        ["1", "on", "true", "yes"]
            .iter()
            .any(|on| v.trim().eq_ignore_ascii_case(on))
    })
}

/// `LARP_HEAP_RECOVER`: opt-in (`1|on|true|yes`, default off). Gates idle
/// direct-write recovery (`Feed::recover_direct`) and the paired steady-state
/// capture/coalesce/flush changes from `6b00d8e`.
pub(super) fn page_recovery() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_heap_recover(std::env::var("LARP_HEAP_RECOVER").ok().as_deref()))
}

/// Host::heap_send gates its nonblocking fence callback here. The original
/// page-based recovery mode remains opt-in. Ordinary line recovery only
/// probes when the relay trails a cut, and honors an explicit opt-out.
pub(crate) fn heap_recover_enabled() -> bool {
    static AUTO: OnceLock<bool> = OnceLock::new();
    page_recovery() || (direct::in_use() && direct::cut_now() > direct::finished()
        && *AUTO.get_or_init(|| std::env::var_os("LARP_HEAP_RECOVER").is_none()))
}

pub(super) fn fast_feed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LARP_HEAP_FAST_DRAIN")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")))
}

pub(super) fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_HEAP_COALESCE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// Common interface for snapshotted small writes (`SmallWrite` in the single-lock
/// feed and `ShardedSmallWrite` in the 8-shard path) so both share the exact
/// same coalescing and block-assembly logic.
pub(super) trait SmallEntry: Copy {
    fn at(&self) -> u64;
    fn len(&self) -> u32;
    fn order_key(&self) -> u64;
}

/// A snapshotted small fed-heap write buffered in `Feed::scratch`.
/// Every entry has `len > 0`, so `scratch_off` is strictly monotonically
/// increasing in chronological capture order across partial flush retries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SmallWrite {
    pub(super) at: u64,
    pub(super) scratch_off: u32,
    pub(super) len: u32,
}

impl SmallEntry for SmallWrite {
    #[inline]
    fn at(&self) -> u64 {
        self.at
    }
    #[inline]
    fn len(&self) -> u32 {
        self.len
    }
    #[inline]
    fn order_key(&self) -> u64 {
        u64::from(self.scratch_off)
    }
}

/// A snapshotted small fed-heap write buffered in a shard's cached-RAM scratch
/// buffer, tagged with its global [`SEQ`] number and owning shard index so
/// cross-shard coalescing preserves exact chronological last-writer-wins order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ShardedSmallWrite {
    pub(super) at: u64,
    pub(super) seq: u64,
    pub(super) scratch_off: u32,
    pub(super) len: u16,
    pub(super) shard: u8,
}

/// Coalesce consecutive snapshots in the same scratch buffer before the
/// submitter has to copy, sort and replay their metadata. A gap in SEQ
/// can be a replacement from another shard, even at adjacent addresses.
#[inline]
pub(super) fn push_snapshot(writes: &mut Vec<ShardedSmallWrite>, w: ShardedSmallWrite, limit: usize) {
    if !merge_if_next(writes, w.seq, |p| &mut p.seq, |p| {
        let len = usize::from(p.len) + usize::from(w.len);
        if p.at + u64::from(p.len) != w.at || len > limit || p.shard != w.shard
            || p.scratch_off + u32::from(p.len) != w.scratch_off
        {
            return false;
        }
        debug_assert!(len <= MID_MAX);
        p.len = len as u16;
        true
    }) {
        writes.push(w);
    }
}

impl SmallEntry for ShardedSmallWrite {
    #[inline]
    fn at(&self) -> u64 {
        self.at
    }
    #[inline]
    fn len(&self) -> u32 {
        u32::from(self.len)
    }
    #[inline]
    fn order_key(&self) -> u64 {
        self.seq
    }
}

/// A coalesced `[start, end)` upload span referencing a contiguous slice
/// `writes[first..first + count]` inside the sorted `writes` buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CoalescedBlock {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) first: usize,
    pub(super) count: usize,
    pub(super) has_overlap: bool,
    pub(super) bridged: bool,
}

/// Returns whether `[from, to)` intersects any sorted, disjoint range in `skip`.
pub(super) fn intersects_sorted(from: usize, to: usize, skip: &[(usize, usize)]) -> bool {
    let idx = skip.partition_point(|&(_, end)| end <= from);
    idx < skip.len() && skip[idx].0 < to
}

/// Groups `writes` in-place into strictly disjoint coalesced `[start, end)`
/// blocks appended to `out`.
///
/// Strictly overlapping writes (`w.at < last.end`) always merge into the active
/// block so adjacent emitted blocks never overlap (preserving chronological
/// last-writer-wins across `copy_runs`). Touching writes merge while the span
/// stays within `max_span`. Gaps up to `max_gap` merge when `max_gap > 0`, the
/// title-memory gap `[heap_start + last.end, heap_start + w.at)` does not
/// intersect `cards_own`, the resulting span stays within `max_span`, and
/// cumulative bridged gap bytes stay within `max_total_gap` (reserving 25% of
/// `max_total_gap` for narrow `<= 64` B gaps so high-address pools are not
/// starved under large `max_gap`).
pub(super) fn coalesce_spans_into<W: SmallEntry>(
    writes: &mut [W],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
) {
    plan_spans(writes, heap_start, cards_own, max_gap, max_span, max_total_gap, out, |_, _| true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_spans<W: SmallEntry>(
    writes: &mut [W],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
    bridge: impl Fn(usize, usize) -> bool,
) {
    writes.sort_unstable_by_key(|w| (w.at(), w.order_key()));
    plan_sorted(writes, heap_start, cards_own, max_gap, max_span, max_total_gap, out, bridge)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan_sorted<W: SmallEntry>(
    writes: &[W],
    heap_start: usize,
    cards_own: &[(usize, usize)],
    max_gap: u64,
    max_span: u64,
    max_total_gap: u64,
    out: &mut Vec<CoalescedBlock>,
    bridge: impl Fn(usize, usize) -> bool,
) {
    out.clear();
    // Gap starts only advance. Visit each protected span at most once,
    // including queued large copies added by build_skip_ranges.
    let mut protected = cards_own;
    let mut bridged_gap_total: u64 = 0;
    let large_gap_budget = (max_total_gap * 3) / 4;
    for (idx, &w) in writes.iter().enumerate() {
        let w_at = w.at();
        let w_end = w_at + u64::from(w.len());
        let merged = if let Some(last) = out.last_mut() {
            if w_at < last.end {
                if w_end > last.end {
                    last.end = w_end;
                }
                last.count += 1;
                last.has_overlap = true;
                true
            } else if w_at == last.end {
                if w_end - last.start <= max_span {
                    last.end = w_end;
                    last.count += 1;
                    true
                } else {
                    false
                }
            } else {
                let gap = w_at - last.end;
                let gap_cap = if gap <= 64 { max_total_gap } else { large_gap_budget };
                if max_gap > 0
                    && gap <= max_gap
                    && w_end - last.start <= max_span
                    && bridged_gap_total.saturating_add(gap) <= gap_cap
                {
                    let gap_from = heap_start.saturating_add(last.end as usize);
                    let gap_to = heap_start.saturating_add(w_at as usize);
                    while let Some(&(_, end)) = protected.first() && end <= gap_from {
                        protected = &protected[1..];
                    }
                    if protected.first().is_none_or(|&(start, _)| start >= gap_to)
                        && bridge(last.end as usize, w_at as usize)
                    {
                        bridged_gap_total += gap;
                        last.bridged = true;
                        last.end = w_end;
                        last.count += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        } else {
            false
        };
        if !merged {
            out.push(CoalescedBlock { start: w_at, end: w_end, first: idx, count: 1, has_overlap: false, bridged: false });
        }
    }
    // Split any oversized overlap chain into strictly disjoint `<= max_span`
    // windows so `block_buf` and upload staging stay bounded while preserving
    // chronological last-writer-wins semantics across the shared `group`.
    let cap = max_span.max(1);
    if out.iter().any(|b| b.end - b.start > cap) {
        let mut split = Vec::with_capacity(out.len());
        for b in out.drain(..) {
            if b.end - b.start <= cap {
                split.push(b);
            } else {
                let mut cur = b.start;
                while cur < b.end {
                    let next = cur.saturating_add(cap).min(b.end);
                    split.push(CoalescedBlock {
                        start: cur,
                        end: next,
                        first: b.first,
                        count: b.count,
                        has_overlap: b.has_overlap,
                        bridged: b.bridged,
                    });
                    cur = next;
                }
            }
        }
        *out = split;
    }
}

/// Assembles the exact bytes for coalesced block `[span_start, span_end)` into
/// `out`: scans `group` to fill uncovered gaps via `read_gap(heap_offset, dst)`
/// (only called for gaps verified outside `cards_own`, where title memory is
/// CPU-owned). Replay in chronological `order_key` order, clipping the
/// snapshotted writes to `[span_start, span_end)` so later
/// overlapping writes win byte-for-byte.
pub(super) fn assemble_block_with<'a, W: SmallEntry>(
    span_start: u64,
    span_end: u64,
    group: &mut [W],
    out: &mut [u8],
    bytes_of: impl Fn(&W) -> &'a [u8],
    mut read_gap: impl FnMut(u64, &mut [u8]),
) {
    debug_assert_eq!(out.len(), (span_end - span_start) as usize);
    // A pair covering this exact window needs neither a gap scan nor a sort.
    // Clipped pairs still go through the window replay below.
    if let [a, b] = group
        && a.at() == span_start
        && b.at() <= a.at() + u64::from(a.len())
        && (a.at() + u64::from(a.len())).max(b.at() + u64::from(b.len())) == span_end
    {
        let (older, newer) = if a.order_key() < b.order_key() { (a, b) } else { (b, a) };
        for w in [older, newer] {
            let dst = (w.at() - span_start) as usize;
            out[dst..dst + w.len() as usize].copy_from_slice(bytes_of(w));
        }
        return;
    }
    // A buffered direct fallback can span a whole window. Even when
    // replaying a clipped tail it must participate in last-writer order.
    debug_assert!(group.is_sorted_by_key(|w| w.at()));
    debug_assert!(group.iter().all(|w| u64::from(w.len()) <= MAX_SPAN_BYTES));
    let floor = span_start.saturating_sub(MAX_SPAN_BYTES);
    let first = if group.first().is_some_and(|w| w.at() < floor) {
        group.partition_point(|w| w.at() < floor)
    } else {
        0
    };
    let last = if group.last().is_some_and(|w| w.at() >= span_end) {
        group.partition_point(|w| w.at() < span_end)
    } else {
        group.len()
    };
    let more = last < group.len();
    let group = &mut group[first..last];
    // When address order is also capture order, fill gaps as we copy.
    // Otherwise discover gaps before replay changes the address order.
    let ordered = group.is_sorted_by_key(|w| w.order_key());
    let mut cursor = span_start;
    if !ordered {
        for w in group.iter() {
            let at = w.at();
            if at > cursor {
                read_gap(cursor, &mut out[(cursor - span_start) as usize..(at - span_start) as usize]);
            }
            cursor = cursor.max(at + u64::from(w.len()));
        }
        group.sort_unstable_by_key(|w| w.order_key());
    }
    for w in group.iter() {
        let a = w.at().max(span_start);
        let b = (w.at() + u64::from(w.len())).min(span_end);
        if a >= b {
            continue;
        }
        let dst = (a - span_start) as usize;
        if ordered {
            if a > cursor {
                read_gap(cursor, &mut out[(cursor - span_start) as usize..dst]);
            }
            cursor = cursor.max(b);
        }
        let trim = (a - w.at()) as usize;
        let len = (b - a) as usize;
        out[dst..dst + len].copy_from_slice(&bytes_of(w)[trim..trim + len]);
    }
    if cursor < span_end {
        read_gap(cursor, &mut out[(cursor - span_start) as usize..]);
    }
    // Restore address order for the next window even when the only
    // remaining bytes come from a write that straddles this boundary.
    if !ordered && (more || cursor > span_end) {
        group.sort_unstable_by_key(|w| w.at());
    }
}

pub(super) fn assemble_block(
    span_start: u64,
    span_end: u64,
    group: &mut [SmallWrite],
    scratch: &[u8],
    out: &mut Vec<u8>,
    read_gap: impl FnMut(u64, &mut [u8]),
) {
    out.resize((span_end - span_start) as usize, 0);
    assemble_block_with(
        span_start,
        span_end,
        group,
        out,
        |w| &scratch[w.scratch_off as usize..w.scratch_off as usize + w.len as usize],
        read_gap,
    );
}

/// Compacts `scratch` in-place to retain only the bytes referenced by `pending`,
/// preserving chronological `scratch_off` ordering.
pub(super) fn compact_pending_writes(pending: &mut [SmallWrite], scratch: &mut Vec<u8>) {
    if pending.is_empty() {
        scratch.clear();
        return;
    }
    pending.sort_unstable_by_key(|w| w.scratch_off);
    let mut new_off = 0usize;
    for w in pending.iter_mut() {
        let old_off = w.scratch_off as usize;
        let len = w.len as usize;
        if old_off != new_off {
            scratch.copy_within(old_off..old_off + len, new_off);
        }
        w.scratch_off = new_off as u32;
        new_off += len;
    }
    scratch.truncate(new_off);
}

/// Returns whether a direct write `[rel_from, rel_to)` intersects any buffered
/// small write or lies within `pad` bytes of one (which could be bridged during
/// coalescing). `[min_at, max_end)` is the bounding envelope of `pending`.
pub(super) fn pending_conflicts(
    pending: &[SmallWrite],
    min_at: u64,
    max_end: u64,
    rel_from: u64,
    rel_to: u64,
    pad: u64,
) -> bool {
    let lo = rel_from.saturating_sub(pad);
    let hi = rel_to.saturating_add(pad);
    if lo >= max_end || hi <= min_at {
        return false;
    }
    pending.iter().any(|w| w.at < hi && w.at + u64::from(w.len) > lo)
}

/// A large write can join a buffered run without waiting for retirement.
/// Only pay for the extra RAM snapshot when a merge is possible. The
/// envelope and line tests reject sparse writes before the exact scan.
pub(super) fn joins_pending(
    pending: &[SmallWrite],
    held: &direct::Held,
    min_at: u64,
    max_end: u64,
    from: usize,
    to: usize,
) -> bool {
    !pending.is_empty() && from as u64 <= max_end && to as u64 >= min_at
        && held.holds(from.saturating_sub(1), to.saturating_add(1))
        && pending_conflicts(pending, min_at, max_end, from as u64, to as u64, 1)
}

/// Keeps the unflushed bytes, including the tail of a split overlap group.
pub(super) fn retain_unflushed_writes(writes: &mut Vec<SmallWrite>, first: usize, start: u64) {
    writes.drain(..first);
    writes.retain_mut(|write| {
        if write.at + u64::from(write.len) <= start {
            return false;
        }
        if write.at < start {
            let trim = (start - write.at) as u32;
            write.at = start;
            write.scratch_off += trim;
            write.len -= trim;
        }
        true
    });
}

/// What the feed holds, under one lock: an announcement takes its bytes and
/// queues its copy under it, so the copies are queued in the order the
/// bytes were taken, whatever threads announce.
///
/// The lock protects what the feed holds; the host's calls that make memory
/// (upload memory, `crate::staging`) are made with no lock held, since every
/// submission takes this lock ([`send`]). Where a range needs upload memory
/// not yet made, the announcement lets the lock go, has it made, takes the
/// lock again and goes on from that range ([`written`], [`fill`]).
pub(super) struct Feed {
    pub(super) heap: Option<Heap>,
    /// Announcements before the heap was published. The unlocked first
    /// fill must be discarded if even one was dropped during its read.
    pub(super) before_fill: u64,
    /// `LARP_HEAP_DIRECT`: where the CPU maps the card buffer, when
    /// announcements are written in place ([`direct`]); 0 otherwise.
    pub(super) direct: usize,
    pub(super) known: known::Known,
    /// Equal fallbacks still reserve their lines through the next cut.
    pub(super) unchanged: Vec<(u64, u64)>,
    /// Last drain with a staged GPU destination in each recovery page.
    /// The first drain may still be in a prelude at the second drain.
    pub(super) staged: Vec<u64>,
    pub(super) queued: Vec<Queued>,
    pub(super) pending_small: Vec<SmallWrite>,
    /// Scratch through the last open-cut capture. Later entries rejected
    /// by ordinary marks can retry against just those marks at drain.
    pub(super) protected_prefix: usize,
    pub(super) pending_min_at: u64,
    pub(super) pending_max_end: u64,
    /// `LARP_HEAP_DIRECT`: the stripes of `pending_small` ([`direct::Held`]).
    pub(super) pending_stripes: direct::Held,
    /// Lines replayed in capture order during this drain only.
    pub(super) replayed: direct::Held,
    pub(super) coalesced_blocks: Vec<CoalescedBlock>,
    pub(super) scratch: Vec<u8>,
    pub(super) block_buf: Vec<u8>,
    pub(super) staging: Staging,
    /// The ranges the card alone writes, `[from, to)`, sorted and apart
    /// ([`cards_own`]).
    pub(super) cards_own: Vec<(usize, usize)>,
    /// The heap's named parts ([`regions`]), for the check's report.
    #[cfg(feature = "diagnostics")]
    pub(super) regions: Vec<Region>,
    /// With the check ([`check_on`]): the heap's bytes as the feed queued
    /// them, from the heap's start.
    #[cfg(feature = "diagnostics")]
    pub(super) model: Option<Vec<u8>>,
    /// With the check: the differing ranges of lists' reads being followed
    /// to the announcements that cover them.
    #[cfg(feature = "diagnostics")]
    pub(super) follow: Follow,
}
