// Adapted from larp-more-better v0.7.0 (commit 862f596, `crates/larp-gpu/src/shadow/radix.rs`),
// GPL-3.0-or-later.
//! Lock-free 2-level 64 KiB direct radix page table for [`super::BUFFERS`].
//!
//! Geometry:
//! - `GRANULE_LOG2 = 16` (`64 KiB` granule = `65,536` bytes)
//! - `LEAF_LOG2 = 16` (`65,536` `AtomicU64` slots per `4 GiB` leaf = `512 KiB`/leaf)
//! - `TOP_LEN = 256` (`256 * 4 GiB = 1 TiB = 1 << 40` byte direct aperture)
//!
//! Each `AtomicU64` leaf cell encodes one of:
//! - `EMPTY_CELL` (`0`): no registered entry overlaps this 64 KiB granule.
//! - `TAG_DIRECT` (`0b01` in bits `62..64`): exactly one registered entry overlaps
//!   this granule (`slot_id` in `0..24`, monotonic `slot_gen` in `24..60`,
//!   `fed_kept` at bit `60`, `materialized` at bit `61`).
//! - `TAG_SPLIT` (`0b10` in bits `62..64`): 2+ registered entries overlap this
//!   granule (`split_id` in `0..24`, monotonic `split_gen` in `24..62`), pointing
//!   to an inline 4-entry `SmallRuns` (spilled `Box<[SplitRun]>` above 4) sorted
//!   in exact reverse `(start, resource)` precedence order.
//!
//! Invalidation and snapshot consistency use a single monotonic even/odd
//! `epoch: AtomicU64` (even = quiescent, odd = writer active under `BUFFERS.write()`),
//! never a 256-slot leaf-count scan.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock, Weak};

/// Log2 of the 64 KiB radix granule size.
pub(super) const GRANULE_LOG2: u32 = 16;
/// 64 KiB radix granule size in bytes.
#[cfg(test)]
pub(super) const GRANULE_SIZE: u64 = 1 << GRANULE_LOG2;
/// Log2 of entries per 4 GiB leaf (65,536 granules).
pub(super) const LEAF_LOG2: u32 = 16;
/// Number of 64 KiB granules in one 4 GiB leaf.
pub(super) const LEAF_LEN: usize = 1 << LEAF_LOG2;
/// Number of 4 GiB top-level entries covering the 1 TiB (40-bit) direct aperture.
pub(super) const TOP_LEN: usize = 256;
/// Exclusive upper bound of the 2-level direct radix aperture (`1 TiB`).
pub(super) const APERTURE_END: u64 = (TOP_LEN as u64) << (GRANULE_LOG2 + LEAF_LOG2);

/// Cap single-entry radix fan-out at `16 GiB` (`262,144` granules) so synthetic
/// huge spans (e.g. `u64::MAX`) fall back cleanly via `overflow_entries` instead
/// of allocating 128 MiB of leaves.
const MAX_RADIX_SPAN_GRANULES: u64 = 1 << 18;

const EMPTY_CELL: u64 = 0;
const TAG_SHIFT: u32 = 62;
const TAG_DIRECT: u64 = 1;
const TAG_SPLIT: u64 = 2;

const SLOT_ID_MASK: u64 = (1u64 << 24) - 1;
const MAX_SLOTS: u32 = 1 << 24;

const DIRECT_GEN_SHIFT: u32 = 24;
const DIRECT_GEN_MASK: u64 = (1u64 << 36) - 1;
const DIRECT_FED_KEPT_BIT: u64 = 1u64 << 60;
const DIRECT_MATERIALIZED_BIT: u64 = 1u64 << 61;

const SPLIT_GEN_SHIFT: u32 = 24;
const SPLIT_GEN_MASK: u64 = (1u64 << 38) - 1;

const SHARD_BITS: u32 = 6;
const NUM_SHARDS: usize = 1 << SHARD_BITS; // 64 cache-line-aligned shards

const TLS_SLOT_CAP: usize = 128;
const TLS_SPLIT_CAP: usize = 16;
const SPLIT_INLINE: usize = 4;

type Leaf = Box<[AtomicU64; LEAF_LEN]>;

#[inline]
fn pack_direct(slot_id: u32, generation: u64, materialized: bool, fed_kept: bool) -> u64 {
    debug_assert!(slot_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= DIRECT_GEN_MASK);
    (TAG_DIRECT << TAG_SHIFT)
        | if materialized { DIRECT_MATERIALIZED_BIT } else { 0 }
        | if fed_kept { DIRECT_FED_KEPT_BIT } else { 0 }
        | ((generation & DIRECT_GEN_MASK) << DIRECT_GEN_SHIFT)
        | u64::from(slot_id)
}

#[inline]
fn pack_split(split_id: u32, generation: u64) -> u64 {
    debug_assert!(split_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= SPLIT_GEN_MASK);
    (TAG_SPLIT << TAG_SHIFT) | ((generation & SPLIT_GEN_MASK) << SPLIT_GEN_SHIFT) | u64::from(split_id)
}

#[inline]
fn alloc_leaf() -> Leaf {
    let mut vec = Vec::with_capacity(LEAF_LEN);
    vec.resize_with(LEAF_LEN, || AtomicU64::new(EMPTY_CELL));
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

#[inline]
fn alloc_boxed_array<T, const N: usize>(mut init: impl FnMut() -> T) -> Box<[T; N]> {
    let mut vec = Vec::with_capacity(N);
    vec.resize_with(N, &mut init);
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

/// One registered buffer span overlapping a split 64 KiB granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitRun {
    start: u64,
    end: u64,
    resource: usize,
    slot_word: u64,
}

impl SplitRun {
    const EMPTY: Self = Self { start: 0, end: 0, resource: 0, slot_word: 0 };

    #[inline]
    fn slot_id(self) -> u32 {
        (self.slot_word & SLOT_ID_MASK) as u32
    }

    #[inline]
    fn sort_key(self) -> (u64, usize) {
        (self.start, self.resource)
    }
}

/// `SmallVec`-style inline 4-run storage for split 64 KiB granules (zero heap
/// spill for `<= 4` overlapping buffers; spills to `Box<[SplitRun]>` above 4).
/// Always sorted strictly descending by `(start, resource)` to match
/// `BTreeMap::range(..=(address, usize::MAX)).rev()`.
#[derive(Clone, Debug)]
enum SmallRuns {
    Inline { len: u8, buf: [SplitRun; SPLIT_INLINE] },
    Spilled(Box<[SplitRun]>),
}

enum RemoveRunOutcome {
    Empty,
    Single(SplitRun),
    Split(SmallRuns),
}

impl SmallRuns {
    #[inline]
    fn as_slice(&self) -> &[SplitRun] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Spilled(slice) => slice,
        }
    }

    fn from_pair_sorted(a: SplitRun, b: SplitRun) -> Self {
        let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
        if a.sort_key() >= b.sort_key() {
            buf[0] = a;
            buf[1] = b;
        } else {
            buf[0] = b;
            buf[1] = a;
        }
        Self::Inline { len: 2, buf }
    }

    fn with_inserted(&self, run: SplitRun) -> Self {
        let cur = self.as_slice();
        let pos = cur.partition_point(|r| r.sort_key() > run.sort_key());
        if cur.len() < SPLIT_INLINE {
            let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
            buf[..pos].copy_from_slice(&cur[..pos]);
            buf[pos] = run;
            buf[pos + 1..=cur.len()].copy_from_slice(&cur[pos..]);
            Self::Inline { len: (cur.len() + 1) as u8, buf }
        } else {
            let mut out = Vec::with_capacity(cur.len() + 1);
            out.extend_from_slice(&cur[..pos]);
            out.push(run);
            out.extend_from_slice(&cur[pos..]);
            Self::Spilled(out.into_boxed_slice())
        }
    }

    fn with_removed(&self, slot_id: u32) -> RemoveRunOutcome {
        let cur = self.as_slice();
        let Some(pos) = cur.iter().position(|r| r.slot_id() == slot_id) else {
            return match cur.len() {
                0 => RemoveRunOutcome::Empty,
                1 => RemoveRunOutcome::Single(cur[0]),
                _ => RemoveRunOutcome::Split(self.clone()),
            };
        };
        let new_len = cur.len() - 1;
        match new_len {
            0 => RemoveRunOutcome::Empty,
            1 => RemoveRunOutcome::Single(cur[1 - pos]),
            n if n <= SPLIT_INLINE => {
                let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
                buf[..pos].copy_from_slice(&cur[..pos]);
                buf[pos..n].copy_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Inline { len: n as u8, buf })
            }
            n => {
                let mut out = Vec::with_capacity(n);
                out.extend_from_slice(&cur[..pos]);
                out.extend_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Spilled(out.into_boxed_slice()))
            }
        }
    }

    fn with_updated_word(&self, slot_id: u32, new_word: u64) -> Self {
        match self {
            Self::Inline { len, buf } => {
                let mut next = *buf;
                for run in &mut next[..usize::from(*len)] {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Inline { len: *len, buf: next }
            }
            Self::Spilled(slice) => {
                let mut out: Vec<SplitRun> = slice.to_vec();
                for run in &mut out {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Spilled(out.into_boxed_slice())
            }
        }
    }
}

#[derive(Debug)]
struct SplitGranule {
    word: u64,
    runs: SmallRuns,
}

impl SplitGranule {
    #[inline]
    fn find_holder(&self, address: u64, end: u64) -> Option<SplitRun> {
        self.runs.as_slice().iter().copied().find(|r| r.start <= address && r.end >= end)
    }
}

struct SlotRecord<T> {
    word: u64,
    start: u64,
    end: u64,
    resource: usize,
    has_object: bool,
    shadow: Option<Arc<T>>,
}

impl<T> SlotRecord<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, resource: 0, has_object: false, shadow: None }
    }
}

#[repr(align(64))]
struct SlotShard<T> {
    entries: RwLock<Vec<SlotRecord<T>>>,
}

impl<T> SlotShard<T> {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct SplitShard {
    entries: RwLock<Vec<Option<Arc<SplitGranule>>>>,
}

impl SplitShard {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct RadixHeader {
    /// Single monotonic even/odd table epoch:
    /// - even = quiescent table state
    /// - odd  = `BUFFERS` write lock currently held
    epoch: AtomicU64,
    /// Number of entries overlapping `< APERTURE_END` that could not be indexed
    /// in radix leaves (e.g. single span `> 16 GiB` or `slot_id` exhaustion).
    /// Always `0` in normal gameplay.
    overflow_entries: AtomicU32,
}

impl RadixHeader {
    const fn new() -> Self {
        Self { epoch: AtomicU64::new(0), overflow_entries: AtomicU32::new(0) }
    }
}

/// Handle stored on each authoritative `BUFFERS` entry linking it to its
/// radix representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RadixHandle {
    /// Zero-length entry or `start >= APERTURE_END`: not placed in radix leaves.
    Unindexed,
    /// Giant span (`> MAX_RADIX_SPAN_GRANULES`) or slot exhaustion overlapping
    /// `< APERTURE_END`: increments `overflow_entries`.
    Overflow,
    /// Indexed across granules `g_lo..=g_hi` under `slot_id` with packed `word`.
    Indexed { slot_id: u32, word: u64, g_lo: u64, g_hi: u64 },
}

impl RadixHandle {
    #[inline]
    pub(super) fn has_shadow(&self) -> bool {
        matches!(self, Self::Indexed { .. })
    }
}

/// Writer-side slot/split allocators owned exclusively under `BUFFERS.write()`.
pub(super) struct RadixWriter {
    slot_free: Vec<u32>,
    next_slot: u32,
    split_free: Vec<u32>,
    next_split: u32,
    next_slot_gen: u64,
    next_split_gen: u64,
}

impl RadixWriter {
    pub(super) const fn new() -> Self {
        Self {
            slot_free: Vec::new(),
            next_slot: 0,
            split_free: Vec::new(),
            next_split: 0,
            next_slot_gen: 0,
            next_split_gen: 0,
        }
    }

    #[inline]
    fn alloc_slot_id(&mut self) -> Option<u32> {
        if let Some(id) = self.slot_free.pop() {
            return Some(id);
        }
        if self.next_slot >= MAX_SLOTS {
            return None;
        }
        let id = self.next_slot;
        self.next_slot += 1;
        Some(id)
    }

    #[inline]
    fn alloc_split_id(&mut self) -> Option<u32> {
        if let Some(id) = self.split_free.pop() {
            return Some(id);
        }
        if self.next_split >= MAX_SLOTS {
            return None;
        }
        let id = self.next_split;
        self.next_split += 1;
        Some(id)
    }

    #[inline]
    fn alloc_slot_gen(&mut self) -> u64 {
        self.next_slot_gen = (self.next_slot_gen % DIRECT_GEN_MASK) + 1;
        self.next_slot_gen
    }

    #[inline]
    fn alloc_split_gen(&mut self) -> u64 {
        self.next_split_gen = (self.next_split_gen % SPLIT_GEN_MASK) + 1;
        self.next_split_gen
    }

    /// Inserts a newly registered entry into `radix` while `BUFFERS.write()` is held.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert<T>(
        &mut self,
        radix: &BufferRadix<T>,
        start: u64,
        end: u64,
        resource: usize,
        has_object: bool,
        shadow: Option<Arc<T>>,
        fed_kept: bool,
    ) -> RadixHandle {
        if end <= start || start >= APERTURE_END {
            return RadixHandle::Unindexed;
        }
        let radix_end = end.min(APERTURE_END);
        let g_lo = start >> GRANULE_LOG2;
        let g_hi = (radix_end - 1) >> GRANULE_LOG2;
        if g_hi - g_lo + 1 > MAX_RADIX_SPAN_GRANULES {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        }
        let Some(slot_id) = self.alloc_slot_id() else {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        };
        let slot_gen = self.alloc_slot_gen();
        let word = pack_direct(slot_id, slot_gen, shadow.is_some(), fed_kept);

        // Publish SlotRecord BEFORE storing `word` into any leaf cell.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            if guard.len() <= local_ix {
                guard.resize_with(local_ix + 1, SlotRecord::empty);
            }
            guard[local_ix] = SlotRecord { word, start, end, resource, has_object, shadow };
        }

        let new_run = SplitRun { start, end, resource, slot_word: word };
        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get_or_init(alloc_leaf);

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                if cur == EMPTY_CELL {
                    cell.store(word, Ordering::Release);
                    continue;
                }
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let other_slot = (cur & SLOT_ID_MASK) as u32;
                        let other_run = {
                            let s_ix = (other_slot as usize) & (NUM_SHARDS - 1);
                            let l_ix = (other_slot as usize) >> SHARD_BITS;
                            let guard = radix.slot_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            let rec = &guard[l_ix];
                            debug_assert_eq!(rec.word, cur);
                            SplitRun { start: rec.start, end: rec.end, resource: rec.resource, slot_word: cur }
                        };
                        let split_id = self.alloc_split_id().expect("MAX_GRANULES == MAX_SLOTS");
                        let split_gen = self.alloc_split_gen();
                        let split_word = pack_split(split_id, split_gen);
                        let runs = SmallRuns::from_pair_sorted(new_run, other_run);
                        let granule = Arc::new(SplitGranule { word: split_word, runs });
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            if guard.len() <= l_ix {
                                guard.resize_with(l_ix + 1, || None);
                            }
                            guard[l_ix] = Some(granule);
                        }
                        cell.store(split_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, split_gen);
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_inserted(new_run);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("invalid radix cell tag"),
                }
            }
            g = chunk_hi + 1;
        }

        RadixHandle::Indexed { slot_id, word, g_lo, g_hi }
    }

    /// Removes an entry from `radix` while `BUFFERS.write()` is held.
    /// Returns any `Arc<T>` held in the slot so the caller can drop it outside locks.
    pub(super) fn remove<T>(&mut self, radix: &BufferRadix<T>, handle: RadixHandle) -> Option<Arc<T>> {
        match handle {
            RadixHandle::Unindexed => None,
            RadixHandle::Overflow => {
                radix.header.overflow_entries.fetch_sub(1, Ordering::Release);
                None
            }
            RadixHandle::Indexed { slot_id, g_lo, g_hi, .. } => {
                let mut g = g_lo;
                while g <= g_hi {
                    let top_ix = (g >> LEAF_LOG2) as usize;
                    let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
                    let chunk_hi = g_hi.min(leaf_end_g);
                    let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

                    for cur_g in g..=chunk_hi {
                        let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                        let cur = cell.load(Ordering::Relaxed);
                        match cur >> TAG_SHIFT {
                            TAG_DIRECT => {
                                debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                                cell.store(EMPTY_CELL, Ordering::Release);
                            }
                            TAG_SPLIT => {
                                let split_id = (cur & SLOT_ID_MASK) as u32;
                                let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                                let l_ix = (split_id as usize) >> SHARD_BITS;
                                let outcome = {
                                    let guard =
                                        radix.split_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                    let old = guard[l_ix].as_ref().expect("active split granule");
                                    old.runs.with_removed(slot_id)
                                };
                                match outcome {
                                    RemoveRunOutcome::Empty => {
                                        // Update leaf FIRST before clearing split slot.
                                        cell.store(EMPTY_CELL, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Single(only) => {
                                        // Update leaf to DIRECT FIRST before clearing split slot.
                                        cell.store(only.slot_word, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Split(runs) => {
                                        let new_split_gen = self.alloc_split_gen();
                                        let new_split_word = pack_split(split_id, new_split_gen);
                                        {
                                            let mut guard = radix.split_shards[s_ix]
                                                .entries
                                                .write()
                                                .unwrap_or_else(|e| e.into_inner());
                                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                                        }
                                        cell.store(new_split_word, Ordering::Release);
                                    }
                                }
                            }
                            _ => unreachable!("indexed granule cannot be empty"),
                        }
                    }
                    g = chunk_hi + 1;
                }

                // Clear SlotRecord AFTER all leaves stop referencing `slot_id`.
                let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (slot_id as usize) >> SHARD_BITS;
                let old_shadow = {
                    let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                    std::mem::replace(&mut guard[local_ix], SlotRecord::empty()).shadow
                };
                self.slot_free.push(slot_id);
                old_shadow
            }
        }
    }

    /// Publishes a newly materialized or replaced `Arc<T>` into `radix` while
    /// `BUFFERS.write()` is held. Returns any previous `Arc<T>` to drop outside locks.
    pub(super) fn set_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
        copy: Arc<T>,
        fed_kept: bool,
    ) -> Option<Arc<T>> {
        let RadixHandle::Indexed { slot_id, word, g_lo, g_hi } = *handle else {
            return None;
        };
        let slot_gen = self.alloc_slot_gen();
        let new_word = pack_direct(slot_id, slot_gen, true, fed_kept);

        // Publish updated SlotRecord FIRST.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let old_shadow = {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            let rec = &mut guard[local_ix];
            debug_assert_eq!(rec.word, word);
            rec.word = new_word;
            rec.shadow.replace(copy)
        };

        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                        cell.store(new_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                        let l_ix = (split_id as usize) >> SHARD_BITS;
                        let new_split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, new_split_gen);
                        {
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_updated_word(slot_id, new_word);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("indexed granule cannot be empty"),
                }
            }
            g = chunk_hi + 1;
        }

        *handle = RadixHandle::Indexed { slot_id, word: new_word, g_lo, g_hi };
        old_shadow
    }

    /// Clears the materialized `Arc<T>` from `radix` (leaving the buffer entry
    /// registered so the next lookup remakes it) while `BUFFERS.write()` is held.
    /// Returns the previous `Arc<T>` to drop strictly outside locks.
    pub(super) fn clear_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
    ) -> Option<Arc<T>> {
        let RadixHandle::Indexed { slot_id, word, g_lo, g_hi } = *handle else {
            return None;
        };
        let slot_gen = self.alloc_slot_gen();
        let new_word = pack_direct(slot_id, slot_gen, false, false);

        // Publish cleared SlotRecord FIRST so readers see `materialized = false`.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let old_shadow = {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            let rec = &mut guard[local_ix];
            debug_assert_eq!(rec.word, word);
            rec.word = new_word;
            rec.shadow.take()
        };

        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                        cell.store(new_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                        let l_ix = (split_id as usize) >> SHARD_BITS;
                        let new_split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, new_split_gen);
                        {
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_updated_word(slot_id, new_word);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("indexed granule cannot be empty"),
                }
            }
            g = chunk_hi + 1;
        }

        *handle = RadixHandle::Indexed { slot_id, word: new_word, g_lo, g_hi };
        old_shadow
    }
}

struct TlsSlotEntry<T> {
    word: u64,
    start: u64,
    end: u64,
    has_object: bool,
    weak: Weak<T>,
}

impl<T> TlsSlotEntry<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, has_object: false, weak: Weak::new() }
    }
}

struct TlsSplitEntry {
    word: u64,
    granule: Option<Arc<SplitGranule>>,
}

impl TlsSplitEntry {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, granule: None }
    }
}

/// Per-thread direct-mapped `Weak<T>` slot & split cache for lock-free radix reads.
/// Stores `Weak<T>` (never strong `Arc<T>`) so an idle thread can never pin a
/// retired buffer's VRAM or inflate `Arc::strong_count`.
pub(super) struct TlsCache<T> {
    epoch: u64,
    slot_mask: [u64; 2],
    slots: Option<Box<[TlsSlotEntry<T>; TLS_SLOT_CAP]>>,
    split_mask: u16,
    splits: Option<Box<[TlsSplitEntry; TLS_SPLIT_CAP]>>,
}

impl<T> TlsCache<T> {
    pub(super) const fn new() -> Self {
        Self { epoch: 0, slot_mask: [0; 2], slots: None, split_mask: 0, splits: None }
    }

    #[cold]
    #[inline(never)]
    fn sweep_dead(&mut self, epoch: u64) {
        if let Some(slots) = self.slots.as_mut() {
            for word_ix in 0..2 {
                let mut mask = self.slot_mask[word_ix];
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = word_ix * 64 + bit;
                    if slots[idx].weak.strong_count() == 0 {
                        slots[idx] = TlsSlotEntry::empty();
                        self.slot_mask[word_ix] &= !(1u64 << bit);
                    }
                }
            }
        }
        if let Some(splits) = self.splits.as_mut() {
            let mut mask = self.split_mask;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                splits[bit] = TlsSplitEntry::empty();
            }
            self.split_mask = 0;
        }
        if epoch & 1 == 0 {
            self.epoch = epoch;
        }
    }

    #[inline]
    fn probe_slot(&self, slot_id: u32, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        if address < entry.start || end > entry.end {
            return Some(FastLookup::Miss);
        }
        let copy = entry.weak.upgrade()?;
        Some(FastLookup::Hit { copy, has_object: entry.has_object })
    }

    #[inline]
    fn probe_slot_bounds(&self, slot_id: u32, word: u64, base: u64, end: u64) -> Option<bool> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.start <= base && end <= entry.end)
    }

    #[inline]
    fn insert_slot(&mut self, slot_id: u32, word: u64, start: u64, end: u64, has_object: bool, weak: Weak<T>) {
        let slots = self.slots.get_or_insert_with(|| alloc_boxed_array(TlsSlotEntry::empty));
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        slots[idx] = TlsSlotEntry { word, start, end, has_object, weak };
        self.slot_mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn probe_split_holder(&self, split_id: u32, word: u64, address: u64, end: u64) -> Option<Option<SplitRun>> {
        let splits = self.splits.as_ref()?;
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        let entry = &splits[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.granule.as_ref()?.find_holder(address, end))
    }

    #[inline]
    fn insert_split(&mut self, split_id: u32, word: u64, granule: Arc<SplitGranule>) {
        let splits = self.splits.get_or_insert_with(|| alloc_boxed_array(TlsSplitEntry::empty));
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        splits[idx] = TlsSplitEntry { word, granule: Some(granule) };
        self.split_mask |= 1u16 << idx;
    }
}

/// Outcome of a lock-free radix lookup for `[address, end)`.
pub(super) enum FastLookup<T> {
    /// Materialized, non-`fed_kept` holder found lock-free.
    Hit { copy: Arc<T>, has_object: bool },
    /// Guaranteed miss: no registered entry holds `[address, end)`.
    Miss,
    /// Fall back to the authoritative `BUFFERS` read/write lock path
    /// (unmaterialized entry, `fed_kept` TLS-span install, `>= 1 TiB`, overflow,
    /// or concurrent mutation).
    SlowPath,
}

/// Outcome of a lock-free `view_extent` membership probe.
pub(super) enum FastViewExtent {
    /// A registered buffer holds `[base, end)` -> return `width`.
    Held,
    /// Granule `base >> 16` is completely empty -> no non-empty buffer starts at `base`.
    EmptyGranule,
    /// Fall back to `BUFFERS.read()`.
    SlowPath,
}

/// Authoritative holder resolved directly from [`BufferRadix`] while `BUFFERS`
/// (read or write lock) is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(super) struct LockedHolder {
    pub(super) key: (u64, usize),
    /// Sound lower bound for TLS `Kept` spans (`>= g_start`, `>= key.0`, and
    /// `>= end` of every higher-precedence run overlapping granule `g` that
    /// starts `<= address` and ends `< end`).
    pub(super) min_from: u64,
}

/// Lock-free 2-level 64 KiB direct radix page table (`TOP_LEN = 256` x `65,536`
/// `AtomicU64` leaves) paired with a single monotonic `epoch: AtomicU64`.
pub(super) struct BufferRadix<T> {
    header: RadixHeader,
    top: [OnceLock<Leaf>; TOP_LEN],
    slot_shards: [SlotShard<T>; NUM_SHARDS],
    split_shards: [SplitShard; NUM_SHARDS],
}

impl<T> BufferRadix<T> {
    pub(super) const fn new() -> Self {
        Self {
            header: RadixHeader::new(),
            top: [const { OnceLock::new() }; TOP_LEN],
            slot_shards: [const { SlotShard::new() }; NUM_SHARDS],
            split_shards: [const { SplitShard::new() }; NUM_SHARDS],
        }
    }

    /// Current monotonic epoch (`Acquire`). Even = quiescent, odd = writer active.
    #[inline]
    pub(super) fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    /// Marks the start of a `BUFFERS.write()` mutation (even -> odd).
    #[inline]
    pub(super) fn begin_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::AcqRel);
        debug_assert_eq!(prev & 1, 0, "radix begin_write while epoch already odd");
    }

    /// Marks the end of a `BUFFERS.write()` mutation (odd -> even), publishing
    /// all leaf/shard stores before `BUFFERS.write()` is released.
    #[inline]
    pub(super) fn end_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::Release);
        debug_assert_eq!(prev & 1, 1, "radix end_write while epoch already even");
    }

    /// Permanently forces lock-free readers onto the `BUFFERS` fallback path if a
    /// writer ever panics mid-mutation (leaving radix leaves partially updated).
    #[cold]
    pub(super) fn mark_poisoned(&self) {
        self.header.overflow_entries.fetch_add(1, Ordering::Release);
    }

    /// Resolves the innermost entry holding `[address, end)` directly from the
    /// radix table while `BUFFERS` (read or write lock) is held.
    ///
    /// Returns `Ok(Some(holder))` / `Ok(None)` when answered authoritatively by
    /// the radix (`address < APERTURE_END && overflow_entries == 0`), or `Err(())`
    /// when the caller must fall back to an unbounded `BTreeMap` reverse scan.
    #[cfg(test)]
    pub(super) fn holding_locked(&self, address: u64, end: u64) -> Result<Option<LockedHolder>, ()> {
        if address >= APERTURE_END || self.header.overflow_entries.load(Ordering::Relaxed) != 0 {
            return Err(());
        }
        let g = address >> GRANULE_LOG2;
        let g_start = g << GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return Ok(None);
        };
        let word = leaf[(g as usize) & (LEAF_LEN - 1)].load(Ordering::Relaxed);
        if word == EMPTY_CELL {
            return Ok(None);
        }
        match word >> TAG_SHIFT {
            TAG_DIRECT => {
                let slot_id = (word & SLOT_ID_MASK) as u32;
                let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (slot_id as usize) >> SHARD_BITS;
                let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                let rec = &guard[local_ix];
                debug_assert_eq!(rec.word, word);
                if rec.start <= address && end <= rec.end {
                    Ok(Some(LockedHolder { key: (rec.start, rec.resource), min_from: g_start.max(rec.start) }))
                } else {
                    Ok(None)
                }
            }
            TAG_SPLIT => {
                let split_id = (word & SLOT_ID_MASK) as u32;
                let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (split_id as usize) >> SHARD_BITS;
                let guard = self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                let granule = guard[local_ix].as_ref().expect("active split granule");
                debug_assert_eq!(granule.word, word);
                let mut passed = g_start;
                for &run in granule.runs.as_slice() {
                    if run.start > address {
                        continue;
                    }
                    if run.end >= end {
                        return Ok(Some(LockedHolder {
                            key: (run.start, run.resource),
                            min_from: passed.max(run.start),
                        }));
                    }
                    passed = passed.max(run.end);
                }
                Ok(None)
            }
            _ => unreachable!("invalid radix cell tag"),
        }
    }

    /// Lock-free lookup of `[address, end)` (`address < end`) using caller-supplied
    /// `epoch` (`self.epoch()`) and per-thread `tls` cache.
    #[inline]
    pub(super) fn lookup_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        address: u64,
        end: u64,
    ) -> FastLookup<T> {
        if (epoch & 1) != 0
            || address >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastLookup::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = address >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.header.epoch.load(Ordering::Acquire) == epoch {
                FastLookup::Miss
            } else {
                FastLookup::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastLookup::Miss)
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => self.resolve_direct(tls, word, address, end),
                    TAG_SPLIT => self.resolve_split(tls, word, address, end),
                    _ => Some(FastLookup::SlowPath),
                }
            };
            if let Some(outcome) = res {
                // Verify no writer mutated the table while we read `cell` and shards
                // so multi-step mutations (e.g. remove+insert) never expose transient misses.
                if self.header.epoch.load(Ordering::Acquire) == epoch {
                    return outcome;
                }
                return FastLookup::SlowPath;
            }
            if self.header.epoch.load(Ordering::Acquire) != epoch {
                return FastLookup::SlowPath;
            }
        }
        FastLookup::SlowPath
    }

    #[inline]
    fn resolve_direct(&self, tls: &mut TlsCache<T>, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        if (word & DIRECT_FED_KEPT_BIT) != 0 {
            return Some(FastLookup::SlowPath);
        }
        let materialized = (word & DIRECT_MATERIALIZED_BIT) != 0;
        let slot_id = (word & SLOT_ID_MASK) as u32;
        if materialized && let Some(hit) = tls.probe_slot(slot_id, word, address, end) {
            return Some(hit);
        }
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
        let rec = guard.get(local_ix)?;
        if rec.word != word {
            return None;
        }
        if address < rec.start || end > rec.end {
            return Some(FastLookup::Miss);
        }
        let Some(copy) = rec.shadow.as_ref().cloned() else {
            return Some(FastLookup::SlowPath);
        };
        let (start, rec_end, has_object) = (rec.start, rec.end, rec.has_object);
        drop(guard);
        if materialized {
            tls.insert_slot(slot_id, word, start, rec_end, has_object, Arc::downgrade(&copy));
        }
        Some(FastLookup::Hit { copy, has_object })
    }

    fn resolve_split(&self, tls: &mut TlsCache<T>, word: u64, address: u64, end: u64) -> Option<FastLookup<T>> {
        let split_id = (word & SLOT_ID_MASK) as u32;
        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, address, end) {
            found
        } else {
            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
            let local_ix = (split_id as usize) >> SHARD_BITS;
            let guard = self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
            let g = guard.get(local_ix)?.as_ref()?;
            if g.word != word {
                return None;
            }
            let found = g.find_holder(address, end);
            let cloned = Arc::clone(g);
            drop(guard);
            tls.insert_split(split_id, word, cloned);
            found
        };
        let Some(run) = holder else {
            return Some(FastLookup::Miss);
        };
        let slot_word = run.slot_word;
        if (slot_word & DIRECT_FED_KEPT_BIT) != 0 || (slot_word & DIRECT_MATERIALIZED_BIT) == 0 {
            return Some(FastLookup::SlowPath);
        }
        self.resolve_direct(tls, slot_word, address, end)
    }

    /// Lock-free check for [`super::view_extent`]: whether any registered entry
    /// holds `[base, end)`, or granule `base >> 16` is completely empty.
    #[inline]
    pub(super) fn check_held_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        base: u64,
        end: u64,
    ) -> FastViewExtent {
        if (epoch & 1) != 0
            || base >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastViewExtent::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = base >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.header.epoch.load(Ordering::Acquire) == epoch {
                FastViewExtent::EmptyGranule
            } else {
                FastViewExtent::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastViewExtent::EmptyGranule)
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let slot_id = (word & SLOT_ID_MASK) as u32;
                        if let Some(held) = tls.probe_slot_bounds(slot_id, word, base, end) {
                            Some(if held { FastViewExtent::Held } else { FastViewExtent::SlowPath })
                        } else {
                            let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (slot_id as usize) >> SHARD_BITS;
                            let guard =
                                self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            guard.get(local_ix).filter(|rec| rec.word == word).map(|rec| {
                                if rec.start <= base && end <= rec.end {
                                    FastViewExtent::Held
                                } else {
                                    FastViewExtent::SlowPath
                                }
                            })
                        }
                    }
                    TAG_SPLIT => {
                        let split_id = (word & SLOT_ID_MASK) as u32;
                        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, base, end) {
                            Some(found)
                        } else {
                            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (split_id as usize) >> SHARD_BITS;
                            let loaded = {
                                let guard =
                                    self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                guard
                                    .get(local_ix)
                                    .and_then(|opt| opt.as_ref())
                                    .filter(|g| g.word == word)
                                    .map(|g| (g.find_holder(base, end), Arc::clone(g)))
                            };
                            loaded.map(|(found, cloned)| {
                                tls.insert_split(split_id, word, cloned);
                                found
                            })
                        };
                        holder.map(|opt| {
                            if opt.is_some() {
                                FastViewExtent::Held
                            } else {
                                FastViewExtent::SlowPath
                            }
                        })
                    }
                    _ => Some(FastViewExtent::SlowPath),
                }
            };
            if let Some(outcome) = res {
                if self.header.epoch.load(Ordering::Acquire) == epoch {
                    return outcome;
                }
                return FastViewExtent::SlowPath;
            }
            if self.header.epoch.load(Ordering::Acquire) != epoch {
                return FastViewExtent::SlowPath;
            }
        }
        FastViewExtent::SlowPath
    }
}

#[cfg(test)]
mod tests;
