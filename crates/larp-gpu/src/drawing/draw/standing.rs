//! Tables that stand from draw to draw, and what they were built from.

use super::*;

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Counts {
    pub(super) moved: u64,
    pub(super) buffers: u64,
    pub(super) textures: u64,
    pub(super) objects: u64,
}

impl Counts {
    pub(super) fn dirty_mask(self, now: Self) -> u8 {
        (u8::from(self.buffers != now.buffers) << (Lasts::Buffers as u8))
            | (u8::from(self.textures != now.textures) << (Lasts::Textures as u8))
            | (u8::from(self.objects != now.objects) << (Lasts::Opening as u8))
    }
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
pub(super) struct Reads<'a> {
    pub(super) named: &'a [Option<ResourceType>],
    pub(super) bits: &'a [u64],
    pub(super) picks: &'a [u32],
    /// Slots that need a view instead of a byte address. None means every slot.
    pub(super) slot_bits: Option<&'a [u64]>,
}

impl Reads<'_> {
    pub(super) fn names(&self, k: u32) -> bool {
        self.named.get(k as usize).is_some_and(Option::is_some)
    }

    pub(super) fn has(&self, k: u32) -> bool {
        self.names(k) || self.picks.binary_search(&k).is_ok()
    }

    #[inline(always)]
    pub(super) fn needs_byte_views(&self, bytes: &[u32]) -> bool {
        if bytes.is_empty() {
            return false;
        }
        let Some(slot_bits) = self.slot_bits else { return true };
        if slot_bits.is_empty() {
            return false;
        }
        bytes.iter().any(|&k| {
            let idx = k as usize / 64;
            let bit = 1u64 << (k % 64);
            slot_bits.get(idx).is_some_and(|w| w & bit != 0)
                && (self.bits.get(idx).is_some_and(|w| w & bit != 0) || self.picks.contains(&k))
        })
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
///
/// `used`: the list was built or borrowed mutably since it was last
/// emptied ([`SlotTable::reuse`]): the empty at a list's end skips the
/// slots no bind of the list touched, whose lists, behind boxes of their
/// own, are empty already.
#[derive(Default)]
pub(super) struct SlotTable {
    pub(super) table: u64,
    pub(super) described: Described,
    pub(super) used: bool,
    // Sparse root numbers, sampler tables and fully promoted tables
    // never need a standing list. Allocate on the first walk only.
    pub(super) built: Option<Box<Built>>,
}

impl SlotTable {
    pub(super) fn rebind(&mut self, table: u64, described: Described) {
        if let Some(built) = &mut self.built {
            built.prior |= std::mem::take(&mut built.made);
        }
        (self.table, self.described) = (table, described);
    }

    /// Its list emptied ([`Built::reuse`]); nothing to do where it was not
    /// used since it was last emptied.
    pub(super) fn reuse(&mut self) {
        if std::mem::take(&mut self.used) && let Some(built) = &mut self.built {
            built.reuse();
        }
    }

    pub(super) fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.reuse();
    }
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
pub(super) const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled boxes kept per idle [`State`].
pub(super) const BUILT_POOL_MOST: usize = 16;
/// Max aggregate heap bytes retained across all pooled [`Built`] boxes in one [`State`].
pub(super) const BUILT_POOL_BUDGET_BYTES: usize = 256 << 10;

pub(super) fn vec_retained_bytes<T>(v: &Vec<T>) -> usize {
    v.capacity().saturating_mul(std::mem::size_of::<T>())
}

pub(super) fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if vec_retained_bytes(v) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

#[derive(Default)]
pub(super) struct BuiltPool {
    pub(super) items: Vec<Box<Built>>,
    pub(super) bytes: usize,
}

impl BuiltPool {
    /// Ascending order preserves which boxes survive the pool budget.
    pub(super) fn recycle_fast(&mut self, slots: &mut [Option<Box<Built>>], used: &mut [u64]) {
        for (group, mask) in used.iter_mut().enumerate() {
            let mut bits = std::mem::take(mask);
            while bits != 0 {
                let i = group * 64 + bits.trailing_zeros() as usize;
                self.recycle(slots[i].take().expect("occupied persistent slot"));
                bits &= bits - 1;
            }
        }
        debug_assert!(slots.iter().all(Option::is_none));
    }

    pub(super) fn recycle(&mut self, mut b: Box<Built>) {
        b.reuse();
        let bytes = b.retained_bytes();
        if self.items.len() < BUILT_POOL_MOST && self.bytes.saturating_add(bytes) <= BUILT_POOL_BUDGET_BYTES {
            self.bytes += bytes;
            self.items.push(b);
        }
    }

    pub(super) fn take(&mut self) -> Box<Built> {
        match self.items.pop() {
            Some(b) => {
                self.bytes = self.bytes.saturating_sub(b.retained_bytes());
                b
            }
            None => Box::default(),
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.items.len()
    }

    #[cfg(test)]
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Built {
    pub(super) fn retained_bytes(&self) -> usize {
        vec_retained_bytes(&self.entries)
            + vec_retained_bytes(&self.owing)
            + vec_retained_bytes(&self.at)
            + vec_retained_bytes(&self.words)
            + vec_retained_bytes(&self.bytes)
            + vec_retained_bytes(&self.shifted)
            + vec_retained_bytes(&self.records)
            + vec_retained_bytes(&self.before)
            + vec_retained_bytes(&self.before_bytes)
            + vec_retained_bytes(&self.found)
    }

    /// Empties the list and drops oversized scratch vectors.
    pub(super) fn reuse(&mut self) {
        self.made = false;
        self.prior = false;
        self.owed = 0;
        self.lasts_mask = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.at);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
        reuse_built_vec(&mut self.shifted);
        reuse_built_vec(&mut self.records);
        reuse_built_vec(&mut self.before);
        reuse_built_vec(&mut self.before_bytes);
        reuse_built_vec(&mut self.found);
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
    /// A temporary null for an unread entry whose upload failed.
    /// Its OWED bit forces a fresh descriptor when first selected.
    Deferred = 4,
}

pub(super) const OWN_SHIFT: u32 = 29;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
pub(super) const OWED: u32 = 1 << 28;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
pub(super) const LASTS_SHIFT: u32 = 26;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Lasts {
    Buffers = 0,
    Opening = 1,
    List = 2,
    Textures = 3,
}

impl Lasts {
    pub(super) fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            3 => Lasts::Textures,
            _ => Lasts::Buffers,
        }
    }
}

impl Own {
    pub(super) fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            4 => Own::Deferred,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
pub(super) struct Entry {
    pub(super) word: u32,
    pub(super) owed: bool,
    pub(super) lasts: Lasts,
    pub(super) own: Own,
}

impl Entry {
    /// The same record on a retake or a new fill, still not selected.
    /// Keep its owed bit even when a staged slot elsewhere moved. Trying
    /// again here could spend the last free slot on an unread view.
    #[inline]
    pub(super) fn keep_deferred(read: bool, kept: Option<(Own, u32)>) -> Option<Self> {
        match kept {
            Some((Own::Deferred, word)) if !read => Self::unavailable(false, word),
            _ => None,
        }
    }

    #[cold]
    pub(super) fn unavailable(read: bool, null: u32) -> Option<Self> {
        (!read).then_some(Self { word: null, owed: true, lasts: Lasts::List, own: Own::Deferred })
    }
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
pub(super) enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
pub(super) struct Placed {
    pub(super) slot: u8,
    pub(super) source: Source,
    pub(super) len: usize,
    pub(super) chunk: usize,
    pub(super) offset: u64,
}

#[derive(Clone, Copy)]
pub(super) enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

// 8 KiB L1 staged-view memo (`LARP_STAGED_MEMO`, default on), ported from
// VODKA v0.7.7 B3 (GPL-3.0-or-later).
pub(super) const STAGED_MEMO_LEN: usize = 512;

/// How many entries ahead of its walk a table build hints
/// ([`StagedMemo::prefetch`]).
pub(super) const PREFETCH_AHEAD: usize = 3;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct StagedMemoEntry {
    pub(super) key: u64,
    pub(super) slot: u32,
    pub(super) epoch: u16,
    pub(super) shape: u8,
    pub(super) flags: u8,
}

const _: () = assert!(size_of::<StagedMemoEntry>() == 16);

impl StagedMemoEntry {
    pub(super) fn texture(self) -> bool {
        self.flags & 1 != 0
    }

    pub(super) fn bias(self) -> u32 {
        u32::from(self.flags >> 1)
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct StagedScope {
    pub(super) heap_key: usize,
    pub(super) list_id: u64,
    pub(super) live_serial: u64,
    pub(super) moved: u64,
    pub(super) seq: u64,
    pub(super) published: u64,
}

impl StagedScope {
    #[inline]
    pub(super) fn can_carry(self, built: &Built, moved: u64, isolate: bool) -> bool {
        self.moved == moved
            && built.counts.moved == moved
            && built.revision.1 == self.published
            && (isolate || built.revision.0 == self.seq)
    }
}

#[inline]
pub(super) fn staged_slot_answers(record: &crate::descriptor::Record, slot: u32) -> bool {
    crate::descriptor::stage::quick(record).is_some_and(|q| q.index == slot)
}

/// Inline heap offsets stand for the run. A staged word must still answer for
/// the captured record even if its old slot is pinned. Retry nulls, unindexed
/// answers and private descriptors.
#[inline]
pub(super) fn carry_after_streaming(own: Own, words: [u64; 4], slot: u32, region: Option<(u32, u32)>) -> bool {
    match own {
        Own::None => region.is_some_and(|(base, slots)| {
            crate::descriptor::stage::numbered_in(base, slots, slot).is_some()
                && matches!(
                    crate::descriptor::record_from_words(words),
                    Some(DecodedRecord::Staged(r)) if staged_slot_answers(&r, slot)
                )
        }),
        Own::Place => true,
        _ => false,
    }
}

// Transient table list cache (`LARP_TRANSIENT_TABLE_CACHE`, default on;
// `probe` only counts), ported from VODKA v0.7.7 (GPL-3.0-or-later).
pub(super) const TRANSIENT_SETS: usize = 32;
pub(super) const TRANSIENT_MAX_ENTRIES: usize = 32;
// Bound sparse layouts too: words, at and owing grow with count, not entries.
pub(super) const TRANSIENT_MAX_SLOTS: u32 = 256;
pub(super) const TABLE_SHAPE: u32 = crate::tablefill::INDEX | 3 << crate::tablefill::CLASS_SHIFT;

pub(super) static TRANSIENT_TABLE_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static TRANSIENT_TABLE_MISSES: AtomicU64 = AtomicU64::new(0);
pub(super) static TRANSIENT_TABLE_BACKOFFS: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy)]
pub(super) enum TransientMode {
    Off,
    Probe,
    Reuse,
}

// LMB v0.6.3 (GPL-3.0-or-later). Share the existing exact-record
// cache so table reuse cannot bypass guarded capture or the owed-read tail.
pub(super) fn parse_table_memo(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("yes")
    })
}

#[cfg(test)]
#[test]
pub(super) fn table_memo_defaults_on_and_parses_explicit_values() {
    assert!(parse_table_memo(None));
    for value in ["1", " 1\t\n", " TrUe ", "ON", "yes"] {
        assert!(parse_table_memo(Some(value)), "{value:?}");
    }
    for value in ["0", " FALSE ", "\tOff\n", "No", "", "maybe"] {
        assert!(!parse_table_memo(Some(value)), "{value:?}");
    }
}

#[inline]
pub(super) fn draw_byte_views_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_DRAW_BYTE_VIEWS_CACHE"))
}

pub(super) fn transient_mode() -> TransientMode {
    static MODE: std::sync::OnceLock<TransientMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        const FLAG: &str = "LARP_TRANSIENT_TABLE_CACHE";
        if !opt_flag(FLAG) || !parse_table_memo(std::env::var("LARP_TABLE_MEMO").ok().as_deref()) {
            TransientMode::Off
        } else if cfg!(feature = "diagnostics") || std::env::var(FLAG).is_ok_and(|v| v.trim().eq_ignore_ascii_case("probe")) {
            // Diagnostics must still run carry_checked, constcheck and shows.
            TransientMode::Probe
        } else {
            TransientMode::Reuse
        }
    })
}

#[derive(Default)]
pub(super) struct TransientWay {
    pub(super) generation: u32,
    pub(super) hash: u64,
    pub(super) built: Built,
}

#[derive(Default)]
pub(super) struct TransientSet {
    pub(super) ways: [TransientWay; 2],
    pub(super) mru: usize,
}

// StagedScope already includes the list, live serial, heap, movement,
// shadow sequence and publication. Also bound reuse by the allocation
// identity (even at a recycled address) and the current read epochs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct TableEpoch {
    pub(super) frame: u64,
    pub(super) allocation: u64,
    pub(super) title_null: u32,
    pub(super) counts: Counts,
    pub(super) ended: u64,
    pub(super) refresh: (u64, u64),
    pub(super) indirect: u64,
    pub(super) texture_writes: u64,
}

#[derive(Default)]
pub(super) struct TransientTableCache {
    // Keep the sampling schedule across list resets, never the validity
    // of the entries. Short lists can also be part of a long miss streak.
    pub(super) misses: u16,
    pub(super) skip: u16,
    pub(super) epoch: Option<TableEpoch>,
    pub(super) scope: Option<(u64, StagedScope)>,
    pub(super) retained_stream: bool,
    pub(super) generation: u32,
    pub(super) sets: Vec<TransientSet>,
}

impl TransientTableCache {
    pub(super) const SAMPLE: u16 = (TRANSIENT_SETS * 2) as u16;
    pub(super) const BACKOFF: u16 = 4096;

    #[inline]
    pub(super) fn should_probe(&mut self) -> bool {
        if self.skip == 0 {
            return true;
        }
        self.skip -= 1;
        false
    }

    // Only actual lookups count. Retest in consecutive bursts so a cold
    // cache has time to populate before we look for repeated records.
    #[inline]
    pub(super) fn missed(&mut self) -> bool {
        self.misses += 1;
        if self.misses < Self::SAMPLE {
            return false;
        }
        self.misses = 0;
        self.skip = Self::BACKOFF;
        self.invalidate();
        true
    }

    pub(super) fn begin(&mut self, part: u64, scope: StagedScope, epoch: TableEpoch, keep_on_stream: bool) {
        if self.epoch != Some(epoch) {
            self.invalidate();
            self.epoch = Some(epoch);
        }
        self.sync(part, scope, keep_on_stream);
    }

    pub(super) fn invalidate(&mut self) {
        self.scope = None;
        self.retained_stream = false;
    }

    #[inline]
    pub(super) fn sync(&mut self, part: u64, scope: StagedScope, keep_on_stream: bool) {
        if self.scope == Some((part, scope)) {
            return;
        }
        if let Some((old_part, old)) = self.scope.replace((part, scope))
            && keep_on_stream
            && old_part == part
            && scope == (StagedScope { seq: scope.seq, ..old })
        {
            self.retained_stream = true;
            return;
        }
        self.retained_stream = false;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.sets.clear();
            self.generation = 1;
        }
    }

    // A retained way can span several streaming changes. Stamp just this way
    // only after every saved word (including unread slots) still answers.
    pub(super) fn revalidate(
        saved: &mut u64,
        seq: u64,
        region: (u32, u32),
        entries: &[u32],
        records: &[[u64; 4]],
        words: &[u32],
    ) -> bool {
        if *saved == seq {
            return true;
        }
        for (i, &entry) in entries.iter().enumerate() {
            let word = words[(entry & crate::tablefill::INDEX) as usize];
            if !carry_after_streaming(Own::of(entry), records[i], word, Some(region)) {
                return false;
            }
        }
        *saved = seq;
        true
    }

    #[inline]
    pub(super) fn hash(layout: u64, count: u32, entries: &[u32], records: &[[u64; 4]]) -> u64 {
        let mut h = layout ^ u64::from(count);
        for (&entry, record) in entries.iter().zip(records) {
            for word in [u64::from(entry & TABLE_SHAPE), record[0], record[1], record[2], record[3]] {
                h = (h ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
        }
        h ^ (h >> 32)
    }

    pub(super) fn lookup(
        &mut self,
        hash: u64,
        layout: u64,
        count: u32,
        entries: &[u32],
        records: &[[u64; 4]],
        region: (u32, u32),
    ) -> Option<&Built> {
        let seq = self.scope?.1.seq;
        let retained = self.retained_stream;
        let set = self.sets.get_mut(hash as usize & (TRANSIENT_SETS - 1))?;
        for i in [set.mru, set.mru ^ 1] {
            let way = &mut set.ways[i];
            let b = &mut way.built;
            if way.generation == self.generation && way.hash == hash && b.layout == layout && b.count == count
                && b.entries.len() == entries.len() && b.records.len() == records.len()
                && b.entries.iter().zip(entries).all(|(a, b)| (a ^ b) & TABLE_SHAPE == 0)
                && b.records.iter().zip(records).all(|(a, b)| records_eq_nonzero(a, b))
                && (!retained || Self::revalidate(&mut b.revision.0, seq, region, &b.entries, records, &b.words))
            {
                set.mru = i;
                self.misses = 0;
                return Some(&set.ways[i].built);
            }
        }
        None
    }

    pub(super) fn remember(&mut self, hash: u64, built: &Built, region: (u32, u32), null: u32, seen: &Seen) {
        if self.scope.is_none() || !built.cacheable_transient(region, null, seen) {
            return;
        }
        if self.sets.is_empty() {
            self.sets.resize_with(TRANSIENT_SETS, TransientSet::default);
        }
        let set = &mut self.sets[hash as usize & (TRANSIENT_SETS - 1)];
        set.mru ^= 1;
        let way = &mut set.ways[set.mru];
        way.built.copy_standing(built);
        way.generation = self.generation;
        way.hash = hash;
    }
}
