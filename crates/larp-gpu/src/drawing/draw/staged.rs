//! The memo of staged tables, what a list has seen of a view, and constants in place.

use super::*;

impl Built {
    pub(super) fn cacheable_transient(&self, (base, slots): (u32, u32), null: u32, seen: &Seen) -> bool {
        self.made && self.layout != 0 && self.count <= TRANSIENT_MAX_SLOTS
            && (1..=TRANSIENT_MAX_ENTRIES).contains(&self.entries.len())
            && self.entries.len() == self.records.len()
            && self.entries.iter().enumerate().all(|(i, &e)| {
                let k = (e & crate::tablefill::INDEX) as usize;
                let word = self.words[k];
                // Duplicate indices cannot represent independent owed work.
                if self.at[k] as usize != i + 1 || self.records[i] == [0; 4] || word == null {
                    return false;
                }
                match Own::of(e) {
                    Own::None => crate::descriptor::stage::numbered_in(base, slots, word)
                        .is_some_and(|n| seen.named.test(n)),
                    // Only fed bytes and in-place constants. Constants::At may
                    // require a fresh shadow refresh, card snapshot or deferred
                    // fill even within one refresh_key / indirect_epoch.
                    Own::Place => word & larp_shader::emit::CONSTANTS_IN_HEAP != 0
                        // A null CBV is the list's immutable zero descriptor.
                        // Never infer this from the slot index or cache a
                        // scratch-backed CBV just because its bytes match.
                        || matches!(crate::descriptor::record_from_words(self.records[i]),
                            Some(DecodedRecord::Constant(0, _) | DecodedRecord::Constant(_, 0))),
                    Own::View | Own::Refused | Own::Deferred => false,
                }
            })
    }

    // Retain vector room in both directions. Scratch from a previous carry
    // (particularly found) must never suppress work on a cache hit.
    pub(super) fn copy_standing(&mut self, src: &Self) {
        self.made = true;
        self.prior = false;
        self.found.clear();
        (self.part, self.list, self.live, self.heap, self.writes) = (src.part, src.list, src.live, src.heap, 0);
        (self.counts, self.count, self.layout, self.revision) = (src.counts, src.count, src.layout, src.revision);
        (self.owed, self.lasts_mask, self.chunk, self.offset) = (src.owed, src.lasts_mask, src.chunk, src.offset);
        self.entries.clone_from(&src.entries);
        self.records.clone_from(&src.records);
        self.owing.clone_from(&src.owing);
        self.at.clone_from(&src.at);
        self.words.clone_from(&src.words);
        self.bytes.clone_from(&src.bytes);
        self.shifted.clone_from(&src.shifted);
    }

    // The descriptor is pinned, but readiness is not. Restore a missing
    // read through the ordinary standing tail, including per-use UAV work.
    pub(super) fn check_transient_reads(&mut self, reads: Reads<'_>, mut ready: impl FnMut(u32, ResourceType, bool) -> bool) {
        for e in &mut self.entries {
            let k = *e & crate::tablefill::INDEX;
            if *e & OWED == 0 && Own::of(*e) == Own::None && reads.has(k)
                && !ready(self.words[k as usize], entry_kind(*e), Lasts::of(*e) == Lasts::Textures)
            {
                *e |= OWED;
                self.owed += 1;
                self.owing[k as usize / 64] |= 1 << (k % 64);
            }
        }
    }
}

/// Live pins the descriptor and its shape/shift, even after its frame set
/// ends or an idle shared view leaves its shard. SEQ covers later buffer
/// changes and PUBLISHED covers mip exchanges after removal from the index.
/// Never retain a Taken pointer or a readability decision here.
pub(super) struct StagedMemo {
    pub(super) entries: Box<[StagedMemoEntry; STAGED_MEMO_LEN]>,
    // Entries before first_valid are dead. Entries between first_valid and
    // epoch need a quick check after a seq-only change.
    pub(super) first_valid: u16,
    pub(super) epoch: u16,
    pub(super) scope: StagedScope,
    pub(super) enabled: bool,
}

impl Default for StagedMemo {
    fn default() -> Self {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        Self {
            entries: Box::new([StagedMemoEntry::default(); STAGED_MEMO_LEN]),
            first_valid: 1,
            epoch: 1,
            scope: StagedScope::default(),
            enabled: *ON.get_or_init(|| opt_flag("LARP_STAGED_MEMO")),
        }
    }
}

impl StagedMemo {
    #[inline]
    pub(super) fn sync(&mut self, scope: StagedScope, isolate: bool) {
        if self.scope != scope {
            let seq_only = isolate && scope == StagedScope { seq: scope.seq, ..self.scope };
            self.scope = scope;
            self.advance(seq_only);
        }
    }

    #[inline]
    pub(super) fn advance(&mut self, seq_only: bool) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entries.fill(StagedMemoEntry::default());
            self.epoch = 1;
            self.first_valid = 1;
        } else if !seq_only {
            self.first_valid = self.epoch;
        }
    }

    /// Earlier stages can move slots inside a bind. Respect the newer
    /// sample already taken for a standing list or promoted table, so
    /// neither can stamp an older answer with the newer count.
    #[inline]
    pub(super) fn observe_move(&mut self, moved: u64) {
        if moved != self.scope.moved {
            self.sync(StagedScope { moved, ..self.scope }, false);
        }
    }

    #[inline]
    pub(super) fn key(r: &crate::descriptor::Record) -> u64 {
        (u64::from(r.generation) << 32) | u64::from(r.i)
    }

    #[inline]
    pub(super) fn index(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - STAGED_MEMO_LEN.ilog2())) as usize
    }

    /// Whether [`Self::repeat`] can answer for `r` from the memo alone.
    #[inline]
    pub(super) fn holds(&self, r: &crate::descriptor::Record) -> bool {
        let key = Self::key(r);
        let e = &self.entries[Self::index(key)];
        self.enabled && e.key == key && e.epoch == self.epoch
    }

    /// Hints the staged view that a table build comes to a few entries on,
    /// from the record the build read already: the staged table is larger than
    /// a core's own caches. Nothing for a view the memo holds: the build does
    /// not read the table for it.
    ///
    /// Adapted from Vodka Continued d1bcdd2e (skuzadev, GPL-3.0-or-later).
    #[inline]
    pub(super) fn prefetch(&self, words: [u64; 4]) {
        if let Some(DecodedRecord::Staged(r)) = crate::descriptor::record_from_words(words)
            && !self.holds(&r)
        {
            crate::descriptor::stage::prefetch_entry(&r);
        }
    }

    #[inline]
    pub(super) fn insert(&mut self, key: u64, slot: u32, texture: bool, shape: u8, shift: u8) {
        // SHIFT_STRUCTURE is a marker, never a raw buffer bias.
        if self.enabled && key != 0 && shift < 16 {
            self.entries[Self::index(key)] = StagedMemoEntry {
                key, slot, epoch: self.epoch, shape, flags: (shift << 1) | u8::from(texture),
            };
        }
    }

    #[inline]
    pub(super) fn read_again(
        &mut self,
        record: &crate::descriptor::Record,
        region: (u32, u32),
        word: u32,
        seen: &mut Seen,
        ready: impl FnOnce(&mut Seen, usize, bool) -> Option<Lasts>,
    ) -> Option<(bool, Lasts)> {
        let (entry, lasts) = self.repeat(record, region, seen, true, None, ready)?;
        (entry.slot == word).then_some((entry.texture(), lasts?))
    }

    #[inline]
    pub(super) fn repeat(
        &mut self,
        record: &crate::descriptor::Record,
        (base, slots): (u32, u32),
        seen: &mut Seen,
        read: bool,
        shape: Option<u8>,
        ready: impl FnOnce(&mut Seen, usize, bool) -> Option<Lasts>,
    ) -> Option<(StagedMemoEntry, Option<Lasts>)> {
        if !self.enabled {
            return None;
        }
        let key = Self::key(record);
        let idx = Self::index(key);
        let e = self.entries[idx];
        let result = if key != 0 && e.epoch >= self.first_valid && e.key == key
            && shape.is_none_or(|expected| e.shape == expected)
            && let Some(n) = crate::descriptor::stage::numbered_in(base, slots, e.slot)
            && seen.named.test(n)
            && (e.epoch == self.epoch || staged_slot_answers(record, e.slot))
        {
            if e.epoch != self.epoch {
                self.entries[idx].epoch = self.epoch;
            }
            let lasts = ready(seen, n, e.texture());
            (lasts.is_some() || !read).then_some((e, lasts))
        } else {
            None
        };
        result
    }
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
pub(super) struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    pub(super) live: u64,
    pub(super) list: u64,
    pub(super) refresh: u64,
    pub(super) textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    pub(super) opened: u64,
    pub(super) named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read.
    pub(super) read: Bits,
    pub(super) write: Bits,
    pub(super) texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    pub(super) owned_read: Bits,
    pub(super) owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    pub(super) object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`) and the buffer objects' (`object_read`) were
    /// emptied, each with `named` too: while one stands, every bit of its
    /// kind set since stays set ([`Counts`]).
    pub(super) buffers_emptied: u64,
    pub(super) textures_emptied: u64,
    pub(super) objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
pub(super) enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
}

impl Steady {
    pub(super) fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any => Lasts::Buffers,
            Steady::Texture => Lasts::Textures,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
        }
    }
}

impl Seen {
    pub(super) fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures) = (0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    pub(super) fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    pub(super) fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    pub(super) fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        self.ready_with(n, kind, texture, |seen| {
            if texture { seen.textures_now(list) } else { seen.refreshes_now(list) }
        })
    }

    #[inline]
    pub(super) fn ready_with(
        &mut self,
        n: usize,
        kind: ResourceType,
        texture: bool,
        sync: impl FnOnce(&mut Self),
    ) -> Option<Lasts> {
        if texture {
            (kind == ResourceType::Srv && {
                sync(self);
                self.texture.test(n)
            })
            .then_some(Lasts::Textures)
        } else if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            sync(self);
            self.write.test(n).then_some(Lasts::Buffers)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if self.object_read.test(n) {
                return Some(Lasts::Opening);
            }
            sync(self);
            self.read.test(n).then_some(Lasts::Buffers)
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    pub(super) fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
        }
    }

    pub(super) fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    pub(super) fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    pub(super) fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
pub(super) enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
pub(super) fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
pub(super) struct Bits {
    pub(super) words: Vec<u64>,
    pub(super) set: Vec<u32>,
}

impl Bits {
    pub(super) fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    pub(super) fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    pub(super) fn clear(&mut self) {
        for &at in &self.set {
            self.words[at as usize] = 0;
        }
        self.set.clear();
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
pub(super) const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
pub(super) const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
pub(super) fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A handle inside the final slot need not leave a whole record there.
/// Only batch complete records. The caller checked the starting handle.
#[inline]
pub(super) fn view_records_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table) / 32).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
#[inline]
pub(super) fn inc_constants_in_place() {
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        crate::host::CONSTANTS_IN_PLACE.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(super) fn inc_card_constants(idx: usize) {
    if cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) {
        crate::host::CARD_CONSTANTS[idx].fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        inc_card_constants(10);
        return None;
    };
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        inc_card_constants(11);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, which it holds
    // until its reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
pub(super) enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    At(ID3D12Resource, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
pub(super) fn hold_fed_once(
    fed_held: &mut (u64, usize),
    list: &HostList,
    copy: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    len: u64,
    who: Who,
) {
    #[cfg(feature = "diagnostics")]
    {
        let _ = fed_held;
        copy.refresh(list, address, len, Ask::sized(who, len));
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let key = (list.id(), std::sync::Arc::as_ptr(copy) as usize);
        if *fed_held != key {
            copy.refresh(list, address, len, Ask::sized(who, len));
            *fed_held = key;
        }
    }
}

pub(super) fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    memo: &mut Memo,
    fed_held: &mut (u64, usize),
    address: u64,
    size: u32,
) -> Lookup<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if crate::heapfeed::holds(address, u64::from(size))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && shadow.fed()
    {
        if let Some(units) = host.heap_view(address, size) {
            hold_fed_once(fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            inc_constants_in_place();
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            return Ok(Some(Constants::InHeap(units)));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            hold_fed_once(fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            return Ok(Some(Constants::At(shadow.buffer.clone(), offset)));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        shadow.refresh(list, address, u64::from(size), Ask::sized(Who::TableCbv, u64::from(size)));
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                inc_card_constants(7);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                inc_card_constants(8);
                if let Some(at) = piece_constants(list, address, size) {
                    inc_card_constants(9);
                    return Some(at);
                }
            }
            inc_card_constants(which + 1);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            inc_card_constants(which + 2);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            inc_card_constants(which);
            return Some(Constants::At(shadow.buffer.clone(), offset));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        thread_local! {
            static RECENT: [std::cell::Cell<Option<u64>>; 32] = const { [const { std::cell::Cell::new(None) }; 32] };
        }
        static NAMED_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        let key = address >> 16;
        if !NAMED_FULL.load(Ordering::Relaxed)
            && RECENT.with(|recent| {
                let index = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 59) as usize;
                recent[index].replace(Some(key)) != Some(key)
            })
        {
            let first = {
                let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
                let first = named.len() < 32 && !named.contains(&key);
                if first {
                    named.push(key);
                    if named.len() == 32 {
                        NAMED_FULL.store(true, Ordering::Relaxed);
                    }
                }
                first
            };
            if first {
                let (start, len) = shadow.span();
                tracing::debug!(
                    "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                     the copy of {start:#x}+{len:#x}",
                    address - start,
                );
            }
        }
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::At(buffer, at))
    };
    if crate::host::late()
        && crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(shadow, 0)
    {
        return Ok(Some(at));
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)?
        && shadow.owned()
        && let Some(at) = on_card(shadow, 3)
    {
        return Ok(Some(at));
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    let Some((buffer, offset, reused)) = list.table_constants_once(address as *const u8, size as usize) else {
        return Ok(None);
    };
    #[cfg(feature = "diagnostics")]
    if !reused {
        drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = reused;
    Ok(Some(Constants::At(buffer.to_owned(), offset)))
}
