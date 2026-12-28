//! Table views promoted to root arguments: their caches, snapshots and slabs.

use super::*;

/// Resolve the captured generation, including constants encoded in the record.
pub(super) fn decoded_view(record: Option<DecodedRecord>) -> Option<View> {
    match record? {
        DecodedRecord::Constant(address, size) => Some(View::Constant(address, size)),
        DecodedRecord::Staged(r) => crate::descriptor::view_of_record(&r),
    }
}

#[inline]
pub(super) fn table_handle(table: u64, in_heap: u32, k: u32) -> u64 {
    if k < in_heap { table + u64::from(k) * 32 } else { 0 }
}

#[inline(always)]
pub(super) fn records_eq_nonzero(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let diff = (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]);
    (diff == 0) & ((b[0] | b[1] | b[2] | b[3]) != 0)
}

#[derive(Clone, Default)]
pub(super) struct SingleSlots {
    pub(super) heap: usize,
    pub(super) remaining: std::ops::Range<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct PlaceholderSlot {
    pub(super) slot: u32,
    pub(super) bias: u32,
}

#[derive(Clone, Copy)]
pub(super) struct PromotedTableSlot {
    pub(super) slot: u32,
    pub(super) bias: u32,
    pub(super) mip_stamp: u64,
    /// A texture write expires readiness, leaving the descriptor and any
    /// bundle that copied it intact. Other steady lifetimes are in the key.
    pub(super) steady: Option<Steady>,
    pub(super) texture_writes: u64,
}

impl PromotedTableSlot {
    pub(super) fn buffer(slot: u32, bias: u32) -> Self {
        Self { slot, bias, mip_stamp: 0, steady: Some(Steady::Read), texture_writes: 0 }
    }

    pub(super) fn reuse(
        &mut self,
        kind: ResourceType,
        already_readable: bool,
        texture_writes: u64,
        make_readable: impl FnOnce() -> Lookup<Steady>,
    ) -> Result<(u32, u32), UploadUnavailable> {
        // UAV writes are declared at every bind, even for a steady view.
        let ready = match self.steady {
            None => false,
            Some(Steady::Texture) => self.texture_writes == texture_writes,
            Some(_) => true,
        };
        if !already_readable && (kind == ResourceType::Uav || !ready) {
            self.steady = make_readable()?;
            self.texture_writes = texture_writes;
        }
        Ok((self.slot, self.bias))
    }
}

/// Why a promoted table view resolved to a null slot.
///
/// The promoted stage cache replays a stage's arguments while its epochs and
/// table snapshots are unchanged. A null the descriptor bytes ask for is
/// fixed by them. A null that stands in for a view that could not be found
/// or made now is not: for example, a mip view refused before its first
/// publication becomes real without advancing any epoch the cache keys on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PromotedNull {
    /// The bytes describe no view of this shape: no table root, an entry past
    /// the table, no record, an empty constant or a view of another shape.
    Described,
    /// Nothing usable now (refused, gone, out of scratch, no shadow copy).
    /// Bind the null for this draw and resolve again at the next bind.
    Missed,
}

impl PromotedNull {
    #[inline]
    pub(super) fn mark(self, steady_out: &mut bool) {
        if self == Self::Missed {
            *steady_out = false;
        }
    }
}

/// A refusal and a missing record both bind a null for this draw. An
/// unavailable upload instead aborts the bind without publishing a slot.
pub(super) enum PromotedTake {
    Staged(crate::descriptor::stage::Taken),
    Direct(View),
    Null,
}

pub(super) fn promoted_take(got: crate::descriptor::stage::Got, steady_out: &mut bool) -> Option<PromotedTake> {
    use crate::descriptor::stage::Got;
    match got {
        Got::Staged(taken) => Some(PromotedTake::Staged(taken)),
        Got::Direct(view) | Got::Other(view) => Some(PromotedTake::Direct(view)),
        Got::Unavailable => None,
        Got::Refused(_) | Got::Gone => {
            PromotedNull::Missed.mark(steady_out);
            Some(PromotedTake::Null)
        }
    }
}

// Raw SRV holds, L1 fed-table SRV cache, flat bundle cache and bundle record
// cache (`LARP_BUNDLE_RECORD_CACHE`, default on), ported from VODKA v0.7.7
// (GPL-3.0-or-later).

/// Only the pointer index is bounded. The owning references in State::held
/// survive eviction, list cuts and cache invalidations until submission retires.
#[derive(Default)]
pub(super) struct HeldRawBufs {
    pub(super) ids: [usize; 4],
    pub(super) next: usize,
}

impl HeldRawBufs {
    #[inline]
    pub(super) fn hold(&mut self, id: usize, retain: impl FnOnce()) {
        debug_assert_ne!(id, 0);
        if !self.ids.contains(&id) {
            retain();
            self.ids[self.next] = id;
            self.next = (self.next + 1) & 3;
        }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct FedTableSrvEntry {
    pub(super) heap: usize,
    pub(super) at: u64,
    pub(super) len: u32,
    pub(super) slot: u32,
    pub(super) bias: u32,
    pub(super) epoch: u16,
    pub(super) shadow: bool,
}

const _: () = assert!(std::mem::size_of::<FedTableSrvEntry>() == 32);

/// 2-way set-associative front cache (256 sets x 2 ways = 512 entries) backed
/// by `spill` so ranges evicted from the ways never allocate a second dynamic
/// slot in the same list (#3971 / #3999).
pub(super) struct FedTableSrvCache {
    pub(super) entries: Box<[[FedTableSrvEntry; 2]; 256]>,
    pub(super) mru: [u8; 256],
    pub(super) epoch: u16,
    pub(super) spill: crate::host::FastMap<(usize, u64, u32), (u32, u32, bool)>,
}

impl Default for FedTableSrvCache {
    fn default() -> Self {
        Self {
            entries: Box::new([[FedTableSrvEntry::default(); 2]; 256]),
            mru: [0; 256],
            epoch: 1,
            spill: Default::default(),
        }
    }
}

impl FedTableSrvCache {
    #[inline]
    pub(super) fn index((heap, at, len): (usize, u64, u32)) -> usize {
        let key = at ^ (heap as u64).rotate_left(23) ^ u64::from(len).rotate_left(41);
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as usize
    }

    #[inline]
    pub(super) fn get(&mut self, key: (usize, u64, u32), in_bundle: bool) -> Option<(u32, u32)> {
        let idx = Self::index(key);
        let ways = &self.entries[idx];
        for (way, e) in ways.iter().enumerate() {
            if e.epoch == self.epoch && (e.heap, e.at, e.len) == key && (!in_bundle || e.shadow) {
                self.mru[idx] = way as u8;
                return Some((e.slot, e.bias));
            }
        }
        let &(slot, bias, shadow) = self.spill.get(&key)?;
        if in_bundle && !shadow {
            return None;
        }
        self.front(key, slot, bias, shadow);
        Some((slot, bias))
    }

    #[inline]
    pub(super) fn insert(&mut self, key: (usize, u64, u32), slot: u32, bias: u32, shadow: bool) {
        self.front(key, slot, bias, shadow);
        self.spill.insert(key, (slot, bias, shadow));
    }

    #[inline]
    pub(super) fn front(&mut self, key: (usize, u64, u32), slot: u32, bias: u32, shadow: bool) {
        let (heap, at, len) = key;
        let idx = Self::index(key);
        let ways = &mut self.entries[idx];
        let way = if ways[0].epoch == self.epoch && (ways[0].heap, ways[0].at, ways[0].len) == key {
            0
        } else if ways[1].epoch == self.epoch && (ways[1].heap, ways[1].at, ways[1].len) == key {
            1
        } else if ways[0].epoch != self.epoch {
            0
        } else if ways[1].epoch != self.epoch {
            1
        } else {
            (self.mru[idx] ^ 1) as usize
        };
        ways[way] = FedTableSrvEntry { heap, at, len, slot, bias, shadow, epoch: self.epoch };
        self.mru[idx] = way as u8;
    }

    pub(super) fn clear(&mut self) {
        self.spill.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.entries.fill([FedTableSrvEntry::default(); 2]);
            self.mru.fill(0);
            self.epoch = 1;
        }
    }
}

// emit/abi.rs allows 48 bundled SRVs and 8 UAVs. Only the raw shift
// fields are capped at 16. Older or sparse register spans can be wider.
pub(super) const BUNDLE_INLINE: usize = 48;
pub(super) type BundleSlots = [u32; BUNDLE_INLINE];

#[inline]
pub(super) fn bundle_slots<'a>(count: u8, inline: &'a mut BundleSlots, wide: &'a mut Vec<u32>) -> &'a mut [u32] {
    let count = usize::from(count);
    if count <= inline.len() {
        &mut inline[..count]
    } else {
        wide.clear();
        wide.resize(count, u32::MAX);
        wide
    }
}

#[derive(Clone, Copy)]
pub(super) struct BundleCopy {
    pub(super) hash: u64,
    pub(super) heap: usize,
    pub(super) uav: bool,
    pub(super) first: u32,
    pub(super) offset: usize,
    pub(super) len: usize,
}

#[derive(Default)]
pub(super) struct FlatBundleCache {
    pub(super) pool: Vec<u32>,
    pub(super) copies: Vec<BundleCopy>,
    // (generation, index in copies). Dense metadata also bounds subrange scans.
    pub(super) buckets: Vec<(u32, usize)>,
    pub(super) generation: u32,
}

impl FlatBundleCache {
    pub(super) fn clear(&mut self) {
        self.pool.clear();
        self.copies.clear();
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.buckets.fill((0, 0));
            self.generation = 1;
        }
    }

    #[inline]
    pub(super) fn hash(heap: usize, uav: bool, slots: &[u32]) -> u64 {
        let mut h = (heap as u64).rotate_left(21) ^ u64::from(uav);
        for &slot in slots {
            h = (h ^ u64::from(slot)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        h ^ (h >> 32)
    }

    pub(super) fn lookup(&self, hash: u64, heap: usize, uav: bool, slots: &[u32]) -> Option<u32> {
        if self.copies.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut i = hash as usize & mask;
        while self.buckets[i].0 == self.generation {
            let idx = self.buckets[i].1;
            let c = self.copies[idx];
            if c.hash == hash && c.heap == heap && c.uav == uav && c.len == slots.len()
                && self.pool[c.offset..c.offset + c.len] == *slots
            {
                return Some(c.first);
            }
            i = (i + 1) & mask;
        }
        static SUBRANGES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if slots.is_empty() || self.copies.len() > 32
            || !*SUBRANGES.get_or_init(|| opt_flag("LARP_BUNDLE_SUBRANGES"))
        {
            return None;
        }
        self.copies.iter().filter_map(|c| {
            if c.heap != heap || c.uav != uav || c.len <= slots.len() {
                return None;
            }
            let at = self.pool[c.offset..c.offset + c.len].windows(slots.len()).position(|part| part == slots)?;
            c.first.checked_add(at as u32)
        }).min()
    }

    pub(super) fn place(&mut self, idx: usize) {
        let mask = self.buckets.len() - 1;
        let mut i = self.copies[idx].hash as usize & mask;
        while self.buckets[i].0 == self.generation {
            i = (i + 1) & mask;
        }
        self.buckets[i] = (self.generation, idx);
    }

    pub(super) fn insert(&mut self, hash: u64, heap: usize, uav: bool, slots: &[u32], first: u32) {
        if self.copies.len() * 4 >= self.buckets.len() * 3 {
            self.generation = 1;
            self.buckets = vec![(0, 0); (self.buckets.len() * 2).max(256)];
            for i in 0..self.copies.len() {
                self.place(i);
            }
        }
        self.copies.push(BundleCopy { hash, heap, uav, first, offset: self.pool.len(), len: slots.len() });
        self.pool.extend_from_slice(slots);
        self.place(self.copies.len() - 1);
    }
}

pub(super) const BUNDLE_RECORDS: usize = 16;
pub(super) const BUNDLE_SETS: usize = 32;

#[derive(Clone, Default)]
pub(super) struct BundleRecordWay {
    pub(super) generation: u32,
    pub(super) plan: usize,
    // A plan address can be recycled. Check the actual register mapping too.
    pub(super) entries: [(u8, u8, u8, u32, u8); BUNDLE_RECORDS],
    pub(super) count: u8,
    pub(super) len: usize,
    pub(super) records: [[u64; 4]; BUNDLE_RECORDS],
    pub(super) first: u32,
    pub(super) shifts: u32,
}

#[derive(Clone, Default)]
pub(super) struct BundleRecordSet {
    pub(super) ways: [BundleRecordWay; 2],
    pub(super) mru: usize,
}

#[derive(Default)]
pub(super) struct BundleRecordCache {
    pub(super) scope: Option<PromotedStageEpoch>,
    pub(super) generation: u32,
    pub(super) sets: Option<Box<[BundleRecordSet]>>,
}

impl BundleRecordCache {
    pub(super) fn clear(&mut self) {
        self.scope = None;
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.sets = None;
            self.generation = 1;
        }
    }

    pub(super) fn sync(&mut self, scope: PromotedStageEpoch) {
        if self.scope != Some(scope) {
            self.clear();
            self.scope = Some(scope);
        }
    }

    pub(super) fn set(plan: usize, heap: usize, records: &[[u64; 4]]) -> usize {
        let mut hash = (plan as u64) ^ (heap as u64).rotate_left(17);
        for &[a, b, c, d] in records {
            hash = (hash ^ a ^ b.rotate_left(11) ^ c.rotate_left(23) ^ d.rotate_left(37))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        (hash >> (64 - BUNDLE_SETS.trailing_zeros())) as usize
    }

    pub(super) fn lookup(
        &mut self,
        idx: usize,
        bundle: &crate::pipeline::host::BundlePlan,
        records: &[[u64; 4]],
    ) -> Option<(u32, u32)> {
        let set = &mut self.sets.as_mut()?[idx];
        for (i, way) in set.ways.iter().enumerate() {
            if way.generation == self.generation && way.plan == std::ptr::from_ref(bundle) as usize
                && way.count == bundle.count && way.len == records.len()
                && way.records[..way.len] == *records && way.entries[..way.len] == *bundle.entries
            {
                set.mru = i;
                return Some((way.first, way.shifts));
            }
        }
        None
    }

    pub(super) fn insert(
        &mut self,
        idx: usize,
        bundle: &crate::pipeline::host::BundlePlan,
        records: &[[u64; 4]],
        first: u32,
        shifts: u32,
    ) {
        let sets = self.sets.get_or_insert_with(|| vec![BundleRecordSet::default(); BUNDLE_SETS].into_boxed_slice());
        let set = &mut sets[idx];
        set.mru = set.ways.iter().position(|w| w.generation != self.generation).unwrap_or(set.mru ^ 1);
        let way = &mut set.ways[set.mru];
        way.generation = self.generation;
        way.plan = std::ptr::from_ref(bundle) as usize;
        way.len = records.len();
        way.count = bundle.count;
        way.entries[..way.len].copy_from_slice(&bundle.entries);
        way.records[..way.len].copy_from_slice(records);
        way.first = first;
        way.shifts = shifts;
    }
}

pub(super) fn bundle_record_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(feature = "diagnostics") && *ON.get_or_init(|| opt_flag("LARP_BUNDLE_RECORD_CACHE"))
}

pub(super) fn resolve_bundle_entries(
    bundle: &crate::pipeline::host::BundlePlan,
    slots: &mut [u32],
    shifts_out: &mut u32,
    steady_out: &mut bool,
    mut resolve: impl FnMut(u8, u32, u8, &mut bool) -> Option<(u32, u32)>,
) -> bool {
    for &(at, shift_idx, table_slot, entry, encoded_shape) in &bundle.entries {
        let Some((slot, bias)) = resolve(table_slot, entry, encoded_shape, steady_out) else { return false };
        let Some(to) = slots.get_mut(usize::from(at)) else { return false };
        *to = slot;
        if shift_idx != 0xFF {
            *shifts_out |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
        }
    }
    true
}

/// The arguments one stage resolved, to be cached if every one was steady.
#[derive(Clone, Copy)]
pub(super) struct PendingStage {
    pub(super) epoch: PromotedStageEpoch,
    pub(super) tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
    pub(super) table_count: u8,
    pub(super) args: [PromotedStageArg; PROMOTED_STAGE_MAX_ARGS],
    pub(super) srv_table_len: u8,
    pub(super) total_len: u8,
    pub(super) all_steady: bool,
}

impl PendingStage {
    pub(super) fn new(
        epoch: PromotedStageEpoch,
        tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
        table_count: u8,
    ) -> Self {
        Self {
            epoch,
            tables,
            table_count,
            args: [PromotedStageArg::default(); PROMOTED_STAGE_MAX_ARGS],
            srv_table_len: 0,
            total_len: 0,
            all_steady: true,
        }
    }

    /// Record the next argument. SRV and table arguments precede the CBVs.
    #[inline]
    pub(super) fn push(&mut self, arg: PromotedStageArg, steady: bool) {
        self.all_steady &= steady;
        self.args[usize::from(self.total_len)] = arg;
        self.total_len += 1;
        if arg.kind != Arg::Cbv {
            self.srv_table_len = self.total_len;
        }
    }
}

pub(super) const PROMOTED_STAGE_SETS: usize = 64;
pub(super) const PROMOTED_STAGE_WAYS: usize = 2;
pub(super) const PROMOTED_STAGE_MAX_TABLES: usize = 4;
pub(super) const PROMOTED_STAGE_MAX_ARGS: usize = 24;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PromotedStageEpoch {
    pub(super) list_id: u64,
    pub(super) refresh_epoch: u64,
    pub(super) indirect_epoch: u64,
    pub(super) stage_seq: u64,
    pub(super) stage_moved: u64,
    pub(super) published: u64,
    pub(super) texture_writes: u64,
    pub(super) objects_emptied: u64,
    pub(super) live_serial: u64,
    pub(super) heap_key: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PromotedTableSnapshot {
    pub(super) slot: u8,
    pub(super) persistent: bool,
    pub(super) persistent_idx: u32,
    pub(super) table_addr: u64,
    /// Persistent tables have individual write epochs. Transient fills advance the cache generation.
    pub(super) version: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PromotedStageArg {
    pub(super) value: u64,
    pub(super) param: u32,
    pub(super) kind: Arg,
}

impl Default for PromotedStageArg {
    fn default() -> Self {
        Self { value: 0, param: 0, kind: Arg::Srv }
    }
}

#[derive(Clone, Default)]
pub(super) struct PromotedStageEntry {
    /// The cache's generations when it was made ([`PromotedStageCache`]).
    pub(super) persistent_gen: u64,
    pub(super) transient_gen: u64,
    /// One of its tables is a transient one (a ring fill can rewrite it).
    pub(super) uses_transient: bool,
    pub(super) promoted_srv_shifts: u32,
    pub(super) stage_ptr: usize,
    pub(super) pso_raw: usize,
    pub(super) compute: bool,
    pub(super) table_count: u8,
    pub(super) srv_table_len: u8,
    pub(super) total_len: u8,
    pub(super) tables: [PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES],
    pub(super) args: [PromotedStageArg; PROMOTED_STAGE_MAX_ARGS],
}

impl PromotedStageEntry {
    #[inline]
    pub(super) fn matches_tables(&self, roots: &[Root], table_slots: &[SlotTable]) -> bool {
        for snap in &self.tables[..usize::from(self.table_count)] {
            // Reject changed bindings before loading a persistent write counter.
            let i = usize::from(snap.slot);
            if !matches!(roots.get(i), Some(&Root::Table(addr)) if addr == snap.table_addr) {
                return false;
            }
            let Some(st) = table_slots.get(i) else { return false };
            if st.table != snap.table_addr {
                return false;
            }
            match st.described {
                Described::Transient(_) if !snap.persistent => {}
                Described::Persistent(idx) if snap.persistent && idx == snap.persistent_idx
                    && crate::tablefill::writes(idx) == snap.version => {}
                _ => return false,
            }
        }
        true
    }
}

/// Entries stand while their generations do: `persistent_gen` moves with the
/// epoch and on invalidation (every entry goes), `transient_gen` also when a
/// transient table is filled again (only entries that read a transient table
/// go: stages that read only the global blocks' persistent tables, checked by
/// their own write counts, stay across the ring's refills).
#[derive(Default)]
pub(super) struct PromotedStageCache {
    pub(super) epoch: PromotedStageEpoch,
    pub(super) persistent_gen: u64,
    pub(super) transient_gen: u64,
    pub(super) sets: Option<Box<[PromotedStageSet]>>,
}

#[derive(Clone, Default)]
pub(super) struct PromotedStageSet {
    pub(super) ways: [PromotedStageEntry; PROMOTED_STAGE_WAYS],
    // The other way is the eviction candidate. Never move a live entry.
    pub(super) mru: u8,
}

#[inline]
pub(super) fn promoted_stage_set(stage_ptr: usize) -> usize {
    const _: () = assert!(PROMOTED_STAGE_SETS.is_power_of_two());
    ((stage_ptr as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - PROMOTED_STAGE_SETS.trailing_zeros())) as usize
}

#[inline]
pub(super) fn snapshot_table_slot(roots: &[Root], table_slots: &[SlotTable], slot: u8) -> Option<PromotedTableSnapshot> {
    let idx = usize::from(slot);
    let &Root::Table(table_addr) = roots.get(idx)? else {
        return None;
    };
    let st = table_slots.get(idx)?;
    if st.table != table_addr {
        return None;
    }
    match st.described {
        Described::Transient(_) => Some(PromotedTableSnapshot {
            slot,
            persistent: false,
            persistent_idx: 0,
            table_addr,
            version: 0,
        }),
        Described::Persistent(i) => Some(PromotedTableSnapshot {
            slot,
            persistent: true,
            persistent_idx: i,
            table_addr,
            version: crate::tablefill::writes(i),
        }),
        Described::None => None,
    }
}

pub(super) fn collect_promoted_table_slots(
    stage: &crate::pipeline::host::Stage,
    roots: &[Root],
    table_slots: &[SlotTable],
) -> Option<([PromotedTableSnapshot; PROMOTED_STAGE_MAX_TABLES], u8)> {
    let mut out = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
    let mut count = 0usize;
    let mut add = |slot: u8| -> bool {
        for snap in &out[..count] {
            if snap.slot == slot {
                return true;
            }
        }
        if count >= PROMOTED_STAGE_MAX_TABLES {
            return false;
        }
        let Some(snap) = snapshot_table_slot(roots, table_slots, slot) else {
            return false;
        };
        out[count] = snap;
        count += 1;
        true
    };
    for &(_, table_slot, _, _, _) in &stage.promoted_srvs {
        if !add(table_slot) {
            return None;
        }
    }
    for &(_, table_slot, _, _, _) in &stage.promoted_table_srvs {
        if !add(table_slot) {
            return None;
        }
    }
    if let Some(bundle) = &stage.promoted_bundle {
        for &(_, _, table_slot, _, _) in &bundle.entries {
            if !add(table_slot) {
                return None;
            }
        }
    }
    for &(table_slot, _, _) in &stage.promoted_cbvs {
        if !add(table_slot) {
            return None;
        }
    }
    Some((out, count as u8))
}

pub(super) fn persistent_tables_unchanged(tables: &[PromotedTableSnapshot]) -> bool {
    tables
        .iter()
        .all(|snap| !snap.persistent || crate::tablefill::writes(snap.persistent_idx) == snap.version)
}

impl PromotedStageCache {
    /// Resolving even one earlier stage (or this stage's standing tables)
    /// can replace a staged view. Sample immediately before lookup.
    #[inline]
    pub(super) fn begin_stage(&mut self, mut epoch: PromotedStageEpoch) -> PromotedStageEpoch {
        epoch.stage_moved = crate::descriptor::stage::moved();
        epoch.published = crate::descriptor::stage::published();
        self.sync_epoch(epoch);
        epoch
    }

    #[inline]
    pub(super) fn sync_epoch(&mut self, epoch: PromotedStageEpoch) {
        if self.epoch != epoch || self.persistent_gen == 0 {
            self.epoch = epoch;
            self.bump_generation();
        }
    }

    /// A transient table was filled again: the entries that read one go
    /// (with `LARP_PROMOTED_SPLIT_GEN=0`, every entry).
    #[inline]
    pub(super) fn bump_transient(&mut self) {
        if !promoted_split_generations() {
            self.bump_generation();
            return;
        }
        self.transient_gen = self.transient_gen.wrapping_add(1);
        if self.transient_gen == 0 {
            // (Never in practice.) A wrapped count could meet an old entry's.
            self.bump_generation();
        }
    }

    #[inline]
    pub(super) fn invalidate(&mut self) {
        self.epoch = PromotedStageEpoch::default();
        self.bump_generation();
    }

    /// Every entry goes.
    #[inline]
    pub(super) fn bump_generation(&mut self) {
        self.transient_gen = self.transient_gen.wrapping_add(1);
        self.persistent_gen = self.persistent_gen.wrapping_add(1);
        if self.persistent_gen == 0 {
            self.persistent_gen = 1;
            if let Some(sets) = self.sets.as_mut() {
                for set in sets.iter_mut() {
                    for way in &mut set.ways {
                        way.persistent_gen = 0;
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn lookup(
        &mut self,
        stage_ptr: usize,
        pso_raw: usize,
        compute: bool,
        roots: &[Root],
        table_slots: &[SlotTable],
    ) -> Option<(usize, usize)> {
        let sets = self.sets.as_mut()?;
        let set_idx = promoted_stage_set(stage_ptr);
        let set = &mut sets[set_idx];
        let (persistent_gen, transient_gen) = (self.persistent_gen, self.transient_gen);
        let live = |entry: &PromotedStageEntry| {
            entry.persistent_gen == persistent_gen && (!entry.uses_transient || entry.transient_gen == transient_gen)
        };
        // A repeated stage usually hits the last way. Probe it first,
        // retaining every epoch, PSO and per-table validation.
        const _: () = assert!(PROMOTED_STAGE_WAYS == 2);
        let first = if fast_draw_bindings() { usize::from(set.mru) } else { 0 };
        for way_idx in [first, first ^ 1] {
            let entry = &set.ways[way_idx];
            if entry.stage_ptr == stage_ptr
                && entry.pso_raw == pso_raw
                && entry.compute == compute
                && live(entry)
                && entry.matches_tables(roots, table_slots)
            {
                if set.mru != way_idx as u8 {
                    set.mru = way_idx as u8;
                }
                return Some((set_idx, way_idx));
            }
        }
        None
    }

    #[inline]
    pub(super) fn entry(&self, set_idx: usize, way_idx: usize) -> &PromotedStageEntry {
        &self.sets.as_ref().expect("lookup hit guarantees sets")[set_idx].ways[way_idx]
    }

    /// Cache what a stage resolved, unless one of its arguments was not
    /// steady or something the snapshot depends on changed while resolving.
    /// Returns whether an entry was inserted.
    pub(super) fn finish(
        &mut self,
        pending: &PendingStage,
        promoted_srv_shifts: u32,
        stage_ptr: usize,
        pso_raw: usize,
        compute: bool,
        now: PromotedStageEpoch,
    ) -> bool {
        let tables = &pending.tables[..usize::from(pending.table_count)];
        if !pending.all_steady
            || now != pending.epoch
            || !persistent_tables_unchanged(tables)
        {
            return false;
        }
        self.sync_epoch(pending.epoch);
        let sets = self.sets.get_or_insert_with(|| {
            vec![PromotedStageSet::default(); PROMOTED_STAGE_SETS].into_boxed_slice()
        });
        let set = &mut sets[promoted_stage_set(stage_ptr)];
        let (persistent_gen, transient_gen) = (self.persistent_gen, self.transient_gen);
        let live = |entry: &PromotedStageEntry| {
            entry.persistent_gen == persistent_gen && (!entry.uses_transient || entry.transient_gen == transient_gen)
        };
        let mut vacant = None;
        let matching = set.ways.iter().enumerate().position(|(i, entry)| {
            if !live(entry) {
                vacant.get_or_insert(i);
                return false;
            }
            entry.stage_ptr == stage_ptr
                && entry.pso_raw == pso_raw
                && entry.compute == compute
                && entry.table_count == pending.table_count
                && entry.tables[..tables.len()] == *tables
        });
        let way_idx = matching
            .or(vacant)
            .unwrap_or_else(|| usize::from(set.mru ^ 1));
        let dst = &mut set.ways[way_idx];
        dst.persistent_gen = persistent_gen;
        dst.transient_gen = transient_gen;
        dst.uses_transient = tables.iter().any(|t| !t.persistent);
        dst.promoted_srv_shifts = promoted_srv_shifts;
        dst.stage_ptr = stage_ptr;
        dst.pso_raw = pso_raw;
        dst.compute = compute;
        dst.table_count = pending.table_count;
        dst.srv_table_len = pending.srv_table_len;
        dst.total_len = pending.total_len;
        // Only these prefixes are read on replay. Leave the old tails alone.
        dst.tables[..tables.len()].copy_from_slice(tables);
        let total = usize::from(pending.total_len);
        dst.args[..total].copy_from_slice(&pending.args[..total]);
        set.mru = way_idx as u8;
        true
    }
}

/// Read once. The legacy paths are useful for CPU comparisons on busy frames.
#[inline]
pub(super) fn fast_draw_bindings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_DRAW_FAST_BINDINGS"))
}

/// Whether a transient table's fill lets go only the cached stages that read
/// a transient table ([`PromotedStageCache::bump_transient`]): on unless
/// `LARP_PROMOTED_SPLIT_GEN` says `0`, `off`, `false` or `no`.
pub(super) fn promoted_split_generations() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_PROMOTED_SPLIT_GEN")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

pub(super) fn promoted_stage_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_PROMOTED_STAGE_CACHE"))
}

/// Epochs invalidate snapshots. Only writes to the bytes being copied
/// affect where a replacement snapshot can be read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PromotedSource {
    Cpu,
    Flight,
    Card,
}

impl PromotedSource {
    pub(super) fn shadow<T>(self, find: impl FnOnce() -> Lookup<T>) -> Lookup<T> {
        match self {
            Self::Cpu => Ok(None),
            // Flights include readbacks without a shadow. Submission orders
            // Step::Fill after they land. Preserve actual upload failures.
            Self::Flight => find(),
            // A same-list GpuWrite retains its shadow, but a wider view
            // may lack a covering copy. A CPU fill would precede the write.
            Self::Card => find()?.map(Some).ok_or(UploadUnavailable),
        }
    }
}

pub(super) fn promoted_source(
    address: usize,
    len: usize,
    same_list: bool,
    flights_write: impl FnOnce(usize, usize) -> bool,
) -> PromotedSource {
    if same_list {
        PromotedSource::Card
    } else if flights_write(address, address.saturating_add(len)) {
        PromotedSource::Flight
    } else {
        PromotedSource::Cpu
    }
}

pub(super) fn promoted_mirror_source(list: &HostList, address: u64, len: u64) -> PromotedSource {
    let (address, len) = (address as usize, len as usize);
    promoted_source(address, len, list.defers_gpu_write(address, len), |from, to| {
        crate::host::late() && crate::host::flights_write(from, to)
    })
}

/// A fixed offset can be inside the 64 KiB root window but outside this
/// draw's descriptor. The table metadata uses dwords, eight per entry.
pub(super) fn fixed_cbv_padding(reads: &[(u8, u32, u32, u32)], slot: u8, entry: u32, size: u32) -> Option<u64> {
    let dword = entry.checked_mul(8)?;
    let &(_, _, end, _) = reads.iter().find(|r| (r.0, r.1) == (slot, dword))?;
    (end > size && end <= 0x1_0000).then(|| u64::from(end).next_multiple_of(256))
}

#[test]
pub(super) fn promoted_cbv_padding_follows_the_bound_view_and_fixed_read_end() {
    let reads = [(1, 16, 16, 0), (2, 8, 256, 0), (2, 16, 260, 0), (2, 24, 65536, 0)];
    assert_eq!(fixed_cbv_padding(&reads, 2, 2, 256), Some(512));
    assert_eq!(fixed_cbv_padding(&reads, 2, 2, 260), None);
    assert_eq!(fixed_cbv_padding(&reads, 2, 1, 16), Some(256));
    assert_eq!(fixed_cbv_padding(&reads, 1, 2, 16), None);
    assert_eq!(fixed_cbv_padding(&reads, 2, 3, 32), Some(65536));
    assert_eq!(fixed_cbv_padding(&reads, 2, 4, 32), None);
    assert_eq!(fixed_cbv_padding(&reads, 2, u32::MAX, 16), None);
}

#[test]
pub(super) fn descriptor_tails_are_disjoint_and_heap_local() {
    let mut slots = SingleSlots { heap: 7, remaining: 20..28 };
    assert_eq!(slots.run(3, 2), None);
    assert_eq!(slots.run(7, 9), None);
    assert_eq!(slots.run(7, 6), Some(20));
    assert_eq!(slots.take(7), Some(26));
    assert_eq!(slots.run(7, 2), None);
    assert_eq!(slots.run(7, 1), Some(27));
    assert_eq!(slots.take(7), None);
}

impl SingleSlots {
    pub(super) fn run(&mut self, heap: usize, n: u32) -> Option<u32> {
        if self.heap != heap || n == 0 || self.remaining.len() < n as usize {
            return None;
        }
        let first = self.remaining.start;
        self.remaining.start += n;
        Some(first)
    }

    pub(super) fn take(&mut self, heap: usize) -> Option<u32> {
        if self.heap != heap {
            *self = Self::default();
            return None;
        }
        self.remaining.next()
    }
}

/// Minimum and maximum `u32` word counts reserved per [`PlaceSlab`] refill
/// (1 KiB up to 8 KiB, exact multiples of 16 bytes and 256 bytes).
pub(super) const PLACE_SLAB_MIN_WORDS: usize = 256;
pub(super) const PLACE_SLAB_MAX_WORDS: usize = 2048;

pub(super) enum PlaceRequest {
    Table(usize),
    // A new slab could leave too little room for the remaining tables
    // in this chunk. Use an existing slab or reserve the exact size.
    Converge(usize),
}

/// Small per-list sub-allocator for [`State::place`]: carves 16-byte-aligned
/// word slices from a chunk-local slab reserved from `HostList::scratch_words`.
/// Eliminates per-call `HostList::scratch` mutex locks, prevents 256-byte
/// interleaving gaps against `scratch_view`, and keeps table lists packed in
/// one chunk to avoid cross-chunk copies.
#[derive(Clone, Copy)]
pub(super) struct PlaceSlab {
    /// Host list ID (`HostList::id`) owning `chunk` and `latest_chunk`.
    pub(super) list: u64,
    /// Chunk holding the active slab (`0` if none).
    pub(super) chunk: usize,
    /// Most recent chunk returned by `HostList::scratch_words` on `list`.
    pub(super) latest_chunk: usize,
    /// Current 16-byte-aligned byte offset within `chunk`.
    pub(super) offset: u64,
    /// Mapped CPU pointer at `offset` within `chunk`.
    pub(super) ptr: *mut u32,
    /// Remaining `u32` words in the active slab (always a multiple of 4).
    pub(super) rem: usize,
    /// Number of slabs reserved on `list` so far (for geometric sizing).
    pub(super) refills: u32,
}

impl Default for PlaceSlab {
    fn default() -> Self {
        Self {
            list: 0,
            chunk: 0,
            latest_chunk: 0,
            offset: 0,
            ptr: std::ptr::null_mut(),
            rem: 0,
            refills: 0,
        }
    }
}

// SAFETY: `ptr` points into the current `HostList`'s mapped upload scratch
// chunk, which remains mapped until `HostList::clear`/`Drop` (never while
// `State` records or translates into `list`). `list` ID guards against stale
// reuse across cuts or resets, and `clear()`/`tables_done()`/`replay()` reset
// the slab explicitly.
unsafe impl Send for PlaceSlab {}

impl PlaceSlab {
    #[inline]
    pub(super) fn align_words(n: usize) -> Option<usize> {
        n.max(1).checked_next_multiple_of(4)
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Drops any remaining tail in the active slab while keeping `list`,
    /// `refills`, and `latest_chunk` intact (used before cross-chunk copies
    /// when `target` is already on a newer chunk).
    #[inline]
    pub(super) fn retire(&mut self) {
        self.chunk = 0;
        self.offset = 0;
        self.rem = 0;
        self.ptr = std::ptr::null_mut();
    }

    #[inline]
    pub(super) fn has_room(&self, list: u64, aligned: usize) -> bool {
        self.list == list && self.chunk != 0 && self.rem >= aligned
    }

    #[inline]
    pub(super) fn next_slab_words(&self, list: u64) -> usize {
        let refills = if self.list == list { self.refills } else { 0 };
        (PLACE_SLAB_MIN_WORDS << refills.min(3)).min(PLACE_SLAB_MAX_WORDS)
    }

    #[inline]
    pub(super) fn active_for(&self, list: u64) -> (usize, usize, usize) {
        if self.list == list {
            (self.chunk, self.rem, self.latest_chunk)
        } else {
            (0, 0, 0)
        }
    }

    #[inline]
    pub(super) fn take_unchecked(&mut self, aligned: usize) -> (usize, u64, *mut u32) {
        debug_assert!(self.rem >= aligned);
        debug_assert!(aligned.is_multiple_of(4));
        let chunk = self.chunk;
        let offset = self.offset;
        let ptr = self.ptr;
        // SAFETY: `self.ptr` points into a live mapped region with at least
        // `self.rem >= aligned` `u32` words remaining.
        self.ptr = unsafe { ptr.add(aligned) };
        self.offset += aligned as u64 * 4;
        self.rem -= aligned;
        (chunk, offset, ptr)
    }

    #[inline]
    pub(super) fn install(&mut self, list: u64, chunk: usize, offset: u64, ptr: *mut u32, slab_words: usize, used_words: usize) {
        debug_assert!(used_words <= slab_words);
        debug_assert!(offset.is_multiple_of(16));
        debug_assert!(used_words.is_multiple_of(4));
        debug_assert!(slab_words.is_multiple_of(4));
        let refills = if self.list == list { self.refills.saturating_add(1) } else { 1 };
        let rem = slab_words - used_words;
        // SAFETY: `ptr` points to a contiguous mapped region of `slab_words`
        // `u32` words (`used_words <= slab_words`).
        let next_ptr = unsafe { ptr.add(used_words) };
        self.list = list;
        self.chunk = chunk;
        self.latest_chunk = chunk;
        self.offset = offset + used_words as u64 * 4;
        self.ptr = next_ptr;
        self.rem = rem;
        self.refills = refills;
    }

    #[inline]
    pub(super) fn note_direct(&mut self, list: u64, chunk: usize) {
        if self.list != list {
            self.clear();
            self.list = list;
        }
        self.latest_chunk = chunk;
    }

    /// Core placement decision shared by [`State::place`] and CPU-only tests:
    /// tries the active slab when `(heap_key, chunk)` already has a view, else
    /// requests a geometric slab (with fallback to exact `n` on OOM) or direct
    /// allocation for oversized requests, ensures the view exists, and updates
    /// slab state.
    pub(super) fn place_with<B>(
        &mut self,
        list: u64,
        request: PlaceRequest,
        mut alloc: impl FnMut(usize) -> Option<(B, usize, u64, *mut u32)>,
        mut view: impl FnMut(usize, Option<&B>) -> Option<()>,
    ) -> Option<(usize, u64, *mut u32)> {
        let (n, can_refill) = match request {
            PlaceRequest::Table(n) => (n, true),
            PlaceRequest::Converge(n) => (n, false),
        };
        let aligned = Self::align_words(n);
        if let Some(aligned) = aligned
            && self.has_room(list, aligned)
            && view(self.chunk, None).is_some()
        {
            return Some(self.take_unchecked(aligned));
        }
        let slab_words = self.next_slab_words(list);
        let use_slab = can_refill && aligned.is_some_and(|w| w <= slab_words / 2);
        let (allocated_words, (buffer, chunk, offset, ptr)) = if use_slab {
            if let Some(got) = alloc(slab_words) {
                (slab_words, got)
            } else {
                (0, alloc(n)?)
            }
        } else {
            (0, alloc(n)?)
        };
        view(chunk, Some(&buffer))?;
        if allocated_words != 0 {
            let aligned = aligned.unwrap();
            self.install(list, chunk, offset, ptr, allocated_words, aligned);
        } else {
            self.note_direct(list, chunk);
        }
        Some((chunk, offset, ptr))
    }
}

/// Picks the initial target chunk for converging a multi-chunk stage's table
/// lists into one scratch chunk with minimal copies and rounds:
/// 1. If the active slab chunk is already used by `starts`, has a view for this
///    heap, and fits all away words in one zero-lock round, target it.
/// 2. Else if the most recent `scratch_words` chunk (`latest_chunk`) is known,
///    target it: `HostList::scratch_words` advances strictly forward across
///    chunks, so targeting `latest_chunk` avoids copying tables already there
///    and converges older multi-chunk sets directly into `latest_chunk` in one
///    round without retiring an active slab on `latest_chunk`.
/// 3. Else prefer a `Source::Own` chunk when present, falling back to the chunk
///    holding the most words in `starts`.
pub(super) fn choose_target_chunk(
    starts: &[Placed],
    has_own: bool,
    slab_chunk: usize,
    slab_rem: usize,
    slab_viewed: bool,
    latest_chunk: usize,
) -> usize {
    if starts.len() <= 1 || starts.iter().all(|p| p.chunk == starts[0].chunk) {
        return starts[0].chunk;
    }
    if slab_chunk != 0
        && slab_rem > 0
        && slab_viewed
        && starts.iter().any(|p| p.chunk == slab_chunk)
    {
        let away: usize = starts.iter().filter(|p| p.chunk != slab_chunk).map(|p| p.len).sum();
        if PlaceSlab::align_words(away).is_some_and(|w| w <= slab_rem) {
            return slab_chunk;
        }
    }
    if latest_chunk != 0 {
        return latest_chunk;
    }
    if has_own
        && let Some(own) = starts.iter().find(|p| matches!(p.source, Source::Own(_)))
    {
        return own.chunk;
    }
    let mut best_chunk = starts[0].chunk;
    let mut best_words = 0usize;
    for p in starts {
        let total: usize = starts.iter().filter(|q| q.chunk == p.chunk).map(|q| q.len).sum();
        if total > best_words {
            best_words = total;
            best_chunk = p.chunk;
        }
    }
    best_chunk
}
