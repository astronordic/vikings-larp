//! Buffer changes queued for the slots that show them.

use super::*;

/// The slots of `held` published (`ready`) as made from a view that has
/// `ended` (index and generation), each with its key.
pub(super) fn holding_ended(
    held: &AtomicSlotSet,
    ready: &[std::sync::atomic::AtomicU64],
    ended: impl Fn(u32, u32) -> bool,
) -> Vec<(u32, u64)> {
    held.collect_all()
        .into_iter()
        .filter_map(|index| {
            let key = ready.get(index as usize)?.load(std::sync::atomic::Ordering::Acquire);
            (key != 0 && ended(key as u32, (key >> 32) as u32)).then_some((index, key))
        })
        .collect()
}

/// A fully dirty word is common after a sequential table update. Reserve
/// and write its 64 indices in one go. Keep sparse words proportional to
/// the number of changed slots and never round up the final partial word.
#[inline]
pub(super) fn append_slots(out: &mut Vec<u32>, word: usize, mut bits: u64) {
    let base = (word as u32) << 6;
    if bits == u64::MAX {
        out.extend((0..64).map(|i| base + i));
        return;
    }
    while bits != 0 {
        out.push(base + bits.trailing_zeros());
        bits &= bits - 1;
    }
}

/// Lock-free 2-level atomic change bitset (`HostHeap::changed`).
///
/// Writers set the leaf bit first (`SeqCst`) and then ensure the coarse
/// summary bit is set; drainers clear the summary word first (`SeqCst`) and
/// then swap each flagged leaf word (`SeqCst`). By `SeqCst` total order, any
/// leaf write that lands after a drainer's leaf swap sees either the cleared
/// summary bit (and re-sets it) or a concurrent writer's fresh summary bit, so
/// no change can ever be lost.
pub(super) struct AtomicChangeSet {
    pub(super) bits: Box<[std::sync::atomic::AtomicU64]>,
    pub(super) summary: Box<[std::sync::atomic::AtomicU64]>,
    pub(super) len: u32,
}

impl AtomicChangeSet {
    pub(super) fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        let summary_words = words.div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            summary: (0..summary_words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    pub(super) fn insert(&self, index: u32) {
        use std::sync::atomic::Ordering;
        if index >= self.len {
            return;
        }
        let word = (index >> 6) as usize;
        let mask = 1u64 << (index & 63);
        self.bits[word].fetch_or(mask, Ordering::SeqCst);
        let sw = word >> 6;
        let smask = 1u64 << (word & 63);
        if self.summary[sw].load(Ordering::SeqCst) & smask == 0 {
            self.summary[sw].fetch_or(smask, Ordering::SeqCst);
        }
    }

    #[cfg(any(feature = "diagnostics", test))]
    #[inline]
    pub(super) fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    pub(super) fn drain(&self) -> Vec<u32> {
        use std::sync::atomic::Ordering;
        let mut out = Vec::new();
        for (sw, summary_word) in self.summary.iter().enumerate() {
            if summary_word.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut sm = summary_word.swap(0, Ordering::SeqCst);
            let word_base = sw << 6;
            while sm != 0 {
                let bit = sm.trailing_zeros() as usize;
                sm &= sm - 1;
                let word_idx = word_base + bit;
                let bits = self.bits[word_idx].swap(0, Ordering::SeqCst);
                append_slots(&mut out, word_idx, bits);
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}

/// `buffer` names the maker of a live buffer, or is None for a removal.
/// The heap pass updates this very pick from the view it just made. Skip
/// only its own insertion: a title write may already have queued the same
/// slot since the pass took the changes. Adapted from iceboerg00/larp-amd
/// 9fc9808c (larp-amd-refined d7f9d664, GPL-3.0), scoped to the producer.
pub(super) fn queue_buffer_change(changed: &AtomicChangeSet, index: u32, buffer: Option<By>) {
    if buffer != Some(By::HeapPass) {
        changed.insert(index);
    }
}

/// Replaces `kept[index]` with `resource`. When `title_bits` is supplied
/// (title slots `index < count`, never touched by dynamic `release`), a
/// `None -> None` transition returns immediately without locking `kept[index]`,
/// and `title_bits` is only mutated when occupancy flips.
pub(super) fn replace_kept_slot<T>(
    kept_slots: &[Mutex<Option<T>>],
    title_bits: Option<&AtomicSlotSet>,
    index: u32,
    resource: Option<T>,
    same: impl FnOnce(&T, &T) -> bool,
    mark_dynamic: impl FnOnce(bool),
) -> Option<T> {
    let has = resource.is_some();
    if !has && title_bits.is_some_and(|bits| !bits.contains(index)) {
        return None;
    }
    let Some(slot) = kept_slots.get(index as usize) else {
        return None;
    };
    let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
    // A mip range can change without replacing the resource. The existing
    // reference already protects every reader of this slot (a slab's other
    // slice is another resource: its lease differs).
    if let (Some(old), Some(new)) = (&*kept, &resource)
        && same(old, new)
    {
        if title_bits.is_none() {
            mark_dynamic(true);
        }
        return None;
    }
    let had = kept.is_some();
    let old = std::mem::replace(&mut *kept, resource);
    if let Some(bits) = title_bits {
        if had != has {
            if has {
                bits.insert(index);
            } else {
                bits.remove(index);
            }
        }
    } else {
        mark_dynamic(has);
    }
    drop(kept);
    old
}

/// The title slots each published key of a view heap ([`HostHeap::made_ready`],
/// `generation << 32 | view index`) was made in (`LARP_ENDED_VIEW_SWEEP`,
/// default on; adapted from larp-more-better v0.6.3's O(ended) sweep,
/// GPL-3.0-or-later): a sweep of the slots of views that ended
/// ([`HostHeap::unmake_reset_views`]) looks up the ended keys instead of
/// reading all of the heap's million slots under the submission lock.
///
/// Slots are added before their key is published and never taken out when
/// it is replaced: a sweep checks each slot's key again under its lock, as
/// the whole-heap sweep does. A shard whose map has grown past its bound
/// drops the slots that no longer show the key they are listed under.
pub(super) struct ReadySlots {
    pub(super) shards: Box<[Mutex<ReadyShard>]>,
}

/// One shard of [`ReadySlots`]: listed slots by key, and the size past
/// which it is pruned next.
pub(super) struct ReadyShard {
    pub(super) by_key: crate::host::FastMap<u64, ReadyList>,
    pub(super) listed: usize,
    pub(super) prune_at: usize,
}

/// The slots listed under a key: almost always one.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum ReadyList {
    One(u32),
    Many(Vec<u32>),
}

pub(super) const READY_SHARDS: usize = 256;
/// The fewest slots a shard lists before its first pruning.
pub(super) const READY_PRUNE_MIN: usize = 1024;

impl ReadySlots {
    pub(super) fn new() -> Self {
        Self {
            shards: (0..READY_SHARDS)
                .map(|_| Mutex::new(ReadyShard { by_key: Default::default(), listed: 0, prune_at: READY_PRUNE_MIN }))
                .collect(),
        }
    }

    pub(super) fn shard(&self, key: u64) -> std::sync::MutexGuard<'_, ReadyShard> {
        // The view index's low bits: consecutive views spread over the shards.
        self.shards[key as usize % READY_SHARDS].lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Slot `index` is about to show `key`. `shows`: what a slot shows now,
    /// for pruning.
    pub(super) fn note(&self, key: u64, index: u32, shows: impl Fn(u32) -> u64) {
        let mut shard = self.shard(key);
        let added = match shard.by_key.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(ReadyList::One(index));
                true
            }
            std::collections::hash_map::Entry::Occupied(mut o) => match o.get_mut() {
                ReadyList::One(at) if *at == index => false,
                ReadyList::One(at) => {
                    let first = *at;
                    *o.get_mut() = ReadyList::Many(vec![first, index]);
                    true
                }
                ReadyList::Many(slots) if slots.contains(&index) => false,
                ReadyList::Many(slots) => {
                    slots.push(index);
                    true
                }
            },
        };
        if added {
            shard.listed += 1;
            if shard.listed > shard.prune_at {
                shard.prune(key, &shows);
            }
        }
    }

    /// The slots listed under `key`, each with the key.
    pub(super) fn slots_of(&self, key: u64, out: &mut Vec<(u32, u64)>) {
        match self.shard(key).by_key.get(&key) {
            Some(ReadyList::One(at)) => out.push((*at, key)),
            Some(ReadyList::Many(slots)) => out.extend(slots.iter().map(|&at| (at, key))),
            None => {}
        }
    }
}

impl ReadyShard {
    /// Drops the slots that show another key than the one they are listed
    /// under, keeping `keep` (being published) whatever its slot shows now.
    pub(super) fn prune(&mut self, keep: u64, shows: &impl Fn(u32) -> u64) {
        let mut listed = 0;
        self.by_key.retain(|&key, list| {
            if key == keep {
                listed += match list {
                    ReadyList::One(_) => 1,
                    ReadyList::Many(slots) => slots.len(),
                };
                return true;
            }
            match list {
                ReadyList::One(at) => {
                    let alive = shows(*at) == key;
                    listed += usize::from(alive);
                    alive
                }
                ReadyList::Many(slots) => {
                    slots.retain(|&at| shows(at) == key);
                    listed += slots.len();
                    match slots.as_slice() {
                        [] => false,
                        [one] => {
                            *list = ReadyList::One(*one);
                            true
                        }
                        _ => true,
                    }
                }
            }
        });
        self.listed = listed;
        // Amortized: the shard grows to twice what is still shown first.
        self.prune_at = (2 * listed).max(READY_PRUNE_MIN);
    }
}

/// Commit under the slot lock after replacing the descriptor and its hold.
/// The writer cleared `ready` before touching either. A failed upload leaves
/// both keys clear, even when the same record was previously ready.
pub(super) fn publish_mirror_key(
    made: &mut crate::renderopt::MadeSlot<'_>,
    ready: &std::sync::atomic::AtomicU64,
    changed: &AtomicChangeSet,
    index: u32,
    publication: Result<u64, UploadUnavailable>,
) {
    let Ok(key) = publication else {
        made.set(0);
        // The pass took its batch before making any slots. Explicitly queue
        // this one for the next pass even when note_buffer skipped our write.
        queue_buffer_change(changed, index, None);
        return;
    };
    made.set(key);
    if key != 0 && key != REMADE_AWAY {
        ready.store(key, std::sync::atomic::Ordering::Release);
    }
}

/// Drains `changed` lock-free via its 2-level summary bitset.
pub(super) fn drain_buffer_changes(changed: &AtomicChangeSet) -> Vec<u32> {
    changed.drain()
}

/// Updates lock-free `buffers` membership for title slot `index` (serialized
/// by the caller's `self.made.lock(index)`) and notifies `changed`. When
/// `mirror` is active, both non-buffer-to-non-buffer and buffer-to-buffer
/// steady-state writes skip touching `buffers`.
pub(super) fn update_buffer_membership(
    buffers: &AtomicSlotSet,
    changed: &AtomicChangeSet,
    mirror: Option<&crate::renderopt::Mirror>,
    index: u32,
    is_buffer: bool,
    by: Option<By>,
) {
    if is_buffer {
        if mirror.map_or_else(|| !buffers.contains(index), |m| !m.is_buffer(index)) {
            buffers.insert(index);
            if let Some(mirror) = mirror {
                mirror.set_buffer(index, true);
            }
        }
        queue_buffer_change(changed, index, by);
        return;
    }
    if mirror.map_or_else(|| !buffers.contains(index), |m| !m.is_buffer(index)) {
        return;
    }
    let was = buffers.remove(index);
    if let Some(mirror) = mirror {
        mirror.set_buffer(index, false);
    }
    if was {
        queue_buffer_change(changed, index, None);
    }
}

/// Whether `view` is of a texture the title may fill itself: a texture it
/// placed in memory, or a texture object.
pub(crate) fn is_texture_view(view: &View) -> bool {
    match view {
        View::Placed(false, resource, _) => resource[0] != 1,
        View::Shader(r, _) => crate::resource::buffer_bytes(*r as crate::object::This).is_none(),
        _ => false,
    }
}
