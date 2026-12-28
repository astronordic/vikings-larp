//! Slots that wait for their buffer's memory, and those that follow a copy.

use super::*;

/// Whether a making of a title slot may skip writing its null: the slot
/// was made null last ([`HostHeap::make_from`] keyed it 0) with the same
/// kind, and nothing wrote it since ([`HostHeap::write_cpu`]).
pub(super) fn elides_null(wanted: u8, was: u8, prev_made: u64, again: bool) -> bool {
    wanted != NULL_KIND_OTHER && was == wanted && prev_made == 0 && !again
}

// Title slots left unmade while their texture pages in: a slot whose
// texture's `crate::residency::settle` timed out reads its neutral view
// and is made (`retry_paging_slots`) once the paging fence signals,
// instead of staying missing until the title rewrites it. Adapted from
// larp-more-better v0.6.1 (`descriptor/host.rs` `PAGING_SLOTS`,
// GPL-3.0-or-later).

/// A host heap ([`HostHeap::paging_id`]) and title slot.
pub(super) type PagingKey = (u64, u32);

pub(super) struct PagingSlot<F> {
    /// Which queueing this is: a retry takes only its own.
    pub(super) ticket: u64,
    /// The title's handle of the slot.
    pub(super) handle: u64,
    pub(super) fence: F,
}

/// The slots waiting, by heap and slot (`F`: the paging fence).
pub(super) struct PagingSlots<F> {
    pub(super) map: std::collections::HashMap<PagingKey, PagingSlot<F>>,
    pub(super) next: u64,
}

impl<F> Default for PagingSlots<F> {
    fn default() -> Self {
        Self { map: Default::default(), next: 1 }
    }
}

impl<F> PagingSlots<F> {
    /// Queues `key` (again), replacing an earlier wait; its ticket.
    pub(super) fn queue(&mut self, key: PagingKey, handle: u64, fence: F) -> u64 {
        let ticket = self.next;
        self.next += 1;
        self.map.insert(key, PagingSlot { ticket, handle, fence });
        ticket
    }

    /// Removes `key`'s entry if `ticket` is still its own (`None`: any).
    pub(super) fn remove(&mut self, key: PagingKey, ticket: Option<u64>) -> bool {
        if self.map.get(&key).is_none_or(|slot| ticket.is_some_and(|t| t != slot.ticket)) {
            return false;
        }
        self.map.remove(&key);
        true
    }

    /// Drops every slot of host heap `paging_id`.
    pub(super) fn forget(&mut self, paging_id: u64) {
        self.map.retain(|&(id, _), _| id != paging_id);
    }

    /// The slots whose fence no longer waits: key, ticket, handle, status.
    pub(super) fn settled(
        &self,
        status: impl Fn(&F) -> crate::residency::Publication,
    ) -> Vec<(PagingKey, u64, u64, crate::residency::Publication)> {
        self.map
            .iter()
            .filter_map(|(&key, slot)| {
                let now = status(&slot.fence);
                (now != crate::residency::Publication::Waiting).then_some((key, slot.ticket, slot.handle, now))
            })
            .collect()
    }
}

pub(super) static PAGING_SLOTS: Mutex<Option<PagingSlots<crate::residency::PublicationFence>>> = Mutex::new(None);
/// Entries of [`PAGING_SLOTS`]: 0 lets the drain and the makings go by
/// without its lock.
pub(super) static PAGING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Runs `f` on [`PAGING_SLOTS`] and publishes its count.
pub(super) fn with_paging_slots<R>(f: impl FnOnce(&mut PagingSlots<crate::residency::PublicationFence>) -> R) -> R {
    let mut slots = PAGING_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
    let slots = slots.get_or_insert_with(Default::default);
    let r = f(slots);
    PAGING_COUNT.store(slots.map.len(), std::sync::atomic::Ordering::Release);
    r
}

pub(super) fn queue_paging_slot(key: PagingKey, handle: u64, fence: crate::residency::PublicationFence) {
    with_paging_slots(|slots| slots.queue(key, handle, fence));
}

pub(super) fn remove_paging_slot(key: PagingKey, ticket: Option<u64>) -> bool {
    with_paging_slots(|slots| slots.remove(key, ticket))
}

pub(super) fn forget_paging_slots_of(paging_id: u64) {
    with_paging_slots(|slots| slots.forget(paging_id));
}

/// Whether any title slot waits for its texture's paging.
pub(crate) fn paging_slots_waiting() -> bool {
    PAGING_COUNT.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// Per submission's drain: the title slots whose texture's paging has
/// finished are made from their record now (a lost device drops them).
pub(crate) fn retry_paging_slots() {
    use crate::residency::Publication;
    let settled = with_paging_slots(|slots| slots.settled(crate::residency::PublicationFence::status));
    for ((id, index), ticket, handle, status) in settled {
        // Taken out first: the making queues the slot again if another
        // texture of its record is still paging in.
        if remove_paging_slot((id, index), Some(ticket)) && status == Publication::Ready {
            super::super::remake_paging_slot(id, index, handle);
        }
    }
}

/// The wait of a title slot whose memory another host copy answers for now,
/// before the slot is made again ([`HostHeap::follow_copy`]): until no list
/// runs any more that was recorded before the pass that first brought the
/// other copy up to date. Such a list could read the slot, and with it
/// bytes the copy does not hold yet.
#[derive(Clone, Copy)]
pub(super) struct Follow {
    /// The copy the slot waits for (`crate::shadow::Shadow::id`).
    pub(super) copy: u64,
    /// The frame a heap pass last found it waiting in.
    pub(super) seen: u64,
    /// From this frame on those lists have been sent.
    pub(super) sent: u64,
    /// The last submission started by then.
    pub(super) until: Option<u64>,
}

/// The title slots in that wait, by heap and slot.
pub(super) struct Following {
    pub(super) waits: std::collections::BTreeMap<PagingKey, Follow>,
    /// The frame waits no pass asks about were last dropped in.
    pub(super) swept: u64,
}

pub(super) static FOLLOWING: Mutex<Following> = Mutex::new(Following::new());

/// Frames after which a wait no heap pass asked about is dropped: the title
/// wrote the slot's record meanwhile, or let the heap go.
pub(super) const FOLLOW_FORGET: u64 = 8;

/// `LARP_HEAP_SLOT_FOLLOW` (on unless `0`, `off`, `false` or `no`): a buffer
/// view's slot is made again when its memory gets another host copy
/// ([`HostHeap::follow_copy`]). Read once.
pub(super) fn slots_follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::abtest::pick("LARP_HEAP_SLOT_FOLLOW", *ON.get_or_init(|| crate::optimization("LARP_HEAP_SLOT_FOLLOW")))
}

impl Following {
    pub(super) const fn new() -> Self {
        Self { waits: std::collections::BTreeMap::new(), swept: 0 }
    }

    /// Whether the wait of slot `key` for the copy `copy` is over at `frame`,
    /// with the swap chain's `buffers` and the submissions started and
    /// finished (`crate::host::submissions`). As a piece's storage waits
    /// (`crate::pieces`): the lists recorded a frame or two earlier are sent
    /// first, then what was sent by then finishes. Another copy than the one
    /// it waited for begins the wait anew.
    pub(super) fn due(&mut self, key: PagingKey, copy: u64, frame: u64, buffers: u64, (started, finished): (u64, u64)) -> bool {
        if self.swept != frame {
            self.swept = frame;
            self.waits.retain(|_, wait| frame.saturating_sub(wait.seen) <= FOLLOW_FORGET);
        }
        let anew = Follow { copy, seen: frame, sent: frame.saturating_add(buffers.max(3)), until: None };
        let wait = self.waits.entry(key).or_insert(anew);
        if wait.copy != copy {
            *wait = anew;
        }
        wait.seen = frame;
        let due = frame >= wait.sent && *wait.until.get_or_insert(started) <= finished;
        if due {
            self.waits.remove(&key);
        }
        due
    }
}

/// Title slot `index` was made again and shows the copy of `[address,
/// address + len)` now (`empty`: it showed nothing before). Counted, and
/// said at 1, 2, 4, 8 ...: without it a shader that picks the slot would have
/// read old bytes until the title wrote the record again. (Whether one still
/// picks it is not known here: the title may have let go of the memory.)
#[cold]
pub(super) fn followed(index: u32, address: u64, len: u64, empty: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(
            n,
            slot = index,
            address = format_args!("{address:#x}"),
            len,
            empty,
            "buffer views picked by index: the memory of a slot's view had another host copy than the one the slot \
             showed, made again (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// The title slot making on this thread ([`HostHeap::make_from`]) and
/// whether a texture of it is still paging in ([`settle_view`]).
#[derive(Default)]
pub(super) enum Capture {
    /// Not making a title slot: a view no sent list reads.
    #[default]
    Off,
    Armed,
    Blocked(Option<crate::residency::PublicationFence>),
}

thread_local! {
    pub(super) static PAGING_CAPTURE: std::cell::Cell<Capture> = const { std::cell::Cell::new(Capture::Off) };
}

/// Arms [`PAGING_CAPTURE`] over one title slot's making.
pub(super) struct PagingCapture(pub(super) Option<Capture>);

impl PagingCapture {
    pub(super) fn arm() -> Self {
        Self(Some(PAGING_CAPTURE.replace(Capture::Armed)))
    }

    /// `Some(fence)`: a texture of the view was still paging in, so the
    /// slot must not count as made (the fence `None`: the device is lost).
    pub(super) fn finish(mut self) -> Option<Option<crate::residency::PublicationFence>> {
        let before = self.0.take().unwrap_or_default();
        match PAGING_CAPTURE.replace(before) {
            Capture::Blocked(fence) => Some(fence),
            Capture::Armed | Capture::Off => None,
        }
    }
}

impl Drop for PagingCapture {
    fn drop(&mut self) {
        if let Some(before) = self.0.take() {
            PAGING_CAPTURE.set(before);
        }
    }
}

/// Before a view of `texture` is written: waits, bounded, for its paging
/// (`crate::residency::settle`). In a title slot's making a timeout leaves
/// the view unmade (`false`) and the slot to [`retry_paging_slots`]; any
/// other view is written, the lists that read it go behind the paging.
pub(super) fn settle_view(texture: &ID3D12Resource) -> bool {
    let title_slot = PAGING_CAPTURE.with(|c| {
        let now = c.take();
        let armed = !matches!(now, Capture::Off);
        c.set(now);
        armed
    });
    match crate::residency::settle(texture, title_slot) {
        Ok(()) => true,
        Err(fence) if title_slot => {
            PAGING_CAPTURE.set(Capture::Blocked(fence));
            false
        }
        Err(_) => true,
    }
}

/// Lock-free atomic bitset of title descriptor slots (`HostHeap::buffers`).
pub(super) struct AtomicSlotSet {
    pub(super) bits: Box<[std::sync::atomic::AtomicU64]>,
    pub(super) len: u32,
}

impl AtomicSlotSet {
    pub(super) fn new(len: u32) -> Self {
        let words = (len as usize).div_ceil(64);
        Self {
            bits: (0..words).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            len,
        }
    }

    #[inline]
    pub(super) fn insert(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_or(mask, std::sync::atomic::Ordering::AcqRel) & mask) == 0
    }

    #[inline]
    pub(super) fn remove(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].fetch_and(!mask, std::sync::atomic::Ordering::AcqRel) & mask) != 0
    }

    #[inline]
    pub(super) fn contains(&self, index: u32) -> bool {
        if index >= self.len {
            return false;
        }
        let mask = 1u64 << (index & 63);
        (self.bits[(index >> 6) as usize].load(std::sync::atomic::Ordering::Acquire) & mask) != 0
    }

    pub(super) fn collect_all(&self) -> Vec<u32> {
        let mut out = Vec::new();
        for (w, word) in self.bits.iter().enumerate() {
            let bits = word.load(std::sync::atomic::Ordering::Acquire);
            if bits == 0 {
                continue;
            }
            append_slots(&mut out, w, bits);
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    pub(super) fn collect_from(&self, from: u32, most: usize) -> Vec<u32> {
        if from >= self.len || most == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(most.min(64));
        let start_word = (from >> 6) as usize;
        let first_mask = !0u64 << (from & 63);
        for (offset, word) in self.bits[start_word..].iter().enumerate() {
            let mut bits = word.load(std::sync::atomic::Ordering::Acquire);
            if offset == 0 {
                bits &= first_mask;
            }
            if bits == 0 {
                continue;
            }
            let base = ((start_word + offset) as u32) << 6;
            while bits != 0 {
                let b = bits.trailing_zeros();
                bits &= bits - 1;
                out.push(base + b);
                if out.len() == most {
                    return out;
                }
            }
        }
        out
    }

    #[cfg(any(feature = "diagnostics", test))]
    pub(super) fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|w| w.load(std::sync::atomic::Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.bits.iter().all(|w| w.load(std::sync::atomic::Ordering::Acquire) == 0)
    }
}
