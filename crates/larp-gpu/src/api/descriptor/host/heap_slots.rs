//! `HostHeap`: slots kept, unmade and let go.

use super::*;

/// Consecutive slots can be copied as one simple range. A wrap to zero
/// starts a new range even when it follows the largest possible index.
#[inline]
pub(super) fn consecutive_slots(slots: &[u32]) -> bool {
    slots.windows(2).all(|pair| pair[0].checked_add(1) == Some(pair[1]))
}

// Up to 1.5 KiB of source handles and sizes on the scattered path.
pub(super) const BUNDLE_RANGES: usize = 128;

/// Fill one D3D12 gather. The stack limit applies to source ranges, not
/// descriptors. Visit each consumed slot once for its shift and shape.
#[inline]
pub(super) fn bundle_batch(
    slots: &[u32],
    handles: &mut [D3D12_CPU_DESCRIPTOR_HANDLE; BUNDLE_RANGES],
    sizes: &mut [u32; BUNDLE_RANGES],
    at: impl Fn(u32) -> D3D12_CPU_DESCRIPTOR_HANDLE,
    mut metadata: impl FnMut(u32, u32),
) -> (usize, usize) {
    let mut ranges = 0;
    let mut next = None;
    for (i, &from) in slots.iter().enumerate() {
        if next == Some(from) {
            sizes[ranges - 1] += 1;
        } else {
            if ranges == handles.len() {
                return (i, ranges);
            }
            handles[ranges] = at(from);
            sizes[ranges] = 1;
            ranges += 1;
        }
        next = from.checked_add(1);
        metadata(i as u32, from);
    }
    (slots.len(), ranges)
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        self.dynamic_batch(n, n).map(|(first, _)| first)
    }

    /// Acquire one contiguous range, `preferred` slots or at least `n`.
    pub(crate) fn dynamic_batch(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        self.batch(n, preferred).or_else(|| self.refused(n))
    }

    /// [`HostHeap::dynamic_batch`] for a promoted bundle. With few slots left
    /// it takes exactly `n` of the lent ones, and those left go to single
    /// views, which fit nowhere else (`super::lent`).
    pub(crate) fn dynamic_bundle(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let low = matches!((&self.fast_pool, &self.lent), (Some(pool), Some(lent)) if lent.low(pool.free()));
        super::super::lent::bundle(low, || self.batch(n, preferred), || self.take_lent(n)).or_else(|| self.refused(n))
    }

    pub(super) fn take_lent(&self, n: u32) -> Option<(u32, u32)> {
        let at = self.lent.as_ref()?.take(n, || {
            let first = super::super::stage::lend(&self.heap, super::super::lent::LOAN);
            tracing::info!(
                slots = first.map_or(0, |_| super::super::lent::LOAN),
                staged_used = super::super::stage::handed_out(),
                "dynamic descriptor slots: few left, or LARP_DESC_LEND=always: the staged region lends slots to bundles"
            );
            first
        })?;
        Some((at, n))
    }

    /// No run of `n` slots is free: the bind that asked for it waits for some
    /// (`super::room`), or its draw is left out. Said at the first and at each
    /// doubling: one such draw and thousands a minute are not the same.
    #[cold]
    pub(super) fn refused(&self, n: u32) -> Option<(u32, u32)> {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static REFUSED: AtomicU64 = AtomicU64::new(0);
        super::super::room::note_short();
        let refused = REFUSED.fetch_add(1, Relaxed) + 1;
        if refused.is_power_of_two() {
            let free = self.fast_pool.as_ref().map_or_else(
                || self.next.lock().unwrap_or_else(|e| e.into_inner()).free,
                v2_fast::AtomicSlotPool::free,
            );
            let (lent, lent_free) = self.lent.as_ref().map_or((0, 0), super::super::lent::Lent::slots);
            tracing::warn!(refused, n, free, capacity = self.dynamic, lent, lent_free, "dynamic descriptor slots: no free run");
        }
        None
    }

    /// A failed speculative batch isn't a dropped draw. Retry the exact
    /// request if the larger range was unavailable.
    pub(super) fn batch(&self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let _zone = larp_tracy::zone_fine!("tables: take dynamic slots");
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicAsked, 1);
        let (taken, free, used, new_peak) = if let Some(pool) = &self.fast_pool {
            let batch = batch_size(n, preferred, pool.free(), self.dynamic);
            let taken = pool.alloc(batch).map(|at| (at, batch)).or_else(|| {
                if batch == n { None } else { pool.alloc(n).map(|at| (at, n)) }
            });
            let free = pool.free();
            let used = self.dynamic - free;
            (taken, free, used, used > SINGLES_PEAK.load(std::sync::atomic::Ordering::Relaxed))
        } else {
            let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
            let taken = guard.take_batch(n, preferred);
            let free = guard.free;
            let used = guard.len - free;
            let new_peak = used > guard.peak;
            if new_peak {
                guard.peak = used;
            }
            drop(guard);
            (taken, free, used, new_peak)
        };
        if new_peak {
            note_singles_peak(used, self.dynamic);
        }
        let Some((first, n)) = taken else {
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::DynamicRefused, 1);
                add(C::DynamicNs, started.elapsed().as_nanos() as u64);
            }
            return None;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::DynamicNs, started.elapsed().as_nanos() as u64);
        #[cfg(feature = "diagnostics")]
        drawstat::free_left(free);
        #[cfg(not(feature = "diagnostics"))]
        let _ = free;
        Some((self.dynamic_base + first, n))
    }

    /// Where the `size` bytes at title address `address` (a table's
    /// constant view's constants, a buffer view's bytes) lie in the heap
    /// view, in units of 16 bytes, if they lie in it on 16 bytes: what a
    /// list's dword names with `larp_shader::emit::CONSTANTS_IN_HEAP`
    /// or `BYTES_IN_HEAP`.
    ///
    /// The heap view is a raw view of the title's graphics heap fed in the
    /// card's memory (`crate::heapfeed`: its card buffer, from the heap's
    /// title buffer's start), at the first dynamic slot of a view heap
    /// (`larp_shader::emit::heap_view_slot`, the same number in every
    /// translated shader). It is made once, at the first ask after the card
    /// buffer is made, and never made again or let go: an offset a list
    /// names stands for the run. Memory outside it has no offset (none),
    /// nor has any memory before the card buffer is made, when the heap is
    /// not fed, or when the slot is not the one shaders know.
    pub(crate) fn heap_view(&self, address: u64, size: u32) -> Option<u32> {
        use std::sync::atomic::Ordering::{Acquire, Release};
        let (range, tried) = &self.heap_view;
        let within = |start: u64, end: u64| {
            (address >= start && address + u64::from(size) <= end && (address - start).is_multiple_of(16))
                .then(|| ((address - start) / 16) as u32)
        };
        // (The end is stored last: with it, the start is there.)
        let end = range[1].load(Acquire);
        let start = range[0].load(Acquire);
        if end != 0 {
            return within(start, end);
        }
        // (Tried and not made.)
        if start == u64::MAX {
            return None;
        }
        if self.sampler || self.dynamic == 0 {
            return None;
        }
        if self.dynamic_base != larp_shader::emit::heap_view_slot() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    "heap view: none in a view heap whose first dynamic slot {} is not the slot shaders read it at ({}), \
                     its tables' constants are read through views made at each bind",
                    self.dynamic_base,
                    larp_shader::emit::heap_view_slot()
                );
            });
            return None;
        }
        let mut tried = tried.lock().unwrap_or_else(|e| e.into_inner());
        if *tried {
            let (end, start) = (range[1].load(Acquire), range[0].load(Acquire));
            return if end != 0 { within(start, end) } else { None };
        }
        // The heap fed in the card's memory (`crate::heapfeed`): a raw view
        // of its card buffer, from the heap's title buffer's start. Its
        // callers ask only for bytes of a fed copy, so the card buffer is
        // made; none if it is not (a later ask makes the view).
        let Some((buffer, from, len)) = crate::heapfeed::card_buffer() else {
            return None;
        };
        *tried = true;
        let len = len.min(larp_shader::emit::CONSTANTS_REACH);
        self.raw_at(self.dynamic_base, &buffer, 0, len);
        tracing::debug!(
            "heap view: a raw view of {from:#x}+{len:#x} of the title's graphics heap fed in the card's memory at \
             view heap slot {}; tables' constants there are read through it by offset",
            self.dynamic_base
        );
        range[0].store(from, Release);
        range[1].store(from + len, Release);
        within(from, from + len)
    }

    /// The null slot that ends the title's slots in a view heap, what a
    /// list's entry of no view names.
    pub(crate) fn title_null(&self) -> u32 {
        self.dynamic_base - 1
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// Whether this is a sampler heap's host heap.
    pub(crate) fn is_sampler(&self) -> bool {
        self.sampler
    }

    /// The GPU address of the table of element strides by title slot (view
    /// heaps).
    pub(crate) fn strides_gpu(&self) -> Option<u64> {
        self.strides.as_ref().map(|s| s.0)
    }

    /// The GPU address of the table of raw view shifts by host slot (view
    /// heaps; see the field).
    pub(crate) fn shifts_gpu(&self) -> Option<u64> {
        self.shifts.as_ref().map(|s| s.0)
    }

    /// The table of raw view shifts by host slot (see the field).
    pub(crate) fn shifts_buffer(&self) -> Option<&ID3D12Resource> {
        self.shifts.as_ref().map(|s| &s.1.buffer)
    }

    /// Host slot `index` now holds a view that begins `shift` bytes before
    /// the console's view it was made from (0: any view but a raw buffer
    /// view made so; see the field). Written with the slot's descriptor,
    /// before any list that reads it is submitted.
    pub(crate) fn set_shift(&self, index: u32, shift: u32) {
        write_shift(self.shifts.as_ref().map(|s| &*s.1), index, shift);
    }

    /// Reads the cached raw-buffer view shift (0, 4, 8 or 12; `SHIFT_STRUCTURE`
    /// for RTAS slots) for host slot `index` directly from system RAM.
    #[inline]
    pub(crate) fn slot_shift(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.held.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Records the encoded DXIL SRV/UAV shape of host slot `index`.
    #[inline]
    pub(crate) fn set_slot_shape(&self, index: u32, shape: u8) {
        write_slot_shape(self.shifts.as_ref().map(|s| &*s.1), index, shape);
    }

    /// Reads the recorded encoded DXIL SRV/UAV shape for host slot `index`.
    #[inline]
    pub(crate) fn slot_shape(&self, index: u32) -> u8 {
        self.shifts
            .as_ref()
            .and_then(|s| s.1.shape.get(index as usize))
            .map_or(0, |a| a.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The table's buffer, for a list to hold.
    pub(crate) fn strides_buffer(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|s| &s.1.buffer)
    }

    /// Makes host slot `index` (title slot `handle`) null again if it shows
    /// `texture` (a texture of `crate::texevents` whose memory the title
    /// released), at the end of its linger. True if it did.
    ///
    /// The linger's end is decided without this lock
    /// (`crate::texevents::lingered`), and a making on a recording thread
    /// may come between that and this: one that begins a hold of the slot
    /// on the released texture it shows, or makes the slot again of that
    /// texture. Made null after it, the slot would read null to every bind
    /// until the hold ends. Every making holds this lock from its read of
    /// the record to the end of its judgement, so the registry is asked
    /// again under it whether the linger is still over
    /// (`crate::texevents::linger_over`), and the slot is made null only
    /// then: the decision and the null are one step to every making.
    pub(crate) fn unmake_shown(&self, index: u32, handle: u64, texture: &ID3D12Resource) -> bool {
        use windows::core::Interface;
        if index >= self.count {
            return false;
        }
        let mut made = self.made.lock(index);
        let shows = self.kept.get(index as usize).is_some_and(|k| {
            k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|kept| kept.as_raw() == texture.as_raw())
        });
        if !shows {
            return false;
        }
        if !crate::texevents::linger_over(handle) {
            #[cfg(feature = "diagnostics")]
            super::super::RECORDS[super::super::LINGER_REFUSED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let [tag, i, generation] = super::super::read_record::<3>(handle);
            crate::texevents::nulled_naming((tag == VIEW_TAG).then(|| view_at(i, generation)).flatten().as_ref());
        }
        self.unmake(&mut made, index);
        true
    }

    /// Only a published title slot made from an expired object view can
    /// qualify. Dynamic slots, address-only records and registry holds have
    /// independent lifetimes. The caller has drained the host queues.
    /// With `LARP_ENDED_VIEW_SWEEP` (default on) only the slots listed
    /// under the keys ([`ReadySlots`]) are visited; off, every title slot.
    pub(in crate::api::descriptor) fn unmake_reset_views(&self, start: u64, step: u64, keys: &std::collections::HashSet<u64>) -> u32 {
        match &self.ready_slots {
            Some(slots) => {
                let mut candidates = Vec::with_capacity(keys.len());
                for &key in keys {
                    slots.slots_of(key, &mut candidates);
                }
                self.unmake_reset_slots(start, step, keys, candidates.into_iter())
            }
            None => self.unmake_reset_slots(
                start,
                step,
                keys,
                self.made_ready
                    .iter()
                    .enumerate()
                    .map(|(i, ready)| (i as u32, ready.load(std::sync::atomic::Ordering::Acquire))),
            ),
        }
    }

    /// [`HostHeap::unmake_reset_views`] over `candidates`: title slots, each
    /// with the key it may show.
    pub(super) fn unmake_reset_slots(
        &self,
        start: u64,
        step: u64,
        keys: &std::collections::HashSet<u64>,
        candidates: impl Iterator<Item = (u32, u64)>,
    ) -> u32 {
        let mut cleared = 0;
        for (index, key) in candidates {
            if key == 0 || !keys.contains(&key) {
                continue;
            }
            let Some(ready) = self.made_ready.get(index as usize) else { continue };
            if ready.load(std::sync::atomic::Ordering::Acquire) != key {
                continue;
            }
            cleared += u32::from(self.clear_ended(index, key, start + step * u64::from(index)));
        }
        cleared
    }

    /// Every published title slot that holds a resource for a view that has
    /// ended, whichever it was (`super::let_go_of_ended`, with no list left
    /// that could read one). Of the slots that hold something, those of live
    /// views cost a lookup each, with no lock.
    pub(in crate::api::descriptor) fn let_go_of_ended(&self, start: u64, step: u64) -> u32 {
        holding_ended(&self.kept_title, &self.made_ready, |i, generation| view_at(i, generation).is_none())
            .into_iter()
            .map(|(index, key)| u32::from(self.clear_ended(index, key, start + step * u64::from(index))))
            .sum()
    }

    /// Title slot `index`, found published as `key`, made null if that view
    /// has ended. The title handle here is only a registry key.
    pub(super) fn clear_ended(&self, index: u32, key: u64, handle: u64) -> bool {
        // A recording thread could have remade this slot after the
        // caller's check.
        let mut made = self.made.lock(index);
        let ended = made.get() == key
            && view_at(key as u32, (key >> 32) as u32).is_none()
            && crate::texevents::linger_over(handle)
            && self.keeps(index);
        if ended {
            self.clear_stale(&mut made, index);
        }
        ended
    }

    /// Invalidate the draw fast path before replacing the descriptor.
    /// make_null clears the shift and retires the old resource via keep.
    /// note_buffer also invalidates the stride and the cached buffer picks.
    pub(super) fn clear_stale(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let old_key = made.get();
        made.set(0);
        self.made_ready[index as usize].store(0, std::sync::atomic::Ordering::Release);
        let saved = self
            .slot_null_kind
            .get(index as usize)
            .map_or(NULL_KIND_OTHER, |k| k.swap(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed));
        // The view has ended (`view_at` gives `None`): the null of the kind
        // recorded at its making, not a 2D texture null.
        if saved != NULL_KIND_OTHER
            && (old_key == 0 || old_key == REMADE_AWAY || view_at(old_key as u32, (old_key >> 32) as u32).is_none())
        {
            self.note_buffer(index, None);
            self.make_null_of_kind(index, saved);
            return;
        }
        self.make_null(index);
        self.note_buffer(index, None);
    }

    /// Whether title slot `index` holds a host resource for what it shows.
    pub(crate) fn keeps(&self, index: u32) -> bool {
        if !self.sampler && index < self.count {
            return self.kept_title.contains(index);
        }
        self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some())
    }

    /// Runs `f`, a write of a slot's record, under the lock every making
    /// holds over its read of the record and its judgement
    /// (`super::event_record`).
    pub(crate) fn apart<R>(&self, index: u32, f: impl FnOnce() -> R) -> R {
        if index >= self.count {
            return f();
        }
        let _made = match self.made.try_lock(index) {
            Some(made) => made,
            None => {
                #[cfg(feature = "diagnostics")]
                super::super::RECORDS[super::super::EVENT_WRITES_WAITED].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                self.made.lock(index)
            }
        };
        f()
    }

    /// Resets host slot `index` to a neutral 2D texture or a matching null view.
    pub(super) fn unmake(&self, made: &mut crate::renderopt::MadeSlot<'_>, index: u32) {
        let key = made.get();
        if key == 0 {
            return;
        }
        made.set(0);
        if let Some(slot) = self.made_ready.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(slot) = self.sampler_made.get(index as usize) {
            slot.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let at = self.write_cpu(index);
        let (stand_in, shape) = match view_at(key as u32, (key >> 32) as u32) {
            Some(view) => neutral_for(&view, at),
            None => {
                null_view(at);
                (None, 2)
            }
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, stand_in.map(KeptResource::from));
    }

    /// The title slots that hold buffer views.
    pub(crate) fn buffer_slots(&self) -> Vec<u32> {
        self.buffers.collect_all()
    }

    /// Up to `most` of the title slots that hold buffer views, from slot
    /// `from` up, in order.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slots_from(&self, from: u32, most: usize) -> Vec<u32> {
        self.buffers.collect_from(from, most)
    }

    /// How many title slots hold buffer views.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_slot_count(&self) -> usize {
        self.buffers.count()
    }

    /// The title slots whose buffer view was written, or went, since the
    /// last call.
    pub(crate) fn buffer_changes(&self) -> Vec<u32> {
        drain_buffer_changes(&self.changed)
    }

    /// Whether title slot `index` is among those the next
    /// [`HostHeap::buffer_changes`] gives.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn buffer_changed(&self, index: u32) -> bool {
        self.changed.contains(index)
    }

    /// The title freed slot `index`: one that held a buffer view is looked
    /// at again by the next buffer pass.
    pub(crate) fn buffer_slot_freed(&self, index: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        FREED_SLOTS[0].fetch_add(1, Relaxed);
        if index >= self.count || self.mirror.as_ref().is_some_and(|m| !m.is_buffer(index)) {
            return;
        }
        if self.buffers.contains(index) {
            FREED_SLOTS[1].fetch_add(1, Relaxed);
            self.changed.insert(index);
        }
    }

    /// Records what title slot `index` now holds for shaders that pick
    /// buffers from the heap: its element stride in the table, and whether
    /// it is a buffer view at all.
    pub(super) fn note_buffer(&self, index: u32, publication: Option<(&View, By)>) {
        let elements = publication.and_then(|(view, _)| view_elements(view));
        self.note_buffer_with(index, publication, elements, None);
    }

    pub(super) fn note_buffer_with(
        &self,
        index: u32,
        publication: Option<(&View, By)>,
        elements: Option<(u32, bool, u32)>,
        res_is_buffer: Option<bool>,
    ) {
        if self.sampler {
            return;
        }
        let view = publication.map(|(view, _)| view);
        // Counted: slots written with a placed texture view, and with a
        // view of a texture object.
        match view {
            Some(View::Placed(false, resource, _)) if resource[0] != 1 => {
                PLACED_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Some(View::Shader(r, _))
                if !res_is_buffer.unwrap_or_else(|| crate::resource::buffer_bytes(*r as crate::object::This).is_some()) =>
            {
                OBJECT_TEXTURE_SLOTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            _ => {}
        }
        if let Some((_, strides)) = &self.strides {
            let stride = stride_from_elements(elements);
            let kind = kind_from_elements(elements);
            let stride_val = stride_word(stride, kind);
            write_stride_with(Some(strides), self.mirror.as_deref(), index, stride_val);
        }
        update_buffer_membership(
            &self.buffers,
            &self.changed,
            self.mirror.as_deref(),
            index,
            elements.is_some(),
            publication.map(|(_, by)| by),
        );
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned).
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, first: u32, n: u32) {
        let Some(at) = first.checked_sub(self.dynamic_base) else {
            return;
        };
        let start = at as usize;
        let end = at.saturating_add(n).min(self.dynamic) as usize;
        if start >= end {
            if let Some(lent) = &self.lent {
                lent.give(first, n);
            }
            return;
        }
        let old = if let Some(pool) = &self.fast_pool {
            let mut old = Vec::new();
            // Take the hold while the bit still belongs to this allocation.
            pool.release_with(at, n, |slot| {
                let index = (self.dynamic_base + slot) as usize;
                if let Some(resource) = self.kept[index].lock().unwrap_or_else(|e| e.into_inner()).take() {
                    old.push(resource);
                }
            });
            old
        } else {
            release_range(&self.next, start, end, self.dynamic_base as usize, &self.kept_dynamic, &self.kept)
        };
        for resource in old {
            resource.retire();
        }
    }

    /// Why slot `index` reads nothing although made from a placed texture
    /// view or a buffer view, or that its buffer view is structured and
    /// read raw (`crate::nullviews`; 0: it does not, or holds no such view).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn null_why(&self, index: u32) -> u8 {
        self.null_why.get(index as usize).map_or(0, |w| w.load(std::sync::atomic::Ordering::Relaxed))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn set_null_why(&self, index: u32, why: u8) {
        if let Some(w) = self.null_why.get(index as usize)
            && w.load(std::sync::atomic::Ordering::Relaxed) != why
        {
            w.store(why, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// [`HostHeap::make_null`] for a title slot with the exact null of
    /// buffer null `kind` ([`null_of_kind`]).
    pub(super) fn make_null_of_kind(&self, index: u32, kind: u8) {
        let Some(shape) = null_of_kind(kind, self.write_cpu(index)) else {
            self.make_null(index);
            return;
        };
        self.publish_slot(index);
        self.set_slot_shape(index, shape);
        if let Some(k) = self.null_kind.get(index as usize) {
            k.store(kind, std::sync::atomic::Ordering::Relaxed);
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(super) fn make_null(&self, index: u32) {
        if self.sampler {
            if let Some(slot) = self.sampler_made.get(index as usize) {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            self.null_sampler(index);
            self.set_slot_shape(index, 0);
        } else {
            null_view(self.write_cpu(index));
            self.publish_slot(index);
            self.set_slot_shape(index, 2);
        }
        self.set_shift(index, 0);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, 0);
        if !self.held_by_lists(index) {
            self.keep(index, None);
        }
    }

    /// Whether slot `index` keeps nothing itself: a slot past the title's.
    /// What a list's single slot shows is held by the list, and what
    /// another user kept in the slot went when the slot was given back
    /// ([`HostHeap::release`]).
    pub(super) fn held_by_lists(&self, index: u32) -> bool {
        index >= self.count
    }

    /// Makes slot `index` (a single slot of a list) from `view`, falling back
    /// to a neutral texture or a matching null view. Returns the resource for
    /// the list to hold and what was published. An upload error publishes nothing.
    pub(crate) fn make_held(&self, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(index, view, make_shaped)
    }

    /// Makes slot `index` (a single slot of a list) from `view`, forcing a
    /// typed buffer UAV to be created as a raw (`DXGI_FORMAT_R32_TYPELESS |
    /// D3D12_BUFFER_UAV_FLAG_RAW`, `UAV_SHAPE | 11`) view so promoted
    /// `RWByteAddressBuffer` bindings never fall back to null.
    pub(crate) fn make_held_raw_uav(&self, index: u32, view: &View) -> Result<HeldView, UploadUnavailable> {
        self.make_held_with(index, view, make_raw_uav)
    }

    pub(super) fn make_held_with(
        &self,
        index: u32,
        view: &View,
        make: impl FnOnce(&View, D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)>,
    ) -> Result<HeldView, UploadUnavailable> {
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        let at = self.write_cpu(index);
        let (kind, (kept, shift, shape)) = HeldViewKind::resolve(view, make(view, at)?, || {
            let (resource, shape) = neutral_for(view, at);
            (resource.map(KeptResource::from), 0, shape)
        });
        self.publish_slot(index);
        self.set_shift(index, shift);
        self.set_slot_shape(index, shape);
        #[cfg(feature = "diagnostics")]
        self.set_null_why(index, crate::nullviews::last());
        #[cfg(feature = "diagnostics")]
        if kind == HeldViewKind::Made && let Some(resource) = &kept {
            crate::host::shown_after_let_go(resource, index, "held by a list");
        }
        Ok((kept, kind))
    }

    /// Makes slot `index` (as [`HostHeap::make_held`]) a null view of the
    /// kind `view` is.
    pub(crate) fn make_null_for(&self, index: u32, view: &View) {
        let shape = null_for_shaped(view, self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
    }

    /// Notes whether dynamic slot `index` currently holds a resource in `kept`.
    #[inline]
    pub(super) fn mark_kept_dynamic(&self, index: u32, kept: bool) {
        let Some(rel) = index.checked_sub(self.dynamic_base) else { return };
        if let Some(pool) = &self.fast_pool {
            if kept {
                pool.mark_kept(rel);
            } else {
                pool.clear_kept(rel);
            }
            return;
        }
        if rel < self.dynamic {
            let w = (rel as usize) / 64;
            let bit = 1u64 << ((rel as usize) % 64);
            if kept {
                self.kept_dynamic[w].fetch_or(bit, std::sync::atomic::Ordering::Release);
            } else {
                self.kept_dynamic[w].fetch_and(!bit, std::sync::atomic::Ordering::Release);
            }
        }
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    pub(super) fn keep(&self, index: u32, resource: Option<KeptResource>) {
        if let Some(old) = self.replace_kept(index, resource) {
            old.retire();
        }
    }

    /// Install the new hold before publishing the slot. A running submission
    /// may still read the displaced resource, so the caller must retire it.
    pub(super) fn replace_kept(&self, index: u32, resource: Option<KeptResource>) -> Option<KeptResource> {
        #[cfg(feature = "diagnostics")]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, index, "kept by the slot");
        }
        let title_bits = (!self.sampler && index < self.count).then_some(&self.kept_title);
        replace_kept_slot(
            &self.kept,
            title_bits,
            index,
            resource,
            KeptResource::same,
            |has| self.mark_kept_dynamic(index, has),
        )
    }

    /// Slot `index` now views `resource`. A slot that held it already is
    /// left as it is: the views made at a bind are nearly all of one buffer
    /// (the fed heap's), and a reference taken and the old one
    /// retired for each is a count all recording threads write, and with a
    /// submission running a lock they share and an allocation.
    pub(super) fn keep_shown(&self, index: u32, resource: &ID3D12Resource) {
        use windows::core::Interface;
        #[cfg(feature = "diagnostics")]
        crate::host::shown_after_let_go(resource, index, "kept by the slot");
        if let Some(slot) = self.kept.get(index as usize) {
            let mut kept = slot.lock().unwrap_or_else(|e| e.into_inner());
            // A pinned slab slice is another view's: this one holds a plain
            // reference, which holds the slab's retirements back.
            if kept.as_ref().is_some_and(|k| k.lease.is_none() && k.as_raw() == resource.as_raw()) {
                self.mark_kept_dynamic(index, true);
                return;
            }
            let had = kept.is_some();
            let old = kept.replace(resource.clone().into());
            if !had && !self.sampler && index < self.count {
                self.kept_title.insert(index);
            }
            self.mark_kept_dynamic(index, true);
            drop(kept);
            // As in `keep`.
            if let Some(old) = old {
                old.retire();
            }
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view of `len` bytes
    /// of `buffer` from byte `offset` (a multiple of 16): a root SRV with a
    /// size, whose reads past it return zeros instead of reaching whatever
    /// the host placed after the buffer.
    pub(crate) fn raw_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        self.raw_at_fast(index, buffer, offset, len, true, true);
    }

    /// [`HostHeap::raw_at`] for a freshly allocated dynamic view slot
    /// (VODKA v0.7.7, GPL-3.0-or-later). Without `write_shadow` the view is
    /// created straight into the shader-visible slot, leaving the shadow
    /// stale: every future `copy_bundle` source needs
    /// `write_shadow`. Without `keep_in_slot` the list must already hold the
    /// buffer through GPU completion, including on cache hits.
    pub(crate) fn raw_at_fast(
        &self,
        index: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        write_shadow: bool,
        keep_in_slot: bool,
    ) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        if let Some(kind) = self.null_kind.get(index as usize) {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        // Both heaps accept SRV creation via a CPU handle. Only the CPU-only
        // shadow is a valid source for CopyDescriptors(Simple).
        write_raw_srv(
            self.cpu(index),
            self.shadow.as_ref().filter(|_| write_shadow).map(|s| s.at(index)),
            |at| crate::byteviews::srv(&host.device, buffer, &desc, 4, at),
            publish_view_descriptor,
        );
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        if keep_in_slot {
            self.keep_shown(index, buffer);
        } else {
            #[cfg(feature = "diagnostics")]
            crate::host::shown_after_let_go(buffer, index, "kept by list state");
        }
    }

    /// Makes slot `index` (a dynamic one) a raw buffer view that reads
    /// zeros.
    pub(crate) fn null_raw_at(&self, index: u32) {
        null_buffer_view(self.write_cpu(index));
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 11);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null SRV matching `encoded_shape`
    /// (`1,2,4,5,6,7,10,11`, bit `0x80` = uint component type), reading zeros.
    pub(crate) fn null_srv_of_shape(&self, index: u32, encoded_shape: u8) {
        let shape = encoded_shape & 0x7F;
        if shape == 11 {
            self.null_raw_at(index);
            return;
        }
        let Some(host) = host() else { return };
        let is_uint = encoded_shape & 0x80 != 0;
        let fmt = if shape == 10 {
            if is_uint {
                DXGI_FORMAT_R32G32B32A32_UINT
            } else {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            }
        } else if is_uint {
            DXGI_FORMAT_R8G8B8A8_UINT
        } else {
            DXGI_FORMAT_R8G8B8A8_UNORM
        };
        let (dim, anon) = match shape {
            1 => (
                D3D12_SRV_DIMENSION_TEXTURE1D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            4 => (
                D3D12_SRV_DIMENSION_TEXTURE3D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            5 => (
                D3D12_SRV_DIMENSION_TEXTURECUBE,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
            6 => (
                D3D12_SRV_DIMENSION_TEXTURE1DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            7 => (
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MipLevels: 1,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            ),
            10 => (
                D3D12_SRV_DIMENSION_BUFFER,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { NumElements: 1, ..Default::default() },
                },
            ),
            _ => (
                D3D12_SRV_DIMENSION_TEXTURE2D,
                D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                },
            ),
        };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: fmt,
            ViewDimension: dim,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: anon,
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device
                .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), self.write_cpu(index))
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, shape);
        self.keep(index, None);
    }

    /// Makes slot `index` (a dynamic one) a null UAV of DXIL shape
    /// `encoded_shape` (`1,2,4,6,7,10,11`, bit `0x80` = uint component type):
    /// stores through it are dropped, loads read zeros.
    pub(crate) fn null_uav_of_shape(&self, index: u32, encoded_shape: u8) {
        let Some(host) = host() else { return };
        let base = encoded_shape & 0x3F;
        let (desc, recorded_shape) = if base == 11 {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 11)
        } else if base == 10 {
            let is_uint = encoded_shape & 0x80 != 0;
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: if is_uint {
                    DXGI_FORMAT_R32G32B32A32_UINT
                } else {
                    DXGI_FORMAT_R32G32B32A32_FLOAT
                },
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: 1,
                        ..Default::default()
                    },
                },
            };
            (desc, UAV_SHAPE | 10)
        } else {
            let dim = shape_uav_dimension(base);
            (null_uav_desc(Some(dim.0 as u32)), uav_dimension_shape(dim))
        };
        // SAFETY: a slot of our heap; a null resource is allowed with a desc.
        unsafe {
            host.device.CreateUnorderedAccessView(
                None::<&ID3D12Resource>,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            )
        };
        self.publish_slot(index);
        crate::shows::wrote(self.cpu(index), None, "null");
        self.set_shift(index, 0);
        self.set_slot_shape(index, recorded_shape);
        self.keep(index, None);
    }
}
