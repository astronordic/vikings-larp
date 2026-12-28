//! `HostHeap`: the title's records made into host descriptors.

use super::*;

impl HostHeap {
    #[inline]
    pub(super) fn copy_slot_metadata(&self, to: u32, from: u32) {
        self.set_shift(to, u32::from(self.slot_shift(from)));
        self.set_slot_shape(to, self.slot_shape(from));
    }

    /// Copies `from_slots` into consecutive dynamic slots starting at `first`
    /// in the CPU shadow, publishing the completed run to the visible heap.
    pub(crate) fn copy_bundle(&self, first: u32, from_slots: &[u32]) {
        let Some(&from) = from_slots.first() else { return };
        let Some(shadow) = &self.shadow else { return };
        let Some(host) = host() else { return };
        if consecutive_slots(from_slots) {
            let n = from_slots.len() as u32;
            let dst = shadow.at(first);
            // SAFETY: the dynamic run is disjoint from the consecutive
            // sources. Keep the CPU copy valid for future chained copies.
            unsafe {
                host.device.CopyDescriptorsSimple(n, dst, shadow.at(from), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                host.device.CopyDescriptorsSimple(n, self.cpu(first), dst, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
            for k in 0..n {
                self.copy_slot_metadata(first + k, from + k);
            }
            return;
        }
        let mut src_handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); BUNDLE_RANGES];
        let mut src_sizes = [1u32; BUNDLE_RANGES];
        let mut done = 0;
        while done < from_slots.len() {
            let dst_base = first + done as u32;
            let (n, ranges) = bundle_batch(
                &from_slots[done..], &mut src_handles, &mut src_sizes, |from| shadow.at(from),
                |k, from| self.copy_slot_metadata(dst_base + k, from),
            );
            done += n;
            let dst_start = shadow.at(dst_base);
            let dst_count = n as u32;
            // SAFETY: the new dynamic run is disjoint from the source slots.
            // Both copies read only CPU descriptors, including chained copies.
            unsafe {
                if ranges == 1 {
                    host.device.CopyDescriptorsSimple(
                        dst_count, dst_start, src_handles[0], D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                } else {
                    host.device.CopyDescriptors(
                        1,
                        &dst_start,
                        Some(&dst_count),
                        ranges as u32,
                        src_handles.as_ptr(),
                        Some(src_sizes.as_ptr()),
                        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    );
                }
            }
        }
        // SAFETY: the entire dynamic run is now initialized in the CPU
        // shadow. It cannot be consumed by the list before this returns.
        unsafe {
            host.device.CopyDescriptorsSimple(
                done as u32, self.cpu(first), shadow.at(first), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// `len` bytes of `buffer` from byte `offset` (a multiple of 16): a
    /// root UAV with a size, whose accesses past it do nothing instead of
    /// reaching whatever the host placed after the buffer.
    pub(crate) fn raw_uav_at(&self, index: u32, buffer: &ID3D12Resource, offset: u64, len: u64) {
        let Some(host) = host() else { return };
        let elements = (len / 4).clamp(1, u64::from(u32::MAX)) as u32;
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: offset / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                },
            },
        };
        // SAFETY: a slot of our heap and a live buffer covering the range.
        unsafe {
            host.device.CreateUnorderedAccessView(
                buffer,
                None::<&ID3D12Resource>,
                Some(&desc),
                self.write_cpu(index),
            );
            crate::shows::wrote(self.cpu(index), Some(buffer), "as a root view's raw buffer view")
        };
        self.publish_slot(index);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        self.keep_shown(index, buffer);
    }

    /// Makes slot `index` (a dynamic one) a raw unordered access view of
    /// nothing: reads give zeros, writes are dropped.
    pub(crate) fn null_raw_uav_at(&self, index: u32) {
        self.keep(index, None);
        self.set_shift(index, 0);
        self.set_slot_shape(index, 0);
        let Some(host) = host() else { return };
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
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu_handle(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: self.gpu + u64::from(index) * u64::from(self.step),
        }
    }

    pub(crate) fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    /// Where a write of slot `index` goes (the shadow, published by
    /// [`HostHeap::publish_slot`]). Every write of a title slot of the heap's
    /// own comes here, so it forgets the slot's null kind.
    #[inline]
    pub(super) fn write_cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // The slot writer owns both markers. Most real-to-real updates
        // already have both clear, so leave their cache lines shared.
        if let Some(kind) = self.null_kind.get(index as usize)
            && kind.load(std::sync::atomic::Ordering::Relaxed) != NULL_KIND_OTHER
        {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(kind) = self.slot_null_kind.get(index as usize)
            && kind.load(std::sync::atomic::Ordering::Relaxed) != NULL_KIND_OTHER
        {
            kind.store(NULL_KIND_OTHER, std::sync::atomic::Ordering::Relaxed);
        }
        self.shadow.as_ref().map_or_else(|| self.cpu(index), |shadow| shadow.at(index))
    }

    /// The null kind title slot `index` holds ([`HostHeap::null_kind`]).
    #[inline]
    pub(super) fn null_kind_of(&self, index: u32) -> u8 {
        self.null_kind.get(index as usize).map_or(NULL_KIND_OTHER, |k| k.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Forgets the title slots of this heap left for their textures' paging
    /// (the title heap is going).
    pub(crate) fn forget_paging_slots(&self) {
        forget_paging_slots_of(self.paging_id);
    }

    pub(crate) fn paging_id(&self) -> u64 {
        self.paging_id
    }

    #[inline]
    pub(super) fn publish_slot(&self, index: u32) {
        if let Some(shadow) = &self.shadow {
            publish_view_descriptor(self.cpu(index), shadow.at(index));
        }
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// again, changed or not (`super::remake`), as `by` makes it: as
    /// [`HostHeap::mirror_by`], with the record taken for changed
    /// ([`HostHeap::make_from`]'s `again`).
    pub(crate) fn remake(&self, index: u32, handle: u64, by: By) {
        self.remake_in(index, handle, by, None);
    }

    /// [`HostHeap::remake`] as one of a batch (`super::remake_batch`,
    /// VODKA v0.7.7): identical registry texture SRVs the batch made are
    /// copied from its private CPU-only heap ([`RemakeBatch`]).
    pub(in crate::api::descriptor) fn remake_in(&self, index: u32, handle: u64, by: By, batch: Option<&mut RemakeBatch>) {
        #[cfg(feature = "diagnostics")]
        super::super::RECORDS[super::super::REMADE].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let _ = self.make_from(index, handle, by, true, batch);
    }

    /// [`HostHeap::mirror_by`] for a draw (`for_draw`), else as at the
    /// title's write of the record.
    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<View> {
        self.mirror_by(index, handle, if for_draw { By::Draw } else { By::Write })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there. Buffer
    /// views are made only for draws ([`By::Draw`] and [`By::HeapPass`]),
    /// which also copy their data: a host copy is made on first use.
    pub(crate) fn mirror_by(&self, index: u32, handle: u64, by: By) -> Option<View> {
        self.make_from(index, handle, by, false, None)
    }

    #[cfg(test)]
    pub(crate) fn mirror_for_heap_pass(&self, index: u32, handle: u64) -> Option<View> {
        self.make_from(index, handle, By::HeapPass, false, None)
    }

    /// Like [`HostHeap::mirror_for_heap_pass`], also returning the watched
    /// buffer copy resolved by `make_inner` when it built the buffer view, so
    /// the heap pass skips a second `find_in_list` and `resource::buffer_bytes`
    /// lookup. `None` in the second element means the caller should fall back
    /// to [`buffer_copy_watched`] (fast path hit, non-buffer, refused view, or
    /// read outside the buffer extent).
    pub(crate) fn mirror_for_heap_pass_watched(
        &self,
        index: u32,
        handle: u64,
    ) -> (Option<View>, Option<WatchedBufferCopy>) {
        let (made, watched) = self.make_from_inner(index, handle, By::HeapPass, false, None, true);
        match made {
            // (With the copy given the slot was made on it just now.)
            Some(view) if watched.is_none() && slots_follow() => {
                self.follow_copy(index, handle, view)
            }
            made => (made, watched),
        }
    }

    /// The heap pass's answer for slot `index`, whose record stands and
    /// names `view`: the copy that answers for the view's memory now, as
    /// [`buffer_copy_watched`] gives it, with the slot made again where it
    /// shows another one.
    ///
    /// The copy can change under a record that stands: the title registers
    /// or releases a buffer there, a window of loose memory is cut where the
    /// GPU's buffer begins, a copy moves into the card's memory. From then on
    /// the pass brings the new copy up to date and lets go of the old one,
    /// whose buffer the slot went on showing with the bytes of that moment
    /// (or nothing, if there was no copy when it was made) until the title
    /// wrote the record again: for an object it loads once, until the next
    /// load. The slot waits first ([`Follow`]), so no list reads the new copy
    /// before it holds the title's bytes.
    pub(super) fn follow_copy(&self, index: u32, handle: u64, view: View) -> (Option<View>, Option<WatchedBufferCopy>) {
        let found = match buffer_copy_watched(&view) {
            Ok(Some(found)) => found,
            Ok(None) => return (Some(view), None),
            // No memory for its copy now. The pass keeps nothing of the slot
            // then, so no change of its memory names it: it is looked at
            // again at the next pass.
            Err(_) => {
                queue_buffer_change(&self.changed, index, None);
                return (Some(view), None);
            }
        };
        let Some((copy, address, len)) = &found.0 else {
            return (Some(view), Some(found));
        };
        if self.shows_copy(index, copy) {
            return (Some(view), Some(found));
        }
        let due = FOLLOWING.lock().unwrap_or_else(|e| e.into_inner()).due(
            (self.paging_id, index),
            copy.id(),
            crate::frame::current(),
            crate::slotfree::swap_buffers(),
            crate::host::submissions(),
        );
        if !due {
            queue_buffer_change(&self.changed, index, None);
            return (Some(view), Some(found));
        }
        let empty = !self.kept_title.contains(index);
        let again = self.make_from_inner(index, handle, By::HeapPass, true, None, true);
        // (A view the host refuses shows nothing still.)
        if self.shows_copy(index, copy) {
            followed(index, *address, *len, empty);
        }
        again
    }

    /// Whether host slot `index` shows the host copy `copy`; not if it
    /// shows nothing.
    pub(super) fn shows_copy(&self, index: u32, copy: &crate::shadow::Shadow) -> bool {
        use windows::core::Interface;
        let shown = self.kept.get(index as usize).and_then(|kept| {
            let kept = kept.lock().unwrap_or_else(|e| e.into_inner());
            let kept = kept.as_ref()?;
            Some((kept.resource.as_raw() as usize, kept.lease.as_ref().map(crate::directslab::DirectLease::key)))
        });
        shown.is_some_and(|(buffer, slice)| copy.shown_by(buffer, slice))
    }

    /// [`HostHeap::mirror_by`]; `again`: the record is taken for changed
    /// whether it is or not ([`HostHeap::remake`]).
    ///
    /// The record is read under the lock over `made` and judged under it
    /// to the end: a making that read it before the lock could make the
    /// slot from a record older than the one a making on another thread
    /// made it from meanwhile, and the layer's writes of a record the
    /// slot's own (`super::event_record`) are made under it.
    ///
    /// `made` keeps the key of the record each slot was last made from: 0
    /// for a slot null or left for later, [`REMADE_AWAY`] for one that
    /// shows a view made from its record although that record names
    /// another texture now (kept on it by a hold, `crate::texevents::hold`):
    /// any making of the record makes the slot, and a record of no view
    /// makes it null.
    pub(super) fn make_from(&self, index: u32, handle: u64, by: By, again: bool, batch: Option<&mut RemakeBatch>) -> Option<View> {
        self.make_from_inner(index, handle, by, again, batch, false).0
    }

    pub(super) fn make_from_inner(
        &self,
        index: u32,
        handle: u64,
        by: By,
        again: bool,
        batch: Option<&mut RemakeBatch>,
        want_watched: bool,
    ) -> (Option<View>, Option<WatchedBufferCopy>) {
        let _zone = larp_tracy::zone_fine!("views: mirror a title slot");
        let for_draw = matches!(by, By::Draw | By::HeapPass);
        // Diagnostics: the title slots device calls write (they must lie
        // below the host's own regions).
        #[cfg(feature = "diagnostics")]
        if !for_draw {
            use std::sync::atomic::Ordering::Relaxed;
            DEVICE_WRITES[0].fetch_max(u64::from(index) + 1, Relaxed);
            if index >= self.count {
                DEVICE_WRITES[1].fetch_add(1, Relaxed);
            }
        }
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "host view heap: a title slot past its end, not made"
                );
            }
            return (None, None);
        }
        // Revalidate after the generation lookup. A concurrent remake clears
        // ready before replacing the descriptor and republishes only on success.
        let fast_draw = for_draw && !again && v2_fast::env_enabled();
        if fast_draw {
            use std::sync::atomic::Ordering::Acquire;
            let ready = &self.made_ready[index as usize];
            let key = ready.load(Acquire);
            if key != 0 && key != REMADE_AWAY {
                let [tag, i, generation] = super::super::mirror_header(handle, true);
                if tag == VIEW_TAG && key == (u64::from(generation) << 32 | u64::from(i))
                    && let Some(view) = view_at(i, generation)
                    && ready.load(Acquire) == key
                {
                    #[cfg(feature = "diagnostics")]
                    drawstat::add(drawstat::LOOKED, 1);
                    return (Some(view), None);
                }
            }
        }
        // Original VODKA lock-free fast path for already-published draw slots:
        // avoids serializing all translator threads on `self.made` mutex when
        // the slot is unchanged (`for_draw && !again`).
        #[cfg(not(feature = "diagnostics"))]
        if for_draw && !again && !fast_draw {
            let [tag, i, generation] = super::super::mirror_header(handle, false);
            if tag == VIEW_TAG {
                let key = u64::from(generation) << 32 | u64::from(i);
                if key != 0
                    && self.made_ready[index as usize].load(std::sync::atomic::Ordering::Acquire) == key
                    && let Some(view) = view_at(i, generation)
                {
                    return (Some(view), None);
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let mut made = self.made.lock(index);
        // For a draw, the wait is timed only when another thread holds
        // the lock.
        #[cfg(feature = "diagnostics")]
        let mut made = {
            let free = if for_draw {
                drawstat::add(drawstat::LOOKED, 1);
                self.made.try_lock(index)
            } else {
                None
            };
            free.unwrap_or_else(|| {
                let _blocked = for_draw.then(|| drawstat::span(drawstat::LOCK_WAITS, drawstat::LOCK_T));
                self.made.lock(index)
            })
        };
        let [tag, i, generation] = super::super::read_record::<3>(handle);
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        // A slot the title freed while it showed a texture of
        // `crate::texevents`' registry keeps showing it until the title's
        // pool has it back, for the lists that may pick it by an index from
        // before the free (`crate::texevents::freed_held`; made null then
        // by `crate::slotfree`). Asked only of a making that would change
        // the slot.
        let current = if view.is_some() { key } else { 0 };
        if (again || made.get() != current) && crate::texevents::freed_held(handle, view.as_ref(), for_draw) {
            return (view, None);
        }
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if made.get() != 0 {
                #[cfg(feature = "diagnostics")]
                {
                    let buffer = self.buffers.contains(index);
                    let was = made.get();
                    let what = || match view_at(was as u32, (was >> 32) as u32) {
                        _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                        // The title makes views of no resource (null views): nothing to describe.
                        Some(View::Shader(0, _)) | Some(View::Unordered(0, _, _)) => {
                            "a view of no resource (a null view of the title's)".to_string()
                        }
                        // (A view in the table is of a resource the title has not released.)
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            format!("a view of an object, {}", crate::resource::shape(r as crate::object::This))
                        }
                        Some(View::Placed(_, resource, _)) => format!(
                            "a placed view: resource dimension {} {}x{} format {}",
                            resource[0], resource[4], resource[6], resource[8]
                        ),
                        Some(_) => "a view of another kind".to_string(),
                        None => "a view that has ended".to_string(),
                    };
                    let showed = crate::slotfree::nulled(handle, buffer, what, || {
                        let kept =
                            self.kept.get(index as usize).is_some_and(|k| k.lock().unwrap_or_else(|e| e.into_inner()).is_some());
                        let from = match view_at(was as u32, (was >> 32) as u32) {
                            _ if was == REMADE_AWAY => "a record that named another texture since".to_string(),
                            Some(View::Placed(buffer, resource, desc)) => {
                                let at = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                                format!(
                                    "a placed view (buffer {buffer}, resource dimension {}, view dimension {}) at {at:#x}, \
                                     a mip handle {}",
                                    resource[0],
                                    desc[1],
                                    crate::mips::is_handle(at)
                                )
                            }
                            Some(View::Shader(_, desc)) => {
                                format!("a view of an object, view dimension {:?}", desc.map(|d| d[1]))
                            }
                            Some(_) => "a view of another kind".to_string(),
                            None => "a view that has ended".to_string(),
                        };
                        format!(
                            "by {by:?}{}, made from {from}; a host resource kept {kept}; its null reason before {}",
                            if again { " (made again)" } else { "" },
                            self.null_why(index)
                        )
                    });
                    // The texture the slot lets go of with this null
                    // (`crate::host::let_go_at_null`).
                    let kept = self
                        .kept
                        .get(index as usize)
                        .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
                    if let (Some(showed), Some(texture)) = (showed, kept) {
                        crate::host::let_go_at_null(&texture, index, handle, &showed, || {
                            use windows::core::Interface;
                            let mut first = Vec::new();
                            let mut n = 0;
                            for (i, k) in self.kept.iter().enumerate() {
                                if i != index as usize
                                    && k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|k| k.as_raw() == texture.as_raw())
                                {
                                    n += 1;
                                    if first.len() < 8 {
                                        first.push(i as u32);
                                    }
                                }
                            }
                            (n, first)
                        });
                    }
                }
                self.clear_stale(&mut made, index);
                crate::texevents::not_shown(handle);
            } else {
                if for_draw {
                    // A deferred view can have a stride even when it never
                    // got a made key or a retained resource.
                    self.note_buffer(index, None);
                }
                if !for_draw {
                    crate::texevents::not_held(handle);
                }
            }
            return (None, None);
        };
        let mut watched = None;
        // The words the slot was made from, copied into it while it shows a
        // texture released since: they name the one placed there now
        // (`super::copied_view_remake`).
        let stale = !again
            && !for_draw
            && made.get() == key
            && super::super::copied_view_remake()
            && crate::texevents::placed_again(handle);
        if stale {
            super::super::placed_again_made(handle, "its record was copied again");
        }
        let again = again || stale;
        if !again && made.get() == key {
            // The title wrote back the view the slot shows: a hold of the
            // slot for another record is over.
            if !for_draw {
                crate::texevents::record_as_made(handle);
            }
        } else {
            // A record of `crate::texevents` whose texture's copy may not
            // have run before a list that reads this slot: the slot keeps
            // showing the same texture at its old levels until it has
            // (`crate::texevents::hold`; made then by the drain).
            let event = crate::texevents::takes(&view);
            let mut making = None;
            // (What the registry had for the record when that was decided:
            // the slot is made of it.)
            let mut judged = None;
            let mut res_buffer_bytes = None;
            let mut is_buffer = false;
            if event {
                match crate::texevents::hold(handle, key, &view, for_draw) {
                    crate::texevents::Hold::Keep => {
                        // Made again and kept: the slot shows what it was
                        // made of from this record, which names another
                        // texture now; the making that ends the hold makes
                        // it ([`REMADE_AWAY`]).
                        if again && made.get() == key {
                            made.set(REMADE_AWAY);
                            let ready = &self.made_ready[index as usize];
                            if ready.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                                ready.store(0, std::sync::atomic::Ordering::Release);
                            }
                            if let Some(slot) = self.sampler_made.get(index as usize)
                                && slot.load(std::sync::atomic::Ordering::Relaxed) != 0
                            {
                                slot.store(0, std::sync::atomic::Ordering::Relaxed);
                            }
                            #[cfg(feature = "diagnostics")]
                            super::super::RECORDS[super::super::REMADE_KEPT].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        return (Some(view), None);
                    }
                    crate::texevents::Hold::Make(m, found) => (making, judged) = (m, Some(found)),
                }
            } else {
                // Resolve `resource::buffer_bytes` once and share it across
                // `is_buffer`, `null_kind_with`, `note_buffer_with`, and
                // `watched_from_found` (cutting 3-4 redundant lookups per
                // buffer write or heap-pass slot).
                res_buffer_bytes = match &view {
                    View::Shader(r, _) | View::Unordered(r, _, _) => {
                        crate::resource::buffer_bytes(*r as crate::object::This).map(|(data, width)| (data as usize, width))
                    }
                    _ => None,
                };
                is_buffer = match &view {
                    View::Shader(..) | View::Unordered(..) => res_buffer_bytes.is_some(),
                    _ => view.is_buffer(),
                };
                // A record that is not the registry's (a buffer view, a
                // structure view, another texture's): the slot shows no
                // texture of the registry from here on, and a hold of it
                // is over. (A buffer view in a slot made from nothing, as
                // buffer views written are, showed no texture: the registry
                // is not asked.)
                if is_buffer && made.get() == 0 {
                    crate::texevents::not_held(handle);
                } else {
                    crate::texevents::not_shown(handle);
                }
            }
            let res_is_buffer = (!event).then_some(res_buffer_bytes.is_some());
            // Clear an old stride before a texture replaces the buffer.
            // With the mirror (`LARP_OPT_VIEW_MIRROR`) publish a live stride
            // only after installing the new view, so no wave reads a texture
            // still in the slot as a buffer (ordering from larp-more-better
            // v0.6.1, GPL-3.0-or-later).
            let elements = view_elements(&view);
            let publish_late = self.mirror.is_some()
                && (matches!(view, View::Constant(..)) || elements.is_some());
            if !publish_late {
                self.note_buffer_with(index, Some((&view, by)), elements, res_is_buffer);
            }
            // A view of a texture object that has no host copy yet waits
            // for it, as buffer views wait for a draw: the slot is made
            // when the texture gets its copy (`super::make_waiting`), or
            // here when a draw reads the slot through a table. One the
            // title fills and has stated written does not wait: the copy
            // is made here, and its making queues its fill from the
            // statement ahead of the next submission's lists
            // (`crate::texevents` `object_made`); until then the copy holds
            // the zeros a null slot reads. Not inside a submission's drain,
            // whose lists that fill would be sent behind: there the slot
            // waits and the next submission makes copy and slot
            // (`super::stated_late`).
            // The heap pass is no draw: it comes for the slot's buffer.
            let drawn = by == By::Draw || by == By::HeapPass && !crate::perf_flags::lazy_depth();
            let waiting = if drawn || is_buffer { None } else { view.waiting_texture() };
            let waiting = waiting.filter(|&texture| {
                let object = texture as crate::object::This;
                if !crate::resource::title_fills(object) || !crate::texevents::object_told(object) {
                    return true;
                }
                if by == By::Drain {
                    super::super::stated_late(texture);
                }
                #[cfg(feature = "diagnostics")]
                super::super::MAKINGS[if by == By::Drain { super::super::COPY_LEFT_BY_DRAIN } else { super::super::COPY_AT_WRITE }]
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                by == By::Drain
            });
            if let Some(texture) = waiting {
                super::super::wait_for(&view, texture, handle);
                // A statement recorded between the question above and the
                // slot's waiting found no slot to make the copy for
                // (`crate::texevents` `feed`): asked again now that the
                // slot waits, and the next submission makes the copy.
                let object = texture as crate::object::This;
                if by != By::Drain && crate::resource::title_fills(object) && crate::texevents::object_told(object) {
                    super::super::stated_late(texture);
                }
            }
            let later = waiting.is_some() || !for_draw && is_buffer;
            // `LARP_BUFFER_AHEAD`: a buffer view written now is made at its
            // first draw, which finds (or makes) its host copy then. Its
            // memory is handed to the background maker now, so the draw
            // thread finds the copy made (handed after the slot's lock).
            let ahead = if later && waiting.is_none() && crate::bufahead::on() { ahead_range(&view) } else { None };
            let sampler_slot = self.sampler_made.get(index as usize);
            if let Some(slot) = sampler_slot
                && slot.load(std::sync::atomic::Ordering::Relaxed) != 0
            {
                slot.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let ready = &self.made_ready[index as usize];
            if ready.load(std::sync::atomic::Ordering::Relaxed) != 0 {
                ready.store(0, std::sync::atomic::Ordering::Release);
            }
            let mut publication = Ok(if later { 0 } else { key });
            #[cfg(feature = "diagnostics")]
            let _making = for_draw.then(|| {
                drawstat::add(drawstat::MADE_BUFFERS, u64::from(is_buffer));
                drawstat::span(drawstat::MADE, drawstat::MADE_T)
            });
            #[cfg(feature = "diagnostics")]
            {
                use crate::nullviews as n;
                n::clear();
                n::path(if for_draw { n::PATH_DRAW } else { n::PATH_WRITTEN });
            }
            // Check duplicate-null elision before `write_cpu` clears
            // `null_kind[index]` so steady-state deferred buffer writes leave
            // both `null_kind` and `slot_null_kind` cache lines clean.
            let prev_made = made.get();
            let null_kind = if later && !self.sampler {
                null_kind_with(&view, |_| res_buffer_bytes.is_some())
            } else {
                NULL_KIND_OTHER
            };
            let elided = later && !self.sampler && elides_null(null_kind, self.null_kind_of(index), prev_made, again);
            let mut made_found = None;
            let (kept, paging) = if later {
                if !elided {
                    let _ = self.write_cpu(index);
                }
                (None, None)
            } else {
                let at = self.write_cpu(index);
                // A texture still paging in leaves the slot for later.
                let capture = PagingCapture::arm();
                // With the bytes a raw buffer view begins early by.
                let kept = if let Some(title) = super::super::structure_address(&view) {
                    // A structure view: the host top level at its address
                    // (`crate::rt`, programs that pick it from the heap), its
                    // shift the mark those programs trace only a slot with.
                    crate::rt::show(handle, title, at)
                        .map(|k| (Some(KeptResource::from(k)), larp_shader::emit::SHIFT_STRUCTURE, 0u8))
                } else if let Some(found) = judged {
                    // A placed texture of the registry (every such record was
                    // judged above): the texture `crate::texevents::hold` found
                    // for it, under which it noted the slot in the same step,
                    // so a mip handle's exchange or a release after the
                    // judgement finds the slot and acts on it once this making
                    // lets the lock go.
                    let event = make_event_found(at, found.take(), batch.and_then(|b| b.cache.as_mut()));
                    match (&event, making) {
                        // No entry for it yet: the slot reads null and is not
                        // counted made, so the record's event, which writes
                        // the same words, makes it. (Or the texture could not
                        // be shown.) It shows nothing of the registry.
                        (None, _) => {
                            publication = Ok(0);
                            crate::texevents::unshown(handle);
                        }
                        (Some(_), Some(m)) => crate::texevents::slot_made(m),
                        (Some(_), None) => {}
                    }
                    event.map(|(kept, _, shape)| (kept, 0, shape))
                } else {
                    match make_inner(&view, at) {
                        Ok(Some((kept, shift, shape, found))) => {
                            if want_watched {
                                made_found = found;
                            }
                            Some((kept, shift, shape))
                        }
                        Ok(None) => None,
                        Err(error) => {
                            publication = Err(error);
                            None
                        }
                    }
                };
                (kept, capture.finish())
            };
            if paging.is_some()
                && let Ok(key) = &mut publication
            {
                // Not made: the record makes it again once it is resident.
                *key = 0;
            }
            let (stand_in, fallback_shape) = if elided {
                (None, null_kind_shape(null_kind))
            } else if kept.is_none() && !self.sampler {
                let at = self.shadow.as_ref().map_or_else(|| self.cpu(index), |shadow| shadow.at(index));
                neutral_for(&view, at)
            } else {
                (None, 0)
            };
            if !elided {
                self.publish_slot(index);
                if null_kind != NULL_KIND_OTHER
                    && let Some(kind) = self.null_kind.get(index as usize)
                {
                    kind.store(null_kind, std::sync::atomic::Ordering::Relaxed);
                }
            }
            // A shader view the title placed at an object's memory, made
            // at its write.
            #[cfg(feature = "diagnostics")]
            if by == By::Write && !event && matches!(&view, View::Placed(false, resource, _) if resource[0] != 1) {
                use std::sync::atomic::Ordering::Relaxed;
                super::super::MAKINGS[super::super::PLACED_AT_WRITE].fetch_add(1, Relaxed);
                if kept.is_none() {
                    super::super::MAKINGS[super::super::PLACED_AT_WRITE_NULL].fetch_add(1, Relaxed);
                }
            }
            let shift = kept.as_ref().map_or(0, |k| k.1);
            let shape = kept.as_ref().map_or(fallback_shape, |k| k.2);
            let slot_null = kept.as_ref().map_or(NULL_KIND_OTHER, |k| made_null_kind(&view, k.2));
            let kept = kept.map(|k| k.0);
            // A title slot keeps why it reads nothing for the draws that
            // read it later; a texture not copied yet is copied by then.
            #[cfg(feature = "diagnostics")]
            self.set_null_why(index, Some(crate::nullviews::last()).filter(|&w| w != crate::nullviews::NOT_FILLED).unwrap_or(0));
            let displaced = self.replace_kept(index, kept.flatten().or(stand_in.map(KeptResource::from)));
            self.set_slot_shape(index, shape);
            if let Some(sk) = self.slot_null_kind.get(index as usize)
                && sk.load(std::sync::atomic::Ordering::Relaxed) != slot_null
            {
                sk.store(slot_null, std::sync::atomic::Ordering::Relaxed);
            }
            // Write shift after `replace_kept` so `set_shift` and
            // `note_buffer_with` (both write-combined stores) are not
            // separated by `self.kept[index]`'s LOCK instruction.
            self.set_shift(index, shift);
            if publish_late {
                // The descriptor before its stride. The slotfree fence
                // protects reuse by the GPU, including writes to
                // write-combined mappings.
                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                self.note_buffer_with(index, Some((&view, by)), elements, res_is_buffer);
            }
            if let (Some(slots), Ok(key)) = (&self.ready_slots, &publication)
                && *key != 0
                && *key != REMADE_AWAY
            {
                // Listed before it is published: a sweep that finds the key
                // published finds the slot listed.
                let made_ready = &self.made_ready;
                slots.note(*key, index, |at| {
                    made_ready.get(at as usize).map_or(0, |r| r.load(std::sync::atomic::Ordering::Relaxed))
                });
            }
            publish_mirror_key(&mut made, ready, &self.changed, index, publication);
            let paged = paging.is_some();
            match paging {
                Some(Some(fence)) => queue_paging_slot((self.paging_id, index), handle, fence),
                // Overwritten: an earlier wait for paging is over.
                None if paging_slots_waiting() => {
                    remove_paging_slot((self.paging_id, index), None);
                }
                _ => {}
            }
            if let Some(slot) = sampler_slot
                && matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
            {
                slot.store(made.get(), std::sync::atomic::Ordering::Release);
            }
            // The descriptor, its hold and both fast paths are now published.
            // Keep the old reference locally until after unlocking, so neither
            // the retirement queue nor a final COM release blocks this stripe.
            drop(made);
            if let Some(old) = displaced {
                old.retire();
            }
            if let Some((address, len)) = ahead {
                hand_ahead(address, len);
            }
            if publication.is_err() && by == By::HeapPass {
                // Drop any old pick. Looking up the copy again here could
                // associate a new upload with the neutral descriptor.
                return (None, None);
            }
            if want_watched && !paged {
                watched = watched_from_found(&view, made_found, res_buffer_bytes);
            }
        }
        (Some(view), watched)
    }

    /// Skips the heap's making lock when the sampler already shows this record.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn mirror_sampler_fast(&self, index: u32, handle: u64) {
        if let Some(slot) = self.sampler_made.get(index as usize) {
            let [tag, i, generation] = super::super::read_record::<3>(handle);
            let key = u64::from(generation) << 32 | u64::from(i);
            if tag == VIEW_TAG && key != 0 && slot.load(std::sync::atomic::Ordering::Acquire) == key {
                return;
            }
        }
        let _ = self.mirror(index, handle, false);
    }

    /// Whether host slot `index` shows `buffer`; `None` if it shows no
    /// resource (diagnostics: a buffer view's slot must show the host copy
    /// that is brought up to date for it).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn shows(&self, index: u32, buffer: &ID3D12Resource) -> Option<bool> {
        let kept = self.kept.get(index as usize)?.lock().unwrap_or_else(|e| e.into_inner());
        let shown = kept.as_ref()?;
        Some(windows::core::Interface::as_raw(&**shown) == windows::core::Interface::as_raw(buffer))
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        if index >= self.count {
            return None;
        }
        let key = self.made.lock(index).get();
        if key == 0 {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// What a shader that picks title slot `index` of this view heap reads
    /// there, in a line (diagnostics, `LARP_DUMP_DRAW_BYTES` `slot@`):
    /// whether the host slot is null (it holds no resource: a null view,
    /// which reads zeros), else the resource it views (dimension, size,
    /// levels, format); the view it was made from, and whether that is the
    /// one the title's slot (`handle`) holds now; why a placed texture view
    /// reads nothing; and for a texture of `crate::texevents` whether its
    /// first copy has drained. As now, on the
    /// thread that records the draw; slots that wait for a texture's host
    /// copy are made at submission (`crate::descriptor::make_waiting`).
    /// What [`HostHeap::describe_pick`] says of title slot `index`, as
    /// numbers to tell a change by (`crate::pickwatch`): the view the host
    /// slot was made from (0 none), the resource it holds (0 none), the
    /// view the title's slot (`handle`) holds now (0 none of ours), and its
    /// texture's state if the registry's (1 its first copy drained, 2 not,
    /// 3 no entry; 0 not the registry's). All 0 with 4 for a slot past the
    /// title's or a sampler heap.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pick_key(&self, index: u32, handle: Option<u64>) -> (u64, usize, u64, u8) {
        let end = larp_shader::emit::view_title_limit();
        if self.sampler || index >= self.count || (end != 0 && index >= end) {
            return (0, 0, 0, 4);
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self
            .kept
            .get(index as usize)
            .and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|r| windows::core::Interface::as_raw(&**r) as usize))
            .unwrap_or(0);
        let title = handle.filter(|&h| h != 0).map_or(0, |h| {
            let [tag, i, generation] = super::super::read_record::<3>(h);
            if tag == VIEW_TAG { u64::from(generation) << 32 | u64::from(i) } else { 0 }
        });
        let ready = match view_at(title as u32, (title >> 32) as u32).filter(crate::texevents::takes) {
            Some(view) => match crate::texevents::peek_ready(&view) {
                Some(true) => 1,
                Some(false) => 2,
                None => 3,
            },
            None => 0,
        };
        (made, kept, title, ready)
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_pick(&self, index: u32, handle: Option<u64>) -> String {
        use std::fmt::Write as _;
        if self.sampler {
            return "a sampler heap".to_owned();
        }
        // A computed index is clamped to the end of the host's title slots
        // (`larp_shader::emit::view_title_limit`), a null slot.
        let end = larp_shader::emit::view_title_limit();
        if end != 0 && index >= end {
            return format!(
                "CLAMPED: past the host's title slots (they end at {end}; the title's heap has {}): the program reads \
                 the null slot, zeros",
                self.count
            );
        }
        if index >= self.count {
            return format!(
                "past the title's {} slots: one of the host's own (the null slot ends the title's)",
                self.count
            );
        }
        let made = if index < self.count { self.made.lock(index).get() } else { 0 };
        let kept = self.kept.get(index as usize).and_then(|k| k.lock().unwrap_or_else(|e| e.into_inner()).clone());
        let mut text = String::new();
        match &kept {
            None => text.push_str("NULL (holds no resource: reads zeros)"),
            Some(resource) => {
                // SAFETY: a live resource the slot holds.
                let d = unsafe { resource.GetDesc() };
                let _ = write!(
                    text,
                    "holds {:?} {}x{}x{} levels {} format {}",
                    d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0
                );
            }
        }
        // The view in the title's slot now, and the one the host slot was
        // made from.
        let title = handle.filter(|&h| h != 0).map(|h| {
            let [tag, i, generation] = super::super::read_record::<3>(h);
            (tag == VIEW_TAG).then_some(u64::from(generation) << 32 | u64::from(i))
        });
        match made {
            0 => text.push_str("; made from nothing (never made, left null, or waiting)"),
            key => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; made from {words}");
            }
        }
        match title {
            None => text.push_str("; no title slot"),
            Some(None) => text.push_str("; the title's slot holds no view of ours"),
            Some(Some(key)) if key == made => text.push_str("; the title's slot holds that view"),
            Some(Some(key)) => {
                let view = view_at(key as u32, (key >> 32) as u32);
                let words: String = view.map_or("a view gone since".to_owned(), |v| format!("{v:?}")).chars().take(200).collect();
                let _ = write!(text, "; the title's slot holds ANOTHER view: {words}");
            }
        }
        let why = self.null_why(index);
        if why == crate::nullviews::MISMATCH {
            let _ = write!(text, "; {}", crate::nullviews::name(why));
        } else if why != 0 {
            let _ = write!(text, "; reads nothing: {}", crate::nullviews::name(why));
        }
        // How far its texture is filled.
        let current = title.flatten().and_then(|key| view_at(key as u32, (key >> 32) as u32));
        if let Some(view) = current.as_ref().filter(|v| crate::texevents::takes(v)) {
            let _ = write!(
                text,
                "; registry texture: {}",
                match crate::texevents::peek_ready(view) {
                    Some(true) => "first copy drained",
                    Some(false) => "first copy NOT drained",
                    None => "NO entry of that description at its address",
                }
            );
        }
        text
    }
}
