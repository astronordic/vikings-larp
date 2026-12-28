//! `State`: root arguments in place of descriptor tables.

use super::*;

impl State {
    #[inline]
    pub(super) fn table_raw_slot_checked(
        &mut self,
        key: (usize, usize, u64, u64, bool),
        make: impl FnOnce(&mut Self) -> Option<RawSlot>,
    ) -> Option<(RawSlot, bool)> {
        // `LARP_CONST_RAW_SRV_CACHE` (default on, larp-more-better v0.7.0's
        // name for this per-list dedup): off makes a fresh slot every time.
        if !crate::perf_flags::const_raw_srv_cache() {
            return Some((make(self)?, true));
        }
        if let Some(&slot) = self.table_const_raw_srv.get(&key) {
            return Some((RawSlot::Found(slot), false));
        }
        let view = make(self)?;
        if let Some(slot) = view.shown() {
            self.table_const_raw_srv.insert(key, slot);
        }
        Some((view, true))
    }

    pub(super) fn table_raw_at(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        in_bundle: bool,
    ) -> Option<(RawSlot, bool)> {
        if self.flags.host_view_cache {
            let found = self.raw_view(heap_key, host, buffer, offset, len, in_bundle)?;
            let made = found.made();
            return Some((found, made));
        }
        self.table_raw_slot_checked((heap_key, buffer.as_raw() as usize, offset, len, in_bundle), |state| {
            let slot = state.single(heap_key, host)?;
            if state.write_raw_srv(host, slot, buffer, offset, len, in_bundle) {
                Some(RawSlot::Made(slot))
            } else {
                Some(RawSlot::Refused(slot))
            }
        })
    }

    /// Constant records can be promoted to CBVs or reinterpreted as SRVs.
    /// Only return None when a submission-time CPU fill is safe. Refresh
    /// orders a flight through a different copy before this copy's upload.
    pub(super) fn promoted_constant_shadow(
        &mut self,
        list: &HostList,
        address: u64,
        len: u64,
    ) -> Lookup<&std::sync::Arc<crate::shadow::Shadow>> {
        let source = if crate::heapfeed::holds(address, len) {
            if !crate::heapfeed::touches_cards_own(address, len) {
                return Ok(None);
            }
            PromotedSource::Card
        } else if crate::pieces::holds(address, len) || crate::regions::owned(address as usize, len as usize) {
            PromotedSource::Card
        } else {
            promoted_mirror_source(list, address, len)
        };
        let shadow = source.shadow(|| self.memo.find_ref(address, len, Asker::Constants))?;
        if let Some(shadow) = shadow {
            shadow.refresh(list, address, len, Ask::sized(Who::TableCbv, len));
        }
        Ok(shadow)
    }

    /// Resolves a promoted static table CBV `(table_slot, entry)` to a
    /// guaranteed 256-byte-aligned GPU virtual address for `Set*RootConstantBufferView`.
    #[cfg(test)]
    pub(super) fn promoted_cbv_gpu(&mut self, list: &HostList, compute: bool, table_slot: u8, entry: u32) -> Result<u64, UploadUnavailable> {
        let mut steady = true;
        self.promoted_cbv_gpu_tracked(list, compute, table_slot, entry, &[], &mut steady)
    }

    pub(super) fn promoted_cbv_gpu_tracked(
        &mut self,
        list: &HostList,
        compute: bool,
        table_slot: u8,
        entry: u32,
        reads: &[(u8, u32, u32, u32)],
        steady_out: &mut bool,
    ) -> Result<u64, UploadUnavailable> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            return Ok(crate::shadow::zeros().unwrap_or(0));
        };
        let handle = table.wrapping_add(u64::from(entry) * 32);
        let (address, size) = match crate::descriptor::record_from_words(crate::descriptor::record_words(handle)) {
            Some(crate::descriptor::DecodedRecord::Constant(address, size)) => (address, size),
            Some(crate::descriptor::DecodedRecord::Staged(r)) => match crate::descriptor::view_of_record(&r) {
                Some(View::Constant(address, size)) => (address, size),
                _ => return Ok(crate::shadow::zeros().unwrap_or(0)),
            },
            None => return Ok(crate::shadow::zeros().unwrap_or(0)),
        };
        // Check before direct binding or looking up (address, size). A
        // different shader may have cached a shorter copy of the same view.
        if address != 0 && size != 0 && let Some(need) = fixed_cbv_padding(reads, table_slot, entry, size) {
            *steady_out = false;
            let len = u64::from(size);
            if let Some(shadow) = self.promoted_constant_shadow(list, address, len)? {
                return list.card_srv_padded(shadow, address, len, need).ok_or(UploadUnavailable);
            }
            let (_, _, gpu, to) = list.scratch_view(need).ok_or(UploadUnavailable)?;
            // SAFETY: the fill owns the prefix, the rest of this fresh
            // allocation is mapped and reserved through the final read.
            unsafe { std::ptr::write_bytes(to.add(size as usize), 0, (need - len) as usize) };
            list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
            return Ok(gpu);
        }
        self.promoted_constant_gpu(list, address, size, steady_out)
    }

    pub(super) fn promoted_constant_gpu(
        &mut self,
        list: &HostList,
        address: u64,
        size: u32,
        steady_out: &mut bool,
    ) -> Result<u64, UploadUnavailable> {
        if address == 0 || size == 0 {
            return Ok(crate::shadow::zeros().unwrap_or(0));
        }
        let need = u64::from(size).next_multiple_of(256);
        let pad_tail = |to: *mut u8| {
            let tail = (need as usize).saturating_sub(size as usize);
            if tail > 0 {
                // SAFETY: `scratch_view(need)` reserves `need` bytes starting at `to`.
                unsafe { std::ptr::write_bytes(to.add(size as usize), 0, tail) };
            }
        };
        // Use the fed heap directly when aligned. Only CPU-written ranges can
        // use cached scratch when a copy is needed.
        if let Some(shadow) = crate::heapfeed::copy_holding(address, u64::from(size)) {
            hold_fed_once(&mut self.fed_held, list, shadow, address, u64::from(size), Who::TableCbv);
            let gpu = shadow.gpu(address);
            if gpu % 256 == 0 && shadow.room(address) >= need {
                return Ok(gpu);
            }
            if crate::heapfeed::touches_cards_own(address, u64::from(size)) {
                *steady_out = false;
                return Ok(list
                    .card_srv_padded(shadow, address, u64::from(size), need)
                    .or_else(|| list.card_constants(shadow, address, u64::from(size)))
                    .unwrap_or_else(|| crate::shadow::zeros().unwrap_or(0)));
            }
            if let Some(&cached) = self.cbv_gpu_cache.get(&(address, size)) {
                return Ok(cached);
            }
            if let Some((_, _, sg, to)) = list.scratch_view(need) {
                list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
                pad_tail(to);
                self.cbv_gpu_cache.insert((address, size), sg);
                return Ok(sg);
            }
            // A full-length promoted SRV also reaches this CBV path.
            PromotedNull::Missed.mark(steady_out);
            return Ok(crate::shadow::zeros().unwrap_or(0));
        }
        // Fast path 2: per-list cache for upload blocks, unwritten pieces, aligned
        // on-card buffers (scoped by prepare_cbv_cache),
        // and deferred CPU scratch fills.
        if let Some(&cached) = self.cbv_gpu_cache.get(&(address, size)) {
            return Ok(cached);
        }
        // Upload block handed out by this list (if 256-byte aligned).
        if !self.upload_blocks.is_empty()
            && let Some((_, gpu)) = self.upload_view(list, address)
            && gpu % 256 == 0
        {
            self.cbv_gpu_cache.insert((address, size), gpu);
            return Ok(gpu);
        }
        if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size))? {
            let gpu = shadow.gpu(address);
            if gpu % 256 == 0 && shadow.room(address) >= need {
                self.cbv_gpu_cache.insert((address, size), gpu);
                return Ok(gpu);
            }
            if shadow.pieces_buffer()
                && let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants)
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                // SAFETY: `need` bytes of list scratch held until reset.
                let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
                if crate::host::read_title(from as *const u8, into) {
                    pad_tail(to);
                    self.cbv_gpu_cache.insert((address, size), sg);
                    return Ok(sg);
                }
            }
            *steady_out = false;
            return list
                .card_srv_padded(shadow, address, u64::from(size), need)
                .or_else(|| list.card_constants(shadow, address, u64::from(size)))
                .ok_or(UploadUnavailable);
        }
        if crate::regions::touches_owned(address as usize, size as usize) {
            crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
        }
        if let Some((_, _, sg, to)) = list.scratch_view(need) {
            list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
            pad_tail(to);
            self.cbv_gpu_cache.insert((address, size), sg);
            return Ok(sg);
        }
        PromotedNull::Missed.mark(steady_out);
        Ok(crate::shadow::zeros().unwrap_or(0))
    }

    pub(super) fn cached_srv(&self, key: (u32, u32, u32)) -> Option<(u64, u32)> {
        self.srv_gpu_cache.get(&key).or_else(|| self.srv_pad_gpu_cache.get(&key)).copied()
    }

    /// Even a piece's system copy stops representing it after a GPU write.
    /// Only direct views may use the longer-lived descriptor cache.
    pub(super) fn cache_srv_snapshot(&mut self, key: (u32, u32, u32), gpu: u64) -> (u64, u32) {
        let binding = (gpu, 0);
        if gpu != 0 {
            self.srv_pad_gpu_cache.insert(key, binding);
        }
        binding
    }

    /// A failed allocation may bind the real, nonzero VA of the zero buffer.
    /// Decide whether to cache the snapshot before substituting that VA.
    pub(super) fn bind_srv_snapshot(
        &mut self,
        key: (u32, u32, u32),
        gpu: Option<u64>,
        zeros: impl FnOnce(PromotedNull) -> (u64, u32),
    ) -> (u64, u32) {
        match gpu {
            Some(va) if va != 0 => self.cache_srv_snapshot(key, va),
            _ => zeros(PromotedNull::Missed),
        }
    }

    pub(super) fn pad_unwritten_piece(
        &mut self,
        key: (u32, u32, u32),
        from: u64,
        copy_len: usize,
        gpu: u64,
        scratch: &mut [u8],
    ) -> Option<(u64, u32)> {
        let (bytes, padding) = scratch.split_at_mut(copy_len);
        if !crate::host::read_title(from as *const u8, bytes) {
            return None;
        }
        padding.fill(0);
        Some(self.cache_srv_snapshot(key, gpu))
    }

    /// Resolves a promoted static constant-offset read-only table buffer SRV
    /// `(table_slot, entry, max_bytes)` to a guaranteed 16-byte-aligned
    /// `(gpu_va, bias)` pair for `Set*RootShaderResourceView`, where `bias`
    /// (`0, 4, 8, or 12`) is packed into `USER_PROMOTED_SRV_SHIFTS`.
    ///
    /// Guarantees at least `need = max_bytes.max(16) <= 65536` live bytes from
    /// `gpu_va + bias` with deterministic zero-padding for any truncated view
    /// (`0 < len < need`), so an unbounded D3D12 root SRV can never page-fault
    /// or read stale tail bytes past the title's buffer bounds. A view that
    /// holds the `max_bytes` its program reads is bound where it lies, also
    /// where they are fewer than 16 (`LARP_PROMOTED_SRV_EXACT`).
    pub(super) fn promoted_srv_gpu(
        &mut self,
        list: &HostList,
        compute: bool,
        table_slot: u8,
        entry: u32,
        max_bytes: u32,
        steady_out: &mut bool,
    ) -> Result<(u64, u32), UploadUnavailable> {
        let mut zeros = |why: PromotedNull| {
            why.mark(steady_out);
            (crate::shadow::zeros().unwrap_or(0), 0u32)
        };
        let need = u64::from(max_bytes.max(16));
        // What a view has to hold of it to be bound where it lies.
        let read = if crate::perf_flags::promoted_srv_exact() { u64::from(max_bytes.max(4)) } else { need };
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
            return Ok(zeros(PromotedNull::Described));
        };
        let handle = table.wrapping_add(u64::from(entry) * 32);
        let Some(decoded) = crate::descriptor::record_from_words(crate::descriptor::record_words(handle)) else {
            return Ok(zeros(PromotedNull::Described));
        };
        let r = match decoded {
            crate::descriptor::DecodedRecord::Staged(r) => r,
            crate::descriptor::DecodedRecord::Constant(address, size) => {
                if address == 0 || size == 0 || !address.is_multiple_of(4) {
                    return Ok(zeros(PromotedNull::Described));
                }
                if u64::from(size) >= need {
                    self.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), crate::descriptor::stage::seq());
                    // The same coherent snapshot must supply both the size
                    // proof above and the address used for this promotion.
                    return Ok((self.promoted_constant_gpu(list, address, size, steady_out)?, 0));
                }
                if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size))? {
                    let gpu = list.card_srv_padded(shadow, address, u64::from(size), need).ok_or(UploadUnavailable)?;
                    *steady_out = false;
                    return Ok((gpu, 0));
                }
                if let Some((_, _, sg, to)) = list.scratch_view(need) {
                    let copy_len = size as usize;
                    // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                    unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                    list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillTable);
                    *steady_out = false;
                    return Ok((sg, 0));
                }
                return Ok(zeros(PromotedNull::Missed));
            }
        };
        // Fast path 1: fed graphics heap (`carried_bytes`, zero locks, zero staging).
        if let Some((at, len)) = crate::descriptor::stage::carried_bytes(&r) {
            if len == 0 || !at.is_multiple_of(4) {
                return Ok(zeros(PromotedNull::Described));
            }
            let view_len = u64::from(len);
            if view_len >= read
                && let Some(copy) = crate::heapfeed::copy_holding(at, read)
            {
                let offset = copy.offset(at);
                let gpu = copy.gpu(at);
                let bias = (offset & 15) as u32;
                if offset >= u64::from(bias) && gpu >= u64::from(bias) && copy.left(at) >= read {
                    hold_fed_once(&mut self.fed_held, list, copy, at, read, Who::TableSrv);
                    return Ok((gpu - u64::from(bias), bias));
                }
            }
            if crate::heapfeed::holds(at, view_len) {
                let copy_len = view_len.min(need);
                let pad_key = (at, len, max_bytes);
                if !crate::heapfeed::touches_cards_own(at, copy_len) {
                    if let Some(&sg) = self.fed_srv_pad_cache.get(&pad_key) {
                        return Ok((sg, 0));
                    }
                    if let Some((_, _, sg, to)) = list.scratch_view(need) {
                        let copy_len = copy_len as usize;
                        // SAFETY: scratch is mapped for `need` bytes and copy_len <= need.
                        unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                        list.defer_fill(to, at as *const u8, copy_len, crate::host::StepFrom::FillTable);
                        self.fed_srv_pad_cache.insert(pad_key, sg);
                        return Ok((sg, 0));
                    }
                    return Ok(zeros(PromotedNull::Missed));
                }
                if let Some(&sg) = self.fed_pad_gpu_cache.get(&pad_key) {
                    return Ok((sg, 0));
                }
                if let Some(copy) = crate::heapfeed::copy_holding(at, copy_len) {
                    hold_fed_once(&mut self.fed_held, list, copy, at, copy_len, Who::TableSrv);
                    let Some(va) = list.card_srv_padded(copy, at, copy_len, need).filter(|&va| va != 0) else {
                        return Ok(zeros(PromotedNull::Missed));
                    };
                    self.fed_pad_gpu_cache.insert(pad_key, va);
                    return Ok((va, 0));
                }
                return Ok(zeros(PromotedNull::Missed));
            }
        }
        // Fast path 2: per-list cache keyed by immutable descriptor `(i, generation, max_bytes)`.
        let cache_key = (r.i, r.generation, max_bytes);
        if let Some(cached) = self.cached_srv(cache_key) {
            return Ok(cached);
        }
        let Some(view) = crate::descriptor::view_of_record(&r) else {
            return Ok(zeros(PromotedNull::Missed));
        };
        if !self.upload_blocks.is_empty()
            && let Some((address, len)) = crate::descriptor::host::buffer_range(&view)
            && len > 0
            && address.is_multiple_of(4)
            && let Some((offset, gpu, block_left)) = self.upload_view_left(list, address)
        {
            let view_len = u64::from(len);
            let bias = (offset & 15) as u32;
            if view_len >= read && block_left >= read && offset >= u64::from(bias) && gpu >= u64::from(bias) {
                let ans = (gpu - u64::from(bias), bias);
                self.srv_gpu_cache.insert(cache_key, ans);
                return Ok(ans);
            }
            let copy_len = view_len.min(block_left).min(need) as usize;
            if copy_len > 0
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillUpload);
                *steady_out = false;
                return Ok((sg, 0));
            }
            return Ok(zeros(PromotedNull::Missed));
        }
        if let Some((shadow, address, len)) = crate::descriptor::host::try_buffer_copy(&view)? {
            if len == 0 || !address.is_multiple_of(4) || crate::shadow::in_null_page(address) {
                return Ok(zeros(PromotedNull::Described));
            }
            let left = shadow.left(address);
            let refresh_len = len.min(left);
            if refresh_len == 0 {
                return Ok(zeros(PromotedNull::Missed));
            }
            let gpu = shadow.gpu(address);
            let offset = shadow.offset(address);
            let bias = (offset & 15) as u32;
            let direct_ok = len >= read && left >= read && offset >= u64::from(bias) && gpu >= u64::from(bias);
            let copy_len = refresh_len.min(need);
            if !direct_ok
                && !shadow.only_held()
                && !crate::regions::owned(address as usize, copy_len as usize)
                && !crate::pieces::holds(address, copy_len)
                && promoted_mirror_source(list, address, copy_len) == PromotedSource::Cpu
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                let copy_len = copy_len as usize;
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                unsafe { std::ptr::write_bytes(to.add(copy_len), 0, need as usize - copy_len) };
                list.defer_fill(to, address as *const u8, copy_len, crate::host::StepFrom::FillTable);
                return Ok(self.bind_srv_snapshot(cache_key, Some(sg), zeros));
            }
            if !direct_ok
                && shadow.pieces_buffer()
                && let Some(from) = crate::pieces::readable_unwritten(address, copy_len, crate::pieces::Reader::Constants)
                && let Some((_, _, sg, to)) = list.scratch_view(need)
            {
                // SAFETY: `to` is mapped for `need` bytes on an upload heap.
                let scratch = unsafe { std::slice::from_raw_parts_mut(to, need as usize) };
                if let Some(binding) = self.pad_unwritten_piece(cache_key, from, copy_len as usize, sg, scratch) {
                    if sg == 0 {
                        *steady_out = false;
                    }
                    return Ok(binding);
                }
            }
            if shadow.only_held() {
                shadow.owned_use(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
            } else {
                shadow.refresh(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
            }
            if direct_ok {
                let ans = (gpu - u64::from(bias), bias);
                self.srv_gpu_cache.insert(cache_key, ans);
                return Ok(ans);
            }
            if copy_len == 0 && crate::host::shadow_pad_elide() {
                return Ok(zeros(PromotedNull::Missed));
            }
            let gpu = list.card_srv_padded(&shadow, address, copy_len, need);
            return Ok(self.bind_srv_snapshot(cache_key, gpu, zeros));
        }
        // try_buffer_copy also returns None for a valid buffer whose
        // backing copy isn't available yet. Only the descriptor is stable.
        let why = match crate::descriptor::host::buffer_range(&view) {
            Some((at, len)) if len != 0 && at.is_multiple_of(4) && !crate::shadow::in_null_page(at) => PromotedNull::Missed,
            _ => PromotedNull::Described,
        };
        Ok(zeros(why))
    }

    /// Lazily allocates (at most once per `(heap_key, encoded_shape)` per list)
    /// a shape-matched null SRV slot in `host`.
    pub(super) fn null_srv_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
    ) -> Option<u32> {
        if let Some(&slot) = self.null_shape_slots.get(&(heap_key, encoded_shape)) {
            return Some(slot);
        }
        let slot = self.single(heap_key, host)?;
        host.null_srv_of_shape(slot, encoded_shape);
        self.null_shape_slots.insert((heap_key, encoded_shape), slot);
        Some(slot)
    }

    /// Lazily allocates (at most once per shape per list) a null texture UAV
    /// slot of `encoded_shape` in `host`, for a promoted table UAV whose
    /// entry holds no unordered access view of that kind.
    pub(super) fn null_uav_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
    ) -> Option<u32> {
        // (No SRV shape has this bit: the two kinds share the map.)
        let key = (heap_key, (encoded_shape & 0x3F) | crate::descriptor::host::UAV_SHAPE);
        if let Some(&slot) = self.null_shape_slots.get(&key) {
            return Some(slot);
        }
        let slot = self.single(heap_key, host)?;
        host.null_uav_of_shape(slot, encoded_shape);
        self.null_shape_slots.insert(key, slot);
        Some(slot)
    }

    /// The null slot a promoted table view of `kind` and `encoded_shape`
    /// binds where its entry holds no such view.
    pub(super) fn null_view_of_shape(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
        kind: ResourceType,
    ) -> Option<u32> {
        if kind == ResourceType::Uav {
            self.null_uav_of_shape(heap_key, host, encoded_shape)
        } else {
            self.null_srv_of_shape(heap_key, host, encoded_shape)
        }
    }

    /// [`Self::null_view_of_shape`] as a promoted table view's answer,
    /// `(slot, bias)`. A [`PromotedNull::Missed`] null also clears
    /// `steady_out`, so the promoted stage cache never replays it.
    pub(super) fn promoted_null(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        encoded_shape: u8,
        kind: ResourceType,
        why: PromotedNull,
        steady_out: &mut bool,
    ) -> Option<(u32, u32)> {
        why.mark(steady_out);
        let slot = self.null_view_of_shape(heap_key, host, encoded_shape, kind)?;
        Some((slot, 0))
    }

    /// `n` consecutive dynamic slots of `host` for a bundle, held until
    /// the list is reset: cut from a run taken [`BUNDLE_SLOTS_AT_ONCE`] at
    /// once (one lock of the heap's allocator per run, not per bundle).
    pub(super) fn bundle_run(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap, n: u32) -> Option<u32> {
        if n == 0 {
            return None;
        }
        if let Some(first) = self.bundle_slots.run(heap_key, n)
            .or_else(|| self.singles.run(heap_key, n))
        {
            return Some(first);
        }
        let (first, taken) = host.dynamic_bundle(n, BUNDLE_SLOTS_AT_ONCE)?;
        self.hold_bundle_batch(heap_key, first, n, taken);
        Some(first)
    }

    /// Records a bundle's grant of `taken` slots from `first` (of which it
    /// uses `n`) and keeps the better unused tails for later bundles and
    /// singles. Adapted from VODKA v0.8.0 (#4007), GPL-3.0-or-later.
    pub(super) fn hold_bundle_batch(&mut self, heap_key: usize, first: u32, n: u32, taken: u32) {
        self.dynamic.push((heap_key, first, taken));
        // An exact allocation (e.g. a 48-view SRV bundle) has no tail to
        // cache. Replacing either cursor would strand its slots until reset.
        if taken == n {
            return;
        }
        // The unused tail still belongs to this list. Keep the larger old
        // tail for singles rather than stranding it behind the next bundle.
        if self.bundle_slots.remaining.len() > self.singles.remaining.len() {
            std::mem::swap(&mut self.singles, &mut self.bundle_slots);
        }
        // Under pressure the heap grants less than a full batch: a fresh
        // tail shorter than the displaced one of the same heap stays unused
        // (still recorded above until the list retires) rather than strand it.
        let remaining = first + n..first + taken;
        if self.bundle_slots.heap == heap_key && self.bundle_slots.remaining.len() > remaining.len() {
            return;
        }
        self.bundle_slots = SingleSlots { heap: heap_key, remaining };
    }

    /// Sample after the record read. A prior binding can have moved or
    /// published a slot since bind prepared its memo and fallback caches.
    pub(super) fn bundle_scope(&self, list: &HostList, heap_key: usize) -> Option<PromotedStageEpoch> {
        use crate::descriptor::stage;
        let (list_id, refresh_epoch) = list.refresh_key();
        let live_serial = self.live.serial();
        let moved = stage::moved();
        let seq = stage::seq();
        let published = stage::published();
        let objects_emptied = self.seen.objects_emptied;
        let scope = StagedScope { heap_key, list_id, live_serial, moved, seq, published };
        if self.staged_memo.scope != scope
            || self.table_srv_cache_key != (list_id, refresh_epoch, seq, objects_emptied, moved)
            || self.placeholder_epoch != published
        {
            return None;
        }
        Some(PromotedStageEpoch {
            list_id, refresh_epoch, indirect_epoch: list.indirect_epoch(), stage_seq: seq,
            stage_moved: moved, published, texture_writes: list.texture_writes(),
            objects_emptied, live_serial, heap_key,
        })
    }

    /// Only a single valid view table can use the batched read. Always
    /// resample the bytes, even on a ring refill at the very same address.
    pub(super) fn read_bundle_records(
        &self,
        compute: bool,
        heap: &crate::descriptor::Heap,
        bundle: &crate::pipeline::host::BundlePlan,
        records: &mut [[u64; 4]; BUNDLE_RECORDS],
    ) -> Option<()> {
        let n = bundle.entries.len();
        if n > BUNDLE_RECORDS || usize::from(bundle.count) > BUNDLE_RECORDS {
            return None;
        }
        let root = bundle.entries.first()?.2;
        let &Root::Table(table) = self.roots_ref(compute).get(usize::from(root))? else { return None };
        heap.index(table)?;
        let in_heap = view_records_in(heap, table);
        let mut handles = [0; BUNDLE_RECORDS];
        for (handle, &(_, _, slot, entry, _)) in handles.iter_mut().zip(&bundle.entries) {
            if root != slot || entry >= in_heap {
                return None;
            }
            *handle = table + u64::from(entry) * 32;
        }
        crate::descriptor::read_records_handles(&handles[..n], &mut records[..n]);
        Some(())
    }

    /// Resolve each view (including readability and ownership) unless an
    /// exact SRV record hit still has every proof from the previous bind.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn promoted_bundle_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        compute: bool,
        bundle: &crate::pipeline::host::BundlePlan,
        kind: ResourceType,
        shifts_out: &mut u32,
        steady_out: &mut bool,
    ) -> Option<u32> {
        let mut records = [[0; 4]; BUNDLE_RECORDS];
        let batch = kind == ResourceType::Srv && staged_here.is_some() && bundle_record_cache_enabled()
            && self.read_bundle_records(compute, heap, bundle, &mut records).is_some();
        let records = if batch { &records[..bundle.entries.len()] } else { &[][..] };
        let mut pending = None;
        if batch && let Some(scope) = self.bundle_scope(list, heap_key) {
            let idx = BundleRecordCache::set(std::ptr::from_ref(bundle) as usize, heap_key, records);
            self.bundle_records.sync(scope);
            if let Some((first, shifts)) = self.bundle_records.lookup(idx, bundle, records) {
                *shifts_out |= shifts;
                return Some(first);
            }
            pending = Some((scope, idx));
        }
        let mut inline: BundleSlots = [u32::MAX; BUNDLE_INLINE];
        // Bundle resolution precedes user data assembly. Share its scratch
        // for sparse spans, keeping the common inline case local.
        let mut wide = if usize::from(bundle.count) > BUNDLE_INLINE {
            std::mem::take(&mut self.scratch.values)
        } else {
            Vec::new()
        };
        let slots = bundle_slots(bundle.count, &mut inline, &mut wide);
        // Cache only the bundle's contribution, never shifts from earlier roots.
        let mut shifts = 0;
        let mut pre_read = records.iter().copied();
        let all = resolve_bundle_entries(
            bundle,
            slots,
            &mut shifts,
            steady_out,
            |table_slot, entry, encoded_shape, steady| {
                self.promoted_table_view_slot(
                    list, host, heap, heap_key, staged_here, compute, table_slot, entry, encoded_shape, kind,
                    true, pre_read.next(), steady,
                )
            },
        );
        if !all {
            return None;
        }
        *shifts_out |= shifts;
        // A register of the range the shader does not declare: a null view.
        if slots.contains(&u32::MAX) {
            let null = if kind == ResourceType::Uav {
                self.null_uav_of_shape(heap_key, host, 2)
            } else {
                self.null_srv_of_shape(heap_key, host, 2)
            };
            let null = null?;
            slots.iter_mut().filter(|s| **s == u32::MAX).for_each(|s| *s = null);
        }
        // Promoted descriptors bypass the bindless list. Check even on
        // cache hits and contiguous runs, without changing slot lifetimes.
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            crate::shows::listed(slots, |slot| host.cpu(slot).ptr, || {
                format!("promoted table on pipeline {:#x}", self.pipeline)
            });
        }
        static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // Each slot already has the same list lifetime as an individual
        // promoted table. All readability/ownership work above still runs.
        let first = if *RUNS.get_or_init(|| opt_flag("LARP_BUNDLE_RUNS"))
            && let Some(first) = contiguous_bundle(slots)
        {
            first
        } else {
            self.finish_bundle(slots, heap_key, kind, |state, sources| {
                let first = state.bundle_run(heap_key, host, sources.len() as u32)?;
                host.copy_bundle(first, sources);
                Some(first)
            })?
        };
        if usize::from(bundle.count) > BUNDLE_INLINE {
            self.scratch.values = wide;
        }
        if *steady_out && let Some((scope, idx)) = pending && self.bundle_scope(list, heap_key) == Some(scope) {
            self.bundle_records.insert(idx, bundle, records, first, shifts);
        }
        Some(first)
    }

    pub(super) fn finish_bundle(
        &mut self,
        slots: &[u32],
        heap_key: usize,
        kind: ResourceType,
        copy: impl FnOnce(&mut Self, &[u32]) -> Option<u32>,
    ) -> Option<u32> {
        let uav = kind == ResourceType::Uav;
        let hash = FlatBundleCache::hash(heap_key, uav, slots);
        if let Some(first) = self.bundle_cache.lookup(hash, heap_key, uav, slots) {
            return Some(first);
        }
        let first = copy(self, slots)?;
        self.bundle_cache.insert(hash, heap_key, uav, slots, first);
        Some(first)
    }

    /// The bound host sampler heap's handle at sampler `first` of the
    /// title's sampler table at root parameter `table_slot`: where a
    /// promoted sampler table of `count` samplers starts.
    pub(super) fn promoted_sampler_table_gpu(&self, compute: bool, table_slot: u8, first: u32, count: u8) -> Option<u64> {
        let table = match self.roots_ref(compute).get(usize::from(table_slot)) {
            Some(&Root::Table(table)) => Some(table),
            _ => None,
        };
        let of_table = table.and_then(|table| {
            let heap = self.heap_of(table)?;
            let host = heap.host()?;
            Some((host, heap.index(table)?))
        });
        let (host, index) = match of_table {
            Some((host, index)) if host.is_sampler() => (host, index.saturating_add(first)),
            _ => {
                let bound = self.heaps[1];
                if bound == 0 {
                    return None;
                }
                let host = crate::descriptor::heap(bound as This).host()?;
                if !host.is_sampler() {
                    return None;
                }
                (host, first)
            }
        };
        let last = host.count().saturating_sub(u32::from(count));
        if index > last {
        }
        Some(host.gpu_handle(index.min(last)).ptr)
    }

    /// Keep the raw view for subsequent binds on this list. This first bind
    /// resolved upload storage or refreshed a shadow, so the stage must
    /// resolve again before it can replay the per-list slot.
    pub(super) fn insert_promoted_raw_srv(
        &mut self,
        key: (usize, u32, u32, u8),
        slot: u32,
        bias: u32,
        steady_out: &mut bool,
    ) -> (u32, u32) {
        *steady_out = false;
        self.table_srv_slot_cache.insert(key, PromotedTableSlot::buffer(slot, bias));
        (slot, bias)
    }

    pub(super) fn cached_table_view(&mut self, key: (usize, u32, u32, u8), mip_stamp: u64) -> Option<&mut PromotedTableSlot> {
        self.table_srv_slot_cache.get_mut(&key).filter(|slot| slot.mip_stamp == mip_stamp)
    }

    pub(super) fn cached_placeholder(&self, key: (usize, u32, u32, u8), steady_out: &mut bool) -> Option<(u32, u32)> {
        let cached = self.placeholder_slots.get(&key)?;
        *steady_out = false;
        Some((cached.slot, cached.bias))
    }

    /// A shape-matched placeholder may be copied into a bundle, but must
    /// never make the stage replayable, even if readable() found a texture.
    pub(super) fn bind_promoted_held(
        &mut self,
        key: (usize, u32, u32, u8),
        binding: PromotedTableSlot,
        made: HeldViewKind,
        uav: bool,
        steady_out: &mut bool,
    ) -> (u32, u32) {
        if made == HeldViewKind::Placeholder {
            *steady_out = false;
            self.placeholder_slots.insert(key, PlaceholderSlot { slot: binding.slot, bias: binding.bias });
        } else {
            if binding.steady.is_none() || uav {
                *steady_out = false;
            }
            self.table_srv_slot_cache.insert(key, binding);
        }
        (binding.slot, binding.bias)
    }

    /// Resolves a promoted 1-DWORD descriptor-table view (`space2`)
    /// `(table_slot, entry, encoded_shape)`, an SRV (Tier-3) or a
    /// UAV (`kind`), to the shape-verified host slot that shows it and the
    /// byte bias of a raw buffer view: `(slot, bias)`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn promoted_table_view_slot(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        compute: bool,
        table_slot: u8,
        entry: u32,
        encoded_shape: u8,
        kind: ResourceType,
        in_bundle: bool,
        pre_read: Option<[u64; 4]>,
        steady_out: &mut bool,
    ) -> Option<(u32, u32)> {
        use crate::descriptor::{DecodedRecord, stage};
        let uav = kind == ResourceType::Uav;
        let is_raw_view = (encoded_shape & 0x3F) == 11;
        let is_raw_srv = is_raw_view && !uav;
        let is_raw_uav = is_raw_view && uav;
        // What the slot must show: the DXIL shape, of an unordered access
        // view for a UAV.
        let base_shape = if uav {
            (encoded_shape & 0x3F) | crate::descriptor::host::UAV_SHAPE
        } else {
            encoded_shape & 0x7F
        };
        let words = if let Some(words) = pre_read {
            words
        } else {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(table_slot)) else {
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            };
            if !is_raw_srv && entry >= entries_in(heap, table) {
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
            let handle = table.wrapping_add(u64::from(entry) * 32);
            crate::descriptor::record_words(handle)
        };
        let Some(decoded) = crate::descriptor::record_from_words(words) else {
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
        };
        let r = match decoded {
            DecodedRecord::Staged(r) => r,
            DecodedRecord::Constant(address, size) if is_raw_srv => {
                if address == 0 || size == 0 || !address.is_multiple_of(4) {
                    return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
                }
                *steady_out = false;
                // Check ownership even on a CPU cache hit. A card snapshot
                // can change without a refresh epoch bump (defer_refresh).
                if let Some(shadow) = self.promoted_constant_shadow(list, address, u64::from(size)).ok()? {
                    let (buf, off) = list.card_constants_at(shadow, address, u64::from(size))?;
                    let (view, _) = self.table_raw_at(heap_key, host, &buf, off, u64::from(size), in_bundle)?;
                    return Some((view.slot(), 0));
                }
                self.prepare_cbv_cache(list.refresh_key(), list.indirect_epoch(), stage::seq());
                let key = (heap_key, address, size);
                let cache = crate::perf_flags::const_raw_srv_cache();
                if cache && let Some(&slot) = self.const_raw_srv.get(&key) {
                    return Some((slot, 0));
                }
                if let Some((buf, off, _, to)) = list.scratch_view(u64::from(size)) {
                    let buf = buf.to_owned();
                    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
                    // const_raw_srv is shared by direct and bundled bindings.
                    let view = self.raw_view(heap_key, host, &buf, off, u64::from(size), true)?;
                    if cache && let Some(slot) = view.shown() {
                        self.const_raw_srv.insert(key, slot);
                    }
                    return Some((view.slot(), 0));
                }
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
            }
            DecodedRecord::Constant(..) => {
                note_shape_mismatch(uav, base_shape, 0);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
        };

        // Fast path 1 (RawBuffer on fed graphics heap): zero copies, zero barriers,
        // exact hardware `NumElements` bounds checking on `copy.buffer()`.
        if is_raw_srv && let Some((at, len)) = stage::carried_bytes(&r) {
            if len == 0 || !at.is_multiple_of(4) {
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
            let fed_key = (heap_key, at, len);
            if let Some((slot, bias)) = self.fed_table_srv_cache.get(fed_key, in_bundle) {
                return Some((slot, bias));
            }
            if let Some(copy) = crate::heapfeed::copy_holding(at, u64::from(len)) {
                let offset = copy.offset(at);
                let bias = (offset & 15) as u32;
                let avail = copy.left(at).min(u64::from(len));
                if offset >= u64::from(bias) && avail > 0 {
                    hold_fed_once(&mut self.fed_held, list, copy, at, avail, Who::TableSrv);
                    let view = self.raw_view(
                        heap_key,
                        host,
                        &copy.buffer,
                        offset - u64::from(bias),
                        avail + u64::from(bias),
                        in_bundle,
                    )?;
                    let slot = self.keep_fed_raw(fed_key, view, bias, in_bundle, steady_out);
                    return Some((slot, bias));
                }
            }
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
        }

        static ARRAYS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let adapt = |actual| matches!((base_shape, actual), (7, 2) | (0x47, 0x42))
            && *ARRAYS.get_or_init(|| opt_flag("LARP_ARRAY_VIEWS"));
        let key = StagedMemo::key(&r);
        if let Some(region) = staged_here
            && let Some((e, _)) = self.staged_memo.repeat(
                &r, region, &mut self.seen, true, Some(base_shape),
                |seen, n, texture| seen.ready(list, n, kind, texture),
            )
        {
            #[cfg(feature = "diagnostics")]
            self.repeat_checked(list, &r, !e.texture());
            if uav {
                *steady_out = false;
            }
            return Some((e.slot, if is_raw_view { e.bias() } else { 0 }));
        }
        // Fast path 2: staged descriptor in `HostHeap` (`stage::quick` 1-load check).
        if let Some((base, slots)) = staged_here
            && let Some(q) = stage::quick(&r)
            && let Some(n) = stage::numbered_in(base, slots, q.index)
            && self.seen.named.test(n)
            && self.seen.ready(list, n, kind, q.texture).is_some()
        {
            if uav {
                *steady_out = false;
            }
            let actual = host.slot_shape(q.index);
            let shift = host.slot_shift(q.index);
            self.staged_memo.insert(key, q.index, q.texture, actual, shift);
            if actual == base_shape {
                let bias = if is_raw_view { u32::from(shift) } else { 0 };
                return Some((q.index, bias));
            }
            let raw_reinterpreted = (is_raw_uav && actual == (crate::descriptor::host::UAV_SHAPE | 10))
                || (is_raw_srv && actual == 10);
            if !adapt(actual) && !raw_reinterpreted {
                note_shape_mismatch(uav, base_shape, actual);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
            }
        }

        // Fast path 3: `stage::take` + `readable` (first use of this view on this list).
        let mut already_readable = false;
        let mut raw_reinterpreted_srv = false;
        let fallback_view = if let Some((base, slots)) = staged_here {
            match promoted_take(stage::take(&r, &self.live), steady_out)? {
                PromotedTake::Staged(taken) => {
                    let index = taken.index();
                    let n = stage::numbered_in(base, slots, index);
                    if let Some(n) = n {
                        self.seen.named.set(n);
                    }
                    let texture = taken.is_texture();
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0u8;
                    let mut view_steady = n.and_then(|n| self.seen.ready(list, n, kind, texture)).is_some();
                    if !view_steady
                        && let Some(steady) = readable(list, kind, taken.view(), Some(&taken)).ok()?
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                        view_steady = true;
                    }
                    let actual = host.slot_shape(index);
                    let shift = host.slot_shift(index);
                    if n.is_some() && why == 0 {
                        self.staged_memo.insert(key, index, texture, actual, shift);
                    }
                    if actual == base_shape {
                        if !view_steady || uav {
                            *steady_out = false;
                        }
                        let bias = if is_raw_view { u32::from(shift) } else { 0 };
                        return Some((index, bias));
                    }
                    // Xbox raw buffer loads, stores and atomics execute natively on typed
                    // buffers (e.g. `R32_UINT`, shape `10` / `UAV_SHAPE | 10`). Re-create
                    // a cached raw view (`R32_TYPELESS | FLAG_RAW`, shape `11` /
                    // `UAV_SHAPE | 11`) over the same shadow copy.
                    if is_raw_uav && actual == (crate::descriptor::host::UAV_SHAPE | 10) {
                        *steady_out = false;
                        already_readable = true;
                        Some(taken.view().clone())
                    } else if is_raw_srv && actual == 10 {
                        if !view_steady {
                            *steady_out = false;
                        }
                        already_readable = true;
                        raw_reinterpreted_srv = true;
                        Some(taken.view().clone())
                    } else if adapt(actual) {
                        if !view_steady {
                            *steady_out = false;
                        }
                        already_readable = true;
                        array_view(taken.view(), base_shape)
                    } else {
                        note_shape_mismatch(uav, base_shape, actual);
                        return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Described, steady_out);
                    }
                }
                PromotedTake::Direct(view) => Some(view),
                PromotedTake::Null => {
                    return self.null_view_of_shape(heap_key, host, encoded_shape, kind).map(|slot| (slot, 0));
                }
            }
        } else {
            crate::descriptor::view_of_record(&r)
        };

        // Fallback path: non-staged, second-heap, or raw-reinterpreted typed buffer UAV,
        // cached per list.
        let Some(view) = fallback_view else {
            return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
        };
        let slot_key = (heap_key, r.i, r.generation, if uav { base_shape } else { encoded_shape });
        // A mip exchange can change the texture without changing the
        // record or moving any staged slot. Sample before making the view
        // so a concurrent exchange forces a retry on the next bind.
        let mip_stamp = stage::fallback_mip_stamp(&view);
        if let Some(cached) = self.cached_table_view(slot_key, mip_stamp) {
            let binding = cached
                .reuse(kind, already_readable, list.texture_writes(), || readable(list, kind, &view, None))
                .ok()?;
            if cached.steady.is_none() || uav {
                *steady_out = false;
            }
            return Some(binding);
        }
        if let Some(binding) = self.cached_placeholder(slot_key, steady_out) {
            return Some(binding);
        }
        if is_raw_srv {
            if !self.upload_blocks.is_empty()
                && let Some((address, len)) = crate::descriptor::host::buffer_range(&view)
                && len >= 4
                && address.is_multiple_of(4)
                && let Some((buf, offset, block_left)) = self.upload_view_resource(list, address)
            {
                let bias = (offset & 15) as u32;
                let avail = u64::from(len).min(block_left);
                if offset >= u64::from(bias) && avail >= 4 {
                    // Both fallback raw paths share table_srv_slot_cache with bundles.
                    let view = self.raw_view(
                        heap_key,
                        host,
                        &buf,
                        offset - u64::from(bias),
                        avail + u64::from(bias),
                        true,
                    )?;
                    return Some(match view.shown() {
                        Some(slot) => self.insert_promoted_raw_srv(slot_key, slot, bias, steady_out),
                        None => {
                            *steady_out = false;
                            (view.slot(), bias)
                        }
                    });
                }
            }
            if let Some((shadow, address, len)) = crate::descriptor::host::try_buffer_copy(&view).ok()?
                && len >= 4
                && address.is_multiple_of(4)
                && !crate::shadow::in_null_page(address)
            {
                let refresh_len = len.min(shadow.left(address));
                if refresh_len >= 4 {
                    // Always hold/refresh the shadow resolved here (even when `already_readable`
                    // was set for a staged view) in case a concurrent remap switched copies.
                    if shadow.only_held() {
                        shadow.owned_use(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
                    } else {
                        shadow.refresh(list, address, refresh_len, Ask::sized(Who::TableSrv, refresh_len));
                    }
                    let offset = shadow.offset(address);
                    let bias = (offset & 15) as u32;
                    if offset >= u64::from(bias) {
                        let raw = self.raw_view(
                            heap_key,
                            host,
                            &shadow.buffer,
                            offset - u64::from(bias),
                            refresh_len + u64::from(bias),
                            true,
                        )?;
                        return Some(match raw.shown() {
                            Some(slot) => self.insert_promoted_raw_srv(slot_key, slot, bias, steady_out),
                            None => {
                                *steady_out = false;
                                (raw.slot(), bias)
                            }
                        });
                    }
                }
            }
            if raw_reinterpreted_srv {
                note_shape_mismatch(uav, base_shape, 10);
                return self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out);
            }
        }
        let typed = if is_raw_uav { None } else { self.typed_view_key(heap_key, &view) };
        let (slot, made, named) = match typed.as_ref().and_then(|(key, _)| self.reused_view(key)) {
            Some(slot) => (slot, HeldViewKind::Made, true),
            None => {
                let slot = self.single(heap_key, host)?;
                let made = if is_raw_uav {
                    host.make_held_raw_uav(slot, &view)
                } else {
                    host.make_held(slot, &view)
                };
                let made = self.finish_held_view(heap_key, slot, made).ok()?;
                let named = self.made_typed_view(typed, made, slot);
                (slot, made, named)
            }
        };
        // The staged path tracks its own readiness in Seen.
        let steady = if already_readable { None } else { readable(list, kind, &view, None).ok()? };
        let actual = host.slot_shape(slot);
        if actual == base_shape {
            let bias = if is_raw_view { u32::from(host.slot_shift(slot)) } else { 0 };
            let binding = PromotedTableSlot { slot, bias, mip_stamp, steady, texture_writes: list.texture_writes() };
            return Some(self.bind_promoted_held(slot_key, binding, made, uav, steady_out));
        }
        note_shape_mismatch(uav, base_shape, actual);
        // A view made just now that shows another shape (e.g. a placeholder
        // for a view the host could not make yet): resolve again next bind.
        // Its slot goes back if nothing names it, or every bind would take
        // another. Adapted from VODKA v0.9.0 (f00685be4), GPL-3.0-or-later.
        if !named {
            self.return_single(heap_key, slot);
        }
        self.promoted_null(heap_key, host, encoded_shape, kind, PromotedNull::Missed, steady_out)
    }
}
