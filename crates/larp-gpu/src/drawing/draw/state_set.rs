//! `State`: what the title's calls set.

use super::*;

/// A driver fast-fail never returns to the timed bind log. Leave one
/// self-contained record on the recording thread's stack while tracing a
/// graphics PSO switch. A small dump may have the stack but no PSO heap.
/// Keep the layout stable for a debugger without matching symbols.
#[repr(C)]
pub(super) struct GraphicsBindMarker {
    pub(super) tag: [u8; 8],
    pub(super) blob: [u8; 32],
    pub(super) list_id: u64,
    pub(super) list: u64,
    pub(super) pso: u64,
    pub(super) root: u64,
    pub(super) mesh: u8,
    pub(super) prewarmed: u8,
    pub(super) compute_list: u8,
    pub(super) compute_pso: u8,
    pub(super) has_pso_unk: u8,
    pub(super) has_root_unk: u8,
    pub(super) reserved: [u8; 2],
}

// Keep the stack frame out of the untraced path and the marker setup
// outside the measured interval. No locks, file writes or extra COM calls.
#[inline(never)]
pub(super) fn trace_graphics_bind(
    list: &HostList,
    list_id: u64,
    p: &HostPipeline,
    trace: &crate::pipeline::host::BindTrace,
    set_pipeline: impl FnOnce(),
) -> (&'static str, u64) {
    let mut marker = GraphicsBindMarker {
        tag: *b"VPSOBND1",
        blob: trace.blob.as_bytes().try_into().unwrap_or([b'?'; 32]),
        list_id,
        list: list.list.as_raw() as u64,
        pso: p.pso.as_raw() as u64,
        root: p.root.as_raw() as u64,
        mesh: u8::from(p.mesh),
        prewarmed: u8::from(trace.prewarmed),
        compute_list: u8::from(list.compute),
        compute_pso: u8::from(p.compute),
        has_pso_unk: u8::from(p.pso_unk.is_some()),
        has_root_unk: u8::from(p.root_unk.is_some()),
        reserved: [0; 2],
    };
    // Best effort in optimized builds. Invalidate the tag on normal return
    // so a later stack scan can distinguish a completed bind.
    let active = std::hint::black_box(&mut marker);
    let measured = trace.measure(set_pipeline);
    let active = std::hint::black_box(active);
    active.tag = [0; 8];
    std::hint::black_box(active);
    measured
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.start(pipeline);
    }

    /// [`State::reset`] of a state cleared before ([`State::clear`]) and not
    /// used since.
    pub(crate) fn start(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            vertex_end,
            index,
            targets,
            depth,
            hudless_candidate,
            targets_key,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            host_topology,
            pending_replay,
            dirty_targets,
            target_count,
            #[cfg(feature = "diagnostics")]
            target_hash,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            quad_hidden,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_roots,
            sent,
            bind_cache,
            host_heaps,
            heap_tables,
            dynamic,
            held,
            held_raw_bufs,
            raw_list,
            live,
            seen,
            staged_memo: _,
            transient_tables,
            root_uav_slots,
            table_slots,
            persistent_fast,
            persistent_used,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            byte_views,
            own_cache_list,
            own_table_cache,
            last_list_view,
            place_slab,
            last_staged_heap,
            last_sig,
            raw_chains,
            raw_binding,
            tables_gone,
            upload_blocks,
            promo_block,
            part,
            scratch,
            memo,
            vertex_input,
            input_index,
            index_copy,
            rect_indirect_cache,
            split_clamp,
            window_mask_synced,
            fed_held,
            kept_list,
            kept_ptrs,
            noted_pipelines,
            kept_unk,
            cbv_cache_key,
            cbv_gpu_cache,
            const_raw_srv,
            table_const_raw_srv,
            host_views,
            srv_cache_key,
            srv_gpu_cache,
            fed_srv_pad_cache,
            srv_pad_gpu_key,
            srv_pad_gpu_cache,
            fed_pad_gpu_cache,
            fed_table_srv_cache,
            table_srv_cache_key,
            table_srv_slot_cache,
            placeholder_slots,
            placeholder_epoch,
            null_shape_slots,
            bundle_cache,
            bundle_slots,
            bundle_records,
            promoted_stage_cache,
            ahead,
            flags: _,
            heap_pass_owed,
            heap_pass_heap,
        } = self;
        for &(heap, first, n) in dynamic.iter() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        crate::descriptor::room::given();
        *pipeline = 0;
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        vertex[..std::mem::take(vertex_end)].fill(VertexView::default());
        debug_assert_eq!(*vertex, [VertexView::default(); 32]);
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *hudless_candidate = false;
        *targets_key = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        *host_topology = None;
        *pending_replay = true;
        *dirty_targets = false;
        *target_count = 0;
        #[cfg(feature = "diagnostics")]
        {
            *target_hash = None;
        }
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        *quad_hidden = false;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        for cache in bind_cache {
            cache.key = None;
            cache.dirty_slots = 0;
            cache.refresh_on_rebind = false;
        }
        sent.reset();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *heap_tables = Default::default();
        dynamic.reuse();
        held.reuse();
        *held_raw_bufs = HeldRawBufs::default();
        *raw_list = 0;
        live.end();
        seen.clear();
        transient_tables.invalidate();
        root_uav_slots.reuse();
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        built_pool.recycle_fast(persistent_fast, persistent_used);
        for (_, built) in persistent.drain() {
            built_pool.recycle(built);
        }
        persistent.reuse();
        if let Some(built) = lent.as_mut() {
            built.reuse();
        }
        *singles = SingleSlots::default();
        list_views.reuse();
        byte_views.reuse();
        *own_cache_list = 0;
        own_table_cache.reuse();
        *last_list_view = (0, 0, 0);
        place_slab.clear();
        *last_staged_heap = (0, None);
        *last_sig = (0, 0, None);
        *raw_chains = Default::default();
        *raw_binding = None;
        *tables_gone = false;
        upload_blocks.reuse();
        *promo_block = 0;
        *part = 0;
        scratch.clear();
        memo.clear();
        vertex_input.clear();
        *input_index = None;
        *index_copy = None;
        *rect_indirect_cache = None;
        *split_clamp = None;
        *window_mask_synced = None;
        *fed_held = (0, 0);
        *kept_list = 0;
        clear_nonempty!(kept_ptrs);
        clear_nonempty!(noted_pipelines);
        kept_unk.reuse();
        *cbv_cache_key = Default::default();
        clear_nonempty!(cbv_gpu_cache);
        clear_nonempty!(const_raw_srv);
        *srv_cache_key = (0, 0, 0, 0);
        clear_nonempty!(srv_gpu_cache);
        clear_nonempty!(fed_srv_pad_cache);
        *srv_pad_gpu_key = (0, 0, 0, 0, 0);
        table_const_raw_srv.clear();
        host_views.clear();
        clear_nonempty!(srv_pad_gpu_cache);
        clear_nonempty!(fed_pad_gpu_cache);
        fed_table_srv_cache.clear();
        *table_srv_cache_key = Default::default();
        clear_nonempty!(table_srv_slot_cache);
        clear_nonempty!(placeholder_slots);
        *placeholder_epoch = 0;
        clear_nonempty!(null_shape_slots);
        bundle_cache.clear();
        *bundle_slots = SingleSlots::default();
        bundle_records.clear();
        promoted_stage_cache.invalidate();
        ahead.clear();
        *heap_pass_owed = 0;
        *heap_pass_heap = 0;
    }

    /// Flushes buffered COM holds into `list`'s deferred holds under one lock
    /// before `list` is checked for `untouched()` or closed, and settles a
    /// heap pass the list part owes ([`State::settle_heap_pass`]): every
    /// caller (`crate::list`'s cut, end at a write and close) is where
    /// VODKA v0.7.7 settles before close.
    pub(crate) fn flush_kept(&mut self, list: &HostList) {
        self.flush_kept_holds(list);
        if self.heap_pass_owed != 0 {
            self.settle_heap_pass(list);
            // The pass may have buffered holds of its own.
            self.flush_kept_holds(list);
        }
    }

    pub(super) fn flush_kept_holds(&mut self, list: &HostList) {
        if self.kept_list == list.id() && !self.kept_unk.is_empty() {
            list.keep_batch(&mut self.kept_unk);
        }
    }

    #[inline]
    pub(super) fn keep_unk(&mut self, list: &HostList, id: usize, unk: Option<&windows::core::IUnknown>) {
        if self.kept_ptrs.insert(id)
            && let Some(unk) = unk
        {
            if self.kept_list == list.id() {
                self.kept_unk.push(KeptUnk(id, unk.clone()));
            } else {
                list.keep(unk);
            }
        }
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// LMB's direct At reuse, adapted to list-owned upload blocks. They
    /// are disjoint live allocations, appended until reset. Cache an index,
    /// never a pointer into the growing vector or a VA across a cut.
    #[inline]
    pub(super) fn promo_upload_at(&mut self, address: u64, fast: bool) -> Option<&mut UploadBlock> {
        let contains = |b: &UploadBlock| b.start <= address && address - b.start < b.len;
        if !fast {
            return self.upload_blocks.iter_mut().find(|b| contains(b));
        }
        if !self.upload_blocks.get(self.promo_block).is_some_and(contains) {
            self.promo_block = self.upload_blocks.iter().position(contains)?;
        }
        self.upload_blocks.get_mut(self.promo_block)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// the address's offset and GPU address in the host list's upload
    /// memory. The list fills the bytes at submission, once per block.
    pub(super) fn upload_view(&mut self, list: &HostList, address: u64) -> Option<(u64, u64)> {
        self.upload_view_left(list, address).map(|(offset, gpu, _)| (offset, gpu))
    }

    /// Same as [`Self::upload_view`], also returning how many bytes remain in
    /// the upload block starting at `address`.
    pub(super) fn upload_view_left(&mut self, list: &HostList, address: u64) -> Option<(u64, u64, u64)> {
        let block = self.promo_upload_at(address, crate::perf_flags::promo_fast_use_at())?;
        block.view_left(list, address)
    }

    /// Same as [`Self::upload_view_left`], returning `(buffer, offset, left)` so
    /// a raw SRV descriptor can be created directly over the upload block.
    pub(super) fn upload_view_resource(&mut self, list: &HostList, address: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let block = self.promo_upload_at(address, crate::perf_flags::promo_fast_use_at())?;
        let into = address - block.start;
        let left = block.len - into;
        let (buffer, offset, _) = block.ensure_copy(list)?;
        Some((buffer.clone(), offset + into, left))
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.topology_set && self.topology == topology {
            return;
        }
        self.topology = topology;
        self.topology_set = true;
        if self.pending_replay {
            self.host_topology = None;
            return;
        }
        self.apply_topology(list);
    }

    pub(super) fn apply_topology(&mut self, list: &HostList) {
        let host = match self.topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(self.topology, "topology: a console topology is drawn as a triangle list");
                4
            }
            t => t,
        };
        let emit = match self.sent.fast_mut() {
            Some(fast) => fast.check_and_update_topology(host as i32),
            None => self.host_topology != Some(host),
        };
        if !emit {
            return;
        }
        self.host_topology = Some(host);
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        if self.pipeline != pipeline as usize {
            self.bind_cache.iter_mut().for_each(|c| c.key = None);
            self.pipeline = pipeline as usize;
        } else if self.quad_mask.is_none() {
            return;
        }
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    pub(super) fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    pub(super) fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    pub(super) fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        self.masked_out_with(p)
    }

    pub(super) fn masked_out_with(&mut self, p: &HostPipeline) -> bool {
        let out = skip_masked_draw(self.quad_class(p), || {
            p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images)
        }) || self.faint_without_variant(p);
        if out {
            crate::culltrace::note(crate::culltrace::Why::QuadMaskedOut);
        }
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    pub(super) fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            // `LARP_QUAD_PREWARM` (off): the variant made before the fade needs it.
            if crate::pipeline::wants_quad_prewarm(self.quad_mask.is_some(), p.mesh) {
                crate::pipeline::prewarm_quad(self.pipeline as This);
            }
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                crate::culltrace::note(crate::culltrace::Why::QuadWhole);
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// A draw whose quad mask enables at most one pixel of the quad while its
    /// mask variant is not made yet, and whose first stage stores nothing:
    /// left out for those frames instead of drawn whole. Such a mask is a
    /// screen-door fade near its invisible end (a ped spawning in bind pose
    /// before its animation, a LOD fading out); drawn whole it flashes fully
    /// opaque for a frame, which upscalers then smear into a ghost.
    pub(super) fn faint_without_variant(&mut self, p: &HostPipeline) -> bool {
        let Quad::Pixels(pixels, _) = self.quad_class(p) else {
            return false;
        };
        if pixels.count_ones() > 1 || p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images) {
            return false;
        }
        let missing = !crate::pipeline::quad_pipeline(self.pipeline as This)
            .is_some_and(|v| v.rects == p.rects && v.mesh == p.mesh);
        if missing {
            crate::culltrace::note(crate::culltrace::Why::QuadMaskedOut);
        }
        missing
    }

    /// [`State::quad_pipeline`], and whether the draw must draw no pixel: its
    /// quad mask enables at most one pixel of the quad and it falls back to
    /// the base pipeline (drawn whole otherwise).
    pub(super) fn quad_pipeline_hiding<'p>(&mut self, p: &'p HostPipeline) -> (&'p HostPipeline, bool) {
        let faint = matches!(self.quad_class(p), Quad::Pixels(bits, _) if bits.count_ones() <= 1);
        let chosen = self.quad_pipeline(p);
        (chosen, faint && std::ptr::eq(chosen, p))
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    pub(super) fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        if self.heaps != next {
            self.bind_cache.iter_mut().for_each(|c| c.key = None);
            self.heap_tables = Default::default();
        }
        self.heaps = next;
    }

    pub(super) fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        self.set_table_noted(compute, slot, handle, crate::tablefill::noted(handle));
    }

    /// [`Self::set_table`] with the fill noted taken already
    /// (`crate::tablefill::noted`, on the thread that filled it: a list
    /// written down is translated on another, `crate::list::thin`).
    pub(crate) fn set_table_noted(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        if let Some(layout) = noted {
            // Preserve an existing standing/prior transient list across
            // redundant set_table calls without an intervening draw or after
            // an intervening persistent/unfilled bind at the same root slot.
            at.rebind(handle, Described::Transient(layout));
            // A ring refill can overwrite a table still bound through any
            // other slot, including the other graphics/compute root set:
            // the stages that read a transient table go. Those reading only
            // persistent tables stand (their write counts are checked).
            self.promoted_stage_cache.bump_transient();
            self.bind_cache.iter_mut().for_each(|c| c.key = None);
        } else if at.table != handle || at.described == Described::None {
            at.rebind(handle, crate::tablefill::unfilled(handle));
        } else if matches!(self.roots_ref(compute).get(s), Some(&Root::Table(t)) if t == handle) {
            // No fill and the root still names this described table.
            // The next bind still checks persistent versions and epochs.
            self.bind_cache[usize::from(compute)].repeated_set();
            return;
        }
        self.bind_cache[usize::from(compute)].key = None;
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        if matches!(self.roots_ref(compute).get(slot as usize), Some(&Root::View(a, n)) if (a, n) == (address, size)) {
            self.bind_cache[usize::from(compute)].repeated_set();
            return;
        }
        self.bind_cache[usize::from(compute)].key = None;
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let start = offset as usize;
        let end = start + values.len();
        let roots = if compute { &mut self.compute } else { &mut self.graphics };
        let cache = &mut self.bind_cache[usize::from(compute)];
        if let Some(Root::Constants(words)) = roots.get_mut(slot as usize) {
            if let [value] = values && let Some(word) = words.get_mut(start) {
                if *word == *value {
                    return;
                }
                *word = *value;
            } else {
                if words.get(start..end) == Some(values) {
                    return;
                }
                if words.len() < end {
                    words.resize(end, 0);
                }
                words[start..end].copy_from_slice(values);
            }
            cache.dirty_slots |= BindConstants::bit(slot);
        } else {
            cache.key = None;
            let mut words = smallvec::SmallVec::with_capacity(end);
            words.resize(start, 0);
            words.extend_from_slice(values);
            set(roots, slot, Root::Constants(words));
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            let at = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(at)
                && *slot != *v
            {
                *slot = *v;
                self.vertex_end = self.vertex_end.max(at + 1);
                self.vertex_input.changed(at);
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let zero = VertexView::default();
        for (at, slot) in self.vertex.iter_mut().enumerate().skip(start as usize).take(count as usize) {
            if *slot != zero {
                *slot = zero;
                self.vertex_input.changed(at);
            }
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.input_index = None;
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            self.target_hash = Some(target_hash(handles, depth));
        }
        let next_depth = crate::descriptor::dsv_record(depth);
        let same = update_target_views(self.target_count, &mut self.target_views, handles, |h| {
            let record = crate::descriptor::rtv_record(h);
            if record.is_none() {
                once!(handle = format_args!("{h:#x}"), "render target: no recorded view");
            }
            record
        });
        self.target_count = handles.len();
        if same && self.targets_set
            && next_depth == self.depth_view
            && self.targets.len() == self.target_views.len()
            && (self.depth_view.is_none() || self.depth != 0)
        {
            self.bind_cache.iter_mut().for_each(BindCache::repeated_set);
            return;
        }
        self.bind_cache.iter_mut().for_each(|c| c.key = None);
        self.targets_set = true;
        self.depth_view = next_depth;
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        if self.pending_replay {
            self.targets_noted = None;
            return;
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    pub(super) fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        CELLS_READ.with(|c| c.set((0, 0, 0)));
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        let fast = self.sent.fast_mut();
        let mut keys = smallvec::SmallVec::<[v2_bind::OmTargetKey; 8]>::new();
        let mut depth_key = None;
        let collect_rr = crate::rr::gbuffer::active(self.target_count, self.depth_view.is_some());
        let mut gb_slots = smallvec::SmallVec::<[(usize, u32); 8]>::new();
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                if collect_rr {
                    gb_slots.push((0, 0));
                }
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    if fast.is_some() {
                        let (described, desc) = record.resolved_view_key(false);
                        keys.push(v2_bind::OmTargetKey { described, desc, ..Default::default() });
                    }
                    rtvs.push(host.rtv(rtvs.len() as u32, None, Some(&desc)));
                }
                continue;
            };
            let desc = record.desc();
            if collect_rr {
                let fmt = desc.as_ref().map_or(0, |d| d.Format.0 as u32);
                gb_slots.push((record.resource as usize, fmt));
            }
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            if fast.is_some() {
                let (described, desc) = record.resolved_view_key(false);
                keys.push(v2_bind::OmTargetKey {
                    host_resource: texture.as_raw() as usize, described, desc, ..Default::default()
                });
            }
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), desc.as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let mut gb_depth_fmt = 0u32;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            let dd = record.depth_desc();
            gb_depth_fmt = dd.as_ref().map_or(0, |d| d.Format.0 as u32);
            self.depth_state = depth_state(texture, dd.as_ref());
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            if fast.is_some() {
                let (described, desc) = record.resolved_view_key(true);
                depth_key = Some(v2_bind::OmDepthKey { host_resource: texture.as_raw() as usize, described, desc });
            }
            Some(host.dsv(texture, dd.as_ref()))
        });
        if collect_rr {
            // Missing records and unrepresentable null views shift the host slots.
            // Still show the binding to a probe, but never use it as a mapped pass.
            let complete = rtvs.len() == self.target_count;
            crate::rr::gbuffer::bound(&gb_slots, self.depth, gb_depth_fmt, complete);
        }
        self.targets_key = self.targets.iter().fold(self.depth as u64, |key, &t| key.rotate_left(17) ^ t as u64) << 2 | 2;
        if let Some(fast) = fast {
            if rtvs.len() != self.target_count || (self.depth_view.is_some() && dsv.is_none()) {
                fast.clear_om();
            } else if !fast.check_and_update_om(&keys, depth_key) {
                self.scratch.rtvs = rtvs;
                return;
            }
        }
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// The bound targets for a zone's name (`crate::cardzones`): the size
    /// of the first one's texture (the depth texture's with none), and how
    /// many there are.
    pub(super) fn targets_name(&self) -> std::borrow::Cow<'static, str> {
        let first = self.targets.first().copied().or((self.depth != 0).then_some(self.depth));
        let Some(texture) = first.and_then(|t| crate::resource::host_resource(t as crate::object::This)) else {
            return "draws, no target".into();
        };
        // SAFETY: a live host texture.
        let desc = unsafe { texture.GetDesc() };
        let depth = if self.depth != 0 { " and depth" } else { "" };
        match self.targets.len() {
            0 => format!("draws {}x{}, depth only", desc.Width, desc.Height).into(),
            1 => format!("draws {}x{}, 1 target{depth}", desc.Width, desc.Height).into(),
            n => format!("draws {}x{}, {n} targets{depth}", desc.Width, desc.Height).into(),
        }
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list lazily when `pending_replay` is set, or skipped when
    /// bit-identical to the currently bound values.
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if viewports_eq(&self.viewports, viewports) {
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        if !self.pending_replay {
            crate::draw::viewports(list, viewports);
        }
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if rects_eq(&self.scissors, rects) {
            return;
        }
        self.quad_hidden = false;
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if !self.pending_replay {
            crate::draw::scissors(list, rects);
        }
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied().unwrap_or([1.0; 4]);
        if self.blend.is_some_and(|cur| f32_array_eq(&cur, &next)) {
            return;
        }
        self.blend = Some(next);
        if !self.pending_replay {
            crate::draw::blend_factor(list, Some(&next));
        }
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.stencil == Some(reference) {
            return;
        }
        self.stencil = Some(reference);
        if !self.pending_replay {
            crate::draw::stencil_ref(list, reference);
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = [min, max];
        if self.depth_bounds.is_some_and(|cur| f32_array_eq(&cur, &next)) {
            return;
        }
        self.depth_bounds = Some(next);
        if !self.pending_replay {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.bind_cache[1].key = None;
        self.host_pipeline = 0;
        self.sent.invalidate(true, true);
        self.host_roots[1] = 0;
    }

    /// A graphics draw replaces the PSO but leaves the compute root and
    /// its arguments intact. Use the same shadows as title commands so a
    /// cut, heap switch, foreign pass or title dispatch cannot fool us.
    /// The clamp owns its PSO and signature for the device lifetime.
    pub(crate) fn bind_rect_expansion(
        &mut self,
        list: &HostList,
        root: &ID3D12RootSignature,
        pso: &ID3D12PipelineState,
        constants: &[u32; 6],
        [src, count]: [u64; 2],
        dst: u64,
    ) {
        if list.pass_state_left() {
            self.mark_replay_needed(true);
        }
        let signature = root.as_raw() as usize;
        let pipeline = pso.as_raw() as usize;
        self.bind_cache[1].key = None;
        let epochs = (list.id(), list.indirect_epoch(), list.texture_writes());
        // SAFETY: the caller resolved the two SRVs and reserved the output.
        // The rectangle branch never accesses u1. Supply a valid UAV from
        // this list's scratch, retained even if a later reservation grows it.
        unsafe {
            if self.host_roots[1] != signature || self.sent.epochs[1].0 != epochs.0 {
                list.list.SetComputeRootSignature(root);
                self.host_roots[1] = signature;
                self.sent.begin(true, epochs);
                self.sent.set(list, true, 4, Arg::Uav, dst);
            }
            if self.host_pipeline != pipeline {
                list.list.SetPipelineState(pso);
                self.host_pipeline = pipeline;
            }
            // The clamp uses root signature 1.0 (volatile descriptors/data).
            self.sent.constants(list, true, 0, constants);
            self.sent.set(list, true, 1, Arg::Srv, src);
            self.sent.set(list, true, 2, Arg::Srv, count);
            self.sent.set(list, true, 3, Arg::Uav, dst);
        }
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is marked to be
    /// replayed lazily before the next graphics draw ([`Self::flush_replay`]).
    /// Empty trailing lists and compute-only segments pay zero graphics state
    /// setup cost.
    pub(crate) fn replay(&mut self, list: &HostList) {
        crate::cardzones::own(list, crate::cardzones::START);
        self.part += 1;
        self.place_slab.clear();
        self.invalidate_bundle_views();
        self.raw_list = list.id();
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.mark_replay_needed(false);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and graphics fixed-function state is replayed before the next
    /// graphics draw.
    pub(crate) fn after_foreign(&mut self, _list: &HostList) {
        self.mark_replay_needed(true);
    }

    /// Marks host pipeline/roots/heaps/inputs invalid and defers graphics
    /// fixed-function replay until [`Self::flush_replay`] before a graphics draw.
    pub(super) fn mark_replay_needed(&mut self, dirty_targets: bool) {
        self.sent.reset();
        self.bind_cache.iter_mut().for_each(|c| c.key = None);
        self.rect_indirect_cache = None;
        self.window_mask_synced = None;
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.vertex_input.forget();
        self.input_index = None;
        self.host_topology = None;
        self.pending_replay = true;
        self.dirty_targets = dirty_targets;
    }

    /// Replays deferred graphics fixed-function state onto `list` just before
    /// a graphics draw or mesh dispatch.
    pub(super) fn flush_replay(&mut self, list: &HostList) {
        if !self.pending_replay {
            return;
        }
        self.pending_replay = false;
        // A new or reset direct list has no targets. A foreign pass may
        // have left any OM state, even if a compute command intervened.
        let fresh = !self.dirty_targets;
        if fresh && let Some(fast) = self.sent.fast_mut() {
            fast.set_om_empty();
        }
        if self.topology_set {
            self.apply_topology(list);
        }
        if self.targets_set {
            self.targets_viewed(list);
        } else if self.dirty_targets {
            if let Some(fast) = self.sent.fast_mut() {
                fast.set_om_empty();
            }
            // The title set none: clear any foreign/plane-pass depth target.
            // SAFETY: an open list.
            unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
        }
        self.dirty_targets = false;
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        self.quad_hidden = false;
        if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
        if let Some(factor) = self.blend.filter(|v| !fresh || !f32_array_eq(v, &[1.0; 4])) {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil.filter(|&v| !fresh || v != 0) {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds.filter(|v| !fresh || !f32_array_eq(v, &[0.0, 1.0])) {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    pub(super) fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    pub(super) fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`larp_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    pub(super) fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use larp_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO,
        };
        // Set between the parts of a large dispatch (`group_base`).
        if kind == USER_GROUP_BASE {
            return 0;
        }
        // Added to the row of every other user-data read (`USER_ZERO`).
        if kind == USER_ZERO {
            return 0;
        }
        // The pixels of the quad the draw enables ([`State::quad_pipeline`]).
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind == USER_VIEW_BIAS {
            // ([`view_bias`]; a bind takes it with the list's memo,
            // `State::bind`.)
            return view_bias(self.roots_ref(compute), &self.upload_blocks, slot, |a| {
                Ok(crate::shadow::try_find(a, 1)?.map(|s| (s.offset(a) & 15) as u32))
            }).unwrap_or(0);
        }
        if kind.wrapping_sub(larp_shader::emit::sites::USER_RTAS) < u32::from(larp_shader::emit::sites::RTAS_VIEWS) {
            // The host structure view a ray query traces (`bind` binds it); the shader
            // does not read the dword.
            return 0;
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }
}
