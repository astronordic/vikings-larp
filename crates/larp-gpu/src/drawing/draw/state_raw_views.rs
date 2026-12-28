//! `State`: raw buffer views, Ray Reconstruction's inputs and samplers.

use super::*;

impl State {
    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        self.rect_indirect_cache = None;
        if self.masked_out() {
            return;
        }
        // More than 65,535 groups in a dimension is undefined on the host
        // (D3D12's limit); cut to that, said once.
        let x = if x > 65_535 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(groups = x, "a mesh dispatch over 65,535 groups is cut to 65,535"));
            65_535
        } else {
            x
        };
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let drawn = self.prepare_for(list, true);
        let ran = drawn.is_some();
        if let Some(p) = drawn {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("mesh"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x}"));
            list.note_gpu_work();
            note_mesh_draw(list, &p.stages);
            // SAFETY: an open list with everything set. List7 inherits DispatchMesh.
            unsafe { list.list7.DispatchMesh(x, 1, 1) };
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            trace_dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    pub(super) fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    pub(super) fn probe_view_words(
        &self,
        compute: bool,
        slot: u8,
        table_offset_dwords: u32,
        byte_offset: u64,
        count: usize,
    ) -> Vec<u32> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return Vec::new();
        };
        let Some(view) = crate::descriptor::view(table + u64::from(table_offset_dwords) * 4) else {
            return Vec::new();
        };
        let want = (count * 4) as u64;
        let addr = match view {
            View::Constant(addr, size) => {
                if byte_offset + want > u64::from(size) {
                    return Vec::new();
                }
                addr
            }
            View::Placed(_, resource, desc) => {
                const BUFFER: u32 = 1;
                let size = u64::from(resource[4]) | (u64::from(resource[5]) << 32);
                if resource[0] != BUFFER || byte_offset + want > size {
                    return Vec::new();
                }
                u64::from(desc[10]) | (u64::from(desc[11]) << 32)
            }
            _ => match crate::descriptor::host::buffer_range(&view) {
                Some((addr, size)) if byte_offset + want <= size => addr,
                _ => return Vec::new(),
            },
        };
        let mut bytes = vec![0u8; count * 4];
        if !addr.checked_add(byte_offset).is_some_and(|at| crate::host::read_into(at as *const u8, &mut bytes)) {
            return Vec::new();
        }
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    pub(super) fn resolve_table_resource(
        &self,
        compute: bool,
        slot: u8,
        offset_dwords: u32,
    ) -> Option<usize> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let view = crate::descriptor::view(table + u64::from(offset_dwords) * 4)?;
        let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
        match view {
            View::Shader(r, _) | View::Unordered(r, ..) => Some(r),
            _ => None,
        }
    }

    /// Beer RR: the view at dword `dwords` of root table `slot` of the bound view heap, as the
    /// raw chain reads it (a placed texture as the resource made for its memory).
    pub(super) fn beer_view(&self, compute: bool, slot: usize, dwords: u64) -> Option<View> {
        let (_, heap) = self.view_heap()?;
        heap.host()?;
        let &Root::Table(base) = self.roots_ref(compute).get(slot)? else { return None };
        let handle = crate::rrhit::checked_descriptor_handle(base, dwords, heap.start, heap.end())?;
        // Placed heaps can have unreadable backing. Probe before the
        // descriptor module's stripe-coherent read of the live record.
        if !crate::host::read_title(handle as *const u8, &mut [0; 16]) {
            return None;
        }
        let view = crate::descriptor::view(handle)?;
        Some(crate::descriptor::host::placed_texture(&view).unwrap_or(view))
    }

    /// Beer RR: the raw token a compute bind of `p` runs under; stock on an unarmed boot.
    pub(super) fn raw_bind_token(&mut self, p: &HostPipeline, compute: bool) -> crate::rrraw::state::Token {
        use crate::rrraw::state::{self, Token};
        if !compute || !crate::rrraw::armed() {
            return Token::STOCK;
        }
        let program = p.raw_program();
        let boot = program.filter(|program| state::role_of(*program).is_some()).and_then(|_| state::boot_frame());
        let token = match program.filter(|program| state::program_bit(*program) != 0) {
            Some(program) => boot.map_or_else(
                || crate::rrraw::bind_token(program, &|slot, dwords| self.beer_view(true, slot, dwords)),
                |frame| frame.token,
            ),
            None => Token::STOCK,
        };
        if let Some(binding) = self.raw_binding.as_deref_mut() {
            *binding = (token, boot);
        } else if token != Token::STOCK || boot.is_some() {
            self.raw_binding = Some(Box::new((token, boot)));
        }
        p.prepare_raw_frame();
        token
    }

    pub(super) fn take_raw_binding(&mut self) -> RawBinding {
        let stock = (crate::rrraw::state::Token::STOCK, None);
        self.raw_binding.as_deref_mut().map_or(stock, |binding| std::mem::replace(binding, stock))
    }

    /// Beer RR: notes what a dispatch of `p` ran and lets the raw chain record after it.
    pub(super) fn raw_dispatched(&mut self, list: &HostList, p: &HostPipeline) {
        let Some(program) = p.raw_program() else {
            return;
        };
        let (token, boot) = self.take_raw_binding();
        if crate::rrraw::state::program_bit(program) != 0 {
            p.raw_executed(list, program, token, boot, self.host_pipeline);
        }
        if crate::rrraw::dispatched(list, program, &|slot, dwords| self.beer_view(true, slot, dwords), boot) {
            self.after_foreign(list);
        }
    }

    /// Beer RR: a full-screen draw of the title's trace pass gives the raw chain its views.
    pub(super) fn raw_trace_drawn(&self, list: &HostList, p: &HostPipeline) {
        if crate::rrraw::trace_stages(p.raw_programs()) {
            crate::rrraw::trace_drawn(list, self.viewports.first().map(|v| [v.TopLeftX, v.TopLeftY, v.Width, v.Height]), &|slot, dwords| {
                self.beer_view(false, slot, dwords)
            });
        }
    }

    /// The compute program of `p`, just bound, may read the hair's tables:
    /// their textures are remembered (`crate::hairtables`).
    pub(super) fn note_hair_tables(&self, p: &HostPipeline) {
        if !p.is(Is::HairTables) {
            return;
        }
        let Some(stage) = p.stages.first() else { return };
        for &(table, dwords) in crate::hairtables::views(&stage.shader.hash) {
            if let Some(texture) = self.resolve_table_resource(true, 0, dwords) {
                crate::hairtables::note(table, texture);
            }
        }
    }

    /// Read the resolve's two compute tables from the bound view heap.
    /// Only the SRV is required. rrhit decides whether a missing size is
    /// unambiguous for this texture and the current rendering resolution.
    pub(super) fn rr_resolve_lookup(&self) -> Option<(usize, Option<[f32; 2]>)> {
        let (_, heap) = self.view_heap()?;
        // Only shader-visible heaps have a host. Use the title's extent,
        // excluding the dynamic slots the host adds to the heap.
        heap.host()?;
        self.rr_resolve_views(heap.start, heap.end())
    }

    pub(super) fn rr_resolve_views(&self, start: u64, end: u64) -> Option<(usize, Option<[f32; 2]>)> {
        let view = |(slot, dwords): (usize, u64)| {
            let &Root::Table(base) = self.compute.get(slot)? else { return None };
            let handle = crate::rrhit::checked_descriptor_handle(base, dwords, start, end)?;
            // Placed heaps can have unreadable backing. Probe before the
            // descriptor module's stripe-coherent read of the live record.
            if !crate::host::read_title(handle as *const u8, &mut [0; 16]) {
                return None;
            }
            crate::descriptor::view(handle)
        };
        let View::Shader(source, _) = view(crate::rrhit::VIEW)? else { return None };
        let size = match view(crate::rrhit::REFL_CBV) {
            Some(View::Constant(addr, bytes)) => crate::rrhit::read_cbv_refl_size(addr, bytes),
            _ => None,
        };
        Some((source, size))
    }

    pub(super) fn observe_rr_dispatch(&self, list: &HostList, p: &HostPipeline) {
        if !crate::rr::ready() {
            return;
        }
        if p.is(Is::RrResolve) {
            if crate::rrhit::wanted() {
                let frame = crate::rrhit::current_frame();
                if let Some((resource, cbv_refl_size)) = self.rr_resolve_lookup() {
                    crate::rrhit::snapshot(list, resource, cbv_refl_size, frame);
                } else {
                    crate::rrhit::invalidate_for_frame(frame);
                }
            }
            let words = self.probe_view_words(true, 1, 152, 0, 120);
            if !words.is_empty() {
                crate::rr::note_view(&words);
            }
        }
        if p.is(Is::RrHitDistance)
            && let Some(resource) = self.resolve_table_resource(true, 1, 56)
        {
            crate::rr::note_hit_distance(resource);
        }
    }

    /// Keeps the water that the title's water ray pass, just recorded, has read, for Ray Reconstruction's guides
    /// (`crate::rr::water`). `groups`: where the arguments the pass ran with lie.
    #[cold]
    pub(super) fn keep_water(&mut self, list: &HostList, groups: (&ID3D12Resource, u64)) {
        let Some(read) = self.water_read(list) else {
            crate::rr::water::not_kept(format_args!("its textures are not where they were looked for"));
            return;
        };
        let dispatch = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH.0 as u32;
        let Some(signature) = host_signature_cloned(dispatch, crate::indirect::PART_BYTES as u32) else { return };
        if crate::rr::water::keep(list, &read, &signature, groups) {
            // The heaps are the title's still.
            self.host_compute_lost();
        }
    }

    /// What the title's water ray pass has just read: the slots of its water's surface and depth, two whole textures
    /// of one size, in the heap that is set, and its constants.
    pub(super) fn water_read(&mut self, list: &HostList) -> Option<crate::rr::water::Read> {
        use crate::rr::water::{CONSTANTS, CONSTANTS_BYTES, DEPTH, SURFACE};
        let (_, heap) = self.view_heap()?;
        let host = heap.host()?;
        let record = |(slot, dwords): (usize, u64)| {
            let &Root::Table(base) = self.compute.get(slot)? else { return None };
            let handle = crate::rrhit::checked_descriptor_handle(base, dwords, heap.start, heap.end())?;
            crate::host::read_title(handle as *const u8, &mut [0; 16]).then_some(handle)
        };
        let texture = |at| {
            let handle = record(at)?;
            let index = heap.index(handle)?;
            let (width, height) = split_texture(host.mirror(index, handle, true)?, ResourceType::Srv)?;
            Some((host.gpu_handle(index), [width, height]))
        };
        let ((surface, size), (depth, depth_size)) = (texture(SURFACE)?, texture(DEPTH)?);
        let Some(View::Constant(_, bytes)) = crate::descriptor::view(record(CONSTANTS)?) else { return None };
        if size != depth_size || bytes < CONSTANTS_BYTES {
            return None;
        }
        // (As a table's constants are bound, 32 bytes a descriptor.)
        let entry = (CONSTANTS.1 / 8) as u32;
        let constants = self.promoted_cbv_gpu_tracked(list, true, CONSTANTS.0 as u8, entry, &[], &mut true).ok()?;
        Some(crate::rr::water::Read { surface, depth, constants, size })
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            // Sampler-only path, no buffer upload to resolve.
            let _ = readable(list, u.kind, &view, None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// Cache only for this stage. A hit supplies the descriptor index as
    /// well as its heap, avoiding a second handle-to-index division.
    #[cfg(not(feature = "diagnostics"))]
    #[inline]
    pub(super) fn mirror_samplers(&self, used: &[UsedResource], compute: bool, check_table: bool) {
        // The stage plan can name many views in one non-sampler table.
        // Cache only the base classification, never the sampler contents.
        let mut view_table = None;
        let mut cached: Option<(&crate::descriptor::Heap, &crate::descriptor::host::HostHeap)> = None;
        let roots = self.roots_ref(compute);
        let fast = fast_draw_bindings();
        for u in used {
            let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else { continue };
            let handle = table + u64::from(u.table_offset_dwords) * 4;
            let hit = cached.and_then(|(heap, host)| heap.index(handle).map(|i| (heap, host, i)));
            let (heap, host, resolved) = if let Some((heap, host, index)) = hit {
                (heap, host, Some(index))
            } else {
                if view_table == Some(table) {
                    continue;
                }
                let key = if check_table { table } else { handle };
                let Some((heap, index)) = self.heap_index(key) else { continue };
                if check_table && !heap.samplers() {
                    view_table = Some(table);
                    continue;
                }
                let Some(host) = heap.host() else { continue };
                if std::ptr::from_ref(heap) as usize == self.heaps[1] {
                    cached = Some((heap, host));
                }
                (heap, host, (key == handle).then_some(index))
            };
            let Some(index) = resolved.filter(|_| fast).or_else(|| heap.index(handle)) else { continue };
            if index < host.count() {
                host.mirror_sampler_fast(index, handle);
            }
        }
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    pub(super) fn mirror_sampler_used(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(not(feature = "diagnostics"))]
        {
            self.mirror_samplers(used, compute, false);
            let _ = list;
            return;
        }
        #[cfg(feature = "diagnostics")]
        for u in used {
            if !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    pub(super) fn sampler_tables(&self, list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        #[cfg(not(feature = "diagnostics"))]
        {
            self.mirror_samplers(used, compute, true);
            let _ = list;
            return;
        }
        // (The plan's entries read through tables.)
        #[cfg(feature = "diagnostics")]
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if self.heap_of(table).is_some_and(|h| h.samplers()) && !self.past_host(u, compute) {
                self.table_entry(list, u, compute);
            }
        }
    }

    pub(super) fn prepare_srv_cache(&mut self, refresh: (u64, u64), indirect_epoch: u64, seq: u64) {
        let key = (refresh.0, refresh.1, seq, self.seen.objects_emptied);
        if self.srv_cache_key != key {
            self.srv_cache_key = key;
            self.srv_gpu_cache.clear();
            self.fed_srv_pad_cache.clear();
        }
        let pad_key = (key.0, key.1, indirect_epoch, key.2, key.3);
        if self.srv_pad_gpu_key != pad_key {
            self.srv_pad_gpu_key = pad_key;
            self.srv_pad_gpu_cache.clear();
            self.fed_pad_gpu_cache.clear();
        }
    }

    pub(super) fn prepare_table_srv_cache(&mut self, refresh: (u64, u64), seq: u64, moved: u64) {
        let key = (refresh.0, refresh.1, seq, self.seen.objects_emptied, moved);
        let published = crate::descriptor::stage::published();
        let changed = self.table_srv_cache_key != key;
        if changed || self.placeholder_epoch != published {
            // Earlier draws and bundles still name the old slots. Only drop
            // the lookup entries, leaving the allocations and holds intact.
            self.placeholder_slots.clear();
            self.placeholder_epoch = published;
        }
        if changed {
            self.table_srv_cache_key = key;
            self.table_srv_slot_cache.clear();
        }
    }

    /// Both table CBVs and SRVs backed by constant records can reuse the
    /// same scratch copy only until a command may have written its source.
    pub(super) fn prepare_cbv_cache(&mut self, refresh: (u64, u64), indirect_epoch: u64, seq: u64) {
        let key = (refresh.0, refresh.1, indirect_epoch, seq);
        if self.cbv_cache_key != key {
            self.cbv_cache_key = key;
            self.cbv_gpu_cache.clear();
            self.const_raw_srv.clear();
            self.table_const_raw_srv.clear();
        }
    }

    pub(super) fn invalidate_bundle_views(&mut self) {
        self.bind_cache.iter_mut().for_each(|c| c.key = None);
        self.held_raw_bufs = HeldRawBufs::default();
        self.fed_table_srv_cache.clear();
        self.bundle_cache.clear();
        self.bundle_records.clear();
        self.promoted_stage_cache.invalidate();
    }

    #[inline]
    pub(super) fn begin_raw_list(&mut self, list_id: u64) {
        if self.raw_list != list_id {
            self.raw_list = list_id;
            self.invalidate_bundle_views();
        }
    }

    #[inline]
    pub(super) fn raw_view_valid(buffer: &ID3D12Resource, offset: u64, len: u64) -> bool {
        if crate::host::host().is_none() {
            return false;
        }
        // SAFETY: a live D3D12 buffer resource.
        let width = unsafe { buffer.GetDesc() }.Width;
        let first = offset & !3;
        let elements = (len / 4).clamp(1, u64::from(u32::MAX));
        first.checked_add(elements * 4).is_some_and(|end| end <= width)
    }

    #[inline]
    pub(super) fn write_raw_srv(
        &mut self,
        host: &crate::descriptor::host::HostHeap,
        slot: u32,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        write_shadow: bool,
    ) -> bool {
        if !Self::raw_view_valid(buffer, offset, len) {
            return false;
        }
        // State owns both the dynamic allocation and its COM reference.
        // A cut forgets the pointer index only, never the earlier list's holds.
        self.held_raw_bufs.hold(buffer.as_raw() as usize, || self.held.push(HeldResource(buffer.clone().into())));
        host.raw_at_fast(slot, buffer, offset, len, write_shadow, false);
        true
    }

    #[inline]
    pub(super) fn reused_view(&self, key: &HostViewKey) -> Option<u32> {
        self.flags.host_view_cache.then(|| self.host_views.get(key).copied()).flatten()
    }

    #[inline]
    pub(super) fn made_view(&mut self, key: HostViewKey, slot: u32) {
        if self.flags.host_view_cache {
            self.host_views.insert(key, slot);
        }
    }

    /// Finds or creates a raw view slot keyed by what it shows
    /// ([`HostViewKey::Raw`]), keeping the slot in `host_views` only when the
    /// view was actually written.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn raw_view(
        &mut self,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        buffer: &ID3D12Resource,
        offset: u64,
        len: u64,
        write_shadow: bool,
    ) -> Option<RawSlot> {
        let key = HostViewKey::Raw {
            heap: heap_key,
            resource: buffer.as_raw() as usize,
            offset,
            len,
            write_shadow,
        };
        if let Some(slot) = self.reused_view(&key) {
            return Some(RawSlot::Found(slot));
        }
        let slot = self.single(heap_key, host)?;
        if self.write_raw_srv(host, slot, buffer, offset, len, write_shadow) {
            self.made_view(key, slot);
            Some(RawSlot::Made(slot))
        } else {
            Some(RawSlot::Refused(slot))
        }
    }

    /// The host texture a shader view of the title's shows, keyed by what the
    /// view displays ([`HostViewKey::View`]).
    #[inline]
    pub(super) fn typed_view_key(&self, heap_key: usize, view: &View) -> Option<(HostViewKey, ID3D12Resource)> {
        if !self.flags.host_view_cache {
            return None;
        }
        let View::Shader(resource, desc) = view else { return None };
        let copy = crate::resource::host_copy(*resource as This)?;
        let key = HostViewKey::View { heap: heap_key, resource: copy.texture.as_raw() as usize, desc: *desc };
        Some((key, copy.texture.clone()))
    }

    /// Whether [`State::reused_view`] finds `slot` from now on.
    #[inline]
    pub(super) fn made_typed_view(&mut self, key: Option<(HostViewKey, ID3D12Resource)>, kind: HeldViewKind, slot: u32) -> bool {
        let Some((key, texture)) = key.filter(|_| kind == HeldViewKind::Made) else { return false };
        self.held.push(HeldResource(texture.into()));
        self.made_view(key, slot);
        true
    }

    /// Keeps a raw view into the fed graphics heap in `fed_table_srv_cache`
    /// only if it shows the view; a refused slot is never steady (`3edc3b2`).
    #[inline]
    pub(super) fn keep_fed_raw(
        &mut self,
        key: (usize, u64, u32),
        view: RawSlot,
        bias: u32,
        in_bundle: bool,
        steady_out: &mut bool,
    ) -> u32 {
        match view.shown() {
            Some(slot) => self.fed_table_srv_cache.insert(key, slot, bias, in_bundle),
            None => *steady_out = false,
        }
        view.slot()
    }

    /// Cache only the descriptor. Always resolve the source, request its
    /// refresh or take a fresh card snapshot first. Writes to the same
    /// buffer do not change the descriptor. Direct-only slots have a separate key.
    /// (Ported from VODKA v0.7.7, GPL-3.0-or-later.)
    #[cfg(test)]
    #[inline]
    pub(super) fn table_raw_slot(
        &mut self,
        key: (usize, usize, u64, u64, bool),
        make: impl FnOnce(&mut Self) -> Option<u32>,
    ) -> Option<(u32, bool)> {
        let (view, made) = self.table_raw_slot_checked(key, |s| make(s).map(RawSlot::Made))?;
        Some((view.slot(), made))
    }
}
