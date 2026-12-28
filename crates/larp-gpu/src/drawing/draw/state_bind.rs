//! `State`: the pipeline and root arguments bound for a draw.

use super::*;

impl State {
    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    pub(super) fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    pub(super) fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heap_index(handle).map(|(heap, _)| heap)
    }

    #[inline]
    pub(super) fn heap_index(&self, handle: u64) -> Option<(&'static crate::descriptor::Heap, u32)> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find_map(|h| h.index(handle).map(|i| (h, i)))
    }

    /// Requests the bound pipeline once, before deciding which inputs a
    /// direct draw or mesh dispatch needs. Its lifetime is the title pipeline's.
    pub(super) fn direct_pipeline<'p>(pipeline: This, mesh: bool) -> Option<&'p HostPipeline> {
        if crate::pipeline::is_skipped(pipeline) {
            return None;
        }
        let Some(p) = crate::pipeline::host_pipeline(pipeline) else {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Pipeline);
            return None;
        };
        if p.compute || p.mesh != mesh {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Setup);
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return None;
        }
        Some(p)
    }

    /// Brings the host list up to date for a non-indexed draw or mesh dispatch,
    /// returning the resolved pipeline for rectangle handling and HUD capture.
    pub(super) fn prepare_for<'p>(&mut self, list: &HostList, mesh: bool) -> Option<&'p HostPipeline> {
        let p = Self::direct_pipeline(self.pipeline as This, mesh)?;
        self.prepare_with(
            list,
            p,
            false,
            #[cfg(feature = "diagnostics")]
            PrepPath::Direct,
        )
        .then_some(p)
    }

    /// Binds a pipeline the caller has already resolved and checked for the
    /// command's kind, including for indexed and indirect draws.
    pub(super) fn prepare_with(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        indexed: bool,
        #[cfg(feature = "diagnostics")] path: PrepPath,
    ) -> bool {
        if p.rects != crate::pipeline::host::RectMode::None && self.topology != RECTANGLES {
            // Its geometry stage or zero-GS expansion assumes rectangle lists.
            once!("rectangle pipeline: drawn with another topology");
        }
        let (p, hide) = self.quad_pipeline_hiding(p);
        if !self.bind(list, p, false) {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(path, PrepFailure::Bind);
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(path, PrepFailure::Geometry);
            return false;
        }
        // Consecutive hidden draws need neither a restore nor another
        // empty scissor. A replay or changed scissor reset the shadow.
        if hide && !self.quad_hidden {
            // The title's mask leaves at most one pixel of each quad and the
            // variant that applies it is still being made: the draw runs its
            // vertex stage (what it stores still lands) and draws no pixel,
            // instead of drawing its whole surface.
            let empty = RECT { left: 0, top: 0, right: 0, bottom: 0 };
            let rects = [empty; 16];
            crate::draw::scissors(list, &rects[..self.scissors.len().clamp(1, 16)]);
            self.quad_hidden = true;
        } else if !hide && self.quad_hidden {
            crate::draw::scissors(list, &self.scissors);
            self.quad_hidden = false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            crate::barriers::drawn(list, *self.target_hash.get_or_insert_with(|| target_hash(&[], 0)));
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. Drop the draw if the index buffer has no host copy or
    /// any required input's first upload was refused.
    pub(super) fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        if slots == 0 && !indexed {
            #[cfg(feature = "diagnostics")]
            INPUT_SETS[1].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::buffer_seq(), crate::frame::current());
        let ((list_id, _), _, _) = at;
        let index_stands = !indexed || self.input_index == Some(at);
        let vi = &mut self.vertex_input;
        // A new epoch records every slot read; with per-slot recording off,
        // so do another pipeline's set of slots and a slot not recorded
        // whole (as the whole key did).
        let fresh = vi.epoch != Some(at)
            || (!per_slot_vertex_dirty() && (vi.slots != slots || slots & !vi.resolved != 0));
        let todo = vertex_plan(fresh, slots, vi.dirty, vi.resolved);
        let vertex_stands = todo == 0;
        // What stands: its copies' use noted. In release builds, non-uploaded
        // copies already had `used_again()` stamped for `at.2` (this frame) on
        // the draw that recorded them and have no open write lock to track.
        if !fresh {
            let mut clean = slots & !todo;
            while clean != 0 {
                let slot = clean.trailing_zeros() as usize;
                clean &= clean - 1;
                if let Some((shadow, address, len)) = &vi.shadows[slot]
                    && (cfg!(feature = "diagnostics") || shadow.has_uploaded())
                {
                    shadow.used_by(list, *address, *len, Ask::sized(Who::Vertex, *len));
                }
            }
        }
        if indexed && index_stands && let Some(shadow) = &self.index_copy
            && (cfg!(feature = "diagnostics") || shadow.has_uploaded())
        {
            let len = u64::from(self.index.size);
            shadow.used_by(list, self.index.address, len, Ask::sized(Who::Index, len));
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            if fresh {
                // Slots the pipeline does not read are set as zero views
                // (below its highest) and their copies let go, as before.
                let mut unread = !slots;
                while unread != 0 {
                    let slot = unread.trailing_zeros() as usize;
                    unread &= unread - 1;
                    vi.views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                    vi.shadows[slot] = None;
                }
                vi.resolved = 0;
                vi.epoch = Some(at);
                vi.slots = slots;
            }
            for slot in vertex_slots(todo, fast_draw_bindings()) {
                let bit = 1u32 << slot;
                vi.dirty &= !bit;
                let v = self.vertex[slot];
                if v.address == 0 || v.size == 0 {
                    vi.views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                    vi.shadows[slot] = None;
                    vi.resolved |= bit;
                    continue;
                }
                let Ok(shadow) = self.memo.find_copy(v.address, u64::from(v.size), Asker::Vertex) else {
                    // Views changed above are not on the host list yet: the
                    // next draw records every slot.
                    vi.epoch = None;
                    return false;
                };
                let Some(shadow) = shadow.cloned() else {
                    // No host copy yet: a zero view, asked again by the next draw.
                    vi.views[slot] = D3D12_VERTEX_BUFFER_VIEW::default();
                    vi.shadows[slot] = None;
                    vi.resolved &= !bit;
                    continue;
                };
                shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Vertex, u64::from(v.size)));
                vi.views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                vi.shadows[slot] = Some((shadow, v.address, u64::from(v.size)));
                vi.resolved |= bit;
            }
            // Fresh: the complete range through the highest slot read
            // (holes as zero views); else the span of the slots recorded
            // again, the slots between them as they are on the host list.
            if let Some(span) = vertex_span(fresh, slots, todo)
                && let Some(span) = (if ia_dedup() { vi.vertex_changes(list_id, span) } else { Some(span) })
            {
                let from = span.start as u32;
                // SAFETY: an open list; the views name live host buffers.
                unsafe { l.IASetVertexBuffers(from, Some(&vi.views[span])) };
            }
        }
        if !index_stands {
            self.input_index = None;
            self.index_copy = None;
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size), Ask::sized(Who::Index, u64::from(v.size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            if !ia_dedup() || self.vertex_input.index_needs_set(list_id, &view) {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
            }
            self.index_copy = Some(shadow);
            self.input_index = Some(at);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    pub(super) fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    pub(super) fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    ///
    /// With `LARP_UBER_DUMP` set, each bound command's watched constant
    /// words are observed for a W11 profile ([`State::observe_uber`]).
    #[inline]
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // Once a command, however often it is bound: this advances the chain
        // of the raw shadows.
        let raw_shadow = if compute && crate::raw_shadows::armed() {
            self.raw_chains.bind_pipeline(p)
        } else {
            crate::raw_shadows::Bound::default()
        };
        // Beer RR: as the raw shadows, asked once a command: a bind made again must not count twice.
        let raw_token = self.raw_bind_token(p, compute);
        let bound = self.bind_pipeline(list, p, compute, &raw_shadow, raw_token)
            || self.bind_again(list, p, compute, &raw_shadow, raw_token);
        if bound && crate::uber_dump::enabled() {
            self.observe_uber(p, compute);
        }
        bound
    }

    /// A bind that was short of dynamic slots is made again as lists the card
    /// has run give some back (`crate::descriptor::room`). One that failed for
    /// another reason stays failed.
    #[cold]
    pub(super) fn bind_again(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        raw_shadow: &crate::raw_shadows::Bound,
        raw_token: crate::rrraw::state::Token,
    ) -> bool {
        use crate::descriptor::room;
        room::take_short()
            && room::again(|| {
                let bound = self.bind_pipeline(list, p, compute, raw_shadow, raw_token);
                (bound || !room::take_short()).then_some(bound)
            })
    }

    /// The PSO a command of `p` records with ([`HostPipeline::pso_for_roots`]):
    /// its W11 twin when the twin is decided by root constants alone and
    /// the title's root constants hold every assumed word, else the base.
    ///
    /// A twin that assumes a constant-view word is never picked at
    /// recording: those bytes reach the GPU from the host copy refreshed at
    /// submission (and GPU work earlier in the submission may write them),
    /// so no read here can prove what the command will see. The base
    /// runs.
    #[inline(always)]
    pub(super) fn uber_pso<'p>(
        &self,
        p: &'p HostPipeline,
        compute: bool,
    ) -> (&'p ID3D12PipelineState, Option<&'p windows::core::IUnknown>) {
        if p.twin().is_none() {
            return (&p.pso, p.pso_unk.as_ref());
        }
        // (Each decision is counted by the guard: `crate::uber_guard::report`.)
        let roots = self.roots_ref(compute);
        p.pso_for_roots(|slot| root_constants(roots, slot))
    }

    /// Sets `pso` (the base of `p` or its twin) on the host list and keeps
    /// it for the list: the title may release the pipeline before it
    /// submits.
    pub(super) fn set_host_pso(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        pso: &ID3D12PipelineState,
        unk: Option<&windows::core::IUnknown>,
    ) {
        let _zone = larp_tracy::zone!("draw: host pipeline set");
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let list_id = list.id();
        if self.kept_list != list_id {
            self.kept_list = list_id;
            self.kept_ptrs.clear();
            self.noted_pipelines.clear();
            self.kept_unk.clear();
        }
        let l = &list.list;
        // SAFETY: an open list and a live pipeline of the bound root
        // signature (a twin is made with its base's).
        let set_pipeline = || unsafe { l.SetPipelineState(pso) };
        if let Some(trace) = &p.hooks_for(pso).bind_trace {
            let (bind, elapsed_us) = if compute {
                trace.measure(set_pipeline)
            } else {
                trace_graphics_bind(list, list_id, p, trace, set_pipeline)
            };
            if elapsed_us >= trace.threshold_us {
                tracing::info!(
                    elapsed_us,
                    bind,
                    kind = if compute { "compute" } else { "graphics" },
                    prewarmed = trace.prewarmed,
                    list = list_id,
                    pso = format_args!("{:p}", pso.as_raw()),
                    blob = %trace.blob,
                    shaders = %p.name,
                    "PSO bind: SetPipelineState"
                );
            }
        } else {
            set_pipeline();
        }
        self.host_pipeline = pso.as_raw() as usize;
        // First use records the name and takes the hold together. Both
        // sets are cleared together when the host list changes.
        if !self.noted_pipelines.insert(self.host_pipeline) {
            return;
        }
        list.used_pipeline(&p.name);
        // The title may release the pipeline before it submits the list.
        match unk {
            Some(unk) => self.keep_unk(list, self.host_pipeline, Some(unk)),
            // (A twin whose handle could not be pre-cast: kept by COM.)
            None if self.kept_ptrs.insert(self.host_pipeline) => list.keep(pso),
            None => {}
        }
    }

    /// `LARP_UBER_DUMP`: counts what the bound command of `p` finds at
    /// each constant word a W11 profile could assume
    /// ([`crate::uber_dump::observe_stage`]): its root constants, and the
    /// dwords of its tables' constant views read only where a guard could
    /// read them (never GPU-owned or GPU-written title memory).
    #[cold]
    pub(super) fn observe_uber(&self, p: &HostPipeline, compute: bool) {
        let roots = self.roots_ref(compute);
        let hazards = crate::uber_guard::Hazards { repeated: false, unknown_writes: false, gpu_writes: &[], copies: &[] };
        for stage in &p.stages {
            crate::uber_dump::observe_stage(
                stage,
                |slot| root_constants(roots, slot),
                |slot, entry| bound_cbv(roots, slot, entry),
                &hazards,
            );
        }
    }

    pub(super) fn bind_pipeline(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        compute: bool,
        raw_shadow: &crate::raw_shadows::Bound,
        raw_token: crate::rrraw::state::Token,
    ) -> bool {
        let _zone = larp_tracy::zone_fine!("draw: bind (pipeline, roots, tables)");
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.mark_replay_needed(true);
        }
        if !compute {
            self.flush_replay(list);
        }
        let list_id = list.id();
        self.begin_raw_list(list_id);
        // (VODKA v0.7.7 also tracks a per-list RTAS write epoch; Tequila's
        // HostList has none, so RTAS root SRVs keep being elided as before.)
        let epochs = || (list_id, list.indirect_epoch(), list.texture_writes());
        if compute || crate::cardzones::draws_by_pipeline() {
            crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
        } else {
            crate::cardzones::mark(list, self.targets_key | 2, || self.targets_name());
        }
        let ci = usize::from(compute);
        let pso = p.pso.as_raw() as usize;
        let root = p.root.as_raw() as usize;
        // W11: the PSO this command records with: the pipeline's
        // constant-specialized twin when its root constants prove every
        // assumed word, else the base. One predicted branch without a twin.
        //
        // A program of the sun's or the lamps' shadows runs its raw version where its
        // group's chain goes raw for DLSS Ray Reconstruction (`crate::raw_shadows`): like the
        // twin, that differs from the pipeline in its code alone (same root signature), and takes
        // precedence. Looked at ([`State::bind`]) only once Ray Reconstruction has upscaled a
        // frame: until then this is one relaxed load per compute bind.
        // Beer RR: a raw token runs the program's raw sibling (same root signature) where one
        // was made; one relaxed load per bind on a stock boot.
        let raw_sibling = (raw_token != crate::rrraw::state::Token::STOCK)
            .then(|| p.bound_pso(raw_token))
            .filter(|sibling| sibling.as_raw() != p.pso.as_raw());
        let (run_pso, run_unk) = match (&raw_shadow.pso, raw_sibling) {
            (Some(made), _) => (&made.pso, made.unk.as_ref()),
            (None, Some(sibling)) => (sibling, None),
            (None, None) => self.uber_pso(p, compute),
        };
        let run_raw = run_pso.as_raw() as usize;
        let key = |state: &State| BindKey {
            pso, root, heaps: state.heaps, quad: state.quad_bits,
            refresh: list.refresh_key(), indirect: list.indirect_epoch(), textures: list.texture_writes(),
            frame: crate::frame::current(), live: state.live.serial(), opened: crate::bufobj::opened(),
            moved: crate::descriptor::stage::moved(), published: crate::descriptor::stage::published(),
            seq: crate::descriptor::stage::seq(), ended: crate::descriptor::ended_count(),
        };
        // (nor does a raw-shadow program while armed: its PSO and user data follow its chain)
        let candidate = fast_bind_enabled() && p.stages.len() <= 2 && !raw_shadow.shadow;
        if candidate && self.bind_cache[ci].key.is_some()
            && pso_bound_for(p, self.host_pipeline, run_raw) && self.host_roots[ci] == root && self.host_heaps == self.heaps
            && self.bind_cache[ci].matches(key(self))
        {
            // Base and twin share the root signature and every root
            // argument: switching between them is the PSO alone.
            if self.host_pipeline != run_raw {
                self.set_host_pso(list, p, compute, run_pso, run_unk);
            }
            // A sampler descriptor may be rewritten without rebinding its
            // table. Keep the normal mirror check on these hits.
            if self.heaps[1] != 0 {
                for stage in &p.stages {
                    self.sampler_tables(list, &stage.plan.table_used, compute);
                }
            }
            let cache = &mut self.bind_cache[ci];
            let dirty = cache.dirty_slots;
            if dirty != 0 {
                cache.dirty_slots = 0;
                let roots = if compute { &self.compute } else { &self.graphics };
                for stage in &mut cache.stages[..p.stages.len()] {
                    if stage.patch(roots, dirty) {
                        // SAFETY: the signature, list and complete block are unchanged.
                        unsafe { self.sent.constants(list, compute, stage.param, &stage.values) };
                    }
                }
            }
            return true;
        }
        // Only the full bind resolves shadow copies and visits root views.
        let _memo = crate::descriptor::host::memo_scope(list_id as usize);
        let sent_epochs = epochs();
        self.sent.visited = 0;
        // A failed or partial bind must not resurrect an older hit.
        self.bind_cache[ci].key = None;
        let l = &list.list;
        if CAST_USE_DIRTY.get() {
            CAST_USE.with_borrow_mut(CastUse::clear);
            CAST_USE_DIRTY.set(false);
        }
        #[cfg(feature = "diagnostics")]
        self.watch_picks(p, compute);
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        if self.host_heaps != self.heaps {
            let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
            let mut count = 0;
            for heap in self
                .heaps
                .iter()
                .filter(|&&h| h != 0)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
            {
                list.keep(&heap.heap);
                heaps[count] = Some(heap.heap.clone());
                count += 1;
            }
            // SAFETY: an open list and shader-visible heaps.
            unsafe { l.SetDescriptorHeaps(&heaps[..count]) };
            self.host_heaps = self.heaps;
            self.host_roots = [0; 2];
        }
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute, sent_epochs);
            if self.kept_list != list_id {
                self.kept_list = list_id;
                self.kept_ptrs.clear();
                self.noted_pipelines.clear();
                self.kept_unk.clear();
            }
            // Root signatures shared by consecutive PSOs are already held.
            self.keep_unk(list, root, p.root_unk.as_ref());
        } else {
            self.sent.sync_epochs(compute, sent_epochs, || p.static_data_params);
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != run_raw {
            self.set_host_pso(list, p, compute, run_pso, run_unk);
        }
        // Hoist per-draw invariant view-heap, live-serial, and epoch setup once
        // across all stages (VS/MS + PS) instead of repeating it 2–3× per draw.
        let (mut any_lists, mut any_promoted_srvs, mut any_promoted_views, mut any_promoted_cbvs) =
            (false, false, false, false);
        let mut fast_bind = candidate;
        for s in &p.stages {
            if fast_bind {
                fast_bind = BindCache::eligible(s);
            }
            any_lists |= s.plan.lists;
            any_promoted_srvs |= !s.promoted_srvs.is_empty();
            any_promoted_views |= !s.promoted_table_srvs.is_empty()
                || s.promoted_bundle.is_some()
                || !s.promoted_table_uavs.is_empty()
                || s.promoted_uav_bundle.is_some();
            any_promoted_cbvs |= !s.promoted_cbvs.is_empty();
        }
        let snapshot = fast_bind.then(|| key(self));
        if fast_bind {
            self.bind_cache[ci].refresh_on_rebind = p.layer_constants.is_some();
            self.bind_cache[ci].tables.clear();
        }
        let list_ctx = if any_lists || any_promoted_views {
            match self.heaps[0] {
                0 => None,
                h => {
                    let heap = crate::descriptor::heap(h as This);
                    heap.host().map(|host| {
                        let heap_key = std::ptr::from_ref(heap) as usize;
                        let staged_here = if self.last_staged_heap.0 == heap_key {
                            self.last_staged_heap.1
                        } else {
                            let here = crate::descriptor::stage::region_in(&host.heap);
                            self.last_staged_heap = (heap_key, here);
                            here
                        };
                        let live = self.live.begin();
                        self.seen.begin(list, live);
                        (heap, host, heap_key, staged_here, list_id, self.live.serial())
                    })
                }
            }
        } else {
            None
        };
        let hoisted_epochs = if any_lists || any_promoted_srvs || any_promoted_views || any_promoted_cbvs {
            let refresh_key = list.refresh_key();
            let indirect_epoch = sent_epochs.1;
            let stage_seq = crate::descriptor::stage::seq();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.objects_now();
            if any_promoted_srvs {
                self.prepare_srv_cache(refresh_key, indirect_epoch, stage_seq);
            }
            if let Some((_, _, heap_key, Some(_), list_id, live_serial)) = list_ctx {
                self.staged_memo.sync(StagedScope {
                    heap_key,
                    list_id,
                    live_serial,
                    moved: crate::descriptor::stage::moved(),
                    seq: stage_seq,
                    published: crate::descriptor::stage::published(),
                }, self.flags.carry_stream_isolate);
            }
            self.prepare_cbv_cache(refresh_key, indirect_epoch, stage_seq);
            Some((refresh_key, indirect_epoch, stage_seq))
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        let promoted_cache_on = promoted_stage_cache_enabled() && !crate::shows::stale_any();
        #[cfg(not(feature = "diagnostics"))]
        let promoted_cache_on = promoted_stage_cache_enabled();
        let pso_raw = pso;
        let mut writes_buffers = false;
        for (stage_i, stage) in p.stages.iter().enumerate() {
            if fast_bind {
                let cached = &mut self.bind_cache[ci].stages[stage_i];
                cached.patches.clear();
                cached.slots = 0;
            }
            let t = stage.translated();
            let plan = &stage.plan;
            // Diagnostics, with the fed heap's check: what the stage's roots
            // and tables ask of the fed heap is this program's.
            #[cfg(feature = "diagnostics")]
            let _fed = crate::heapfeed::Binding::stage(stage.shader.stage, &stage.shader.hash);
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(&stage.shader.hash);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds: the dispatch is dropped
            // (`LARP_DROP_UNBUILT_RT=0` runs it).
            if plan.memory && !plan.structures && !crate::rt::walks_unbuilt(&stage.shader.hash) {
                return false;
            }
            // What the shader can store to buffers: the translator's flags,
            // narrowed for a replacement whose code is proven to store none
            // (`LARP_STORE_PROVENANCE`, [`stage_writes_buffers`]).
            let writes = stage_writes_buffers(p, stage);
            STORES.set(writes);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let mut made = std::mem::take(&mut self.scratch.made);
            made.clear();
            let list_view = if plan.lists {
                self.table_lists(list, t, plan, compute, list_ctx, &mut made)
            } else {
                #[cfg(feature = "diagnostics")]
                if !plan.table_used.is_empty() {
                    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                }
                self.sampler_tables(list, &plan.table_used, compute);
                None
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if plan.lists && list_view.is_none() {
                self.scratch.made = made;
                if !crate::descriptor::room::short() {
                    once!(
                        "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory \
                         or a refused upload)"
                    );
                }
                return false;
            }
            if fast_bind && plan.lists {
                // Only the successful walk can certify that these tables have
                // no remaining per-read obligations or temporary descriptors.
                fast_bind = self.remember_standing_tables(plan, compute, list_id);
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            writes_buffers |= writes;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && t.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    self.scratch.made = made;
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // The list cannot change mid-bind. Only static parameters
            // need to observe writes between stages.
            if p.static_data_params != 0 {
                self.sent.sync_epochs(compute, epochs(), || p.static_data_params);
            }
            let has_promoted_views = !stage.promoted_table_srvs.is_empty()
                || stage.promoted_bundle.is_some()
                || !stage.promoted_table_uavs.is_empty()
                || stage.promoted_uav_bundle.is_some();
            let promoted_read_only = stage.promoted_table_uavs.is_empty() && stage.promoted_uav_bundle.is_none();
            let promoted_total_args = stage.promoted_srvs.len()
                + stage.promoted_table_srvs.len()
                + usize::from(stage.promoted_bundle.is_some())
                + stage.promoted_cbvs.len();
            let stage_cache_eligible = promoted_cache_on
                && promoted_read_only
                && promoted_total_args > 0
                && promoted_total_args <= PROMOTED_STAGE_MAX_ARGS
                && (!has_promoted_views || list_ctx.is_some());
            let stage_ptr = std::ptr::from_ref(stage) as usize;
            let mut promoted_srv_shifts = 0u32;
            let mut cached_promoted_slot: Option<(usize, usize)> = None;
            let mut pending_cache: Option<PendingStage> = None;
            if stage_cache_eligible
                && let Some((refresh_key, indirect_epoch, stage_seq)) = hoisted_epochs
            {
                let texture_writes = list.texture_writes();
                let epoch = self.promoted_stage_cache.begin_stage(PromotedStageEpoch {
                    list_id: refresh_key.0,
                    refresh_epoch: refresh_key.1,
                    indirect_epoch,
                    stage_seq,
                    texture_writes,
                    objects_emptied: self.seen.objects_emptied,
                    live_serial: list_ctx.map_or(0, |c| c.5),
                    heap_key: list_ctx.map_or(self.heaps[0], |c| c.2),
                    ..Default::default()
                });
                let roots = if compute { &self.compute } else { &self.graphics };
                let table_slots = &self.table_slots[usize::from(compute)];
                if let Some((set_idx, way_idx)) =
                    self.promoted_stage_cache.lookup(stage_ptr, pso_raw, compute, roots, table_slots)
                {
                    let entry = self.promoted_stage_cache.entry(set_idx, way_idx);
                    if fast_bind {
                        self.bind_cache[ci].remember(&entry.tables[..usize::from(entry.table_count)]);
                    }
                    promoted_srv_shifts = entry.promoted_srv_shifts;
                    let srv_table_len = usize::from(entry.srv_table_len);
                    let args = &entry.args;
                    for arg in &args[..srv_table_len] {
                        // SAFETY: cached live GPU VA / descriptor table handle validated against current epochs.
                        unsafe { self.sent.set(list, compute, arg.param, arg.kind, arg.value) };
                    }
                    cached_promoted_slot = Some((set_idx, way_idx));
                } else if let Some((tables, table_count)) =
                    collect_promoted_table_slots(stage, roots, table_slots)
                {
                    pending_cache = Some(PendingStage::new(epoch, tables, table_count));
                }
            }
            if promoted_total_args > 0 && cached_promoted_slot.is_none() && pending_cache.is_none() {
                fast_bind = false;
            }
            if cached_promoted_slot.is_none() {
                if !stage.promoted_srvs.is_empty() {
                    for &(srv_idx, table_slot, entry, max_bytes, param) in &stage.promoted_srvs {
                        let mut steady = true;
                        let Ok((gpu, bias)) =
                            self.promoted_srv_gpu(list, compute, table_slot, entry, max_bytes, &mut steady)
                        else {
                            self.scratch.made = made;
                            return false;
                        };
                        promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(srv_idx));
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: gpu, param, kind: Arg::Srv }, steady);
                        }
                        // SAFETY: an open list; `gpu` is 16-byte aligned in live memory
                        // with at least `max_bytes` valid bytes (or zero-padded tail).
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                    }
                }
                if has_promoted_views {
                    let Some((heap, host, heap_key, staged_here, _, _)) = list_ctx else {
                        self.scratch.made = made;
                        once!("draw: dropped, a stage binds promoted table SRVs without a bound view heap");
                        return false;
                    };
                    self.seen.textures_now(list);
                    if let Some((refresh_key, _, stage_seq)) = hoisted_epochs {
                        let moved = crate::descriptor::stage::moved();
                        self.staged_memo.observe_move(moved);
                        self.prepare_table_srv_cache(refresh_key, stage_seq, moved);
                    }
                    for &(shift_idx, table_slot, entry, encoded_shape, param) in &stage.promoted_table_srvs {
                        let mut steady = true;
                        let Some((handle, bias)) = self
                            .promoted_table_view_slot(
                                list,
                                host,
                                heap,
                                heap_key,
                                staged_here,
                                compute,
                                table_slot,
                                entry,
                                encoded_shape,
                                ResourceType::Srv,
                                false,
                                None,
                                &mut steady,
                            )
                            .map(|(slot, bias)| (host.gpu_handle(slot), bias))
                        else {
                            self.scratch.made = made;
                            if !crate::descriptor::room::short() {
                                once!("draw: dropped, a promoted table SRV could not be made");
                            }
                            return false;
                        };
                        if shift_idx != 0xFF {
                            promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
                        }
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: handle.ptr, param, kind: Arg::Table }, steady);
                        }
                        // SAFETY: an open list; `handle` points into the bound shader-visible
                        // view heap at a shape-verified live (or null) SRV descriptor.
                        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                    }
                    if let Some(bundle) = &stage.promoted_bundle {
                        let mut steady = true;
                        let Some(first) = self.promoted_bundle_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            bundle,
                            ResourceType::Srv,
                            &mut promoted_srv_shifts,
                            &mut steady,
                        ) else {
                            self.scratch.made = made;
                            if !crate::descriptor::room::short() {
                                once!("draw: dropped, a bundle of promoted table SRVs could not be made");
                            }
                            return false;
                        };
                        let handle_ptr = host.gpu_handle(first).ptr;
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: handle_ptr, param: bundle.param, kind: Arg::Table }, steady);
                        }
                        // SAFETY: an open list; `bundle.count` consecutive slots of the
                        // bound view heap, each a shape-verified live (or null) SRV.
                        unsafe { self.sent.set(list, compute, bundle.param, Arg::Table, handle_ptr) };
                    }
                    for &(shift_idx, table_slot, entry, encoded_shape, param) in &stage.promoted_table_uavs {
                        let mut unused_steady = false;
                        let Some((slot, bias)) = self.promoted_table_view_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            table_slot,
                            entry,
                            encoded_shape,
                            ResourceType::Uav,
                            false,
                            None,
                            &mut unused_steady,
                        ) else {
                            self.scratch.made = made;
                            if !crate::descriptor::room::short() {
                                once!("draw: dropped, a promoted table UAV could not be made");
                            }
                            return false;
                        };
                        if shift_idx != 0xFF {
                            promoted_srv_shifts |= ((bias >> 2) & 3) << (2 * u32::from(shift_idx));
                        }
                        // SAFETY: an open list; a slot of the bound view heap that holds
                        // a UAV of the shader's dimension, or a null one.
                        unsafe { self.sent.set(list, compute, param, Arg::Table, host.gpu_handle(slot).ptr) };
                    }
                    if let Some(uav_bundle) = &stage.promoted_uav_bundle {
                        let mut unused_steady = false;
                        let Some(first) = self.promoted_bundle_slot(
                            list,
                            host,
                            heap,
                            heap_key,
                            staged_here,
                            compute,
                            uav_bundle,
                            ResourceType::Uav,
                            &mut promoted_srv_shifts,
                            &mut unused_steady,
                        ) else {
                            self.scratch.made = made;
                            if !crate::descriptor::room::short() {
                                once!("draw: dropped, a bundle of promoted table UAVs could not be made");
                            }
                            return false;
                        };
                        // SAFETY: an open list; `uav_bundle.count` consecutive slots of the
                        // bound view heap, each a shape-verified live (or null) UAV.
                        unsafe { self.sent.set(list, compute, uav_bundle.param, Arg::Table, host.gpu_handle(first).ptr) };
                    }
                }
            }
            // The promoted sampler tables: the bound host sampler heap from
            // the title's table on (its slots are the title's own).
            for &(table_slot, first, count, param) in &stage.promoted_samplers {
                let Some(handle) = self.promoted_sampler_table_gpu(compute, table_slot, first, count) else {
                    self.scratch.made = made;
                    once!("draw: dropped, a stage binds a promoted sampler table without a bound sampler heap");
                    return false;
                };
                // SAFETY: an open list; `count` slots inside the bound sampler heap.
                unsafe { self.sent.set(list, compute, param, Arg::Table, handle) };
            }
            if let Some((param, dwords)) = stage.user_data {
                let dwords = dwords as usize;
                let mut stack_values = [0u32; 64];
                let mut heap_values = if dwords > stack_values.len() {
                    let mut v = std::mem::take(&mut self.scratch.values);
                    v.clear();
                    v.resize(dwords, 0);
                    Some(v)
                } else {
                    None
                };
                let values: &mut [u32] = match heap_values.as_mut() {
                    Some(v) => v.as_mut_slice(),
                    None => &mut stack_values[..dwords],
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Other(larp_shader::emit::USER_PROMOTED_SRV_SHIFTS) {
                        values[u.index as usize] = promoted_srv_shifts;
                        continue;
                    }
                    if u.root == RootType::Other(larp_shader::emit::USER_VIEW_BIAS) {
                        if fast_bind {
                            self.bind_cache[ci].refresh_on_rebind = true;
                        }
                        let roots = if compute { &self.compute } else { &self.graphics };
                        let Ok(bias) = view_bias(roots, &self.upload_blocks, u.slot, |a| {
                            Ok(self.memo.find_ref(a, 1, Asker::ViewBias)?.map(|s| (s.offset(a) & 15) as u32))
                        }) else {
                            if let Some(v) = heap_values {
                                self.scratch.values = v;
                            }
                            self.scratch.made = made;
                            return false;
                        };
                        values[u.index as usize] = bias;
                        continue;
                    }
                    if let RootType::Other(kind) = u.root {
                        if fast_bind && kind.wrapping_sub(larp_shader::emit::USER_VIEW_ADDRESS) <= 1 {
                            self.bind_cache[ci].refresh_on_rebind = true;
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    if fast_bind && u.root == RootType::Constants {
                        let cached = &mut self.bind_cache[ci].stages[stage_i];
                        cached.patches.push((u.index, u.slot, u.dword));
                        cached.slots |= BindConstants::bit(u32::from(u.slot));
                    }
                    let listed = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match listed {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                if raw_shadow.leaf && !values.is_empty() {
                    // From NEAT: `ud[0].x` is unused by all three raw sun traces
                    // (`ffd9788b`, `693d1d78`, `7ec122fc`); it carries the leaf mode (1 = vertex-UV
                    // alpha test on near shadow foliage, 0 = class-3 triangles solid as before).
                    values[0] = u32::from(crate::raw_shadows::sun_leaf_shadows());
                }
                if fast_bind && !self.bind_cache[ci].stages[stage_i].patches.is_empty() {
                    let cached = &mut self.bind_cache[ci].stages[stage_i];
                    cached.param = param;
                    cached.values.clear();
                    cached.values.extend_from_slice(values);
                    if !crate::perf_flags::bind_plan() {
                        cached.slots = u64::MAX;
                    }
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, values) };
                if let Some(v) = heap_values {
                    self.scratch.values = v;
                }
            }
            self.scratch.made = made;
            // The instance arrays of the top levels bound to the structure views (`crate::rt`).
            let mut arrays = [None; larp_shader::emit::sites::RTAS_VIEWS as usize];
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == larp_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                        continue;
                    }
                    if srv && larp_shader::emit::sites::is_rtas_slot(slot) {
                        // Ours: the host top level of the structure view the shader's
                        // query traces (`crate::rt`).
                        let k = u32::from(slot - larp_shader::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                            return false;
                        };
                        // (its instance array, from the same look-up, for `u<SLOT_INSTANCES + k>`)
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the structure lives while the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_TABLES {
                        // Ours: the stage's table lists, a one-view table of
                        // the scratch chunk that holds them.
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the slot is in the bound
                            // view heap and the list holds the chunk.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader picks buffers from one that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == larp_shader::emit::SLOT_SHIFTS {
                        // Ours, not the title's: the bytes each raw buffer
                        // view of the bound view heap begins before the
                        // title's view, which the shader adds to its offsets.
                        match self.view_shifts(list) {
                            // SAFETY: an open list; the list holds the table.
                            Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                            None => once!("view heap: a shader reads buffers through one that is not set"),
                        }
                        continue;
                    }
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        // A root view left unset is undefined: zeros.
                        if srv && !root_srv_at(&mut self.sent, list, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    if srv {
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::clear();
                        // The shader adds the bytes a raw view begins early by.
                        let Ok(gpu) = self.root_srv(list, address, size, plan.biased(slot)) else {
                            return false;
                        };
                        if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                            return false;
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                        continue;
                    }
                    // A constant buffer view inside a block the list handed
                    // out: the block's bytes (on 256 bytes of it only).
                    let block = (!self.upload_blocks.is_empty())
                        .then(|| self.upload_view(list, address))
                        .flatten()
                        .map(|(_, gpu)| gpu)
                        .filter(|gpu| gpu % 256 == 0);
                    let gpu = match block {
                        Some(gpu) => gpu,
                        None => match root_view(list, &mut self.memo, address, size) {
                            Ok(Some(gpu)) => gpu,
                            Ok(None) => continue,
                            Err(_) => return false,
                        },
                    };
                    // SAFETY: an open list; the address is in live memory.
                    unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                }
            }
            if !stage.promoted_cbvs.is_empty() {
                if let Some((set_idx, way_idx)) = cached_promoted_slot {
                    let entry = self.promoted_stage_cache.entry(set_idx, way_idx);
                    let start = usize::from(entry.srv_table_len);
                    let end = usize::from(entry.total_len);
                    let args = &entry.args;
                    for arg in &args[start..end] {
                        // SAFETY: cached 256-byte aligned CBV VA validated against current epochs.
                        unsafe { self.sent.set(list, compute, arg.param, arg.kind, arg.value) };
                    }
                } else {
                    for &(table_slot, entry, param) in &stage.promoted_cbvs {
                        let mut steady = true;
                        let Ok(gpu) = self.promoted_cbv_gpu_tracked(
                            list, compute, table_slot, entry, &t.host.constant_reads, &mut steady,
                        ) else {
                            return false;
                        };
                        if let Some(pending) = &mut pending_cache {
                            pending.push(PromotedStageArg { value: gpu, param, kind: Arg::Cbv }, steady);
                        }
                        // SAFETY: an open list; the GPU VA is 256-byte aligned in live memory.
                        unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
                    }
                }
            }
            if let Some(pending) = &pending_cache && !pending.all_steady {
                fast_bind = false;
            } else if let Some(pending) = &pending_cache {
                // Resolving arguments can refresh buffers, write textures or
                // publish new descriptors. Recheck the list and stage before
                // certifying these addresses for either cache.
                let (list_id, refresh_epoch) = list.refresh_key();
                let now = PromotedStageEpoch {
                    list_id,
                    refresh_epoch,
                    indirect_epoch: list.indirect_epoch(),
                    stage_seq: crate::descriptor::stage::seq(),
                    stage_moved: crate::descriptor::stage::moved(),
                    published: crate::descriptor::stage::published(),
                    texture_writes: list.texture_writes(),
                    objects_emptied: self.seen.objects_emptied,
                    live_serial: list_ctx.map_or(0, |_| self.live.serial()),
                    heap_key: list_ctx.map_or(self.heaps[0], |c| c.2),
                };
                let steady = self.promoted_stage_cache.finish(
                    pending, promoted_srv_shifts, stage_ptr, pso_raw, compute, now,
                );
                fast_bind &= steady;
                if fast_bind {
                    self.bind_cache[ci].remember(&pending.tables[..usize::from(pending.table_count)]);
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    // Ours: the positions' pool, or the instance array of the top level bound
                    // to structure view k (`crate::rt`; a replacement that declares positions).
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool lives as long as the process, the array
                    // while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::sites::SLOT_RT_COUNTS {
                    // Ours: comparison mode's counters (`crate::rt`).
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == larp_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
        }
        // RenoDX (`LARP_RENODX=1`): the layer's constants (`b13 space50`) as they are now,
        // for a pipeline a stage of which declares them (`HostPipeline::layer_constants`;
        // always `None` otherwise). A bind cache hit keeps this bind's upload and argument.
        if let Some(param) = p.layer_constants
            && !self.layer_constants(list, compute, param)
        {
            return false;
        }
        if p.static_data_params != 0 {
            self.sent.sync_epochs(compute, epochs(), || p.static_data_params);
            self.sent.finish(list, compute);
        }
        if fast_bind && snapshot == Some(key(self)) {
            self.bind_cache[ci].key = snapshot;
            self.bind_cache[ci].dirty_slots = 0;
        }
        // Every stage binds snapshots from before this draw's writes. Only
        // advance after the last CBV/SRV lookup, so none survive into the
        // next draw. Dispatch advances its epoch when recorded.
        if writes_buffers && !compute {
            list.bump_indirect_epoch();
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(&p.name);
        }
        true
    }

    /// Uploads the layer's constants (`crate::tonemap::constants`, 32 dwords) to the list's
    /// scratch memory and sets them as root CBV `param`. False (the draw dropped) without
    /// scratch space.
    pub(super) fn layer_constants(&mut self, list: &HostList, compute: bool, param: u32) -> bool {
        let values = crate::tonemap::constants();
        let bytes = std::mem::size_of_val(&values);
        let gpu = LayerUpload::resolve(&mut self.scratch.layer, list.id(), &values, || {
            let (gpu, mapped) = list.scratch(bytes as u64)?;
            // SAFETY: a fresh allocation with room for the entire block.
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), mapped, bytes) };
            Some(gpu)
        });
        let Some(gpu) = gpu else {
            once!("draw: dropped, no scratch space for the layer's constants (b13 space50)");
            return false;
        };
        // SAFETY: the open list owns the 256-byte aligned scratch upload
        // until reset, and has the root signature of `param` set.
        unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    pub(super) fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> bool {
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            s.refresh(list, a, len, Ask::sizeless(Who::RootUav));
            if writes {
                s.gpu_writes(list, a, len);
            }
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return false;
        };
        let heap_key = std::ptr::from_ref(heap) as usize;
        let Some((index, shadow)) = root_uav_slot(
            &mut self.root_uav_slots,
            heap_key,
            address,
            |a| Ok(self.memo.find_ref(a, 1, Asker::RootSrv)?.cloned()),
            |view| {
                let index = host.dynamic(1)?;
                #[cfg(feature = "diagnostics")]
                crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
                self.dynamic.push((heap_key, index, 1));
                if let Some((a, s)) = view {
                    let offset = s.offset(a);
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`larp_shader::emit::USER_VIEW_BIAS`).
                    let bias = offset & 15;
                    let len = s.left(a);
                    host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                } else {
                    host.null_raw_uav_at(index);
                }
                Some(index)
            },
        ) else {
            return false;
        };
        if let Some((a, s)) = address.zip(shadow.as_ref()) {
            ready(a, s);
        }
        let handle = host.gpu_handle(*index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        true
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`larp_shader::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    pub(super) fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> Lookup<u64> {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return Ok(None);
        }
        let (gpu, offset) = if !self.upload_blocks.is_empty()
            && let Some(block) = self.promo_upload_at(address, crate::perf_flags::promo_fast_use_at())
        {
            // A known upload block without scratch space must stay null.
            // Only an address outside the blocks can fall through to memo.
            let Some((offset, gpu, _)) = block.view_left(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return Ok(None);
            };
            (gpu, offset)
        } else {
            let Some(s) = self.memo.find_ref(address, 1, Asker::RootSrv)? else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return Ok(None);
            };
            refresh_root_srv(list, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        Ok(match (biased, offset & 15) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        })
    }

    /// For a shader that reads buffers through descriptors from tables or
    /// the view heap: the GPU address of the bound view heap's table of raw
    /// view shifts by host slot (`larp_shader::emit::SLOT_SHIFTS`), held
    /// by `list`.
    pub(super) fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let id = list.id();
        if let Some(gpu) = self.heap_tables[1].fast(id, self.heaps) {
            return Some(gpu);
        }
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.shifts_gpu()?;
        if self.heap_tables[1].asked(id, gpu) {
            self.heap_tables[1] = HeapTable::new(id, self.heaps, gpu);
            return Some(gpu);
        }
        self.heap_tables[1] = HeapTable::new(id, self.heaps, gpu);
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    pub(super) fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let _zone = larp_tracy::zone_fine!("draw: heap buffer views pass");
        let id = list.id();
        if let Some(gpu) = self.heap_tables[0].fast(id, self.heaps) {
            return Some(gpu);
        }
        let (heap_handle, heap) = self.view_heap()?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        if self.heap_tables[0].asked(id, gpu) {
            self.heap_tables[0] = HeapTable::new(id, self.heaps, gpu);
            return Some(gpu);
        }
        self.heap_tables[0] = HeapTable::new(id, self.heaps, gpu);
        // The sweep is once per list, but every bound table must live until
        // execution, including a second heap bound after the first sweep.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = crate::heapahead::ASKED;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        if let Some(pass) = crate::heapahead::request(heap_handle, list) {
            self.ahead.push(pass);
            // `LARP_HEAP_AHEAD=hybrid`: the pass recorded at Present runs
            // first on the GPU; what the title named since (the frame's
            // skinning and bone views among it) is made ready here, before
            // this list's first draw reads it.
            if crate::heapahead::catches_up() {
                Self::heap_buffers_pass(list, heap, host, HeapPassScope::Delta);
            }
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        // Publish the frame stamp only after all descriptor updates and refresh
        // requests are recorded so concurrent list recorders on the same frame
        // never skip the pass before refreshes are queued (larp #5504).
        // A list that finds another list's pass running owes it instead of
        // waiting here: it keeps recording and settles before it closes
        // ([`State::settle_before_close`], `LARP_HEAP_PASS_DEFER_WAIT`).
        let stamp = crate::frame::current().saturating_add(1);
        match HEAP_PASS.turn(stamp, !defer_wait()) {
            PassTurn::Done => {}
            PassTurn::Owed => {
                self.heap_pass_owed = self.heap_pass_owed.max(stamp);
                // The view heap itself, not `heaps[0]` (which may be the
                // sampler heap): a settle runs the pass over this heap.
                self.heap_pass_heap = heap_handle;
                HEAP_PASS_OWED.fetch_add(1, Ordering::Relaxed);
            }
            PassTurn::Run(pass) => Self::run_heap_pass(list, heap, host, pass),
        }
        Some(gpu)
    }
}
