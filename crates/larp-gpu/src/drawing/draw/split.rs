//! Indirect draws and dispatches split where a list has to wait inside them.

use super::*;

impl State {
    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::peek_host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }
}

/// Whether vertices `first..first + count` at `stride` bytes each lie in a
/// buffer of `size` bytes. The sum is taken in u64: in u32 it wraps (#4760).
pub(super) fn vertices_fit(first: u32, count: u32, stride: u64, size: u64) -> bool {
    (u64::from(first) + u64::from(count)).checked_mul(stride).is_some_and(|end| end <= size)
}

/// Whether the list of the fill before can be built on for a table of `count`
/// slots and `entries` entries (#4761).
pub(super) fn before_sized_for(count: u32, entries: usize, records: usize, words: usize, at: usize) -> bool {
    records == entries && words == count.max(1) as usize && at == words
}

/// `PS_DistantWindowEmissivesDeferred`: its indirect draws read arguments and
/// instances the distant window culling dispatch wrote (#3340 / #4360).
pub(crate) const WINDOW_MASK_PIXEL: &str = "a09dcf112c9345a7";

#[inline]
pub(super) fn needs_window_mask_wait<'a>(
    mut stages: impl Iterator<Item = (&'a str, &'a str)>,
    enabled: impl FnOnce() -> bool,
) -> bool {
    stages.any(|(stage, hash)| stage == "pixel" && hash == WINDOW_MASK_PIXEL) && enabled()
}

pub(super) fn window_fence_setting(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `LARP_WINDOW_FENCE=0` leaves the distant windows to the title's barriers.
#[cold]
pub(super) fn window_fence_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = window_fence_setting(std::env::var("LARP_WINDOW_FENCE").ok().as_deref());
        tracing::info!(on, "distant windows: barrier before their indirect draws (LARP_WINDOW_FENCE)");
        on
    })
}

/// Returns whether `Wait::WindowMask` must be recorded for `list_id` and, when
/// so, marks `synced` for that host list until the next compute dispatch or cut.
#[inline]
pub(super) fn take_window_mask_wait<'a>(
    synced: &mut Option<u64>,
    list_id: u64,
    stages: impl Iterator<Item = (&'a str, &'a str)>,
    enabled: impl FnOnce() -> bool,
) -> bool {
    if *synced != Some(list_id) && needs_window_mask_wait(stages, enabled) {
        *synced = Some(list_id);
        true
    } else {
        false
    }
}

/// Emits the `Wait::WindowMask` global barrier.
pub(super) fn record_window_mask_wait(list: &HostList) {
    crate::barriers::wait(list, crate::barriers::Wait::WindowMask);
}

impl State {
    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    pub(super) fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let (start, end) = p.input_ranges[slot as usize];
            if start == end {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || !vertices_fit(first, count, stride, u64::from(v.size))
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, (rects * 3 * stride) as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, (rects * 3 * stride) as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from, rects * 3 * stride, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            let inputs = p.inputs.clone();
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                let elements = inputs[usize::from(start)..usize::from(end)].iter().map(|e| (e.offset, e.format));
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let mut src = vec![0u8; n * 3 * stride];
                    if crate::safecopy::copy_known(from as *const u8, src.as_mut_ptr(), src.len()) {
                        crate::primitive::expand_rects(&src, dst, stride, elements);
                    } else {
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let draw = resolve_indexed(self.topology, || {
            Self::direct_pipeline(self.pipeline as This, false).map(|p| (p, p.rects))
        });
        let prepared = match draw {
            IndexedDraw::Unavailable => None,
            IndexedDraw::Unsupported => {
                #[cfg(feature = "diagnostics")]
                my_counter_shard().failed(PrepPath::Direct, PrepFailure::Setup);
                once!("rectangles: indexed ones not drawn");
                None
            }
            // The initial peek may have missed a lazy pipeline which was
            // just made by direct_pipeline. Do not draw the whole rectangle
            // if the mask suppresses it and the quad variant is still cold.
            IndexedDraw::Ready { pipeline, .. }
                if self.quad_mask.is_some() && self.masked_out_with(pipeline) => return,
            IndexedDraw::Ready { pipeline, expand_rects } => self
                .prepare_with(
                    list,
                    pipeline,
                    !expand_rects,
                    #[cfg(feature = "diagnostics")]
                    PrepPath::Direct,
                )
                .then_some((pipeline, expand_rects)),
        };
        if let Some((p, expand_rects)) = prepared {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("indexed"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            list.note_gpu_work();
            if crate::hudless::wanted() && self.targets.len() == 1 && self.depth == 0 {
                // Only a non-indexed triangle is the interface composite.
                crate::hudless::before_target_draw(list, self.targets[0] as This, p, false);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                if expand_rects {
                    list.list.DrawInstanced(
                        crate::indirect::expand_rect_vertices(indices),
                        instances,
                        crate::indirect::expand_rect_vertices(first),
                        first_instance,
                    )
                } else {
                    list.list
                        .DrawIndexedInstanced(indices, instances, first, base, first_instance)
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
        }
        let ran = prepared.is_some();
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            trace_dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

// Adaptive indirect splits (`LARP_INDIRECT_ADAPTIVE_SPLIT=1`): the bound
// tile list's capacity against the live render grid. Ported from VODKA
// v0.8.0 #4224 (`draw.rs` `split_extent` / `split_texture` /
// `split_buffer` / `State::split_groups`, GPL-3.0-or-later).

/// Only a full-size single-slice texture identifies the screen grid.
pub(super) fn split_extent(desc: &D3D12_RESOURCE_DESC) -> Option<(u32, u32)> {
    let limit = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    let width = u32::try_from(desc.Width).ok()?;
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.MipLevels != 0
        && (1..=limit).contains(&width)
        && (1..=limit).contains(&desc.Height))
    .then_some((width, desc.Height))
}

/// The extent of the 2D texture a whole-resource view reads.
pub(super) fn split_texture(view: View, kind: ResourceType) -> Option<(u32, u32)> {
    let view = crate::descriptor::host::placed_texture(&view).unwrap_or(view);
    let resource = match (kind, view) {
        (ResourceType::Srv, View::Shader(r, None)) | (ResourceType::Uav, View::Unordered(r, 0, None)) => r,
        (ResourceType::Srv, View::Shader(r, Some(d)))
            if d[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 && d[4] == 0 && d[5] != 0 && d[6] == 0 && d[7] == 0 =>
        {
            r
        }
        (ResourceType::Uav, View::Unordered(r, 0, Some(d)))
            if d[1] == D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 && d[2] == 0 && d[3] == 0 =>
        {
            r
        }
        _ => return None,
    };
    let copy = crate::resource::host_copy_made(resource as This)?;
    // SAFETY: the shared copy retains the texture.
    split_extent(&unsafe { copy.texture.GetDesc() })
}

/// The bytes of a typed gather list or a raw/structured decal UAV: a
/// complete view from element zero, with no counter.
pub(super) fn split_buffer(view: &View, kind: ResourceType, stride: u32) -> Option<u64> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_UINT};
    let words: &[u32] = match (kind, view) {
        (ResourceType::Srv, View::Shader(_, Some(d))) | (ResourceType::Uav, View::Unordered(_, 0, Some(d))) => d,
        (ResourceType::Srv, View::Placed(false, r, d)) | (ResourceType::Uav, View::Placed(true, r, d))
            if r[0] == D3D12_RESOURCE_DIMENSION_BUFFER.0 as u32 =>
        {
            d
        }
        _ => return None,
    };
    let valid = match kind {
        ResourceType::Srv => {
            words[1] == D3D12_SRV_DIMENSION_BUFFER.0 as u32
                && words[0] == DXGI_FORMAT_R32_UINT.0 as u32
                && words[4..6] == [0, 0]
                && words[7..9] == [0, 0]
        }
        ResourceType::Uav => {
            words[1] == D3D12_UAV_DIMENSION_BUFFER.0 as u32
                && words[2..4] == [0, 0]
                && words[6..8] == [0, 0]
                && ((words[0] == 0 && words[5] == stride && words[8] == 0)
                    || (words[0] == DXGI_FORMAT_R32_TYPELESS.0 as u32
                        && words[5] == 0
                        && words[8] == D3D12_BUFFER_UAV_FLAG_RAW.0 as u32))
        }
        _ => false,
    };
    if !valid {
        return None;
    }
    let (at, bytes) = crate::descriptor::host::buffer_range(view)?;
    let (base, size) = crate::descriptor::host::buffer_extent(view)?;
    (base != 0 && at == base && bytes != 0 && bytes <= size && base.checked_add(size).is_some()).then_some(bytes)
}

impl State {
    /// The groups the bound tile list of `layout` can name at most
    /// ([`crate::indirect::active_parts`]); none unless every view is
    /// the exact shape the layout expects.
    pub(super) fn split_groups(&self, p: &HostPipeline, layout: crate::indirect::TileList) -> Option<u64> {
        use crate::indirect::TileList;
        use ResourceType::{Srv, Uav};
        let stage = p.stages.first()?.translated();
        // Table offsets in dwords. Never read a partial heap slot or an
        // entry absent from the current program.
        let view = |slot: u8, offset: u32, kind| {
            if !stage.used.iter().any(|u| {
                u.root == RootType::Table && u.slot == slot && u.kind == kind && u.table_offset_dwords == offset
            }) {
                return None;
            }
            let &Root::Table(table) = self.roots_ref(true).get(usize::from(slot))? else {
                return None;
            };
            let heap = self.heap_of(table)?;
            let handle = table.checked_add(u64::from(offset) * 4)?;
            if heap.samplers() || heap.handle(heap.index(handle)?)? != handle {
                return None;
            }
            crate::descriptor::view(handle)
        };
        match layout {
            TileList::Gather => {
                // Full-rate metadata and flags, never the half-size UAV.
                let output = split_texture(view(1, 88, Uav)?, Uav)?;
                if split_texture(view(1, 64, Srv)?, Srv)? != output {
                    return None;
                }
                let mask = split_texture(view(0, 448, Srv)?, Srv)?;
                let list = split_buffer(&view(1, 8, Srv)?, Srv, 4)?;
                crate::indirect::gather_groups(output, mask, list)
            }
            TileList::DecalReduce | TileList::DecalResolve => {
                // Reduce writes the list and masks only. Resolve also
                // writes the G-buffer at the visibility texel coordinates.
                let resolve = layout == TileList::DecalResolve;
                let offset = if resolve { 24 } else { 8 };
                let visibility = split_texture(view(1, offset, Srv)?, Srv)?;
                if resolve && split_texture(view(1, 48, Uav)?, Uav)? != visibility {
                    return None;
                }
                let masks = split_buffer(&view(1, offset + 8, Uav)?, Uav, 16)?;
                let list = split_buffer(&view(1, offset + 16, Uav)?, Uav, 4)?;
                crate::indirect::decal_groups(visibility, list, masks)
            }
        }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart in the validated title range, and an
    /// optional count. The GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        records: crate::indirect::Records,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_skipped(self.pipeline as This) {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out() {
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let setup_failed = |what: &str| {
            #[cfg(feature = "diagnostics")]
            my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Setup);
            why(what);
        };
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            {
                my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Pipeline);
                crate::pipeline::note_drop(self.pipeline as This);
            }
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed either by a zero-GS vertex replacement
        // (`RectMode::ExpandTriangles`, where `indirect::expand_rect_draw`
        // scales `3 -> 6` vertices per rectangle) or by the pipeline's
        // geometry stage (`RectMode::GeometryShader`).
        let rect_mode = p.rects;
        let expand_rects = self.topology == RECTANGLES
            && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles
            && matches!(kind, DRAW | INDEXED);
        let made_rects = rect_mode == crate::pipeline::host::RectMode::None
            && kind == DRAW
            && self.topology == RECTANGLES
            && p.inputs.is_empty();
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES
                    || made_rects
                    || rect_mode != crate::pipeline::host::RectMode::None)
                    && !p.compute
                    && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            setup_failed(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        // Raw shadows skip redundant compute indirect dispatches before argument
        // clamping and binding (`crate::raw_shadows`).
        if kind == DISPATCH && crate::raw_shadows::armed() && self.raw_chains.skip_pipeline(p) {
            return true;
        }
        let (arguments, len, count) = (records.address, records.bytes, records.counter);
        let Some(args) = self.memo.find(arguments, len, Asker::Indirect) else {
            setup_failed("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match self.memo.find(at, 4, Asker::Indirect) {
                Some(s) => Some((s, at)),
                None => {
                    setup_failed("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        // Keep the refresh, bounds checks, capture and dispatch on the same record.
        let water = if kind == DISPATCH && max == 1 && count.is_none() {
            self.water_arguments(p, &records, args.span())
        } else {
            None
        };
        let arguments = water.as_ref().map_or(arguments, |r| r.address);
        let offset = args.offset(arguments);
        let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
        if !crate::indirect::aligned_offsets(offset, count_arg.map(|(_, at)| at)) {
            setup_failed("unaligned host argument or count offset");
            return false;
        }
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            p.group_base
        } else {
            None
        };
        let hash = based.and(p.stages.first()).map(|stage| stage.shader.hash.as_str());
        let mut exempt = hash.and_then(crate::indirect::bounded)
            .filter(|_| !water.as_ref().is_some_and(|r| r.needs_split));
        // `LARP_INDIRECT_ADAPTIVE_SPLIT=1`: only the parts the bound tile
        // list's capacity can reach. Ported from VODKA v0.8.0 #4224
        // (`draw.rs`, GPL-3.0-or-later).
        let active_parts = match hash {
            Some(hash) if exempt.is_none() && water.is_none() => {
                let listed = crate::indirect::active_parts(
                    crate::indirect::adaptive_split_enabled(),
                    hash,
                    p.stages[0].translated().threads,
                    |layout| self.split_groups(p, layout),
                );
                crate::indirect::fitting_parts(hash, crate::dlss::raw_render()).map_or(listed, |fit| fit.min(listed))
            }
            _ => crate::indirect::SPLIT,
        };
        if active_parts == 1 && !p.paired_groups {
            // One part holds every group the list can name: the direct path,
            // with `record_check` in diagnostics builds. Pairs need the clamp
            // to halve their count.
            exempt = Some(crate::indirect::Bound::Screen);
        }
        // Acquire the split signature before recording the clamp. A cache
        // hit needs neither a thread-local lookup nor another COM reference.
        let parts = based.filter(|_| {
            exempt.is_none() && self.ensure_signature(DISPATCH, crate::indirect::PART_BYTES as u32)
        });
        let paired = parts.is_some() && p.paired_groups;
        // Ahead of the refresh, any rectangle expansion and the fetch. It
        // advances `indirect_epoch`, so nothing cached from before it is reused.
        // Consecutive distant-window draws on the same host list with no
        // intervening compute dispatch share one `Wait::WindowMask` drain.
        if p.is(Is::WindowMask) && take_window_mask_wait(
            &mut self.window_mask_synced,
            list.id(),
            p.stages.iter().map(|s| (s.shader.stage, s.shader.hash.as_str())),
            window_fence_enabled,
        ) {
            record_window_mask_wait(list);
        }
        let (clamped, at, exec_kind, exec_stride) = {
            args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
            if let Some((s, at)) = &counter {
                s.refresh(list, *at, 4, Ask::sized(Who::Indirect, 4));
            }
            let mut ran_compute = false;
            // `LARP_CLAMP_REUSE`: the parts that the last clamp of this list
            // made, where it was of the same record.
            let reuses = parts.is_some() && water.is_none() && crate::indirect::reuses_split(hash.unwrap_or_default());
            let source = SplitSource { refresh: list.refresh_key(), shadow: args.id(), arguments };
            let resolved = if expand_rects {
                let range = RectRange {
                    refresh: list.refresh_key(),
                    epoch: list.indirect_epoch(),
                    shadow: args.id(),
                    kind,
                    stride,
                    max,
                    arguments,
                    count: counter.as_ref().map(|(s, at)| (s.id(), *at)),
                };
                if let Some(c) = &self.rect_indirect_cache
                    && let Some(first) = c.range.first_record(range)
                {
                    // The original buffer barrier already ordered this
                    // range. Indexed records were packed to 16 bytes.
                    let at = c.offset + first * u64::from(c.dst_stride);
                    Some((Some(c.buffer.clone()), at, DRAW, c.dst_stride))
                } else {
                    match crate::indirect::expand_rect_draw(
                        list,
                        self,
                        (&args.buffer, offset),
                        count_arg,
                        kind,
                        stride,
                        max,
                    ) {
                        Some((buf, off, dst_stride)) => {
                            self.rect_indirect_cache = Some(RectIndirectCache {
                                range,
                                buffer: buf.clone(),
                                offset: off,
                                dst_stride,
                            });
                            Some((Some(buf), off, DRAW, dst_stride))
                        }
                        None => None,
                    }
                }
            } else if reuses
                && let Some(c) = self.split_clamp.as_ref().filter(|c| c.source.serves(&source, list.split_record()))
            {
                crate::indirect::SPLITS_REUSED.fetch_add(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("the parts of {arguments:#x} from the last clamp again (ours, no clamp)"));
                Some((Some(c.buffer.clone()), c.offset, kind, stride))
            } else if parts.is_some() {
                ran_compute = true;
                crate::indirect::bound_split(list, (&args.buffer, offset), hash.unwrap_or_default(), paired)
                    .map(|(b, o)| (Some(b), o, kind, stride))
            } else if kind == DISPATCH
                && max != 0
                && p.stages.first().is_some_and(|s| {
                    crate::indirect::capped(&s.shader.hash)
                        || crate::indirect::guard_enabled() && crate::indirect::guarded(&s.shader.hash)
                })
            {
                // Bound RT lighting and capped records before ExecuteIndirect. Rebind
                // the original compute root and pipeline after the clamp pass.
                ran_compute = true;
                crate::indirect::bound_guarded(list, (&args.buffer, offset), stride, max, count_arg)
                    .map(|(b, o)| {
                        if crate::indirect::guard_enabled() {
                            static LOGGED: std::sync::Once = std::sync::Once::new();
                            LOGGED.call_once(|| tracing::info!("RT lighting dispatch guard recorded (LARP_GUARD_RT_DISPATCH=1)"));
                        }
                        (Some(b), o, kind, stride)
                    })
            } else {
                Some((None, offset, kind, stride))
            };
            let Some((clamped, at, exec_kind, exec_stride)) = resolved else {
                setup_failed("not bounded (no clamp, or arguments not 4-byte aligned)");
                return false;
            };
            if reuses
                && ran_compute
                && let Some(buffer) = &clamped
            {
                self.split_clamp = Some(SplitClamp { source, buffer: buffer.clone(), offset: at });
                list.set_split_record(arguments);
            }
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                let bounded_ref = clamped.as_ref().unwrap_or(&args.buffer);
                crate::indirect::record_check(list, (bounded_ref, at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // Rectangle expansion tracks its actual bindings in Sent.
            // The split, guard and diagnostic check bypass that shadow.
            if ran_compute || checked {
                self.window_mask_synced = None;
                self.host_compute_lost();
            }
            (clamped, at, exec_kind, exec_stride)
        };
        let bounded = clamped.as_ref().unwrap_or(&args.buffer);
        if !matches!(exec_kind, DRAW | INDEXED | DISPATCH | MESH) {
            setup_failed("no host signature");
            return false;
        }
        if parts.is_none() && !self.ensure_signature(exec_kind, exec_stride) {
            setup_failed("no host signature");
            return false;
        }
        let ran = match exec_kind {
            DRAW | INDEXED | MESH => self.prepare_with(
                list,
                p,
                exec_kind == INDEXED,
                #[cfg(feature = "diagnostics")]
                PrepPath::Indirect,
            ),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            // Graphics failures were already counted inside prepare_with.
            #[cfg(feature = "diagnostics")]
            if exec_kind == DISPATCH {
                my_counter_shard().failed(PrepPath::Indirect, PrepFailure::Bind);
            }
            why("prepare failed");
            return false;
        }
        if exec_kind == DISPATCH {
            self.observe_rr_dispatch(list, p);
            self.note_hair_tables(p);
        }
        // Any dispatch or storing draw could modify indirect buffers read later.
        if kind == MESH {
            note_mesh_draw(list, &p.stages);
            self.rect_indirect_cache = None;
        } else if kind == DISPATCH || p.is(Is::Stores) {
            if kind == DISPATCH {
                list.bump_dispatch_epoch();
            } else {
                list.bump_indirect_epoch();
            }
            self.rect_indirect_cache = None;
        }
        if kind == DISPATCH {
            self.window_mask_synced = None;
            // As a direct dispatch: one that stores no image keeps the
            // list's depth/twin proofs (`LARP_STORE_PROVENANCE`).
            if list.note_dispatch(|| dispatch_preserves_twin(p), || twin_reach(p, None)) {
                crate::cardzones::mark(list, p.pso.as_raw() as u64, || crate::cardzones::pipeline(p));
            }
        } else {
            list.note_gpu_work();
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if clamped.is_some() {
                    Err("rewritten into the scratch buffer: not read".to_owned())
                } else {
                    Ok((bounded.clone(), at, format!("copy {} {}", args.id(), args.placement()), len))
                },
            }),
        );
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached on `self.last_sig`.
        let signature = &self.last_sig.2.as_ref().unwrap().0;
        if kind == DISPATCH && exposure_uav_barrier_for(p) {
            crate::barriers::compute_uav(list);
        }
        let gather = if kind == DISPATCH { far_gather_barriers_for(p) } else { crate::bvh::GatherBarriers::default() };
        if gather.before {
            crate::barriers::sync_wait(list);
        }
        // Beer RR: a raw program's counted dispatch runs behind a gate of its own count.
        let raw_gate = if kind == DISPATCH && crate::rrraw::armed() {
            counter.as_ref().zip(p.raw_program()).and_then(|((counter, address), program)| {
                crate::rrraw::state::role_of(program)?;
                Some(if crate::rrraw::indirect::supported(program) {
                    crate::rrraw::indirect::prepare(list, &counter.buffer, counter.offset(*address))
                } else {
                    Err("the raw indirect program requires a known dispatch count")
                })
            })
        } else {
            None
        };
        let (count_resource, count_offset) = match raw_gate.as_ref() {
            Some(Ok(gate)) => (Some(gate.buffer()), 0),
            _ => (counter.as_ref().map(|(s, _)| &s.buffer), counter.as_ref().map_or(0, |(s, at)| s.offset(*at))),
        };
        if let Some((param, dword)) = parts {
            let (active_parts, pairs) = crate::indirect::parts_to_run(active_parts, paired);
            unsafe {
                for part in 0..active_parts {
                    let base = part * crate::indirect::PART | pairs;
                    if base != 0 || !self.sent.group_base_zero(param, dword) {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                    }
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.list.ExecuteIndirect(signature, 1, bounded, at, None, 0);
                }
                let last = (active_parts - 1) * crate::indirect::PART | pairs;
                self.sent.end_split(param, dword, last, || list.list.SetComputeRoot32BitConstant(param, 0, dword));
            }
            self.bind_cache[1].key = None;
        } else {
            unsafe {
                list.list.ExecuteIndirect(signature, max, bounded, at, count_resource, count_offset)
            }
        }
        if gather.after {
            crate::barriers::sync_wait(list);
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            inc_dispatched();
            if crate::rrraw::armed() {
                match raw_gate {
                    Some(Ok(gate)) => gate.run(list, || self.raw_dispatched(list, p)),
                    Some(Err(why)) => {
                        if let (_, Some(frame)) = self.take_raw_binding() {
                            crate::rrraw::state::boot_refused(frame, why);
                        }
                    }
                    None if counter.is_none() => self.raw_dispatched(list, p),
                    None => {}
                }
            }
            if p.is(Is::WaterPass) && crate::rr::water::wanted(list) {
                self.keep_water(list, (bounded, at));
            }
        } else {
            inc_drawn();
        }
        true
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
/// D3D12's 65,535 thread groups a dimension for a direct `Dispatch`. With
/// `has_group_base` the caller splits `x` itself (`group_base`), so only
/// `y` and `z` are clamped; otherwise all three. Adapted from
/// larp-more-better v0.6.1 (`draw.rs`, #100, GPL-3.0-or-later).
pub(super) fn clamp_direct_dispatch(groups: [u32; 3], has_group_base: bool) -> ([u32; 3], bool) {
    let most = crate::indirect::PART;
    let x = if has_group_base { groups[0] } else { groups[0].min(most) };
    let out = [x, groups[1].min(most), groups[2].min(most)];
    (out, out != groups)
}

/// The host groups that run `groups` console groups, `merged` of them each
/// (`HostPipeline::merged_groups`); the last one along a dimension may have
/// fewer to run, and its threads past them leave at the program's bounds test.
pub(super) fn merged_dispatch(groups: [u32; 3], merged: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|d| groups[d].div_ceil(merged[d]))
}

/// Says a clamped dispatch once per pipeline and size (up to
/// [`CLAMP_SIGNATURES`] of them).
pub(super) fn warn_clamped_dispatch(pipeline: usize, asked: [u32; 3], clamped: [u32; 3]) {
    static SAID: std::sync::Mutex<Vec<(usize, [u32; 3])>> = std::sync::Mutex::new(Vec::new());
    if first_clamp_signature(&mut SAID.lock().unwrap_or_else(|e| e.into_inner()), (pipeline, asked)) {
        tracing::warn!(
            pipeline = format_args!("{pipeline:#x}"),
            requested = format_args!("{}x{}x{}", asked[0], asked[1], asked[2]),
            clamped = format_args!("{}x{}x{}", clamped[0], clamped[1], clamped[2]),
            "dispatch: more thread groups than the card is given, clamped (said once for this pipeline and size)"
        );
    }
}

pub(super) const CLAMP_SIGNATURES: usize = 64;

pub(super) fn first_clamp_signature(said: &mut Vec<(usize, [u32; 3])>, signature: (usize, [u32; 3])) -> bool {
    if said.len() >= CLAMP_SIGNATURES || said.contains(&signature) {
        return false;
    }
    said.push(signature);
    true
}

pub(super) fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
pub(super) static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
#[repr(align(64))]
pub(super) struct SplitCounts(pub(super) std::sync::Mutex<Option<crate::host::FastMap<String, u64>>>);
#[cfg(feature = "diagnostics")]
pub(super) static SPLIT_BY: [SplitCounts; crate::list::RECORDING_SHARDS] =
    [const { SplitCounts(std::sync::Mutex::new(None)) }; crate::list::RECORDING_SHARDS];

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
pub(super) fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY[crate::list::recording_shard()].0.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut all = crate::host::FastMap::default();
    for shard in &SPLIT_BY {
        let by = shard.0.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        for (hash, n) in by {
            *all.entry(hash).or_default() += n;
        }
    }
    let mut by: Vec<(String, u64)> = all.into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in {} parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        crate::indirect::SPLIT,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}
