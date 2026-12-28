//! What the bound views are, by key, and which of them a list has made already.

use super::*;

#[test]
pub(super) fn array_adaptation_keeps_plane_and_lod_and_bundle_order() {
    assert_eq!(contiguous_bundle(&[2, 3, 4]), Some(2));
    assert_eq!(contiguous_bundle(&[3, 2]), None);
    assert_eq!(contiguous_bundle(&[u32::MAX, 0]), None);
    let view = View::Shader(0, Some([41, 4, 0, 0, 2, 5, 1, 99, 0, 0]));
    let Some(View::Shader(_, Some(words))) = array_view(&view, 7) else { panic!() };
    assert_eq!(&words[4..], &[2, 5, 0, 1, 1, 99]);
    assert!(array_view(&view, 10).is_none());
}

pub(super) fn note_shape_mismatch(uav: bool, expected: u8, actual: u8) {
    if !crate::cardzones::draws_by_pipeline() {
        return;
    }
    if actual != 0 {
        static LOGGED: std::sync::Mutex<Vec<(bool, u8, u8)>> = std::sync::Mutex::new(Vec::new());
        let key = (uav, expected, actual);
        let mut seen = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() < 16 && !seen.contains(&key) {
            seen.push(key);
            tracing::info!(
                uav,
                expected = format_args!("{expected:#04x}"),
                actual = format_args!("{actual:#04x}"),
                "promoted table view: live slot shape mismatch (fell back to null)"
            );
        }
    }
}

/// The slots a bundle's run of consecutive dynamic slots is cut from, taken
/// from the heap this many at once (a bundle longer than that: its own).
pub(super) const BUNDLE_SLOTS_AT_ONCE: u32 = 64;

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    crate::heapahead::report(frames);
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    pub(super) fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
pub(super) struct Bound {
    pub(super) key: ViewKey,
    pub(super) ordering: u64,
    pub(super) stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(super) struct Views {
    pub(super) list: u64,
    pub(super) bound: Vec<Bound>,
    pub(super) indirect: bool,
    pub(super) keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
pub(super) fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let host_pointers: Vec<usize> = heaps
        .iter()
        .map(|heap| std::ptr::from_ref(heap.host().unwrap()) as usize)
        .collect();
    {
        let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.get_or_insert_with(Default::default);
        for &at in &host_pointers {
            picks.entry(at).or_insert_with(Picks::default);
        }
    }
    drop(heaps);
    let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    for &at in &host_pointers {
        assert!(
            !guard.as_ref().is_some_and(|picks| picks.contains_key(&at)),
            "a destroyed heap's picks must go"
        );
    }
}

// LMB v0.6.3 (GPL-3.0-or-later). Tequila has per-table write counters
// and per-stage readiness, so only skip stages whose non-constant arguments
// are known steady. Dynamic roots, UAVs, RT and per-use reads always walk.
#[inline]
pub(super) fn fast_bind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !cfg!(feature = "diagnostics") && *ON.get_or_init(|| crate::optimization("LARP_FAST_BIND"))
}

#[derive(Default)]
pub(super) struct BindCache {
    pub(super) key: Option<BindKey>,
    // Some translated words depend on live settings or descriptor bytes
    // outside the snapshots below. Preserve their original refresh points.
    pub(super) refresh_on_rebind: bool,
    pub(super) dirty_slots: u64,
    pub(super) stages: [BindConstants; 2],
    pub(super) tables: smallvec::SmallVec<[(u32, u64); 6]>,
}

#[derive(Default)]
pub(super) struct BindConstants {
    pub(super) param: u32,
    pub(super) values: Vec<u32>,
    pub(super) slots: u64,
    // Index in the translated constants block, title slot, title dword.
    pub(super) patches: Vec<(u32, u8, u32)>,
}

impl BindConstants {
    // A high title slot can collide with a low one. A collision only
    // asks for an extra comparison, never substitutes another slot.
    pub(super) fn bit(slot: u32) -> u64 {
        1u64.wrapping_shl(slot)
    }

    pub(super) fn patch(&mut self, roots: &[Root], dirty: u64) -> bool {
        if self.slots & dirty == 0 {
            return false;
        }
        let mut changed = false;
        for &(i, slot, word) in &self.patches {
            if self.slots != u64::MAX && dirty & Self::bit(u32::from(slot)) == 0 {
                continue;
            }
            let value = match roots.get(usize::from(slot)) {
                Some(Root::Constants(words)) => words.get(word as usize).copied().unwrap_or(0),
                _ => 0,
            };
            let old = &mut self.values[i as usize];
            if *old != value {
                changed = true;
                *old = value;
            }
        }
        changed
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct BindKey {
    pub(super) pso: usize,
    pub(super) root: usize,
    pub(super) heaps: [usize; 2],
    pub(super) quad: u32,
    pub(super) refresh: (u64, u64),
    pub(super) indirect: u64,
    pub(super) textures: u64,
    pub(super) frame: u64,
    pub(super) live: u64,
    pub(super) opened: u64,
    pub(super) moved: u64,
    pub(super) published: u64,
    pub(super) seq: u64,
    pub(super) ended: u64,
}

impl BindCache {
    pub(super) fn repeated_set(&mut self) {
        if self.refresh_on_rebind {
            self.key = None;
        }
    }

    // Transient refills already invalidate the bind key. Standing tables and
    // promoted views can depend on the same persistent counter. Keep both
    // versions if a write intervened so the next hit fails closed.
    pub(super) fn remember(&mut self, snapshots: &[PromotedTableSnapshot]) {
        for snap in snapshots {
            if snap.persistent {
                let check = (snap.persistent_idx, snap.version);
                // Bound the scan for unusually wide plans. Extra checks are safe.
                if self.tables.spilled() || !self.tables.contains(&check) {
                    self.tables.push(check);
                }
            }
        }
    }

    pub(super) fn matches(&self, key: BindKey) -> bool {
        self.key == Some(key) && self.tables.iter().all(|&(idx, version)| crate::tablefill::writes(idx) == version)
    }

    pub(super) fn eligible(stage: &crate::pipeline::host::Stage) -> bool {
        !stage.plan.memory && !stage.plan.structures
            && !stage.heap_structures && !stage.walks_listed
            && stage.root_cbvs.is_empty() && stage.root_uavs.is_empty()
            && stage.root_srvs.iter().all(|&(slot, _)| stage.plan.lists && slot == larp_shader::emit::SLOT_TABLES)
            && stage.promoted_samplers.is_empty() && stage.promoted_table_uavs.is_empty()
            && stage.promoted_uav_bundle.is_none() && !stage.translated().stores
            && stage.plan.tables.iter().all(|t| t.indexed.is_empty() && t.half_dwords.is_empty())
            && (!stage.plan.lists || crate::w4::stage_elide())
    }
}

/// The raw token a compute bind chose and the Beer frame it ran for (`crate::rrraw`).
pub(super) type RawBinding = (crate::rrraw::state::Token, Option<crate::rrraw::state::BootFrame>);

/// What one title list has set, and what its host list was last given.
/// Process-invariant runtime optimization flags cached directly on [`State`].
#[derive(Clone, Copy)]
pub(super) struct DrawFlags {
    pub(super) carry_stream_isolate: bool,
    pub(super) transient_keep_on_stream: bool,
    pub(super) host_view_cache: bool,
}

impl Default for DrawFlags {
    fn default() -> Self {
        static ISOLATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static KEEP_ON_STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        Self {
            carry_stream_isolate: *ISOLATE.get_or_init(|| opt_flag("LARP_CARRY_STREAM_ISOLATE")),
            transient_keep_on_stream: crate::perf_flags::env_bool_default_on(
                &KEEP_ON_STREAM,
                "LARP_TRANSIENT_KEEP_ON_STREAM",
                "retain transient tables across streaming",
            ),
            host_view_cache: host_view_cache_enabled(),
        }
    }
}

/// What a shader view slot of a host list's own shows (VODKA `b28b04a`).
/// A descriptor is a function of that alone, so a slot survives every title
/// epoch bump until the host list gives its slots back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum HostViewKey {
    Raw { heap: usize, resource: usize, offset: u64, len: u64, write_shadow: bool },
    View { heap: usize, resource: usize, desc: Option<[u32; 10]> },
}

impl HostViewKey {
    #[inline]
    pub(super) fn heap(&self) -> usize {
        match *self {
            HostViewKey::Raw { heap, .. } | HostViewKey::View { heap, .. } => heap,
        }
    }
}

/// Result of finding or creating a raw shader view at a list-owned slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RawSlot {
    Found(u32),
    Made(u32),
    Refused(u32),
}

impl RawSlot {
    #[inline]
    pub(super) fn slot(self) -> u32 {
        match self {
            Self::Found(s) | Self::Made(s) | Self::Refused(s) => s,
        }
    }

    #[inline]
    pub(super) fn shown(self) -> Option<u32> {
        match self {
            Self::Found(s) | Self::Made(s) => Some(s),
            Self::Refused(_) => None,
        }
    }

    #[inline]
    pub(super) fn made(self) -> bool {
        matches!(self, Self::Made(_))
    }
}

/// `LARP_VIEW_CACHE_HOST_KEY` (default on; `0`, `off` or `false` disables).
pub(super) fn host_view_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_VIEW_CACHE_HOST_KEY"))
}

#[derive(Default)]
pub(crate) struct State {
    pub(super) pipeline: usize,
    /// View heap, sampler heap.
    pub(super) heaps: [usize; 2],
    pub(super) graphics: Vec<Root>,
    pub(super) compute: Vec<Root>,
    pub(super) vertex: [VertexView; 32],
    /// High water mark of vertex bindings set since the last reset.
    pub(super) vertex_end: usize,
    pub(super) index: IndexView,
    /// Bound render target and depth resources, for their host states.
    pub(super) targets: Vec<usize>,
    pub(super) depth: usize,
    /// A part of this recording may have copied the pre-UI frame. Survives
    /// cuts and a switch out of frame generation until submit or discard.
    pub(crate) hudless_candidate: bool,
    /// The bound targets as one number, for the zones of the card's time
    /// (`crate::cardzones::mark`): another set, another zone.
    pub(super) targets_key: u64,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    pub(super) depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    pub(super) targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    pub(super) topology: u32,
    /// Whether the title set a topology since the last reset.
    pub(super) topology_set: bool,
    /// The topology last sent to the host, if the title set one.
    pub(super) host_topology: Option<u32>,
    /// Graphics fixed-function state (topology, targets, viewports, scissors,
    /// blend factor, stencil ref, depth bounds) is deferred until the next
    /// graphics draw (`State::flush_replay`), avoiding COM calls and RTV/DSV
    /// creation on empty, trailing `end_at_write`, or compute-only lists.
    pub(super) pending_replay: bool,
    /// A foreign pass (`after_foreign`, `twin_out` plane pass) may have left
    /// non-default OM state on the host list; cleared by `flush_replay`.
    pub(super) dirty_targets: bool,
    /// The original count includes handles for which no view was found.
    pub(super) target_count: usize,
    #[cfg(feature = "diagnostics")]
    pub(super) target_hash: Option<u64>,
    pub(super) targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    pub(super) target_views: Vec<crate::descriptor::RtvRecord>,
    pub(super) depth_view: Option<crate::descriptor::RtvRecord>,
    pub(super) viewports: Vec<D3D12_VIEWPORT>,
    pub(super) scissors: Vec<RECT>,
    pub(super) blend: Option<[f32; 4]>,
    pub(super) stencil: Option<u32>,
    pub(super) depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    pub(super) quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    pub(super) quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`larp_shader::emit::USER_QUAD_MASK`).
    pub(super) quad_bits: u32,
    /// The host list's scissors are empty for the draw being recorded: its
    /// quad mask enables at most one pixel and its mask variant is not made
    /// yet ([`State::quad_pipeline`]). The title's scissors are set back at
    /// the next draw, scissor change or replay.
    pub(super) quad_hidden: bool,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    pub(super) quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    pub(super) views: Views,
    /// What the host list has: pipeline, root signature, heaps.
    pub(super) host_pipeline: usize,
    /// Graphics, compute.
    pub(super) host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    pub(super) sent: Sent,
    pub(super) bind_cache: [BindCache; 2],
    pub(super) host_heaps: [usize; 2],
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// With the bound title heaps and [`HEAP_TABLES_EPOCH`] it was asked at,
    /// for the lookup-free path ([`HeapTable::fast`]).
    pub(super) heap_tables: [HeapTable; 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    pub(super) dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    pub(super) held: Vec<HeldResource>,
    pub(super) held_raw_bufs: HeldRawBufs,
    pub(super) raw_list: u64,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    pub(super) live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    pub(super) seen: Seen,
    pub(super) staged_memo: StagedMemo,
    pub(super) transient_tables: TransientTableCache,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    pub(super) root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    pub(super) table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, direct-indexed for dense
    /// table indices (`0..PERSISTENT_FAST`), with a hash-map fallback for any
    /// higher index: avoids per-draw hash lookups in `stage_lists`.
    pub(super) persistent_fast: Vec<Option<Box<Built>>>,
    pub(super) persistent_used: [u64; PERSISTENT_FAST.div_ceil(64)],
    pub(super) persistent: crate::host::FastMap<u32, Box<Built>>,
    /// Recycled persistent tables, bounded by count and retained bytes.
    pub(super) built_pool: BuiltPool,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    pub(super) lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    pub(super) singles: SingleSlots,
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    pub(super) list_views: crate::host::FastMap<(usize, usize), u32>,
    /// Per-list cache of single-slot SRV/UAV views created by [`State::view_entry`]
    /// for fed-heap `bytes` entries, keyed by `(heap_key, record_words, kind)`.
    /// Eliminates ~2,500 redundant `CreateShaderResourceView` + slot allocations/frame.
    pub(super) byte_views: crate::host::FastMap<(usize, [u64; 4], u8), u32>,
    /// Per-list cache of single-table stage `Source::Own` scratch placements for
    /// standing tables with `built.bytes` overlapping `table_plan.slot_bits`,
    /// keyed by `(built_chunk, built_offset, table_plan_ptr)` -> `(chunk, offset, len)`.
    pub(super) own_cache_list: u64,
    pub(super) own_table_cache: crate::host::FastMap<(usize, u64, usize), (usize, u64, usize)>,
    /// 1-entry MRU for `list_views`: `(heap_key, chunk, view_slot)`.
    pub(super) last_list_view: (usize, usize, u32),
    /// Per-list scratch-word slab sub-allocator for [`State::place`].
    pub(super) place_slab: PlaceSlab,
    /// Cached `stage::region_in(&host.heap)` result for `self.heaps[0]`:
    /// `(title_heap_ptr, staged_here)`.
    pub(super) last_staged_heap: (usize, Option<(u32, u32)>),
    /// 1-entry MRU host command signature for `execute_indirect`, avoiding
    /// 3x thread-local `RefCell` scans per indirect draw.
    pub(super) last_sig: (u32, u32, Option<CachedSig>),
    /// Whether the sun's and the lamps' shadows the list makes now go raw for DLSS Ray
    /// Reconstruction (`crate::raw_shadows`); untouched until it has upscaled a frame.
    pub(super) raw_chains: crate::raw_shadows::Chains,
    /// Beer RR: the raw token of the bound compute program, taken by its dispatch; none until
    /// a raw boot binds one (`crate::rrraw`).
    pub(super) raw_binding: Option<Box<RawBinding>>,
    /// The list ran and its dynamic slots were given back.
    pub(super) tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    pub(super) upload_blocks: Vec<UploadBlock>,
    /// Last promoted view's block. Its copy holds both the resource and
    /// base VA, and is invalidated in place when the host list is cut.
    pub(super) promo_block: usize,
    /// The host lists the recording was continued on (cuts at waits).
    pub(super) part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    pub(super) scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    pub(super) memo: Memo,
    /// What the host list's vertex buffers were recorded from, slot by slot
    /// ([`VertexInput`]): a draw records again only the slots the title set
    /// anew or that its pipeline reads for the first time.
    pub(super) vertex_input: VertexInput,
    /// What the host list's index buffer was recorded from ([`InputKey`]);
    /// none: the next indexed draw records it.
    pub(super) input_index: Option<InputKey>,
    /// Keep the previous index copy until it is replaced. While input_index
    /// stands, the address and size are exactly those of self.index.
    pub(super) index_copy: Option<MemoCopy>,
    /// The most recent zero-GS rectangle expansion and its valid range.
    pub(super) rect_indirect_cache: Option<RectIndirectCache>,
    /// The dispatch record last split on this list, and its parts
    /// (`LARP_CLAMP_REUSE`).
    pub(super) split_clamp: Option<SplitClamp>,
    /// Host list on which `Wait::WindowMask` has already drained prior compute
    /// writes with no intervening compute dispatch (`#4360`).
    pub(super) window_mask_synced: Option<u64>,
    /// `(list.id(), Arc::as_ptr(fed_copy))` once this list has already held
    /// the fed heap copy, avoiding redundant `Shadow::refresh` calls on
    /// subsequent `BYTES_IN_HEAP` / fed-heap constant entries in release builds.
    pub(super) fed_held: (u64, usize),
    /// `HostList::id` for which `kept_ptrs`, `noted_pipelines`, and `kept_unk` apply (`larpcity/larp#4234`).
    pub(super) kept_list: u64,
    /// Raw COM pointers already kept on `kept_list`.
    pub(super) kept_ptrs: crate::host::FastSet<usize>,
    /// PSO raw pointers whose name has already been recorded on `kept_list`.
    pub(super) noted_pipelines: crate::host::FastSet<usize>,
    /// Buffered free-threaded `IUnknown` holds flushed via `HostList::keep_batch`.
    pub(super) kept_unk: Vec<KeptUnk>,
    /// `(HostList::id, refresh_epoch, indirect_epoch, stage::seq)` for which `cbv_gpu_cache` holds
    /// resolved 256-byte-aligned GPU VAs for promoted static table CBVs.
    pub(super) cbv_cache_key: (u64, u64, u64, u64),
    pub(super) cbv_gpu_cache: crate::host::FastMap<(u64, u32), u64>,
    /// Raw SRV slots backed by CPU fills, scoped by the same key as CBVs.
    pub(super) const_raw_srv: crate::host::FastMap<(usize, u64, u32), u32>,
    /// Heap, resource, byte offset, raw length and whether a CPU shadow was written.
    /// Used when `LARP_VIEW_CACHE_HOST_KEY=0`, expiring with `const_raw_srv`.
    pub(super) table_const_raw_srv: crate::host::FastMap<(usize, usize, u64, u64, bool), u32>,
    /// List-owned descriptor slots keyed by what they show ([`HostViewKey`]).
    /// Kept across title epoch bumps until the host list releases its slots.
    pub(super) host_views: crate::host::FastMap<HostViewKey, u32>,
    /// `(HostList::id, refresh_epoch, stage::seq, objects_emptied)` for which
    /// `srv_gpu_cache` holds resolved 16-byte-aligned `(gpu_va, bias)` pairs for
    /// promoted static constant-offset table buffer SRVs keyed by `(i, generation, max_bytes)`.
    pub(super) srv_cache_key: (u64, u64, u64, u64),
    pub(super) srv_gpu_cache: crate::host::FastMap<(u32, u32, u32), (u64, u32)>,
    /// Per-list cache of CPU-padded scratch GPU VAs for truncated fed-heap
    /// promoted SRVs keyed by `(title_addr, view_len, max_bytes)`.
    pub(super) fed_srv_pad_cache: crate::host::FastMap<(u64, u32, u32), u64>,
    /// `(HostList::id, refresh_epoch, indirect_epoch, stage::seq, objects_emptied)`
    /// scoping `srv_pad_gpu_cache` and `fed_pad_gpu_cache`. Invalidated whenever
    /// any barrier, dispatch, copy, clear, or UAV-writing draw runs on the list,
    /// so consecutive draws inside the same render pass reuse the GPU-padded
    /// `card_constants` snapshot without repeating `CopyBufferRegion` + barriers.
    pub(super) srv_pad_gpu_key: (u64, u64, u64, u64, u64),
    pub(super) srv_pad_gpu_cache: crate::host::FastMap<(u32, u32, u32), (u64, u32)>,
    pub(super) fed_pad_gpu_cache: crate::host::FastMap<(u64, u32, u32), u64>,
    /// Direct-mapped raw fed-heap SRVs keyed by heap, address and view length.
    pub(super) fed_table_srv_cache: FedTableSrvCache,
    /// `(list_id, refresh_epoch, stage_seq, objects_emptied, stage_moved)` for
    /// `table_srv_slot_cache`.
    pub(super) table_srv_cache_key: (u64, u64, u64, u64, u64),
    /// Per-list cache of dynamic `HostHeap` `(slot, bias)` descriptors for non-staged
    /// Tier-3 table SRVs keyed by `(heap_key, record_i, record_gen, encoded_shape)`.
    pub(super) table_srv_slot_cache: crate::host::FastMap<(usize, u32, u32, u8), PromotedTableSlot>,
    /// Immutable stand-ins are reusable only until a view is published.
    pub(super) placeholder_slots: crate::host::FastMap<(usize, u32, u32, u8), PlaceholderSlot>,
    pub(super) placeholder_epoch: u64,
    /// Lazy per-list shape-matched null SRV/UAV slots keyed by `(heap_key, encoded_shape)`.
    pub(super) null_shape_slots: crate::host::FastMap<(usize, u8), u32>,
    /// Immutable copies indexed by the heap, view kind and ordered source slots.
    pub(super) bundle_cache: FlatBundleCache,
    pub(super) bundle_records: BundleRecordCache,
    /// The dynamic slots bundles are cut from ([`State::bundle_run`]).
    pub(super) bundle_slots: SingleSlots,
    /// Bounded 2-way per-list cache of resolved read-only promoted stage bindings
    /// (`promoted_srvs`, `promoted_table_srvs`, `promoted_bundle`, `promoted_cbvs`),
    /// invalidated in O(1) on any epoch, write, texture-readiness, heap, or reset change.
    pub(super) promoted_stage_cache: PromotedStageCache,
    /// Highest heap pass stamp this list part must observe before close
    /// ([`State::settle_heap_pass`]).
    pub(super) heap_pass_owed: u64,
    /// View heap handle captured when this list part owed a heap pass.
    pub(super) heap_pass_heap: usize,
    /// Per-part references to optional ordered heap refreshes.
    pub(crate) ahead: Vec<crate::heapahead::Dependency>,
    /// Cached process-invariant draw flags.
    pub(super) flags: DrawFlags,
}
