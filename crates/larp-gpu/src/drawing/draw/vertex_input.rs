//! Vertex and index buffers as the title bound them, and their ranges.

use super::*;

/// Free-threaded D3D12 `IUnknown` hold buffered on `State` until list close/cut.
pub(crate) struct KeptUnk(pub(crate) usize, pub(crate) windows::core::IUnknown);
// SAFETY: D3D12 PSO and root-signature COM interfaces are free-threaded.
unsafe impl Send for KeptUnk {}

/// Dense direct-index capacity for persistent descriptor tables (`State::persistent_fast`).
pub(super) const PERSISTENT_FAST: usize = 256;

/// Cached host `ID3D12CommandSignature` kept on `State` for fast `execute_indirect`.
pub(super) struct CachedSig(pub(super) ID3D12CommandSignature);
// SAFETY: D3D12 command signatures are immutable free-threaded COM interfaces.
unsafe impl Send for CachedSig {}

#[derive(Clone, Copy)]
pub(super) struct RectRange {
    pub(super) refresh: (u64, u64),
    pub(super) epoch: u64,
    pub(super) shadow: u64,
    pub(super) kind: u32,
    pub(super) stride: u32,
    pub(super) max: u32,
    pub(super) arguments: u64,
    pub(super) count: Option<(u64, u64)>,
}

impl RectRange {
    /// One expansion dispatch writes all records without a counter. A
    /// counted expansion writes only a prefix, so reuse it only at the
    /// same origin with the same GPU counter. No other shader charges or
    /// writable outputs are involved in rectangle expansion.
    pub(super) fn first_record(&self, next: Self) -> Option<u64> {
        if self.refresh != next.refresh || self.epoch != next.epoch || self.shadow != next.shadow
            || self.kind != next.kind || self.stride != next.stride || self.count != next.count
            || next.max == 0 || next.max > self.max
        {
            return None;
        }
        let delta = next.arguments.checked_sub(self.arguments)?;
        if delta == 0 {
            return Some(0);
        }
        let stride = u64::from(self.stride);
        if self.count.is_some() || stride == 0 || !delta.is_multiple_of(stride) {
            return None;
        }
        let first = delta / stride;
        (first <= u64::from(self.max - next.max)).then_some(first)
    }
}

pub(super) struct RectIndirectCache {
    pub(super) range: RectRange,
    pub(super) buffer: ID3D12Resource,
    pub(super) offset: u64,
    pub(super) dst_stride: u32,
}
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for RectIndirectCache {}

/// What the parts of a split dispatch record were made from: the list and
/// its refreshes ([`HostList::refresh_key`]), the host copy's id and the
/// record's title address.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct SplitSource {
    pub(super) refresh: (u64, u64),
    pub(super) shadow: u64,
    pub(super) arguments: u64,
}

impl SplitSource {
    /// Whether parts made from it are those of `now`. `standing`: the record
    /// the list says nothing recorded since can have changed
    /// ([`HostList::split_record`]).
    pub(super) fn serves(&self, now: &Self, standing: u64) -> bool {
        self == now && standing == now.arguments
    }
}

/// The parts of a dispatch record in the list's scratch buffer
/// ([`crate::indirect::bound_split`]). No later clamp of the recording
/// writes there ([`HostList::indirect_slot`]).
pub(super) struct SplitClamp {
    pub(super) source: SplitSource,
    pub(super) buffer: ID3D12Resource,
    pub(super) offset: u64,
}
// SAFETY: D3D12 resources are free-threaded COM objects.
unsafe impl Send for SplitClamp {}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers). Slots are tracked separately.
pub(super) type InputKey = ((u64, u64), u64, u64);

/// A host copy a vertex buffer slot was recorded from: the copy, the address
/// and the bytes asked.
pub(super) type VertexShadow = (MemoCopy, u64, u64);

/// The host list's vertex buffers as recorded, slot by slot. While the
/// [`InputKey`] stands, a draw re-resolves only the slots its pipeline
/// reads that the title set anew (`dirty`) or that were not recorded whole
/// (`!resolved`), and sets on the host list only the span they cover: a title
/// that changes one of four streams between draws costs one find and one
/// view, not four of each. A new epoch records every slot read, as before.
/// `LARP_VB_SLOT_DIRTY=0` records every slot read whenever any changes.
pub(super) struct VertexInput {
    /// Slots the title set anew since they were recorded.
    pub(super) dirty: u32,
    /// Slots recorded whole at `epoch` (a read slot without a host copy yet is
    /// asked again by the next draw).
    pub(super) resolved: u32,
    /// The views as set on the host list (zero: none).
    pub(super) views: [D3D12_VERTEX_BUFFER_VIEW; 32],
    /// The host copies those views name.
    pub(super) shadows: [Option<VertexShadow>; 32],
    /// What the recording rests on; none: the next draw records every slot
    /// it reads.
    pub(super) epoch: Option<InputKey>,
    /// The pipeline's slots at the last fresh recording (with per-slot
    /// recording off, another set records every slot again).
    pub(super) slots: u32,
    /// What the host list's input assembler holds, as last set here
    /// ([`Self::vertex_changes`], [`Self::index_needs_set`]): a draw that
    /// records its inputs again (a new [`InputKey`], which
    /// the list's refresh epoch and the global stage count move many times a
    /// frame) but resolves them to the views already there skips the
    /// `IASetVertexBuffers` / `IASetIndexBuffer` call. Kept for one host
    /// list (`HostList::id`), and forgotten with [`Self::forget`] and
    /// [`Self::clear`]: a new list, a foreign recording, an expansion of our
    /// own, a reset.
    pub(super) host_list: u64,
    /// Slots whose view on the host list is known (`host_views`).
    pub(super) host_known: u32,
    pub(super) host_views: [D3D12_VERTEX_BUFFER_VIEW; 32],
    /// The index buffer view on the host list (address, size, format), when
    /// known.
    pub(super) host_index: Option<(u64, u32, i32)>,
}

impl Default for VertexInput {
    fn default() -> Self {
        Self {
            dirty: 0,
            resolved: 0,
            views: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            shadows: std::array::from_fn(|_| None),
            epoch: None,
            slots: 0,
            host_list: 0,
            host_known: 0,
            host_views: [D3D12_VERTEX_BUFFER_VIEW::default(); 32],
            host_index: None,
        }
    }
}

impl VertexInput {
    /// The host list's slots are no longer known (a new list, a foreign
    /// recording, an expansion of our own): the next draw records them all.
    /// The copies stay held until they are replaced.
    pub(super) fn forget(&mut self) {
        self.epoch = None;
        self.forget_host();
    }

    /// The list's copies are let go (its tables are done, or a reset).
    pub(super) fn clear(&mut self) {
        self.epoch = None;
        self.dirty = 0;
        self.resolved = 0;
        if self.shadows.iter().any(Option::is_some) {
            self.shadows.iter_mut().for_each(|s| *s = None);
        }
        self.views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        self.forget_host();
    }

    /// Nothing is known of the host list's input assembler.
    pub(super) fn forget_host(&mut self) {
        self.host_list = 0;
        self.host_known = 0;
        self.host_index = None;
    }

    /// The mirror describes host list `list` (another list: nothing known).
    pub(super) fn host_on(&mut self, list: u64) {
        if self.host_list != list {
            self.host_list = list;
            self.host_known = 0;
            self.host_index = None;
        }
    }

    /// Trim known edges even on an epoch change. Unknown slots (including
    /// holes with zero views) must be sent. Keep one contiguous call.
    pub(super) fn vertex_changes(&mut self, list: u64, span: std::ops::Range<usize>) -> Option<std::ops::Range<usize>> {
        self.host_on(list);
        let mut changed = span.filter(|&i| {
            self.host_known & (1 << i) == 0 || !vertex_view_eq(&self.host_views[i], &self.views[i])
        });
        let first = changed.next()?;
        let span = first..changed.next_back().unwrap_or(first) + 1;
        let bits = span_bits(&span);
        self.host_views[span.clone()].copy_from_slice(&self.views[span.clone()]);
        self.host_known |= bits;
        Some(span)
    }

    #[cfg(test)]
    pub(super) fn vertex_needs_set(&mut self, list: u64, span: std::ops::Range<usize>) -> bool {
        self.vertex_changes(list, span).is_some()
    }

    /// Whether index buffer `view` must be set on host list `list`; when
    /// true, the mirror takes it as set (the caller sets it).
    pub(super) fn index_needs_set(&mut self, list: u64, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        self.host_on(list);
        let key = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        if self.host_index == Some(key) {
            return false;
        }
        self.host_index = Some(key);
        true
    }

    /// The title set `slot` anew.
    pub(super) fn changed(&mut self, slot: usize) {
        if per_slot_vertex_dirty() {
            self.dirty |= 1 << slot;
        } else {
            self.epoch = None;
        }
    }
}

/// Whether the vertex buffers are recorded slot by slot ([`VertexInput`]):
/// on unless `LARP_VB_SLOT_DIRTY` says `0`, `off`, `false` or `no`.
pub(super) fn per_slot_vertex_dirty() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_VB_SLOT_DIRTY")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// The slot bits of `span` (within `0..32`).
pub(super) fn span_bits(span: &std::ops::Range<usize>) -> u32 {
    let below = |n: usize| if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
    below(span.end) & !below(span.start)
}

pub(super) fn vertex_view_eq(a: &D3D12_VERTEX_BUFFER_VIEW, b: &D3D12_VERTEX_BUFFER_VIEW) -> bool {
    (a.BufferLocation, a.SizeInBytes, a.StrideInBytes) == (b.BufferLocation, b.SizeInBytes, b.StrideInBytes)
}

/// Whether input assembler sets that change nothing on the host list are
/// skipped ([`VertexInput::vertex_changes`]): on unless `LARP_IA_DEDUP`
/// says `0`, `off`, `false` or `no` (every recording sets them, as before).
pub(super) fn ia_dedup() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_IA_DEDUP"))
}

/// Whether a draw records all its pipeline's `slots` (`fresh`: the epoch
/// moved) and which of them it records (`todo`).
pub(super) fn vertex_plan(fresh: bool, slots: u32, dirty: u32, resolved: u32) -> u32 {
    if fresh { slots } else { slots & (dirty | !resolved) }
}

/// The slots set on the host list for a draw's plan: from 0 through the
/// highest slot read when `fresh` (holes as zero views, as before), else the
/// smallest span covering what was recorded again.
pub(super) fn vertex_span(fresh: bool, slots: u32, todo: u32) -> Option<std::ops::Range<usize>> {
    let (bits, from) = if fresh { (slots, 0) } else { (todo, todo.trailing_zeros() as usize) };
    let end = (u32::BITS - bits.leading_zeros()) as usize;
    (bits != 0).then_some(from..end)
}

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
/// A host resource a list's held views show, with the direct slab slice
/// it pins (`crate::descriptor::host::KeptResource`), until the list ends.
pub(super) struct HeldResource(#[allow(dead_code)] pub(super) crate::descriptor::host::KeptResource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
pub(super) fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
pub(super) enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    pub(super) fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].
pub(super) const MEMO_SLOTS: usize = 64;
