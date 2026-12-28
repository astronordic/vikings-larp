//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). A view heap holds the title's slots in the title's order
//! (slot `i` made from what the title wrote at slot `i`, when it writes it:
//! view creation and descriptor copies), for the indices shaders compute
//! into the heap; then the slots of the lists a draw's view tables are read
//! through (`crate::draw`, `table_lists`): a null slot, the single slots lists and root views take, and the
//! staged views (`super::stage`). A sampler heap holds the title's samplers
//! in the title's order, made again when a draw reads one through a table
//! and finds the slot changed.

use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{VIEW_TAG, View, v2_fast, view_at};
use crate::host::host;
use crate::shadow::UploadUnavailable;

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod paging;
mod changes;
mod heap_make;
mod dynamic;
mod heap_slots;
mod heap_mirror;
mod buffer_ranges;
mod shape_words;
mod buffer_views;
mod texture_views;
mod neutral;

pub(crate) use paging::*;
pub(crate) use changes::*;
pub(crate) use heap_make::*;
use dynamic::*;
use heap_slots::*;
pub(crate) use buffer_ranges::*;
pub(crate) use shape_words::*;
pub(crate) use buffer_views::*;
pub(crate) use texture_views::*;
pub(crate) use neutral::*;

/// The host resource a descriptor views and, for a shared `GPU_UPLOAD`
/// direct slab, a handle on the slice it views (`crate::directslab`): the
/// slice stays leased while the descriptor can be read, so a slot the title
/// has not rewritten never reads memory handed to another buffer, and a
/// live view no longer holds back every other slice of its 4 MiB slab.
/// Adapted from VODKA v0.8.0 (`KeptResource`), GPL-3.0-or-later.
pub(crate) struct KeptResource {
    // Declared first: the handle goes before the reference it is paired
    // with (`crate::directslab`'s count of handles never exceeds them).
    lease: Option<crate::directslab::DirectLease>,
    resource: ID3D12Resource,
}

impl KeptResource {
    /// `resource` (a reference of the caller's own) viewed from byte
    /// `offset`: the slab slice there pinned if `resource` is a direct slab.
    pub(crate) fn viewing(resource: ID3D12Resource, offset: u64) -> Self {
        let lease = crate::directslab::pin_view(&resource, offset);
        Self { lease, resource }
    }

    /// Whether `self` keeps the same resource and the same slab slice as `other`.
    fn same(&self, other: &Self) -> bool {
        self.key() == other.key()
    }

    /// What `self` holds, as one word: its slab slice's lease while it
    /// pins one (distinct for each slice of a slab), else its resource.
    pub(super) fn key(&self) -> usize {
        use windows::core::Interface;
        self.lease.as_ref().map_or(self.resource.as_raw() as usize, crate::directslab::DirectLease::key)
    }

    /// Retire behind the running submissions: a raw resource on its own
    /// (target invalidation and release batching see it), a pinned slice
    /// with its reference.
    pub(super) fn retire(self) {
        if self.lease.is_some() {
            crate::host::retire(self);
        } else {
            crate::host::retire(self.resource);
        }
    }
}

impl From<ID3D12Resource> for KeptResource {
    fn from(resource: ID3D12Resource) -> Self {
        Self { lease: None, resource }
    }
}

impl Clone for KeptResource {
    fn clone(&self) -> Self {
        // The reference before the handle (`crate::directslab`).
        let resource = self.resource.clone();
        Self { lease: self.lease.as_ref().map(crate::directslab::DirectLease::pin), resource }
    }
}

impl std::ops::Deref for KeptResource {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        &self.resource
    }
}

pub(crate) struct HostHeap {
    // Unregister before releasing the COM heap and allowing VA reuse.
    _range: Option<GpuRange>,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    /// Required for every view heap. Sampler heaps have no view copies.
    shadow: Option<ViewShadow>,
    /// The heap's first shader-visible handle (`GetGPUDescriptorHandleForHeapStart`).
    gpu: u64,
    step: u32,
    /// Slots mirroring the title's.
    count: u32,
    /// Dynamic slots from `dynamic_base` on: [`SINGLES`] in view heaps,
    /// none in sampler heaps.
    dynamic: u32,
    /// The first dynamic slot: the slot after the null slot that ends the
    /// title's ([`HostHeap::title_null`]).
    dynamic_base: u32,
    sampler: bool,
    /// View heaps: the title memory the raw view at the first dynamic slot
    /// shows, its first address and its end (both 0: no view), and under
    /// the lock whether its making was tried ([`HostHeap::heap_view`]).
    heap_view: ([std::sync::atomic::AtomicU64; 2], Mutex<bool>),
    /// The record (view index and generation) each slot was last made from
    /// ([`HostHeap::make_from`]). Its lock is held by every making from the
    /// read of the record to the end of its judgement.
    made: crate::renderopt::Made,
    /// Lock-free mirror of fully-published slot keys (`generation << 32 | index`).
    /// Cleared to 0 under `made` lock before mutating a slot and stored with
    /// `Release` only after the D3D12 descriptor and `kept` state are committed.
    made_ready: Box<[std::sync::atomic::AtomicU64]>,
    /// RAM copy of the write-combined strides and membership of the buffer set.
    mirror: Option<Box<crate::renderopt::Mirror>>,
    /// With `mirror`: the kind of null view each title slot was last made
    /// null with by [`HostHeap::make_from`] (`NULL_KIND_*`), so a buffer
    /// view written again over a slot that already reads the same null
    /// writes no descriptor ([`null_kind_with`]). Any other write of the
    /// slot ([`HostHeap::write_cpu`]) clears it. Empty without `mirror`.
    null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// The buffer null kind (`NULL_KIND_CBV`, `_BUF_SRV`, `_BUF_UAV`) of the
    /// view each title slot was last made with, recorded at its making, so
    /// [`HostHeap::clear_stale`] writes the exact null of a slot whose
    /// view has ended (`view_at` gives `None`) in place of a 2D texture
    /// null. `NULL_KIND_OTHER` keeps the old null. Empty for sampler
    /// heaps. Adapted from larp-more-better v0.7.0 (`slot_null_kind`),
    /// GPL-3.0-or-later.
    slot_null_kind: Box<[std::sync::atomic::AtomicU8]>,
    /// This host heap among all made in the run, for the title slots left
    /// unmade while their texture pages in ([`PAGING_SLOTS`]): another heap
    /// at the same title address is never taken for this one.
    paging_id: u64,
    /// Sampler keys published only after the corresponding host slot is made.
    sampler_made: Box<[std::sync::atomic::AtomicU64]>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    kept: Vec<Mutex<Option<KeptResource>>>,
    /// Title slots (`index < count`) that currently hold a resource in `kept`,
    /// packed as an atomic bitset (~128 KiB for 1M slots) so `replace_kept`
    /// skips locking `self.kept[index]` on `None -> None` transitions (deferred
    /// buffer writes and null heap-pass slots) and `keeps()` stays lock-free.
    kept_title: AtomicSlotSet,
    /// Only one allocator has storage. Select it for the lifetime of this heap.
    fast_pool: Option<v2_fast::AtomicSlotPool>,
    /// The slots of the staged region lent to bundles
    /// ([`HostHeap::dynamic_bundle`]). None with the legacy allocator.
    lent: Option<super::lent::Lent>,
    /// Legacy cursor and bitmap of dynamic slots held by outstanding lists.
    next: Mutex<DynamicSlots>,
    /// Dynamic slots (`index >= dynamic_base`) that currently hold a resource
    /// in `kept`, packed as atomic bitset words so `release()` skips locking
    /// `kept` for single slots held by lists (`make_held`).
    kept_dynamic: Box<[std::sync::atomic::AtomicU64]>,
    /// View heaps: the bytes per element of the buffer view at each title
    /// slot, for shaders that pick a buffer by an index they compute
    /// (`larp_shader::emit::SLOT_STRIDES`): an upload buffer of
    /// `SLOT_STRIDES_COUNT` dwords, its GPU address, its mapping, and a RAM
    /// shadow (`Strides`) that elides unchanged write-combined stores even
    /// when `LARP_OPT_VIEW_MIRROR` is off.
    strides: Option<(u64, Strides)>,
    /// View heaps: the bytes (0, 4, 8 or 12) by which the raw buffer view
    /// at each host slot begins before the console's view it was made from
    /// (`larp_shader::emit::SLOT_SHIFTS`; 0 for any other view), written
    /// with the slot's descriptor ([`HostHeap::set_shift`]): as the
    /// stride table, `SLOT_STRIDES_COUNT` dwords, its GPU address and its
    /// mapping ([`Shifts`], which owns the backing buffer so clones such as
    /// `stage::REGION` never outlive its mapping; larp #5488). Every slot of
    /// the heap lies below that count.
    shifts: Option<(u64, std::sync::Arc<Shifts>)>,
    /// Title slots holding buffer views (lock-free atomic bitset, `larpcity/larp#888`).
    /// Such a view gets its host slot (and its memory a host copy) only when
    /// something reads it: a draw through a table, or [`HostHeap::buffer_slots`]
    /// for shaders that pick buffers from the whole heap.
    buffers: AtomicSlotSet,
    /// Of those and of the slots that left the set: the ones written since
    /// [`HostHeap::buffer_changes`] last took them (lock-free 2-level bitset).
    changed: AtomicChangeSet,
    /// Diagnostics: per slot (the title's, then the dynamic ones), why the
    /// placed texture view it was last made from reads nothing
    /// (`crate::nullviews`; 0: it reads its texture, or is no such view).
    #[cfg(feature = "diagnostics")]
    null_why: Vec<std::sync::atomic::AtomicU8>,
    /// View heaps with `LARP_PLANE_MAIN_HEAP`: the ring of slots past the
    /// lists' single slots ([`singles_for_lists`]) the depth-plane pass
    /// writes its views into (`crate::host::PlaneRing`), so it draws with
    /// this heap bound.
    plane_ring: Option<std::sync::Arc<crate::host::PlaneRing>>,
    /// Sampler heaps with `LARP_PLANE_MAIN_HEAP`: the heap, for the
    /// depth-plane pass to bind beside a view heap's ring.
    sampler_hold: Option<std::sync::Arc<crate::host::SamplerHeapHold>>,
    /// Sampler heaps: registration in `crate::sampler` so pre-DLSS samplers
    /// are rewritten live when upscaler render scale changes (adapted from
    /// larp-more-better v0.6.3, GPL-3.0-or-later).
    _live_sampler: Option<std::sync::Arc<crate::sampler::LiveHeap>>,
    /// View heaps with `LARP_ENDED_VIEW_SWEEP`: the title slots each
    /// published key ([`HostHeap::made_ready`]) was made in, so a sweep of
    /// the slots of ended views ([`HostHeap::unmake_reset_views`]) visits
    /// those slots, not the whole heap.
    ready_slots: Option<ReadySlots>,
}

/// The key in `made` of a slot that shows a view made from its record while
/// that record names another texture now ([`HostHeap::make_from`]): a key
/// no record has (generation 0, which no record of a table entry carries
/// and no record of another kind can: their generations carry the kind's
/// bits), and not 0, which is a slot that shows nothing.
const REMADE_AWAY: u64 = u32::MAX as u64;

/// Who makes a title slot's host slot ([`HostHeap::mirror_by`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum By {
    /// The title's write of the slot's record (a device call that makes or
    /// copies a view), on the thread that writes.
    Write,
    /// A draw that reads the slot through a table.
    Draw,
    /// The buffer pass resolving this slot for its own picks.
    HeapPass,
    /// A submission's drain, after the fills it sends ahead of its lists
    /// (`super::mirror_now`).
    Drain,
}

// Null kinds of a title slot made null for a buffer view not made yet
// ([`HostHeap::null_kind`]). Duplicate-null elision adapted from
// larp-more-better v0.6.1 (`descriptor/host.rs`, GPL-3.0-or-later).
const NULL_KIND_OTHER: u8 = 0;
const NULL_KIND_CBV: u8 = 1;
const NULL_KIND_BUF_SRV: u8 = 2;
const NULL_KIND_BUF_UAV: u8 = 3;

/// The null [`neutral_for`] writes for `view`, where it is one of a few
/// fixed buffer nulls (it then depends on nothing else of the view);
/// [`NULL_KIND_OTHER`] for every other view.
fn null_kind_with(view: &View, is_buffer: impl Fn(&usize) -> bool) -> u8 {
    // `neutral_for` gives these a neutral texture, not a null.
    let neutral = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, resource, desc) if resource[0] != 1 => desc[1],
        _ => 0,
    };
    if neutral == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 || neutral == D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32 {
        return NULL_KIND_OTHER;
    }
    // As `write_null` tells them apart.
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_SRV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Unordered(r, _, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => NULL_KIND_BUF_UAV,
        View::Placed(true, resource, _) if resource[0] == 1 => NULL_KIND_BUF_UAV,
        _ => NULL_KIND_OTHER,
    }
}

/// The slot shape `write_null` gives a null of `kind`.
fn null_kind_shape(kind: u8) -> u8 {
    if kind == NULL_KIND_BUF_SRV { 11 } else { 0 }
}

/// The buffer null kind of a view made with slot `shape`, from the view and
/// the shape alone (no lookup of the title object): [`NULL_KIND_OTHER`]
/// where neither tells. Adapted from larp-more-better v0.7.0,
/// GPL-3.0-or-later.
fn made_null_kind(view: &View, shape: u8) -> u8 {
    if matches!(shape & !UAV_SHAPE, 10 | 11) {
        return if shape & UAV_SHAPE != 0 { NULL_KIND_BUF_UAV } else { NULL_KIND_BUF_SRV };
    }
    match view {
        View::Constant(..) => NULL_KIND_CBV,
        View::Shader(_, Some(desc)) if desc[1] == 1 => NULL_KIND_BUF_SRV,
        View::Unordered(_, _, Some(desc)) if desc[1] == 1 => NULL_KIND_BUF_UAV,
        View::Placed(false, resource, _) if resource[0] == 1 => NULL_KIND_BUF_SRV,
        View::Placed(true, resource, _) if resource[0] == 1 => NULL_KIND_BUF_UAV,
        _ => NULL_KIND_OTHER,
    }
}

/// Whether `resource` has a live unordered access view of its depth plane
/// in the view table: a split depth texture can be used from another list
/// before its first bind is recorded, and only such textures need their
/// second (plane) twin made. A view with no description reads plane zero.
/// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_registered_depth_plane_uav(resource: usize) -> bool {
    let views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    views.by_resource.get(&resource).is_some_and(|entries| {
        entries.iter().any(|&i| {
            let Some((view, _)) = views.list.get(i).and_then(|slot| slot.read(None)) else { return false };
            let View::Unordered(r, _, desc) = &view else { return false };
            *r == resource
                && views.index.get(&view) == Some(&i)
                && !desc.as_ref().is_some_and(|words| stencil_plane_uav(&uav_desc(words)))
        })
    })
}

/// Whether depth texture `resource` has an unordered access view in the view
/// table, and one that is not of its stencil plane.
pub(crate) fn registered_uavs(resource: usize) -> [bool; 2] {
    let views = super::VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let mut found = [false; 2];
    for &i in views.by_resource.get(&resource).into_iter().flatten() {
        let Some((view, _)) = views.list.get(i).and_then(|slot| slot.read(None)) else { continue };
        if matches!(&view, View::Unordered(r, ..) if *r == resource) && views.index.get(&view) == Some(&i) {
            found[0] = true;
            found[1] |= !of_stencil_plane(&view);
        }
    }
    found
}

/// Whether `view` is an unordered access view of a depth texture's stencil
/// plane ([`stencil_plane_uav`]); one with no description is of plane zero.
pub(crate) fn of_stencil_plane(view: &View) -> bool {
    matches!(view, View::Unordered(_, _, Some(words)) if stencil_plane_uav(&uav_desc(words)))
}

/// Whether a title unordered access view is of a stencil plane: plane 1,
/// or a stencil view format (22, 47).
fn stencil_plane_uav(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> bool {
    // SAFETY: the dimension selects the active union member.
    let plane = match desc.ViewDimension {
        D3D12_UAV_DIMENSION_TEXTURE2D => unsafe { desc.Anonymous.Texture2D.PlaneSlice },
        D3D12_UAV_DIMENSION_TEXTURE2DARRAY => unsafe { desc.Anonymous.Texture2DArray.PlaneSlice },
        _ => 0,
    };
    plane == 1 || matches!(desc.Format.0, 22 | 47)
}

/// Writes the null of buffer null `kind` at `at`: its slot shape, or `None`
/// for [`NULL_KIND_OTHER`] (nothing written).
fn null_of_kind(kind: u8, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u8> {
    match kind {
        NULL_KIND_CBV => {
            let Some(host) = host() else { return Some(0) };
            // SAFETY: a slot of our heap; a zero location makes a null view.
            unsafe { host.device.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC::default()), at) };
            crate::shows::wrote(at, None, "null");
        }
        NULL_KIND_BUF_SRV => null_buffer_view(at),
        NULL_KIND_BUF_UAV => {
            let Some(host) = host() else { return Some(0) };
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            // SAFETY: a slot of our heap; a null resource is allowed with a desc.
            unsafe {
                host.device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at)
            };
            crate::shows::wrote(at, None, "null");
        }
        _ => return None,
    }
    Some(null_kind_shape(kind))
}

/// Diagnostics: what recording a draw's table entries costs, per frame
/// ([`drawstat::line`]). Counted on the recording thread with no shared
/// write (a thread's counts join the totals every 256 binds,
/// [`drawstat::flush`]: a list's tables are given back on another thread);
/// times are processor ticks, two reads a span, so that the counting does
/// not show in the frame time.
#[cfg(feature = "diagnostics")]
pub(crate) mod drawstat;

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults, so they are not the cause.
pub(super) fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    // SAFETY: a slot of our heap; a null resource is allowed with a desc.
    unsafe {
        host.device
            .CreateShaderResourceView(None::<&ID3D12Resource>, Some(&desc), at)
    };
    crate::shows::wrote(at, None, "null");
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod paging_slot_and_null_kind_tests {
    use super::{
        Capture, NULL_KIND_BUF_SRV, NULL_KIND_BUF_UAV, NULL_KIND_CBV, NULL_KIND_OTHER, PAGING_CAPTURE, PagingCapture,
        PagingSlots, View, elides_null, null_kind_shape, null_kind_with,
    };
    use crate::residency::Publication;

    #[test]
    fn late_paging_slots_retry_once_their_fence_settles() {
        let mut slots = PagingSlots::<Publication>::default();
        let first = slots.queue((1, 5), 0x1000, Publication::Waiting);
        slots.queue((1, 6), 0x1020, Publication::Ready);
        slots.queue((2, 5), 0x9000, Publication::Lost);
        let mut settled = slots.settled(|p| *p);
        settled.sort_by_key(|s| s.0);
        assert_eq!(settled.len(), 2);
        assert_eq!((settled[0].0, settled[0].2, settled[0].3), ((1, 6), 0x1020, Publication::Ready));
        assert_eq!((settled[1].0, settled[1].3), ((2, 5), Publication::Lost));
        // A slot queued again replaces its earlier wait: the old ticket is stale.
        let second = slots.queue((1, 5), 0x1000, Publication::Ready);
        assert_ne!(first, second);
        assert!(!slots.remove((1, 5), Some(first)));
        assert!(slots.remove((1, 5), Some(second)));
        assert!(!slots.remove((1, 5), None));
    }

    #[test]
    fn overwritten_or_destroyed_heaps_forget_their_paging_slots() {
        let mut slots = PagingSlots::<Publication>::default();
        slots.queue((1, 5), 0x1000, Publication::Waiting);
        slots.queue((1, 6), 0x1020, Publication::Waiting);
        slots.queue((2, 5), 0x9000, Publication::Waiting);
        // Overwritten: any ticket.
        assert!(slots.remove((1, 6), None));
        // Destroyed: every slot of that heap.
        slots.forget(1);
        assert_eq!(slots.map.len(), 1);
        assert!(slots.map.contains_key(&(2, 5)));
    }

    #[test]
    fn paging_capture_is_armed_only_over_a_title_slot_making() {
        let off = || PAGING_CAPTURE.with(|c| {
            let now = c.take();
            let off = matches!(now, Capture::Off);
            c.set(now);
            off
        });
        assert!(off());
        let capture = PagingCapture::arm();
        assert!(!off());
        assert!(capture.finish().is_none());
        assert!(off());
        // A settle that timed out marks the making blocked (`None`: device lost).
        let capture = PagingCapture::arm();
        PAGING_CAPTURE.set(Capture::Blocked(None));
        assert!(matches!(capture.finish(), Some(None)));
        assert!(off());
        // Dropped without finishing (an early return): disarmed all the same.
        drop(PagingCapture::arm());
        assert!(off());
    }

    #[test]
    fn buffer_nulls_have_fixed_kinds_and_textures_none() {
        let buffer = |r: &usize| *r == 0xb0;
        let srv_desc = |dim: u32| Some([0, dim, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(null_kind_with(&View::Constant(0x1000, 256), buffer), NULL_KIND_CBV);
        assert_eq!(null_kind_with(&View::Shader(0xb0, srv_desc(1)), buffer), NULL_KIND_BUF_SRV);
        assert_eq!(null_kind_with(&View::Unordered(0xb0, 0, srv_desc(1)), buffer), NULL_KIND_BUF_UAV);
        // A texture view (`neutral_for` gives it a neutral texture or a
        // null of its own dimension): never elided.
        assert_eq!(null_kind_with(&View::Shader(0x7e, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Shader(0xb0, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Unordered(0x7e, 0, srv_desc(4)), buffer), NULL_KIND_OTHER);
        assert_eq!(null_kind_with(&View::Sampler([0; 13]), buffer), NULL_KIND_OTHER);
        let mut placed = [0u32; 14];
        placed[0] = 1;
        assert_eq!(null_kind_with(&View::Placed(false, placed, [0; 16]), buffer), NULL_KIND_BUF_SRV);
        assert_eq!(null_kind_with(&View::Placed(true, placed, [0; 16]), buffer), NULL_KIND_BUF_UAV);
        assert_eq!(null_kind_shape(NULL_KIND_BUF_SRV), 11);
        assert_eq!(null_kind_shape(NULL_KIND_CBV), 0);
        assert_eq!(null_kind_shape(NULL_KIND_BUF_UAV), 0);
    }

    #[test]
    fn a_null_is_elided_only_over_the_same_null() {
        assert!(elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 0, false));
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_BUF_SRV, 0, false));
        assert!(!elides_null(NULL_KIND_OTHER, NULL_KIND_OTHER, 0, false));
        // The slot showed a view since, or is made again on purpose.
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 1 << 32 | 3, false));
        assert!(!elides_null(NULL_KIND_CBV, NULL_KIND_CBV, 0, true));
    }
}

#[cfg(test)]
mod buffer_ahead_tests {
    use super::{View, ahead_is_new, ahead_range};

    #[test]
    fn written_constant_views_are_handed_by_their_range() {
        assert_eq!(ahead_range(&View::Constant(0x1_0000, 256)), Some((0x1_0000, 256)));
        assert_eq!(ahead_range(&View::Constant(0, 256)), None);
        assert_eq!(ahead_range(&View::Constant(0x1_0000, 0)), None);
    }

    #[test]
    fn a_page_is_handed_once_a_frame_a_thread() {
        let page = 0x7_0000_0000u64;
        assert!(ahead_is_new(page + 0x40, 10));
        // Another view in the same 64 KiB page, the same frame: skipped.
        assert!(!ahead_is_new(page + 0x800, 10));
        // The next frame hands it again.
        assert!(ahead_is_new(page + 0x800, 11));
        // Another page is its own.
        assert!(ahead_is_new(page + (1 << super::AHEAD_PAGE), 11));
        // On another thread nothing is shared.
        std::thread::spawn(move || assert!(ahead_is_new(page + 0x40, 11))).join().unwrap();
    }
}

#[cfg(test)]
mod plane_ring_tests;

#[cfg(test)]
mod fastmirror_tests;
