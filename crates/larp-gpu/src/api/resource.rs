//! Heaps, committed and placed resources, and resource sizes.
//!
//! Heaps and resources are host memory and a resource's GPU address is its
//! CPU address, as on the console; textures also get a host copy, and
//! buffers a host copy when a draw reads them (`shadow`).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use crate::host::FastMap;

use larp_formats::texture;

use crate::object::{
    self, E_INVALIDARG, E_OUTOFMEMORY, HEAP, HRESULT, Iid, Object, RESOURCE, S_OK, Table, This,
    guid,
};

mod texture_at_cache;

mod layout;
mod twin;
mod footprint;
mod creation;
mod host_texture;
mod host_copy;
mod objects;
mod placed;
mod methods;

pub(crate) use layout::*;
pub(crate) use twin::*;
pub(crate) use footprint::*;
pub(crate) use creation::*;
pub(crate) use host_texture::*;
pub(crate) use host_copy::*;
pub(crate) use objects::*;
pub(crate) use placed::*;
pub(crate) use methods::*;

/// The interfaces every device child also answers for.
pub(crate) const PAGEABLE_IIDS: [Iid; 3] = [
    guid(
        0x63ee58fb,
        0x1268,
        0x4835,
        [0x86, 0xda, 0xf0, 0x08, 0xce, 0x62, 0xf0, 0xd6],
    ),
    guid(
        0x905db94b,
        0xa00c,
        0x4140,
        [0x9d, 0xf5, 0x2b, 0x64, 0xca, 0x9e, 0xa3, 0x57],
    ),
    guid(
        0xc4fec28f,
        0x7966,
        0x4e95,
        [0x9f, 0x94, 0xf4, 0x31, 0xcb, 0x56, 0xc3, 0xb8],
    ),
];
const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x6b3b2502,
        0x6e51,
        0x45b3,
        [0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];
const RESOURCE_IIDS: [Iid; 4] = [
    guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const KIB_64: u64 = 64 << 10;
const MIB_4: u64 = 4 << 20;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapProperties {
    kind: u32,
    cpu_pages: u32,
    pool: u32,
    creation_nodes: u32,
    visible_nodes: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct HeapDesc {
    size: u64,
    properties: HeapProperties,
    alignment: u64,
    flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResourceDesc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array_size: u16,
    mip_levels: u16,
    format: u32,
    sample_count: u32,
    sample_quality: u32,
    layout: u32,
    flags: u32,
}

impl ResourceDesc {
    /// Diagnostics: width, height, depth or slices, levels and format.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief(&self) -> (u64, u32, u32, u32, u32) {
        (self.width, self.height, u32::from(self.depth_or_array_size), u32::from(self.mip_levels), self.format)
    }

    /// Diagnostics: [`ResourceDesc::brief`] of a description as words.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn brief_of(desc: &[u32; 14]) -> (u64, u32, u32, u32, u32) {
        // SAFETY: 56 bytes in the description's layout.
        unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() }.brief()
    }

    /// The bind flags (target 0x1, depth 0x2, unordered access 0x4).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    pub(crate) fn samples(&self) -> u32 {
        self.sample_count
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AllocationInfo {
    size: u64,
    alignment: u64,
}

const _: () = assert!(size_of::<HeapProperties>() == 20);
const _: () = assert!(size_of::<HeapDesc>() == 48);
const _: () = assert!(size_of::<ResourceDesc>() == 56);

const BUFFER: u32 = 1;
const TEXTURE_3D: u32 = 4;

/// Bytes per element and the element's width in texels (4 for block
/// compression), by DXGI format number. `None` for 1-bit and video
/// formats. The console adds 116/117 (10-bit float color), 118-120 (16-bit
/// depth with 8-bit stencil, two planes: 3 bytes per texel), 189 (signed
/// 10-bit color), 190 (two 4-bit channels) and 191 (24/8 color).
#[inline]
pub(crate) fn element(format: u32) -> Option<(u64, u64)> {
    Some(match format {
        1..=4 => (16, 1),
        5..=8 => (12, 1),
        9..=22 => (8, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        118..=120 => (3, 1),
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        60..=65 | 190 => (1, 1),
        70..=72 | 79..=81 => (8, 4),
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// A texture's layout in console memory, as the console's layout library
/// gives it (`larp-hle`'s `xg` serves the same): the description's
/// layout field is `0x100 | swizzle mode`, 1 linear, 0 the library's pick.
pub(crate) fn texture_layout(desc: &ResourceDesc) -> Option<texture::Texture> {
    // Some callers consume the planes. Keep their owned result independent
    // while sizing borrows the immutable layout ([`with_texture_layout`]).
    with_texture_layout(desc, |t| t.cloned())
}

/// The layout library's input for a texture description, `None` for what
/// it does not lay out (buffers, unknown layout fields).
fn layout_key(desc: &ResourceDesc) -> Option<texture::TextureDesc> {
    use texture::{Dimension, Swizzle, TextureDesc};
    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const RENDER_TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    let dimension = match desc.dimension {
        TEXTURE_1D => Dimension::Tex1d,
        TEXTURE_2D => Dimension::Tex2d,
        TEXTURE_3D => Dimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dimension == Dimension::Tex1d => Swizzle::LINEAR,
        0 if desc.flags & DEPTH != 0 => Swizzle::SW_64KB_Z_X,
        0 if desc.flags & RENDER_TARGET != 0 => Swizzle::SW_64KB_R_X,
        0 => Swizzle::SW_4KB_S,
        1 => Swizzle::LINEAR,
        l if l & !0xff == 0x100 => Swizzle(l & 0xff),
        _ => return None,
    };
    Some(TextureDesc {
        dimension,
        width: u32::try_from(desc.width).ok()?,
        height: desc.height,
        depth_or_array: u32::from(desc.depth_or_array_size),
        mips: u32::from(desc.mip_levels),
        format: desc.format,
        samples: desc.sample_count.max(1),
        swizzle,
    })
}

/// Zeroed host memory standing in for GPU memory.
pub(crate) struct Memory {
    ptr: NonNull<u8>,
    layout: Layout,
    /// Set when the memory came from the title's allocator, with these
    /// allocation attributes (it goes back there).
    attributes: Option<u64>,
}

pub type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
pub type FreeRoutine = extern "system" fn(*mut c_void, u64);
static ALLOCATOR: std::sync::OnceLock<(AllocRoutine, FreeRoutine)> = std::sync::OnceLock::new();

/// Committed resources get their memory from the title's general
/// allocator, as on the console, where titles hook it to place graphics
/// memory themselves (the title places its back buffers in a
/// block of its own and checks they fill it). The runtime names it before
/// the device exists.
pub fn use_allocator(alloc: AllocRoutine, free: FreeRoutine) {
    let _ = ALLOCATOR.set((alloc, free));
}

/// Allocation attributes for resource memory: allocator id, page size
/// (bits 14-15: 2 MiB pages from 2 MiB up, else 64 KiB), alignment as log2
/// (bits 24-28) and memory type (bits 29-32: write-combined for GPU-only
/// heaps, cacheable for the CPU-visible ones).
/// shortcut: the console runtime's own choice of page size and memory type
/// is not known; this is the plausible one.
fn resource_attributes(info: AllocationInfo, heap_kind: u32) -> u64 {
    const GRAPHICS_ALLOCATOR: u64 = 128 << 16;
    const DEFAULT_HEAP: u32 = 1;
    let pages: u64 = if info.size >= 2 << 20 { 2 } else { 1 };
    let memory: u64 = if heap_kind == DEFAULT_HEAP { 1 } else { 3 };
    let alignment = u64::from(info.alignment.max(1).trailing_zeros());
    GRAPHICS_ALLOCATOR | pages << 14 | alignment << 24 | memory << 29
}

impl Memory {
    /// A committed resource's memory: from the title's allocator if the
    /// runtime named one, else our own; zeroed either way.
    fn for_resource(info: AllocationInfo, heap_kind: u32) -> Result<Memory, HRESULT> {
        let Some(&(alloc, _)) = ALLOCATOR.get() else {
            return Memory::new(info);
        };
        let layout = Layout::from_size_align(info.size as usize, info.alignment as usize)
            .map_err(|_| E_INVALIDARG)?;
        let attributes = resource_attributes(info, heap_kind);
        let ptr =
            NonNull::new(alloc(layout.size(), attributes).cast::<u8>()).ok_or(E_OUTOFMEMORY)?;
        // SAFETY: the allocator handed out `size` bytes.
        unsafe { ptr.as_ptr().write_bytes(0, layout.size()) };
        Ok(Memory {
            ptr,
            layout,
            attributes: Some(attributes),
        })
    }

    /// `size` zeroed bytes aligned to `alignment` (a power of two).
    pub(crate) fn zeroed(size: u64, alignment: u64) -> Result<Memory, HRESULT> {
        Memory::new(AllocationInfo { size, alignment })
    }

    pub(crate) fn address(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    fn new(info: AllocationInfo) -> Result<Memory, HRESULT> {
        let layout = usize::try_from(info.size)
            .ok()
            .zip(usize::try_from(info.alignment).ok())
            .filter(|&(size, _)| size > 0)
            .and_then(|(size, align)| Layout::from_size_align(size, align).ok())
            .ok_or(E_INVALIDARG)?;
        // SAFETY: the size is non-zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or(E_OUTOFMEMORY)?;
        // The big ones are named in the log: the memory line counts our own
        // allocations by size, and these are the title's memory given out
        // of ours (a heap it made through the device, a descriptor heap).
        if info.size >= 32 << 20 {
            tracing::debug!(mb = info.size >> 20, at = ?ptr, "memory for the title from our allocator (a heap or a descriptor heap)");
        }
        Ok(Memory {
            ptr,
            layout,
            attributes: None,
        })
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match (self.attributes, ALLOCATOR.get()) {
            (Some(attributes), Some(&(_, free))) => free(self.ptr.as_ptr().cast(), attributes),
            // SAFETY: allocated in `new` with this layout.
            _ => unsafe { dealloc(self.ptr.as_ptr(), self.layout) },
        }
    }
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: HeapDesc,
    memory: Memory,
}

pub(crate) extern "system" fn create_heap(
    _: This,
    desc: *const HeapDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(
        size = desc.size,
        kind = desc.properties.kind,
        flags = format_args!("{:#x}", desc.flags),
        "heaps: the title makes one"
    );
    if desc.alignment != 0 && !desc.alignment.is_power_of_two() {
        return E_INVALIDARG;
    }
    let info = AllocationInfo {
        size: desc.size,
        alignment: desc.alignment.max(KIB_64),
    };
    let memory = match Memory::new(info) {
        Ok(memory) => memory,
        Err(hr) => return hr,
    };
    let heap = Box::new(Heap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        memory,
    });
    object::hand_out(HEAP, heap, iid, &HEAP_IIDS, out)
}

extern "system" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(HEAP, iid, object::is(iid, &HEAP_IIDS).then_some(this), out)
}
extern "system" fn heap_release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}
extern "system" fn heap_desc(this: This, out: *mut HeapDesc) {
    if !out.is_null() {
        // SAFETY: `this` is a heap; the title passes room for a description.
        unsafe { out.write((*this.cast::<Heap>()).desc) };
    }
}

/// A resource's memory: its own, or a range of a heap it holds a reference
/// to.
enum Backing {
    Committed(Memory),
    Placed {
        heap: This,
        offset: u64,
    },
    /// Memory the title mapped itself, at this address.
    Address(*mut u8),
    /// No memory: an object at a loaded handle (`crate::mips`), whose
    /// texture is the handle's ([`create_at_address`]). The handle stands
    /// where an address would be.
    Handle(u64),
}

impl Drop for Backing {
    fn drop(&mut self) {
        if let Backing::Placed { heap, .. } = *self {
            heap_release(heap);
        }
    }
}

#[repr(C)]
struct Resource {
    object: Object,
    // Stable for the backing's lifetime, including the heap reference it owns.
    address: *mut u8,
    desc: ResourceDesc,
    heap: HeapProperties,
    heap_flags: u32,
    backing: Backing,
    /// Textures also live on the host GPU (decision 0007); buffers do not
    /// yet. With, for a depth texture the title also writes as unordered
    /// access, the colour texture shaders write instead ([`Twin`]).
    host: Hosted,
}

/// A title texture's host copy and the state it is in. The title's barriers
/// name console states (looser than the host's), so we transition from this
/// one. Lists that use the texture hold it until they are reset: the title
/// may release a resource whose commands it recorded but not yet submitted
/// (console memory outlives the object; a host texture must outlive the
/// lists that name it).
pub(crate) struct HostTexture {
    pub(crate) texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    /// For a title texture's host copy: the layout the title's barriers in
    /// the lists submitted so far left each subresource in, as the host
    /// has it (`crate::barriers`; applied as each list is submitted,
    /// `HostList::layouts_submitted`, under the submission lock). What the
    /// layer records of its own on the texture at a submission brackets
    /// from it (`crate::barriers::bracket`).
    layouts: std::sync::Mutex<Layouts>,
    /// The look (`crate::coldtargets`) it was last used in
    /// ([`HostTexture::layouts_used`]; 0: never), and whether its memory was
    /// evicted since. Both change under the layouts' lock.
    named: std::sync::atomic::AtomicU32,
    away: std::sync::atomic::AtomicBool,
    /// Its mips, array slices (one for a volume) and planes.
    shape: [u32; 3],
    /// The bytes the host gives it.
    bytes: u64,
    /// The host texture's resource flags, as made (a description never
    /// changes): what the list's moves and [`HostTexture::title_written`]
    /// read in place of asking the texture (`GetDesc`) at every use.
    flags: u32,
    /// Actual format, including typeless copies and driver-specific stand-ins.
    format: u32,
    /// Whether its contents come from title memory ([`fills`]), for the
    /// memory line ([`census`]).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    filled: bool,
    /// Its contents went up at one of the title's events (`crate::texevents`,
    /// the video write-back) since it was made.
    fed: std::sync::atomic::AtomicBool,
    /// Diagnostics: a list recorded it in a write state since its last
    /// upload at a lock of a texture the host writes (`crate::texevents`
    /// `lock_written`; set in `HostList::uses`).
    #[cfg(feature = "diagnostics")]
    list_wrote: std::sync::atomic::AtomicBool,
    /// The formats outside its family it was made castable to
    /// (`crate::formatviews`): views in them are made of it
    /// (`crate::descriptor::host` `fits`). Empty for most.
    casts: Box<[u32]>,
    /// A view in one of [`HostTexture::casts`] was made of it
    /// ([`cast_at`]): counted while it lives.
    cast_viewed: std::sync::atomic::AtomicBool,
    /// For a texture of the layer's own, which no barrier of the title's
    /// is passed to: the legacy state it is in whenever no command of a
    /// list is using it otherwise. A list that needs another state for a
    /// use moves it there and back before it closes
    /// (`HostList::own_use`), so every list finds it there with no word
    /// from another. A depth texture's twins (unordered access), and the
    /// texture of a loaded handle (`crate::mips`) whose object this is
    /// ([`HostTexture::at_handle`]: the state its uploads' drains leave it
    /// in, which holds the views' reads and the copies out of it). None
    /// for a title texture's host copy.
    rest: Option<u32>,
    /// The last subresource-0 layout a barrier recorded in any list left
    /// it in, submitted or not: only kept while raw reflections are armed
    /// (`crate::rrraw`, [`HostTexture::recorded_layout0`]).
    recorded_layout0: std::sync::atomic::AtomicU32,
    /// It lies in the alias pool's heap (`crate::poolheap::pooled`).
    pooled: bool,
    /// True when S3 fast-clear added `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET`
    /// to a title UAV-only alias-pool texture so discard-zero uses ROP
    /// fast-clear (`Taken::Cleared`) instead of `CopyTextureRegion`.
    s3_upgraded_rtv: bool,
    /// Kept disabled (see `take_known_zero_at_birth`, LMB v0.8.0 P1-1):
    /// recording-time elision is unsafe under out-of-order command list
    /// submission, list re-execution, and DISCARD color-compression invalidation.
    known_zero_at_birth: std::sync::atomic::AtomicBool,
    /// Cached sample count from `GetDesc()` at creation.
    samples: u32,
    /// Immutable host resource description captured once in [`HostTexture::new`]
    /// so discard-zeroing never re-queries `ID3D12Resource::GetDesc` per frame.
    desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    /// Pre-resolved concrete RTV format for zero-clears (`None` when ineligible).
    clear_format: Option<u32>,
    /// The color in the title's creation clear value, when supplied.
    clear_color: Option<[f32; 4]>,
    /// Lazy per-resource `GetCopyableFootprints` table for `DISCARD_ZERO` copies.
    zero_copy: std::sync::OnceLock<Option<ZeroCopyPlan>>,
    /// Lazy persistent non-shader-visible CPU RTV handles for `DISCARD_ZERO` clears.
    zero_rtvs: std::sync::OnceLock<Option<CachedRtvViews>>,
    /// Frame throttle tag when `DISCARD_RTV_ARENA` cannot grow transiently.
    zero_rtvs_failed: std::sync::atomic::AtomicU64,
}

#[derive(Clone, Copy)]
pub(crate) struct ZeroCopySubresource {
    pub(crate) footprint: windows::Win32::Graphics::Direct3D12::D3D12_SUBRESOURCE_FOOTPRINT,
    pub(crate) num_rows: u32,
    pub(crate) row_bytes: u64,
}

pub(crate) struct ZeroCopyPlan {
    pub(crate) mips: u32,
    pub(crate) array_size: u32,
    pub(crate) planes: u32,
    pub(crate) subs: Box<[ZeroCopySubresource]>,
}

pub(crate) struct CachedRtvViews {
    mips: u32,
    slices: u32,
    handles: Box<[usize]>,
}

impl CachedRtvViews {
    pub(crate) fn handle(
        &self,
        mip: u32,
        slice: u32,
    ) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE> {
        if mip >= self.mips || slice >= self.slices {
            return None;
        }
        let idx = mip.checked_add(slice.checked_mul(self.mips)?)? as usize;
        self.handles
            .get(idx)
            .map(|&ptr| windows::Win32::Graphics::Direct3D12::D3D12_CPU_DESCRIPTOR_HANDLE { ptr })
    }
}

impl Drop for CachedRtvViews {
    fn drop(&mut self) {
        if !self.handles.is_empty() {
            DISCARD_RTV_ARENA
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .release(&self.handles);
        }
    }
}

#[derive(Default)]
struct DiscardRtvArena {
    device_raw: usize,
    step: usize,
    _heaps: Vec<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap>,
    free: Vec<usize>,
}

impl DiscardRtvArena {
    fn alloc(
        &mut self,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        count: usize,
    ) -> Option<Box<[usize]>> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, ID3D12DescriptorHeap,
        };
        use windows::core::Interface;
        if count == 0 {
            return Some(Box::default());
        }
        let raw = device.as_raw() as usize;
        if self.device_raw == 0 {
            // SAFETY: plain query on a live device.
            let step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) } as usize;
            if step == 0 {
                return None;
            }
            self.device_raw = raw;
            self.step = step;
        } else if self.device_raw != raw || self.step == 0 {
            return None;
        }
        while self.free.len() < count {
            let slab = (count - self.free.len()).max(256);
            let Ok(num) = u32::try_from(slab) else {
                return None;
            };
            // SAFETY: non-shader-visible CPU RTV heap creation on our live device.
            let heap = unsafe {
                device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: num,
                    ..Default::default()
                })
            }
            .ok()?;
            // SAFETY: plain query on the newly created heap.
            let base = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
            self.free.reserve(slab);
            for slot in (0..slab).rev() {
                self.free.push(base + slot * self.step);
            }
            self._heaps.push(heap);
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.free.pop()?);
        }
        Some(out.into_boxed_slice())
    }

    fn release(&mut self, slots: &[usize]) {
        self.free.extend_from_slice(slots);
    }
}

static DISCARD_RTV_ARENA: std::sync::Mutex<DiscardRtvArena> = std::sync::Mutex::new(DiscardRtvArena {
    device_raw: 0,
    step: 0,
    _heaps: Vec::new(),
    free: Vec::new(),
});

/// The layouts of a host texture's subresources ([`HostTexture::layouts`]):
/// one for all, or one each (by subresource index: mip, then slice, then
/// plane) once the title named some apart.
struct Layouts {
    all: u32,
    each: Vec<u32>,
}

impl Layouts {
    /// All of it in no layout.
    fn unlaid(&self) -> bool {
        self.each.is_empty() && self.all == crate::barriers::LAYOUT_UNDEFINED
    }
}

/// What a title texture has on the host: its host copy and, for a depth
/// texture shaders also write, the colour twin.
pub(crate) type Made = (std::sync::Arc<HostTexture>, Option<std::sync::Arc<Twin>>);

/// A title texture's host side. The host copy is made when something first
/// uses the texture, not when the title creates it: the title
/// had created 3,871 textures (9.2 GB on the host) before its world's first
/// frame, of which a frame's lists name some hundreds, on a card
/// with 12 GB. A title texture is memory the title has either way; its host
/// copy is the card's.
struct Hosted {
    /// The host copy (and twin) once made (write-once; lock-free reads).
    /// Taken out again only when the title releases the resource.
    made: std::sync::OnceLock<Made>,
    /// The same host copy with the colour twin, of a depth texture whose twin
    /// was made after it ([`make_twin`]). `made` stays as it is, readers have
    /// borrowed it; [`Hosted::pair`] is the one that counts.
    twinned: std::sync::OnceLock<Made>,
    /// A depth texture with unordered access whose colour twin could not be
    /// made ([`twin_texture`]): not tried again.
    twinless: std::sync::atomic::AtomicBool,
    /// Serializes one-time creation of `made` (never acquired on hot steady-state reads).
    make_lock: std::sync::Mutex<()>,
    /// The layout (a `D3D12_BARRIER_LAYOUT`; for a creation with a legacy
    /// state, the layout of that state) and clear value the title created
    /// the texture with; the layout it took it to since, if that was only
    /// noted ([`moved_unmade`]). The host copy is made in it.
    layout: std::sync::atomic::AtomicU32,
    /// The frame the title created the texture in.
    created: u64,
    clear: Option<[u32; 5]>,
    /// The host refused to make it: not tried again.
    refused: std::sync::atomic::AtomicBool,
    /// A texture of [`PLACED_TEXTURES`].
    placed: std::sync::atomic::AtomicBool,
    /// Its contents come from the title's events (`crate::texevents`). Its
    /// host copy is filled whole from title memory when it is made (the
    /// last event left the memory as it is) and again at each event (an
    /// Unmap after a write lock, the video write-back).
    /// Set at the creation of a texture object the title fills, and for a
    /// texture [`texture_at`] makes for views placed at such an object's
    /// memory.
    evented: std::sync::atomic::AtomicBool,
    /// The host wrote it by a copy or resolve (`crate::texture::host_written`):
    /// its contents are on the host, not in title memory.
    host_written: std::sync::atomic::AtomicBool,
    /// The title wrote it by a lock although its contents are the host's
    /// (its flags, or `host_written`): from that Unmap on its lock writes
    /// are its content events (`crate::texevents` `lock_written`), and a host
    /// copy made after one is filled from its memory. It stays the host's
    /// otherwise.
    locked: std::sync::atomic::AtomicBool,
    /// The formats the title's own castable list names (device 0x3f8,
    /// [`create_committed3`]): its host copy is made castable to them too
    /// (`crate::formatviews`).
    casts: Box<[u32]>,
}

#[cfg(test)]
mod placed_mip_tests;

#[cfg(test)]
mod twin_ledger_tests {
    use super::*;
    use crate::pipeline::replaced::Stores;

    #[test]
    fn only_copies_that_always_run_prove_a_pair_in_sync() {
        let whole = crate::barriers::WHOLE;
        let mip = [1, 1, 0, 1, 0, 1];
        let flat = [3, 0, 0, 0, 0, 0];
        // One plane: any range is copied directly.
        for sub in [whole, mip, flat] {
            assert!(copies_keep_pair(false, sub));
        }
        // A stencil plane copied through a buffer: whole textures only (a
        // range may not be copied at all, `LARP_PLANE_RANGES`).
        assert!(copies_keep_pair(true, whole));
        assert!(!copies_keep_pair(true, mip));
        assert!(!copies_keep_pair(true, flat));
    }

    #[test]
    fn only_dispatches_storing_no_image_keep_twins() {
        let on = crate::perf_flags::store_provenance();
        assert_eq!(dispatch_keeps_twins(Stores::ReadOnly), on);
        assert_eq!(dispatch_keeps_twins(Stores::Buffer), on);
        assert!(!dispatch_keeps_twins(Stores::Image));
        assert!(!dispatch_keeps_twins(Stores::Mixed));
    }
}
