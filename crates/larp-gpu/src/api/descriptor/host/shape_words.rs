//! Strides, shifts and shapes the shaders read beside the heap.

use super::*;

impl HeldViewKind {
    pub(crate) fn resolve<T>(view: &View, made: Option<T>, fallback: impl FnOnce() -> T) -> (Self, T) {
        match made {
            Some(descriptor) => (Self::Made, descriptor),
            None if super::super::stage::of_nothing(view) || matches!(view, View::Constant(0, _) | View::Constant(_, 0)) => {
                (Self::DescribedNull, fallback())
            }
            None => (Self::Placeholder, fallback()),
        }
    }
}

/// An untyped buffer view (`first`, `count` elements of `element` bytes,
/// `offset` bytes into its host copy: a structured view and its stride, or
/// the title's raw view and 4) as a raw view: its first dword, its dwords,
/// and the bytes (0, 4, 8 or 12) by which it begins before the view's own.
/// Translated shaders read every untyped buffer through raw handles, at
/// `element * stride + offset` for a structured access (the stride from
/// the used-resource entry, or from the table by heap slot for a buffer
/// picked by index), and D3D12 leaves a raw read through a structured view
/// undefined. A raw view must begin on 16 bytes of its buffer
/// (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`); the console's untyped views begin
/// on any dword (the instance culling's index lists begin on 4). So the raw
/// view begins
/// on the 16 bytes at or below the view's start, with as many more dwords,
/// and the shader adds that shift to every byte offset through the slot and
/// takes it from the sizes it reports (`larp_shader::emit::SLOT_SHIFTS`,
/// [`HostHeap::set_shift`]): it reads the view's own bytes, and the ones
/// before them are outside it. `None` where the bytes do not start on 4 or
/// are not whole dwords. A view of no elements has no dwords (and is
/// refused: left null, as the console's descriptor of no records reads
/// nothing).
pub(super) fn raw_window(offset: u64, first: u64, count: u32, element: u32) -> Option<(u64, u32, u32)> {
    if element == 0 {
        return None;
    }
    let start = first.checked_mul(u64::from(element))?.checked_add(offset)?;
    let bytes = u64::from(count) * u64::from(element);
    if !start.is_multiple_of(4) || !bytes.is_multiple_of(4) {
        return None;
    }
    let shift = start % 16;
    let dwords = if bytes == 0 { 0 } else { u32::try_from((shift + bytes) / 4).ok()? };
    Some(((start - shift) / 4, dwords, shift as u32))
}

/// A view heap's table of element strides ([`HostHeap::note_buffer_with`]):
/// the dwords shaders read, mapped in write-combined memory, and a RAM shadow
/// of what each slot holds so unchanged values never store to WC memory and
/// stall the next locked instruction (even when `LARP_OPT_VIEW_MIRROR=0`).
pub(crate) struct Strides<B = ID3D12Resource> {
    pub(super) buffer: B,
    pub(super) card: *mut u32,
    pub(super) held: Box<[std::sync::atomic::AtomicU32]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Strides` lives; a slot's
// dword has one writer at a time (under `HostHeap::made.lock(index)`).
unsafe impl Send for Strides<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Strides<ID3D12Resource> {}

impl<B> Strides<B> {
    #[cfg(test)]
    pub(in crate::api::descriptor) fn held_for_test(&self, index: u32) -> u32 {
        self.held[index as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn with_len(buffer: B, card: *mut u32, len: usize) -> Self {
        let held = (0..len).map(|_| std::sync::atomic::AtomicU32::new(0)).collect();
        Self { buffer, card, held }
    }
}

/// Writes `value` for slot `index` into `strides`'s write-combined mapping
/// only when its RAM shadow (`mirror` when active, else `strides.held`) differs.
/// Returns `true` if a WC store was issued.
#[inline]
pub(in crate::api::descriptor) fn write_stride_with<B>(
    strides: Option<&Strides<B>>,
    mirror: Option<&crate::renderopt::Mirror>,
    index: u32,
    value: u32,
) -> bool {
    let Some(strides) = strides else {
        return false;
    };
    if let Some(mirror) = mirror {
        if index >= larp_shader::emit::SLOT_STRIDES_COUNT || !mirror.stride_changes(index, value) {
            return false;
        }
        // SAFETY: inside the mapping; shaders read it while we write (a dword,
        // either value is one the slot had).
        unsafe { strides.card.add(index as usize).write_volatile(value) };
        return true;
    }
    write_stride(Some(strides), index, value)
}

/// Writes `value` for slot `index` into `strides`'s write-combined mapping
/// only when its RAM shadow differs. Returns `true` if a WC store was issued.
#[inline]
pub(in crate::api::descriptor) fn write_stride<B>(strides: Option<&Strides<B>>, index: u32, value: u32) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((strides, held)) = strides.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return false;
    };
    if held.load(Relaxed) == value {
        return false;
    }
    held.store(value, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a dword,
    // either value is one the slot had).
    unsafe { strides.card.add(index as usize).write_volatile(value) };
    true
}

/// A view heap's table of raw view shifts ([`HostHeap::set_shift`]): the
/// dwords shaders read, mapped, and what each of them holds, in memory of
/// ours.
///
/// The mapping is write-combined (the card's memory over the bus, or an
/// upload buffer). A store to it stays in the processor's write-combining
/// buffer, and the next locked instruction waits until that buffer has gone
/// out: the unlock of the lock its maker holds, at every view made. So a
/// dword is stored only when its slot's shift changes, and the table is
/// never read back.
pub(crate) struct Shifts<B = ID3D12Resource> {
    /// Backing resource owning the mapped memory at `card`, kept alive for as
    /// long as any `Arc<Shifts>` (including `stage::REGION`) exists (larp #5488).
    pub(super) buffer: B,
    pub(super) card: *mut u32,
    /// The shift each dword holds (0, 4, 8 or 12: `raw_window`).
    pub(super) held: Box<[std::sync::atomic::AtomicU8]>,
    /// Encoded DXIL SRV/UAV shape currently stored in each slot, for O(1)
    /// Tier-3 descriptor-table verification.
    pub(super) shape: Box<[std::sync::atomic::AtomicU8]>,
}
// SAFETY: `buffer` owns the mapping for as long as `Shifts` lives; a slot's
// dword has one writer at a time ([`write_shift`]).
unsafe impl Send for Shifts<ID3D12Resource> {}
// SAFETY: as above.
unsafe impl Sync for Shifts<ID3D12Resource> {}

/// Shifts stored to a table, and those its slot held already (diagnostics
/// builds).
#[cfg(feature = "diagnostics")]
pub(super) static SHIFTS_SET: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl<B> Shifts<B> {
    #[cfg(test)]
    pub(in crate::api::descriptor) fn held_for_test(&self, index: u32) -> u8 {
        self.held[index as usize].load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Over the table mapped at `card`, kept alive by `buffer`:
    /// `SLOT_STRIDES_COUNT` dwords of zero.
    pub(super) fn new(buffer: B, card: *mut u32) -> Self {
        let held = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        let shape = (0..larp_shader::emit::SLOT_STRIDES_COUNT).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
        Self { buffer, card, held, shape }
    }
}

/// CPU handles are valid for the lifetime of the owning heap. Staging keeps
/// its own COM reference alongside the visible heap and the shift table.
#[derive(Clone)]
pub(in crate::api::descriptor) struct ViewShadow {
    pub(super) _heap: ID3D12DescriptorHeap,
    pub(super) cpu: usize,
    pub(super) step: usize,
}

impl ViewShadow {
    pub(super) fn for_heap(
        sampler: bool,
        step: u32,
        create: impl FnOnce() -> windows::core::Result<ID3D12DescriptorHeap>,
    ) -> windows::core::Result<Option<Self>> {
        if sampler {
            return Ok(None);
        }
        let heap = create()?;
        // SAFETY: the returned shadow owns this CPU-only heap.
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        Ok(Some(Self { _heap: heap, cpu, step: step as usize }))
    }

    pub(super) fn at(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + index as usize * self.step }
    }
}

#[derive(Clone, Copy)]
pub(in crate::api::descriptor) struct StagedTarget<'a> {
    pub visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub shadow: &'a ViewShadow,
    pub index: u32,
    pub shifts: Option<&'a Shifts>,
}

impl StagedTarget<'_> {
    pub(super) fn publish(self, shape: u8) {
        publish_view_descriptor(self.visible, self.shadow.at(self.index));
        write_slot_shape(self.shifts, self.index, shape);
    }
}

/// Creates a raw SRV at the CPU-only `shadow` and publishes it to
/// `visible`, or (no shadow) straight at `visible` (VODKA v0.7.7).
#[inline]
pub(super) fn write_raw_srv(
    visible: D3D12_CPU_DESCRIPTOR_HANDLE,
    shadow: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE),
    publish: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE),
) {
    create(shadow.unwrap_or(visible));
    if let Some(src) = shadow {
        publish(visible, src);
    }
}

/// Copies one CBV/SRV/UAV descriptor from a CPU-only shadow heap to a
/// shader-visible heap slot (spec-legal CPU->GPU copy).
#[inline]
pub(in crate::api::descriptor) fn publish_view_descriptor(
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    src: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let Some(host) = host() else { return };
    // SAFETY: `src` is a live non-shader-visible view slot and `dst` is a live view slot.
    unsafe {
        host.device
            .CopyDescriptorsSimple(1, dst, src, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
}

/// Records the encoded DXIL SRV/UAV shape currently held at host slot `index`.
#[inline]
pub(in crate::api::descriptor) fn write_slot_shape<B>(shifts: Option<&Shifts<B>>, index: u32, shape: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(cell) = shifts.and_then(|s| s.shape.get(index as usize))
        && cell.load(Relaxed) != shape
    {
        cell.store(shape, Relaxed);
    }
}

/// Encodes a D3D12 SRV's `(ViewDimension, Format)` into the DXIL shape byte
/// (`1,2,4,5,6,7,10,11`; `0` if unsupported).
pub(super) fn srv_desc_shape(desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>, texture: Option<&ID3D12Resource>) -> u8 {
    let (dim, _fmt, raw_buf) = if let Some(d) = desc {
        let raw_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            d.Format == DXGI_FORMAT_R32_TYPELESS && b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0
        };
        let typed_buf = d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && {
            // SAFETY: ViewDimension == BUFFER.
            let b = unsafe { d.Anonymous.Buffer };
            b.StructureByteStride == 0
        };
        if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && !raw_buf && !typed_buf {
            return 0;
        }
        let fmt = if d.Format == DXGI_FORMAT_UNKNOWN {
            // SAFETY: live texture when Some.
            texture.map_or(d.Format, |t| unsafe { t.GetDesc() }.Format)
        } else {
            d.Format
        };
        (d.ViewDimension, fmt, raw_buf)
    } else if let Some(t) = texture {
        // SAFETY: live texture.
        let rd = unsafe { t.GetDesc() };
        let dim = match rd.Dimension {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE1DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE1D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => {
                if rd.SampleDesc.Count > 1 {
                    return 0;
                }
                if rd.DepthOrArraySize > 1 {
                    D3D12_SRV_DIMENSION_TEXTURE2DARRAY
                } else {
                    D3D12_SRV_DIMENSION_TEXTURE2D
                }
            }
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_SRV_DIMENSION_TEXTURE3D,
            _ => return 0,
        };
        (dim, rd.Format, false)
    } else {
        return 0;
    };
    if raw_buf {
        return 11;
    }
    match dim {
        D3D12_SRV_DIMENSION_TEXTURE1D => 1,
        D3D12_SRV_DIMENSION_TEXTURE2D => 2,
        D3D12_SRV_DIMENSION_TEXTURE3D => 4,
        D3D12_SRV_DIMENSION_TEXTURECUBE => 5,
        D3D12_SRV_DIMENSION_TEXTURE1DARRAY => 6,
        D3D12_SRV_DIMENSION_TEXTURE2DARRAY => 7,
        D3D12_SRV_DIMENSION_BUFFER => 10,
        _ => 0,
    }
}

/// What marks a slot's recorded shape ([`HostHeap::slot_shape`]) as an
/// unordered access view: the bit, with the DXIL shape (`1,2,4,6,7,10,11`)
/// below it.
pub(crate) const UAV_SHAPE: u8 = 0x40;

pub(super) fn uav_desc_shape(desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>, texture: &ID3D12Resource) -> u8 {
    let dim = match desc {
        Some(d) => d.ViewDimension,
        None => {
            // SAFETY: a live texture.
            let rd = unsafe { texture.GetDesc() };
            let array = rd.DepthOrArraySize > 1;
            match rd.Dimension {
                D3D12_RESOURCE_DIMENSION_TEXTURE1D if array => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_UAV_DIMENSION_TEXTURE1D,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if rd.SampleDesc.Count > 1 => return 0,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D if array => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_UAV_DIMENSION_TEXTURE2D,
                D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_UAV_DIMENSION_TEXTURE3D,
                _ => return 0,
            }
        }
    };
    uav_dimension_shape(dim)
}

pub(crate) fn uav_dimension_shape(dim: D3D12_UAV_DIMENSION) -> u8 {
    UAV_SHAPE
        | match dim {
            D3D12_UAV_DIMENSION_TEXTURE1D => 1,
            D3D12_UAV_DIMENSION_TEXTURE2D => 2,
            D3D12_UAV_DIMENSION_TEXTURE3D => 4,
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => 6,
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => 7,
            _ => return 0,
        }
}

pub(crate) fn shape_uav_dimension(shape: u8) -> D3D12_UAV_DIMENSION {
    match shape & 0x3F {
        1 => D3D12_UAV_DIMENSION_TEXTURE1D,
        4 => D3D12_UAV_DIMENSION_TEXTURE3D,
        6 => D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
        7 => D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        _ => D3D12_UAV_DIMENSION_TEXTURE2D,
    }
}

// Shrink reservations before single-slot requests can fragment the last
// available bundle runs. Never move the boundary of the guest view heap.
pub(super) fn batch_size(min: u32, preferred: u32, free: u32, capacity: u32) -> u32 {
    // A 48-slot promoted bundle cannot share a 64-slot batch with its
    // successor. Avoid stranding the tail until that list retires.
    if min > preferred / 2 || free <= capacity / 4 {
        min
    } else if free <= capacity / 2 {
        min.max(preferred / 2)
    } else {
        min.max(preferred)
    }
}

/// Host slot `index` of the heap whose table is `shifts` (none: no table)
/// holds a view that begins `shift` bytes early ([`HostHeap::set_shift`]).
/// By the slot's one maker at a time: the thread a staging slot is with, a
/// list's own slot, the title's writer of a slot of its heap.
pub(in crate::api::descriptor) fn write_shift<B>(shifts: Option<&Shifts<B>>, index: u32, shift: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some((shifts, held)) = shifts.and_then(|s| Some((s, s.held.get(index as usize)?))) else {
        return;
    };
    // (A shift past a byte never equals what is held, and is stored.)
    let same = u32::from(held.load(Relaxed)) == shift;
    #[cfg(feature = "diagnostics")]
    SHIFTS_SET[usize::from(same)].fetch_add(1, Relaxed);
    if same {
        return;
    }
    held.store(shift as u8, Relaxed);
    // SAFETY: inside the mapping; shaders read it while we write (a
    // dword, written with the slot's descriptor, which they read at the
    // same time likewise).
    unsafe { shifts.card.add(index as usize).write_volatile(shift) };
}

/// The report's line (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(in crate::api::descriptor) fn shifts_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [stored, same] = [0, 1].map(|i| SHIFTS_SET[i].swap(0, Relaxed) as f64 / frames);
    tracing::debug!(
        "  raw view shifts per frame: {stored:.0} stored to the heap's table, {same:.0} left as the slot's shift was already"
    );
}

/// Whether the host accepts a buffer view with these fields of a buffer of
/// `width` bytes. It removes the device for one it does not (view creation
/// returns nothing), and the console is laxer: the title's heap holds
/// views past their memory's end, of no elements, of typeless formats
/// without the raw flag, with strides the host has no structured buffers
/// for. Since every buffer view of the heap is made for shaders that pick
/// them by index, one such view ended the run.
pub(super) fn buffer_view_ok(
    format: DXGI_FORMAT,
    first: u64,
    count: u32,
    stride: u32,
    raw: bool,
    width: u64,
    uav: bool,
) -> bool {
    use crate::resource::family;
    let f = format.0 as u32;
    let element = if raw {
        // raw: R32 typeless, counted in dwords, starting on 16 bytes
        if format != DXGI_FORMAT_R32_TYPELESS || stride != 0 || !first.is_multiple_of(4) {
            return false;
        }
        4
    } else if stride > 0 {
        // structured: no format, a stride the host takes
        if format != DXGI_FORMAT_UNKNOWN || stride > 2048 || !stride.is_multiple_of(4) {
            return false;
        }
        u64::from(stride)
    } else {
        // typed: a format with a size that is not typeless
        let typeless = family(f) == f && family(f + 1) == f;
        match crate::resource::element(f) {
            Some((bytes, 1)) if f != 0 && !typeless && bytes > 0 => bytes,
            _ => return false,
        }
    };
    count > 0
        && first
            .checked_add(u64::from(count))
            .and_then(|end| end.checked_mul(element))
            .is_some_and(|end| end <= width)
        && (raw || stride > 0 || {
            let required = if uav {
                D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW
            } else {
                D3D12_FORMAT_SUPPORT1_BUFFER
            };
            format_support(format).contains(required)
        })
}

/// How many of `count` elements of `element` bytes from `first` on lie in
/// `width` bytes: the console lets a view reach past its buffer's end, the
/// host refuses one (and the slot was left null: every read of it zero). A
/// view with no element inside keeps its count (and is refused).
/// Bytes a typed buffer view reaches past the last element the title gave
/// it, within its host copy ([`elements_inside`] still bounds it there; owned
/// copies are whole 64 KiB; larp #5522 — fixes stale fog/cloud tiles in open sky).
pub(crate) const VIEW_SLACK: u64 = 4096;

/// `count` elements of `element` bytes, and [`VIEW_SLACK`] bytes more.
pub(super) fn with_slack(count: u32, element: u64) -> u32 {
    if element == 0 || count == 0 {
        return count;
    }
    count.saturating_add(u32::try_from(VIEW_SLACK / element).unwrap_or(0))
}

pub(super) fn elements_inside(first: u64, count: u32, element: u64, width: u64) -> u32 {
    let room = (width / element.max(1)).saturating_sub(first);
    match u32::try_from(room) {
        Ok(0) | Err(_) => count,
        Ok(room) => count.min(room),
    }
}

/// Diagnostics: a buffer view left null, and why (one of [`buffer_null`],
/// named as `crate::nullviews` names it). Told at each doubling of the
/// distinct views of a kind.
pub(super) fn left_null(_why: u8, _unordered: bool, _address: u64, _len: u64, _element: u64, _first: u64) {
    #[cfg(feature = "diagnostics")]
    {
        type Seen = std::collections::BTreeMap<(u8, bool, u64), std::collections::HashSet<(u64, u64)>>;
        static SEEN: Mutex<Seen> = Mutex::new(Seen::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let views = seen.entry((_why, _unordered, _element)).or_default();
        if views.insert((_address, _len)) && views.len().is_power_of_two() {
            tracing::warn!(
                views = views.len(),
                unordered = _unordered,
                element = _element,
                first = _first,
                len = _len,
                address = format_args!("{_address:#x}"),
                "buffer views left null: {}",
                crate::nullviews::name(_why)
            );
        }
    }
}

/// Why a buffer view's host slot reads nothing, as `crate::nullviews`
/// counts it (its names there): no host copy of its memory; a typed view
/// not on an element of its copy, the copy a buffer of its own; the same
/// in the fed heap, with no buffer of those bytes on the
/// element's grid (`crate::shadow::Shadow::on_element`); a typeless typed view of channels under
/// 32 bits; no element; no element inside the copy; a raw view the host
/// refuses; another view the host refuses (format, stride); unordered
/// access to a copy shaders cannot write. Then two that are not made by
/// [`make`]: a structured view made structured as its bytes do not start
/// on 16 of its copy, which is not null but read through raw handles
/// (`crate::nullviews::MISMATCH`); a root view not on 16 bytes whose
/// program adds no bias to its offsets (`crate::draw`, root SRVs).
pub(crate) mod buffer_null {
    pub(crate) const NO_COPY: u8 = 10;
    pub(crate) const OFF_ELEMENT: u8 = 11;
    pub(crate) const OFF_ELEMENT_NO_ALIAS: u8 = 12;
    pub(crate) const TYPELESS: u8 = 13;
    pub(crate) const NO_ELEMENTS: u8 = 14;
    pub(crate) const PAST_END: u8 = 15;
    pub(crate) const RAW_REFUSED: u8 = 16;
    pub(crate) const REFUSED: u8 = 17;
    pub(crate) const NOT_WRITABLE: u8 = 18;
    #[cfg(feature = "diagnostics")]
    pub(crate) const STRUCTURED_OFF_16: u8 = 19;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ROOT_OFF_16: u8 = 20;
}

/// Diagnostics: why the buffer view being made reads nothing
/// (`crate::nullviews`, one of [`buffer_null`]), counted for the path
/// making it.
pub(super) fn null_buffer(_why: u8) {
    #[cfg(feature = "diagnostics")]
    crate::nullviews::made_null(_why);
}

/// A buffer view of the title's `[address, address + len)` is left null, as
/// the memory has no host copy: its shaders read zeros. Counted, and said
/// at 1, 2, 4, 8 ...; the title's views of no memory are left out.
#[cold]
pub(super) fn no_copy(address: u64, len: u64, unordered: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    null_buffer(buffer_null::NO_COPY);
    if !crate::shadow::in_null_page(address) && let Some(n) = crate::nth_said(&TIMES) {
        tracing::warn!(
            n,
            address = format_args!("{address:#x}"),
            len,
            unordered,
            "buffer view: its memory has no host copy, left null (said at 1, 2, 4, 8 ...)"
        );
    }
}

/// A typed buffer view of the title's `[address, address + len)` is left
/// null, as `address` is not on an element (`element` bytes) of the memory's
/// host copy `shadow`, nor of a buffer on another grid
/// (`crate::shadow::Shadow::on_element`: none serves 8-byte elements on 4
/// bytes): its shaders read zeros for as long as the title's buffer lies
/// there. Counted, and said at 1, 2, 4, 8 ....
#[cold]
pub(super) fn off_element(shadow: &crate::shadow::Shadow, address: u64, len: u64, format: i32, element: u64, unordered: bool) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if let Some(n) = crate::nth_said(&TIMES) {
        tracing::warn!(
            n,
            address = format_args!("{address:#x}"),
            len,
            offset = shadow.offset(address),
            format,
            element,
            unordered,
            fed = shadow.fed(),
            uploaded = shadow.uploaded(),
            grids = shadow.has_grids(),
            "buffer view: not on an element of its host copy, left null (said at 1, 2, 4, 8 ...)"
        );
    }
}
