//! The part of a buffer a view covers, and the copy behind it.

use super::*;

/// A view description from its words, with the format as the host has it.
pub(super) fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

pub(super) fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

/// A buffer view of title memory at `address` on its host copy: the first
/// element moves by the copy's offset.
/// Bytes per element of a buffer view.
pub(super) fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32).map_or(0, |(bytes, _)| bytes)
    }
}

/// Bytes per element of a typed shader view of a buffer, which begins on a
/// whole element of its host buffer; 0 for a raw or a structured one, which
/// may begin at any address on 4 bytes ([`raw_window`]).
pub(super) fn typed_element(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    if buffer.StructureByteStride > 0 || buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0 {
        return 0;
    }
    element_size(desc)
}

/// The copy buffer view `view` reads its `[address, address + len)` from:
/// `main`, the one its buffer is found by, or the window of the same bytes
/// it is made on where it begins off an element of `main`
/// (`crate::shadow::on_grid`, as [`buffer_srv_on`] asks it).
pub(super) fn copy_on_grid(view: &View, main: crate::shadow::Found, address: u64, len: u64) -> crate::shadow::Found {
    let words: Option<&[u32; 10]> = match view {
        View::Shader(_, Some(desc)) => Some(desc),
        View::Placed(false, _, desc) => desc[..10].try_into().ok(),
        _ => None,
    };
    let element = words.map_or(0, |words| typed_element(&srv_desc(words)));
    match crate::shadow::on_grid(&main, address, len, element) {
        Some(window) => crate::shadow::Found::Shared(window),
        None => main,
    }
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The title memory the host slot of buffer view `view` is made on
/// (address, bytes): the whole buffer the view is of, which is what
/// [`make`] finds the host copy by. [`buffer_range`] is the part of it the
/// view reads.
pub(crate) fn buffer_extent(view: &View) -> Option<(u64, u64)> {
    buffer_extent_with_read_end(view, None)
}

/// The title memory whose host copy buffer view `view` reads, for
/// `LARP_BUFFER_AHEAD` ([`crate::bufahead::written`]): a constant view's
/// range, else the whole buffer the view is of ([`buffer_extent`]: what a
/// copy is made for). Adapted from larp-more-better v0.6.3
/// (descriptor/host.rs `ahead_range`, GPL-3.0-or-later).
pub(super) fn ahead_range(view: &View) -> Option<(u64, u64)> {
    match *view {
        View::Constant(address, size) => Some((address, u64::from(size))),
        _ => buffer_extent(view),
    }
    .filter(|&(address, len)| address != 0 && len != 0)
}

/// Pages of title memory ([`AHEAD_PAGE`]) this thread handed to
/// `LARP_BUFFER_AHEAD` this frame, by a direct-mapped slot: (page + 1,
/// frame). A title's constant ring writes thousands of views a frame into
/// a few buffers; one hand a page a frame is all the maker needs (one copy
/// covers its buffer), and the rest skip its lock.
pub(super) const AHEAD_PAGE: u32 = 16;
pub(super) const AHEAD_SLOTS: usize = 256;

thread_local! {
    pub(super) static AHEAD_HANDED: std::cell::RefCell<[(u64, u64); AHEAD_SLOTS]> =
        const { std::cell::RefCell::new([(0, 0); AHEAD_SLOTS]) };
}

/// Hands `[address, address + len)` to the background maker
/// ([`crate::bufahead::written`]) unless this thread handed its first page
/// this frame ([`AHEAD_HANDED`]).
pub(super) fn hand_ahead(address: u64, len: u64) {
    if !ahead_is_new(address, crate::frame::current()) {
        return;
    }
    crate::bufahead::written(address, len);
}

/// Whether `address`'s page is new to this thread in `frame` (noted if so).
pub(super) fn ahead_is_new(address: u64, frame: u64) -> bool {
    let page = address >> AHEAD_PAGE;
    let slot = (page ^ page >> 8) as usize % AHEAD_SLOTS;
    AHEAD_HANDED.with_borrow_mut(|handed| {
        let entry = &mut handed[slot];
        if *entry == (page + 1, frame) {
            return false;
        }
        *entry = (page + 1, frame);
        true
    })
}

pub(super) fn buffer_extent_with_read_end(view: &View, read_end: Option<u64>) -> Option<(u64, u64)> {
    match view {
        View::Shader(r, Some(_)) | View::Unordered(r, _, Some(_)) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        // The resource description's width, cut to the buffer it pads
        // (`crate::shadow::view_extent`).
        View::Placed(_, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let read_end = read_end.unwrap_or_else(|| {
                buffer_range(view).map_or(base.saturating_add(width), |(at, len)| at.saturating_add(len))
            });
            Some((base, crate::shadow::view_extent(base, width, read_end)))
        }
        _ => None,
    }
}

pub(crate) type BufferCopy = (crate::shadow::Found, u64, u64);
pub(crate) type WatchedBufferCopy = (Option<BufferCopy>, (u64, u64));

/// Builds the exact [`buffer_copy_watched`] answer from the `found` triple
/// already returned by `make_inner`, avoiding a second `find_in_list` and
/// `resource::buffer_bytes` lookup whenever the view starts inside its buffer
/// extent.
pub(super) fn watched_from_found(
    view: &View,
    found: Option<(crate::shadow::Found, u64, u64)>,
    res_bytes: Option<(usize, u64)>,
) -> Option<WatchedBufferCopy> {
    let (shadow, base, width) = found?;
    let ((address, len), extent) = buffer_range_and_extent_with(view, |_| res_bytes)?;
    let (ext_base, ext_width) = extent?;
    if ext_base != base || ext_width != width {
        return None;
    }
    if address >= base && address - base < width.max(1) {
        let end = address.saturating_add(len);
        let watch = (base.min(address), base.saturating_add(width.max(1)).max(end));
        let shadow = copy_on_grid(view, shadow, address, len);
        return Some((Some((shadow, address, len)), watch));
    }
    None
}

/// The host copy buffer view `view` reads, and the title range (address,
/// bytes) it reads there; `None` for other views and empty ranges.
///
/// The copy is the one the view's slot shows: [`make`] finds it by the
/// whole buffer the view is of ([`buffer_extent`]). Looked up by the range
/// the view reads, as it was, the copy is another one wherever the two
/// lookups differ: for memory outside buffer objects, a view of a part of a
/// buffer that crosses a window line (the buffer's window is two cells, the
/// part's one), and for buffer objects, a part that also lies in a smaller
/// buffer object. The slot then showed a copy nothing brought up to date,
/// and what shaders wrote through it was looked for in the other copy.
pub(crate) fn try_buffer_copy(view: &View) -> MakeResult<BufferCopy> {
    Ok(buffer_copy_watched(view)?.and_then(|(copy, _)| copy))
}

pub(crate) fn buffer_copy(view: &View) -> Option<BufferCopy> {
    try_buffer_copy(view).ok().flatten()
}

/// Computes `(range, extent)` for a buffer view in a single pass, resolving
/// `resource::buffer_bytes` once instead of twice for non-placed views.
pub(super) fn buffer_range_and_extent_with<B>(
    view: &View,
    buffer_bytes: B,
) -> Option<((u64, u64), Option<(u64, u64)>)>
where
    B: FnOnce(usize) -> Option<(usize, u64)>,
{
    match view {
        View::Shader(r, Some(desc)) => {
            let (data, width) = buffer_bytes(*r)?;
            let base = data as u64;
            let d = srv_desc(desc);
            let element = element_size(&d);
            // SAFETY: a buffer view's union member.
            let buffer = unsafe { d.Anonymous.Buffer };
            let len = u64::from(buffer.NumElements) * element;
            if len == 0 {
                return None;
            }
            Some(((base + buffer.FirstElement * element, len), Some((base, width))))
        }
        View::Unordered(r, _, Some(desc)) => {
            let (data, width) = buffer_bytes(*r)?;
            let base = data as u64;
            let (address, len) = unordered_range(base, desc)?;
            if len == 0 {
                return None;
            }
            Some(((address, len), Some((base, width))))
        }
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().ok()?;
            let (address, len) = if *unordered {
                unordered_range(base, words)?
            } else {
                let d = srv_desc(words);
                let element = element_size(&d);
                // SAFETY: a buffer view's union member.
                let buffer = unsafe { d.Anonymous.Buffer };
                (base + buffer.FirstElement * element, u64::from(buffer.NumElements) * element)
            };
            if len == 0 {
                return None;
            }
            let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let end = address.saturating_add(len);
            Some(((address, len), Some((base, crate::shadow::view_extent(base, width, end)))))
        }
        _ => None,
    }
}

/// The host copy as [`try_buffer_copy`] gives it, if the view's memory has
/// one, with the title memory `[start, end)` whose host copies decide the
/// answer: the range the view reads together with the whole buffer it is
/// of. While no change of the copies there is told
/// (`super::stage::changed`), the answer stands. `None` for other views and
/// empty ranges.
pub(crate) fn buffer_copy_watched(
    view: &View,
) -> MakeResult<(Option<BufferCopy>, (u64, u64))> {
    let Some(((address, len), extent)) = buffer_range_and_extent_with(view, |r| {
        crate::resource::buffer_bytes(r as crate::object::This).map(|(data, width)| (data as usize, width))
    }) else {
        return Ok(None);
    };
    let end = address.saturating_add(len);
    let watch = extent.map_or((address, end), |(base, width)| {
        (base.min(address), base.saturating_add(width.max(1)).max(end))
    });
    if let Some((base, width)) = extent
        // (The console is lax: a view may begin past its buffer's end.)
        && address >= base
        && address - base < width.max(1)
        && let Some(shadow) = find_in_list(base, width)?
    {
        let shadow = copy_on_grid(view, shadow, address, len);
        return Ok(Some((Some((shadow, address, len)), watch)));
    }
    let found = find_in_list(address, len)?.map(|shadow| (shadow, address, len));
    Ok(Some((found, watch)))
}

/// [`buffer_range`] of an unordered access view of memory at `base`.
pub(super) fn unordered_range(base: u64, words: &[u32; 10]) -> Option<(u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let element = if buffer.StructureByteStride > 0 {
        u64::from(buffer.StructureByteStride)
    } else if buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0 {
        4
    } else {
        crate::resource::element(desc.Format.0 as u32)?.0
    };
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
    ))
}

/// The host resource a slot made by [`make`] views, if any.
pub(in crate::api::descriptor) type Kept = Option<KeptResource>;

pub(crate) type HeldView = (Kept, HeldViewKind);

/// Classify before substituting the fallback. A neutral texture can have
/// both a live resource and exactly the shape requested by the shader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldViewKind {
    Made,
    DescribedNull,
    Placeholder,
}
