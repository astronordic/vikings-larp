//! Texture views, constants and samplers made.

use super::*;

/// Whether the mips and slices a view names are ones `texture` has.
/// `words` is the view's description in the host's layout, `at` the dword
/// its union starts on (4 for a shader view, 2 for an unordered access
/// view), `unordered` which of the two it is. The console takes a view of
/// a mip its texture does not have; the host makes a view of memory that
/// is not the texture's, and a shader that reads or writes through it
/// stops the card (a dispatch of CS_MinMaxDilate5x5 with seven unordered
/// access views of two 128x512 textures).
pub(crate) fn in_texture(texture: &ID3D12Resource, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    in_texture_desc(&d, words, at, unordered)
}

pub(super) fn in_texture_desc(d: &D3D12_RESOURCE_DESC, words: &[u32; 10], at: usize, unordered: bool) -> bool {
    let mips = u32::from(d.MipLevels).max(1);
    let depth = u32::from(d.DepthOrArraySize).max(1);
    let within = |first: u32, count: u32, of: u32| first < of && (count == u32::MAX || (count > 0 && count <= of - first));
    let dimension = words[1];
    let ok = if unordered {
        let mip = words[at];
        match dimension {
            // Texture1D, Texture2D.
            2 | 4 => mip < mips,
            // Their arrays.
            3 | 5 => mip < mips && within(words[at + 1], words[at + 2], depth),
            // Texture3D: slices of the mip.
            8 => mip < mips && within(words[at + 1], words[at + 2], (depth >> mip.min(31)).max(1)),
            _ => true,
        }
    } else {
        match dimension {
            // Texture1D, Texture2D, Texture3D, a cube.
            2 | 4 | 8 | 9 => within(words[at], words[at + 1], mips),
            // Texture1D and Texture2D arrays.
            3 | 5 => within(words[at], words[at + 1], mips) && within(words[at + 2], words[at + 3], depth),
            _ => true,
        }
    };
    if !ok {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            tracing::warn!(
                unordered,
                view = ?words,
                width = d.Width,
                height = d.Height,
                depth_or_array = d.DepthOrArraySize,
                mips = d.MipLevels,
                format = d.Format.0,
                "texture view: of a mip or slice its host texture does not have, left null"
            );
        }
    }
    ok
}

/// A view's description as dwords.
pub(crate) fn view_words<T>(desc: &T) -> [u32; 10] {
    let mut words = [0u32; 10];
    let n = std::mem::size_of::<T>().min(40);
    // SAFETY: plain data of at most 40 bytes copied into ten dwords.
    unsafe { std::ptr::copy_nonoverlapping(std::ptr::from_ref(desc).cast::<u8>(), words.as_mut_ptr().cast::<u8>(), n) };
    words
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in another format than a
/// typed resource's. A view in a format the texture was made castable to
/// (`casts`, `crate::formatviews`) keeps it. A view of a typed texture in
/// another format of its family takes the texture's format.
/// shortcut: such a view (sRGB of UNORM, say) reads without its
/// conversion; cast with castable formats if colors come out wrong
/// (counted by pair in the format views' line).
pub(super) fn fits(d: &D3D12_RESOURCE_DESC, mut format: Option<&mut DXGI_FORMAT>, unordered: bool, casts: &[u32]) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        if unordered {
            crate::resource::DEPTH_UNORDERED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "texture view: the host does not allow it for its texture, not made"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let typeless = family(own) == own && family(own + 1) == own;
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    if view == 0 {
        return !typeless && stores(own, unordered);
    }
    if view != own && casts.contains(&view) {
        return stores(view, unordered);
    }
    // A view of a target whose format the host refuses, in the title's
    // format: in the stand-in the host copy has.
    if view != own && crate::resource::target_format(view) == own {
        if let Some(format) = format {
            *format = d.Format;
        }
        return stores(own, unordered);
    }
    if family(view) != family(own) {
        crate::formatviews::add(crate::formatviews::N::OtherFamily, 1);
        once!(view, own, "texture view: its format is of another family than its texture's, not made");
        return false;
    }
    if let Some(format) = format
        && !typeless
    {
        #[cfg(feature = "diagnostics")]
        if view != own {
            crate::formatviews::same_family(own, view);
        }
        *format = d.Format;
        return stores(own, unordered);
    }
    stores(view, unordered)
}

/// Capabilities of one DXGI format on the host device. Standard formats
/// are queried once and shared by the buffer and texture checks.
pub(super) fn format_support(format: DXGI_FORMAT) -> D3D12_FORMAT_SUPPORT1 {
    use std::sync::OnceLock;
    static FORMATS: [OnceLock<D3D12_FORMAT_SUPPORT1>; 256] = [const { OnceLock::new() }; 256];
    let cached = FORMATS.get(format.0 as usize);
    if let Some(&support) = cached.and_then(OnceLock::get) {
        return support;
    }
    let Some(host) = host() else { return D3D12_FORMAT_SUPPORT1_NONE };
    let query = || {
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: format, ..Default::default() };
        // SAFETY: a plain query into a struct of its size.
        let result = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        if result.is_ok() {
            support.Support1
        } else {
            D3D12_FORMAT_SUPPORT1_NONE
        }
    };
    match cached {
        Some(slot) => *slot.get_or_init(query),
        None => query(),
    }
}

/// Whether an unordered view in `format` can be made (any other view can):
/// a host without typed stores to that format removes the device for one
/// (NVIDIA and B5G5R5A1_UNORM: DXGI_ERROR_INVALID_CALL). Such a view is null
/// instead: its writes are dropped.
pub(super) fn stores(format: u32, unordered: bool) -> bool {
    if !unordered
        || format_support(DXGI_FORMAT(format as i32))
            .contains(D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)
    {
        return true;
    }
    once!(format, "unordered texture view: in a format the host cannot store, its writes are dropped");
    false
}

/// The title's unordered access view of a depth texture, as a view of the
/// texture's colour twin `twin` ([`crate::resource::Twin`]): the same mip
/// and slices, in the colour format of the twin's family for a depth or
/// typeless format (R16_UNORM for 16-bit depth, R32_FLOAT for 32-bit; the
/// bits are the same). Without a description: mip 0 of every slice.
/// The twin of a stencil plane (R8) stands for the views of that plane
/// only, which become R8_UINT views of its one plane; `None` for a view of
/// the depth plane, which the twin does not stand for. The depth plane has
/// a twin of its own, viewed as a depth texture's without stencil: a view
/// in the format of the depth plane of a depth-stencil format (21, 46)
/// takes the twin's colour format too.
pub(super) fn twin_uav(
    twin: &ID3D12Resource,
    desc: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>,
) -> Option<D3D12_UNORDERED_ACCESS_VIEW_DESC> {
    // SAFETY: a live resource.
    let d = unsafe { twin.GetDesc() };
    let mut desc = desc.cloned().unwrap_or_else(|| {
        let mut all = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        if d.DepthOrArraySize > 1 {
            all.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            all.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: u32::from(d.DepthOrArraySize),
                ..Default::default()
            };
        }
        all
    });
    // A stencil plane's twin (R8 typeless, 60): the title's view is of the
    // stencil plane if it names plane 1 or a stencil view format (22, 47).
    if d.Format.0 == 60 {
        let mut plane = 0;
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2D };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2D = view;
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                // SAFETY: the member the dimension names.
                let mut view = unsafe { desc.Anonymous.Texture2DArray };
                plane = std::mem::take(&mut view.PlaneSlice);
                desc.Anonymous.Texture2DArray = view;
            }
            _ => {}
        }
        if plane != 1 && !matches!(desc.Format.0, 22 | 47) {
            return None;
        }
        desc.Format.0 = 62;
        return Some(desc);
    }
    // None, typeless and depth formats (R16: 0, 53, 55; R32: 0, 39, 40),
    // and those of a depth-stencil format's depth plane (19 to 21, 44 to
    // 46), for the twin of such a plane.
    desc.Format.0 = match (desc.Format.0, d.Format.0) {
        (0 | 53 | 55 | 19..=21 | 44..=46, 53) => 56,
        (0 | 39 | 40 | 19..=21 | 44..=46, 39) => 41,
        (other, _) => other,
    };
    Some(desc)
}

/// The bytes of the host's constant buffer view for a title's of `size`:
/// whole 256s, and at most the 64 KiB a shader can index. The host removes
/// the device for a larger view, and the title's heap holds such sizes in
/// slots it does not use.
pub(super) fn constant_bytes(size: u32) -> u32 {
    const LARGEST: u32 = 64 << 10;
    size.min(LARGEST).next_multiple_of(256)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, and for a raw buffer view the bytes by which it begins before
/// the title's view (`raw_window`; 0 for any other view), which the slot's
/// entry in its heap's table of shifts must say ([`HostHeap::set_shift`]);
/// or `Ok(None)` if refused. An upload failure must not cache a null.
pub(super) fn make_shaped(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)> {
    Ok(make_inner(view, at)?.map(|(kept, shift, shape, _)| (kept, shift, shape)))
}

/// [`make_shaped`], forcing buffer UAVs (including typed ones) to be emitted as
/// raw `R32_TYPELESS | D3D12_BUFFER_UAV_FLAG_RAW` views.
pub(super) fn make_raw_uav(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<(Kept, u32, u8)> {
    match view {
        View::Unordered(resource, _, Some(desc)) => {
            let resource = *resource as crate::object::This;
            if crate::resource::host_resource(resource).is_none()
                && let Some((data, len)) = crate::resource::buffer_bytes(resource)
            {
                return Ok(
                    buffer_uav_inner(data as u64, len, uav_desc(desc), at, true)?
                        .map(|(kept, shift, shape, _)| (kept, shift, shape)),
                );
            }
        }
        View::Placed(true, resource, desc) if !crate::texevents::takes(view) && resource[0] == 1 => {
            if let Some((address, len)) = buffer_extent(view) {
                let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
                return Ok(
                    buffer_uav_inner(address, len, uav_desc(words), at, true)?
                        .map(|(kept, shift, shape, _)| (kept, shift, shape)),
                );
            }
        }
        _ => {}
    }
    make_shaped(view, at)
}

/// [`make`], also returning the buffer view's resolved host copy within
/// `range` (matching `try_buffer_copy`, without repeating the `shadow::found`
/// table lookup when the view's read range starts inside its buffer extent).
pub(in crate::api::descriptor) fn make_resolved(
    view: &View,
    at: StagedTarget<'_>,
    range: Option<(u64, u64)>,
) -> MakeResult<(Kept, u32, Option<super::super::stage::Resolved>)> {
    let write_at = at.shadow.at(at.index);
    let Some((kept, shift, shape, found)) = make_inner(view, write_at)? else { return Ok(None) };
    let resolved = if let (Some((start, end)), Some((shadow, base, width))) = (range, found)
        && let Some((address, len)) = buffer_range(view)
        && len != 0
    {
        if address >= base && address - base < width.max(1) {
            (base >= start && base.saturating_add(width.max(1)) <= end)
                .then(|| (copy_on_grid(view, shadow, address, len).shared(), address, len))
        } else if address >= start && address.saturating_add(len) <= end {
            // The descriptor is already written. Clear it before dropping
            // its resource if this second lookup aborts staging.
            crate::shadow::try_found(address, len)
                .inspect_err(|_| null_for(view, at))?
                .map(|s| (s.shared(), address, len))
        } else {
            None
        }
    } else {
        None
    };
    at.publish(shape);
    Ok(Some((kept, shift, resolved)))
}

pub(super) fn make_inner(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> MakeResult<MadeView> {
    let Some(host) = host() else { return Ok(None) };
    let device = &host.device;
    Ok(match view {
        &View::Constant(address, size) => {
            let Some(shadow) = crate::shadow::try_find(address, u64::from(size))? else { return Ok(None) };
            let gpu = shadow.gpu(address);
            if gpu % 256 != 0 {
                once!(
                    address = format_args!("{address:#x}"),
                    "constant view: not on 256 bytes on the host, not made"
                );
                return Ok(None);
            }
            let desc = D3D12_CONSTANT_BUFFER_VIEW_DESC {
                BufferLocation: gpu,
                SizeInBytes: constant_bytes(size),
            };
            // SAFETY: a slot of our heap; the range lies in the host copy.
            unsafe { device.CreateConstantBufferView(Some(&desc), at) };
            crate::shows::wrote(at, Some(&shadow.buffer), "as a constant view");
            Some((Some(KeptResource::viewing(shadow.buffer.clone(), shadow.offset(address))), 0, 0, None))
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                let texture = &copy.texture;
                // SAFETY: a live resource. Its immutable description serves
                // both the format and the subresource checks.
                let shape = unsafe { texture.GetDesc() };
                // The title's views of textures with a stencil plane, as it
                // describes them (format, dimension, component mapping, a
                // pad, then first level, levels, plane): each distinct one
                // once. They say how its shaders read the stencil plane
                // (the lighting takes each pixel's material class and its
                // "inside a room" bit from it).
                #[cfg(feature = "diagnostics")]
                {
                    let own = shape.Format.0;
                    if matches!(own, 19..=22 | 44..=47) {
                        static SEEN: Mutex<Vec<(i32, Option<[u32; 10]>)>> = Mutex::new(Vec::new());
                        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                        if seen.len() < 64 && !seen.contains(&(own, *desc)) {
                            seen.push((own, *desc));
                            tracing::debug!(
                                ?resource,
                                texture_format = own,
                                view = ?desc,
                                "shader view: of a depth-stencil texture"
                            );
                        }
                    }
                }
                let mut desc = desc.as_ref().map(srv_desc);
                if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), false, copy.casts()) {
                    return Ok(None);
                }
                if let Some(d) = &desc
                    && !in_texture_desc(&shape, &view_words(d), 4, false)
                {
                    return Ok(None);
                }
                // A list already sent may read the slot: the texture must be
                // resident before its view is there (`crate::residency`).
                if !settle_view(texture) {
                    return Ok(None);
                }
                // SAFETY: a live texture and a slot of our heap.
                unsafe {
                    device.CreateShaderResourceView(
                        texture,
                        desc.as_ref().map(std::ptr::from_ref),
                        at,
                    )
                };
                crate::shows::wrote(at, Some(texture), "as a shader view of an object");
                let shape = srv_desc_shape(desc.as_ref(), Some(texture));
                Some((Some(texture.clone().into()), 0, shape, None))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                return buffer_srv(data as u64, len, srv_desc(desc), at);
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(texture) = crate::resource::host_resource(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => Ok(None),
                };
            };
            // The first such views of depth textures are logged as the
            // title describes them (format, dimension, then mip, slices and
            // plane): they say which planes shaders write, and as what.
            if crate::resource::depth_and_unordered(resource) {
                static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 512 {
                    tracing::debug!(
                        ?resource,
                        view = ?desc,
                        "unordered texture view: of a depth texture"
                    );
                }
            }
            let mut desc = desc.as_ref().map(uav_desc);
            // A depth texture's unordered access is its colour twin's: the
            // host gives a depth texture none.
            let twin = crate::resource::twin_resource(resource)
                .and_then(|twin| Some((twin, twin_uav(twin, desc.as_ref())?)))
                // A view of the depth plane of a texture with a stencil
                // plane: of that plane's own twin.
                .or_else(|| {
                    let twin = crate::resource::twin_plane_resource(resource)?;
                    Some((twin, twin_uav(twin, desc.as_ref())?))
                });
            let texture = match twin {
                Some((twin, view)) => {
                    // Shaders may write the twin from here on
                    // (`LARP_TWIN_ASKED_GATE`).
                    crate::host::note_twin_asked(windows::core::Interface::as_raw(twin) as usize);
                    desc = Some(view);
                    twin
                }
                None => texture,
            };
            // SAFETY: the selected texture or its twin is live.
            let shape = unsafe { texture.GetDesc() };
            if !fits(&shape, desc.as_mut().map(|d| &mut d.Format), true, &[]) {
                return Ok(None);
            }
            if let Some(d) = &desc
                && !in_texture_desc(&shape, &view_words(d), 2, true)
            {
                return Ok(None);
            }
            if !settle_view(texture) {
                return Ok(None);
            }
            // SAFETY: a live texture and a slot of our heap.
            unsafe {
                device.CreateUnorderedAccessView(
                    texture,
                    None::<&ID3D12Resource>,
                    desc.as_ref().map(std::ptr::from_ref),
                    at,
                )
            };
            crate::shows::wrote(at, Some(texture), "as an unordered view of an object");
            let shape = uav_desc_shape(desc.as_ref(), texture);
            Some((Some(texture.clone().into()), 0, shape, None))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let raw = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            // Serialize creation with live render-scale rewrites and track the
            // unadjusted descriptor so pre-DLSS samplers get updated when
            // DLSS initializes.
            crate::sampler::write_native(at, &raw, || {
                let desc = crate::mip_bias::adjust(raw);
                // SAFETY: a slot of our sampler heap.
                unsafe { device.CreateSampler(&desc, at) };
            });
            Some((None, 0, 0, None))
        }
        View::ConsoleSampler(words) => {
            crate::sampler::write_console(at, words, || {
                let desc = crate::mip_bias::adjust_console(words);
                // SAFETY: a slot of our sampler heap.
                unsafe { device.CreateSampler(&desc, at) };
            });
            Some((None, 0, 0, None))
        }
        View::Placed(unordered, resource, desc) => {
            if crate::texevents::takes(view) {
                return Ok(make_event(view, at).map(|(kept, _, shape)| (kept, 0, shape, None)));
            }
            if let Some(view) = placed_texture_with(view, true) {
                let made = make_inner(&view, at);
                #[cfg(feature = "diagnostics")]
                if matches!(made, Ok(None))
                    && let View::Shader(r, _) = view
                {
                    crate::nullviews::made(if crate::resource::host_resource(r as crate::object::This).is_none() {
                        crate::nullviews::OLD_NO_HOST
                    } else {
                        crate::nullviews::OLD_REFUSED
                    });
                }
                return made;
            }
            const BUFFER: u32 = 1;
            #[cfg(feature = "diagnostics")]
            if !*unordered && resource[0] != BUFFER {
                crate::nullviews::made(crate::nullviews::OLD_NO_RESOURCE);
            }
            if resource[0] != BUFFER {
                // shortcut: unordered access to a texture the title placed
                // itself is not mirrored; give it a resource as shader
                // views of such textures get when a dispatch writes one.
                once!(dimension = resource[0], "unordered texture view: of a texture the title placed, not mirrored, not made");
                return Ok(None);
            }
            // The resource description's width, after the alignment, cut
            // to the buffer it pads ([`buffer_extent`]).
            let Some((address, len)) = buffer_extent(view) else { return Ok(None) };
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            return if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            };
        }
    })
}

/// The host view of a placed texture of `crate::texevents`: of its entry's
/// texture, with the view's levels moved to those it holds; with the entry's
/// texture. `None` (a null view): no entry of the view's description at its
/// address, or a view the host refuses.
pub(super) fn make_event(
    view: &View,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    make_event_found(at, crate::texevents::lookup(view), None)
}

// Batched texture view remakes (VODKA v0.7.7 B4, GPL-3.0-or-later).
// A translator can rewrite a title shadow slot as soon as its made lock
// is released. Only copy from private CPU descriptors, never from a
// previous destination. The batch owns the scratch even on reentry.
pub(super) const BATCH_SRVS: u32 = 256;

pub(super) type SrvKey = (usize, [u32; 10]);

pub(super) struct CachedSrv {
    pub(super) cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub(super) shape: u8,
    // Pin the write-once resource so its raw address cannot be recycled.
    pub(super) _owner: std::sync::Arc<crate::texevents::Hosted>,
}

#[derive(Default)]
pub(in crate::api::descriptor) struct SrvCache {
    pub(super) scratch: std::cell::OnceCell<Option<ViewShadow>>,
    pub(super) entries: crate::host::FastMap<SrvKey, CachedSrv>,
}

thread_local! {
    pub(super) static SPARE_SRVS: std::cell::Cell<SrvCache> = std::cell::Cell::default();
}

/// One batch of remakes (`super::remake_batch`): with more than one slot,
/// the private SRV dedup heap and its cache, kept per thread between batches.
pub(in crate::api::descriptor) struct RemakeBatch {
    pub(super) cache: Option<SrvCache>,
}

impl RemakeBatch {
    pub(in crate::api::descriptor) fn new(count: usize) -> Self {
        Self {
            cache: (count > 1).then(|| SPARE_SRVS.try_with(std::cell::Cell::take).unwrap_or_default()),
        }
    }
}

impl Drop for RemakeBatch {
    fn drop(&mut self) {
        if let Some(mut cache) = self.cache.take() {
            cache.entries.clear();
            let _ = SPARE_SRVS.try_with(|spare| spare.set(cache));
        }
    }
}

pub(super) fn srv_scratch(device: &ID3D12Device) -> Option<ViewShadow> {
    let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    // SAFETY: the global host device lives for the process. The scratch
    // heap is CPU-only and never registered for title or staged writes.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(kind);
        ViewShadow::for_heap(false, step, || device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: kind,
            NumDescriptors: BATCH_SRVS,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
            NodeMask: 0,
        })).ok().flatten()
    }
}

/// Return the shape of the installed SRV. A full or unavailable scratch
/// heap falls back to direct construction. Refused views are never cached.
pub(super) fn write_batch_srv(
    entries: &mut crate::host::FastMap<SrvKey, CachedSrv>,
    key: SrvKey,
    owner: &std::sync::Arc<crate::texevents::Hosted>,
    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
    scratch: impl FnOnce(u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    create: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<u8>,
    copy: impl FnOnce(D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, bool),
) -> Option<u8> {
    let next = entries.len() as u32;
    let (cached, hit) = match entries.entry(key) {
        std::collections::hash_map::Entry::Occupied(e) => (e.into_mut(), true),
        std::collections::hash_map::Entry::Vacant(e) => {
            let Some(cpu) = (next < BATCH_SRVS).then(|| scratch(next)).flatten() else {
                return create(dst);
            };
            let shape = create(cpu)?;
            (e.insert(CachedSrv { cpu, shape, _owner: owner.clone() }), false)
        }
    };
    copy(dst, cached.cpu, hit);
    Some(cached.shape)
}

/// [`make_event`] of what the registry had for the view when it was read
/// (`crate::texevents` `lookup`; a title slot's making: what
/// `crate::texevents::hold` judged).
pub(super) fn make_event_found(
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    found: Result<(std::sync::Arc<crate::texevents::Hosted>, [u32; 10]), crate::texevents::Miss>,
    cache: Option<&mut SrvCache>,
) -> Option<(Kept, std::sync::Arc<crate::texevents::Hosted>, u8)> {
    let host = host()?;
    let (hosted, words) = match found {
        Ok(found) => found,
        Err(_miss) => {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(match _miss {
                crate::texevents::Miss::NoEntry => crate::nullviews::NO_ENTRY,
                crate::texevents::Miss::Other => crate::nullviews::OTHER_DESC,
                crate::texevents::Miss::NoMemory => crate::nullviews::NO_MEMORY,
                crate::texevents::Miss::Creation => crate::nullviews::CREATION,
                crate::texevents::Miss::NotFilled => crate::nullviews::NOT_FILLED,
            });
            return None;
        }
    };
    // (Made here if neither the texture thread nor a drain needed it yet;
    // none: the host had no memory for it.)
    let Some(texture) = hosted.texture(crate::texevents::Maker::Slot) else {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(crate::nullviews::REFUSED);
        return None;
    };
    // Every use (made or copied from the batch's private heap) is counted
    // and settled as a direct making is.
    let prepare = || {
        #[cfg(feature = "diagnostics")]
        crate::nullviews::made(if hosted.ready() { 0 } else { crate::nullviews::NOT_FILLED });
        settle_view(texture)
    };
    let create = |cpu| {
        let mut desc = srv_desc(&words);
        // SAFETY: the hosted texture stays live through descriptor construction.
        let shape = unsafe { texture.GetDesc() };
        if !fits(&shape, Some(&mut desc.Format), false, &[]) || !in_texture_desc(&shape, &view_words(&desc), 4, false) {
            #[cfg(feature = "diagnostics")]
            crate::nullviews::made(crate::nullviews::REFUSED);
            return None;
        }
        if !prepare() {
            return None;
        }
        // SAFETY: a live texture and a slot of our heap (or the batch's
        // private CPU-only heap).
        unsafe { host.device.CreateShaderResourceView(texture, Some(&desc), cpu) };
        Some(srv_desc_shape(Some(&desc), Some(texture)))
    };
    let shape = if let Some(cache) = cache {
        use windows::core::Interface;
        // Only registry texture SRVs reach here. All ten post-clamp
        // words plus the immutable resource determine srv_desc and fits.
        let key = (texture.as_raw() as usize, words);
        let mut settled = true;
        let shape = write_batch_srv(
            &mut cache.entries, key, &hosted, at,
            |i| cache.scratch.get_or_init(|| srv_scratch(&host.device)).as_ref().map(|s| s.at(i)),
            create,
            |dst, src, hit| {
                if hit {
                    settled = prepare();
                }
                if settled {
                    publish_view_descriptor(dst, src);
                }
            },
        )?;
        if !settled {
            return None;
        }
        shape
    } else {
        create(at)?
    };
    crate::shows::wrote(at, Some(texture), "as a view of a placed texture");
    Some((Some(texture.clone().into()), hosted, shape))
}

/// A shader view of a texture the title placed in memory itself, as a view
/// of the resource made for that memory (on first use); one in another
/// format, of the memory of a texture the host writes, that the pair table
/// casts (`crate::formatviews`), as a view of that texture.
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    placed_texture_with(view, false)
}

/// [`placed_texture`]; `making`: for the making of a slot, counted.
pub(super) fn placed_texture_with(view: &View, making: bool) -> Option<View> {
    const BUFFER: u32 = 1;
    use crate::formatviews::{N, add};
    let View::Placed(false, resource, desc) = view else {
        return None;
    };
    // The registry's views lie where no texture the host writes does
    // (`crate::texevents::takes`): none of them is a cast view.
    if resource[0] == BUFFER || crate::texevents::takes(view) {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let words: Option<[u32; 10]> = desc[..10].try_into().ok();
    // The view's format, or the description's if it names none.
    let format = if desc[0] != 0 { desc[0] } else { resource[8] };
    match crate::resource::cast_at(address, resource, format) {
        Some(Ok((written, copy))) => {
            if making {
                add(N::Views, 1);
                copy.note_cast_view();
            }
            return Some(View::Shader(written as usize, words));
        }
        Some(Err(why)) if making => add(
            match why {
                crate::resource::Left::Shape => N::LeftShape,
                crate::resource::Left::NotCastable => N::LeftNotCastable,
            },
            1,
        ),
        _ => {}
    }
    let texture = crate::resource::texture_at(address, resource)?;
    Some(View::Shader(texture as usize, words))
}

/// What a use of a texture view finds the view to be (`crate::draw`'s
/// `readable`): the view a placed one stands for, and that view's texture on
/// the host. A staged view of a texture keeps it from its making
/// (`super::stage`'s `Kept`), and a use of it does only what belongs to the
/// list. It is a property of the view while the staged view answers:
/// - a placed view's answer, a cast, an alias and whether the title's
///   events take the view are found by what lies at the view's address (a
///   texture the host writes, a texture object), and each change there is
///   told (`crate::resource`'s `object_changed`), which makes the staged
///   views of that address again (`super::stage::changed`);
/// - a host copy is made once, with its twin, before the staged view's own
///   host view is made of it, and is kept until the title releases the
///   texture, which ends the views of it (`super::stage::forgot`; the
///   textures made for placed views are kept for the run).
pub(crate) struct TextureUse {
    /// A view the title placed, as a view of the texture made for its
    /// memory or cast over it ([`placed_texture`]); none for any other view.
    pub(crate) placed: Option<View>,
    /// The host side of the view (as placed).
    pub(crate) side: TextureSide,
}

/// A texture view's host side, as a use asks for it ([`TextureUse`]).
#[derive(Default)]
pub(crate) struct TextureSide {
    /// A view the title placed in another format that is a view of the
    /// texture the host writes there (`crate::formatviews`).
    pub(crate) cast: bool,
    /// The texture's host copy.
    pub(crate) copy: Option<std::sync::Arc<crate::resource::HostTexture>>,
    /// Of an unordered view of a depth texture: its colour twin, which the
    /// writes go to (`crate::resource::Twin`).
    pub(crate) twin: Option<std::sync::Arc<crate::resource::Twin>>,
    /// Of a shader view of a texture made for a placed view: the texture the
    /// host writes in the same memory, whose texels it shows
    /// (`crate::resource::alias_of`).
    pub(crate) alias: Option<usize>,
}

impl TextureSide {
    /// Of `view`, a view as [`placed_texture`] leaves it (`placed`: one it
    /// gave), found as a use finds it: the host copy is made if it is not
    /// yet. Empty for a view of neither kind.
    pub(crate) fn of(view: &View, placed: bool) -> Self {
        match view {
            View::Shader(resource, _) => {
                let this = *resource as crate::object::This;
                TextureSide {
                    cast: placed && !crate::resource::made_for_views(this),
                    copy: crate::resource::host_side(this).map(|(copy, _)| copy),
                    twin: None,
                    alias: crate::resource::alias_of(this).map(|source| source as usize),
                }
            }
            View::Unordered(resource, ..) => match crate::resource::twinned(*resource as crate::object::This) {
                Some((copy, twin)) => TextureSide { copy: Some(copy), twin, ..TextureSide::default() },
                None => TextureSide::default(),
            },
            _ => TextureSide::default(),
        }
    }

    /// Whether `other` is the same host side.
    #[cfg(feature = "diagnostics")]
    pub(super) fn same(&self, other: &TextureSide) -> bool {
        fn same<T>(a: &Option<std::sync::Arc<T>>, b: &Option<std::sync::Arc<T>>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
        }
        self.cast == other.cast
            && same(&self.copy, &other.copy)
            && same(&self.twin, &other.twin)
            && self.alias == other.alias
    }
}
