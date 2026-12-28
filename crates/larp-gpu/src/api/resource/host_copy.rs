//! The host copy of a title texture, by address.

use super::*;

/// Keeps a title texture referenced until dropped.
pub(crate) struct Held(pub(super) This);

// SAFETY: `This` is a synchronized refcounted title resource address.
unsafe impl Send for Held {}

impl Held {
    pub(crate) fn get(&self) -> This {
        self.0
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        resource_release(self.0);
    }
}

/// Pins a live title texture at `address` if it is still registered in [`TEXTURES`].
pub(crate) fn held_texture(address: usize) -> Option<Held> {
    if address == 0 {
        return None;
    }
    let all = textures();
    let this = address as This;
    // SAFETY: a registered texture cannot finish dropping while this table is locked.
    (all.objects.contains(&address) && unsafe { object::add_ref_alive(this) }).then(|| Held(this))
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
#[inline]
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    let made = hosted(resource(this))?.clone();
    if made_for_views(this) {
        // The host Arc now excludes reclamation. An idle recording thread
        // need not keep its last large texture alive until its next lookup.
        handed_off(this);
    }
    Some(made)
}

/// [`host_side`] for a use that needs the colour twin of a depth texture
/// with unordered access ([`with_twin`]).
pub(crate) fn twinned(this: This) -> Option<Made> {
    let side = host_side(this)?;
    if side.1.is_some() { Some(side) } else { with_twin(resource(this)).cloned() }
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null() && !resource(this).host.host_written.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this).host.made.get().map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    Some(Arc::clone(&resource(this).host.made.get()?.0))
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
pub(super) fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// Resolves `(clear_format, clear_color)` for discard-zero RTV clears from the
/// resource's DXGI format, creation flags, and optional `D3D12_CLEAR_VALUE`.
pub(super) fn resolve_host_clear(
    resource_format: u32,
    default_clear_format: Option<u32>,
    desc_flags: u32,
    clear_value: Option<[u32; 5]>,
) -> (Option<u32>, Option<[f32; 4]>) {
    const TARGET_OR_UNORDERED: u32 = 1 | 4;
    let Some([clear_fmt, cr, cg, cb, ca]) = clear_value else {
        return (default_clear_format, None);
    };
    let color = [cr, cg, cb, ca].map(f32::from_bits);
    let finite = color.iter().all(|c| c.is_finite());
    if crate::barriers::is_typeless_format(resource_format) {
        let mut mapped = pc_format(clear_fmt);
        if desc_flags & TARGET_OR_UNORDERED != 0 {
            mapped = target_format(mapped);
        }
        if let Some(concrete) = crate::barriers::clear_format_from_clear_value(mapped)
            && family(concrete) == family(resource_format)
        {
            (Some(concrete), finite.then_some(color))
        } else {
            (default_clear_format, None)
        }
    } else {
        (default_clear_format, finite.then_some(color))
    }
}

/// Returns the concrete RTV clear format for `(dimension, format)` when the
/// live D3D12 device supports single-plane color render-target creation for
/// that format and dimension. Results are cached per `(device_raw, dimension, format)`.
pub(crate) fn s3_rtv_clear_format(dimension: u32, format: u32) -> Option<u32> {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;

    const TEXTURE_1D: u32 = 2;
    const TEXTURE_2D: u32 = 3;
    const TEXTURE_3D: u32 = 4;
    let dim_bit = match dimension {
        TEXTURE_1D => D3D12_FORMAT_SUPPORT1_TEXTURE1D,
        TEXTURE_2D => D3D12_FORMAT_SUPPORT1_TEXTURE2D,
        TEXTURE_3D => D3D12_FORMAT_SUPPORT1_TEXTURE3D,
        _ => return None,
    };
    if format == 0 {
        return None;
    }
    if matches!(format, 5..=8 | 19..=22 | 40 | 44..=47 | 55 | 66..=84 | 94..=114 | 130..=132 | 189..=190) {
        return None;
    }
    let clear_fmt = crate::barriers::clear_format(format)?;
    let host = crate::host::host()?;
    let device_raw = host.device.as_raw() as usize;

    static CACHE: Mutex<Option<(usize, FastMap<(u32, u32), Option<u32>>)>> = Mutex::new(None);
    {
        let cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((cached_dev, map)) = cache.as_ref()
            && *cached_dev == device_raw
            && let Some(&ans) = map.get(&(dimension, format))
        {
            return ans;
        }
    }

    let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: DXGI_FORMAT(format as i32), PlaneCount: 0 };
    // SAFETY: plain device feature query on a live device.
    let single_plane = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_INFO,
            (&raw mut info).cast(),
            size_of_val(&info) as u32,
        )
    }
    .is_ok()
        && info.PlaneCount == 1;

    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(clear_fmt as i32),
        ..Default::default()
    };
    // SAFETY: plain device feature query on a live device.
    let rtv_ok = single_plane
        && unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
        && (support.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET).0 != 0
        && (support.Support1 & dim_bit).0 != 0;

    let ans = rtv_ok.then_some(clear_fmt);
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let map = match &mut *cache {
        Some((cached_dev, map)) if *cached_dev == device_raw => map,
        slot => {
            *slot = Some((device_raw, FastMap::default()));
            &mut slot.as_mut().unwrap().1
        }
    };
    map.insert((dimension, format), ans);
    ans
}

/// Upgrades an eligible UAV-only alias-pool texture description to include
/// `D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET` when `LARP_S3_FAST_CLEAR` is
/// enabled and `LARP_DISCARD_ZERO=all` needs non-pooled clears.
pub(super) fn s3_upgrade_alias_pool_desc(d: &mut ResourceDesc, at: usize) -> bool {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    const ROW_MAJOR: u32 = 1;
    if !crate::barriers::s3_fast_clear_enabled() {
        return false;
    }
    if at == 0 || crate::regions::pool_range_of(at).is_none() {
        return false;
    }
    if !matches!(d.dimension, 2..=4)
        || d.layout == ROW_MAJOR
        || d.sample_count > 1
        || d.flags & DEPTH != 0
        || d.flags & UNORDERED == 0
        || d.flags & TARGET != 0
    {
        return false;
    }
    if s3_rtv_clear_format(d.dimension, d.format).is_none() {
        return false;
    }
    d.flags |= TARGET;
    true
}

#[cfg(test)]
thread_local! {
    /// How many committed textures the host has no memory for from now on.
    pub(super) static REFUSE_COMMITTED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
    placed_bytes: Option<&mut u64>,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Box<[u32]>, bool)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let mut d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    let orig_flags = d.flags;
    // SAFETY: the description has the host layout (checked size, same fields).
    let base = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let in_pool = if title.is_some() && at != 0 { crate::poolheap::texture(at, &base) } else { None };
    let pooled_upgrade = in_pool.as_ref().is_some_and(|(_, flags)| flags.0 as u32 != orig_flags);
    let mut s3_upgraded_rtv = if let Some((_, flags)) = &in_pool {
        d.flags = flags.0 as u32;
        pooled_upgrade
    } else {
        // Under Auto => pooled(), only upgrade non-pooled alias textures in All mode.
        title.is_some()
            && at != 0
            && crate::regions::pool_range_of(at).is_some()
            && !crate::cardmem::share_pool()
            && matches!(crate::barriers::discard_zero_mode(), crate::barriers::DiscardZeroMode::All)
            && s3_upgrade_alias_pool_desc(&mut d, at)
    };
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null() && !pooled_upgrade).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let in_alias_pool = at != 0 && crate::regions::pool_range_of(at).is_some();
    let synthetic_clear = if pooled_upgrade {
        Some([d.format, 0, 0, 0, 0])
    } else if crate::barriers::s3_fast_clear_enabled()
        && title.is_some()
        && clear_value.is_none()
        && in_alias_pool
        && d.flags & TARGET != 0
        && d.flags & DEPTH == 0
        && d.sample_count <= 1
        && (in_pool.is_some()
            || matches!(crate::barriers::discard_zero_mode(), crate::barriers::DiscardZeroMode::All))
    {
        s3_rtv_clear_format(d.dimension, d.format).map(|fmt| [fmt, 0, 0, 0, 0])
    } else {
        None
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, flags: u32, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        let (texture, bytes) = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        name(&texture, d.flags, false);
        crate::host::note_texture(what, &texture);
        if let Some(out) = placed_bytes {
            *out = bytes;
        }
        return Some((texture, Box::default(), false));
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pooled = std::cell::Cell::new(false);
    // A read-only texture (no target, depth or unordered flag) is created
    // not resident and handed to the paging queue, the host queues waiting
    // for it (`crate::residency`, `LARP_ASYNC_RESIDENT`): its creation then
    // does not wait for the paging on the title's thread.
    let heap_flags = std::cell::Cell::new(if d.flags & (TARGET | DEPTH | UNORDERED) == 0 {
        crate::residency::texture_heap_flag(&host.device)
    } else {
        D3D12_HEAP_FLAG_NONE
    });
    let mut plain_use = plain;
    let mut desc1_use = desc1;
    let mut clear_use = clear_value.or(synthetic_clear);
    let mut use_pool = true;
    let make = |desc1_arg: &D3D12_RESOURCE_DESC1, plain_arg: &D3D12_RESOURCE_DESC, clear_arg: Option<&[u32; 5]>, try_pool: bool, casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if try_pool && let Some((place, _)) = &in_pool {
            let offset = match place {
                crate::poolheap::Where::Placed(_, offset) => *offset,
                crate::poolheap::Where::Tiled(..) => 0,
            };
            let made = match place {
                crate::poolheap::Where::Placed(pool_heap, offset) => {
                    let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
                    // SAFETY: as the committed creation below, in a live heap at
                    // an offset of its layout's.
                    unsafe {
                        device.CreatePlacedResource2(
                            pool_heap,
                            *offset,
                            desc1_arg,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_arg.map(|v| std::ptr::from_ref(v).cast()),
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
                crate::poolheap::Where::Tiled(..) => {
                    let _zone = larp_tracy::zone!("host texture: CreateReservedResource2");
                    let reserved = crate::poolheap::reserved_desc(plain_arg);
                    // SAFETY: as the committed creation below, a texture
                    // in 64 KiB tiles; its tiles are mapped before any list
                    // that uses it runs (`crate::poolheap::map`).
                    unsafe {
                        device.CreateReservedResource2(
                            &reserved,
                            D3D12_BARRIER_LAYOUT(state as i32),
                            clear_arg.map(|v| std::ptr::from_ref(v).cast()),
                            None::<&ID3D12ProtectedResourceSession>,
                            (!formats.is_empty()).then_some(formats.as_slice()),
                            &mut texture,
                        )
                    }
                }
            };
            let held = |t: &ID3D12Resource| match place {
                crate::poolheap::Where::Placed(pool_heap, _) => crate::poolheap::hold(t, pool_heap),
                crate::poolheap::Where::Tiled(pool_heap, tiles) => crate::poolheap::map(t, pool_heap, tiles),
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if held(&t) => {
                    pooled.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        // A small one nothing writes: in a heap that is there already.
        if in_pool.is_none()
            && clear_arg.is_none()
            && let Some(t) = crate::texslab::texture(device, desc1_arg, D3D12_BARRIER_LAYOUT(state as i32), &formats)
        {
            pooled.set(true);
            return Ok(Some(t));
        }
        #[cfg(test)]
        if REFUSE_COMMITTED.get() > 0 {
            REFUSE_COMMITTED.set(REFUSE_COMMITTED.get() - 1);
            return Err(windows::Win32::Foundation::E_OUTOFMEMORY.into());
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        let started = std::time::Instant::now();
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                heap_flags.get(),
                desc1_arg,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_arg.map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        note_slow_creation(started.elapsed(), desc1_arg, heap_flags.get());
        made.map(|()| texture)
    };
    // Out of memory: once more after the layer gave back what it can spare,
    // for a refusal here is kept for the object's life ([`make_hosted`]).
    let bytes = footprint(desc).map_or(0, |f| f.size);
    let mut made = crate::cardmem::commit::retry_d3d12_oom("title texture", bytes, || {
        make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts)
    });
    // A host that refuses a texture not resident makes it resident, as before.
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE && !matches!(made, Ok(Some(_))) {
        heap_flags.set(D3D12_HEAP_FLAG_NONE);
        made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
    }
    if !matches!(made, Ok(Some(_))) && clear_value.is_none() && synthetic_clear.is_some() {
        static SAID_CLEAR: std::sync::Once = std::sync::Once::new();
        SAID_CLEAR.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "S3 fast-clear: host refused synthetic OptimizedClearValue; retrying without clear value (said once)"
            );
        });
        clear_use = None;
        made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
    }
    if !matches!(made, Ok(Some(_))) && s3_upgraded_rtv {
        static SAID_RTV: std::sync::Once = std::sync::Once::new();
        SAID_RTV.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "S3 fast-clear: host refused ALLOW_RENDER_TARGET upgrade; falling back to original flags (said once)"
            );
        });
        desc1_use.Flags = D3D12_RESOURCE_FLAGS(orig_flags as i32);
        plain_use.Flags = desc1_use.Flags;
        s3_upgraded_rtv = false;
        clear_use = clear_value;
        use_pool = false;
        made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
    }
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        if orig_flags != d.flags {
            desc1_use = desc1;
            plain_use = plain;
            clear_use = clear_value.or(synthetic_clear);
            use_pool = true;
            s3_upgraded_rtv = true;
            made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
            if !matches!(made, Ok(Some(_))) {
                desc1_use.Flags = D3D12_RESOURCE_FLAGS(orig_flags as i32);
                plain_use.Flags = desc1_use.Flags;
                clear_use = clear_value;
                use_pool = false;
                s3_upgraded_rtv = false;
                made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
            }
        } else {
            made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
        }
    }
    // Not resident: to the paging queue before anything else sees it; if
    // that is refused, made again resident, as before.
    let mut paging = None;
    if heap_flags.get() != D3D12_HEAP_FLAG_NONE && !pooled.get() && let Ok(Some(t)) = &made {
        paging = crate::residency::enqueue(&host.device, t);
        if paging.is_none() {
            drop(made);
            heap_flags.set(D3D12_HEAP_FLAG_NONE);
            made = make(&desc1_use, &plain_use, clear_use.as_ref(), use_pool, &casts);
        }
    }
    match made {
        Ok(Some(t)) => {
            // (One placed in the alias pool's heap, or in a heap of
            // `crate::texslab`'s, is counted with the heap.)
            if !pooled.get() {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
            }
            name(&t, desc1_use.Flags.0 as u32, !casts.is_empty());
            crate::host::note_texture(what, &t);
            // No title texture escapes ungated, including views built
            // before the next drain or while a list is being recorded.
            if let Some(ticket) = paging {
                ticket.publish();
            }
            Some((t, casts.into_boxed_slice(), s3_upgraded_rtv))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// The creation of a committed texture took longer than a third of a frame
/// at 60 fps on the thread that asked for it (a recording one, most often):
/// which texture it was.
pub(super) fn note_slow_creation(took: std::time::Duration, desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC1, heap: windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAGS) {
    if took.as_micros() < 5_500 {
        return;
    }
    tracing::info!(
        ms = format_args!("{:.1}", took.as_secs_f64() * 1e3),
        size = format_args!("{}x{}x{}", desc.Width, desc.Height, desc.DepthOrArraySize),
        mips = desc.MipLevels,
        format = desc.Format.0,
        flags = format_args!("{:#x}", desc.Flags.0),
        resident = heap.0 & windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT.0 == 0,
        "slow creation of a committed texture"
    );
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
#[inline]
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}
