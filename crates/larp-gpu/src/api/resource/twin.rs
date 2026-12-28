//! A texture's copy in another format.

use super::*;

/// Whether the host copy of the title texture `this` is in a stand-in
/// format ([`target_format`]): its texels are not laid out as the title's.
#[inline]
pub(crate) fn stands_in(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    let own = pc_format(r.desc.format);
    let target = target_format(own);
    target != own && hosted(r).is_some_and(|(host, _)| host.format == target)
}

/// Depth textures the title also asks unordered access for (the console
/// allows both; the host copy loses the unordered access): how many were
/// made, and how often such a texture was bound as the depth target,
/// cleared as depth, and asked for an unordered access view the host could
/// not give. Measured to decide what such textures need (a colour twin, or
/// to be colour textures altogether).
pub(crate) static DEPTH_UNORDERED: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether the title asked for both depth and unordered access for `this`.
pub(crate) fn depth_and_unordered(this: This) -> bool {
    !this.is_null() && resource(this).desc.flags & 6 == 6
}

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    /// The colour texture.
    pub(crate) colour: std::sync::Arc<HostTexture>,
    /// For a depth texture with a stencil plane, `colour` is the twin of
    /// that plane (8 bits a texel) and this the buffer the two are copied
    /// through: no colour format shares a family with a depth-stencil
    /// format, but the host copies between a buffer and one plane.
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane. Made on first need ([`Twin::plane_or_make`]):
    /// a view of the plane, or a barrier taking the depth texture into
    /// unordered access, so depth textures whose depth plane shaders never
    /// write hold no plane twin. A failed allocation is kept too. Adapted
    /// from VODKA v0.8.0 lazy depth-plane twins, GPL-3.0-or-later.
    pub(super) plane: OnceLock<Option<Arc<HostTexture>>>,
    /// The description of the depth plane's twin, for a format with a
    /// stencil plane, whether or not the twin is made yet.
    pub(super) plane_desc: Option<ResourceDesc>,
    /// Diagnostics: `colour` and `plane` were handed out for an unordered
    /// access view or an unordered access barrier ([`twin_resource`],
    /// [`twin_plane_resource`]) since they were made: what shaders write a
    /// twin through. For the memory line ([`census`]): twins made with
    /// their depth texture that nothing ever asked for.
    #[cfg(feature = "diagnostics")]
    pub(super) asked: [std::sync::atomic::AtomicBool; 2],
}

impl Twin {
    /// Whether the depth texture has a stencil plane, so a depth plane twin
    /// apart (made or not): stencil copies alone cannot prove the depth
    /// plane is in sync.
    pub(crate) fn has_plane(&self) -> bool {
        self.plane_desc.is_some()
    }

    /// The depth plane's twin if it was made. Never makes it: what shaders
    /// could have written is only ever in a twin made before.
    pub(crate) fn plane_if_made(&self) -> Option<&Arc<HostTexture>> {
        self.plane.get().and_then(Option::as_ref)
    }

    /// The depth plane's twin, made on the first call (for a format with a
    /// stencil plane), shared after.
    pub(crate) fn plane_or_make(&self) -> Option<&Arc<HostTexture>> {
        use windows::Win32::Graphics::Direct3D12::*;
        const UNORDERED_ACCESS: u32 = 0x8;
        let d = self.plane_desc?;
        self.plane
            .get_or_init(|| {
                let host = crate::host::host()?;
                let heap = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                };
                let mut texture: Option<ID3D12Resource> = None;
                let _driver = larp_tracy::zone!("driver: a depth twin made");
                // SAFETY: the saved description has the host layout, as in
                // `twin_texture`; the out pointer is ours.
                let made = unsafe {
                    host.device.CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        (&raw const d).cast(),
                        D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                        None,
                        &mut texture,
                    )
                };
                if let Err(e) = made {
                    tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
                    return None;
                }
                let texture = texture?;
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
                crate::host::name(&texture, || format!("depth plane twin {}x{} f{}", d.width, d.height, d.format));
                Some(Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)))
            })
            .as_ref()
    }

    /// Whether a copy of the subresources `sub` between the depth texture
    /// and this twin, in either direction (`HostList::twin_in`, `twin_out`),
    /// always leaves the two holding the same there (or finds them already
    /// the same, `HostList`'s own proof): the twin of a depth texture of
    /// one plane, for any range (copied directly, `CopyResource` or by
    /// subresource); the stencil plane's twin of a texture with a stencil
    /// plane, for the whole texture only (copied through [`Twin::through`],
    /// where a range may not be copied at all). Only these copies prove a
    /// pair in sync for the list's twin ledger (`crate::barriers`), which
    /// leaves out a copy into the twin that would copy what it holds.
    ///
    /// The copy into a stencil plane's twin copies the stencil plane alone
    /// (the depth plane's twin is never given the plane, `record_twin_copy`'s
    /// shortcut), so the stencil plane is all such a proof needs to cover.
    pub(crate) fn copies_keep_pair(&self, sub: [u32; 6]) -> bool {
        copies_keep_pair(self.through.is_some(), sub)
    }
}

/// [`Twin::copies_keep_pair`] of a twin copied through a buffer (`through`)
/// or not.
pub(super) fn copies_keep_pair(through: bool, sub: [u32; 6]) -> bool {
    !through || sub == crate::barriers::WHOLE
}

/// Whether a dispatch of a pipeline that stores `stores`
/// (`crate::pipeline::replaced::Stores`, from its store provenance or a
/// replacement's [`crate::pipeline::replaced::classify_replacement`]) keeps
/// every depth texture and its twins as they were, so a list's proof that
/// a pair is in sync survives it (`HostList::note_gpu_commands`): with
/// `LARP_STORE_PROVENANCE` on, one that stores to no image (buffers only,
/// or nothing) cannot write a twin, and a dispatch writes no depth
/// texture. A draw can (its depth target), so this is a dispatch's only.
/// Off: false, and the caller's own rule stands.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn dispatch_keeps_twins(stores: crate::pipeline::replaced::Stores) -> bool {
    crate::perf_flags::store_provenance() && !stores.writes_images()
}

/// Copies into twins the in-list twin ledger left out since the start
/// (`crate::barriers`, `LARP_STORE_PROVENANCE`): the depth texture went
/// only through layouts no one writes it in since the list last copied
/// between it and its twin, and neither changed.
pub(crate) static TWIN_COPIES_LEFT_OUT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The twin's texture, for the unordered access views of `this`.
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = with_twin(resource(this))?.1.as_ref()?;
    #[cfg(feature = "diagnostics")]
    if !twin.asked[0].load(std::sync::atomic::Ordering::Relaxed) {
        twin.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    Some(&twin.colour.texture)
}

/// The texture of the twin of the depth plane of `this`, a depth texture
/// with a stencil plane, for the unordered access views of that plane.
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let twin = with_twin(resource(this))?.1.as_ref()?;
    let plane = twin.plane_or_make()?;
    #[cfg(feature = "diagnostics")]
    if !twin.asked[1].load(std::sync::atomic::Ordering::Relaxed) {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    Some(&plane.texture)
}

/// The colour twin for a texture described by `desc` whose host copy is
/// `depth`, if the title asks for depth and unordered access both and the
/// host can copy between the two: the same size, mips and slices in the
/// depth format's typeless family (R16 for 16-bit depth, R32 for 32-bit),
/// or R8 for the stencil plane of a format that has one, with unordered
/// access only. A format with a stencil plane gets a twin for its depth
/// plane too, R16 for the console's 16-bit depth-stencil formats and R32
/// otherwise. Without a twin such views stay null.
///
/// **Made with the host copy, not at its first unordered use.** A twin
/// made later would save its bytes (up to 100 to 300 MB at 4K) for the
/// depth textures no unordered access view is ever made of, but every
/// reader finds it through [`host_side`], which the barriers call for each
/// barrier naming the texture (`crate::barriers` `Read::twins`: the copy of
/// the depth texture into the twin as it enters the unordered access
/// layout, and back as it leaves) and which every shader view of it calls
/// too (`crate::descriptor` `TextureSide::of`). Made there, it would be
/// made for nearly every such texture anyway. Made only by the unordered
/// access views ([`twin_resource`]), a barrier into that layout recorded
/// before the title writes the view (the order of a list that writes its
/// views as it records) would find no twin and copy nothing in, and the
/// barrier out of it, finding one, would copy the twin's zeros over the
/// depth texture. With `LARP_LAZY_DEPTH` a barrier with unordered access on
/// either side asks for the twin ([`twinned`]), as its views do; every other
/// use leaves the texture without one.
pub(super) fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    let _driver = larp_tracy::zone!("driver: a depth twin made");
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let through = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut bytes = 0;
        // SAFETY: a plain query; the out pointer is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                None,
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    // Described here, made on first need ([`Twin::plane_or_make`]).
    let plane_desc = stencil.then(|| {
        d.format = if (118..=120).contains(&desc.format) { 53 } else { 39 };
        d
    });
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)),
        through,
        plane: OnceLock::new(),
        plane_desc,
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
    }))
}

/// The typeless format of a format's family (itself if it has none).
pub(crate) fn family(format: u32) -> u32 {
    const FAMILIES: [(u32, u32); 22] = [
        (1, 4),
        (5, 8),
        (9, 14),
        (15, 18),
        (19, 22),
        (23, 25),
        (27, 32),
        (33, 38),
        (39, 43),
        (44, 47),
        (48, 52),
        (53, 59),
        (60, 65),
        (70, 72),
        (73, 75),
        (76, 78),
        (79, 81),
        (82, 84),
        (90, 91),
        (92, 93),
        (94, 96),
        (97, 99),
    ];
    match format {
        87 => 90,
        88 => 92,
        f => FAMILIES
            .iter()
            .find(|&&(first, last)| (first..=last).contains(&f))
            .map_or(f, |&(first, _)| first),
    }
}
