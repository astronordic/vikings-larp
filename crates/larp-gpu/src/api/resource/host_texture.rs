//! `HostTexture`: a host copy's views, layouts and clears.

use super::*;

/// Host textures alive (the title's and the twins) and the bytes the host
/// gives them, for the memory line.
pub(crate) static HOST_TEXTURES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The bytes the host allocates for a texture described by `desc`.
pub(super) fn host_bytes(desc: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC) -> u64 {
    let Some(host) = crate::host::host() else {
        return 0;
    };
    // SAFETY: a plain query on a live device.
    unsafe { host.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes }
}

impl HostTexture {
    /// The host copy of a title texture, made in host layout `layout`.
    pub(super) fn new(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let bytes = host_bytes(desc);
        HOST_TEXTURES[0].fetch_add(1, Relaxed);
        HOST_TEXTURES[1].fetch_add(bytes, Relaxed);
        let format = desc.Format.0 as u32;
        HostTexture {
            layouts: std::sync::Mutex::new(Layouts { all: layout, each: Vec::new() }),
            named: std::sync::atomic::AtomicU32::new(0),
            away: std::sync::atomic::AtomicBool::new(false),
            shape: shape_of(&texture, &desc),
            pooled: crate::poolheap::pooled(&texture),
            s3_upgraded_rtv: false,
            known_zero_at_birth: std::sync::atomic::AtomicBool::new(false),
            samples: desc.SampleDesc.Count,
            desc,
            clear_format: crate::barriers::clear_format(format),
            clear_color: None,
            zero_copy: std::sync::OnceLock::new(),
            zero_rtvs: std::sync::OnceLock::new(),
            zero_rtvs_failed: std::sync::atomic::AtomicU64::new(0),
            texture,
            bytes,
            flags: desc.Flags.0 as u32,
            format,
            filled: false,
            fed: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            list_wrote: std::sync::atomic::AtomicBool::new(false),
            casts: Box::default(),
            cast_viewed: std::sync::atomic::AtomicBool::new(false),
            rest: None,
            recorded_layout0: std::sync::atomic::AtomicU32::new(layout),
        }
    }

    /// The host copy of a title texture, made in host layout `layout`.
    #[cfg(test)]
    pub(crate) fn new_for_test(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> HostTexture {
        Self::new(texture, layout)
    }

    /// As [`HostTexture::new_for_test`], taken to lie in the alias pool.
    #[cfg(test)]
    pub(crate) fn new_pooled_for_test(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, layout: u32) -> Self {
        let mut copy = Self::new_for_test(texture, layout);
        copy.pooled = true;
        copy
    }

    /// A barrier recorded in some list leaves subresources `sub` in host
    /// layout `layout` (`crate::barriers::stated_layout`): noted when that
    /// covers subresource 0 ([`HostTexture::recorded_layout0`]).
    pub(crate) fn note_stated_layout0(&self, sub: [u32; 6], layout: u32) {
        if layout != crate::barriers::LAYOUT_KEEP && crate::barriers::subresource_in_range(self.shape(), sub, 0) {
            self.recorded_layout0.store(layout, std::sync::atomic::Ordering::Release);
        }
    }

    /// The last subresource-0 layout noted by
    /// [`HostTexture::note_stated_layout0`], the made layout before any.
    pub(crate) fn recorded_layout0(&self) -> u32 {
        self.recorded_layout0.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether it lies in the alias pool's heap, where its memory may be
    /// other members' too.
    pub(crate) fn pooled(&self) -> bool {
        self.pooled
    }

    /// A pooled UAV upgraded for discard-zero has the copy path's byte-zero semantics.
    pub(crate) fn pooled_clearable_uav(&self) -> bool {
        self.pooled && self.s3_upgraded_rtv
    }

    /// Atomically consumes the one-shot birth-zero guarantee on a freshly
    /// committed texture, returning `true` at most once.
    #[inline]
    pub(crate) fn take_known_zero_at_birth(&self) -> bool {
        // Disabled (matching LMB v0.8.0 P1-1): recording-time elision is unsafe
        // under out-of-order command list submission, list re-execution, and
        // DISCARD color-compression invalidation; keep ROP fast-clear instead.
        let _ = self.known_zero_at_birth.swap(false, std::sync::atomic::Ordering::AcqRel);
        false
    }

    /// Invalidates the birth-zero guarantee once any write, bind, feed, or
    /// non-elided barrier touches this texture.
    #[inline(never)]
    pub(crate) fn clear_known_zero_at_birth(&self) {
        if self.known_zero_at_birth.load(std::sync::atomic::Ordering::Relaxed) {
            self.known_zero_at_birth.store(false, std::sync::atomic::Ordering::Release);
        }
    }

    #[inline(never)]
    pub(super) fn init_s3_birth_state(&mut self, s3_upgraded_rtv: bool, r: &Resource) {
        use std::sync::atomic::Ordering::{Acquire, Release};
        self.s3_upgraded_rtv = s3_upgraded_rtv;
        let birth_zero = crate::barriers::s3_fast_clear_enabled()
            && !self.pooled
            && r.host.layout.load(Acquire) == crate::barriers::LAYOUT_UNDEFINED
            && self.format != 89
            && !r.host.evented.load(Acquire)
            && !r.host.locked.load(Acquire)
            && !r.host.host_written.load(Acquire);
        let _ = birth_zero;
        self.known_zero_at_birth.store(false, Release);
    }

    /// True when the texture has no non-zero creation clear color, so birth
    /// zero bytes match the color a discard-clear would write.
    #[inline]
    pub(crate) fn clear_color_is_zero(&self) -> bool {
        self.clear_color
            .is_none_or(|c| c.iter().all(|&v| v.to_bits() == 0))
    }

    /// Cached `(D3D12_RESOURCE_FLAGS, DXGI_FORMAT, SampleDesc.Count)` captured
    /// at creation for lock-free/COM-free `LAYOUT_UNDEFINED` discard checks.
    pub(crate) fn discard_zero_props(
        &self,
    ) -> (windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS, u32, u32) {
        (
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(self.flags as i32),
            self.format,
            self.samples,
        )
    }

    /// Cached host resource description captured once at creation.
    pub(crate) fn desc(&self) -> &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// Cached concrete RTV clear format (`None` for non-RTV / typeless BC / depth).
    pub(crate) fn clear_format(&self) -> Option<u32> {
        self.clear_format
    }

    /// The color in the title's creation clear value, when supplied.
    pub(crate) fn clear_color(&self) -> Option<[f32; 4]> {
        self.clear_color
    }

    /// Cached host allocation size in bytes (`GetResourceAllocationInfo` at creation).
    pub(crate) fn allocated_bytes(&self) -> u64 {
        self.bytes
    }

    /// Already-initialized [`ZeroCopyPlan`], if any, without triggering device queries.
    pub(crate) fn cached_zero_copy_plan(&self) -> Option<&ZeroCopyPlan> {
        self.zero_copy.get().and_then(Option::as_ref)
    }

    /// Lazily resolves and caches all subresource copyable footprints for
    /// single-plane uncompressed 1D/2D/3D textures via one `GetCopyableFootprints`
    /// call. Returns `None` for multi-plane, MSAA, BC, or exotic resources so the
    /// caller falls back cleanly without guessing.
    pub(crate) fn zero_copy_plan(&self, max_source_bytes: u64) -> Option<&ZeroCopyPlan> {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        };
        if let Some(cached) = self.zero_copy.get() {
            return cached.as_ref();
        }
        let host = crate::host::host()?;
        self.zero_copy
            .get_or_init(|| {
                let [mips, array_size, planes] = self.shape;
                if planes != 1 || self.samples != 1 {
                    return None;
                }
                if !matches!(
                    self.desc.Dimension,
                    D3D12_RESOURCE_DIMENSION_TEXTURE1D
                        | D3D12_RESOURCE_DIMENSION_TEXTURE2D
                        | D3D12_RESOURCE_DIMENSION_TEXTURE3D
                ) {
                    return None;
                }
                let total = mips.checked_mul(array_size)?;
                if total == 0 || total > 4096 {
                    return None;
                }
                let len = total as usize;
                let mut placed = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); len];
                let mut num_rows = vec![0u32; len];
                let mut row_bytes = vec![0u64; len];
                // SAFETY: plain device footprint query across `[0..total)` of `self.desc`.
                unsafe {
                    host.device.GetCopyableFootprints(
                        &self.desc,
                        0,
                        total,
                        0,
                        Some(placed.as_mut_ptr()),
                        Some(num_rows.as_mut_ptr()),
                        Some(row_bytes.as_mut_ptr()),
                        None,
                    );
                }
                let mut subs = Vec::with_capacity(len);
                for k in 0..len {
                    let fp = placed[k].Footprint;
                    let rows = num_rows[k];
                    let rb = row_bytes[k];
                    if fp.Width == 0
                        || fp.Height == 0
                        || fp.Depth == 0
                        || fp.RowPitch == 0
                        || rows != fp.Height
                        || u64::from(fp.RowPitch) > max_source_bytes
                        || rb > u64::from(fp.RowPitch)
                    {
                        return None;
                    }
                    subs.push(ZeroCopySubresource {
                        footprint: fp,
                        num_rows: rows,
                        row_bytes: rb,
                    });
                }
                Some(ZeroCopyPlan {
                    mips,
                    array_size,
                    planes,
                    subs: subs.into_boxed_slice(),
                })
            })
            .as_ref()
    }

    /// Lazily allocates and initializes persistent non-shader-visible CPU RTV
    /// handles for all `(mip, slice)` plane-0 targets of this texture so
    /// `clear_range_cached` skips per-frame `GetDesc` + `CreateRenderTargetView`.
    pub(crate) fn ensure_clear_rtvs(&self) -> Option<&CachedRtvViews> {
        use std::sync::atomic::Ordering::Relaxed;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_RENDER_TARGET_VIEW_DESC, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAGS, D3D12_RTV_DIMENSION_TEXTURE1D,
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY, D3D12_RTV_DIMENSION_TEXTURE2D, D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
            D3D12_RTV_DIMENSION_TEXTURE3D, D3D12_TEX1D_ARRAY_RTV, D3D12_TEX1D_RTV, D3D12_TEX2D_ARRAY_RTV,
            D3D12_TEX2D_RTV, D3D12_TEX3D_RTV, ID3D12Device,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;

        if let Some(cached) = self.zero_rtvs.get() {
            return cached.as_ref();
        }
        let [mips, slices, planes] = self.shape;
        let flags = D3D12_RESOURCE_FLAGS(self.flags as i32);
        let kind = crate::barriers::rtv_kind(self.desc.Dimension, self.desc.DepthOrArraySize > 1);
        let total = mips.checked_mul(slices).unwrap_or(0);
        let (Some(rtv_fmt_raw), Some(kind)) = (self.clear_format, kind) else {
            let _ = self.zero_rtvs.set(None);
            return None;
        };
        if planes != 1
            || self.samples != 1
            || total == 0
            || total > 4096
            || !flags.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
            || flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        {
            let _ = self.zero_rtvs.set(None);
            return None;
        }
        let tag = crate::frame::current().wrapping_add(1);
        if self.zero_rtvs_failed.load(Relaxed) == tag {
            return None;
        }
        let host = crate::host::host()?;
        let mut tex_dev: Option<ID3D12Device> = None;
        // SAFETY: plain device query on a live texture.
        let same_dev = unsafe { self.texture.GetDevice(&mut tex_dev) }.is_ok()
            && tex_dev
                .as_ref()
                .is_some_and(|d| d.as_raw() == host.device.as_raw());
        if !same_dev {
            let _ = self.zero_rtvs.set(None);
            return None;
        }
        let Some(handles) = DISCARD_RTV_ARENA
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc(&host.device, total as usize)
        else {
            self.zero_rtvs_failed.store(tag, Relaxed);
            return None;
        };

        // Wrap immediately so any race loser or unwind recycles slots via `Drop`.
        let views = CachedRtvViews { mips, slices, handles };
        let rtv_format = DXGI_FORMAT(rtv_fmt_raw as i32);
        for slice in 0..slices {
            for mip in 0..mips {
                let idx = (mip + slice * mips) as usize;
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.handles[idx] };
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: rtv_format, ..Default::default() };
                match kind {
                    crate::barriers::RtvKind::Texture3D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    crate::barriers::RtvKind::Texture2DArray => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    crate::barriers::RtvKind::Texture2D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    crate::barriers::RtvKind::Texture1DArray => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray =
                            D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    crate::barriers::RtvKind::Texture1D => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                }
                // SAFETY: exclusive arena CPU RTV slot, live resource and valid subresource view.
                unsafe {
                    host.device.CreateRenderTargetView(&self.texture, Some(&view), handle);
                }
            }
        }
        let _ = self.zero_rtvs.set(Some(views));
        self.zero_rtvs.get().and_then(Option::as_ref)
    }

    /// A texture of the layer's own that rests in legacy state `rest`
    /// ([`HostTexture::rest`]).
    pub(crate) fn own(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        let mut own = HostTexture::new(texture, crate::barriers::LAYOUT_COMMON);
        own.rest = Some(rest);
        own
    }

    /// The host copy of a resource object at a loaded handle
    /// (`crate::mips`): the handle's own texture, which rests in `rest`
    /// ([`HostTexture::rest`]). Its bytes on the card are counted with the
    /// handle's texture (`crate::texevents`), not here.
    pub(super) fn at_handle(texture: windows::Win32::Graphics::Direct3D12::ID3D12Resource, rest: u32) -> HostTexture {
        use std::sync::atomic::Ordering::Relaxed;
        let mut own = HostTexture::own(texture, rest);
        HOST_TEXTURES[1].fetch_sub(own.bytes, Relaxed);
        own.bytes = 0;
        own
    }

    /// The state it rests in, if it is a texture of the layer's own
    /// ([`HostTexture::rest`]).
    pub(crate) fn rest(&self) -> Option<u32> {
        self.rest
    }

    /// The layout each of its subresources has after the lists submitted
    /// so far ([`HostTexture::layouts`]), as barrier ranges: the whole
    /// texture, or each subresource by its index.
    pub(crate) fn layouts(&self) -> Vec<([u32; 6], u32)> {
        let layouts = self.layouts_used();
        if layouts.each.is_empty() {
            vec![(crate::barriers::WHOLE, layouts.all)]
        } else {
            layouts.each.iter().enumerate().map(|(i, &layout)| ([i as u32, 0, 0, 0, 0, 0], layout)).collect()
        }
    }

    /// A barrier of the title's in a list now submitted leaves the
    /// subresources `sub` (a barrier's range) in host layout `layout`.
    pub(crate) fn stated(&self, sub: [u32; 6], layout: u32) {
        let [mips, slices, planes] = self.shape;
        let mut layouts = self.layouts_used();
        if sub[1] == 0 && sub[0] == u32::MAX {
            layouts.all = layout;
            layouts.each.clear();
            return;
        }
        if layouts.each.is_empty() {
            if layouts.all == layout {
                return;
            }
            layouts.each = vec![layouts.all; (mips * slices * planes) as usize];
        }
        if sub[1] == 0 {
            if let Some(l) = layouts.each.get_mut(sub[0] as usize) {
                *l = layout;
            }
        } else {
            for plane in sub[4]..(sub[4] + sub[5]).min(planes) {
                for slice in sub[2]..(sub[2] + sub[3]).min(slices) {
                    for mip in sub[0]..(sub[0] + sub[1]).min(mips) {
                        layouts.each[(mip + slice * mips + plane * mips * slices) as usize] = layout;
                    }
                }
            }
        }
        if layouts.each.iter().all(|&l| l == layout) {
            layouts.all = layout;
            layouts.each.clear();
        }
    }

    /// The layout of flattened subresource `subresource` after the lists
    /// submitted so far, or `None` if out of range for `self.shape`.
    pub(crate) fn layout_of(&self, subresource: u32) -> Option<u32> {
        let [mips, slices, planes] = self.shape;
        let total = mips.checked_mul(slices)?.checked_mul(planes)?;
        if subresource >= total {
            return None;
        }
        let layouts = self.layouts_used();
        if layouts.each.is_empty() {
            Some(layouts.all)
        } else {
            layouts.each.get(subresource as usize).copied()
        }
    }

    /// Its layouts, for a use to come: a barrier of the title's in a list
    /// about to be sent, what the layer records of its own, or a use in a list
    /// being recorded ([`HostTexture::used`]). An evicted texture's memory is
    /// asked back first.
    pub(super) fn layouts_used(&self) -> std::sync::MutexGuard<'_, Layouts> {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        self.named.store(crate::coldtargets::now(), Ordering::Relaxed);
        if self.away.load(Ordering::Relaxed) {
            self.bring_back();
        }
        layouts
    }

    /// A list being recorded uses it (`crate::host::HostList::uses`): a view
    /// in a table a shader declares, read or not, or a copy the layer records
    /// out of it (`crate::texture::alias`), which asks for no layouts. Noted
    /// once a look, under the lock: an eviction at the same time either finds
    /// the note or is found here.
    #[inline]
    pub(crate) fn used(&self) {
        if self.named() != crate::coldtargets::now() {
            drop(self.layouts_used());
        }
    }

    /// Under the layouts' lock.
    #[cold]
    pub(super) fn bring_back(&self) {
        let started = std::time::Instant::now();
        if !crate::residency::bring_back(&self.texture) {
            return; // Said there. Its next use asks again.
        }
        self.away.store(false, Ordering::Relaxed);
        crate::coldtargets::not_away(self.bytes, true);
        tracing::info!(
            texture = self.said(),
            mb = self.bytes >> 20,
            us = started.elapsed().as_micros() as u64,
            "alias pool: an evicted copy's memory asked back"
        );
    }

    /// Evicts it, if the title has it whole in no layout and nothing used
    /// it since look `named`. The lock is held over the call: a list that
    /// uses it meanwhile waits, and finds it evicted.
    pub(crate) fn evict_at_rest(&self, named: u32) -> bool {
        let layouts = self.layouts.lock().unwrap_or_else(|e| e.into_inner());
        let rests = layouts.unlaid() && self.named() == named && !self.away();
        if rests && crate::residency::evict(&self.texture) {
            crate::coldtargets::away(self.bytes);
            self.away.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Whether the title's last barriers left it whole in no layout: what it
    /// holds is given up, and its next use begins with a barrier.
    pub(crate) fn in_no_layout(&self) -> bool {
        self.layouts.lock().unwrap_or_else(|e| e.into_inner()).unlaid()
    }

    pub(crate) fn named(&self) -> u32 {
        self.named.load(Ordering::Relaxed)
    }

    pub(crate) fn away(&self) -> bool {
        self.away.load(Ordering::Relaxed)
    }

    /// The bytes the host gives it.
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Its size, format and flags, for a line of the log.
    pub(crate) fn said(&self) -> String {
        format!("{}x{}x{} f{} flags {:#x}", self.desc.Width, self.desc.Height, self.desc.DepthOrArraySize, self.format, self.flags)
    }

    /// Its mips, array slices and planes.
    pub(crate) fn shape(&self) -> [u32; 3] {
        self.shape
    }

    /// The formats outside its family it was made castable to
    /// ([`HostTexture::casts`]).
    pub(crate) fn casts(&self) -> &[u32] {
        &self.casts
    }

    /// A view in one of its castable formats was made of it: counted once.
    pub(crate) fn note_cast_view(&self) {
        if !self.cast_viewed.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::formatviews::add(crate::formatviews::N::AliveViewed, 1);
        }
    }

    /// The host texture's resource flags ([`HostTexture::flags`]).
    pub(crate) fn flags(&self) -> u32 {
        self.flags
    }

    /// Whether its contents come from title memory: the host GPU neither
    /// renders to it nor writes it (no target, depth or unordered access
    /// flag), as `crate::texture::title_written` asks the texture.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_written(&self) -> bool {
        const TARGET_DEPTH_UNORDERED: u32 = 0x7;
        self.flags & TARGET_DEPTH_UNORDERED == 0
    }

    /// Whether its contents go up at the title's events ([`HostTexture::fed`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Its contents go up at the title's events from now on; whether they
    /// did before.
    pub(crate) fn feed(&self) -> bool {
        self.fed.swap(true, std::sync::atomic::Ordering::Relaxed)
    }

    /// Diagnostics: a list records it in a write state ([`HostTexture::list_wrote`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_list_write(&self) {
        self.list_wrote.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Diagnostics: whether a list recorded it in a write state since the
    /// last ask.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn take_list_write(&self) -> bool {
        self.list_wrote.swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for HostTexture {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.flags & 0x3 != 0 {
            crate::host::invalidate_target_views();
        }
        HOST_TEXTURES[0].fetch_sub(1, Relaxed);
        HOST_TEXTURES[1].fetch_sub(self.bytes, Relaxed);
        if self.away() {
            crate::coldtargets::not_away(self.bytes, false);
        }
        if !self.casts.is_empty() {
            use crate::formatviews::{N, sub};
            sub(N::Alive, 1);
            sub(N::AliveBytes, self.bytes);
            if self.cast_viewed.load(Relaxed) {
                sub(N::AliveViewed, 1);
            }
        }
    }
}

// One host device per process. Zero means unknown. Never cache a failed query.
pub(super) static PLANE_COUNTS: [AtomicU8; 192] = [const { AtomicU8::new(0) }; 192];

pub(super) fn plane_count(cache: &[AtomicU8], format: i32, ask: impl FnOnce() -> Option<u8>) -> u8 {
    let slot = cache.get(format as usize);
    if let Some(n) = slot.map(|s| s.load(Ordering::Relaxed)).filter(|&n| n != 0) {
        return n;
    }
    let Some(n) = ask().filter(|&n| n != 0) else { return 1 };
    if let Some(slot) = slot {
        slot.store(n, Ordering::Relaxed);
    }
    n
}

#[test]
pub(super) fn plane_cache_retries_failure_and_bypasses_unknown_formats() {
    let cache = [AtomicU8::new(0)];
    assert_eq!(plane_count(&cache, 0, || None), 1);
    assert_eq!(plane_count(&cache, 0, || Some(2)), 2);
    assert_eq!(plane_count(&cache, 0, || unreachable!()), 2);
    assert_eq!(plane_count(&cache, 1, || Some(3)), 3);
    assert_eq!(plane_count(&cache, -1, || None), 1);
}

/// The mips, array slices (one for a volume) and planes of host texture
/// `texture`, of description `desc`.
pub(super) fn shape_of(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> [u32; 3] {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_DATA_FORMAT_INFO, D3D12_FEATURE_FORMAT_INFO, D3D12_RESOURCE_DIMENSION_TEXTURE3D, ID3D12Device,
    };
    let planes = plane_count(&PLANE_COUNTS, desc.Format.0, || {
        let mut info = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 1 };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain queries on a live texture, with a sized format structure.
        unsafe {
            texture.GetDevice(&mut device).ok()?;
            device?.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut info).cast(), size_of_val(&info) as u32).ok()?;
        }
        Some(info.PlaneCount)
    });
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    [u32::from(desc.MipLevels).max(1), slices.max(1), u32::from(planes)]
}

/// How many textures placed in title memory have a resource of ours
/// for the memory line.
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_textures() -> u64 {
    PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner()).values().map(|v| v.len() as u64).sum()
}

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    Some(&hosted(resource(this))?.0.texture)
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    let host = Arc::clone(&hosted(resource(this))?.0);
    if made_for_views(this) {
        // As in host_side, acquire ownership before releasing the placed pin.
        handed_off(this);
    }
    Some(host)
}
