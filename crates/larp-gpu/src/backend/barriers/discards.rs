//! Discarded textures, filled with zeros where the console would.

use super::*;

#[cfg(any(test, feature = "diagnostics"))]
pub(super) static KNOWN_ZERO_ELIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note_known_zero_elided() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    #[cfg(any(test, feature = "diagnostics"))]
    KNOWN_ZERO_ELIDED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.load(Relaxed) && !SAID.swap(true, Relaxed) {
        tracing::info!("alias pool: KnownZero elided birth discard-zero on freshly committed texture (said once)");
    }
}

/// Whether host entry `t` takes its texture into use out of the undefined
/// layout with the discard flag, into a layout the title does not then
/// write by draws, clears, copies or resolves (`written`: the title's
/// layout is one it writes in, [`written_layout`]); unordered access counts
/// as read here (its shaders may read texels they did not write).
#[cfg(test)]
pub(super) fn discards_into_shader_use(t: &Texture, written: bool) -> bool {
    t.flags & BARRIER_FLAG_DISCARD != 0
        && t.layout[0] == LAYOUT_UNDEFINED
        && t.layout[1] != LAYOUT_UNDEFINED
        && (!written || matches!(t.layout[1], LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS))
}

/// What becomes of an alias-pool texture at a title entry that takes it into
/// use out of the undefined layout ([`taken`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Taken {
    /// Given zeros, by a clear of it as a render target.
    Cleared,
    /// Given zeros, by a copy: one that shaders write and that is no render
    /// target (or on a compute list where RTV clears are illegal).
    Copied,
    /// Discarded into a layout only draws, clears, copies or resolves write it in.
    Written,
    /// With no discard flag.
    Kept,
    /// Of several samples.
    Samples,
    /// A depth texture, a render target of an un-clearable typeless format,
    /// or one that neither draws nor shaders write.
    Other,
}

pub(super) fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
    compute: bool,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    };
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(
        layout[1],
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
    );
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    let depth = made.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    let uav = made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    Some(if flags & BARRIER_FLAG_DISCARD == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if !compute && target && !depth && clear_format(format).is_some() {
        Taken::Cleared
    } else if uav && (!target || compute) && !depth {
        Taken::Copied
    } else {
        Taken::Other
    })
}

/// True when `layout` is a strictly read-only enhanced-barrier layout.
#[inline]
pub(super) fn pure_read_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | LAYOUT_DIRECT_GENERIC_READ
            | LAYOUT_DIRECT_SHADER_RESOURCE
            | LAYOUT_DIRECT_COPY_SOURCE
            | LAYOUT_COMPUTE_GENERIC_READ
            | LAYOUT_COMPUTE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_COPY_SOURCE
    )
}

pub(super) fn uncompressed_texel_bytes(format: u32) -> Option<u64> {
    match format {
        1..=4 => Some(16),
        5..=8 => Some(12),
        9..=18 | 20..=22 => Some(8),
        19 | 23..=47 | 87..=93 => Some(4),
        48..=59 | 85..=86 | 115 => Some(2),
        60..=65 => Some(1),
        _ => None,
    }
}

pub(super) fn zeroed_range_bytes(copy: &crate::resource::HostTexture, sub: [u32; 6]) -> u64 {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    if let Some(plan) = copy.cached_zero_copy_plan()
        && plan.planes == 1
    {
        let (mip_range, slice_range) = clear_ranges(plan.mips, plan.array_size, sub);
        let mut total = 0u64;
        for slice in slice_range {
            for mip in mip_range.clone() {
                if let Some(s) = plan.subs.get((mip + slice * plan.mips) as usize) {
                    let slice_bytes = u64::from(s.num_rows)
                        .saturating_mul(u64::from(s.footprint.Depth))
                        .saturating_mul(s.row_bytes);
                    total = total.saturating_add(slice_bytes);
                }
            }
        }
        return total;
    }
    let [mips, slices, _] = copy.shape();
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return 0;
    }
    let desc = copy.desc();
    if let Some(bpp) = uncompressed_texel_bytes(desc.Format.0 as u32) {
        let mut per_slice = 0u64;
        let is_3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let base_depth = u64::from(desc.DepthOrArraySize.max(1));
        for mip in mip_range {
            let w = (desc.Width >> mip).max(1);
            let h = u64::from((desc.Height >> mip).max(1));
            let d = if is_3d { (base_depth >> mip).max(1) } else { 1 };
            per_slice = per_slice.saturating_add(w.saturating_mul(h).saturating_mul(d).saturating_mul(bpp));
        }
        return per_slice.saturating_mul(slice_range.len() as u64);
    }
    copy.allocated_bytes()
}

pub(super) fn note_taken(taken: Taken, copy: &crate::resource::HostTexture, sub: [u32; 6], final_layout: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ZEROED_BYTES: AtomicU64 = AtomicU64::new(0);
    static PURE_READ_FINAL: AtomicU64 = AtomicU64::new(0);
    static WRITABLE_FINAL: AtomicU64 = AtomicU64::new(0);
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if matches!(taken, Taken::Cleared | Taken::Copied) {
        ZEROED_BYTES.fetch_add(zeroed_range_bytes(copy, sub), Relaxed);
        if pure_read_layout(final_layout) {
            PURE_READ_FINAL.fetch_add(1, Relaxed);
        } else {
            WRITABLE_FINAL.fetch_add(1, Relaxed);
        }
    }
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |taken: Taken| SEEN[taken as usize].load(Relaxed);
        let bytes = ZEROED_BYTES.load(Relaxed);
        let pure_read = PURE_READ_FINAL.load(Relaxed);
        let writable = WRITABLE_FINAL.load(Relaxed);
        tracing::info!(
            zeroed_bytes = bytes,
            pure_read_final_layout = pure_read,
            writable_final_layout = writable,
            "alias pool: of the first {SAID_AT} times the title took a texture that shares memory into use, {} were given \
             zeros by a clear and {} by a copy ({} bytes total; {} pure_read_final_layout, {} writable_final_layout); left \
             holding what shares their memory: {} discarded to be drawn, cleared or copied into, {} with no discard, {} of \
             several samples, {} depth textures, typeless targets and others (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            bytes,
            pure_read,
            writable,
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// Concrete `DXGI_FORMAT` raw value suitable for a zero `ClearRenderTargetView`
/// of a colour render target of `format`, or `None` for typeless formats that
/// cannot take a colour RTV (96-bit RGB, depth-stencil, or BC block-compressed).
pub(crate) fn clear_format(format: u32) -> Option<u32> {
    match format {
        1 => Some(2),   // R32G32B32A32_TYPELESS -> R32G32B32A32_FLOAT
        9 => Some(10),  // R16G16B16A16_TYPELESS -> R16G16B16A16_FLOAT
        15 => Some(16), // R32G32_TYPELESS -> R32G32_FLOAT
        23 => Some(24), // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => Some(28), // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => Some(34), // R16G16_TYPELESS -> R16G16_FLOAT
        39 => Some(41), // R32_TYPELESS -> R32_FLOAT
        48 => Some(49), // R8G8_TYPELESS -> R8G8_UNORM
        53 => Some(54), // R16_TYPELESS -> R16_FLOAT
        60 => Some(61), // R8_TYPELESS -> R8_UNORM
        90 => Some(87), // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => Some(88), // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        5 | 19 | 44 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => None,
        _ => Some(format),
    }
}

/// True when raw `DXGI_FORMAT` `format` is any `DXGI_FORMAT_*_TYPELESS` value.
pub(crate) const fn is_typeless_format(format: u32) -> bool {
    matches!(
        format,
        1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97
    )
}

/// Validates a concrete colour RTV `DXGI_FORMAT` from a title's `D3D12_CLEAR_VALUE.Format`.
pub(crate) const fn clear_format_from_clear_value(clear_fmt: u32) -> Option<u32> {
    if clear_fmt == 0 || is_typeless_format(clear_fmt) {
        return None;
    }
    if matches!(
        clear_fmt,
        6..=8 | 20..=22 | 40 | 45..=47 | 55 | 71..=84 | 95..=99 | 100..=114 | 116..
    ) {
        return None;
    }
    Some(clear_fmt)
}

/// Cache a lazily allocated resource once it succeeds, retrying failed
/// allocations on later frames (at most once per `frame`).
pub(super) fn kept_once_retry<'a, T>(
    cell: &'a std::sync::OnceLock<T>,
    failed: &std::sync::atomic::AtomicU64,
    frame: u64,
    make: impl FnOnce() -> Option<T>,
) -> Option<&'a T> {
    use std::sync::atomic::Ordering::Relaxed;
    if let Some(value) = cell.get() {
        return Some(value);
    }
    let tag = frame.wrapping_add(1);
    if failed.load(Relaxed) == tag {
        return None;
    }
    match make() {
        Some(value) => {
            let _ = cell.set(value);
            cell.get()
        }
        None => {
            failed.store(tag, Relaxed);
            None
        }
    }
}

/// The bytes of [`zero_texels`].
pub(super) const ZERO_TEXELS: u64 = 8 << 20;

/// [`ZERO_TEXELS`] bytes of zeros in the card's memory: a committed buffer
/// as the system made it (zeroed), which nothing writes. Made at the first
/// successful call; a failure is retried at most once a frame.
pub(super) fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    kept_once_retry(&ZEROS, &FAILED, crate::frame::current(), || {
        let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        crate::host::name(&zeros, || "zeros for the alias pool's discarded textures".to_owned());
        Some(zeros)
    })
}

/// The boxes `[y, z, height, depth]` (texel rows and slices) in which a
/// subresource of `height` rows of `pitch` bytes and `depth` slices is
/// filled from [`ZERO_TEXELS`] bytes: whole slices, as many as fit, or rows
/// of one slice. (A 3840x2160 target of 8 bytes a texel is 63 MB: a buffer
/// as large would take memory from the card the pool is shared to save.)
pub(super) fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height.max(1), (ZERO_TEXELS / slice.max(1)).clamp(1, u64::from(u32::MAX)) as u32)
    } else {
        ((ZERO_TEXELS / u64::from(pitch.max(1))).clamp(1, u64::from(u32::MAX)) as u32, 1)
    };
    (0..depth).step_by(slices as usize).flat_map(move |z| {
        (0..height).step_by(rows as usize).map(move |y| [y, z, rows.min(height - y), slices.min(depth - z)])
    })
}

/// Classifies `read`'s `LAYOUT_UNDEFINED` transitions into S3 ROP fast-clears
/// (`read.zeroed`) or zero-buffer copies (`read.copied`) using cached metadata
/// on `HostTexture` — zero per-barrier COM `GetDesc`/`GetPrivateData` calls.
/// Keeps `DiscardZeroMode::Auto => pooled()` on all vendors.
pub(super) fn discard_zero_plan(read: &mut Read, compute: bool) {
    read.zeroed.clear();
    read.copied.clear();
    read.promoted_clears.clear();
    let mode = discard_zero_mode();
    let s3_on = s3_fast_clear_enabled();
    for (i, (t, &(at, _written))) in read.textures.iter().zip(&read.says).enumerate() {
        let copy = &read.copies[at];
        let mut elided_known_zero = false;
        if t.layout[0] == LAYOUT_UNDEFINED && t.layout[1] != LAYOUT_UNDEFINED {
            let (made_flags, format, samples) = copy.discard_zero_props();
            if should_zero_on_discard(mode, || copy.pooled())
                && let Some(kind) = taken(t.layout, t.flags, made_flags, format, samples, compute)
            {
                if matches!(kind, Taken::Cleared | Taken::Copied)
                    && s3_on
                    && copy.clear_color_is_zero()
                    && copy.take_known_zero_at_birth()
                {
                    elided_known_zero = true;
                    note_known_zero_elided();
                } else {
                    note_taken(kind, copy, t.sub, t.layout[1]);
                    match kind {
                        Taken::Cleared => {
                            if copy.pooled_clearable_uav() {
                                read.promoted_clears.push(i);
                            }
                            read.zeroed.push(i);
                        }
                        Taken::Copied => read.copied.push(i),
                        _ => {}
                    }
                }
            }
        }
        if !elided_known_zero {
            copy.clear_known_zero_at_birth();
        }
    }
}

/// Companion ROP-scoped global barrier emitted for S3 `Taken::Cleared` picks
/// entering from `LAYOUT_UNDEFINED` without a uniform prior in-list layout.
/// Flushes all prior writers into `RENDER_TARGET` without stalling unrelated
/// post-barrier stages like `FULL`.
pub(super) const FLUSH_FOR_RT_CLEAR: Global = Global {
    sync: [SYNC_ALL, SYNC_RENDER_TARGET],
    access: [ACCESS_COMMON, ACCESS_COMMON],
};

pub(super) fn ensure_rt_clear_flush(kept: &mut Vec<Global>) {
    if !kept.iter().any(|&g| g == FULL || g == FLUSH_FOR_RT_CLEAR) {
        kept.push(FLUSH_FOR_RT_CLEAR);
    }
}

pub(super) fn ensure_memory_drain(kept: &mut Vec<Global>, textures: &[Texture], cleared: &[usize], copied_picks: &[usize]) -> bool {
    if cleared.iter().chain(copied_picks).any(|&i| textures[i].sync[0] == SYNC_NONE) {
        kept.clear();
        kept.push(FULL);
        true
    } else {
        false
    }
}

/// Returns `(SyncAfter, AccessAfter)` for the restore barrier emitted after an
/// injected `ClearRenderTargetView` or `CopyTextureRegion`.
#[inline]
pub(super) const fn post_zero_after(sync_after: u32, access_after: u32) -> (u32, u32) {
    if sync_after == SYNC_NONE {
        (SYNC_ALL, ACCESS_COMMON)
    } else {
        (sync_after, access_after)
    }
}

pub(super) fn subresource_ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b {
        return true;
    }
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

pub(super) fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && subresource_ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    if textures
        .iter()
        .any(|e| of(e) && e.sub == t.sub && (e.sync[0] == SYNC_SPLIT || e.sync[1] == SYNC_SPLIT))
    {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

#[derive(Default)]
pub(super) struct BatchScratch {
    pub(super) cleared: Vec<usize>,
    pub(super) needs_rt_flush: bool,
    pub(super) dropped: Vec<bool>,
    pub(super) then: Vec<Texture>,
    pub(super) first: Vec<Texture>,
    pub(super) to_copy: Vec<Texture>,
    pub(super) from_copy: Vec<Texture>,
    pub(super) copied_picks: Vec<usize>,
}

impl BatchScratch {
    pub(super) fn new() -> Self {
        Self::default()
    }

    pub(super) fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.needs_rt_flush = false;
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

pub(super) fn zeroed_batch(
    textures: &[Texture],
    zeroed: &[usize],
    promoted_clears: &[usize],
    s3_enabled: bool,
    scratch: &mut BatchScratch,
) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let fin = textures[last];
        let (after_sync, after_access) = post_zero_after(fin.sync[1], fin.access[1]);
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, after_sync],
            access: [ACCESS_RENDER_TARGET, after_access],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if scratch.cleared.contains(&idx) {
            let promoted = promoted_clears.contains(&idx);
            let scoped_clear = (s3_enabled || promoted) && t.sync[0] != SYNC_SPLIT && t.sync[1] != SYNC_SPLIT;
            if scoped_clear {
                // UNDEFINED needs NO_ACCESS; drain alias writers via FLUSH_FOR_RT_CLEAR.
                e.sync[0] = SYNC_ALL;
                e.access[0] = ACCESS_NO_ACCESS;
                scratch.needs_rt_flush = true;
            }
            e.layout[1] = LAYOUT_RENDER_TARGET;
            e.access[1] = ACCESS_RENDER_TARGET;
            e.sync[1] = SYNC_RENDER_TARGET;
        }
        scratch.first.push(e);
    }
}

pub(super) fn copied_batch(textures: &[Texture], copied: &[usize], compute: bool, scratch: &mut BatchScratch) {
    let (there, back, picks) = (&mut scratch.to_copy, &mut scratch.from_copy, &mut scratch.copied_picks);
    there.clear();
    back.clear();
    picks.clear();
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        picks.push(i);
        let (after_sync, after_access) = post_zero_after(t.sync[1], t.access[1]);
        let mut to = Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [after_access, ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        };
        let mut from = Texture {
            sync: [SYNC_COPY, after_sync],
            access: [ACCESS_COPY_DEST, after_access],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        };
        if compute {
            to = sanitize_compute_texture(&to);
            from = sanitize_compute_texture(&from);
        }
        there.push(to);
        back.push(from);
    }
}

pub(super) fn prepare_copy_transitions(first: &mut [Texture], to_copy: &[Texture]) {
    for copy in to_copy {
        if let Some(last) = first.iter_mut().rfind(|t| t.resource == copy.resource && t.sub == copy.sub)
            && last.sync[1] == SYNC_NONE
        {
            (last.sync[1], last.access[1]) = post_zero_after(last.sync[1], last.access[1]);
        }
    }
}

pub(super) fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    promoted_clears: &[usize],
    s3_enabled: bool,
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        scratch.cleared.clear();
        scratch.needs_rt_flush = false;
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch(textures, zeroed, promoted_clears, s3_enabled, scratch);
    Some(())
}

pub(super) fn fallback_promoted_clears(copied: &mut Vec<usize>, promoted: &[usize]) {
    if !promoted.is_empty() {
        copied.extend_from_slice(promoted);
        copied.sort_unstable();
    }
}

/// The plane-0 mips and slices cleared or zero-copied for a barrier's range `sub`.
pub(super) fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if mips == 0 || slices == 0 {
        return (0..0, 0..0);
    }
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let plane0_total = u64::from(mips) * u64::from(slices);
        if u64::from(sub[0]) >= plane0_total {
            return (0..0, 0..0);
        }
        let (mip, slice) = (sub[0] % mips, sub[0] / mips);
        (mip..mip + 1, slice..slice + 1)
    } else if sub[4] > 0 {
        (0..0, 0..0)
    } else {
        (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices))
    }
}

pub(super) fn cleared_slots(
    copies: &[std::sync::Arc<crate::resource::HostTexture>],
    says: &[(usize, bool)],
    textures: &[Texture],
    zeroed: &[usize],
) -> usize {
    let mut needed = 0usize;
    for &i in zeroed {
        let Some(&(at, _)) = says.get(i) else { continue };
        let Some(host_tex) = copies.get(at) else { continue };
        if host_tex.ensure_clear_rtvs().is_some() {
            continue;
        }
        let [mips, slices, _] = host_tex.shape();
        let (mip_range, slice_range) = clear_ranges(mips, slices, textures[i].sub);
        needed = needed.max(mip_range.len() * slice_range.len());
    }
    needed
}

pub(super) fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held)| *held < capacity as u32) {
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity.max(16) as u32,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            *views = Some((made, capacity.max(16) as u32));
        }
        Ok(())
    })
}

thread_local! {
    pub(super) static RTV_VIEWS: std::cell::RefCell<Option<(windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap, u32)>> =
        const { std::cell::RefCell::new(None) };
    pub(super) static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

pub(crate) fn rtv_kind(
    dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION,
    array: bool,
) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

pub(super) fn clear_range_cached(
    list: &ID3D12GraphicsCommandList7,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
) {
    let [mips, slices, _] = host_tex.shape();
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    if mip_range.is_empty() || slice_range.is_empty() {
        return;
    }
    let color = if host_tex.pooled_clearable_uav() { [0.0; 4] } else { host_tex.clear_color().unwrap_or([0.0; 4]) };
    if let Some(cached) = host_tex.ensure_clear_rtvs() {
        for mip in mip_range {
            for slice in slice_range.clone() {
                if let Some(handle) = cached.handle(mip, slice) {
                    // SAFETY: persistent non-shader-visible CPU RTV handle for live `host_tex`.
                    unsafe { list.ClearRenderTargetView(handle, &color, None) };
                }
            }
        }
        return;
    }
    clear_range_fallback(list, &host_tex.texture, host_tex.desc(), host_tex.clear_format(), color, mip_range, slice_range);
}

pub(super) fn clear_range_fallback(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    rtv_format: Option<u32>,
    color: [f32; 4],
    mip_range: std::ops::Range<u32>,
    slice_range: std::ops::Range<u32>,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(rtv_format) = rtv_format else { return };
    let rtv_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(rtv_format as i32);
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some((heap, _)) = held.as_ref() else { return };
        // SAFETY: plain queries of a live heap and device.
        let (start, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: rtv_format, ..Default::default() };
                match rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) {
                    Some(RtvKind::Texture3D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    Some(RtvKind::Texture2DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture2D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture1DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    Some(RtvKind::Texture1D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                    None => return,
                }
                // SAFETY: exclusive slot in thread-local heap, live resource and view.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &color, None);
                }
            }
        }
    });
}

pub(super) fn copy_zeros_cached(
    list: &ID3D12GraphicsCommandList7,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(plan) = host_tex.zero_copy_plan(ZERO_TEXELS).filter(|p| p.planes == 1) else {
        copy_zeros_fallback(list, &host_tex.texture, host_tex.desc(), sub, zeros);
        return;
    };
    let (mip_range, slice_range) = clear_ranges(plan.mips, plan.array_size, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * plan.mips)) {
        let Some(sub_plan) = plan.subs.get(index as usize) else {
            continue;
        };
        let fp = sub_plan.footprint;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&host_tex.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(fp.Height, fp.Depth.max(1), fp.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..fp },
                    },
                },
            };
            // SAFETY: an open list, live texture and never-released zero buffer.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

pub(super) fn copy_zeros_fallback(
    list: &ID3D12GraphicsCommandList7,
    texture: &ID3D12Resource,
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut rows = 0u32;
        // SAFETY: plain query for one subresource.
        unsafe { host.device.GetCopyableFootprints(desc, index, 1, 0, Some(&mut whole), Some(&mut rows), None, None) };
        if whole.Footprint.Width == 0 || rows != whole.Footprint.Height || whole.Footprint.RowPitch == 0 || u64::from(whole.Footprint.RowPitch) > ZERO_TEXELS {
            continue;
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth.max(1), whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: an open list, live texture and never-released zero buffer.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

pub(super) fn zero_textures(list: &HostList, read: &mut Read) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    let needed = cleared_slots(&read.copies, &read.says, &read.textures, &read.zeroed);
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let s3_enabled = s3_fast_clear_enabled();
        let planned = zero_plan(
            &read.textures,
            &read.zeroed,
            &read.promoted_clears,
            s3_enabled,
            needed,
            reserve_views,
            scratch,
        );
        if planned.is_none() {
            fallback_promoted_clears(&mut read.copied, &read.promoted_clears);
            if !SKIPPED.load(Relaxed) {
                SKIPPED.store(true, Relaxed);
                tracing::warn!("alias pool: RTV allocation failed; promoted UAVs use zero copies (said once)");
            }
        }
        let zeros = (!read.copied.is_empty()).then(zero_texels).flatten();
        if zeros.is_some() {
            copied_batch(&read.textures, &read.copied, list.compute, scratch);
        } else {
            scratch.to_copy.clear();
            scratch.from_copy.clear();
            scratch.copied_picks.clear();
        }
        let _ = (!s3_enabled || !scratch.copied_picks.is_empty())
            && ensure_memory_drain(&mut read.kept, &read.textures, &scratch.cleared, &scratch.copied_picks);
        if scratch.needs_rt_flush {
            ensure_rt_clear_flush(&mut read.kept);
        }
        let first = if planned.is_some() { &mut scratch.first } else { &mut read.textures };
        prepare_copy_transitions(first, &scratch.to_copy);
        record(&list.list7, &read.kept, first);
        for &i in &scratch.cleared {
            if let Some(&(at, _)) = read.says.get(i)
                && let Some(host_tex) = read.copies.get(at)
            {
                clear_range_cached(&list.list7, host_tex, read.textures[i].sub);
                DISCARD_ZEROED.fetch_add(1, Relaxed);
            }
        }
        if let Some(zeros) = zeros
            && !scratch.to_copy.is_empty()
        {
            record(&list.list7, &[], &scratch.to_copy);
            for (t, &pick_idx) in scratch.to_copy.iter().zip(&scratch.copied_picks) {
                if let Some(&(at, _)) = read.says.get(pick_idx)
                    && let Some(host_tex) = read.copies.get(at)
                {
                    copy_zeros_cached(&list.list7, host_tex, t.sub, zeros);
                    DISCARD_ZEROED.fetch_add(1, Relaxed);
                }
            }
            scratch.then.append(&mut scratch.from_copy);
        }
        if !scratch.then.is_empty() {
            record(&list.list7, &[], &scratch.then);
        }
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: a render target discarded into shader use is fast-cleared to zero by ROP (LARP_DISCARD_ZERO, said once)"
            );
        }
    });
}

/// Title clears recorded as whole-view clears ([`s3_fast_clear_enabled`]),
/// since the start: render target views, depth views.
pub(crate) static S3_FAST_CLEARS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether one of `rects` (left, top, right, bottom; D3D12 clips a clear's
/// rectangles to its view) covers every texel of a view `width` by
/// `height` texels: the clear of the rectangles then clears what a clear of
/// the whole view does. An empty list or a zero-sized view never counts
/// (the caller has no rectangles to drop, or no extent to prove). Only one
/// rectangle covering by itself counts; a union of several is not proved.
pub(crate) fn clear_rects_cover(rects: impl IntoIterator<Item = [i32; 4]>, width: u64, height: u32) -> bool {
    if width == 0 || height == 0 {
        return false;
    }
    let (width, height) = (i64::try_from(width).unwrap_or(i64::MAX), i64::from(height));
    rects.into_iter().any(|[left, top, right, bottom]| {
        left <= 0 && top <= 0 && i64::from(right) >= width && i64::from(bottom) >= height
    })
}

/// The extent of mip `mip` of a texture of `width` by `height` texels at mip
/// zero: each halved per mip, never below one. `None` past the last mip.
pub(crate) fn mip_extent(width: u64, height: u32, mips: u16, mip: u32) -> Option<(u64, u32)> {
    if mip >= u32::from(mips.max(1)) || mip >= 64 {
        return None;
    }
    Some(((width >> mip).max(1), (height.checked_shr(mip).unwrap_or(0)).max(1)))
}

pub(super) fn subresources_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a[1] == 0 || b[1] == 0 {
        // Never guess the flattened index of a mip/slice/plane rectangle.
        return a[1] != b[1] || a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES || a[0] == b[0];
    }
    // A malformed range offers no proof of disjointness.
    let valid = |r: [u32; 6]| [0, 2, 4].into_iter().all(|i| r[i + 1] != 0 && r[i].checked_add(r[i + 1]).is_some());
    !valid(a) || !valid(b) || [0, 2, 4].into_iter().all(|i| a[i] < b[i] + b[i + 1] && b[i] < a[i] + a[i + 1])
}

/// `LARP_COALESCE_MIXED_BARRIERS` (default on; `0`/`off`/`false`/`no`
/// turns it off): a title call with globals joins a pending batch that
/// holds only texture transitions (or a texture prefix and globals) as one
/// `Barrier` call, the textures' group kept ahead of the globals' group
/// ([`record_ordered`]). Never across a read/write hazard ([`mixed_hazard`]).
/// Adapted from VODKA v0.7.7 (`2898e85` G4, GPL-3.0-or-later).
pub(crate) fn mixed_barriers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = runtime_switch_on(std::env::var("LARP_COALESCE_MIXED_BARRIERS").ok().as_deref());
        tracing::info!(on, "barriers: ordered texture-then-global coalescing (LARP_COALESCE_MIXED_BARRIERS)");
        on
    })
}

/// A global names no resource. Unless it is buffer-only, keep a separate
/// call for any possible read/write or write/write handoff when coalescing
/// a texture prefix ahead of a global barrier. COMMON can include writes,
/// and unrecognized masks do not prove independence. No sync or access mask
/// is rewritten by this test.
pub(super) fn mixed_hazard(textures: &[Texture], globals: &[Global]) -> bool {
    const BUFFER_ONLY: u32 = 0x1 | ACCESS_CONSTANT_BUFFER | 0x4 | ACCESS_INDIRECT_ARGUMENT;
    const READS: u32 = BUFFER_ONLY
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_SHADER_RESOURCE
        | ACCESS_COPY_SOURCE
        | ACCESS_RESOLVE_SOURCE
        | 0x10000;
    let read = |access: u32| access != ACCESS_COMMON && access & !READS == 0;
    globals.iter().any(|g| {
        if g.access.iter().all(|&a| a != ACCESS_COMMON && a & !BUFFER_ONLY == 0) {
            return false;
        }
        !read(g.access[0]) || textures.iter().any(|t| !read(t.access[1]))
    })
}
