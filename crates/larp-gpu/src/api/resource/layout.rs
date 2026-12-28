//! Sizes, layouts and formats of title textures.

use super::*;

// CPU layouts cached by their full input, so streaming (fast driving) does
// not recompute the same layouts. Only layouts, never resources or GPU
// addresses. Four ways per shard bound the storage without a global flush on
// misses. Adapted from joshdude/PengVIn 9293224 via VODKA v0.8.0,
// GPL-3.0-or-later.
pub(super) const LAYOUT_SHARDS: usize = 1024;
pub(super) const LAYOUT_WAYS: usize = 4;
pub(super) type LayoutEntry = (texture::TextureDesc, Option<Arc<texture::Texture>>);

pub(super) struct LayoutShard {
    pub(super) entries: [Option<LayoutEntry>; LAYOUT_WAYS],
    pub(super) next: usize,
}

impl LayoutShard {
    pub(super) const fn new() -> Self {
        Self { entries: [const { None }; LAYOUT_WAYS], next: 0 }
    }

    pub(super) fn find(&self, key: &texture::TextureDesc) -> Option<&Option<Arc<texture::Texture>>> {
        self.entries.iter().flatten().find(|(k, _)| k == key).map(|(_, value)| value)
    }
}

pub(super) fn layout_shard(key: texture::TextureDesc) -> usize {
    use std::hash::BuildHasher;
    // The hash only picks the shard; equality checks the whole input.
    let texture::TextureDesc { dimension, width, height, depth_or_array, mips, format, samples, swizzle } = key;
    let hash = crate::host::FastHash::default().hash_one((
        dimension as u32,
        width,
        height,
        depth_or_array,
        mips,
        format,
        samples,
        swizzle,
    ));
    hash as usize % LAYOUT_SHARDS
}

pub(super) fn cached_layout(shard: &RwLock<LayoutShard>, key: texture::TextureDesc) -> Option<Arc<texture::Texture>> {
    if let Some(hit) = shard.read().unwrap_or_else(|e| e.into_inner()).find(&key) {
        return hit.clone();
    }
    // Made outside the lock, unsupported layouts too (cached as `None`).
    let made = texture::Texture::new(&key).ok().map(Arc::new);
    let mut shard = shard.write().unwrap_or_else(|e| e.into_inner());
    if let Some(hit) = shard.find(&key) {
        return hit.clone();
    }
    let next = shard.next;
    let old = shard.entries[next].replace((key, made.clone()));
    shard.next = (next + 1) % LAYOUT_WAYS;
    drop(shard);
    drop(old);
    made
}

/// Consecutive placement, sizing and mip queries often describe the same
/// texture. Borrow one immutable layout per thread without hashing, locking
/// the shard or changing the Arc count on hits. Never cache a resource.
pub(super) fn with_texture_layout<R>(desc: &ResourceDesc, read: impl Fn(Option<&texture::Texture>) -> R) -> R {
    static LAYOUTS: [RwLock<LayoutShard>; LAYOUT_SHARDS] = [const { RwLock::new(LayoutShard::new()) }; LAYOUT_SHARDS];
    thread_local! {
        static LAST: std::cell::RefCell<Option<LayoutEntry>> = const { std::cell::RefCell::new(None) };
    }
    let Some(key) = layout_key(desc) else {
        return read(None);
    };
    let lookup = || cached_layout(&LAYOUTS[layout_shard(key)], key);
    // Keep the fallback usable during TLS destruction and nested reads.
    if let Ok(Some(result)) = LAST.try_with(|last| {
        let mut last = last.try_borrow_mut().ok()?;
        if last.as_ref().is_none_or(|(k, _)| *k != key) {
            *last = Some((key, lookup()));
        }
        Some(read(last.as_ref()?.1.as_deref()))
    }) {
        return result;
    }
    read(lookup().as_deref())
}

/// Bytes and alignment a resource takes: buffers their width (64 KiB
/// aligned), textures their console layout (formats it does not know:
/// every mip of every array slice and sample, packed, 64 KiB aligned),
/// rounded up to the alignment.
pub(super) fn footprint(desc: &ResourceDesc) -> Option<AllocationInfo> {
    with_texture_layout(desc, |layout| footprint_for_layout(desc, layout))
}

pub(super) fn footprint_for_layout(desc: &ResourceDesc, layout: Option<&texture::Texture>) -> Option<AllocationInfo> {
    if let Some(t) = layout {
        // As the console: the layout's own alignment unless more is asked
        // (4 KiB for 4 KiB modes, where PC says 64 KiB).
        // The title keeps these sizes in its texture tables, and its streaming
        // asserts when they disagree with the streamed layout.
        let alignment = desc.alignment.max(t.alignment);
        if !alignment.is_power_of_two() {
            return None;
        }
        return Some(AllocationInfo {
            size: t.size.checked_next_multiple_of(alignment)?,
            alignment,
        });
    }
    let bytes = if desc.dimension == BUFFER {
        desc.width
    } else {
        let (element, block) = element(desc.format)?;
        let (depth, slices) = if desc.dimension == TEXTURE_3D {
            (u64::from(desc.depth_or_array_size), 1)
        } else {
            (1, u64::from(desc.depth_or_array_size))
        };
        let height = u64::from(desc.height);
        let mips = mip_count(desc);
        let mut chain = 0u64;
        for mip in 0..mips.min(64) {
            let w = (desc.width >> mip).max(1).div_ceil(block);
            let h = (height >> mip).max(1).div_ceil(block);
            let d = (depth >> mip).max(1);
            chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(element)?)?;
        }
        chain
            .checked_mul(slices)?
            .checked_mul(u64::from(desc.sample_count.max(1)))?
    };
    if bytes == 0 {
        return None;
    }
    let minimum = if desc.sample_count > 1 { MIB_4 } else { KIB_64 };
    let alignment = desc.alignment.max(minimum);
    if !alignment.is_power_of_two() {
        return None;
    }
    Some(AllocationInfo {
        size: bytes.checked_next_multiple_of(KIB_64)?,
        alignment,
    })
}

/// A format as the host has it. The console's 16-bit depth with stencil
/// (and its typeless views) has no PC format: the 24-bit ones stand in.
pub(crate) fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// The format of a texture the host GPU renders to or writes as unordered
/// access, for the title's `format`. The console's GPU does both with the
/// 16-bit colour formats B5G5R5A1 (86) and B4G4R4A4 (115), and
/// the title has full-screen targets in both; a host that refuses either use
/// (NVIDIA) refused the whole texture, so every pass that wrote it drew
/// nothing. There 8-bit RGBA stands in: the same channels in the same
/// order, every 4-bit level exact and every 5-bit level within 1/510.
/// The console also renders to and writes R9G9B9E5 (67): the output of
/// the title's FidelityFX path is such a texture, and no pass of its
/// other path made one (one run: the host refused the texture, so the
/// upscaler had nothing to write). There 16-bit float RGBA stands in:
/// every value of the format is a 16-bit float exactly (nine bits of
/// mantissa, from 2^-24 to 65408).
/// The title's pipelines and views of such targets name the stand-in too
/// ([`view_format`], the host view checks).
/// shortcut: copies between such a target and a texture the title fills
/// itself in the 16-bit format are skipped ([`stands_in`]); convert them
/// if a pass turns out to need one.
pub(crate) fn target_format(format: u32) -> u32 {
    const STAND_INS: [(u32, u32); 3] = [(86, 28), (115, 28), (67, 10)];
    let Some(i) = STAND_INS.iter().position(|&(f, _)| f == format) else {
        return format;
    };
    use windows::Win32::Graphics::Direct3D12::*;
    static REFUSED: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
    let refused = REFUSED.get_or_init(|| {
        STAND_INS.map(|(f, stand_in)| {
            let Some(host) = crate::host::host() else {
                return false;
            };
            let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32),
                ..Default::default()
            };
            // SAFETY: a plain query into our own structure.
            let asked = unsafe {
                host.device.CheckFeatureSupport(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut support).cast(),
                    size_of_val(&support) as u32,
                )
            };
            let both = D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0
                | D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0;
            let refused = asked.is_err() || support.Support1.0 & both != both;
            if refused {
                tracing::debug!(
                    format = f,
                    stand_in,
                    "formats: the host does not render to this one: another stands in (28: 8-bit RGBA, 10: 16-bit float RGBA)"
                );
            }
            refused
        })
    });
    if refused[i] {
        return STAND_INS[i].1;
    }
    format
}
