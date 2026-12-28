//! Tiled levels turned into rows.

use super::*;

/// Where the layout puts level `level` of slice `slice` in the range's
/// image: `[start, end)`.
pub(super) fn place(layout: &larp_formats::texture::Layout, level: u32, slice: u32) -> (u64, u64) {
    let m = &layout.mips[level as usize];
    let start = u64::from(slice) * layout.slice_size + m.offset;
    let extent = match m.tail {
        Some(_) => layout.alignment,
        None => u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes),
    };
    (start, start + extent)
}

/// A volume's depth slices share one subresource per mip.
pub(super) fn subresource_grid(d: &D3D12_RESOURCE_DESC) -> (u32, u32) {
    let mips = u32::from(d.MipLevels).max(1);
    let slices = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    (mips, slices)
}

/// The subresource of `hosted` (of `shape`) that holds title level `level`
/// of slice `slice`, if it holds it.
pub(super) fn subresource(shape: &Shape, hosted: &Hosted, level: u32, slice: u32) -> Option<u32> {
    let (base, held) = shape.levels();
    if level < held.max(base) {
        return None;
    }
    let (mips, slices) = subresource_grid(hosted.desc());
    (level - base < mips && slice < slices).then_some(slice * mips + level - base)
}

/// The footprint of subresource `sub` of a texture of description `d`, its
/// rows, the bytes of a row with no padding, and its bytes.
pub(super) fn footprint(d: &D3D12_RESOURCE_DESC, sub: u32) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64)> {
    let host = crate::host::host()?;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let (mut rows, mut row_bytes, mut bytes) = (0u32, 0u64, 0u64);
    // SAFETY: outputs for one subresource.
    unsafe {
        host.device.GetCopyableFootprints(
            d,
            sub,
            1,
            0,
            Some(&mut footprint),
            Some(&mut rows),
            Some(&mut row_bytes),
            Some(&mut bytes),
        );
    }
    (bytes != u64::MAX && bytes > 0).then_some((footprint, rows, row_bytes, bytes))
}

/// `layout` with the levels `pieces` names of slice `slice` placed where they
/// lie in a buffer that holds the range's image from `offset`, `len` bytes:
/// one slice of the buffer's size, those levels at their offsets in it (the
/// others at 0, never detiled from it). Its detiling of a level reads the
/// level's bytes where the full layout's would read them in the image.
pub(super) fn relocated(
    layout: &larp_formats::texture::Layout,
    slice: u32,
    offset: u64,
    len: u64,
    pieces: &[(u32, u32)],
    shift: u32,
) -> larp_formats::texture::Layout {
    let mut r = layout.clone();
    r.slices = 1;
    r.slice_size = len;
    r.size = len;
    for (level, m) in r.mips.iter_mut().enumerate() {
        m.offset = if pieces.contains(&(level as u32 + shift, slice)) { place(layout, level as u32, slice).0 - offset } else { 0 };
    }
    r
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// A CPU reader needs tight element rows (block rows for BC). Detile once
// into cached memory, then stream the same rows to the upload footprint.
// The existing CPU image represents one plane only. Leave volumes and
// incompatible footprints to the regular detile path.
pub(super) fn cpu_mip0(
    layout: &larp_formats::texture::Layout,
    tiled: &[u8],
    part: &crate::texture::Part,
    row_bytes: u64,
    upload: &mut [std::mem::MaybeUninit<u8>],
) -> Option<Vec<u8>> {
    let m = layout.mips.first()?;
    let f = part.footprint.Footprint;
    let pitch = f.RowPitch as usize;
    let row = m.width as usize * layout.desc.element_bytes as usize;
    if part.mip != 0 || layout.desc.dimension == larp_formats::texture::Dimension::Tex3d
        || layout.desc.samples != 1 || f.Depth != 1 || part.rows != m.height
        || row_bytes != row as u64 || pitch < row
    {
        return None;
    }
    // GetCopyableFootprints need not include padding after the last row.
    let rows = m.height as usize;
    let span = rows.checked_sub(1)?.checked_mul(pitch)?.checked_add(row)?;
    let dst = upload.get_mut(..span)?;
    let len = row.checked_mul(rows)?;
    let mut image = vec![0; len];
    layout.detile(tiled, 0, part.slice, &mut image, row, len).ok()?;
    if pitch == row {
        dst.write_copy_of_slice(&image);
    } else {
        for (out, src) in dst.chunks_mut(pitch).zip(image.chunks_exact(row)) {
            out[..row].write_copy_of_slice(src);
        }
    }
    Some(image)
}

/// Detiles the levels of `new` whose bytes lie whole in a buffer holding the
/// range's image from `offset` (`bytes`) into upload memory, as uploads into
/// `hosted`, of `shape`. A buffer that holds the whole image is detiled by
/// the layout as it is, whatever its kind (a volume's one level set, read
/// whole). A buffer that holds a part of it is cut by the levels' places,
/// for which the layout's slices must be the title's: one after the other,
/// every level of a slice in it (not 3D, thick or several samples).
///
/// `image`: the layout the range's bytes are in and the title level its
/// level 0 is, where that is not the texture's own ([`Range::shifted`]).
/// The bytes detiled are counted in `count`. With `hashes`, each piece
/// detiled is hashed ([`Detiled::hashes`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn detile(
    shape: &Shape,
    hosted: &Arc<Hosted>,
    new: (u32, u32),
    offset: u64,
    bytes: &[u8],
    cpu: bool,
    image: Option<&(larp_formats::texture::Layout, u32)>,
    count: usize,
    hashes: bool,
    gpu: bool,
) -> Detiled {
    let _zone = larp_tracy::zone!("mips: detile a read");
    let mut d = Detiled {
        upload: None,
        gpu: Vec::new(),
        upload_bytes: 0,
        base: std::ptr::null(),
        done: Vec::new(),
        misplaced: false,
        cpu: Vec::new(),
        hashes: Vec::new(),
    };
    let (layout, shift) = match image {
        Some((layout, shift)) => (layout, *shift),
        None => (shape.layout(), 0),
    };
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let len = bytes.len() as u64;
    let end = offset + len;
    let whole = offset == 0 && len >= layout.size;
    if !whole && (layout.thick || three_d || layout.desc.samples != 1) {
        d.misplaced = true;
        return d;
    }
    let slices = if three_d { 1 } else { layout.slices };
    let mut pieces = Vec::new();
    for level in new.0.max(shift)..new.1.min(layout.desc.mips + shift) {
        for slice in 0..slices {
            if whole {
                pieces.push((level, slice));
                continue;
            }
            let (a, b) = place(layout, level - shift, slice);
            if a >= offset && b <= end {
                pieces.push((level, slice));
            } else if a < end && b > offset {
                d.misplaced = true;
            }
        }
    }
    if pieces.is_empty() {
        d.misplaced = true;
        return d;
    }
    // Each piece's footprint in the upload memory, from its start.
    let mut parts = Vec::with_capacity(pieces.len());
    for &(level, slice) in &pieces {
        let Some(sub) = subresource(shape, hosted, level, slice) else {
            d.misplaced = true;
            continue;
        };
        let Some((f, rows, row_bytes, n)) = shape.mip_footprint(sub, || footprint(hosted.desc(), sub)) else {
            d.misplaced = true;
            continue;
        };
        parts.push((level, slice, sub, f, rows, row_bytes, n));
    }
    if parts.is_empty() {
        return d;
    }
    // Loaded textures retain CPU pointers into their upload buffer. Streamed
    // changes need those pointers only for CPU reads or kept-texture hashes.
    // Every other eligible piece is detiled by compute instead; a piece whose
    // GPU preparation declines (kill-switch, no pass, no scratch) stays here
    // and is detiled by the CPU as before.
    let streamed = gpu && !cpu && !hashes;
    let sw4kb = streamed && crate::untile_sw4kb::enabled()
        && layout.desc.swizzle == larp_formats::texture::Swizzle::SW_4KB_S;
    if sw4kb
        && let Some(batch) = crate::streamed::prepare_untile(layout, shift, offset, bytes, &parts, cpu, hashes)
        && let Some(texture) = hosted.texture(crate::texevents::Maker::Drain)
    {
        let mut ready = batch.copies().map(|(sub, _)| sub).peekable();
        // prepare_untile filters parts without reordering them.
        parts.retain(|&(level, slice, sub, f, rows, _, _)| {
            if ready.next_if_eq(&sub).is_none() {
                return true;
            }
            d.done.push((level, slice));
            let size = u64::from(f.Footprint.RowPitch) * u64::from(rows);
            add(count, size);
            d.upload_bytes = d.upload_bytes.saturating_add(size);
            false
        });
        debug_assert!(ready.next().is_none());
        drop(ready);
        d.gpu.push(Op::Upload {
            into: hosted.clone(), buffer: texture.clone(), copies: Vec::new(), untile: Some(Box::new(batch)),
        });
    }
    // The packed mode owns streamed detiling when requested. Leave its
    // declined pieces on the CPU, including incomplete tile ranges.
    let mut cpu_parts = parts;
    if streamed && !sw4kb && crate::detile_gpu::enabled() {
        cpu_parts.retain(|&(level, slice, sub, f, rows, row_bytes, n)| {
            let source = (|| {
                let m = &layout.mips[(level - shift) as usize];
                if rows != m.height || row_bytes != u64::from(m.width) * u64::from(layout.desc.element_bytes)
                    || f.Footprint.Depth != 1
                {
                    return None;
                }
                let (start, end) = place(layout, level - shift, slice);
                let start = usize::try_from(start.checked_sub(offset)?).ok()?;
                let end = usize::try_from(end.checked_sub(offset)?).ok()?;
                let source = bytes.get(start..end)?;
                crate::detile_gpu::prepare(layout, level - shift, source, f, n)
            })();
            if let Some(prepared) = source {
                d.done.push((level, slice));
                let upload_bytes =
                    u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth);
                add(count, upload_bytes);
                d.upload_bytes = d.upload_bytes.saturating_add(upload_bytes);
                d.gpu.push(Op::GpuUpload { into: hosted.clone(), subresource: sub, prepared });
                return false;
            }
            true
        });
    }
    if cpu_parts.is_empty() {
        return d;
    }
    let mut total = 0u64;
    for p in &mut cpu_parts {
        total = total.next_multiple_of(PLACEMENT);
        p.3.Offset = total;
        total += p.6;
    }
    let Some((buffer, at, data)) = crate::texevents::upload_memory(total) else {
        add(NO_UPLOAD, 1);
        return d;
    };
    let mut copies = Vec::with_capacity(cpu_parts.len());
    // Offsets are fixed above. Keep the original slice-then-level copy
    // order, without building a tree and rescanning every mip per slice.
    // A normal 2D texture is already one contiguous group.
    if slices > 1 {
        cpu_parts.sort_unstable_by_key(|p| (p.1, p.0));
    }
    let mut detile_parts = Vec::new();
    for these in cpu_parts.chunk_by(|a, b| a.1 == b.1) {
        let slice = these[0].1;
        // (The title's slice in the layout as it is; the one slice of a
        // relocated one.)
        let partial;
        let (r, in_layout) = if whole {
            (layout, slice)
        } else {
            partial = relocated(layout, slice, offset, len, &pieces, shift);
            (&partial, 0)
        };
        let mut cpu_image = None;
        detile_parts.clear();
        detile_parts.reserve(these.len());
        for &(level, _, _, footprint, rows, row_bytes, n) in these {
            let part = crate::texture::Part { mip: level - shift, slice: in_layout, footprint, rows };
            if cpu && level == 0 && shift == 0 {
                // SAFETY: the allocation above reserves n bytes at this
                // part's offset. No other part overlaps this footprint.
                let upload = unsafe {
                    std::slice::from_raw_parts_mut(data.add(footprint.Offset as usize).cast(), n as usize)
                };
                cpu_image = cpu_mip0(r, bytes, &part, row_bytes, upload);
                if cpu_image.is_some() {
                    continue;
                }
            }
            detile_parts.push(part);
        }
        if !detile_parts.is_empty() && !crate::texture::detile_into(r, bytes, data, &detile_parts) {
            add(NOT_DETILED, 1);
            continue;
        }
        for &(level, slice, sub, f, rows, row_bytes, _) in these {
            d.done.push((level, slice));
            if hashes {
                // SAFETY: the upload memory holds the footprint, written by
                // the detiling just now.
                d.hashes.push(((level, slice), unsafe { piece_hash(data, &f, rows, row_bytes) }));
            }
            let upload_bytes =
                u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth);
            add(count, upload_bytes);
            d.upload_bytes = d.upload_bytes.saturating_add(upload_bytes);
            let mut f = f;
            f.Offset += at;
            copies.push((sub, f));
        }
        // Publish only after all the other levels in this slice succeeded.
        if let Some(image) = cpu_image {
            d.cpu.push((slice, image));
        } else if cpu && these.iter().any(|p| p.0 == 0) {
            let m = &layout.mips[0];
            let row_bytes = m.width as usize * layout.desc.element_bytes as usize;
            let mut image = vec![0u8; row_bytes * m.height as usize];
            let slice_bytes = image.len();
            if r.detile(bytes, 0, in_layout, &mut image, row_bytes, slice_bytes).is_ok() {
                d.cpu.push((slice, image));
            }
        }
    }
    if !copies.is_empty() {
        d.upload = Some(Op::Upload { into: hosted.clone(), buffer, copies, untile: None });
        d.base = data.wrapping_sub(at as usize).cast_const();
    }
    d
}

/// The plain image of level 0 of `r` (of `shape`'s layout), once each of its
/// slices was detiled.
pub(super) fn cpu_image_of(r: &mut Record, shape: &Shape) -> Option<CpuImage> {
    let layout = shape.layout();
    if (r.cpu_slices.len() as u32) < layout.slices {
        return None;
    }
    let m = layout.mips.first()?;
    let slices = std::mem::take(&mut r.cpu_slices);
    let bytes: Vec<u8> = slices.into_values().flatten().collect();
    Some(CpuImage {
        bytes: bytes.into(),
        width: layout.desc.width,
        height: layout.desc.height,
        depth: layout.slices,
        row_bytes: m.width * layout.desc.element_bytes,
        rows: m.height,
    })
}

// The drain can resolve an upload before or after its Shows operation is
// queued. Confirm the actual resource before giving up the old store hold.
// The normal case (already made ahead) stays inside the original lock.
#[derive(Clone)]
pub(super) struct Allocation {
    pub(super) handle: u64,
    pub(super) id: u64,
    pub(super) hosted: Arc<Hosted>,
    pub(super) drop_only: bool,
}

impl Allocation {
    pub(super) fn reserved(&self, r: &Record) -> bool {
        r.changes.front().is_some_and(|c| {
            c.id == self.id && c.issued && c.open == 1
                && c.hosted.as_ref().is_some_and(|h| Arc::ptr_eq(h, &self.hosted))
        })
    }

    pub(super) fn resume(&self, r: &mut Record) -> bool {
        if !self.reserved(r) {
            return false;
        }
        r.changes[0].open = 0;
        true
    }
}

pub(super) fn confirm_allocations(mut pending: Option<Allocation>) {
    while let Some(job) = pending {
        // A concurrent drain or the creation worker may already be making
        // this texture. Never allocate or wait for it under the handle lock.
        // Workers catch panics and continue. Release this reservation even
        // if creation panics, or all subsequent changes would remain queued.
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = job.hosted.texture(crate::texevents::Maker::Thread);
        })).is_err();
        pending = with_mips(|m| {
            let r = record_in(&mut m.slots, job.handle).ok()?;
            if !job.resume(r) {
                return None;
            }
            if failed {
                add(EARLY_PANICKED, 1);
                if let Some(c) = r.changes.pop_front()
                    && c.found && let Some(name) = c.name
                {
                    m.store.release(name, &job.hosted);
                }
            }
            advance_ready(&mut m.store, job.handle, r)
        });
    }
}
