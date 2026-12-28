//! Waits of the layer's own, and those around copies.

use super::*;

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    CopyAfter,
    /// Before an indirect draw of the distant windows' emissive mask
    /// (`PS_DistantWindowEmissivesDeferred`, `LARP_WINDOW_FENCE`): its
    /// culling dispatch wrote both the arguments and what the shaders read.
    WindowMask,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before a distant window draw: the culling's compute writes before;
    ///   the argument fetch and the shaders' reads after. ALL_SHADING holds
    ///   the compute read of the arguments by a rectangle expansion too.
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close), so such a wait names what follows by its sync.
    pub(super) fn global(self) -> Global {
        match self {
            Wait::CopyBefore => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] },
            Wait::WindowMask => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
            },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn name(self) -> &'static str {
        match self {
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::WindowMask => "before a distant window draw",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn site(self) -> usize {
        match self {
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::WindowMask => stats::SITE_WINDOW_MASK,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Records the wait after an indirect-argument clamp on `list`'s scratch
/// buffer `dst`, scoped strictly to `dst` instead of a global pipeline barrier
/// so unrelated GPU work is not stalled. Leaves the indirect epoch untouched.
pub(crate) fn clamp_after(list: &HostList, dst: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    {
        let global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        list.note_op(|| format!("wait (ours, after a clamp): buffer {}", global.text()));
        recorded(list, stats::SITE_CLAMP_AFTER);
        crate::passes::by(stats::SITE_CLAMP_AFTER);
    }
    list.note_gpu_barrier_work();
    let barrier = Buffer {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    record_buffers(list, &[barrier]);
}

pub(super) fn buffer_group(barriers: &[Buffer]) -> D3D12_BARRIER_GROUP {
    D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr().cast() },
    }
}

pub(crate) fn record_buffers(list: &HostList, barriers: &[Buffer]) {
    if barriers.is_empty() {
        return;
    }
    // SAFETY: Buffer matches D3D12_BUFFER_BARRIER. Callers hold the
    // resources and the slice through this call on an open list.
    unsafe { list.list7.Barrier(&[buffer_group(barriers)]) };
}

// The title may have uploaded, cleared, copied or stored through a UAV.
// Keep the full producer scope, but publish only these buffers, and only
// to copy reads. A legacy NULL UAV wait neither scopes the resources nor
// names the copy consumer. Enhanced buffer barriers cover whole buffers,
// even for sparse readbacks. Guest landing keeps the exact intervals.
pub(super) fn copyback_source(resource: *mut core::ffi::c_void) -> Buffer {
    Buffer {
        sync: [SYNC_ALL, SYNC_COPY],
        access: [ACCESS_COMMON, ACCESS_COPY_SOURCE],
        resource,
        offset: 0,
        size: u64::MAX,
    }
}

pub(super) fn copyback_groups(textures: &[Texture], buffers: &[Buffer], emit: impl FnOnce(&[D3D12_BARRIER_GROUP])) {
    record_ordered(&[], textures, 0, |groups| {
        match (groups, buffers.is_empty()) {
            ([], true) => {}
            ([], false) => emit(&[buffer_group(buffers)]),
            (_, true) => emit(groups),
            // No globals or prefix, so at most one texture group.
            ([texture], false) => emit(&[*texture, buffer_group(buffers)]),
            _ => unreachable!(),
        }
    });
}

/// Keep ALL before the copy (the preceding SyncAfter is unknown), but
/// publish only the accesses possible in the source layout. In particular
/// a render target or copy destination doesn't need an all-access flush.
/// Leave shared, undefined and unknown layouts alone.
pub(super) fn prepare_copyback(sources: &mut [Texture]) {
    for t in sources {
        if t.access[0] == ACCESS_COMMON && t.sync[0] == SYNC_ALL {
            t.access[0] = resting_scope(t.layout[0], true).1;
        }
    }
}

/// Only independent buffer work follows the texture copies before the
/// end of ExecuteCommandLists. Restore the title layout without waiting
/// for that work or invalidating caches for a later texture consumer.
pub(super) fn finish_copyback(returns: &mut [Texture]) {
    for t in returns {
        debug_assert_eq!((t.sync[0], t.access[0], t.layout[0]), (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE));
        t.sync[1] = SYNC_NONE;
        t.access[1] = ACCESS_NO_ACCESS;
    }
}

/// One dependency point for both kinds of staging. Restore textures
/// immediately after their last read, before independent buffer copies
/// can extend the return's SYNC_COPY wait. Both still share the last fence.
pub(crate) fn record_copyback<'a>(
    list: &ID3D12GraphicsCommandList,
    to: &mut [Texture],
    from: &mut [Texture],
    sources: impl Iterator<Item = &'a ID3D12Resource>,
    texture_copies: impl FnOnce(),
) {
    let buffers: smallvec::SmallVec<[_; 8]> = sources.map(|s| copyback_source(s.as_raw())).collect();
    if buffers.is_empty() && to.is_empty() && from.is_empty() {
        return texture_copies();
    }
    let list7 = match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => list7,
        Err(e) => crate::host::fail(format_args!("a copyback list is no ID3D12GraphicsCommandList7 ({e})")),
    };
    prepare_copyback(to);
    finish_copyback(from);
    // SAFETY: the submission owns this open list.
    if !to.is_empty() && crate::queues::async_compute()
        && unsafe { list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
    {
        for t in to.iter_mut().chain(from.iter_mut()) {
            *t = sanitize_compute_texture(t);
        }
    }
    copyback_groups(to, &buffers, |groups| {
        // SAFETY: both arrays have the native layout and their sources
        // are held by the copy work throughout recording and execution.
        unsafe { list7.Barrier(groups) };
    });
    texture_copies();
    if !from.is_empty() {
        record(&list7, &[], from);
    }
}

pub(super) fn card_copy_barriers_before(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
    dst_was_readable: bool,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    // Graphics root/table descriptors use DATA_STATIC_WHILE_SET_AT_EXECUTE, which
    // requires SYNC_DRAW on direct lists in addition to shader/compute stages.
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    // Scope source waits strictly to GPU buffer writers (UAV shaders, ClearUAV,
    // prior copies), never SYNC_ALL / ACCESS_COMMON, which drains graphics
    // RTV/DSV/OM/RT stages and flushes all caches on every snapshot copy.
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 0;
    if dst_was_readable {
        barriers[count] = Buffer {
            sync: [dst_read_sync, SYNC_COPY],
            access: [ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST],
            resource: dst,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [writer_sync, SYNC_COPY],
            access: [writer_access, ACCESS_COPY_SOURCE],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

pub(super) fn card_copy_barriers_after(
    compute: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    // CopyBufferRegion only reads `src`; only subsequent GPU buffer writes need
    // WAR ordering after `SYNC_COPY`, never a full-GPU SYNC_ALL / ACCESS_COMMON stall.
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [SYNC_COPY, dst_read_sync],
        access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
        resource: dst,
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 1;
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [SYNC_COPY, writer_sync],
            access: [ACCESS_COPY_SOURCE, writer_access],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

/// Scoped enhanced buffer barriers before copying a GPU shadow into the list's
/// private `card_constants` slab (`HostList::card_constants_at` /
/// `HostList::card_srv_padded`).
///
/// Legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV` only synchronizes UAV <-> UAV and
/// does not establish `SYNC_COPY` / `ACCESS_COPY_SOURCE` visibility after a
/// compute UAV write or enhanced `ALL_SHADING` barrier. Leaving
/// `indirect_epoch` and `synced_twin` untouched preserves cached snapshots and
/// depth-twin sync proofs across private slab copies.
pub(crate) fn card_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
    dst_was_readable: bool,
) {
    let (barriers, count) = card_copy_barriers_before(
        list.compute,
        src.map(Interface::as_raw),
        dst.as_raw(),
        dst_was_readable,
    );
    if count > 0 {
        record_buffers(list, &barriers[..count]);
    }
}

/// Scoped enhanced buffer barriers after copying into the list's private
/// `card_constants` slab: makes the slab readable as a CBV/SRV and releases
/// the shadow source from `SYNC_COPY` before subsequent GPU writes.
pub(crate) fn card_copy_after(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
) {
    let (barriers, count) = card_copy_barriers_after(
        list.compute,
        src.map(Interface::as_raw),
        dst.as_raw(),
    );
    record_buffers(list, &barriers[..count]);
}

/// Only the copy side is known. Keep ALL/COMMON on the other side so
/// earlier uploads and clears, and later indirect reads, stay ordered on
/// both queue types. A self copy still uses the original three global waits.
pub(super) fn copy_scope(
    phase: Wait,
    src: *mut core::ffi::c_void,
    dst: Option<*mut core::ffi::c_void>,
) -> Option<([Buffer; 2], usize)> {
    if dst == Some(src) || !matches!(phase, Wait::CopyBefore | Wait::CopyAfter) {
        return None;
    }
    let barrier = |resource, access| {
        let mut b = Buffer {
            sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, access],
            resource, offset: 0, size: u64::MAX,
        };
        if phase == Wait::CopyAfter {
            b.sync.reverse();
            b.access.reverse();
        }
        b
    };
    let read = barrier(src, ACCESS_COPY_SOURCE);
    Some(match dst {
        Some(dst) => ([read, barrier(dst, ACCESS_COPY_DEST)], 2),
        None => ([read, read], 1),
    })
}

pub(crate) fn wait_for_copy(list: &HostList, phase: Wait, src: &ID3D12Resource, dst: Option<&ID3D12Resource>) {
    if scoped_barriers()
        && let Some((barriers, count)) = copy_scope(phase, src.as_raw(), dst.map(Interface::as_raw))
    {
        #[cfg(feature = "diagnostics")]
        {
            list.note_op(|| format!("wait (ours, {}): {count} scoped buffer barriers", phase.name()));
            recorded(list, phase.site());
            crate::passes::by(phase.site());
        }
        list.note_gpu_barrier_work();
        list.bump_indirect_epoch();
        record_buffers(list, &barriers[..count]);
    } else {
        wait(list, phase);
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    list.note_gpu_barrier_work();
    list.bump_indirect_epoch();
    let global = wait.global();
    let global = if list.compute { sanitize_compute_global(&global) } else { global };
    record(&list.list7, &[global], &[]);
}

/// Compute-to-compute UAV barrier (`SYNC_COMPUTE_SHADING` + `ACCESS_UNORDERED_ACCESS`).
/// Used before `214cae4f6e1ef745` (exposure histogram sums) and on RR->SR fallback
/// (adapted from larp-more-better v0.6.1, GPL-3.0-or-later).
pub(crate) fn compute_uav(list: &HostList) {
    list.note_gpu_barrier_work();
    list.bump_indirect_epoch();
    let global = Global {
        sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
    };
    record(&list.list7, &[global], &[]);
}

/// Sanitizes an enhanced-barrier `D3D12_BARRIER_SYNC` mask for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list (`LARP_ASYNC_COMPUTE=1`).
pub(super) fn compute_sync(sync: u32) -> u32 {
    // ALL, COMPUTE_SHADING, RAYTRACING, COPY, EXECUTE_INDIRECT, ALL_SHADING,
    // NON_PIXEL_SHADING, EMIT_POSTBUILD_INFO, CLEAR_UAV, BUILD/COPY RTAS, SPLIT.
    const VALID: u32 = SYNC_ALL | SYNC_COMPUTE_SHADING | 0x100 | SYNC_COPY | SYNC_EXECUTE_INDIRECT
        | SYNC_ALL_SHADING | 0x2000 | 0x4000 | 0x8000 | 0x80_0000 | 0x100_0000 | SYNC_SPLIT;
    if sync == SYNC_NONE || sync == SYNC_ALL {
        return sync;
    }
    let kept = sync & VALID;
    if kept & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    if sync & !VALID != 0 {
        kept | SYNC_COMPUTE_SHADING
    } else {
        kept
    }
}

/// Sanitizes one `(sync, access)` side of a global barrier for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list (`LARP_ASYNC_COMPUTE=1`).
pub(super) fn compute_global_side(sync: u32, access: u32) -> (u32, u32) {
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS);
    }
    // Valid on COMPUTE global barriers: COMMON(0), CONSTANT_BUFFER(0x2), UAV(0x10),
    // SRV(0x80), INDIRECT_ARGUMENT(0x200), COPY_DEST(0x400), COPY_SOURCE(0x800),
    // RTAS_READ(0x4000), RTAS_WRITE(0x8000).
    const VALID: u32 = 0x2 | 0x10 | 0x80 | 0x200 | 0x400 | 0x800 | 0x4000 | 0x8000;
    if access == ACCESS_COMMON {
        return (sync, ACCESS_COMMON);
    }
    let kept = access & VALID;
    if kept == 0 {
        // Purely graphics-stage access (e.g. RENDER_TARGET / DEPTH_STENCIL): do not
        // accidentally turn it into ACCESS_COMMON on a compute queue (#206).
        (SYNC_NONE, ACCESS_NO_ACCESS)
    } else {
        (sync, kept)
    }
}

/// Sanitizes an enhanced-barrier `D3D12_BARRIER_LAYOUT` value for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list.
pub(super) fn compute_layout(layout: u32) -> u32 {
    match layout {
        LAYOUT_UNDEFINED
        | LAYOUT_COMMON
        | LAYOUT_GENERIC_READ
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | 24..=29 => layout,
        // DIRECT_QUEUE_* -> COMPUTE_QUEUE_* in the same order. 16 and 17
        // are video encode layouts, outside both ranges.
        18..=23 => layout + 6,
        // Graphics-only layouts (RENDER_TARGET, DEPTH_STENCIL_*, RESOLVE_*, etc.)
        _ => LAYOUT_COMMON,
    }
}

/// Sanitizes one `(sync, access, layout)` side of a texture barrier for a
/// `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list so every `(sync, access, layout)`
/// combination satisfies D3D12 Enhanced Barrier validation rules (#206).
pub(super) fn compute_texture_side(sync: u32, access: u32, layout: u32) -> (u32, u32, u32) {
    let layout = compute_layout(layout);
    if layout == LAYOUT_UNDEFINED {
        return (SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED);
    }
    let sync = compute_sync(sync);
    if sync == SYNC_NONE || access == ACCESS_NO_ACCESS {
        return (sync, ACCESS_NO_ACCESS, layout);
    }
    let layout_mask = texture_access_mask(layout);
    let is_common_layout = matches!(layout, LAYOUT_COMMON | 24);
    let kept = if access == ACCESS_COMMON && !is_common_layout { layout_mask } else { access & layout_mask };
    if kept == 0 && !is_common_layout {
        // Never emit ACCESS_COMMON (0) with a non-COMMON layout on COMPUTE (#206).
        return (SYNC_NONE, ACCESS_NO_ACCESS, layout);
    }
    // Expanding COMMON can introduce accesses outside the original scope,
    // e.g. COPY_SOURCE alongside an SRV in GENERIC_READ.
    let mut sync = sync;
    if !matches!(sync, SYNC_ALL | SYNC_SPLIT) {
        if kept & (ACCESS_COPY_SOURCE | ACCESS_COPY_DEST) != 0 {
            sync |= SYNC_COPY;
        }
        const SHADING: u32 = SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | 0x100; // includes RAYTRACING
        if (kept & ACCESS_SHADER_RESOURCE != 0 && sync & (SHADING | 0x80_0000) == 0)
            || (kept & ACCESS_UNORDERED_ACCESS != 0 && sync & (SHADING | 0x4000 | 0x8000) == 0)
        {
            sync |= SYNC_COMPUTE_SHADING;
        }
    }
    (sync, kept, layout)
}

pub(super) fn sanitize_compute_global(b: &Global) -> Global {
    let (sb, ab) = compute_global_side(b.sync[0], b.access[0]);
    let (sa, aa) = compute_global_side(b.sync[1], b.access[1]);
    Global { sync: [sb, sa], access: [ab, aa] }
}

pub(super) fn sanitize_compute_texture(b: &Texture) -> Texture {
    let (sb, ab, lb) = compute_texture_side(b.sync[0], b.access[0], b.layout[0]);
    let (sa, aa, la) = compute_texture_side(b.sync[1], b.access[1], b.layout[1]);
    Texture { sync: [sb, sa], access: [ab, aa], layout: [lb, la], ..*b }
}

// Adapted from Whiskey v0.1.1. Join consecutive rectangles along just
// one axis. Flat indices (including WHOLE) need the resource shape and
// must never be interpreted as mip ranges.
pub(super) fn adjacent_transition(a: &Texture, b: &Texture) -> Option<Texture> {
    if a.resource != b.resource || a.sync != b.sync || a.layout != b.layout || a.access != b.access
        || a.ordering_boundary() || b.flags != 0
    {
        return None;
    }
    // Matching rectangles on adjacent depth and stencil planes can
    // share one barrier, including across folded list boundaries. Never
    // join flat indices, different rectangles or overlapping planes.
    if a.sub[4..] != b.sub[4..] {
        let (lo, hi) = if a.sub[4] < b.sub[4] { (a, b) } else { (b, a) };
        if lo.sub[4..] != [0, 1] || hi.sub[4..] != [1, 1] || lo.sub[..4] != hi.sub[..4]
            || [0, 2].into_iter().any(|i| lo.sub[i + 1] == 0 || lo.sub[i].checked_add(lo.sub[i + 1]).is_none())
        {
            return None;
        }
        let mut joined = *lo;
        joined.sub[5] = 2;
        return Some(joined);
    }
    if a.sub[5] == 0 {
        return None;
    }
    // Descending mip chains are disjoint as well. Keep tuple order
    // everywhere else and never reorder the transitions themselves.
    let sub = adjacent_ranges(a.sub, b.sub).or_else(|| adjacent_ranges(b.sub, a.sub))?;
    Some(Texture { sub, ..*a })
}

// Same planes, consecutive mips or slices, and identical extent on
// the other axis. Never fill a gap or the missing corner of an L.
pub(super) fn adjacent_ranges(a: [u32; 6], b: [u32; 6]) -> Option<[u32; 6]> {
    let mut joined = a;
    let mut extended = false;
    for i in [0, 2] {
        let (x, n, y, m) = (a[i], a[i + 1], b[i], b[i + 1]);
        if n == 0 || m == 0 {
            return None;
        }
        if (x, n) == (y, m) {
            continue;
        }
        if extended || x.checked_add(n)? != y {
            return None;
        }
        y.checked_add(m)?;
        joined[i + 1] = n.checked_add(m)?;
        extended = true;
    }
    extended.then_some(joined)
}

pub(super) fn transition_runs<'a>(textures: &'a [Texture], runs: &'a mut Vec<Texture>) -> &'a [Texture] {
    let Some((start, joined)) = textures.windows(2).enumerate().find_map(|(i, pair)| {
        adjacent_transition(&pair[0], &pair[1]).map(|t| (i, t))
    }) else {
        return textures;
    };
    runs.clear();
    runs.extend_from_slice(&textures[..start]);
    // The first join may itself complete a rectangle with an earlier run.
    for texture in std::iter::once(joined).chain(textures[start + 2..].iter().copied()) {
        let mut next = texture;
        // Two complete mip runs can themselves form one slice run.
        while let Some(joined) = runs.last().and_then(|tail| adjacent_transition(tail, &next)) {
            runs.pop();
            next = joined;
        }
        runs.push(next);
    }
    runs
}
