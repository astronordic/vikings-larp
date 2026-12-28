//! Barriers bracketed around a copy or a pass.

use super::*;

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    let mut layout = initial;
    for (sub, stated) in entries {
        if subresource_in_range(shape, sub, subresource) {
            layout = stated;
        }
    }
    Some(layout)
}

pub(super) const FIRST: [u32; 6] = [0; 6];

/// Only copyback::behind reads just subresource zero. Its bracket calls
/// are synchronous on the submit thread. Keep their policy and the layout
/// evidence for Host::submit local to that call, even on unwind.
pub(super) struct Copyback {
    pub(super) first_only: bool,
    pub(super) compute: Option<bool>,
    pub(super) unreached: Vec<usize>,
}

thread_local! {
    pub(super) static COPYBACK: std::cell::RefCell<Option<Copyback>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn copyback_scope(compute: bool, record: impl FnOnce()) -> Vec<usize> {
    static FIRST_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SCHED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let sched = crate::queues::async_compute() && *SCHED.get_or_init(|| crate::optimization("LARP_ASYNC_SCHED_OPT"));
    let policy = Copyback {
        first_only: *FIRST_ONLY.get_or_init(|| crate::optimization("LARP_COPYBACK_OPT")),
        compute: sched.then_some(compute),
        unreached: Vec::new(),
    };
    struct Restore(Option<Copyback>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COPYBACK.set(self.0.take());
        }
    }
    let _restore = Restore(COPYBACK.replace(Some(policy)));
    record();
    COPYBACK.take().unwrap().unreached
}

/// A layout exclusive to the submitting queue cannot have an untracked
/// heap reader on the other queue. Unknown and shared layouts still wait.
pub(super) fn other_queue_cannot_reach(layout: u32, compute_list: bool) -> bool {
    if compute_list {
        // COMPUTE_QUEUE_COMMON .. _COPY_DEST.
        (24..=29).contains(&layout)
    } else {
        matches!(
            layout,
            LAYOUT_RENDER_TARGET
                | LAYOUT_DEPTH_STENCIL_WRITE
                | LAYOUT_RESOLVE_SOURCE
                | LAYOUT_RESOLVE_DEST
                | LAYOUT_SHADING_RATE_SOURCE
                | 18..=23
        )
    }
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`], or [`ACCESS_READ`]
/// for both reads), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    append_scoped_bracket(texture, access, &mut there, &mut back);
    (there, back)
}

/// Accumulate a submission's brackets without allocating two vectors per
/// source. Queue exclusivity must be tested on this source alone.
pub(crate) fn append_scoped_bracket(
    texture: &crate::resource::HostTexture,
    access: u32,
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
) {
    let start = there.len();
    let first = access == ACCESS_COPY_SOURCE && COPYBACK.with_borrow(|c| c.as_ref().is_some_and(|c| c.first_only));
    if first && let Some(layout) = texture.layout_of(0) {
        // holds() already includes the compute queue's own copy layouts.
        if let Some([to, from]) = bracket_range(texture.texture.as_raw(), FIRST, layout, access) {
            there.push(to);
            back.push(from);
            #[cfg(feature = "diagnostics")]
            stats::add(stats::BRACKETS, 1);
        }
    } else {
        append_bracket(texture, access, there, back);
    }
    let there = &there[start..];
    if access == ACCESS_COPY_SOURCE && !there.is_empty() {
        COPYBACK.with_borrow_mut(|c| {
            if let Some(c) = c
                && let Some(compute) = c.compute
                && there.iter().all(|b| other_queue_cannot_reach(b.layout[0], compute))
            {
                c.unreached.push(std::ptr::from_ref(texture) as usize);
            }
        });
    }
}

/// Adapted from @frizzynero's Whiskey v0.1.2. Runtime recording only.
/// Opt-in (default off, matching VODKA 0.7.7 and LMB 0.6.3 conservative sync
/// defaults to prevent FG flicker and rare barrier-removal artifacts).
/// Keep the experiment outside the pipeline manifest's LARP_ inputs.
pub(crate) fn scoped_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VODKA_SCOPED_BARRIERS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// Append only the required layout transitions. In particular, layouts()
/// includes untouched subresources. A synthetic COMMON -> COMMON wait
/// would impose SyncAfter ALL on the title's next barrier for each of them.
pub(crate) fn append_bracket(
    texture: &crate::resource::HostTexture,
    access: u32,
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
) {
    #[cfg(feature = "diagnostics")]
    let start = there.len();
    for (sub, layout) in texture.layouts() {
        if let Some([to, from]) = bracket_range(texture.texture.as_raw(), sub, layout, access) {
            there.push(to);
            back.push(from);
        }
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, (there.len() - start) as u64);
}

pub(super) fn bracket_range(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32) -> Option<[Texture; 2]> {
    (!holds(layout, access)).then(|| around_resource(resource, sub, layout, access))
}

/// Coalesced uploads use a global copy wait. Actual scoped layout returns
/// need their own ExecuteCommandLists boundary because the next title
/// SyncBefore is unknown, even if it appears on a different command list.
pub(crate) fn can_prepend_upload(back: &[Texture], scoped: bool) -> bool {
    !scoped || back.is_empty()
}

pub(super) fn resting_scope(layout: u32, scoped: bool) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        _ if !scoped => (SYNC_ALL, ACCESS_COMMON),
        LAYOUT_RENDER_TARGET => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS | 20 | 26 => (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        LAYOUT_DEPTH_STENCIL_WRITE => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_DEPTH_STENCIL_READ => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_SHADER_RESOURCE | 21 | 27 => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE),
        LAYOUT_COPY_SOURCE | 22 | 28 => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_COPY_DEST | 23 | 29 => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_RESOLVE_SOURCE => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`], [`ACCESS_SHADER_RESOURCE`] or [`ACCESS_READ`]) and
/// back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    around_resource(texture.as_raw(), sub, layout, access)
}

pub(super) fn around_resource(resource: *mut core::ffi::c_void, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        ACCESS_READ => (LAYOUT_GENERIC_READ, SYNC_COPY | SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let (sync, held) = resting_scope(layout, scoped_barriers());
    // A layout doesn't tell us the preceding barrier's SyncAfter. The
    // incoming sync must cover it even if the only legal access is narrow.
    let before = if layout == LAYOUT_UNDEFINED { SYNC_NONE } else { SYNC_ALL };
    [
        Texture { sync: [before, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Transitions all subresources of a `LAYOUT_SHADER_RESOURCE` texture into
/// `LAYOUT_UNORDERED_ACCESS` for compute writes and back to `LAYOUT_SHADER_RESOURCE`.
pub(crate) fn srv_to_uav_around(texture: &ID3D12Resource) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let sub = [u32::MAX, 0, 0, 0, 0, 0];
    [
        Texture {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource,
            sub,
            flags: 0,
        },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => {
            // Helper lists have no HostList or saved title batch.
            let compute = crate::queues::async_compute()
                && unsafe { list7.GetType() } == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
            if compute {
                let textures: Vec<_> = barriers.iter().map(sanitize_compute_texture).collect();
                record(&list7, &[], &textures);
            } else {
                record(&list7, &[], barriers);
            }
        }
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// Like [`record_textures`], using an already-held `ID3D12GraphicsCommandList7`
/// (raw reflections, larp-more-better v0.8.1 Beer, GPL-3.0-or-later).
pub(crate) fn record_textures7(list7: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list7, &[], barriers);
    }
}

/// Flushes the barriers buffered on `list` before a host-recorded pass
/// (raw reflections, larp-more-better v0.8.1 Beer, GPL-3.0-or-later).
#[inline]
pub(crate) fn flush(list: &crate::host::HostList) {
    list.flush_pending_barriers();
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [SYNC_ALL, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// Explicit LARP_TWIN_FAST still selects the broad fast path or disables
/// folding. By default fold only a whole pass going directly into a known
/// read or depth-test layout.
pub(super) fn twin_fast() -> Option<bool> {
    static ON: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_TWIN_FAST").ok().map(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
    }))
}

pub(super) fn automatic_plane_exit(t: &Texture) -> bool {
    let allowed = match t.layout[1] {
        LAYOUT_DEPTH_STENCIL_READ => ACCESS_DEPTH_STENCIL_READ,
        LAYOUT_DEPTH_STENCIL_WRITE => ACCESS_DEPTH_STENCIL_READ | ACCESS_DEPTH_STENCIL_WRITE,
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => LAYOUTS[1],
        LAYOUT_SHADER_RESOURCE | 21 | LAYOUT_COPY_SOURCE | 22 => texture_access_mask(t.layout[1]),
        LAYOUT_RESOLVE_SOURCE => ACCESS_RESOLVE_SOURCE,
        _ => return false,
    };
    !t.ordering_boundary() && t.access[0] == ACCESS_COMMON && !t.sync.contains(&SYNC_NONE)
        && t.access[1] & !allowed == 0
}

/// The place in `textures` (one title `Barrier` call's texture barriers)
/// of the barrier that a depth plane pass on `resource` may end into
/// ([`twin_fast`]): the only barrier of the call that names `resource`,
/// whole (a pass draws every subresource), from the common layout (where
/// the pass's own barriers leave the texture without this), keeping the
/// texture's contents (no discard, not from or to UNDEFINED) and not half
/// of a split barrier (whose other half must state the same layouts).
/// None where any of that fails: the pass then ends in the common layout.
pub(super) fn plane_pass_exit_entry(textures: &[Texture], resource: *mut core::ffi::c_void) -> Option<usize> {
    let mut found = None;
    for (i, t) in textures.iter().enumerate() {
        if t.resource != resource {
            continue;
        }
        if found.is_some()
            || t.sub != WHOLE
            || t.layout[0] != LAYOUT_COMMON
            || t.layout[1] == LAYOUT_UNDEFINED
            || t.discards_contents()
            || t.sync.iter().any(|&s| s & SYNC_SPLIT != 0)
        {
            return None;
        }
        found = Some(i);
    }
    found
}

/// The barrier [`plane_pass_exit_entry`] found, made to start where the
/// pass leaves the texture: DEPTH_STENCIL_WRITE, behind the pass's depth
/// writes (what [`depth_written`]'s second barrier waits for). Its after
/// side stays the title's. What the title's own before side ordered (the
/// shaders' unordered access, which is the twins') the call's global
/// barrier for the twins orders, and the pass's first barrier waited for
/// all earlier work before the pass began.
pub(super) fn fold_plane_pass_exit(texture: &mut Texture, isolated: bool) {
    // Entry already waited for ALL. For an isolated pass, only the
    // depth writes remain. Keep the wider default for other native work.
    texture.sync[0] = if isolated { SYNC_DEPTH_STENCIL } else { SYNC_ALL };
    texture.access[0] = ACCESS_DEPTH_STENCIL_WRITE;
    texture.layout[0] = LAYOUT_DEPTH_STENCIL_WRITE;
}
