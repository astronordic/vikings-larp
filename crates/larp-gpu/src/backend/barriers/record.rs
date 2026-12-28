//! Groups recorded on a list, and what is left out of them.

use super::*;

/// Only compact the ranges of identical finalized tuples. The original
/// per-entry layouts and write intent have already been published by Read.
pub(super) fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    record_ordered(globals, textures, 0, |groups| {
        // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout
        // and `Texture` `D3D12_TEXTURE_BARRIER`'s, the barriers outlive the
        // call, and the textures they borrow are held by the caller.
        unsafe { list7.Barrier(groups) };
    });
}

/// D3D12 Enhanced Barriers, "Barrier Ordering": group indices are part of
/// queue order. Keep a texture prefix (the first `prefix` textures) *before*
/// a subsequent global, even when both calls share one `Barrier` call
/// (`LARP_COALESCE_MIXED_BARRIERS`). Compact each texture run alone.
/// Adapted from VODKA v0.7.7 (`2898e85` G4, GPL-3.0-or-later).
pub(super) fn record_ordered(globals: &[Global], textures: &[Texture], prefix: usize, emit: impl FnOnce(&[D3D12_BARRIER_GROUP])) {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (before, after) = textures.split_at(prefix.min(textures.len()));
    let after = if !after.is_empty() && let Some(&last) = globals.last() && repeat_barriers_enabled() {
        after_global_uav(last, after)
    } else {
        after
    };
    if (before.len() < 2 && after.len() < 2) || !*RUNS.get_or_init(|| crate::enabled_by_default("LARP_TRANSITION_RUNS")) {
        return emit_ordered(globals, before, after, emit);
    }
    // Separate scratch on either side of the global group. Take it out
    // across the native call so a nested recording cannot alias the runs.
    thread_local! {
        static SCRATCH: std::cell::Cell<[Vec<Texture>; 2]> =
            const { std::cell::Cell::new([Vec::new(), Vec::new()]) };
    }
    SCRATCH.with(|scratch| {
        let mut storage = scratch.take();
        let [left, right] = &mut storage;
        emit_ordered(globals, transition_runs(before, left), transition_runs(after, right), emit);
        for run in &mut storage {
            run.clear();
            if run.capacity() > MOST_RECORDS as usize {
                *run = Vec::new();
            }
        }
        scratch.set(storage);
    });
}

#[inline]
pub(super) fn emit_ordered(globals: &[Global], before: &[Texture], after: &[Texture], emit: impl FnOnce(&[D3D12_BARRIER_GROUP])) {
    let texture_group = |run: &[Texture]| D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: run.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: run.as_ptr().cast() },
    };
    if before.is_empty() && globals.is_empty() && !after.is_empty() {
        return emit(&[texture_group(after)]);
    }
    let mut groups = [D3D12_BARRIER_GROUP::default(); 3];
    let mut count = 0;
    if !before.is_empty() {
        groups[count] = texture_group(before);
        count += 1;
    }
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !after.is_empty() {
        groups[count] = texture_group(after);
        count += 1;
    }
    // Global and Texture have the native layouts. Both runs live through emit.
    emit(&groups[..count]);
}

/// Finalized barriers from one or more consecutive title calls.
#[derive(Clone, Default)]
pub(crate) struct Batch {
    pub(super) globals: smallvec::SmallVec<[Global; 2]>,
    pub(super) textures: smallvec::SmallVec<[Texture; 2]>,
    /// Textures queued before the single contiguous global group
    /// ([`record_ordered`], `LARP_COALESCE_MIXED_BARRIERS`).
    pub(super) prefix: usize,
    // A successful join has checked every texture for ordering
    // boundaries. Appending more needs only the incoming check.
    pub(super) textures_checked: bool,
}

// SAFETY: texture pointers reference free-threaded D3D12 resources. The
// originating host list's layout entries hold them until the batch runs.
unsafe impl Send for Batch {}

pub(crate) fn coalesce_list_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_COALESCE_LIST_BARRIERS"))
}

/// A default-on runtime switch's raw value (`None`: unset): on unless it is
/// `0`, `off`, `false` or `no` (trimmed, any case).
pub(crate) fn runtime_switch_on(raw: Option<&str>) -> bool {
    !matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false" | "no"))
}

/// `LARP_LIST_START_DEDUP` (default on; `0`/`off`/`false`/`no` turns it
/// off): a title barrier call whose global barriers are all covered by
/// globals already pending on the list joins the pending batch (one host
/// `Barrier` call) even when that batch holds texture transitions
/// ([`Batch::try_merge`]); and the title's legacy UAV-only barrier calls are
/// deduplicated and joined with the pending enhanced batch
/// (`crate::list` `barrier`, [`legacy_uav_wait`]). Most of a list's start is
/// such barrier calls, each its own `Barrier` call before.
pub(crate) fn list_start_dedup_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = runtime_switch_on(std::env::var("LARP_LIST_START_DEDUP").ok().as_deref());
        tracing::info!(on, "barriers: list-start barrier dedup (LARP_LIST_START_DEDUP)");
        on
    })
}

/// Batches whose texture prefix was joined by a later global group
/// (`LARP_COALESCE_MIXED_BARRIERS`, [`Batch::merge`]) since the start.
pub(crate) static MIXED_COALESCED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `LARP_COALESCE_REPEAT_BARRIERS` (default on; `0`/`off`/`false`/`no`
/// turns it off): a title barrier call that repeats texture barriers the
/// list's pending batch already holds joins that batch (one host `Barrier`
/// call where the overlap made two), the repeats left out
/// ([`repeats_pending`]). Of `LARP_COPY_BATCH_BARRIERS` (exact repeats in
/// one call, [`repeats_earlier`]), the half across calls; nothing narrowed,
/// no layout change dropped.
pub(crate) fn repeat_barriers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = runtime_switch_on(std::env::var("LARP_COALESCE_REPEAT_BARRIERS").ok().as_deref());
        tracing::info!(on, "barriers: repeated texture barriers join the pending batch (LARP_COALESCE_REPEAT_BARRIERS)");
        on
    })
}

/// Texture barriers left out of a pending batch they repeat
/// (`LARP_COALESCE_REPEAT_BARRIERS`, [`Batch::merge`]) since the start.
pub(super) static REPEATS_JOINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether sync scope `after` (a SyncAfter) may reach sync scope `before`
/// (a later barrier's SyncBefore), which chains that barrier behind the
/// first. Any aggregate (ALL, DRAW, ALL_SHADING, NON_PIXEL_SHADING) on
/// either side counts as reaching: conservative.
pub(super) fn sync_may_chain(after: u32, before: u32) -> bool {
    const AGGREGATES: u32 = SYNC_ALL | SYNC_DRAW | SYNC_ALL_SHADING | 0x2000;
    after != SYNC_NONE && before != SYNC_NONE && ((after | before) & AGGREGATES != 0 || after & before != 0)
}

/// Whether texture barrier `b`, the incoming call's entries `ahead` before
/// it, joining a pending batch whose textures are `pending` (behind its
/// globals from `pending[prefix..]` where `globals`, [`record_ordered`])
/// orders nothing the batch does not, so it may be left out:
///
/// - `b` changes no layout and is no ordering boundary (no flags, no
///   UNDEFINED, no NO_ACCESS, no split);
/// - every pending entry naming a range of `b`'s that overlaps is `b`'s
///   barrier exactly (sync, access, layout, flags): no transition of the
///   range is pending;
/// - one of them, `a`, covers all of `b`'s range,
///   in the same group as `b` would stand (behind the globals, where the
///   batch has any);
/// - no other barrier between `a` and `b` (pending behind `a`, or ahead of
///   `b` in its call) has a SyncAfter that may chain `b` behind it
///   ([`sync_may_chain`]).
///
/// No command runs between pending barriers and a joining call (the list
/// records its pending batch before any). `b` then waits for the same work
/// `a` waits for, makes the same accesses available to the same scope and
/// keeps the layout: it repeats `a` at the same point, as an exact repeat
/// within one call does ([`repeats_earlier`]).
pub(super) fn repeats_pending(pending: &[Texture], prefix: usize, globals: bool, ahead: &[Texture], b: &Texture) -> bool {
    if b.layout[0] != b.layout[1] || b.ordering_boundary() {
        return false;
    }
    let same = |a: &Texture| a.sync == b.sync && a.access == b.access && a.layout == b.layout && a.flags == b.flags;
    let mut last = None;
    for (at, a) in pending.iter().enumerate() {
        if a.resource != b.resource || !subresources_overlap(a.sub, b.sub) {
            continue;
        }
        if !same(a) {
            return false;
        }
        let names = range_contains(a.sub, b.sub);
        if names && (!globals || at >= prefix) {
            last = Some(at);
        }
    }
    let Some(last) = last else { return false };
    pending[last + 1..].iter().chain(ahead).all(|c| same(c) || !sync_may_chain(c.sync[1], b.sync[0]))
}

/// Explicit mip, slice and plane intervals use half-open endpoints.
/// Without the texture shape a flat index only matches itself or WHOLE.
pub(super) fn range_contains(outer: [u32; 6], inner: [u32; 6]) -> bool {
    if outer == inner || outer == WHOLE {
        return true;
    }
    [0, 2, 4].into_iter().all(|i| {
        outer[i] <= inner[i] && inner[i + 1] > 0
            && outer[i].checked_add(outer[i + 1]).is_some()
            && inner[i + 1] <= outer[i + 1].saturating_sub(inner[i] - outer[i])
    })
}

/// Title barrier calls joined to the pending batch by [`globals_subsumed`]
/// (`LARP_LIST_START_DEDUP`), and legacy UAV barriers left out or joined to
/// the enhanced batch, since the start.
pub(crate) static LIST_START_DEDUPED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether `pending` (the globals of a batch not recorded yet) cover every
/// one of `incoming` on both sync and both access slots, so a call that
/// follows the batch with no work between orders nothing the batch does
/// not: the same work stands before both, and every stage and access the
/// incoming entries wait for or make available is already waited for and
/// made available by a pending one ([`sync_covers`], [`access_covers`]).
/// Split halves, `NO_ACCESS` and `FULL` entries (ordering boundaries) are
/// never dropped and never cover.
pub(super) fn globals_subsumed(pending: &[Global], incoming: &[Global]) -> bool {
    !incoming.is_empty()
        && !ordering_boundary(pending, &[])
        && !ordering_boundary(incoming, &[])
        && incoming.iter().all(|&g| {
            pending.iter().any(|&p| {
                sync_covers(p.sync[0], g.sync[0])
                    && sync_covers(p.sync[1], g.sync[1])
                    && access_covers(p.access[0], g.access[0])
                    && access_covers(p.access[1], g.access[1])
            })
        })
}

/// Whether leaving out global barrier `g` of a call behind pending texture
/// barrier `t` (recorded behind the pending globals that cover `g`,
/// [`globals_subsumed`]) would lose an ordering: `t`'s SyncAfter may reach
/// `g`'s SyncBefore ([`sync_may_chain`]), so the title's `g` chained the
/// work `t` waits for (a render target's writes, say) to `g`'s SyncAfter
/// scope, and `t`'s own SyncAfter does not already hold that scope. The
/// covering pending globals stand ahead of `t` and chain nothing of it.
/// Where `t`'s SyncAfter covers `g`'s, the work behind `g` waits for `t`
/// itself; what it may access of `t`'s texture is what `t`'s layout holds.
pub(super) fn transition_chains_global(t: &Texture, g: &Global) -> bool {
    sync_may_chain(t.sync[1], g.sync[0]) && !sync_covers(t.sync[1], g.sync[1])
}

/// A legacy `ResourceBarrier` UAV barrier with no resource as the global
/// barrier the enhanced barriers specification equates it with: every
/// stage's unordered-access writes before, every stage's unordered access
/// after.
pub(crate) const UAV_GLOBAL: Global =
    Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS] };

/// The global immediately before this group already orders UAV access
/// on every resource for its two scopes. Stop at the first other entry,
/// even on another texture, to preserve barrier chains. In particular a
/// depth twin's COMMON transition is never a redundant UAV wait.
pub(super) fn after_global_uav(g: Global, mut textures: &[Texture]) -> &[Texture] {
    if g.access != [ACCESS_UNORDERED_ACCESS; 2] || g.sync.contains(&SYNC_NONE) || has_split(g) {
        return textures;
    }
    while let Some((t, rest)) = textures.split_first() {
        if t.layout[0] != t.layout[1] || !unordered_layout(t.layout[0]) || t.ordering_boundary()
            || t.access != g.access || t.sync.contains(&SYNC_NONE)
            || !sync_covers(g.sync[0], t.sync[0]) || !sync_covers(g.sync[1], t.sync[1])
        {
            break;
        }
        textures = rest;
    }
    textures
}

/// `LARP_LIST_START_DEDUP`: the title's legacy barrier call that holds only
/// UAV barriers on no resource (or a buffer, which has no host resource),
/// recorded as [`UAV_GLOBAL`] joined with the enhanced barriers pending on
/// `list` into one `Barrier` call where they merge ([`Batch::try_merge`]),
/// and flushed at once: the wait stands exactly where the legacy barrier
/// stood, ahead of anything recorded after it, whether or not it notes its
/// work. False (nothing recorded) without coalesced list barriers.
pub(crate) fn legacy_uav_wait(list: &HostList) -> bool {
    if !coalesce_list_barriers() {
        return false;
    }
    bump_barrier_epoch(list);
    list.queue_barriers(&[UAV_GLOBAL], &[]);
    // Flushes the joined batch now. A UAV wait writes nothing: synced depth
    // twins stay synced, as at the title's other waits.
    list.note_gpu_barrier_work();
    LIST_START_DEDUPED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    true
}

/// `LARP_S3_FAST_CLEAR` (default on; `0`/`off`/`false`/`no` turns it off):
/// a title clear of a render target or depth view whose rectangles include
/// one covering the whole view is recorded as a clear of the whole view
/// (no rectangles), which the card's raster back end clears by its
/// compression metadata (a fast clear) where a rectangle clear writes every
/// texel. The texels cleared are the same ([`clear_rects_cover`]).
///
/// Adapted under GPL-3.0-or-later from larp-more-better v0.6.1
/// (`crates/larp-gpu/src/barriers.rs`, `LARP_S3_FAST_CLEAR`). Its other
/// half there, `KnownZero` birth elision, leaves out the zeroing of a
/// freshly committed texture discarded into use; this layer zeroes no
/// discarded texture (a discard keeps what the memory holds, as the title's
/// own barriers state it), so there is nothing of that kind to leave out,
/// and no clear of the title's is ever skipped: only its form changes.
pub(crate) fn s3_fast_clear_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = runtime_switch_on(std::env::var("LARP_S3_FAST_CLEAR").ok().as_deref());
        tracing::info!(on, "barriers: whole-view fast clears for covering rectangles (LARP_S3_FAST_CLEAR)");
        on
    })
}

/// Which textures are given zeros when the title takes them into use from
/// the undefined layout with the discard flag into a layout its shaders
/// read, or read and write as unordered access (`LARP_DISCARD_ZERO`):
/// - `Auto` (the default) and `pooled`: host copies of the title's alias
///   pool placed in its shared memory (`crate::poolheap`, `LARP_ALIAS_SHARE`
///   on): the host's discard leaves there what other members last wrote,
///   where the console's discard of a compressed target leaves its
///   metadata saying cleared and the reads give zero. The title then reads
///   texels it has not written and they came out as bright green, yellow
///   and blue blocks and fringes (HDR colour of another pass).
/// - `all`: every title texture (A/B and diagnostics only).
/// - `off` (`0`/`off`/`false`/`no`): as before, nothing zeroed.
///
/// A texture with memory of its own, a depth texture, one of several
/// samples, and one discarded into a layout the title then writes by draws,
/// clears, copies or resolves (render target, depth write, copy or resolve
/// destination) are never zeroed: zero cost there. Adapted under
/// GPL-3.0-or-later from larp-more-better v0.6.1
/// (`crates/larp-gpu/src/barriers.rs`, `DiscardZeroMode::Auto`,
/// `zero_textures`); here every zero comes from a copy of a buffer of zeros.
///
/// `LARP_S3_FAST_CLEAR` is independent: it only changes the form of the
/// title's own clears ([`s3_fast_clear_enabled`]), and this layer has no
/// `KnownZero` birth elision, so no zeroing is ever left out on its account.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DiscardZeroMode {
    Auto,
    Pooled,
    All,
    Off,
}

pub(super) fn parse_discard_zero_mode(raw: Option<&str>) -> DiscardZeroMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto" | "1" | "on" | "true" | "yes") => DiscardZeroMode::Auto,
        Some("pooled") => DiscardZeroMode::Pooled,
        Some("all") => DiscardZeroMode::All,
        Some("0" | "off" | "false" | "no") => DiscardZeroMode::Off,
        // Unset or unrecognised: `Auto`, as documented above and as in
        // larp-more-better v0.6.3 (GPL-3.0-or-later).
        _ => DiscardZeroMode::Auto,
    }
}

pub(crate) fn discard_zero_mode() -> DiscardZeroMode {
    static MODE: std::sync::OnceLock<DiscardZeroMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_discard_zero_mode(std::env::var("LARP_DISCARD_ZERO").ok().as_deref());
        tracing::info!(?mode, "barriers: zeros for alias-pool textures discarded into shader use (LARP_DISCARD_ZERO)");
        mode
    })
}

/// Textures given zeros at a discard ([`discard_zero_mode`]) since the start.
pub(crate) static DISCARD_ZEROED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(super) fn should_zero_on_discard(mode: DiscardZeroMode, pooled: impl FnOnce() -> bool) -> bool {
    match mode {
        DiscardZeroMode::Auto | DiscardZeroMode::Pooled => pooled(),
        DiscardZeroMode::All => true,
        DiscardZeroMode::Off => false,
    }
}
