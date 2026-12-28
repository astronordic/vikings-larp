//! Global barriers narrowed, merged and left out.

use super::*;

/// `LARP_TWIN_SCOPED`: pure UAV waits on a depth texture's colour twin as
/// legacy resource UAV barriers instead of a global wait. On by default
/// (crisp 4K water, glass and shadows with zero artifacts across 25+
/// open-world runs); `LARP_TWIN_SCOPED=0|off|false|no` turns it off, and
/// unset it also follows the wider `VODKA_SCOPED_BARRIERS` opt-out
/// ([`scoped_barriers`], itself on by default). Both direct and compute
/// lists support legacy UAV barriers on the layer's own UAV textures. Never
/// use them to transition the title depth.
pub(super) fn scoped_twins() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| twin_scoped_for(std::env::var("LARP_TWIN_SCOPED").ok().as_deref(), scoped_barriers))
}

/// [`scoped_twins`] for the variable's value (`None`: unset), with
/// `barriers` the wider scoped-barrier switch asked only when unset.
pub(super) fn twin_scoped_for(value: Option<&str>, barriers: impl FnOnce() -> bool) -> bool {
    match value {
        None => barriers(),
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"),
    }
}

/// A legacy resource UAV wait cannot replace a layout change, a split,
/// or the wider ordering implied by COMMON or non-shading stages.
pub(super) fn pure_twin_wait(r: &TextureRecord) -> bool {
    const SHADING: u32 = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING;
    r.flags == 0
        && r.layout[0] == r.layout[1] && unordered_layout(r.layout[0])
        && r.access == [ACCESS_UNORDERED_ACCESS; 2]
        && r.sync.iter().all(|&s| s != SYNC_NONE && s & !SHADING == 0)
}

/// Pure decision helper for a depth-twin texture barrier: returns
/// `(emit_global, twin_copy)` where `twin_copy` is `Some(true)` for `twin_in`
/// (`depth -> twin`), `Some(false)` for `twin_out` (`twin -> depth`), or `None`.
///
/// The queue-specific unordered access layouts (20: direct, 26: compute)
/// count as `LAYOUT_UNORDERED_ACCESS`: entering one copies the depth into
/// its twin, leaving one copies the twin back. Adapted from tequila-smooth
/// After NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer
/// 0b50429), GPL-3.0-or-later.
pub(super) fn twin_barrier_actions(from: u32, to: u32, flags: u32) -> (bool, Option<bool>) {
    let is_uav = unordered_layout;
    let emit_global = layout_touches_twin(from) || layout_touches_twin(to);
    let discarded = (flags & BARRIER_FLAG_DISCARD) != 0;
    let copy = if is_uav(to) && !discarded && !is_uav(from) && from != LAYOUT_UNDEFINED {
        Some(true)
    } else if is_uav(from) && !discarded && !is_uav(to) && to != LAYOUT_UNDEFINED {
        Some(false)
    } else {
        None
    };
    (emit_global, copy)
}

/// Whether `layout` is an unordered access layout: the generic one or a
/// queue's own (20: direct, 26: compute).
pub(crate) fn unordered_layout(layout: u32) -> bool {
    matches!(layout, LAYOUT_UNORDERED_ACCESS | 20 | 26)
}

/// Drops every global another covers ([`global_subsumes`]), in place:
/// split halves and `NO_ACCESS` entries never cover anything. Adapted from
/// larp-more-better v0.7.0 (`subsume_globals`) via tequila-smooth,
/// GPL-3.0-or-later.
pub(super) fn subsume_globals(globals: &mut [Global]) -> usize {
    if globals.len() <= 1 {
        return globals.len();
    }
    let mut out = 0;
    for read in 0..globals.len() {
        let g = globals[read];
        if globals[..out].iter().any(|&prev| global_subsumes(prev, g)) {
            continue;
        }
        let mut write = 0;
        for at in 0..out {
            let prev = globals[at];
            if !global_subsumes(g, prev) {
                globals[write] = prev;
                write += 1;
            }
        }
        globals[write] = g;
        out = write + 1;
    }
    out
}

pub(super) fn global_subsumes(a: Global, b: Global) -> bool {
    !has_split(a)
        && !a.access.contains(&ACCESS_NO_ACCESS)
        && sync_covers(a.sync[0], b.sync[0])
        && sync_covers(a.sync[1], b.sync[1])
        && access_covers(a.access[0], b.access[0])
        && access_covers(a.access[1], b.access[1])
}

/// Whether an entry is one half of a split barrier (`SYNC_SPLIT` in either
/// sync slot). Split halves must keep identical access pairs and stay
/// paired (Microsoft's D3D12 Enhanced Barriers spec, "Split Barriers"), so
/// they are never merged, never used to cover another entry, and never
/// dropped by subsumption.
pub(super) fn has_split(g: Global) -> bool {
    g.sync.iter().any(|&s| s & SYNC_SPLIT != 0)
}

/// Expands the aggregate sync scopes to the scopes they supersede
/// (Microsoft's D3D12 Enhanced Barriers spec, "Aggregate Synchronization
/// Scopes"): `DRAW` supersedes `INDEX_INPUT`, `VERTEX_SHADING`,
/// `PIXEL_SHADING`, `DEPTH_STENCIL` and `RENDER_TARGET`;
/// `ALL_SHADING` supersedes `VERTEX_SHADING`, `PIXEL_SHADING` and
/// `COMPUTE_SHADING`. Every other bit (including `SPLIT`) is kept as-is,
/// so an aggregate made only of its constituents does not claim the
/// aggregate bit itself: coverage stays conservative.
///
/// Adapted from OceanDrive `58d4718b8b` (the same-sync merge and
/// subsumption pass in `victory-gpu`'s `barriers.rs`).
pub(super) fn expand_sync(s: u32) -> u32 {
    let mut bits = s;
    if s & SYNC_DRAW != 0 {
        bits |= SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
    }
    if s & SYNC_ALL_SHADING != 0 {
        bits |= SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING;
    }
    bits
}

/// Whether sync scope `a` covers every stage of sync scope `b`, with
/// aggregate scopes expanded on both sides ([`expand_sync`]). `ALL`
/// covers everything.
pub(super) fn sync_covers(a: u32, b: u32) -> bool {
    a & SYNC_ALL != 0 || expand_sync(a) & expand_sync(b) == expand_sync(b)
}

/// Whether access mask `a` covers access mask `b` on one side of a
/// barrier. `ACCESS_COMMON` is a wildcard: as `AccessBefore` it implies
/// the set of all write accesses, and as `AccessAfter` the data must be
/// available for any layout-compatible access (Microsoft's spec), so it
/// covers any specific access -- but never `NO_ACCESS`, which means no
/// access at all and is covered only by itself. Only `COMMON` covers
/// `COMMON`, whose zero value would pass every bitwise subset test.
pub(super) fn access_covers(a: u32, b: u32) -> bool {
    a == b
        || (a == ACCESS_COMMON && b != ACCESS_NO_ACCESS)
        || (a != ACCESS_NO_ACCESS && b != ACCESS_NO_ACCESS && b != ACCESS_COMMON && a & b == b)
}

/// The union of two access masks for a merged barrier, or `None` when
/// either is `NO_ACCESS`: a `NO_ACCESS` side flushes and invalidates
/// nothing, so unioning it with a real access would invent work the
/// entry never asked for. `COMMON` absorbs any specific access.
pub(super) fn merge_access(a: u32, b: u32) -> Option<u32> {
    if a == ACCESS_NO_ACCESS || b == ACCESS_NO_ACCESS {
        return None;
    }
    Some(if a == ACCESS_COMMON || b == ACCESS_COMMON { ACCESS_COMMON } else { a | b })
}

/// The `LARP_BARRIER_MERGE=0` kill-switch setting for a raw env value:
/// only `0` (after trimming) disables the merge, anything else --
/// including an unset variable -- leaves it on, so an A/B run differs
/// only by that one variable.
pub(super) fn barrier_merge_setting(value: Option<&str>) -> bool {
    !matches!(value.map(str::trim), Some("0"))
}

/// Whether the same-sync merge and subsumption in [`dedup_globals`] run
/// (default on; `LARP_BARRIER_MERGE=0` turns them off for A/B runs,
/// leaving only the exact-duplicate removal and `FULL` collapse).
pub(super) fn barrier_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| barrier_merge_setting(std::env::var("LARP_BARRIER_MERGE").ok().as_deref()))
}

/// Deduplicates, same-sync merges, and subsumption-prunes `Global` barriers
/// in place within a single call (see [`dedup_globals_with`]), collapses the
/// slice to `[FULL]` when `FULL` is already present.
pub(super) fn dedup_globals(kept: &mut Vec<Global>) {
    dedup_globals_with(kept, barrier_merge_enabled());
}

/// [`dedup_globals`] with the merge and subsumption pass switched by
/// `merge_enabled` (the `LARP_BARRIER_MERGE` kill-switch). When it is
/// on, entries with identical sync masks first merge by unioning both
/// access slots -- only where neither side is `NO_ACCESS` and the
/// combined pair is still one D3D12 takes in a global barrier
/// ([`Global::global_takes`]) -- and an entry then drops when another
/// entry in the same call covers it on both sync and both access slots
/// ([`sync_covers`], [`access_covers`]). Split entries take no part in
/// either step. When it is off, only the exact-duplicate removal and
/// `FULL` collapse below run.
pub(super) fn dedup_globals_with(kept: &mut Vec<Global>, merge_enabled: bool) {
    let n = compact_globals(kept, merge_enabled);
    kept.truncate(n);
}

pub(super) fn compact_globals(kept: &mut [Global], merge_enabled: bool) -> usize {
    if kept.len() < 2 {
        return kept.len();
    }
    if kept.contains(&FULL) {
        // `FULL` covers every non-split entry; split halves keep their
        // pairing beside it even when the merge pass is off.
        let mut n = 0;
        for i in 0..kept.len() {
            if has_split(kept[i]) {
                kept[n] = kept[i];
                n += 1;
            }
        }
        kept.copy_within(..n, 1);
        kept[0] = FULL;
        return n + 1;
    }
    if merge_enabled {
        // 1. Merge entries with identical sync masks when neither uses
        //    `NO_ACCESS` and the combined access pair still satisfies
        //    `Global::global_takes()`.
        let mut merged = 0;
        'next: for i in 0..kept.len() {
            let g = kept[i];
            if !has_split(g) {
                for prev in &mut kept[..merged] {
                    // Equal sync masks also imply the same split status.
                    if prev.sync == g.sync
                        && let (Some(a0), Some(a1)) =
                            (merge_access(prev.access[0], g.access[0]), merge_access(prev.access[1], g.access[1]))
                    {
                        let candidate = Global { sync: prev.sync, access: [a0, a1] };
                        if candidate.global_takes() {
                            *prev = candidate;
                            continue 'next;
                        }
                    }
                }
            }
            kept[merged] = g;
            merged += 1;
        }
        // 2. Drop entries covered on both sync and both access slots by
        //    another entry in the same call (mutually equivalent entries keep
        //    the earliest). Split entries are neither dropped nor coverers.
        let covers = |a: Global, b: Global| {
            sync_covers(a.sync[0], b.sync[0])
                && sync_covers(a.sync[1], b.sync[1])
                && access_covers(a.access[0], b.access[0])
                && access_covers(a.access[1], b.access[1])
        };
        let mut write = 0;
        // Coverage is transitive (subset of expanded masks, with
        // COMMON/ALL at the top). A removed earlier coverer is itself
        // covered by a survivor or a strictly broader later entry.
        for i in 0..merged {
            let g = kept[i];
            let covered = !has_split(g) && (
                kept[..write].iter().any(|&other| !has_split(other) && covers(other, g))
                || kept[i + 1..merged].iter().any(|&other| !has_split(other) && covers(other, g) && !covers(g, other))
            );
            if !covered {
                kept[write] = g;
                write += 1;
            }
        }
        return write;
    }
    let mut write = 0;
    for read in 0..kept.len() {
        let g = kept[read];
        if !kept[..write].contains(&g) {
            kept[write] = g;
            write += 1;
        }
    }
    write
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    pub(super) fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] |= SYNC_COMPUTE_SHADING;
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    pub(super) fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// How many of `records`, from the first on, only take a depth texture
    /// that nothing has used yet out of the unordered access layout the title
    /// created it in, to be read (`crate::perf_flags::lazy_depth`): nothing
    /// is recorded for them. Not in a list that ran shaders before: the title
    /// states no entry for a first use in the layout of the creation, and one
    /// of these may have written it. Such a write in another list is seen only
    /// by what `crate::resource::moved_unmade` asks: one in the frame the
    /// title created the texture in would be lost. Adapted from Jaxe fe2f362
    /// (JaxeMaster, GPL-3.0-or-later).
    #[inline]
    pub(super) fn left_unmade(&self, records: &[TextureRecord]) -> usize {
        let r = &records[0];
        if r.layout != [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE]
            || self.ran
            || r.flags != 0
            || !crate::perf_flags::lazy_depth()
            || !crate::resource::depth_and_unordered(r.resource as crate::object::This)
        {
            return 0;
        }
        let this = r.resource as crate::object::This;
        let run = whole_run(crate::resource::subresources(this), records);
        if run != 0 && crate::resource::moved_unmade(this, r.layout) { run } else { 0 }
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin. The first entry with
    /// unordered access on either side makes a depth texture's twin: one out
    /// of it may be recorded ahead of the one into it, by another thread.
    pub(super) fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let unordered = r.layout.iter().any(|&l| unordered_layout(l))
            || r.access.iter().any(|&a| a & ACCESS_UNORDERED_ACCESS != 0);
        let made = if unordered { crate::resource::twinned(resource) } else { crate::resource::host_side(resource) };
        let Some((copy, twin)) = made else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        let twin_actions = twin.as_ref().map(|_| twin_barrier_actions(r.layout[0], r.layout[1], r.flags));
        if is_noop_rar_texture(before.0, after.0, r.flags, twin_actions.is_some_and(|(_, copy)| copy.is_some())) {
            return;
        }
        let resource = copy.texture.as_raw();
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy);
                self.copies.len() - 1
            }
        };
        if let Some((twin, (emit_global, copy))) = twin.zip(twin_actions) {
            let to = r.layout[1];
            // A lazy depth plane twin is made before shaders can write it:
            // here, where the title takes the depth texture into unordered
            // access, ahead of the copy into the twins, a scoped wait's
            // snapshot and every dispatch behind (whenever its views are
            // mirrored). Adapted from VODKA v0.8.0, GPL-3.0-or-later.
            if unordered_layout(to)
                && twin.has_plane()
                && twin.plane_if_made().is_none()
                && crate::descriptor::host::has_registered_depth_plane_uav(r.resource)
            {
                let _ = twin.plane_or_make();
            }
            if emit_global && scoped_twins() && pure_twin_wait(r) {
                // A scoped wait already names both UAVs, independently
                // of how many subresources the title named.
                if !self.twin_waits.iter().any(|t| std::sync::Arc::ptr_eq(t, &twin)) {
                    self.twin_waits.push(twin.clone());
                }
            } else if emit_global {
                // The shaders' unordered access is the twin's, a texture the
                // entry does not name: its sync and access also as a global
                // barrier when entering, leaving, or staying in a twin layout.
                self.take(Global { sync: r.sync, access: r.access });
            }
            // `HostList::twin_out` reports `TwinOut::colour_copied` directly,
            // and `HostList::twin_in` reports whether its copy executed, so
            // `TwinLedger` never assumes a gated-out or skipped copy ran.
            // The through-buffer path uploads only stencil. A validated
            // depth-only entry can neither seed nor consume its proof.
            // Keep the depth pass on exit, and all title dependencies.
            // Discards still flow through the normal invalidation below.
            let depth_only = twin.through.is_some() && depth_plane_only(self.copies[at].shape(), r.sub);
            let copy = copy.filter(|&into| !into || !depth_only);
            if ledger_enabled() && !depth_only {
                let depth = &self.copies[at];
                let range = ledger_range(depth.shape(), r.sub, twin.through.is_some(), twin.has_plane());
                let eligible = range.is_some_and(|s| twin.copies_keep_pair(r.sub) || s[4] == 1)
                    && ledger_access(r)
                    && !depth.pooled();
                self.twin_steps.push(TwinStep {
                    depth: resource as usize,
                    colour: twin.colour.texture.as_raw() as usize,
                    eligible,
                    layout: r.layout,
                    sub: range.unwrap_or(r.sub),
                    flags: r.flags,
                    twin: copy.map(|into_twin| (into_twin, self.twins.len())),
                });
            }
            if let Some(into_twin) = copy {
                // An explicit full two-plane rectangle is the same pass
                // as WHOLE. Canonicalize both sides only when the host
                // accepts ranged passes and no split/flags need preserving.
                if !into_twin && twin.through.is_some() && r.sub != WHOLE
                    && full_plane_pass(self.copies[at].shape(), r) && partial_planes_enabled()
                {
                    self.twins.push((false, at, twin, WHOLE));
                    self.push_texture(at, resource, &TextureRecord { sub: WHOLE, ..*r }, depth_unordered);
                    return;
                }
                self.twins.push((into_twin, at, twin, r.sub));
            }
        }
        self.push_texture(at, resource, r, depth_unordered);
    }

    // Run indices refer to the original entries throughout. A joined
    // copy out reports its result to each member. Copies in are grouped
    // only after the ledger has decided which members still need work.
    pub(super) fn twin_runs(&self, into: bool, batch: bool, stencil: bool) -> TwinRuns {
        twin_runs(&self.twins, into, &self.twin_skip, |at, twin, other| {
            if !std::sync::Arc::ptr_eq(twin, other) {
                return None;
            }
            let shape = self.copies[at].shape();
            match shape[2] {
                1 if batch && twin.through.is_none() && !twin.has_plane() => Some(shape),
                // The host's whole-pair tracker never covers partial
                // two-plane requests. Batch only identical plane sets.
                2 if stencil && twin.through.is_some() => Some(shape),
                _ => None,
            }
        })
    }

    pub(super) fn push_texture(&mut self, at: usize, resource: *mut core::ffi::c_void, r: &TextureRecord, depth_unordered: bool) {
        let [before, after] = [0, 1].map(|i| side(r.layout[i], r.access[i], r.sync[i], depth_unordered));
        #[cfg(feature = "diagnostics")]
        if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
            self.ranged_named.push(r.resource);
        } else {
            self.told.push((r.resource, self.textures.len()));
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource,
            sub: r.sub,
            flags: r.flags,
        });
        // Preserve the title's write intent even when a depth twin or a
        // graphics-only layout is represented by COMMON on the host.
        self.says.push((at, written_layout(r.layout[1])));
    }

    /// Finalize the reusable buffers before publishing any layout. The list,
    /// folded preludes and immediate recording all consume these same tuples.
    pub(super) fn prepare_for_list(&mut self, compute: bool) {
        self.widen();
        self.host_access();
        dedup_globals(&mut self.kept);
        if compute {
            // A graphics-only read layout becomes writable COMMON on
            // compute. Its title spelling alone cannot preserve a proof.
            for step in &mut self.twin_steps {
                step.eligible &= step.layout.iter().all(|&layout| {
                    unordered_layout(layout) || twin_read_only_layout(compute_layout(layout))
                });
            }
            for global in &mut self.kept {
                *global = sanitize_compute_global(global);
            }
            for texture in &mut self.textures {
                *texture = sanitize_compute_texture(texture);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn statements(&self) -> impl Iterator<Item = (usize, &Texture, bool)> {
        self.textures.iter().zip(&self.says).map(|(texture, &(at, written))| (at, texture, written))
    }

    pub(super) fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    pub(super) fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}
