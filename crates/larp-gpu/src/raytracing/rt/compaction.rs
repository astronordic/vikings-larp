//! Structures copied into the size they turned out to need.

use super::*;

// Prebuilt compaction adapted from ka1qux's Clancy (0d66ded8f507).
// A producer's write claim covers every replay. Only after it is gone may
// we read the final size and protect its range against in-place rebuilds.
pub(super) fn rehydrate_flags(flags: u32, top: bool, enabled: bool) -> u32 {
    let flags = flags & !PERFORM_UPDATE;
    if enabled && !top && flags & ALLOW_UPDATE == 0 { flags | ALLOW_COMPACTION } else { flags }
}

pub(super) fn can_reuse_slab(
    reuse_slab: bool, source_top: Option<bool>, top: bool, updating: bool,
    lease_title: bool, rehydrate: bool, len: u64, required: u64,
) -> bool {
    reuse_slab && source_top == Some(top) && (updating || (lease_title != rehydrate && len >= required))
}

pub(super) fn worthwhile(size: u64, len: u64) -> bool {
    size != 0 && size.checked_next_multiple_of(256).is_some_and(|n| n <= len - len.div_ceil(10))
}

pub(super) fn candidate<'a>(v: &'a Versions, active: Option<&CopyAccess>) -> Option<&'a Arc<Generation>> {
    let g = v.standing()?;
    if !uncompacted(g) || active.is_some_and(|a| !a.can_compact()) {
        return None;
    }
    Some(g)
}

/// Only for a retained stable producer (candidate or stable_copy). Its
/// query will never be written again. Read the mapped bytes outside both
/// registry locks and carry the answer through allocation and revalidation.
pub(super) fn final_size(g: &Generation) -> Option<u64> {
    let cached = g.final_size.load(Ordering::Relaxed);
    if cached != 0 {
        return Some(cached);
    }
    let size = g.compacted_size()?;
    g.final_size.store(size, Ordering::Relaxed);
    Some(size)
}

pub(super) struct Compaction {
    pub(super) name: u64,
    pub(super) from_build: u64,
    pub(super) old: Arc<Lease>,
    pub(super) new: Arc<Lease>,
    pub(super) size: u64,
    pub(super) landed: std::sync::atomic::AtomicBool,
}

impl Drop for Compaction {
    fn drop(&mut self) {
        // Last owner, including every retirement of a replayed list.
        if !*self.landed.get_mut() {
            ABANDONED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

pub(super) struct Landed(pub(super) Vec<Arc<Compaction>>);

impl Drop for Landed {
    fn drop(&mut self) {
        let mut replaced = Vec::with_capacity(self.0.len());
        let (mut from, mut to) = (0, 0);
        {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
            for c in &self.0 {
                let Some(v) = m.get_mut(&c.name) else { continue };
                let Some(g) = v.standing().filter(|g| g.build == c.from_build) else { continue };
                // A writer can have sized against g without publishing its
                // pending generation yet. A copy may also have pinned the
                // source after our claim. Preserve both snapshots.
                if active.get(&c.name).is_some_and(|a| !a.can_land()) {
                    continue;
                }
                let data = Structure {
                    resource: c.new.resource.clone(),
                    gpu: c.new.gpu,
                    size: c.size,
                    lease: Some(c.new.clone()),
                    span: None,
                    top: false,
                    updatable: false,
                    build_flags: g.build_flags,
                    geom_sig: g.geom_sig,
                    holds: None,
                    range: g.range.clone(),
                    ranges: None,
                    compactable: false,
                    compacted: None,
                    refitted: false,
                    updated: None,
                };
                let old = v.land(c.from_build, data).expect("same standing build under MAP");
                change_uncompacted(&mut m.uncompacted, c.name, Some(&old), None);
                from += old.size;
                to += c.size;
                replaced.push(old);
                c.landed.store(true, Ordering::Relaxed);
                crate::rtmiss::note(c.name, "compacted to", c.size);
                mark_live_dirty(c.name);
            }
            if !replaced.is_empty() {
                BOTTOMS.fetch_add(1, Ordering::Release);
            }
        }
        drop_evicted_parts();
        if !replaced.is_empty() {
            COMPACTED.fetch_add(replaced.len() as u64, Ordering::Relaxed);
            COMPACTED_FROM.fetch_add(from, Ordering::Relaxed);
            COMPACTED_TO.fetch_add(to, Ordering::Relaxed);
            // Later flights may have read the old table during the copy.
            crate::host::retire(replaced);
        }
    }
}

pub(super) fn compact_most(figures: Option<crate::cardmem::Figures>) -> usize {
    static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
    LIMIT.get_or_init(|| std::env::var("LARP_RT_COMPACT_MOST").ok()?.trim().parse().ok())
        .unwrap_or_else(|| default_compact_most(figures))
}

/// The card's use is over its target (a zero budget gives no signal).
pub(super) fn compact_over_target(figures: Option<crate::cardmem::Figures>) -> bool {
    figures.is_some_and(|f| f.budget != 0 && f.used > f.target())
}

pub(super) fn default_compact_most(figures: Option<crate::cardmem::Figures>) -> usize {
    if compact_over_target(figures) { 256 } else { 64 }
}

/// Compacted bytes the prebuilt compaction copies of one frame may write:
/// a streaming burst (a dusk or night change of the lit set) can make dozens
/// of large bottom levels compactable at once, and the copy count alone let
/// 64 of them into one frame's first top-level recording. Paced,
/// the same copies spread over the next frames; over the card's target the
/// memory they give back wins, so the pace is four times faster.
pub(super) const COMPACT_BYTES: u64 = 16 << 20;
pub(super) const COMPACT_BYTES_OVER_TARGET: u64 = 64 << 20;

pub(super) fn compact_bytes_most(figures: Option<crate::cardmem::Figures>) -> u64 {
    if compact_over_target(figures) { COMPACT_BYTES_OVER_TARGET } else { COMPACT_BYTES }
}

/// The compacted bytes a walk may still take ([`compact_budget`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CompactBytes {
    pub(super) left: u64,
    /// Nothing was reserved yet this frame: its first copy goes even over
    /// `left`, so a structure larger than the whole budget is not starved.
    pub(super) fresh: bool,
}

impl CompactBytes {
    /// Whether a copy of `size` compacted bytes fits after `spent` of them.
    pub(super) fn admits(self, spent: u64, size: u64) -> bool {
        spent.saturating_add(size) <= self.left || (self.fresh && spent == 0)
    }
}

/// Test membership under the same read guard used by the walk or claim.
pub(super) fn compaction_map() -> Option<std::sync::RwLockReadGuard<'static, Option<Structures>>> {
    let guard = map_read();
    guard.as_ref().is_some_and(|m| !m.uncompacted.is_empty()).then_some(guard)
}

/// Once the whole index has been inspected, leave pending or replayable
/// producers alone until the next frame, even with many TLAS recordings.
pub(super) static DRAINED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

/// Bound the walk as well as the copy count. Continue after the last name
/// inspected so a large stable map or a failing allocation cannot starve
/// later entries. Retained immutable generations permit unlocked size reads.
/// A candidate over the byte allowance ends the walk there, and the next
/// walk starts at it, so a paced copy is the first one taken next frame.
pub(super) fn candidates(most: usize, bytes: CompactBytes, frame: u64) -> Vec<(u64, u64, u64, bool)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut found = Vec::new();
    if most == 0 || (!bytes.fresh && bytes.left == 0) {
        return found;
    }
    let mut spent = 0u64;
    // Do not pin the entire backlog during a burst. Reserve before
    // taking either lock and resume at the next uninspected name.
    let batch = most.clamp(64, 1024);
    let mut sources = Vec::with_capacity(batch);
    let Some(guard) = compaction_map() else {
        DRAINED_FRAME.store(frame, Ordering::Relaxed);
        return found;
    };
    let Some(m) = guard.as_ref() else { return found };
    let active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
    let start = NEXT.load(Ordering::Relaxed);
    let mut next = start;
    let names = &m.uncompacted;
    let limit = most.max(1024);
    let mut drained = names.len() <= limit;
    for &name in names.range(start..).chain(names.range(..start)).take(limit) {
        next = name.wrapping_add(1);
        let v = &m[&name];
        if let Some(g) = candidate(v, active.get(&name)) {
            let size = g.final_size.load(Ordering::Relaxed);
            if size == 0 || g.lease.as_ref().is_some_and(|l| worthwhile(size, l.len)) {
                sources.push((name, g.clone()));
                if sources.len() == batch {
                    drained = false;
                    break;
                }
            }
        }
    }
    drop(active);
    drop(guard);
    for (name, g) in sources {
        let old = g.lease.as_ref().expect("candidate holds a lease");
        if let Some(size) = final_size(&g).filter(|&n| worthwhile(n, old.len)) {
            if !bytes.admits(spent, size) {
                next = name;
                drained = true;
                break;
            }
            spent += size;
            found.push((name, g.build, size, old.title));
            if found.len() == most {
                next = name.wrapping_add(1);
                drained = false;
                break;
            }
        }
    }
    NEXT.store(next, Ordering::Relaxed);
    // A byte-limited walk also stops here: its next candidate only fits
    // next frame. The cursor still gives that copy first chance then.
    if drained {
        DRAINED_FRAME.store(frame, Ordering::Relaxed);
    }
    found
}

pub(super) fn claim_compactions(
    access: &mut ListAccess,
    taken: &[(u64, u64, u64, Arc<Lease>)],
) -> Vec<Arc<Compaction>> {
    let mut copies = Vec::with_capacity(taken.len());
    if taken.is_empty() {
        return copies;
    }
    let Some(guard) = compaction_map() else { return copies };
    let Some(m) = guard.as_ref() else { return copies };
    let mut active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
    for &(name, from_build, size, ref new) in taken {
        let Some(v) = m.get(&name).filter(|v| v.build == from_build) else { continue };
        let Some(g) = candidate(v, active.get(&name)) else { continue };
        let Some(old) = g.lease.as_ref() else { continue };
        if g.final_size.load(Ordering::Relaxed) != size || !worthwhile(size, old.len)
            || size > new.len || old.title != new.title {
            continue;
        }
        let disjoint = disjoint_copy(old.gpu, old.len, new.gpu, new.len);
        debug_assert!(disjoint, "overlapping live structure leases");
        if disjoint && access.compact(&mut active, name) {
            copies.push(Arc::new(Compaction {
                name, from_build, old: old.clone(), new: new.clone(), size, landed: false.into(),
            }));
        }
    }
    copies
}

/// A frame and the prebuilt compaction copies and compacted bytes it has
/// spent ([`compact_budget`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CompactFrame {
    pub(super) frame: u64,
    pub(super) copies: usize,
    pub(super) bytes: u64,
}

pub(super) static COMPACT_FRAME: Mutex<CompactFrame> = Mutex::new(CompactFrame { frame: u64::MAX, copies: 0, bytes: 0 });

/// Prebuilt compaction copies `most` a frame, not a top-level recording: a
/// busy route records 25 of them a frame, and each walked at least 1024 names
/// of the map under its read lock (blocking publishers on other recording
/// threads) and could add `most` copies of its own ahead of its builds. The
/// whole budget, copies and compacted bytes ([`COMPACT_BYTES`]), is reserved
/// here; [`compact_refund`] gives back what the walk did not take. A copy
/// abandoned for its allocation stays spent (it is retried the next frame).
pub(super) fn compact_budget(state: &mut CompactFrame, frame: u64, most: usize, most_bytes: u64) -> (usize, CompactBytes) {
    if state.frame != frame {
        *state = CompactFrame { frame, copies: 0, bytes: 0 };
    }
    let fresh = state.copies == 0 && state.bytes == 0;
    let copies = most.saturating_sub(state.copies);
    if copies == 0 {
        return (0, CompactBytes { left: 0, fresh });
    }
    let left = most_bytes.saturating_sub(state.bytes);
    state.copies += copies;
    state.bytes += left;
    (copies, CompactBytes { left, fresh })
}

pub(super) fn compact_refund(state: &mut CompactFrame, frame: u64, copies: usize, bytes: u64) {
    if state.frame == frame {
        state.copies = state.copies.saturating_sub(copies);
        state.bytes = state.bytes.saturating_sub(bytes);
    }
}

pub(super) fn compact_prebuilt(l: &HostList, l4: &ID3D12GraphicsCommandList4) {
    let frame = crate::frame::current();
    if DRAINED_FRAME.load(Ordering::Relaxed) == frame {
        return;
    }
    let figures = crate::cardmem::figures();
    let (budget, bytes) = compact_budget(
        &mut COMPACT_FRAME.lock().unwrap_or_else(|e| e.into_inner()),
        frame,
        compact_most(figures),
        compact_bytes_most(figures),
    );
    // (no lock held across the walk: it takes MAP and COPY_ACCESS)
    if budget == 0 {
        return;
    }
    let mut found = candidates(budget, bytes, frame);
    let spent: u64 = found.iter().map(|c| c.2).sum();
    // Fit the large results first, then fill the holes with smaller ones.
    // Selection and pacing remain in cursor order.
    found.sort_unstable_by_key(|c| std::cmp::Reverse(c.2));
    let count = found.len();
    let mut taken = Vec::with_capacity(count);
    let shared_max = if count == 0 { 0 } else { slab_own(slab_size(tight_vram())) };
    while taken.len() < count {
        let start = taken.len();
        if found[start].2 <= shared_max {
            slabs().compact_run(&found[start..], &mut taken, shared_max);
            if taken.len() != start {
                continue;
            }
        }
        let (name, build, size, title) = found[start];
        // May allocate a new slab. Never hold MAP or COPY_ACCESS here.
        let Some(new) = Lease::take_in(SlabPool::Compact, size, title) else {
            ABANDONED.fetch_add(1, Ordering::Relaxed);
            break;
        };
        taken.push((name, build, size, Arc::new(new)));
    }
    let mut access = ListAccess::new(l.id());
    let copies = claim_compactions(&mut access, &taken);
    // Don't allow another recording to pick the same sources between
    // selection and claim. Failed claims remain charged to this frame.
    compact_refund(
        &mut COMPACT_FRAME.lock().unwrap_or_else(|e| e.into_inner()),
        frame,
        budget - count,
        bytes.left.saturating_sub(spent),
    );
    if taken.len() != copies.len() {
        ABANDONED.fetch_add((taken.len() - copies.len()) as u64, Ordering::Relaxed);
    }
    drop(taken);
    if copies.is_empty() {
        return;
    }
    C[C_PREBUILT_COPIES].fetch_add(copies.len() as u64, Ordering::Relaxed);
    let before = scoped_uav_barriers(copies.iter().flat_map(|c| [&c.old.resource, &c.new.resource]));
    let after = scoped_uav_barriers(copies.iter().map(|c| &c.new.resource));
    crate::host::trail(|| {
        let from: u64 = copies.iter().map(|c| c.old.len).sum();
        let to: u64 = copies.iter().map(|c| c.size).sum();
        format!("prebuilt BLAS compaction: {} copies, {from} to {to} bytes", copies.len())
    });
    l.flush_pending_barriers();
    l.note_rt_write();
    // SAFETY: open list, disjoint leases held through every execution.
    // The writer and compaction claims keep each source immutable.
    unsafe {
        l4.ResourceBarrier(&before);
        for c in &copies {
            l4.CopyRaytracingAccelerationStructure(
                c.new.gpu, c.old.gpu, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
        }
        l4.ResourceBarrier(&after);
    }
    l.note_gpu_work();
    l.hold(Box::new(access));
    l.hold(Box::new(copies.clone()));
    l.defer_host(move || crate::host::retire(Landed(copies.clone())));
}

/// In place of the DLL's `CopyRaytracingAccelerationStructure(list, dest, source, mode)`: a
/// copy in the compacting mode (D3D12's, 1) of a source built with `ALLOW_COMPACTION` whose
/// compacted size is final after the producer has retired compacts to that size.
/// Any other copy is a clone, counted by why.
/// The copy is made at its destination, in its block, when
/// its size fits the range the title gave it ([`placed`]).
pub(crate) fn copied(list: usize, dest: u64, source: u64, mode: u32) {
    if off() {
        ready();
        return;
    }
    let Some(ready) = ready() else { return };
    const COMPACT: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0 as u32;
    const CLONE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE.0 as u32;
    C[C_CALL_COPIES].fetch_add(1, Ordering::Relaxed);
    // All DXR copies need disjoint ranges. Do not evict a self-copy source.
    if dest == source {
        return;
    }
    if mode != COMPACT && mode != CLONE {
        C[C_COPY_OTHER_MODE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&mode) {
            said.push(mode);
            tracing::warn!(
                mode,
                "host ray tracing: a structure copy of a mode other than clone and compact; made as a clone"
            );
        }
    }
    // Size against a retained generation, then guarantee its execution order
    // under MAP and COPY_ACCESS before encoding either native copy.
    // Never hold MAP over the title's arena entries ([`placed`]).
    let snapshot = map_read().as_ref().and_then(|m| m.get(&source)).map(|versions| {
        let from = versions.latest().unwrap().clone();
        let access = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        (from, stable_copy(versions, access.get(&source)))
    });
    let sized = snapshot.map(|(from, stable)| {
        let plan = copy_plan(
            stable.then_some(from.as_ref()),
            from.size,
            mode == COMPACT && from.compactable,
            final_size,
        );
        let reason = (mode == COMPACT && plan.compact.is_none()).then(|| from.clone_reason());
        if let Some(why) = reason {
            C[why].fetch_add(1, Ordering::Relaxed);
            if why == C_COMPACT_UNREAD && !stable {
                C[C_COMPACT_UNSTABLE].fetch_add(1, Ordering::Relaxed);
            }
        }
        (plan, from, reason)
    });
    let Some((CopyPlan { compact, size, keep_query }, from, reason)) = sized else {
        C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
        discard(dest);
        return;
    };
    // At the destination, in its block, when it fits the range the title gave it.
    let Some(placement) = placed(dest, size, from.top, if compact.is_some() { "a compaction copy" } else { "a copy" }) else {
        return;
    };
    let (resource, gpu, span, lease) = match placement {
        Placement::Block { resource, span, .. } => (resource, dest, span, None),
        Placement::Slab => {
            let pool = if compact.is_some() { SlabPool::Compact } else { SlabPool::Staging };
            let Some(lease) = Lease::take_in(pool, size, true).map(Arc::new) else {
                discard(dest);
                return;
            };
            (lease.resource.clone(), lease.gpu, None, Some(lease))
        }
    };
    if !disjoint_copy(from.gpu, from.size, gpu, size) {
        crate::rtmiss::note(dest, "copy refused, its source overlaps it; source", source);
        return;
    }
    let previous = current(dest);
    // A copied TLAS and its later in-place builds must use the same pool
    // address, including when the first consumer was recorded before a refit.
    let range = from.range.as_ref().and_then(|f| {
        if from.top {
            instance_array(dest, f.len)
        } else {
            previous.as_ref().filter(|s| !s.top).and_then(|s| s.range.clone())
                .filter(|r| r.len >= f.len).or_else(|| allocate(f.len, f.triangles, false))
        }
    });
    if from.top && from.range.is_some() && range.is_none() {
        discard_previous(dest, previous.as_ref());
        return;
    }
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else {
            discard_previous(dest, previous.as_ref());
            return;
        };
        let (from_gpu, top, holds) = (from.gpu, from.top, from.holds.clone());
        let (build_flags, geom_sig) = (from.build_flags, from.geom_sig);
        // A compacted structure takes updates as its source did (D3D12 keeps in it what an
        // update needs while ALLOW_UPDATE is set, and an update's output needs its input's
        // bytes: the title updates it in place, in the range of the compacted size) and is not
        // compacted again. A clone keeps the flags, but only stable size queries; an
        // unread spill may query its own ([`Structure::spill_query`]).
        let clone_post = from.spill_query(reason, lease.is_some() && ready.rt_host.compact_prebuilt_rt, post_build);
        let (updatable, compactable, compacted, updated) = match compact {
            Some(_) => (from.updatable, false, None, None),
            None if keep_query && clone_post.is_none() => {
                (from.updatable, from.compactable, from.compacted.clone(), from.updated.clone())
            }
            None => (from.updatable, from.compactable, clone_post.clone().map(|p| (p, 0)), None),
        };
        let from_resource = from.resource.clone();
        let from_range = from.range.clone();
        let mut recording = Recordings::default();
        let mut access = ListAccess::new(l.id());
        {
            let mut guard = map();
            let Some(m) = guard.as_mut() else { return };
            // Same VA, flags and size are insufficient after free/reuse. Keep
            // the source generation used for sizing, including all BLAS holds.
            if m.get(&dest).map(|s| s.build) != previous.as_ref().map(|s| s.build) {
                crate::rtmiss::note(dest, "copy refused, another build came between; source", source);
                return;
            }
            let Some(src) = m.get(&source).filter(|s| s.build == from.build) else {
                C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
                drop(guard);
                discard_previous(dest, previous.as_ref());
                return;
            };
            if compact.is_some_and(|size| src.final_size.load(Ordering::Relaxed) != size) {
                drop(guard);
                discard_previous(dest, previous.as_ref());
                return;
            }
            if !access.copy(source, src, dest) {
                C[C_COPY_WITHOUT].fetch_add(1, Ordering::Relaxed);
                return;
            }
            recording.prior.push(from.clone());
            let kind = recording.put(m, dest, access.list, Structure {
                resource: resource.clone(),
                gpu,
                size,
                lease,
                span,
                top,
                updatable,
                build_flags,
                geom_sig,
                holds,
                range: range.clone(),
                ranges: from.ranges.clone(),
                compactable,
                compacted,
                refitted: from.refitted,
                updated,
            });
            access.recorded(dest, kind);
        }
        l.hold(Box::new(access));
        let how = if compact.is_some() {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE
        };
        // Scoped UAV barriers for CopyRaytracingAccelerationStructure + optional pool copy
        // so unrelated graphics/compute UAVs are not serialized across the GPU: always
        // `from`, `dest` when distinct from `from` (ordering against prior reads/writes
        // to a reused destination buffer on the same list), and `pool` when the positions
        // copy dispatch runs (RAW/WAR on `ready.copies._pool`).
        let copy_positions = from_range.is_some() && range.is_some();
        let (pre_targets, pre_len) = pre_copy_uav_targets(
            &from_resource,
            &resource,
            copy_positions.then_some(&ready.copies._pool),
        );
        let pre_barriers = pre_targets.map(pool_uav_barrier);
        // SAFETY: an open list; both structures (and the process-lifetime positions pool)
        // live while the list holds them.
        l.flush_pending_barriers();
        l.note_rt_write();
        unsafe {
            let _driver = larp_tracy::zone!("driver: a structure's copy recorded");
            l4.ResourceBarrier(&pre_barriers[..pre_len]);
            l4.CopyRaytracingAccelerationStructure(gpu, from_gpu, how);
        }
        if let (Some(f), Some(r)) = (&from_range, &range) {
            let copies = &ready.copies;
            copies.copy.bind(l);
            let quads = (f.len / 16) as u32;
            let groups = quads.div_ceil(64).clamp(1, MOST_GROUPS);
            // SAFETY: an open list; the pool lives as long as the process, both ranges while
            // the list holds them.
            unsafe {
                let constants = [f.at as u32, r.at as u32, quads, groups * 64];
                l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                l.list.SetComputeRootUnorderedAccessView(1, copies.gpu);
                l.list.Dispatch(groups, 1, 1);
            }
            l.hold(Box::new([f.clone(), r.clone()]));
            state.host_compute_lost();
            POS[X_COPIED].fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: an open list; targeted UAV barriers on the written AS (and positions pool if copied).
        unsafe {
            if copy_positions {
                l4.ResourceBarrier(&[pool_uav_barrier(&resource), pool_uav_barrier(&ready.copies._pool)]);
            } else {
                l4.ResourceBarrier(&[pool_uav_barrier(&resource)]);
            }
        }
        if let Some(post) = clone_post {
            // The destination UAV barrier above orders the clone before the query. The
            // post-build buffer is CPU mapped, as the builds' is ([`post_build`]).
            // SAFETY: an open list; both resources are held through its reset, and the one
            // qword belongs to this clone alone, on a replay too.
            unsafe {
                l4.ResourceBarrier(&[transition(
                    &post.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                l4.EmitRaytracingAccelerationStructurePostbuildInfo(
                    &D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                        DestBuffer: post.resource.GetGPUVirtualAddress(),
                        InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
                    },
                    &[gpu],
                );
                l4.ResourceBarrier(&[transition(
                    &post.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            l.hold(Box::new(post));
        }
        recording.attach(l);
        if let Some(n) = compact {
            C[C_COMPACTED].fetch_add(1, Ordering::Relaxed);
            C[C_COMPACTED_FROM].fetch_add(from.size, Ordering::Relaxed);
            C[C_COMPACTED_TO].fetch_add(n, Ordering::Relaxed);
        }
        C[C_COPIES].fetch_add(1, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        if top {
            with(&TOPS, |m| {
                if let Some(d) = m.get(&source).cloned() {
                    m.insert(dest, d);
                }
            });
        } else {
            with(&MADE, |m| {
                let geometries = m.get(&source).map(|f| f.geometries.clone()).unwrap_or_default();
                m.insert(dest, Made { how: format!("copied from {source:#x}"), geometries });
            });
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}
