//! Barriers of a texture's copy in another format.

use super::*;

/// What a title barrier call's discards (entries that drop a texture's
/// contents: the discard flag, or the undefined layout) end of the list's
/// depth/twin sync proofs (`HostList::synced_twin`, which leaves out a copy
/// between a depth texture and its twin that would copy what the other
/// already holds).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TwinDiscard {
    /// The call discards nothing: every proof stands.
    Untouched,
    /// The proofs naming a discarded texture end
    /// (`HostList::invalidate_twin_for`); those of the list's other pairs
    /// stand, as they do behind a write to an unrelated texture.
    Named,
    /// Every proof of the list ends (`HostList::invalidate_twin_contents`).
    Every,
}

/// [`TwinDiscard`] for a call discarding `discards` host textures, with
/// per-pair proofs (`versioned`, `LARP_TWIN_VERSIONING`) and whether one
/// of the discarded textures lives in the alias pool's shared memory
/// (`pooled`, [`alias_pooled`]). A discard of a texture placed over memory
/// another texture shares may change that other texture's bytes too (a
/// layout's metadata initialised in place, with no command of its own), so
/// there, as without per-pair proofs, every proof ends as it always did. A
/// texture of memory of its own drops only its own contents: the depth
/// textures and twins of other pairs hold what they held.
pub(super) fn twin_discard_scope(discards: usize, versioned: bool, pooled: bool) -> TwinDiscard {
    match discards {
        0 => TwinDiscard::Untouched,
        _ if !versioned || pooled => TwinDiscard::Every,
        _ => TwinDiscard::Named,
    }
}

/// Ends the list's depth/twin sync proofs `scope` ([`twin_discard_scope`])
/// says the discards of host textures `discarded` end: ahead of the copies
/// out of the twins and again behind the call's barriers, ahead of the
/// copies into them (`title_groups`).
pub(super) fn invalidate_discarded_twins(list: &HostList, discarded: &[usize], scope: TwinDiscard) {
    match scope {
        TwinDiscard::Untouched => {}
        TwinDiscard::Named => {
            for &raw in discarded {
                list.invalidate_twin_for(raw);
            }
        }
        TwinDiscard::Every => list.invalidate_twin_contents(),
    }
}

/// `LARP_TWIN_COALESCE` (default on; `0`/`off`/`false`/`no` turns it off,
/// and it needs `LARP_COALESCE_LIST_BARRIERS`): a title barrier call that
/// names a depth texture with a twin is queued with the list's pending
/// barriers ([`HostList::queue_barriers`]) as a call without one is, where
/// it was recorded as a `Barrier` call of its own behind the pending batch,
/// itself recorded as another:
/// - a call with copies into twins only (the texture entering
///   UNORDERED_ACCESS) joins the batch the calls before it left pending:
///   nothing of the layer's is recorded ahead of its entries (the copies
///   follow them), so the earlier batch is not recorded first;
/// - any such call stays pending behind the copies out of the twins and
///   the plane passes recorded ahead of it, for the calls that follow it
///   with no command between to join.
///
/// A pending batch is recorded before the list's next command of any kind
/// (`HostList::note_gpu_commands`, which every copy into a twin goes
/// through first), timestamp or close, and joins a call only where
/// [`Batch::try_merge`] finds no hazard between them; the call's entries
/// are those it was recorded with, in the same place among the list's
/// commands. Not with zeros given to discarded textures (native copies
/// between the call's entries).
///
/// [`HostList::queue_barriers`]: crate::host::HostList::queue_barriers
pub(super) fn twin_coalesce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = runtime_switch_on(std::env::var("LARP_TWIN_COALESCE").ok().as_deref());
        tracing::info!(on, "barriers: title barrier calls naming depth twins join the pending batch (LARP_TWIN_COALESCE)");
        on
    })
}

/// [`twin_coalesce`], since the start: title calls naming a depth texture
/// with a twin queued with the list's pending barriers.
pub(crate) static TWIN_CALLS_QUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a title barrier call is queued with the list's pending barriers
/// under [`twin_coalesce`]: one that names a depth texture with a twin
/// (`twins`), gives no zeros (`no_zeros`), with the switch (`enabled`) and
/// the list's coalescing (`coalesce`) on. A call without twins is queued by
/// the rule it always had, not this one.
pub(super) fn twin_call_queues(twins: bool, no_zeros: bool, enabled: bool, coalesce: bool) -> bool {
    twins && no_zeros && enabled && coalesce
}

/// Whether a queued twin call (`queues`, [`twin_call_queues`]) leaves the
/// list's pending batch unrecorded ahead of its own entries: only with no
/// copy out of a twin (`any_out`), the one thing of the layer's recorded
/// ahead of the entries, which must find the earlier batch recorded (it
/// may hold the barrier that left the depth texture where the copy writes
/// it).
pub(super) fn twin_call_skips_flush(queues: bool, any_out: bool) -> bool {
    queues && !any_out
}

// Store provenance, deep barriers and the twin ledger, adapted
// from larp-more-better v0.6.3 (`barriers.rs` `elides_deep_read_barrier`,
// `refine_textures`, GPL-3.0-or-later) to the host's own list state, which
// this module keeps beside the list ([`with_ledger`]).
//
// Not taken from LMB, each for want of a proof on this host:
// - Its compute UAV wait left out behind dispatches that touch nothing
//   (`exact_compute_uav`, `store_prov_compute_uav_clean`): LMB clears that
//   proof at every command its host records. Here the layer's own compute
//   work (DLSS, ray reconstruction, the frame warp, ray tracing
//   builds, the indirect clamp) is recorded without moving the list's
//   indirect epoch, and a title's wait behind an upscaler pass the layer
//   replaced may be what orders that work: nothing here could tell.
// - Its narrowed SyncBefore of render target and depth writes
//   (`refine_textures`) and of buffer copies (`Wait::BufferCopyBefore`):
//   a layout does not tell the SyncAfter of the barrier before
//   ([`around`]'s rule), and buffers have writers whose scope is not a
//   shading stage (`WriteBufferImmediate`, post-build information).

// `HostList::twin_out` reports `TwinOut::colour_copied` per call and
// `HostList::twin_in` returns whether its copy executed, so the ledger is
// sound alongside `LARP_TWIN_ASKED_GATE` without guessing from counters or
// the plane pass's exit layout.
pub(super) fn ledger_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(crate::perf_flags::twin_ledger)
}

pub(super) fn ledger_access(r: &TextureRecord) -> bool {
    // title_transition translates legacy transitions with ALL / COMMON
    // on both sides. There COMMON means all accesses allowed by the
    // layout. Only accept unambiguous read layouts or the UAV side of
    // a copy. In particular state_layout's generic fallback is excluded.
    if r.flags == 0 && r.sync == [SYNC_ALL; 2] && r.access == [ACCESS_COMMON; 2] {
        return r.layout.iter().all(|&l| {
            unordered_layout(l) || matches!(l, LAYOUT_SHADER_RESOURCE | LAYOUT_DEPTH_STENCIL_READ
                | LAYOUT_COPY_SOURCE | LAYOUT_RESOLVE_SOURCE)
        });
    }
    r.flags == 0 && (0..2).all(|i| {
        let access = r.access[i];
        if r.sync[i] == SYNC_NONE || r.sync[i] & SYNC_SPLIT != 0 || access == ACCESS_COMMON {
            return false;
        }
        let allowed = match r.layout[i] {
            LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => LAYOUTS[1],
            LAYOUT_DEPTH_STENCIL_READ => ACCESS_DEPTH_STENCIL_READ,
            // A validated write invalidates its rectangle in step(), never
            // proves it. Preserve independent mips and slices of the pair.
            LAYOUT_DEPTH_STENCIL_WRITE => ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
            LAYOUT_COPY_DEST | 23 | 29 => ACCESS_COPY_DEST,
            LAYOUT_RESOLVE_DEST => ACCESS_RESOLVE_DEST,
            LAYOUT_RESOLVE_SOURCE => ACCESS_RESOLVE_SOURCE,
            LAYOUT_SHADING_RATE_SOURCE => 0x10000,
            l if unordered_layout(l) || twin_read_only_layout(l) => texture_access_mask(l),
            _ => return false,
        };
        access & !allowed == 0
    })
}

// Normalize only direct one-plane copies. A flat index counts mips
// first. Reject overflow and out-of-bounds ranges instead of relying on
// the copy loop clipping them, which cannot prove the requested extent.
pub(super) fn direct_range([mips, slices, planes]: [u32; 3], sub: [u32; 6]) -> Option<[u32; 6]> {
    if mips == 0 || slices == 0 || planes != 1 {
        return None;
    }
    let count = mips.checked_mul(slices)?;
    if sub == WHOLE {
        return Some([0, mips, 0, slices, 0, 1]);
    }
    let [m, n, s, k, p, q] = sub;
    if n == 0 {
        return (m < count).then(|| [m % mips, 1, m / mips, 1, 0, 1]);
    }
    (m.checked_add(n)? <= mips && k > 0 && s.checked_add(k)? <= slices && p == 0 && q == 1).then_some(sub)
}

// Match HostList::twin_copy's LARP_PLANE_RANGES gate. Never replace a
// whole upload with a partial request that the host would refuse.
pub(super) fn partial_planes_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_PLANE_RANGES"))
}

pub(super) fn depth_plane_only([mips, slices, planes]: [u32; 3], sub: [u32; 6]) -> bool {
    planes == 2 && sub != WHOLE && direct_range([mips, slices, 1], sub).is_some()
}

pub(super) fn full_plane_pass([mips, slices, planes]: [u32; 3], r: &TextureRecord) -> bool {
    planes == 2 && mips != 0 && slices != 0 && r.sub == [0, mips, 0, slices, 0, 2]
        && mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)).is_some()
        && r.flags == 0 && !r.access.contains(&ACCESS_NO_ACCESS)
        && r.sync.iter().all(|s| *s != SYNC_NONE && s & SYNC_SPLIT == 0)
}

// For a two-plane texture twin_in only uploads stencil. Match the
// mip/slice selection in record_twin_copy, including flat plane indices.
// A depth-only twin_out can report success for a draw alone. It must
// never seed a stencil proof. A refused or gated copy reports false.
pub(super) fn ledger_range(shape: [u32; 3], sub: [u32; 6], through: bool, plane: bool) -> Option<[u32; 6]> {
    if !through {
        return if plane { None } else { direct_range(shape, sub) };
    }
    let [m, n, s, k, p, q] = plane_copy_range(shape, sub)?;
    (p + q == 2).then_some([m, n, s, k, 1, 1])
}

// Preserve both planes for copy planning. Only the ledger projects a
// two-plane request onto stencil. Validate before comparing rectangles.
pub(super) fn plane_copy_range(shape: [u32; 3], sub: [u32; 6]) -> Option<[u32; 6]> {
    let [mips, slices, planes] = shape;
    let stride = mips.checked_mul(slices)?;
    if planes != 2 || stride == 0 || stride.checked_mul(2).is_none() {
        return None;
    }
    let [m, n, s, k, p, q] = sub;
    if sub == WHOLE {
        Some([0, mips, 0, slices, 0, 2])
    } else if n == 0 {
        (m / stride < 2).then(|| [m % mips, 1, m % stride / mips, 1, m / stride, 1])
    } else {
        (matches!((p, q), (0, 1) | (1, 1) | (0, 2)) && m.checked_add(n)? <= mips
            && k > 0 && s.checked_add(k)? <= slices).then_some(sub)
    }
}

// Keep individual requests visible to HostList's independent sync tracker
// when the ledger is active. A covered corner in a
// mip/slice grid can't be trimmed by TwinSync::extend once the requests
// have been joined into a CopyResource.
pub(super) fn batch_twins(count: usize, ledger: bool, textures: &[Texture]) -> (bool, bool) {
    let allowed = count > 1 && !textures.iter().any(Texture::ordering_boundary);
    (allowed && !ledger, allowed)
}

pub(super) fn join_direct_copies(shape: [u32; 3], a: [u32; 6], b: [u32; 6]) -> Option<[u32; 6]> {
    let joined = adjacent_ranges(direct_range(shape, a)?, direct_range(shape, b)?)?;
    // A complete rectangle lets HostList issue a single CopyResource.
    Some(if joined == [0, shape[0], 0, shape[1], 0, 1] { WHOLE } else { joined })
}

pub(super) fn join_plane_copies(shape: [u32; 3], a: [u32; 6], b: [u32; 6]) -> Option<[u32; 6]> {
    // No shader, title barrier or other copy runs between these two.
    // Identical whole exits otherwise repeat even the full depth pass.
    // Never widen a partial request to WHOLE (different host range gate).
    if a == WHOLE || b == WHOLE {
        return (a == b).then_some(WHOLE);
    }
    let (a, b) = (plane_copy_range(shape, a)?, plane_copy_range(shape, b)?);
    if a[4..] != b[4..] {
        return None;
    }
    if range_contains(a, b) {
        return Some(a);
    }
    if range_contains(b, a) {
        return Some(b);
    }
    adjacent_ranges(a, b).or_else(|| adjacent_ranges(b, a))
}

pub(super) type TwinRuns = smallvec::SmallVec<[(std::ops::Range<usize>, [u32; 6]); 4]>;

pub(super) fn twin_runs<T>(
    copies: &[(bool, usize, T, [u32; 6])],
    into: bool,
    skip: &[bool],
    copy_shape: impl Fn(usize, &T, &T) -> Option<[u32; 3]>,
) -> TwinRuns {
    let mut runs = TwinRuns::new();
    for (i, &(direction, at, ref twin, mut sub)) in copies.iter().enumerate() {
        if direction != into || (into && skip.get(i) == Some(&true)) {
            continue;
        }
        let mut start = i;
        while let Some((prev, left)) = runs.last() {
            let prior = &copies[prev.start];
            if prev.end != start || prior.1 != at {
                break;
            }
            let Some(shape) = copy_shape(at, &prior.2, twin) else { break };
            let join = if shape[2] == 2 { join_plane_copies } else { join_direct_copies };
            let Some(joined) = join(shape, *left, sub) else { break };
            start = prev.start;
            sub = joined;
            runs.pop();
        }
        runs.push((start..i + 1, sub));
    }
    runs
}

/// One title entry naming a depth texture with a twin, as the list's twin
/// ledger reads it ([`TwinLedger::step`]): the host texture, whether a copy
/// between it and its twin of `sub` proves the pair in sync
/// (`crate::resource::Twin::copies_keep_pair`), the title's layouts,
/// range and flags, and the copy the entry stands for, if any (into the
/// twin, true, or out of it) with its place in [`Read::twins`].
#[derive(Clone, Copy, Debug)]
pub(super) struct TwinStep {
    pub(super) depth: usize,
    pub(super) colour: usize,
    pub(super) eligible: bool,
    pub(super) layout: [u32; 2],
    pub(super) sub: [u32; 6],
    pub(super) flags: u32,
    pub(super) twin: Option<(bool, usize)>,
}

impl TwinStep {
    pub(super) fn invalidates(&self) -> bool {
        !self.eligible || self.flags != 0 || self.layout.contains(&LAYOUT_UNDEFINED)
    }
}

/// The title layouts in which nothing writes a depth texture or its twin:
/// reads of shaders, of the depth test, of copies and resolves, of the
/// shading rate, including the queue-specific variants. Not COMMON, which
/// holds copies' writes and (queue-specific) unordered access, nor any
/// layout not named here.
pub(super) fn twin_read_only_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | LAYOUT_DIRECT_GENERIC_READ
            | 21
            | 22
            | 25
            | 27
            | 28
    )
}

/// The most pairs one list's ledger keeps: past it the ledger starts over
/// (forgetting proves nothing, so only copies come back).
pub(super) const LEDGER_PAIRS: usize = 64;

/// The ranges of depth textures that hold what their twins hold at this
/// point of one host list's recording, as the list's own commands made
/// them (a copy between the two, `HostList::twin_out`), kept through the
/// title's entries that take the texture only to layouts nothing writes
/// it or its twin in ([`twin_read_only_layout`]). Valid direct copies of
/// disjoint ranges are independent. Ambiguous coverage, overlapping entries
/// in one call and discards still invalidate the entire texture.
///
/// Behind such a proof the copy into the twin as the title takes the
/// range back into UNORDERED_ACCESS (`HostList::twin_in`) would copy what
/// the twin already holds: it is left out. Only one list's commands count
/// (they run in the order recorded, nothing of another list's between
/// them), as with the host's own proofs (`HostList::twin_copy`). The copy
/// out of the twin is never left out here: shaders write the twin while
/// the texture is in UNORDERED_ACCESS.
#[derive(Default, Debug)]
pub(super) struct TwinLedger {
    pub(super) clean: smallvec::SmallVec<[(usize, usize, [u32; 6]); 2]>,
}

// Difference of two overlapping, validated rectangles on the same plane.
// Trim mip edges first, then slice edges of the middle.
pub(super) fn subtract(mut old: [u32; 6], sub: [u32; 6], mut keep: impl FnMut([u32; 6])) {
    for i in [0, 2] {
        let end = old[i] + old[i + 1];
        let lo = old[i].max(sub[i]);
        let hi = end.min(sub[i] + sub[i + 1]);
        if old[i] < lo {
            let mut left = old;
            left[i + 1] = lo - old[i];
            keep(left);
        }
        if hi < end {
            let mut right = old;
            right[i] = hi;
            right[i + 1] = end - hi;
            keep(right);
        }
        old[i] = lo;
        old[i + 1] = hi - lo;
    }
}

impl TwinLedger {
    /// Both resources must match and the entire requested rectangle
    /// must lie inside a single validated proof.
    pub(super) fn covers_pair(&self, depth: usize, colour: usize, sub: [u32; 6]) -> bool {
        self.clean.iter().any(|&(d, c, s)| {
            if d != depth || c != colour {
                return false;
            }
            s == WHOLE || (sub != WHOLE && s[4..] == sub[4..] && [0, 2].into_iter().all(|i| {
                s[i] <= sub[i] && sub[i + 1] != 0 && sub[i + 1] <= s[i + 1].saturating_sub(sub[i] - s[i])
            }))
        })
    }

    pub(super) fn forget(&mut self, depth: usize) {
        self.clean.retain(|&mut (d, _, _)| d != depth);
    }

    // Subtract every matching proof before bounding the remainder. This
    // recognizes tiled coverage in any order. A hole never costs a second
    // set of transitions, and a fragmented overflow keeps the full copy.
    pub(super) fn needed(&self, step: &TwinStep) -> Option<[u32; 6]> {
        let sub = step.sub;
        let mut pending = smallvec::SmallVec::<[[u32; 6]; 4]>::new();
        for &(d, c, clean) in &self.clean {
            if d != step.depth || c != step.colour {
                continue;
            }
            if range_contains(clean, sub) {
                return None;
            }
            if sub == WHOLE || clean[4..] != sub[4..] || !subresources_overlap(clean, sub) {
                continue;
            }
            if pending.is_empty() {
                pending.push(sub);
            }
            for i in (0..pending.len()).rev() {
                if subresources_overlap(pending[i], clean) {
                    let old = pending.swap_remove(i);
                    subtract(old, clean, |part| pending.push(part));
                    if pending.len() > LEDGER_PAIRS {
                        return Some(sub);
                    }
                }
            }
            if pending.is_empty() {
                return None;
            }
        }
        Some(pending.into_iter().reduce(|mut a, b| {
            for i in [0, 2] {
                let end = (a[i] + a[i + 1]).max(b[i] + b[i + 1]);
                a[i] = a[i].min(b[i]);
                a[i + 1] = end - a[i];
            }
            a
        }).unwrap_or(sub))
    }

    // Subtract a normalized rectangle. Keep only complete strips
    // outside the intersection. An unnormalized WHOLE is never split.
    pub(super) fn forget_range(&mut self, depth: usize, colour: usize, sub: [u32; 6]) {
        if self.clean.is_empty() {
            return;
        }
        if sub == WHOLE {
            return self.forget(depth);
        }
        let mut parts = smallvec::SmallVec::<[[u32; 6]; 4]>::new();
        self.clean.retain(|&mut (d, c, old)| {
            if d != depth {
                return true;
            }
            if c != colour || old == WHOLE {
                return false;
            }
            if !subresources_overlap(old, sub) {
                return true;
            }
            subtract(old, sub, |part| parts.push(part));
            false
        });
        let room = LEDGER_PAIRS - self.clean.len();
        self.clean.extend(parts.into_iter().take(room).map(|part| (depth, colour, part)));
    }

    /// A title call's discards of host textures `discarded`, `scope` as
    /// [`twin_discard_scope`] gives it: as the host's own proofs end
    /// ([`invalidate_discarded_twins`]), every range proved ends where a
    /// discarded texture may share memory with a depth texture, else the
    /// discarded textures' own.
    pub(super) fn discards(&mut self, discarded: &[usize], scope: TwinDiscard) {
        match scope {
            TwinDiscard::Untouched => {}
            TwinDiscard::Named => {
                for &raw in discarded {
                    self.forget(raw);
                }
            }
            TwinDiscard::Every => self.clean.clear(),
        }
    }

    pub(super) fn synced(&mut self, depth: usize, colour: usize, mut sub: [u32; 6]) {
        if self.covers_pair(depth, colour, sub) {
            return;
        }
        // Restore coverage of a complete row or rectangle when a batched
        // copy reports success for its consecutive original entries.
        while let Some(&(d, c, prev)) = self.clean.last() {
            if d != depth || c != colour || prev[4..] != sub[4..] {
                break;
            }
            let Some(joined) = adjacent_ranges(prev, sub).or_else(|| adjacent_ranges(sub, prev)) else { break };
            self.clean.pop();
            sub = joined;
        }
        if self.clean.len() >= LEDGER_PAIRS {
            self.clean.clear();
        }
        self.clean.push((depth, colour, sub));
    }

    /// The title call's entries `steps`, in its order. For a reduced
    /// upload, report its original index and remaining range (None if
    /// nothing remains). The ledger is left as
    /// the call leaves the textures (the copies out of twins it names
    /// recorded ahead of it, as `title_groups` records them, with
    /// `copied[i]` true only when the colour twin copy actually executed).
    pub(super) fn step(&mut self, steps: &[TwinStep], copied: &[bool], mut reduce: impl FnMut(usize, Option<[u32; 6]>)) {
        // A pathological group must not cause an unbounded quadratic
        // duplicate check while holding the list's ledger lock.
        if steps.len() > LEDGER_PAIRS {
            self.clean.clear();
            return;
        }
        // Copies out run before *all* entries, copies in after them.
        // Reject the entire depth's group before using any proofs if
        // order could matter, including invalid entries later in the call.
        let mut ambiguous = smallvec::SmallVec::<[usize; 4]>::new();
        for (i, s) in steps.iter().enumerate() {
            if steps[..i].iter().any(|other| {
                s.depth == other.depth && (s.colour != other.colour || s.invalidates() || other.invalidates()
                    || subresources_overlap(s.sub, other.sub))
            }) && !ambiguous.contains(&s.depth) {
                ambiguous.push(s.depth);
            }
        }
        for s in steps {
            if s.invalidates() || ambiguous.contains(&s.depth) {
                self.forget(s.depth);
                continue;
            }
            let from_read = twin_read_only_layout(s.layout[0]);
            let kept = twin_read_only_layout(s.layout[1]);
            match s.twin {
                Some((true, at)) => {
                    if from_read {
                        let needed = self.needed(s);
                        if needed != Some(s.sub) {
                            reduce(at, needed);
                        }
                    }
                    // Into UNORDERED_ACCESS: shaders may write the twin, and a
                    // gated/skipped `twin_in` proves nothing; never mark clean.
                    self.forget_range(s.depth, s.colour, s.sub);
                }
                Some((false, at)) if kept && unordered_layout(s.layout[0]) => {
                    self.forget_range(s.depth, s.colour, s.sub);
                    // Only mark clean when `HostList::twin_out` actually
                    // executed the colour copy (not gated out or skipped).
                    if copied.get(at).copied().unwrap_or(false) {
                        self.synced(s.depth, s.colour, s.sub);
                    }
                }
                _ if from_read && kept => {}
                _ => self.forget_range(s.depth, s.colour, s.sub),
            }
        }
    }
}
