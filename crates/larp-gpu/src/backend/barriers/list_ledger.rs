//! The layouts a list leaves its textures in.

use super::*;

/// What this module keeps of one host list's recording directly on the list
/// ([`HostList::twin_ledger`], [`with_ledger`]): the list's number
/// ([`HostList::id`], new at each reset) and its twin ledger.
#[derive(Default)]
pub(crate) struct ListLedger {
    pub(super) id: u64,
    pub(super) epoch: u64,
    pub(super) uses: u64,
    pub(super) twins: TwinLedger,
}

impl ListLedger {
    // ClearDSV, copies, resolves and storing dispatches bump the indirect
    // epoch independently of layout changes. A change of texture use
    // (including switching to a writable DSV) is another veto. Neither
    // counter alone proves equality: the read-only layout test still applies.
    pub(super) fn begin(&mut self, id: u64, epoch: u64, uses: u64) {
        if (self.id, self.epoch, self.uses) != (id, epoch, uses) {
            #[cfg(feature = "diagnostics")]
            if self.id == id && !self.twins.clean.is_empty() {
                stats::add(if self.epoch != epoch { stats::TWIN_EPOCH } else { stats::TWIN_USES }, 1);
            }
            self.twins.clean.clear();
            self.id = id;
            self.epoch = epoch;
            self.uses = uses;
        }
    }

    pub(crate) fn clear(&mut self) {
        self.id = 0;
        self.epoch = 0;
        self.uses = 0;
        self.twins.clean.clear();
    }

    /// The list moved its epoch `from` -> `to` for a call that recorded
    /// barriers alone ([`bump_barrier_epoch`]): where the ledger was current
    /// at `from` (same list, same uses), it stays current at `to`. A barrier
    /// writes no texel, and every entry naming a depth texture with a twin,
    /// discarding or refusing goes through [`TwinLedger::step`] instead, so
    /// the proofs hold as they were. Any other bump in between (a copy, a
    /// clear, a resolve, a storing dispatch or draw) leaves `from` stale and
    /// [`ListLedger::begin`] drops every proof as before.
    pub(super) fn carry(&mut self, id: u64, from: u64, to: u64, uses: u64) {
        if (self.id, self.epoch, self.uses) == (id, from, uses) {
            self.epoch = to;
        }
    }
}

/// Advances `list`'s indirect epoch for a call that records barriers alone
/// and names no depth texture with a twin (no copy, clear, discard, draw or
/// dispatch rides on it), carrying the list's twin ledger over the bump
/// ([`ListLedger::carry`]). Without it, every unrelated title barrier
/// between the copy out of a twin and the next copy into it ended the
/// ledger's proof: the ledger left out almost nothing (`LARP_TWIN_LEDGER`).
pub(super) fn bump_barrier_epoch(list: &HostList) {
    let from = list.indirect_epoch();
    list.bump_indirect_epoch();
    if ledger_enabled() && list.has_twin_ledger() {
        let to = list.indirect_epoch();
        let (id, uses) = list.uses_key();
        with_ledger(list, |l| l.carry(id, from, to, uses));
    }
}

/// `f` on the ledger stored directly on `list` (zero global mutex contention
/// across concurrent recording threads). Called only where a call names a depth
/// texture with a twin, or discards/refuses while the list's ledger is active.
pub(super) fn with_ledger<R>(list: &HostList, f: impl FnOnce(&mut ListLedger) -> R) -> R {
    list.with_twin_ledger(f)
}

/// A copy into a twin left out by the ledger: counted, said once.
pub(super) fn twin_copy_left_out() {
    #[cfg(feature = "diagnostics")]
    stats::add(stats::TWIN_SKIPPED, 1);
    if crate::resource::TWIN_COPIES_LEFT_OUT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(
            "depth twins: copies into a twin left out where the list proved the depth texture unchanged since it \
             last copied the pair (LARP_TWIN_LEDGER)"
        );
    }
}

/// `LARP_DEEP_BARRIERS`: same-layout read-to-read texture barriers and
/// read-to-read global barriers left out ([`orders_nothing`]).
pub(super) static IDENTITY_READS_ELIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `LARP_COPY_BATCH_BARRIERS`: exact repeats of a texture barrier that
/// changes no layout, in one call, left out ([`repeats_earlier`]).
pub(super) static REPEATS_COLLAPSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// A sync scope of one stage: one bit, not an aggregate (ALL, DRAW,
/// ALL_SHADING, NON_PIXEL_SHADING), not SPLIT. Any scope that overlaps it
/// contains it (the aggregates expand to their stages).
pub(super) fn single_stage(sync: u32) -> bool {
    const AGGREGATES: u32 = SYNC_ALL | SYNC_DRAW | SYNC_ALL_SHADING | 0x2000 | SYNC_SPLIT;
    sync.is_power_of_two() && sync & AGGREGATES == 0
}

/// Accesses that write nothing: vertex, constant and index buffers, depth
/// reads, shader resources, indirect arguments, copy and resolve sources,
/// ray tracing structure reads, the shading rate. Not COMMON (any) nor
/// NO_ACCESS.
pub(super) const READ_ACCESSES: u32 = 0x1 | ACCESS_CONSTANT_BUFFER | 0x4 | ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE | 0x4000 | 0x10000;

pub(super) fn reads_only(access: u32) -> bool {
    access != ACCESS_COMMON && access != ACCESS_NO_ACCESS && access & !READ_ACCESSES == 0
}

/// Whether a barrier of sync `sync`, accesses `access` (and, for a
/// texture, one layout on both sides, no flags) orders nothing: reads
/// before and after (no write to make visible, no hazard between reads), in
/// one stage the same on both sides. It changes no layout. What it would
/// add for a later barrier is the work before it in its stage, which any
/// later barrier whose SyncBefore reaches that stage waits for anyway
/// ([`single_stage`]); so leaving it out changes no ordering. A barrier
/// between two stages, or of an aggregate scope, chains one stage's work to
/// another's (LMB's wider `elides_deep_read_barrier` would drop those): kept.
pub(super) fn orders_nothing(sync: [u32; 2], access: [u32; 2]) -> bool {
    sync[0] == sync[1] && single_stage(sync[0]) && reads_only(access[0]) && reads_only(access[1])
}

pub(super) fn texture_orders_nothing(t: &Texture) -> bool {
    t.layout[0] == t.layout[1] && t.layout[0] != LAYOUT_UNDEFINED && t.flags == 0 && orders_nothing(t.sync, t.access)
}

pub(super) fn same_texture_barrier(a: &Texture, b: &Texture) -> bool {
    a.resource == b.resource && a.sub == b.sub && a.sync == b.sync && a.access == b.access && a.layout == b.layout
        && a.flags == b.flags
}

/// Whether `textures[at]` changes no layout and repeats an earlier barrier
/// of the call exactly, with no barrier between them changing the layout of
/// its texture: one `Barrier` call applies both at one point. Never an
/// ordering boundary ([`Texture::ordering_boundary`]): each half of a split
/// barrier pairs with one other half, so a repeated begin left out would
/// leave a later end without its begin.
pub(super) fn repeats_earlier(textures: &[Texture], at: usize) -> bool {
    let t = &textures[at];
    t.layout[0] == t.layout[1]
        && !t.ordering_boundary()
        && textures[..at].iter().any(|e| same_texture_barrier(e, t))
        && textures[..at].iter().filter(|e| e.resource == t.resource).all(|e| e.layout == t.layout && e.flags == 0)
}

/// One title call's barriers, finalized ([`Read::prepare_for_list`]), less
/// those that order nothing ([`orders_nothing`], `deep`) and the exact
/// repeats ([`repeats_earlier`], `collapse`). Returns how many of each
/// were left out.
pub(super) fn refine_call(globals: &mut Vec<Global>, textures: &mut Vec<Texture>, deep: bool, collapse: bool) -> [u64; 2] {
    let mut out = [0u64; 2];
    if deep {
        let before = globals.len() + textures.len();
        globals.retain(|g| !orders_nothing(g.sync, g.access));
        textures.retain(|t| !texture_orders_nothing(t));
        out[0] = (before - globals.len() - textures.len()) as u64;
    }
    if collapse && textures.len() > 1 {
        let mut at = 1;
        while at < textures.len() {
            if repeats_earlier(textures, at) {
                textures.remove(at);
                out[1] += 1;
            } else {
                at += 1;
            }
        }
    }
    if out[0] != 0 {
        IDENTITY_READS_ELIDED.fetch_add(out[0], std::sync::atomic::Ordering::Relaxed);
    }
    if out[1] != 0 {
        REPEATS_COLLAPSED.fetch_add(out[1], std::sync::atomic::Ordering::Relaxed);
    }
    out
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, true, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.note_barriers(&[FULL], &[]);
    bump_barrier_epoch(list);
    if coalesce_list_barriers() {
        list.queue_barriers(&[FULL], &[]);
    } else {
        record(&list.list7, &[FULL], &[]);
    }
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it.
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList7) {
    record(list, &[FULL], &[]);
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    pub(super) id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    pub(super) targets: u64,
    pub(super) since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    pub(super) calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    pub(super) ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    pub(super) stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pub(super) pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
pub(super) fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
pub(super) fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, index) in &read.told {
        marks.stated.insert(resource, Some(read.textures[index].layout[1]));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
pub(super) fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // Queue-specific layouts. Only direct generic read also holds
        // depth reads and resolve source.
        18 | 24 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        25 => SHADER | 0x800,
        20 | 26 => 0x8,
        21 | 27 => SHADER,
        22 | 28 => 0x800,
        23 | 29 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
pub(super) fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18 | 24) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

// ---- sorted ray-tracing address ranges (`LARP_BARRIERS_SORTED_RT`) ----
//
// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later). A build batch
// asks, for each build, whether its result or scratch range meets one an
// earlier build of the batch wrote; a list of half-open `[start, end)` GPU
// ranges kept sorted by start and coalesced answers in O(log K) and grows
// without the node allocations of a tree.

/// True if any non-empty half-open range of `incoming` meets one of `sorted`
/// (sorted ascending by start and coalesced, as [`merge_sorted_ranges`]
/// keeps it). O(M log K).
pub(crate) fn ranges_overlap_sorted(sorted: &[(u64, u64)], incoming: &[(u64, u64)]) -> bool {
    let (Some(first), Some(last)) = (sorted.first(), sorted.last()) else { return false };
    let (min_start, max_end) = (first.0, last.1);
    incoming.iter().any(|&(s, e)| {
        if e <= s || e <= min_start || s >= max_end {
            return false;
        }
        // The last range starting before `e`: coalesced ranges end in the
        // order they start, so it is the only one that can reach past `s`.
        let i = sorted.partition_point(|&(start, _)| start < e);
        i > 0 && sorted[i - 1].1 > s
    })
}

/// Adds `incoming` to `dst`, keeping it sorted ascending by start and
/// coalesced (overlapping or touching ranges joined; empty ones dropped).
/// The batch form of [`insert_sorted_range`] (the build batch inserts one
/// range a build), and its reference in the tests.
#[cfg(test)]
pub(crate) fn merge_sorted_ranges(dst: &mut Vec<(u64, u64)>, incoming: &[(u64, u64)]) {
    let before = dst.len();
    dst.extend(incoming.iter().copied().filter(|&(s, e)| s < e));
    if dst.len() == before || dst.len() <= 1 {
        return;
    }
    dst.sort_unstable_by_key(|&(s, _)| s);
    let mut write = 0usize;
    for read in 1..dst.len() {
        let (s, e) = dst[read];
        if s <= dst[write].1 {
            dst[write].1 = dst[write].1.max(e);
        } else {
            write += 1;
            dst[write] = (s, e);
        }
    }
    dst.truncate(write + 1);
}
