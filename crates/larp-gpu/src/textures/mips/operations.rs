//! Operations on mip levels, queued and paced over the frames.

use super::*;

impl PendingOps {
    pub(super) const fn new() -> Self {
        Self { ops: Vec::new(), required: Vec::new(), held: Vec::new(), loaded: VecDeque::new(), serial: 0 }
    }

    /// A loaded handle's exchange to `hosted`, queued with its `Shows` in
    /// this critical section.
    pub(super) fn loaded_show(&mut self, handle: u64, hosted: &Arc<Hosted>) {
        self.serial += 1;
        self.loaded.push_back((self.serial, handle, hosted.clone()));
    }

    /// The last serial whose exchange and every earlier one left with a
    /// drain: a loaded `Shows` pacing held back keeps it and every later
    /// one from being marked submitted.
    pub(super) fn taken_prefix(&self) -> u64 {
        let mut end = self.serial;
        for (op, _) in &self.held {
            let Op::Shows { handle, hosted } = op else { continue };
            if let Some(&(serial, ..)) =
                self.loaded.iter().find(|(_, h, shown)| h == handle && Arc::ptr_eq(shown, hosted))
            {
                end = end.min(serial - 1);
            }
        }
        end
    }

    pub(super) fn extend(&mut self, ops: impl IntoIterator<Item = Op>, required: bool) {
        let start = self.ops.len();
        self.ops.extend(ops);
        if required {
            self.required.extend(start..self.ops.len());
        }
    }

    pub(super) fn mark_required(&mut self, fresh: &mut [Paced]) {
        for index in self.required.drain(..) {
            fresh[index].must = true;
        }
    }
}

// Fast empty drain adapted from larp-more-better v0.6.1 (1ba3715,
// GPL-3.0-or-later). Maintenance already runs separately in submission().
pub(super) struct OpQueue {
    pub(super) queued: Mutex<PendingOps>,
    pub(super) pending: AtomicBool,
    /// The loaded exchanges' prefix the last drain took
    /// ([`PendingOps::taken_prefix`]). `Host::submit` serializes take
    /// through either direct execution or `PreludeSends::finish`. These are
    /// cumulative loaded exchange counts, not GPU fences: an upload queued
    /// after the take belongs to a later prefix.
    pub(super) taken: AtomicU64,
}

impl OpQueue {
    pub(super) const fn new() -> Self {
        Self { queued: Mutex::new(PendingOps::new()), pending: AtomicBool::new(false), taken: AtomicU64::new(0) }
    }

    pub(super) fn publish(&self, publish: impl FnOnce(&mut PendingOps)) {
        let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
        // Advertise before the registry can expose the handle. A drain
        // that observes pending waits for the entire exchange.
        self.pending.store(true, Release);
        publish(&mut queued);
    }

    pub(super) fn take(&self, fast: bool, budget: impl FnOnce() -> u64) -> Vec<Op> {
        if fast && !self.pending.load(Acquire) {
            return Vec::new();
        }
        let budget = budget();
        let mut queued = self.queued.lock().unwrap_or_else(|e| e.into_inner());
        let now = drain(&mut queued, budget);
        self.taken.store(queued.taken_prefix(), Relaxed);
        // A paced upload still needs another drain even without new work.
        self.pending.store(!queued.held.is_empty(), Release);
        now
    }
}

// The prefix of loaded exchanges sent (published after
// `ExecuteCommandLists`) and the prefix applied to the records under
// `MIPS.write()` ([`drain_sent`]).
pub(super) static SENT: AtomicU64 = AtomicU64::new(0);
pub(super) static APPLIED: AtomicU64 = AtomicU64::new(0);

pub(super) static OPS: OpQueue = OpQueue::new();

pub(super) fn queue(ops: impl IntoIterator<Item = Op>, required: bool) {
    OPS.publish(|queued| queued.extend(ops, required));
}

pub(super) fn optional_upgrade(shown: Option<&(u32, Arc<Shape>, Arc<Hosted>)>, first: u32) -> bool {
    shown.is_some_and(|(old, _, texture)| first < *old && texture.ready() && texture.exposed())
}

/// What waits for the submission about to start, in order.
///
/// Pacing (`LARP_MIPS_FRAME_BUDGET_MB`, default [`PACE_BUDGET_MB`]; `0`/`off`:
/// every op at every drain, as before): a burst of streamed levels put all
/// its uploads on one submission, a 6.5 ms stretch of copies on the graphics
/// queue in one frame while driving. Past the budget of upload bytes a
/// drain holds back whole groups of ops nothing can read yet, for a later
/// drain, oldest first:
///
/// - ops are grouped by every texture they name (into or from) and every
///   handle they show: a group is held whole or sent whole, so no texture is
///   read before its writes, written partly in one drain and partly in
///   another, or shown before its copies, and each handle's exchanges stay
///   in queue order (ops of different groups name nothing in common, so
///   sending one ahead of another changes nothing either reads);
/// - only finer levels replacing a visible mip may wait. First visibility
///   and GPU detile scratch on tight budgets always go immediately;
/// - a group goes at once if any texture it writes or shows has been
///   exposed (a registry entry, a slot or a resource object was made of it:
///   [`Hosted::exposed`]), has had a drain, or is a loaded handle's (its
///   object and its read-backs take the handle's texture as it is), or if
///   an op of it has waited [`PACE_MOST_DRAINS`] drains;
/// - a held exchange's texture waits behind the handle's entry in the
///   registry (`texevents::handle_shows`): the handle shows its last sent
///   texture, whole, until the drain that sends the held group. The storage
///   status after the read is not held (it was written when the copy was
///   queued), and nothing waits for a held copy.
///
/// The exposure an exchange makes is set under the registry's lock inside
/// [`OPS`]'s (`exchange`), and this decides under [`OPS`]'s lock: an op this
/// drain holds is of a texture nothing could show when it was decided, and
/// one an exchange exposes after it is in the group of that exchange's
/// op, which goes with the next drain, ahead of the lists that can read it.
pub(crate) fn take() -> Vec<Op> {
    static FAST: OnceLock<bool> = OnceLock::new();
    let fast = crate::perf_flags::env_bool(&FAST, "LARP_MIPS_FAST_EMPTY_DRAIN", "skip idle mip drains");
    let mut ops = OPS.take(fast, pace_budget);
    if !ops.is_empty() && crate::untile_sw4kb::enabled() && ops.iter().any(is_untile) {
        send_untiles(&mut ops);
    }
    ops
}

pub(super) fn is_untile(op: &Op) -> bool {
    matches!(op, Op::Upload { untile: Some(_), .. })
}

pub(super) fn owns_gpu_scratch(op: &Op) -> bool {
    matches!(op, Op::GpuUpload { .. }) || is_untile(op)
}

/// A streamed change owns its fresh texture exclusively until Shows.
/// If two reads supplied the same piece, a later SW4KB write supersedes
/// the earlier ordinary upload. Keep ordinary writes after it in place.
/// Retained copies are issued after the landings and target other levels.
pub(super) fn discard_superseded_uploads(ops: &mut [Op]) {
    let mut later = crate::host::FastSet::default();
    for op in ops.iter_mut().rev() {
        if let Op::Upload { into, copies, untile, .. } = op {
            let key = Arc::as_ptr(into) as usize;
            if let Some(batch) = untile {
                later.extend(batch.copies().map(|(sub, _)| (key, sub)));
            } else if !later.is_empty() {
                copies.retain(|&(sub, _)| !later.contains(&(key, sub)));
            }
        }
    }
}

/// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later). The local
/// host accepts only ordinary footprints and single-mip Prepared uploads.
/// Record the packed dispatches together on a direct list ahead of its
/// mip list. Keep an empty upload per destination for the host's normal
/// transitions, publication, compute ordering and retirement. Called only
/// under Host::submit, after both the MIPS and OPS locks have been released.
pub(super) fn send_untiles(ops: &mut [Op]) {
    let host = crate::host::host().expect("prepared streamed mip device");
    discard_superseded_uploads(ops);
    let (lease, list) = crate::allocators::create(crate::allocators::DIRECT, &host.device)
        .unwrap_or_else(|e| crate::host::fail(format_args!("opening streamed untile list ({e})")));
    let mut holds = Vec::new();
    static OVERLAP: OnceLock<bool> = OnceLock::new();
    let mut conflict = !*OVERLAP.get_or_init(|| crate::optimization("LARP_UPLOAD_OVERLAP"));
    for op in ops {
        let Op::Upload { into, buffer, untile, .. } = op else { continue };
        let Some(batch) = untile.take() else { continue };
        let ready = into.ready();
        conflict |= ready || into.exposed();
        let dst = D3D12_RESOURCE_STATE_COPY_DEST;
        // SAFETY: detile resolved this exact destination before queueing.
        // Restore a partial landing's rest state so the following host list
        // sees its expected initial state. Fresh textures start in COPY_DEST.
        unsafe {
            if ready {
                list.ResourceBarrier(&[crate::host::transition(buffer, into.rest(), dst)]);
            }
            batch.record_into(&list, buffer);
            if ready {
                list.ResourceBarrier(&[crate::host::transition(buffer, dst, into.rest())]);
            }
        }
        holds.push(batch);
    }
    // SAFETY: this list is exclusively recorded above. The current host
    // submission is already counted as started. Its graphics work and
    // compute dependencies cover the prelude and all referenced resources.
    unsafe {
        list.Close().unwrap_or_else(|e| crate::host::fail(format_args!("closing streamed untile list ({e})")));
        lease.closed();
        let command: ID3D12CommandList = list.into();
        // This queue entry point marks a graphics send and, for a shared
        // destination, orders it after preceding compute and copy work.
        host.tiles_send(conflict, |queue| crate::residency::execute(queue, &[Some(command.clone())]));
        crate::host::retire((lease, command, holds));
    }
}

pub(super) fn drain(queued: &mut PendingOps, budget: u64) -> Vec<Op> {
    let fresh = std::mem::take(&mut queued.ops);
    if queued.held.is_empty() && (budget == 0 || fresh.iter().map(upload_bytes).sum::<u64>() <= budget) {
        queued.required.clear();
        return fresh;
    }
    let prior = queued.held.len();
    let ops: Vec<(Op, u32)> =
        queued.held.drain(..).map(|(op, waited)| (op, waited + 1)).chain(fresh.into_iter().map(|op| (op, 0))).collect();
    let tight = ops.iter().any(|(op, _)| owns_gpu_scratch(op)) && crate::cardmem::tight_budget();
    let mut paced: Vec<Paced> = ops.iter().map(|(op, waited)| Paced::of(op, *waited, tight)).collect();
    // Only optional upgrades can have survived an earlier drain.
    queued.mark_required(&mut paced[prior..]);
    let send = pace(&paced, budget);
    let mut now = Vec::with_capacity(ops.len());
    let (mut later_ops, mut later_bytes) = (0, 0);
    for ((op, waited), (go, p)) in ops.into_iter().zip(send.into_iter().zip(&paced)) {
        if go {
            now.push(op);
        } else {
            later_ops += 1;
            later_bytes += p.bytes;
            queued.held.push((op, waited));
        }
    }
    add(PACED_OPS, later_ops);
    add(PACED_BYTES, later_bytes);
    now
}

/// The upload bytes a drain sends before it holds ops back, by default.
pub(super) const PACE_BUDGET_MB: u64 = 0;
/// The most drains an op is held back for.
pub(super) const PACE_MOST_DRAINS: u32 = 3;

/// [`take`]'s budget of upload bytes a drain; 0: no pacing.
pub(super) fn pace_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let asked = std::env::var("LARP_MIPS_FRAME_BUDGET_MB").ok();
        let mb = budget_mb(asked.as_deref());
        tracing::info!(mb, "perf: mip handle uploads paced per drain (LARP_MIPS_FRAME_BUDGET_MB, 0: off)");
        mb << 20
    })
}

pub(super) fn budget_mb(asked: Option<&str>) -> u64 {
    match asked.map(str::trim) {
        None | Some("") => PACE_BUDGET_MB,
        Some(v) if v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") => 0,
        Some(v) => v.parse().unwrap_or(PACE_BUDGET_MB),
    }
}

/// A footprint's bytes in its buffer (rows of blocks for a block-compressed
/// format).
pub(super) fn footprint_bytes(f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> u64 {
    let format = f.Footprint.Format.0;
    let blocks = matches!(format, 70..=84 | 94..=99);
    let rows = if blocks { f.Footprint.Height.div_ceil(4) } else { f.Footprint.Height };
    u64::from(f.Footprint.RowPitch) * u64::from(rows) * u64::from(f.Footprint.Depth.max(1))
}

/// The bytes an op copies from upload memory (a card-to-card copy: none).
pub(super) fn upload_bytes(op: &Op) -> u64 {
    match op {
        Op::Upload { untile: Some(batch), .. } => batch.copies().map(|(_, f)| footprint_bytes(&f)).sum(),
        Op::Upload { copies, .. } => copies.iter().map(|(_, f)| footprint_bytes(f)).sum(),
        Op::GpuUpload { prepared, .. } => footprint_bytes(&prepared.footprint),
        Op::Copy { .. } | Op::Shows { .. } => 0,
    }
}

/// What pacing knows of an op: the textures it names (their addresses; 0:
/// none), the handle it shows (0: none), its upload bytes, and whether it
/// must go with this drain.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Paced {
    pub(super) textures: [usize; 2],
    pub(super) handle: u64,
    pub(super) bytes: u64,
    pub(super) must: bool,
}

impl Paced {
    pub(super) fn of(op: &Op, waited: u32, tight: bool) -> Paced {
        // Something may read it already, or its texture is a loaded handle's.
        let must = |h: &Arc<Hosted>| h.exposed() || h.ready() || h.rest() != crate::texevents::shader_read();
        let key = |h: &Arc<Hosted>| Arc::as_ptr(h) as usize;
        let (textures, handle, must) = match op {
            Op::Upload { into, .. } | Op::GpuUpload { into, .. } => ([key(into), 0], 0, must(into)),
            Op::Copy { from, into, .. } => ([key(into), key(from)], 0, must(into)),
            Op::Shows { handle, hosted } => ([key(hosted), 0], *handle, must(hosted)),
        };
        let mut p = Paced { textures, handle, bytes: upload_bytes(op), must };
        p.require_if_pinned(waited, tight, owns_gpu_scratch(op));
        p
    }

    pub(super) fn require_if_pinned(&mut self, waited: u32, tight: bool, gpu: bool) {
        // A held Prepared owns one of the small card's scratch arenas.
        self.must |= waited >= PACE_MOST_DRAINS || (tight && gpu);
    }
}

/// Which of `ops` (in queue order) go with this drain. Ops that name a
/// texture or a handle in common are one group, sent or held whole. Groups
/// that must go, go; then the others, oldest first, while the budget holds
/// them (the oldest even past it when nothing else goes: progress, however
/// large); a group with no upload bytes always goes. Within each part the queue's order stays.
pub(super) fn pace(ops: &[Paced], budget: u64) -> Vec<bool> {
    if budget == 0 || ops.iter().map(|p| p.bytes).sum::<u64>() <= budget {
        return vec![true; ops.len()];
    }
    // Union-find over the ops; each group's root is its first op.
    let mut parent: Vec<usize> = (0..ops.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut first: crate::host::FastMap<(bool, u64), usize> = Default::default();
    for (i, p) in ops.iter().enumerate() {
        let names = p.textures.iter().filter(|&&t| t != 0).map(|&t| (false, t as u64));
        for name in names.chain((p.handle != 0).then_some((true, p.handle))) {
            let j = *first.entry(name).or_insert(i);
            let (a, b) = (root(&mut parent, i), root(&mut parent, j));
            // The earlier op stays the root.
            if a != b {
                let (low, high) = (a.min(b), a.max(b));
                parent[high] = low;
            }
        }
    }
    let roots: Vec<usize> = (0..ops.len()).map(|i| root(&mut parent, i)).collect();
    let mut must = vec![false; ops.len()];
    let mut bytes = vec![0u64; ops.len()];
    for (i, p) in ops.iter().enumerate() {
        must[roots[i]] |= p.must;
        bytes[roots[i]] += p.bytes;
    }
    let mut go = vec![false; ops.len()];
    let mut used: u64 = (0..ops.len()).filter(|&i| roots[i] == i && must[i]).map(|i| bytes[i]).sum();
    let mut any = false;
    for i in 0..ops.len() {
        if roots[i] != i {
            continue;
        }
        if must[i] || bytes[i] == 0 {
            go[i] = true;
        } else if used + bytes[i] <= budget || (!any && used == 0) {
            go[i] = true;
            used += bytes[i];
            any = true;
        }
    }
    roots.iter().map(|&r| go[r]).collect()
}

/// The record of `handle`, or the premise its use breaks: not of a
/// handle's shape or never handed out ([`UNKNOWN`]), released ([`STALE`]).
pub(super) fn record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    record_in(&mut m.slots, handle)
}

pub(super) fn record_ref(m: &Mips, handle: u64) -> Result<&Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = m.slots.get(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_ref().ok_or(STALE)
}

pub(super) fn mip_record_ref(m: &Mips, handle: u64) -> Result<&Record, usize> {
    record_ref(m, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}
