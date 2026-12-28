//! The host's command lists: their state, what is held for them and how they close.

use super::*;

/// What the host device must have for the layer's barriers: D3D12 enhanced
/// barriers (`D3D12_OPTIONS12.EnhancedBarriersSupported`), and its lists as
/// `ID3D12GraphicsCommandList7`, whose `Barrier` records them. The title's
/// barrier groups and the layer's own waits go to the host as enhanced
/// barriers (`crate::barriers`), and a title texture's host texture is
/// made in the layout the title names, which `ID3D12Device10` takes. The
/// error names the missing one; a device without it is no host device.
pub(super) fn enhanced_barriers(device: &ID3D12Device) -> Result<(), DeviceFailure> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: writes `options` of the given size.
    let query = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    check_barrier_support(query.map(|_| options.EnhancedBarriersSupported.as_bool()))?;
    device.cast::<ID3D12Device10>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device is no ID3D12Device10 (D3D12 enhanced barriers: a texture made in a layout), which the \
             layer requires",
        )
    })?;
    crate::allocators::closed_list(crate::allocators::DIRECT, device)?
        .cast::<ID3D12GraphicsCommandList7>()
        .map(drop)
        .map_err(|e| {
            windows::core::Error::new(
                e.code(),
                "the host device's command lists are no ID3D12GraphicsCommandList7 (D3D12 enhanced barriers), \
                 which the layer requires",
            )
        })?;
    Ok(())
}

pub(super) fn check_barrier_support(query: windows::core::Result<bool>) -> Result<(), DeviceFailure> {
    if query.inspect_err(|error| tracing::warn!(%error, "host device: enhanced barriers query failed"))? {
        return Ok(());
    }
    Err(DeviceFailure {
        error: windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no D3D12 enhanced barriers (D3D12_OPTIONS12.EnhancedBarriersSupported), which \
             the layer requires",
        ),
        missing_barriers: true,
        refused: None,
    })
}

/// Two held copies per set, so alternating colliding views stay lock-free.
pub(super) const HELD_LATELY_SETS: usize = 64;
pub(super) type HeldLately = [HeldSet; HELD_LATELY_SETS];

#[derive(Default)]
pub(super) struct HeldSet(pub(super) [std::sync::atomic::AtomicUsize; 2]);

impl HeldSet {
    #[inline(always)]
    pub(super) fn contains(&self, copy: usize) -> bool {
        self.0[0].load(Ordering::Relaxed) == copy || self.0[1].load(Ordering::Relaxed) == copy
    }

    /// Called under the deferred lock, after the map holds the copy.
    #[inline]
    pub(super) fn remember(&self, copy: usize) {
        let [first, second] = &self.0;
        let old = first.load(Ordering::Relaxed);
        if old != 0 {
            if second.load(Ordering::Relaxed) == 0 {
                second.store(copy, Ordering::Relaxed);
                return;
            }
            second.store(old, Ordering::Relaxed);
        }
        first.store(copy, Ordering::Relaxed);
    }
}

/// Two ways per set. As with named, recording is single-writer per list.
pub(super) const USED_LATELY_SETS: usize = HELD_LATELY_SETS;

#[derive(Default)]
pub(super) struct UsedSet {
    pub(super) copy: [std::sync::atomic::AtomicUsize; 2],
    pub(super) wanted: [AtomicU32; 2],
    pub(super) next: std::sync::atomic::AtomicU8,
}

impl UsedSet {
    #[inline(always)]
    pub(super) fn hit(&self, copy: usize, wanted: u32) -> bool {
        (0..2).any(|i| self.copy[i].load(Ordering::Relaxed) == copy
            && self.wanted[i].load(Ordering::Relaxed) == wanted)
    }

    /// Never leave two states for one texture. A write invalidates only
    /// that texture, preserving a colliding read in the other way.
    #[inline]
    pub(super) fn update(&self, copy: usize, wanted: Option<u32>) {
        let keys = self.copy.each_ref().map(|k| k.load(Ordering::Relaxed));
        let found = keys.iter().position(|&key| key == copy);
        let Some(wanted) = wanted else {
            if let Some(i) = found {
                self.copy[i].store(0, Ordering::Relaxed);
            }
            return;
        };
        let i = found.or_else(|| keys.iter().position(|&k| k == 0))
            .unwrap_or_else(|| self.next.load(Ordering::Relaxed) as usize);
        self.wanted[i].store(wanted, Ordering::Relaxed);
        self.copy[i].store(copy, Ordering::Relaxed);
        self.next.store((1 - i) as u8, Ordering::Relaxed);
    }

    pub(super) fn clear(&self) {
        for key in &self.copy {
            key.store(0, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub(super) fn held_lately_set(copy: usize) -> usize {
    ((copy as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
}

/// Dirty-field bitmask on [`HostList`] so [`HostList::clear`], submission
/// helpers, and read-only scans skip locking untouched mutex-protected fields.
pub(super) const DIRTY_SYNCED_TWIN: u16 = 1 << 0;
pub(super) const DIRTY_BARRIER_BATCHES: u16 = 1 << 1;
pub(super) const DIRTY_NAMED: u16 = 1 << 2;
pub(super) const DIRTY_ENTRIES: u16 = 1 << 3;
pub(super) const DIRTY_AWAY: u16 = 1 << 4;
pub(super) const DIRTY_TWINS: u16 = 1 << 5;
pub(super) const DIRTY_PIPELINES: u16 = 1 << 6;
pub(super) const DIRTY_CARD_READS: u16 = 1 << 7;
pub(super) const DIRTY_CARD_CONSTANTS: u16 = 1 << 8;
pub(super) const DIRTY_NOTES: u16 = 1 << 9;
pub(super) const DIRTY_SCRATCH: u16 = 1 << 10;
pub(super) const DIRTY_CARD_FILLS: u16 = 1 << 11;
pub(super) const DIRTY_CARD_DECLARED: u16 = 1 << 12;
pub(super) const DIRTY_CARD_CLOSED: u16 = 1 << 13;
pub(super) const DIRTY_GPU_WRITES: u16 = 1 << 14;
pub(super) const DIRTY_TWIN_LEDGER: u16 = 1 << 15;

/// A mask can add a second field to one already marked by this recording.
/// Only skip the atomic update when *all* the requested fields are dirty.
#[inline(always)]
pub(super) fn mark_fields(dirty: &std::sync::atomic::AtomicU16, bits: u16) {
    if dirty.load(Ordering::Relaxed) & bits != bits {
        dirty.fetch_or(bits, Ordering::Relaxed);
    }
}

/// The D3D12 list type host queue `queue` runs (`crate::queues`): direct
/// for [`crate::queues::GRAPHICS`], [`crate::queues::compute_type`] for the
/// compute queue.
pub(super) fn queue_list_type(queue: usize) -> D3D12_COMMAND_LIST_TYPE {
    if queue == crate::queues::COMPUTE { crate::queues::compute_type() } else { D3D12_COMMAND_LIST_TYPE_DIRECT }
}

/// Which of `types` (the lists of one `ExecuteCommandLists`, `None` for a
/// list left out) may not go to a queue running lists of type `queue`:
/// their places. D3D12 removes the device (`DXGI_ERROR_INVALID_CALL`,
/// `0x887A0001`) for a list of another type than its queue's.
pub(super) fn mistyped(queue: D3D12_COMMAND_LIST_TYPE, types: impl Iterator<Item = Option<D3D12_COMMAND_LIST_TYPE>>) -> Vec<usize> {
    types.enumerate().filter_map(|(i, t)| t.is_some_and(|t| t != queue).then_some(i)).collect()
}

/// `lists` as they go to host queue `queue`, less any list of another type
/// than the queue's (`LARP_LIST_TYPE_GUARD`, default on): such a list,
/// whichever path made it, would remove the device; left out, its work is
/// lost and the error is logged and counted instead. With nothing
/// mistyped (always, where the lists are made right) the lists as given.
pub(super) fn typed_for_queue(queue: usize, lists: &[Option<ID3D12CommandList>]) -> std::borrow::Cow<'_, [Option<ID3D12CommandList>]> {
    static ON: OnceLock<bool> = OnceLock::new();
    static LEFT_OUT: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| {
        let on = crate::optimization("LARP_LIST_TYPE_GUARD");
        tracing::info!(on, "submissions: lists of another type than their queue's left out (LARP_LIST_TYPE_GUARD)");
        on
    }) {
        return std::borrow::Cow::Borrowed(lists);
    }
    let want = queue_list_type(queue);
    // SAFETY: plain queries of live lists.
    let bad = mistyped(want, lists.iter().map(|l| l.as_ref().map(|l| unsafe { l.GetType() })));
    if bad.is_empty() {
        return std::borrow::Cow::Borrowed(lists);
    }
    let total = LEFT_OUT.fetch_add(bad.len() as u64, Ordering::Relaxed) + bad.len() as u64;
    if total <= 16 || total.is_power_of_two() {
        tracing::error!(
            queue = crate::queues::name(queue),
            want = want.0,
            places = ?bad,
            total,
            "submissions: lists of another type than their queue's left out (they would remove the device with              DXGI_ERROR_INVALID_CALL); a host list was made or reused for the wrong queue"
        );
    }
    std::borrow::Cow::Owned(lists.iter().enumerate().filter(|(i, _)| !bad.contains(i)).map(|(_, l)| l.clone()).collect())
}

#[cfg(test)]
pub(super) mod list_type_tests {
    use super::*;

    #[test]
    fn only_lists_of_another_type_than_the_queues_are_left_out() {
        let (direct, compute) = (Some(D3D12_COMMAND_LIST_TYPE_DIRECT), Some(D3D12_COMMAND_LIST_TYPE_COMPUTE));
        // A compute queue given a direct list (a graphics title list's host
        // list, or one reused from the other type's pool): that one.
        assert_eq!(mistyped(D3D12_COMMAND_LIST_TYPE_COMPUTE, [compute, direct, None, compute].into_iter()), vec![1]);
        // A direct queue given a compute list.
        assert_eq!(mistyped(D3D12_COMMAND_LIST_TYPE_DIRECT, [direct, compute, compute].into_iter()), vec![1, 2]);
        // Right types, and lists left out (`None`): nothing.
        assert!(mistyped(D3D12_COMMAND_LIST_TYPE_DIRECT, [direct, None, direct].into_iter()).is_empty());
        assert!(mistyped(D3D12_COMMAND_LIST_TYPE_COMPUTE, std::iter::empty()).is_empty());
    }

    #[test]
    fn the_queues_run_their_own_list_types() {
        assert_eq!(queue_list_type(crate::queues::GRAPHICS), D3D12_COMMAND_LIST_TYPE_DIRECT);
        assert_eq!(queue_list_type(crate::queues::COMPUTE), crate::queues::compute_type());
    }
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// True when this host list is backed by a `D3D12_COMMAND_LIST_TYPE_COMPUTE`
    /// allocator (`LARP_ASYNC_COMPUTE=1`).
    pub(crate) compute: bool,
    /// Work for submission time, in recorded order.
    pub(super) deferred: Mutex<Deferred>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    pub(super) held_lately: HeldLately,
    /// Repeated reads of the same texture and state skip named.
    pub(super) used_lately: [UsedSet; USED_LATELY_SETS],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    pub(super) scratch: Mutex<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    pub(super) named: Mutex<FastMap<usize, Named>>,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    pub(super) entries: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    pub(super) away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    pub(super) twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pub(super) pass_state: std::sync::atomic::AtomicBool,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    pub(super) uses_changed: std::sync::atomic::AtomicU64,
    pub(super) texture_writes: std::sync::atomic::AtomicU64,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    pub(super) behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list and its list behind last
    /// recorded from, held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    pub(super) leases: Mutex<[Option<crate::allocators::Lease>; 2]>,
    /// The pipelines the list binds, for reports of slow submissions.
    /// Stored as `Vec<Arc<str>>` (deduplicated lazily on slow/crash logs) to
    /// avoid `BTreeSet<String>` balancing and heap allocation on pipeline switches.
    pub(super) pipelines: Mutex<Vec<std::sync::Arc<str>>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    pub(super) budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` only for diagnostics.
    pub(super) card_budget: OnceLock<Option<ID3D12Resource>>,
    /// The close of this recording left [`HostList::card_budget`] zeroed and
    /// `COMMON` (`crate::bubbles`, `LARP_BUDGET_ZERO_AT_CLOSE`).
    pub(super) card_budget_zero_at_close: std::sync::atomic::AtomicBool,
    /// The list's last submitted recording left its card budget zeroed: the
    /// next recording records no zeroing (and no barrier) at its first clamp.
    pub(super) card_budget_primed: std::sync::atomic::AtomicBool,
    /// The queue and fence of that submission, for a later one on the other
    /// queue to go behind (its close wrote the zeros there).
    pub(super) card_budget_submission: Mutex<Option<(usize, u64)>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    pub(super) indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Device-local slab(s) for card-side constant/padded SRV copies (`HostList::card_constants`),
    /// taken from the global [`CARD_CONST_SPARE`] pool on first use and returned on
    /// `HostList::reset()` / `Drop` so idle command lists pin zero `Pool::Bind` VRAM.
    pub(super) card_constants: Mutex<CardConstants>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    pub(super) card_reads: Mutex<Vec<(usize, usize, usize)>>,
    /// Whether this list recorded ray-tracing traversal reads (`rt::structure`
    /// or `rt::heap_structures`) or acceleration-structure/positions writes
    /// (`rt::record_jobs` or `rt::copied`), for cross-queue ordering in [`Touch`]
    /// (larp #5507).
    pub(super) rt_read: std::sync::atomic::AtomicBool,
    pub(super) rt_write: std::sync::atomic::AtomicBool,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    pub(super) repeat: std::sync::atomic::AtomicU8,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    pub(super) card_fills: Mutex<Vec<CardFill>>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    pub(super) card_declared: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    pub(super) card_closed: Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    pub(super) id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    pub(super) refresh_epoch: std::sync::atomic::AtomicU64,
    /// Bumped whenever a GPU command on this list may write or synchronize
    /// memory (barriers, dispatches, copies, clears, foreign passes); scopes
    /// `draw::State`'s cached zero-GS indirect argument expansion.
    pub(super) indirect_epoch: std::sync::atomic::AtomicU64,
    /// The title address of the dispatch record last split on this list
    /// (`LARP_CLAMP_REUSE`), while nothing recorded since can have changed it;
    /// else 0 ([`HostList::split_record`]).
    pub(super) split_record: std::sync::atomic::AtomicU64,
    /// Whether at least one GPU-observable command (draw, dispatch, indirect,
    /// barrier, copy, clear, resolve, occlusion query, or foreign pass) was
    /// recorded since the list opened. Empty / state-only lists are skipped
    /// at `ExecuteCommandLists` (`Host::submit`).
    pub(super) gpu_work: std::sync::atomic::AtomicU8,
    /// What depth/twin copies made equal on this list when `gpu_work` is
    /// GPU_TWIN_SYNCED (tracks up to 8 concurrent pairs under `LARP_TWIN_VERSIONING`).
    pub(super) synced_twin: Mutex<TwinSyncTracker>,
    /// The copies of depth textures into their twins that the list still
    /// owes, and whether it owes any (`LARP_TWIN_GIVE_LATE`,
    /// [`HostList::twin_in_later`]).
    pub(super) due: Mutex<TwinsDue>,
    pub(super) any_due: std::sync::atomic::AtomicBool,
    /// Per-list `TwinLedger` (`LARP_TWIN_LEDGER`), stored inline on the list
    /// to eliminate global ledger mutex contention across recording threads.
    pub(super) twin_ledger: Mutex<crate::barriers::ListLedger>,
    /// Title barriers can be replayed on a submission prelude when the
    /// list only records barriers and no depth-twin work or other commands.
    pub(super) barrier_batches: Mutex<Vec<crate::barriers::Batch>>,
    /// Coalesced in-list enhanced barriers queued until the next GPU action
    /// or list close (`HostList::queue_barriers` / `flush_pending_barriers`).
    pub(super) has_pending_barriers: std::sync::atomic::AtomicBool,
    pub(super) pending_barriers: Mutex<crate::barriers::Batch>,
    /// Where the native recording stands ([`closing::State`]): a logically
    /// closed title recording whose worker left the native list open is
    /// parked; only the submitter can append commands after that handoff.
    pub(super) close_state: Mutex<closing::State>,
    /// Bitmask of optional mutex-protected fields touched since the last clear
    /// (`DIRTY_*`), so `clear()` and submission scans skip untouched mutexes.
    pub(super) dirty: std::sync::atomic::AtomicU16,
    /// Counts the list in [`ALIVE`] while it lives.
    pub(super) _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    pub(super) queries: crate::query::OnList,
    /// Its timestamps of the card's clock, for the profiler's zones
    /// (`crate::cardzones`).
    pub(crate) zones: crate::cardzones::OnList,
    /// The texts of the markers `note_op` and `note_program` set, in order
    /// (for device-removed data without marker texts), with the host GPU
    /// range a copy reads.
    pub(super) notes: Mutex<Vec<Note>>,
    /// With `LARP_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    pub(super) stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    pub(super) barrier_marks: Mutex<crate::barriers::Marks>,
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
pub(super) type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The recording at the end of a submission's final fence group.
pub(crate) enum SubmissionTail<'a> {
    Title(&'a HostList),
    CopyBack(&'a HostList, &'a ID3D12GraphicsCommandList),
    Prelude(bool, Small),
}

impl SubmissionTail<'_> {
    pub(crate) fn list(&self) -> &ID3D12GraphicsCommandList {
        match self {
            Self::Title(title) => &title.list,
            Self::CopyBack(_, list) => list,
            Self::Prelude(_, (_, list)) => list,
        }
    }

    pub(crate) fn mark(&self, name: &'static str) {
        match self {
            Self::Title(title) => crate::cardzones::own(title, name),
            Self::CopyBack(..) | Self::Prelude(..) => crate::cardzones::layer(self.list(), false, name),
        }
    }

    pub(crate) fn finish_mark(&self) {
        if !matches!(self, Self::Title(_)) {
            crate::cardzones::layer_close(self.list());
        }
    }

    pub(crate) fn close(self, number: u64, lists: &mut Vec<Option<ID3D12CommandList>>) {
        match self {
            // The native close goes to the close worker (`LARP_ASYNC_CLOSE`)
            // while the submission's sends and signals are prepared; every
            // run's close is joined before its lists go to a queue.
            Self::Title(title) => title.close_parked_async(),
            Self::CopyBack(owner, list) => {
                owner.close_behind(list);
                lists.push(Some((*list).clone().into()));
            }
            Self::Prelude(compute, small) => {
                // SAFETY: this thread owns the open list and its allocator lease.
                if let Err(e) = unsafe { small.1.Close() } {
                    fail(format_args!("the submission prelude did not close ({e})"));
                }
                lists.push(Some((*small.1).clone()));
                keep_small_for(compute, number, small, Vec::new());
            }
        }
    }
}

/// The places in [`HostList::leases`].
pub(super) const LEASE_LIST: usize = 0;
pub(super) const LEASE_BEHIND: usize = 1;

pub(super) const GPU_EMPTY: u8 = 0;
pub(super) const GPU_BARRIERS: u8 = 1;
pub(super) const GPU_COMMANDS: u8 = 2;
pub(super) const GPU_TWIN_SYNCED: u8 = 3;

/// An open native list holds its allocator exclusively. Limit the number
/// parked by title workers while waiting for a submission to take them.
pub(super) const MOST_PENDING_CLOSES: usize = 64;
pub(super) static PENDING_CLOSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Explicit 0 keeps all closes on recording workers. Explicit 1 parks
/// every eligible list up to the original limit. Unset learns where a
/// following barrier or maintenance list could share an open recording.
pub(super) fn defer_close() -> Option<bool> {
    static DEFER: OnceLock<Option<bool>> = OnceLock::new();
    *DEFER.get_or_init(|| std::env::var("LARP_DEFER_CLOSE").ok().map(|v| defer_close_requested(Some(&v))))
}

pub(super) fn defer_close_requested(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

// A hint affects only when to Close. The submitter still proves adjacency,
// uniqueness and fence boundaries from the current submission. Collisions
// can waste a parked allocator, never move commands. Keep the speculative
// budget below the explicit limit and expire hints after two frames.
pub(super) const AUTO_PENDING_CLOSES: usize = 16;
pub(super) static APPEND_HINTS: [AtomicU64; 256] = [const { AtomicU64::new(u64::MAX) }; 256];
pub(super) static APPENDED: AtomicU64 = AtomicU64::new(0);
pub(super) static AUTO_PARKED: AtomicU64 = AtomicU64::new(0);

pub(super) fn append_hint(compute: bool, epoch: u64, steps: usize) -> &'static AtomicU64 {
    let key = (epoch as usize).wrapping_mul(31).wrapping_add(steps);
    &APPEND_HINTS[2 * (key % (APPEND_HINTS.len() / 2)) + usize::from(compute)]
}

pub(super) fn recent_append(frame: u64, hinted: u64) -> bool {
    frame.checked_sub(hinted).is_some_and(|age| age <= 2)
}

/// The next nonempty recording may need a prelude, or consist entirely
/// of foldable barriers. Empty lists preserve the candidate until a mark.
pub(super) fn append_candidate<T>(
    prior: &mut Option<T>, current: T, work: u8, maintenance: bool, mark: bool,
) -> Option<T> {
    let hint = if maintenance || work == GPU_BARRIERS { prior.take() } else { None };
    if mark {
        *prior = None;
    } else if work >= GPU_COMMANDS {
        *prior = Some(current);
    }
    hint
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
pub(crate) const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads.
pub(super) type Note = (String, Option<(u64, u64)>);

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
pub(super) struct Named {
    /// Held until the list is reset.
    pub(super) _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    pub(super) last: u32,
    pub(super) seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    pub(super) write: bool,
}

impl Named {
    pub(super) fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, seen: 0, write: false }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
pub(super) const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
