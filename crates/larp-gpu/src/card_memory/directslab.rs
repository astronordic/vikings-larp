// Adapted from larp-more-better v0.6.3 and VODKA v0.8.0 (GPL-3.0-or-later).
//! Sub-allocator for small CPU-visible VRAM (`GPU_UPLOAD`) buffers.
//!
//! D3D12 committed buffers are rounded up to 64 KiB by the runtime. In dense
//! scenes, the title holds 6,000+ small buffer objects (`Shadow::uploaded_copy`)
//! and write-combined taken buffers (`Shadow::owned_copy`) averaging ~2–8 KiB
//! each, wasting >350 MiB of 64 KiB alignment padding zeroes inside
//! `Pool::Copies`.
//!
//! This module packs eligible buffers (`<= MAX_SLICE`, non-readback, not in
//! the alias pool) into shared `4 MiB` `GPU_UPLOAD` (`ALLOW_UNORDERED_ACCESS`,
//! `COMMON`) slabs aligned to `ALIGN = 1536` bytes:
//!
//! - `1536 = LCM(512, 256, 16, 12, 8, 4, 2, 1)`, so every slice base offset
//!   and rounded slice length simultaneously satisfies CBV 256-byte alignment,
//!   `CopyTextureRegion` 512-byte placed footprint alignment, 12-byte
//!   `R32G32B32` typed views, and 16-byte/4-byte structured/raw views.
//! - Uploaded buffer objects (`PoolKind::Uploaded`) and taken WC buffers
//!   (`PoolKind::Taken`) use separate slab pools so different lifetimes do not
//!   interleave and pin each other's `4 MiB` slabs.
//! - Freed slices are held in a fence-gated retire queue until
//!   `host::finished() >= retired_at` before returning to their slab's free
//!   list. Reused slices are zero-initialized on the CPU (followed by
//!   `_mm_sfence()` for write-combined memory) before handover so D3D12's
//!   zero-initialized buffer invariant holds identically.
//! - Completely empty `4 MiB` slabs (`live == 0 && retiring == 0`) are dropped
//!   outside the pool lock by the bounded heap release worker.
//! - A slice is leased by handles ([`DirectLease`]): the copy's own, and one
//!   per host descriptor that views it ([`pin_view`], VODKA v0.8.0). The
//!   slice retires only when the last handle goes, so a descriptor slot the
//!   title has not rewritten never reads a slice handed to another buffer.
//!   Every handle is paired with a COM reference to the slab its owner holds
//!   longer than the handle; a slab whose references exceed its pool's and
//!   its handles' has an unpinned viewer, and its retirements wait.
//! - Each slice reserves [`crate::descriptor::host::VIEW_SLACK`] bytes past
//!   the payload (VODKA v0.8.0 #5522), so a typed view's tail stays inside
//!   its own slice and is never clamped short.
//! - A block is made before it is needed ([`Spare`], `LARP_SLAB_AHEAD`).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// Alignment of every slice base offset and length:
/// `LCM(512, 256, 16, 12, 8, 4, 2, 1) = 1536` bytes.
pub(crate) const ALIGN: u64 = 1536;

/// Size of each backing `GPU_UPLOAD` committed buffer (`4 MiB`, multiple of 64 KiB).
const SLAB_SIZE: u64 = 4 << 20;

/// Largest usable extent inside a slab that is an exact multiple of [`ALIGN`].
const USABLE: u64 = (SLAB_SIZE / ALIGN) * ALIGN;

/// Largest slice, typed view slack included (`48 KiB = 32 * 1536`).
/// Larger buffers already achieve >= 75% efficiency in their own 64 KiB committed
/// allocation and would fragment `4 MiB` slabs.
pub(crate) const MAX_SLICE: u64 = 48 << 10;

/// Largest title buffer eligible for sub-allocation: the typed view tail
/// (VODKA v0.8.0 #5522) must stay inside the slice, even at the cap.
const MAX_PAYLOAD: u64 = MAX_SLICE - crate::descriptor::host::VIEW_SLACK;

// memory.rs builds page-wide views with resource and copy bases both at zero.
const _: () = assert!(MAX_SLICE < crate::pager::PAGE as u64);

// LMB v0.8.0. Dedicated memory controls direct slabs independently of
// the smaller alias-pool sharing threshold.
const UNDER_16_GIB: u64 = 16 << 30;

/// Growth slack above `2 * live_slice_bytes` allowed for `directslab` backing slabs (`32 MiB`).
const SLAB_GROWTH_SLACK: u64 = 32 << 20;
/// Lower/upper bounds on total `directslab` backing VRAM (`1/16` of card budget, clamped `64..=256 MiB`).
const SLAB_CAP_MIN: u64 = 64 << 20;
const SLAB_CAP_MAX: u64 = 256 << 20;

fn slab_cap(card_budget: u64) -> u64 {
    if card_budget == 0 {
        SLAB_CAP_MAX
    } else {
        (card_budget / 16).clamp(SLAB_CAP_MIN, SLAB_CAP_MAX)
    }
}

/// Budget and fragmentation gate for creating a fresh `4 MiB` `GPU_UPLOAD` slab.
/// Refusing a new slab falls back to `ownedslab` / committed buffers tracked by `cardmem`.
fn may_grow_slab(live_slice_bytes: u64, slab_bytes: u64, card_budget: u64, over_budget: bool) -> bool {
    let next = slab_bytes.saturating_add(SLAB_SIZE);
    if over_budget || next > slab_cap(card_budget) {
        return false;
    }
    next <= live_slice_bytes.saturating_mul(2).saturating_add(SLAB_GROWTH_SLACK)
}

fn under_16_gib(dedicated: u64) -> bool {
    dedicated != 0 && dedicated < UNDER_16_GIB
}

/// Lifetime-separated pool tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PoolKind {
    Uploaded,
    Taken,
}

/// Statistics for diagnostics / logging: `[live_slabs, slab_bytes, live_slices, slice_bytes]`.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Returns `[live_slabs, slab_bytes, live_slices, slice_bytes]`.
pub(crate) fn stats() -> [u64; 4] {
    std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed))
}

/// Pure free-span tracker for a single slab (coalesces adjacent spans).
#[derive(Default)]
struct FreeRuns {
    /// Offset -> length, strictly disjoint and non-adjacent.
    spans: BTreeMap<u64, u64>,
    bytes: u64,
}

impl FreeRuns {
    fn take(&mut self, len: u64) -> Option<u64> {
        let (&at, &span_len) = self.spans.iter().find(|&(_, &n)| n >= len)?;
        self.spans.remove(&at);
        if span_len > len {
            self.spans.insert(at + len, span_len - len);
        }
        self.bytes -= len;
        Some(at)
    }

    fn give(&mut self, mut at: u64, mut len: u64) {
        let added = len;
        if let Some((&prev_at, &prev_len)) = self.spans.range(..at).next_back()
            && prev_at + prev_len == at
        {
            self.spans.remove(&prev_at);
            at = prev_at;
            len += prev_len;
        }
        if let Some(&next_len) = self.spans.get(&(at + len)) {
            self.spans.remove(&(at + len));
            len += next_len;
        }
        self.spans.insert(at, len);
        self.bytes += added;
    }
}

struct Slab {
    buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    ranges: SlabRanges,
    /// Live slices by offset: their length and their lease, for
    /// [`pin_view`]. An entry leaves when its lease retires.
    leases: BTreeMap<u64, (u64, Weak<LeaseCore>)>,
    /// Live [`DirectLease`] handles of this slab's slices. Each one's owner
    /// holds a COM reference to `buffer` for longer than the handle.
    handles: Arc<AtomicU32>,
}

impl Slab {
    /// Whether a COM reference to `buffer` is held by something that leases
    /// no slice: a view of the slab without a pin. Every reference beyond
    /// the pool's is paired with a handle taken after it and let go before
    /// it, so the count of handles never exceeds those references.
    fn unpinned_viewers(&self) -> bool {
        crate::host::references(&self.buffer) != 1 + self.handles.load(Ordering::Acquire)
    }
}

#[derive(Default)]
struct SlabRanges {
    /// Bytes past this offset have never been used.
    bump: u64,
    free: FreeRuns,
    live: u32,
    retiring: u32,
}

impl SlabRanges {
    fn take(&mut self, len: u64) -> Option<(u64, bool)> {
        let slice = if let Some(at) = self.free.take(len) {
            (at, true)
        } else if self.bump + len <= USABLE {
            let at = self.bump;
            self.bump += len;
            (at, false)
        } else {
            return None;
        };
        self.live += 1;
        Some(slice)
    }

    /// Whether [`SlabRanges::take`] of `len` succeeds. A slab whose free
    /// bytes in all are short of `len` is passed over without walking its
    /// spans: in a burst of small buffers most older slabs are packed full.
    fn fits(&self, len: u64) -> bool {
        self.bump + len <= USABLE || (self.free.bytes >= len && self.free.spans.values().any(|&n| n >= len))
    }

    /// Bytes of live or retiring slices.
    fn used(&self) -> u64 {
        self.bump - self.free.bytes
    }

    fn retire(&mut self) {
        self.live -= 1;
        self.retiring += 1;
    }

    /// Returns whether the slab is empty, once this retirement is complete.
    fn reclaim(&mut self, offset: u64, len: u64) -> bool {
        self.retiring -= 1;
        self.free.give(offset, len);
        self.live == 0 && self.retiring == 0
    }
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent write-combined
// mapping where each live slice owns an exclusively disjoint `[offset..offset+len)`.
unsafe impl Send for Slab {}

struct Retired {
    slab_id: u64,
    offset: u64,
    len: u64,
    retired_at: u64,
}

impl Retired {
    fn ready(&self, finished: u64) -> bool {
        self.retired_at <= finished
    }
}

struct SlabPool {
    next_id: u64,
    slabs: BTreeMap<u64, Slab>,
    retired: VecDeque<Retired>,
    last_drained: u64,
}

impl SlabPool {
    const fn new() -> Self {
        Self {
            next_id: 1,
            slabs: BTreeMap::new(),
            retired: VecDeque::new(),
            last_drained: 0,
        }
    }

    /// Drains all fence-completed retired slices back into their slabs and
    /// extracts any completely empty slabs to be dropped outside the lock.
    fn drain_retired(&mut self, finished: u64, dropped: &mut Vec<Slab>) {
        // Every new retirement targets started() + 1. Rechecking the same
        // fence on each allocation would rescan the entire pending queue.
        if finished <= self.last_drained || self.retired.is_empty() {
            return;
        }
        self.last_drained = finished;
        for _ in 0..self.retired.len() {
            let mut item = self.retired.pop_front().expect("queued direct slab slice");
            if !item.ready(finished) {
                self.retired.push_back(item);
                continue;
            }
            let empty = if let Some(slab) = self.slabs.get_mut(&item.slab_id) {
                // Host descriptors pin the slice they view (`pin_view`), so a
                // live view keeps its own slice and no other. A COM reference
                // without a handle (a view made with no pin) may still
                // address this retired slice: wait for it to go.
                if slab.unpinned_viewers() {
                    item.retired_at = crate::host::started().saturating_add(1);
                    self.retired.push_back(item);
                    continue;
                }
                slab.ranges.reclaim(item.offset, item.len)
            } else {
                false
            };
            if empty && let Some(slab) = self.slabs.remove(&item.slab_id) {
                STATS[0].fetch_sub(1, Ordering::Relaxed);
                STATS[1].fetch_sub(SLAB_SIZE, Ordering::Relaxed);
                dropped.push(slab);
            }
        }
    }

    /// Tries to allocate `alloc_len` from an existing slab ([`pick`]).
    /// Returns `(slab_id, offset, buffer, data, gpu, needs_zero)`.
    fn try_take(&mut self, alloc_len: u64, fullest: bool) -> Option<(u64, u64, ID3D12Resource, *mut u8, u64, bool)> {
        let slab_id = pick(self.slabs.iter().map(|(&id, slab)| (id, &slab.ranges)), alloc_len, fullest)?;
        let slab = self.slabs.get_mut(&slab_id)?;
        let (offset, needs_zero) = slab.ranges.take(alloc_len)?;
        Some((slab_id, offset, slab.buffer.clone(), slab.data, slab.gpu + offset, needs_zero))
    }
}

/// The slab a slice of `len` is cut from, of `slabs` in id order: the
/// oldest that fits, so the newest slabs empty and are let go first; or,
/// with `fullest` (the card's memory under pressure,
/// `crate::cardmem::pressure_level() >= 1`), the one that fits with the
/// most bytes in use (the oldest of equals), so slices pack into few slabs
/// and the sparse ones empty and return their 4 MiB sooner. Without
/// pressure the choice, and so the steady state, is as before.
fn pick<'a>(slabs: impl Iterator<Item = (u64, &'a SlabRanges)>, len: u64, fullest: bool) -> Option<u64> {
    let mut fitting = slabs.filter(|(_, ranges)| ranges.fits(len));
    if fullest {
        fitting
            .max_by_key(|&(id, ranges)| (ranges.used(), std::cmp::Reverse(id)))
            .map(|(id, _)| id)
    } else {
        fitting.next().map(|(id, _)| id)
    }
}

static UPLOADED: Mutex<SlabPool> = Mutex::new(SlabPool::new());
static TAKEN: Mutex<SlabPool> = Mutex::new(SlabPool::new());

fn pool_for(kind: PoolKind) -> &'static Mutex<SlabPool> {
    match kind {
        PoolKind::Uploaded => &UPLOADED,
        PoolKind::Taken => &TAKEN,
    }
}

/// A slice inside a `DirectSlab`, shared by every [`DirectLease`] handle of
/// it. When the last handle goes, retires the slice behind the next
/// submission so no in-flight GPU work can alias the memory before reuse.
struct LeaseCore {
    kind: PoolKind,
    slab_id: u64,
    offset: u64,
    alloc_len: u64,
}

impl LeaseCore {
    fn retire(&self, retired_at: u64) {
        STATS[2].fetch_sub(1, Ordering::Relaxed);
        STATS[3].fetch_sub(self.alloc_len, Ordering::Relaxed);
        let mut pool = pool_for(self.kind).lock().unwrap_or_else(|e| e.into_inner());
        let slab = pool.slabs.get_mut(&self.slab_id).expect("live direct slab");
        slab.ranges.retire();
        slab.leases.remove(&self.offset);
        pool.retired.push_back(Retired {
            slab_id: self.slab_id,
            offset: self.offset,
            len: self.alloc_len,
            retired_at,
        });
    }
}

impl Drop for LeaseCore {
    fn drop(&mut self) {
        // Always retire behind the NEXT submission (`started() + 1`): a lease
        // dropped while a command list is still being recorded (before
        // `Host::submit` increments `started()`) would otherwise see
        // `retired_at <= finished` and immediately free memory still referenced
        // by an unsubmitted command list.
        self.retire(crate::host::started().saturating_add(1));
    }
}

/// A handle on a slice inside a `DirectSlab`: the copy's own, or a host
/// descriptor's ([`pin_view`]). The slice retires when its last handle goes.
/// Its owner holds a COM reference to the slab for longer than the handle
/// (taken before it, let go after it: [`Slab::unpinned_viewers`]).
/// Adapted from VODKA v0.8.0 (`Arc<DirectLease>` view pinning),
/// GPL-3.0-or-later.
pub(crate) struct DirectLease {
    pub(crate) offset: u64,
    pub(crate) alloc_len: u64,
    core: Arc<LeaseCore>,
    handles: Arc<AtomicU32>,
}

impl DirectLease {
    fn of(core: Arc<LeaseCore>, handles: Arc<AtomicU32>) -> Self {
        handles.fetch_add(1, Ordering::AcqRel);
        Self { offset: core.offset, alloc_len: core.alloc_len, core, handles }
    }

    /// Another handle on the same slice. The caller must already hold its
    /// own COM reference to the slab and keep it past this handle.
    pub(crate) fn pin(&self) -> Self {
        Self::of(self.core.clone(), self.handles.clone())
    }

    /// The slice this leases, as one word: the same for every handle of
    /// it, and no other live slice's (or object's) while a handle lives.
    pub(crate) fn key(&self) -> usize {
        Arc::as_ptr(&self.core) as usize
    }
}

impl Drop for DirectLease {
    fn drop(&mut self) {
        // Count the handle out before the core: its retirement (the last
        // handle's) runs as `core` drops, after this.
        self.handles.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A new handle on the live slice of slab `resource` that byte `offset`
/// lies in, for a host descriptor about to view it; `None` if `resource` is
/// no direct slab or no live slice holds `offset` (the view is then guarded
/// only by [`Slab::unpinned_viewers`]). The caller must already hold its own
/// COM reference to `resource` and keep it past the handle.
pub(crate) fn pin_view(resource: &ID3D12Resource, offset: u64) -> Option<DirectLease> {
    if STATS[0].load(Ordering::Relaxed) == 0 {
        return None;
    }
    // SAFETY: a live resource; its description is immutable.
    if unsafe { resource.GetDesc() }.Width != SLAB_SIZE {
        return None;
    }
    use windows::core::Interface;
    let raw = resource.as_raw();
    for kind in [PoolKind::Uploaded, PoolKind::Taken] {
        let pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        let Some(slab) = pool.slabs.values().find(|slab| slab.buffer.as_raw() == raw) else { continue };
        let (&at, (len, lease)) = slab.leases.range(..=offset).next_back()?;
        if offset >= at + len {
            return None;
        }
        // A core whose last handle is going cannot be upgraded: its slice
        // retires and the unpinned view waits on the reference count.
        let core = lease.upgrade()?;
        return Some(DirectLease::of(core, slab.handles.clone()));
    }
    None
}

/// Result of a successful sub-allocation from [`alloc`].
pub(crate) struct DirectAlloc {
    // Drop before the resource. See Slab::unpinned_viewers.
    pub(crate) lease: DirectLease,
    pub(crate) buffer: ID3D12Resource,
    pub(crate) gpu: u64,
    /// Where the CPU maps the slice (write-combined card memory).
    pub(crate) data: *mut u8,
}

/// One maker of a pool's next slab at a time: threads that found no room
/// together wait for one slab and share it, where each made its own and all
/// but one went back.
static GROWING: [Mutex<()>; 2] = [const { Mutex::new(()) }; 2];

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_DIRECT_SLAB"))
}

/// Rounded slice length for a title buffer of `len` bytes, typed view slack
/// ([`crate::descriptor::host::VIEW_SLACK`]) included, or `None` if it
/// exceeds [`MAX_PAYLOAD`] and should use a standalone buffer.
#[inline]
fn slice_len(len: u64) -> Option<u64> {
    if len > MAX_PAYLOAD {
        return None;
    }
    Some((len + crate::descriptor::host::VIEW_SLACK).next_multiple_of(ALIGN))
}

/// Sub-allocates a zero-initialized CPU-visible VRAM slice for a small title
/// buffer (`len <= MAX_PAYLOAD`). Returns `None` if the padded size exceeds
/// the cap or if the host does not expose CPU-visible VRAM (`GPU_UPLOAD`).
pub(crate) fn alloc(kind: PoolKind, len: u64, readback: bool) -> Option<DirectAlloc> {
    let alloc_len = eligible_slice(len, readback)?;
    if !enabled() || !under_16_gib(crate::cardmem::dedicated_bytes()) {
        return None;
    }
    let host = crate::host::host()?;
    if !host.card_mapped_supported() {
        return None;
    }
    alloc_slice(host, kind, alloc_len)
}

fn eligible_slice(len: u64, readback: bool) -> Option<u64> {
    (!readback).then(|| slice_len(len)).flatten()
}

// Pending creation is charged too. Failure and a concurrent winner both
// roll back the reservation. Drain of the published slab returns the bytes.
struct SlabReservation;

impl SlabReservation {
    fn try_new(budget: u64, over: bool) -> Option<Self> {
        STATS[1].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |bytes| {
            may_grow_slab(STATS[3].load(Ordering::Relaxed), bytes, budget, over).then(|| bytes + SLAB_SIZE)
        }).ok()?;
        Some(Self)
    }

    fn commit(self) {
        std::mem::forget(self);
    }
}

impl Drop for SlabReservation {
    fn drop(&mut self) {
        STATS[1].fetch_sub(SLAB_SIZE, Ordering::Relaxed);
    }
}

fn release_slabs(slabs: Vec<Slab>) {
    for slab in slabs {
        // Under pressure every empty block goes back to the card, still on
        // the release thread: freeing one is a kernel call too.
        let unwanted = if crate::cardmem::pressure_level() == 0 { keep_block(slab) } else { Some(slab) };
        if let Some(slab) = unwanted {
            crate::heaps::release_later(slab, SLAB_SIZE);
        }
    }
}

/// A block of zeroes no pool holds yet. Making one is a kernel call of 3 to
/// 14 ms; in a burst of new objects every thread that found no room waited
/// for it ([`GROWING`]), the frame with them. A worker keeps [`SPARES_MOST`]
/// ready instead, from emptied blocks (which were freed, and made again
/// moments later) or new ones. `LARP_SLAB_AHEAD=0` turns it off.
struct Spare {
    buffer: ID3D12Resource,
    data: *mut u8,
}

// SAFETY: as [`Slab`]; nothing else writes a spare block's mapping.
unsafe impl Send for Spare {}

/// 8 MiB: a block for each pool.
const SPARES_MOST: usize = 2;
static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());

enum KeepWork {
    /// Make blocks until [`SPARES_MOST`] are ready.
    Fill,
    /// Zero this emptied block and keep it.
    Empty(Slab),
}

fn block_keeper() -> Option<&'static std::sync::mpsc::SyncSender<KeepWork>> {
    static KEEPER: OnceLock<Option<std::sync::mpsc::SyncSender<KeepWork>>> = OnceLock::new();
    KEEPER
        .get_or_init(|| {
            if !crate::renderopt::enabled_by_default("LARP_SLAB_AHEAD") {
                return None;
            }
            let (tx, rx) = std::sync::mpsc::sync_channel(8);
            std::thread::Builder::new()
                .name("larp-slab-ahead".into())
                .spawn(move || {
                    for work in rx {
                        match work {
                            KeepWork::Fill => fill_spares(),
                            KeepWork::Empty(slab) => keep_empty(slab),
                        }
                    }
                })
                .inspect_err(|e| tracing::warn!(error = %e, "could not start the direct slab worker"))
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

fn spares_short() -> bool {
    SPARES.lock().unwrap_or_else(|e| e.into_inner()).len() < SPARES_MOST
}

/// Hands an emptied block to the worker; gives it back if it is not wanted.
fn keep_block(slab: Slab) -> Option<Slab> {
    let Some(keeper) = block_keeper().filter(|_| spares_short()) else { return Some(slab) };
    let (std::sync::mpsc::TrySendError::Full(work) | std::sync::mpsc::TrySendError::Disconnected(work)) =
        keeper.try_send(KeepWork::Empty(slab)).err()?;
    match work {
        KeepWork::Empty(slab) => Some(slab),
        KeepWork::Fill => None,
    }
}

/// On the worker: `slab` was emptied behind the fence of its last slices and
/// nothing views it (`SlabPool::drain_retired`), so its bytes are ours.
fn keep_empty(slab: Slab) {
    if !spares_short() {
        crate::heaps::release_later(slab, SLAB_SIZE);
        return;
    }
    // SAFETY: the whole mapping of a block no slice or view is left in.
    unsafe { zero_slice(slab.data, SLAB_SIZE as usize) };
    let spare = Spare { buffer: slab.buffer.clone(), data: slab.data };
    drop(slab);
    SPARES.lock().unwrap_or_else(|e| e.into_inner()).push(spare);
}

/// On the worker, which alone adds blocks.
fn fill_spares() {
    while spares_short() {
        let figures = crate::cardmem::sweep_figures();
        if figures.is_some_and(|f| f.budget != 0 && f.used.saturating_add(SLAB_SIZE) > f.target()) {
            return;
        }
        let Some((buffer, data)) = crate::host::host().and_then(make_block) else { return };
        SPARES.lock().unwrap_or_else(|e| e.into_inner()).push(Spare { buffer, data });
    }
}

/// A fresh 4 MiB `GPU_UPLOAD` buffer, zeroed by its creation.
fn make_block(host: &crate::host::Host) -> Option<(ID3D12Resource, *mut u8)> {
    let _zone = larp_tracy::zone!("direct slab: a block made");
    host.card_mapped_buffer_as(crate::hostmem::Pool::Copies, SLAB_SIZE, true)
        .filter(|(_, data)| !data.is_null())
}

fn alloc_slice(host: &crate::host::Host, kind: PoolKind, alloc_len: u64) -> Option<DirectAlloc> {
    let finished = crate::host::finished();
    let fullest = crate::cardmem::pressure_level() >= 1;
    let mut dropped = Vec::new();
    let hit = {
        let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        pool.drain_retired(finished, &mut dropped);
        pool.try_take(alloc_len, fullest)
    };
    release_slabs(dropped);

    let (slab_id, offset, buffer, slab_data, gpu, needs_zero) = match hit {
        Some(h) => h,
        None => 'grown: {
            let _growing = GROWING[kind as usize].lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
                if let Some(hit) = pool.try_take(alloc_len, fullest) {
                    break 'grown hit;
                }
            }
            // Admission only applies to growth. Reuse stays available under
            // pressure. Reserve across both pools before the driver call.
            let figures = crate::cardmem::sweep_figures();
            let budget = figures.map_or(0, |f| f.budget);
            let over = figures.is_some_and(|f| f.budget != 0 && f.used.saturating_add(SLAB_SIZE) > f.target());
            let reservation = SlabReservation::try_new(budget, over)?;
            // A block made ahead, or a fresh one made outside the pool lock.
            let spare = SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop();
            if let Some(keeper) = block_keeper() {
                let _ = keeper.try_send(KeepWork::Fill);
            }
            let (buf, data) = match spare {
                Some(spare) => (spare.buffer, spare.data),
                None => make_block(host)?,
            };
            crate::host::name(&buf, || match kind {
                PoolKind::Uploaded => "direct slab: uploaded buffer objects (4 MiB)".into(),
                PoolKind::Taken => "direct slab: taken WC buffers (4 MiB)".into(),
            });
            // SAFETY: a live buffer.
            let base_gpu = unsafe { buf.GetGPUVirtualAddress() };
            let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
            // Another recording thread may have made a slab while the device
            // call ran. Pack into it and let ours go after unlocking rather
            // than pin 4 MiB with a single live slice (VODKA v0.8.0).
            if let Some(hit) = pool.try_take(alloc_len, fullest) {
                drop(pool);
                crate::heaps::release_later(buf, SLAB_SIZE);
                hit
            } else {
                let slab_id = pool.next_id;
                pool.next_id += 1;
                let ret_buf = buf.clone();
                pool.slabs.insert(
                    slab_id,
                    Slab {
                        buffer: buf,
                        data,
                        gpu: base_gpu,
                        ranges: SlabRanges {
                            bump: alloc_len,
                            live: 1,
                            ..SlabRanges::default()
                        },
                        leases: BTreeMap::new(),
                        handles: Arc::default(),
                    },
                );
                STATS[0].fetch_add(1, Ordering::Relaxed);
                reservation.commit();
                (slab_id, 0, ret_buf, data, base_gpu, false)
            }
        }
    };

    // SAFETY: `offset + alloc_len <= USABLE <= SLAB_SIZE`; the slice is
    // exclusively owned by this `DirectAlloc` (either fresh from bump or
    // reclaimed only after `finished >= retired_at`).
    let slice_ptr = unsafe { slab_data.add(offset as usize) };
    if needs_zero {
        // SAFETY: exclusively owned write-combined slice; flush WC buffers so
        // the GPU observes zeroes before any shader reads tail padding or
        // untouched bytes.
        unsafe { zero_slice(slice_ptr, alloc_len as usize) };
    }

    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(alloc_len, Ordering::Relaxed);

    // The slice's first handle, taken after `buffer`'s reference (see
    // Slab::unpinned_viewers), and published for `pin_view`.
    let core = Arc::new(LeaseCore { kind, slab_id, offset, alloc_len });
    let lease = {
        let mut pool = pool_for(kind).lock().unwrap_or_else(|e| e.into_inner());
        let slab = pool.slabs.get_mut(&slab_id).expect("live direct slab");
        slab.leases.insert(offset, (alloc_len, Arc::downgrade(&core)));
        DirectLease::of(core, slab.handles.clone())
    };
    Some(DirectAlloc { lease, buffer, gpu, data: slice_ptr })
}

/// SAFETY: the caller owns `len` writable bytes at `data`, with no pending GPU access.
pub(crate) unsafe fn zero_slice(data: *mut u8, len: usize) {
    // SAFETY: by the contract. The fence flushes the write-combined mapping.
    unsafe {
        std::ptr::write_bytes(data, 0, len);
        std::arch::x86_64::_mm_sfence();
    }
}

/// Reclaims fence-completed retired slices and drops completely empty `4 MiB`
/// slabs across both pools (called periodically from submission trim).
pub(crate) fn reclaim() {
    let finished = crate::host::finished();
    let mut dropped = Vec::new();
    for kind in [PoolKind::Uploaded, PoolKind::Taken] {
        if let Ok(mut pool) = pool_for(kind).try_lock() {
            pool.drain_retired(finished, &mut dropped);
        }
    }
    release_slabs(dropped);
}

#[cfg(test)]
mod tests;
