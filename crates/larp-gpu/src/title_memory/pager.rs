//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages. A block commits just the prefix covering its chunk,
//! rounded to 64 KiB. Empty small pages and returned blocks can stay
//! committed in a bounded per-order warm pool until reused or evicted.
//! An evicted block rejoins the buddy allocator only after its off-lock
//! decommit completes. A stale access can see old or reused bytes. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and can fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece (the pieces' line counts those reads). It reads a
//! piece's system copy with a copy that fails instead of faulting
//! (`crate::safecopy` `copy_known`): a page decommitted by then leaves the
//! rectangles zeroed and not drawn (counted in the pieces' line), and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]). Prefer the newest warm
//!   block of that order, then the lowest free address that fits.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block costs
//! its chunk's size rounded to 64 KiB, a new small page adds 64 KiB, and an
//! emptied small page takes it back. A map reserves its
//! blocks' budget first; small chunks reuse existing pages before charging
//! for a new one. Any budget refusal sets `g_mem_stream_starved`, and a
//! failed map returns its reservation and all its hand-outs. The peak is
//! kept. This module keeps its own count from what it holds, for the frame
//! line beside the title's.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content given up (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! On a shared page, only released slots still being written stay reserved.
//! Recheck those when the same class needs space, before charging a new page.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused and said
//! loudly ([`breach`]).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

// Adapted from ExzoTikStyle's larpcity/larp#6758. This replaces the
// kept-page bitmap, so warm and buddy ownership never overlap.
/// Maximum committed bytes retained in the per-order warm LIFO pool under healthy commit headroom.
const WARM_CAP_NORMAL: u64 = 512 << 20;
/// Reduced warm pool cap when system commit headroom drops below [`HEADROOM_LOW`].
const WARM_CAP_LOW: u64 = 128 << 20;
/// Warm pool cap when system commit headroom drops below [`HEADROOM_CRITICAL`].
const WARM_CAP_CRITICAL: u64 = 0;
const HEADROOM_LOW: u64 = 6 << 30;
const HEADROOM_CRITICAL: u64 = 3 << 30;
const HEADROOM_REFRESH: Duration = Duration::from_millis(250);
/// With [`keep_commit`], the pool may also take this share (1/4) of the
/// commit and physical headroom past [`KEEP_SPARE`], up to [`WARM_CAP_KEEP`],
/// on a host with more than [`KEEP_INSTALLED`] of memory. Every other host
/// keeps [`warm_cap_for_headroom`]'s caps, however much is free.
const KEEP_INSTALLED: u64 = 16 << 30;
const KEEP_SPARE: u64 = 8 << 30;
const KEEP_SHARE: u64 = 4;
const WARM_CAP_KEEP: u64 = 2 << 30;
/// What a falling cap gives back at most per [`HEADROOM_REFRESH`]. At once it
/// was the whole pool with little RAM left, and up to 384 MiB with little
/// commit, in decommits on whichever thread next streamed something. Blocks go
/// whole, so the last one of a step can pass it.
///
/// The steps ([`Caps`]) and [`CAP_RISE`] are adapted from Vodka Continued
/// 016b73ec, a8b052b7 and 53f208aa (skuzadev, GPL-3.0-or-later), there for
/// hosts of at most 16 GiB and any that is short of RAM. Here every host has
/// them: one of 32 GiB whose page file Windows sizes plays with 5 to 7 GiB of
/// commit left, on both sides of [`HEADROOM_LOW`].
const CAP_FALL: u64 = 64 << 20;
/// Headroom past a threshold before the cap rises over it again, so pages
/// just given back are not collected anew at the same threshold.
const CAP_RISE: u64 = 512 << 20;
/// Live blocks' kept tails take at most this share (1/4) of the cap, so they
/// cannot push the reusable blocks out of the pool.
const TAIL_SHARE: u64 = 4;
/// How many of an order's newest warm blocks are looked at for the best fit.
const FIT_SCAN: usize = 16;

static ARENA_GEN: AtomicU64 = AtomicU64::new(0);
static ARENA_LIFECYCLE: Mutex<()> = Mutex::new(());
// Absolute committed pages that outlived their arena (storage writes or
// failed decommits). Only an overlapping reservation can adopt them.
static RETIRED_PAGES: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
static ACTIVE_DECOMMITS: AtomicUsize = AtomicUsize::new(0);
static DECOMMIT_WAIT: Mutex<()> = Mutex::new(());
static DECOMMIT_CV: Condvar = Condvar::new();
static WARM_CAP_CACHE: Mutex<Option<std::time::Instant>> = Mutex::new(None);
static LAST_KEEP: AtomicU64 = AtomicU64::new(WARM_CAP_NORMAL);
static LAST_ADMIT: AtomicU64 = AtomicU64::new(WARM_CAP_NORMAL);
const MAX_RECLAIM_RETRIES: usize = 2;

#[cfg(test)]
static TEST_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
#[cfg(test)]
static TEST_KEEP: AtomicBool = AtomicBool::new(true);
/// [`TEST_HEADROOM`] goes through [`Caps::next`], each call a refresh,
/// instead of deciding the cap.
#[cfg(test)]
static TEST_STEPS: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static TEST_LOW_RAM: AtomicBool = AtomicBool::new(false);

/// Streamed pages stay committed across reuse while the host has room
/// (`LARP_STREAM_KEEP_COMMIT`, default on): the warm pool grows with spare
/// headroom, reused blocks keep their tails, a full arena gives back only
/// the blocks in the way, and adjacent decommits are one call. Off: at most
/// [`WARM_CAP_NORMAL`], every tail trimmed, the whole pool drained for room.
fn keep_commit() -> bool {
    #[cfg(test)]
    {
        TEST_KEEP.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::perf_flags::env_bool(&ON, "LARP_STREAM_KEEP_COMMIT", "streamed memory stays committed across reuse")
    }
}

fn warm_cap_for_headroom(headroom: Option<u64>) -> u64 {
    match headroom {
        None => WARM_CAP_NORMAL,
        Some(h) if h < HEADROOM_CRITICAL => WARM_CAP_CRITICAL,
        Some(h) if h < HEADROOM_LOW => WARM_CAP_LOW,
        Some(_) => WARM_CAP_NORMAL,
    }
}

/// The host's physical memory in bytes, None if it cannot be told. Windows
/// leaves out what the firmware reserves, so 16 GiB installed reads as less.
fn installed_memory() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    static BYTES: OnceLock<Option<u64>> = OnceLock::new();
    *BYTES.get_or_init(|| {
        // SAFETY: plain data the call fills in.
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        // SAFETY: a sized structure.
        let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
        (ok && m.ullTotalPhys != 0).then_some(m.ullTotalPhys)
    })
}

/// The warm pool's cap for the host's installed memory and its commit and
/// physical headroom.
fn warm_cap_for(keep: bool, installed: Option<u64>, headroom: Option<(u64, u64)>) -> u64 {
    let cap = warm_cap_for_headroom(headroom.map(|(commit, _)| commit));
    if !keep || cap < WARM_CAP_NORMAL || installed.is_none_or(|bytes| bytes <= KEEP_INSTALLED) {
        return cap;
    }
    // Both, as kept pages are resident: a large page file is no spare RAM.
    let spare = headroom.map_or(0, |(commit, physical)| commit.min(physical).saturating_sub(KEEP_SPARE));
    (cap + spare / KEEP_SHARE).min(WARM_CAP_KEEP) & !(PAGE as u64 - 1)
}

/// `LARP_STREAM_CAP_STEPS` (default on; `0` or `off` turns it off): the warm
/// pool's cap falls in steps and rises only past a margin ([`Caps`]), and
/// what a step gives back is decommitted off the threads of the title and of
/// the present ([`decommit_urgent`], [`reclaim_kept`]). Off, the cap follows
/// the headroom at once, little RAM empties the pool in one call, and every
/// decommit under [`HEADROOM_LOW`] runs in place.
fn cap_steps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_STREAM_CAP_STEPS", "the cap of kept streamed pages moves in steps")
}

fn low_ram() -> bool {
    #[cfg(test)]
    if TEST_LOW_RAM.load(Relaxed) {
        return true;
    }
    crate::heaps::low_ram()
}

/// The warm pool's two limits. While the cap falls, `keep` comes down in
/// steps and `admit` is already where it is going: what is freed meanwhile
/// does not take the place of what the steps give back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Caps {
    /// Blocks and tails past this are given back.
    keep: u64,
    /// While lower than `keep`: a freed block that would take the pool past
    /// this is not kept.
    admit: u64,
}

impl Caps {
    fn flat(cap: u64) -> Self {
        Self { keep: cap, admit: cap }
    }

    fn last() -> Self {
        Self { keep: LAST_KEEP.load(Relaxed), admit: LAST_ADMIT.load(Relaxed) }
    }

    fn store(self) {
        LAST_KEEP.store(self.keep, Relaxed);
        LAST_ADMIT.store(self.admit, Relaxed);
    }

    /// The limits after `self`, for `held` bytes kept now (None: the pager is
    /// busy): at most [`CAP_FALL`] down from what is there, so a cap nothing
    /// filled costs no time, and only once the last step is done. Up only
    /// where the cap would be with [`CAP_RISE`] less headroom.
    fn next(
        self,
        held: Option<u64>,
        low_ram: bool,
        keep: bool,
        installed: Option<u64>,
        headroom: Option<(u64, u64)>,
    ) -> Self {
        let cap = |headroom| if low_ram { 0 } else { warm_cap_for(keep, installed, headroom) };
        let less =
            |(commit, physical): (u64, u64)| (commit.saturating_sub(CAP_RISE), physical.saturating_sub(CAP_RISE));
        let (target, risen) = (cap(headroom), cap(headroom.map(less)));
        let admit = if target < self.admit { target } else { self.admit.max(risen) };
        let keep = match held {
            _ if target >= self.keep => self.keep.max(admit),
            Some(held) if held <= self.keep => target.max(held.saturating_sub(CAP_FALL)),
            _ => self.keep,
        };
        Self { keep, admit }
    }
}

/// The most `LARP_ARENA_KEEP` (MiB) allows, where it is set.
fn configured_warm_cap() -> Option<u64> {
    static LIMIT: OnceLock<Option<u64>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        std::env::var("LARP_ARENA_KEEP").ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|mb| mb.saturating_mul(1 << 20))
    })
}

/// Sample before acquiring either pager lock. Contenders reuse the last
/// sample instead of waiting on a system query.
fn cached_caps() -> Caps {
    #[cfg(test)]
    {
        let headroom = TEST_HEADROOM.load(Relaxed);
        if headroom != u64::MAX {
            let headroom = Some((headroom, headroom));
            if !TEST_STEPS.load(Relaxed) {
                return Caps::flat(warm_cap_for(keep_commit(), installed_memory(), headroom));
            }
            let caps = Caps::last().next(held_for_cap(), low_ram(), keep_commit(), installed_memory(), headroom);
            caps.store();
            return caps;
        }
    }
    let steps = cap_steps();
    if !steps && low_ram() {
        return Caps::flat(0);
    }
    let limit = configured_warm_cap().unwrap_or(u64::MAX);
    if let Ok(mut checked) = WARM_CAP_CACHE.try_lock() {
        let now = std::time::Instant::now();
        if checked.is_none_or(|last| now.saturating_duration_since(last) >= HEADROOM_REFRESH) {
            let headroom = crate::pipeline::avail_memory_headroom();
            let caps = if steps {
                Caps::last().next(held_for_cap(), low_ram(), keep_commit(), installed_memory(), headroom)
            } else {
                Caps::flat(warm_cap_for(keep_commit(), installed_memory(), headroom))
            };
            caps.store();
            *checked = Some(now);
        }
    }
    let Caps { keep, admit } = Caps::last();
    Caps { keep: keep.min(limit), admit: admit.min(limit) }
}

/// [`State::held`], None while the pager is busy.
fn held_for_cap() -> Option<u64> {
    let guard = STATE.try_lock().ok()?;
    Some(guard.as_ref().map_or(0, State::held))
}

#[derive(Clone, Copy, Debug)]
struct PendingDecommit {
    page: u32,
    order: Option<usize>,
    committed: u32,
}

impl PendingDecommit {
    /// The pages nothing else can hold: a whole block's, or just a tail's.
    fn span(&self) -> u32 {
        self.order.map_or(self.committed, |order| 1 << order)
    }
}

/// Decommits `items`, leaving 0 committed pages in those that were. Adjacent
/// ones share a call, as each call flushes every processor's TLB.
fn decommit_items(base: usize, items: &mut [PendingDecommit]) {
    if keep_commit() {
        items.sort_unstable_by_key(|item| item.page);
        for run in items.chunk_by_mut(|a, b| a.page + a.span() == b.page) {
            let [first, .., last] = &*run else { continue };
            let (page, span) = (first.page, last.page + last.committed - first.page);
            let committed = run.iter().map(|item| item.committed).sum();
            if State::decommit_at(base, page, span, committed) {
                run.iter_mut().for_each(|item| item.committed = 0);
            }
        }
    }
    // The rest, and each block of a run the host refused.
    for item in items.iter_mut().filter(|item| item.committed != 0) {
        if State::decommit_at(base, item.page, item.committed, item.committed) {
            item.committed = 0;
        }
    }
}

fn retire_pages(base: usize, page: u32, committed: u32) {
    let start = base + page as usize * PAGE;
    let mut retired = RETIRED_PAGES.lock().unwrap_or_else(|e| e.into_inner());
    retired.extend((0..committed).map(|i| start + i as usize * PAGE));
}

struct DecommitGuard;

impl DecommitGuard {
    fn acquire() -> Self {
        ACTIVE_DECOMMITS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for DecommitGuard {
    fn drop(&mut self) {
        if ACTIVE_DECOMMITS.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = DECOMMIT_WAIT.lock().unwrap_or_else(|e| e.into_inner());
            DECOMMIT_CV.notify_all();
        }
    }
}

fn wait_pending_decommits() {
    if ACTIVE_DECOMMITS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut guard = DECOMMIT_WAIT.lock().unwrap_or_else(|e| e.into_inner());
    while ACTIVE_DECOMMITS.load(Ordering::Acquire) != 0 {
        guard = DECOMMIT_CV.wait(guard).unwrap_or_else(|e| e.into_inner());
    }
}

struct PendingBatch {
    base: usize,
    arena_gen: u64,
    items: Vec<PendingDecommit>,
    _guard: DecommitGuard,
}

#[derive(Default)]
struct WarmPool {
    by_order: [VecDeque<WarmBlock>; MAX_ORDER + 1],
    next_age: u64,
    bytes: u64,
}

struct WarmBlock {
    page: u32,
    committed: u32,
    age: u64,
}

impl WarmPool {
    fn push(&mut self, page: u32, order: usize, committed: u32) {
        debug_assert!((1..=1 << order).contains(&committed));
        self.by_order[order].push_back(WarmBlock { page, committed, age: self.next_age });
        self.next_age += 1;
        self.bytes += u64::from(committed) * PAGE as u64;
    }

    fn pop_for(&mut self, order: usize, needed: u32) -> Option<WarmBlock> {
        // Buddy order rounds up. A 5-page and an 8-page request share
        // an order, but alternating their blocks adds a VirtualAlloc
        // under both pager locks and a tail decommit on every cycle.
        // Prefer a recent exact prefix. Keep the search and the shift
        // bounded, and preserve age order for global eviction.
        const RECENT: usize = 8;
        let q = &mut self.by_order[order];
        let block = if q.back()?.committed == needed || order == 0 {
            q.pop_back()?
        } else if let Some(back) = q.iter().rev().take(RECENT).position(|b| b.committed == needed) {
            q.remove(q.len() - 1 - back)?
        } else {
            q.pop_back()?
        };
        self.bytes -= u64::from(block.committed) * PAGE as u64;
        Some(block)
    }

    /// Of an order's newest blocks, the one whose committed pages fit
    /// `needed` best: the shortest that covers it, else the longest. The
    /// newest of equals.
    fn pop_fitting(&mut self, order: usize, needed: u32) -> Option<WarmBlock> {
        let blocks = &mut self.by_order[order];
        let (i, _) = blocks.iter().enumerate().rev().take(FIT_SCAN).min_by_key(|(_, b)| {
            let short = needed.saturating_sub(b.committed);
            (short, b.committed)
        })?;
        let block = blocks.remove(i)?;
        self.bytes -= u64::from(block.committed) * PAGE as u64;
        Some(block)
    }

    fn evict_oldest(&mut self, pending: &mut Vec<PendingDecommit>) -> bool {
        // Only the 21 queue heads can be oldest, independent of pool size.
        let Some((_, order)) = self.by_order.iter().enumerate()
            .filter_map(|(order, q)| Some((q.front()?.age, order))).min()
        else {
            return false;
        };
        let block = self.by_order[order].pop_front().unwrap();
        self.bytes -= u64::from(block.committed) * PAGE as u64;
        pending.push(PendingDecommit { page: block.page, order: Some(order), committed: block.committed });
        add(WARM_EVICTED, 1);
        true
    }

    fn evict_over(&mut self, cap: u64, pending: &mut Vec<PendingDecommit>) {
        while self.bytes > cap {
            if !self.evict_oldest(pending) {
                break;
            }
        }
    }
}

/// Decommits pending blocks outside both `STATE` and `Locked`, then briefly locks `STATE` to
/// return buddy-owned blocks if the same arena generation is still open. Keeping `_guard` alive
/// until all `VirtualFree` calls finish blocks `clear_arena`/`open` from reusing the range.
fn finish_decommits(batch: Option<PendingBatch>) {
    let Some(mut batch) = batch else {
        return;
    };
    // Record the remaining committed prefix in place. Only a successful
    // whole-block decommit can transfer ownership back to the buddy.
    decommit_items(batch.base, &mut batch.items);
    let mut g = state();
    let Some(st) = g.as_mut().filter(|s| s.arena_gen == batch.arena_gen && s.base == batch.base) else {
        drop(g);
        for item in batch.items {
            if item.committed != 0 {
                retire_pages(batch.base, item.page, item.committed);
            }
        }
        return;
    };
    for item in batch.items {
        if let Some(order) = item.order {
            if item.committed == 0 {
                st.buddy.give(item.page, order);
                continue;
            }
        } else if let Some((page, order, prefix)) = st.trimming.remove(&item.page).flatten() {
            // The prefix was freed during an off-lock retry. Reunite it
            // with any tail still committed before making it reusable.
            st.give(page, order, prefix + item.committed);
            // The freeing thread already enforced its cap without this
            // block. Use the current cap and leave eviction I/O off-lock.
            st.enforce_cap(st.warm_cap);
            continue;
        }
        if item.committed != 0 {
            st.pending_decommits.push(item);
        }
    }
}

/// `LARP_PAGER_BG_DECOMMIT` (default on; `0`/`off` decommits on the
/// calling thread, as before): [`finish_decommits`] of a map's hand-out or
/// release runs on a thread of its own ([`decommit_off_thread`]), so a
/// title or streaming thread never waits in `VirtualFree` (the process's
/// address-space lock and the TLB shootdowns across every core it costs)
/// for pages it has given back.
fn bg_decommit_on() -> bool {
    #[cfg(test)]
    {
        tests::TEST_BG_DECOMMIT.load(Relaxed)
    }
    #[cfg(not(test))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = std::env::var("LARP_PAGER_BG_DECOMMIT")
                .ok()
                .is_none_or(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
            tracing::info!(on, "streamed memory: arena pages are decommitted on a thread of their own (LARP_PAGER_BG_DECOMMIT)");
            on
        })
    }
}

/// Batches and bytes the background decommitter may hold, queued and in
/// hand ([`bg_admits`]): past either the calling thread decommits its own,
/// so what is given back never waits long to leave the commit charge.
const BG_MOST_BATCHES: usize = 64;
const BG_MOST_BYTES: u64 = 256 << 20;

/// Whether a batch of `bytes` joins `batches` batches of `held` bytes.
fn bg_admits(batches: usize, held: u64, bytes: u64) -> bool {
    batches < BG_MOST_BATCHES && held.saturating_add(bytes) <= BG_MOST_BYTES
}

/// The committed bytes a batch decommits.
fn batch_bytes(batch: &PendingBatch) -> u64 {
    batch.items.iter().map(|item| u64::from(item.committed) * PAGE as u64).sum()
}

struct BgQueue {
    batches: VecDeque<PendingBatch>,
    /// Batches being decommitted now (0 or 1).
    busy: usize,
    /// Bytes queued and in hand.
    bytes: u64,
}

static BG: Mutex<BgQueue> = Mutex::new(BgQueue { batches: VecDeque::new(), busy: 0, bytes: 0 });
/// Work for the decommitter; the decommitter is idle.
static BG_WORK: Condvar = Condvar::new();
static BG_IDLE: Condvar = Condvar::new();
/// Items queued or in hand: blocks and tails not given back yet, which a
/// map that finds no room waits for ([`State::take_pages`], [`flush_bg_decommits`]).
static BG_ITEMS: AtomicUsize = AtomicUsize::new(0);
/// Batches decommitted by the background thread, and by their callers
/// for want of room in its queue or under memory pressure.
static BG_DONE: AtomicU64 = AtomicU64::new(0);
static BG_INLINE: AtomicU64 = AtomicU64::new(0);

fn bg() -> std::sync::MutexGuard<'static, BgQueue> {
    BG.lock().unwrap_or_else(|e| e.into_inner())
}

/// Starts the decommitter once; whether it runs.
fn bg_worker() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| {
        let spawned = std::thread::Builder::new().name("larp-pager-decommit".into()).spawn(|| loop {
            let (batch, items, bytes) = {
                let mut q = bg();
                loop {
                    if let Some(batch) = q.batches.pop_front() {
                        q.busy += 1;
                        let items = batch.items.len();
                        let bytes = batch_bytes(&batch);
                        break (batch, items, bytes);
                    }
                    q = BG_WORK.wait(q).unwrap_or_else(|e| e.into_inner());
                }
            };
            finish_decommits(Some(batch));
            BG_DONE.fetch_add(1, Relaxed);
            let mut q = bg();
            q.busy -= 1;
            q.bytes = q.bytes.saturating_sub(bytes);
            BG_ITEMS.fetch_sub(items, Ordering::AcqRel);
            if q.batches.is_empty() && q.busy == 0 {
                BG_IDLE.notify_all();
            }
        });
        if let Err(error) = &spawned {
            tracing::warn!(%error, "streamed memory: no background decommitter; pages are decommitted where given back");
        }
        spawned.is_ok()
    })
}

/// Hands `batch` to the background decommitter, unless it is off, under
/// memory pressure (`urgent`: [`decommit_urgent`]) or its queue is full:
/// then decommits it here. Called with neither pager lock held.
fn decommit_off_thread(batch: Option<PendingBatch>, urgent: bool) {
    let Some(batch) = batch else { return };
    if urgent || !bg_decommit_on() || !bg_worker() {
        BG_INLINE.fetch_add(1, Relaxed);
        finish_decommits(Some(batch));
        return;
    }
    let bytes = batch_bytes(&batch);
    let mut q = bg();
    if !bg_admits(q.batches.len() + q.busy, q.bytes, bytes) {
        drop(q);
        BG_INLINE.fetch_add(1, Relaxed);
        finish_decommits(Some(batch));
        return;
    }
    BG_ITEMS.fetch_add(batch.items.len(), Ordering::AcqRel);
    q.bytes += bytes;
    q.batches.push_back(batch);
    drop(q);
    BG_WORK.notify_one();
}

/// Waits until the background decommitter has given back all it holds.
/// Called with neither pager lock held (it takes `STATE`).
fn flush_bg_decommits() {
    if BG_ITEMS.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut q = bg();
    while !q.batches.is_empty() || q.busy != 0 {
        q = BG_IDLE.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

/// Decommits run where pages are given back while commit headroom is critical
/// (the warm pool cut below its low cap; without [`cap_steps`], below its
/// normal one) or the PC is short of RAM. Not those of a cap that came down
/// (`step`: [`State::set_caps`]), up to [`CAP_FALL`] in one call.
fn decommit_urgent(step: bool) -> bool {
    let steps = cap_steps();
    if steps && step {
        return false;
    }
    let least = if steps { WARM_CAP_LOW } else { WARM_CAP_NORMAL };
    #[cfg(test)]
    {
        let headroom = TEST_HEADROOM.load(Relaxed);
        if headroom != u64::MAX && !TEST_STEPS.load(Relaxed) {
            return warm_cap_for_headroom(Some(headroom)) < least;
        }
    }
    low_ram() || LAST_ADMIT.load(Relaxed) < least
}

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_mem_stream_category_budgets`: [`CATEGORIES`] budgets of eight
    /// bytes each.
    pub categories: usize,
}

/// The title's streaming categories, each with a budget of its own.
const CATEGORIES: usize = 10;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// The category-scaling target in bytes. Zero uses the automatic target.
static ASKED: AtomicU64 = AtomicU64::new(0);
/// Whether a storage read the layer serves, not finished, writes `[at, at +
/// len)` (`larp_hle` dstorage `destination_in_flight`).
static IN_FLIGHT: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();
/// Writers hold ARENA_LIFECYCLE. Keep the odd interval to two stores so
/// readers never spin on a lock, storage request or host memory operation.
struct ArenaPublication {
    sequence: AtomicU64,
    base: AtomicUsize,
    reserved: AtomicUsize,
}

impl ArenaPublication {
    const fn new() -> Self {
        Self { sequence: AtomicU64::new(0), base: AtomicUsize::new(0), reserved: AtomicUsize::new(0) }
    }

    fn publish(&self, base: usize, reserved: usize) {
        self.sequence.fetch_add(1, Ordering::SeqCst);
        self.base.store(base, Ordering::SeqCst);
        self.reserved.store(reserved, Ordering::SeqCst);
        self.sequence.fetch_add(1, Ordering::SeqCst);
    }

    fn window(&self) -> (usize, usize) {
        loop {
            let before = self.sequence.load(Ordering::SeqCst);
            if before & 1 == 0 {
                let base = self.base.load(Ordering::SeqCst);
                let reserved = self.reserved.load(Ordering::SeqCst);
                if before == self.sequence.load(Ordering::SeqCst) {
                    return (base, reserved);
                }
            }
            std::hint::spin_loop();
        }
    }

    fn arena(&self) -> (usize, usize) {
        let (base, reserved) = self.window();
        (base, reserved / PAGE * PAGE)
    }
}

static ARENA: ArenaPublication = ArenaPublication::new();

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let (base, size) = ARENA.window();
    let (base, size) = (base as u64, size as u64);
    size != 0 && at < base + size && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = ARENA.arena();
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes a range, and `budget` the launch's category-scaling target.
/// Call before the title runs.
pub fn install(title: Title, in_flight: fn(usize, usize) -> bool, budget: Option<u64>) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
    ASKED.store(budget.unwrap_or(0), Relaxed);
}

/// The target for scaling streaming categories. Use the explicit target when
/// present. For an adapter under 10 GiB, otherwise use a third of the lesser
/// of its dedicated memory and the current process budget, rounded to 64 KiB.
///
/// An 8-10 GB adapter (at least [`TINY_CARD`], under 10 GiB) gets more than a
/// third: 3/5 of that lesser amount, at most [`EIGHT_GB_AUTO_CEIL`], at least
/// [`AUTO_FLOOR`] (or half the process budget when that is less), and never
/// more than two thirds of the process budget. A third starved 8 GB cards of
/// streaming headroom in dense districts. Adapted from larp-more-better
/// v0.6.3 (`pager.rs`, `auto_stream_budget`/`cap_eight_gb_budget`),
/// GPL-3.0-or-later.
fn auto_category_target(asked: u64, process_budget: u64, physical: u64) -> u64 {
    if asked != 0 {
        return asked;
    }
    if physical == 0 {
        return 0;
    }
    let avail = process_budget.min(physical);
    if physical >= (10 << 30) {
        return 0;
    }
    if physical < TINY_CARD || process_budget == 0 {
        return (avail / 3) & !0xFFFF;
    }
    let floor = AUTO_FLOOR.min(process_budget / 2);
    let target = (avail * 3 / 5).min(EIGHT_GB_AUTO_CEIL).max(floor);
    let cap = process_budget - process_budget.div_ceil(3);
    target.min(cap) & !0xFFFF
}

/// Below this much dedicated memory a card keeps the plain third.
const TINY_CARD: u64 = 7 << 30;

/// [`auto_category_target`]'s least on an 8-10 GB card (capped at half the
/// process budget).
const AUTO_FLOOR: u64 = 2880 << 20;

/// [`auto_category_target`]'s most on an 8-10 GB card.
const EIGHT_GB_AUTO_CEIL: u64 = 4000 << 20;

/// The target the launch asked for (`larp run --stream-budget`) lowers
/// the category budgets in its ratio to the console pool. Where the
/// launch asked for none and the adapter's dedicated
/// memory is under 10 GiB, a third of the smaller of that and the
/// process's card budget is used instead ([`auto_category_target`]).
///
/// The title's budgets are constants its graphics init sets by the console
/// it sees (`xmem_set_stream_budgets`). When a category is over budget,
/// the title lowers the level caps of the lowest-priority owners in it.
///
/// Keep the native total pool: it also admits loads that category fitting
/// cannot discard, including the resources needed to finish opening a map
/// or phone. Lowering that pool to the card's streaming target can leave
/// those loads retrying forever even after category caps have been lowered.
/// The total pool is host memory, not a hard limit on host VRAM; the card's
/// allocations still obey the separate card-memory budget.
///
/// Called from [`open`]: the title's init calls the pager's init right
/// after it has set the budgets and has read the pool's for nothing but
/// that call's arguments, and no hand-out comes before it. A budget is a
/// multiple of 64 KiB. A target at or above the native pool changes nothing.
fn lower_categories() {
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    let source = if asked != 0 { "--stream-budget" } else { "auto for this card's memory" };
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    let process = crate::cardmem::figures().map_or(0, |f| f.budget);
    let asked = auto_category_target(asked, process, physical);
    if asked == 0 {
        return;
    }
    let t = title();
    // SAFETY: init is paused and the title's native pool counter is live.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if own == 0 || asked >= own {
        tracing::warn!(
            asked_mb = asked >> 20,
            title_mb = own >> 20,
            "streamed memory: the category target ({}) is not below the native pool; category budgets stay unchanged",
            source
        );
        return;
    }
    // SAFETY: init is paused in the pager's open, before any hand-out;
    // the resolved counters and ten categories are live title memory.
    let Some(categories) = (unsafe { scale_categories(t, asked) }) else { return };
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "streamed memory: the native total pool stays {} MB; category target {} MB ({}), category budgets from {} MB to {} MB",
        own >> 20,
        asked >> 20,
        source,
        mb(0),
        mb(1)
    );
}

/// Lowers category targets without restricting the admission of required loads.
/// Returns each category's old and new budget, or None for no reduction.
///
/// # Safety
/// The title's counters and category array are live and init is paused
/// before any streaming worker can use them.
unsafe fn scale_categories(t: &Title, asked: u64) -> Option<[[u64; 2]; CATEGORIES]> {
    // SAFETY: the caller provides the native total pool counter.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    if asked == 0 || own == 0 || asked >= own {
        return None;
    }
    let mut categories = [[0u64; 2]; CATEGORIES];
    for (i, c) in categories.iter_mut().enumerate() {
        let at = (t.categories + i * 8) as *mut u64;
        // SAFETY: the title's ten budgets, eight bytes each, in its mapped
        // image; its init thread is in the pager's init and nothing reads
        // them before a hand-out.
        unsafe {
            c[0] = at.read_volatile();
            c[1] = ((u128::from(c[0]) * u128::from(asked) / u128::from(own)) as u64) & !0xFFFF;
            at.write_volatile(c[1]);
        }
    }
    Some(categories)
}

// ---------------------------------------------------------------------------
// The 12 GiB stream-pool unlock (`LARP_STREAM_POOL_12G`, after
// larp-more-better v0.6.3, GPL-3.0-or-later).
//
// The title sizes its pool for Series X (6.09 GiB) and on a card with room
// for more re-streams the same mips on every return drive of a long night
// session. On an adapter with at least [`STREAM_POOL_MIN_VRAM`] of dedicated
// memory the pool's budget rises to `min(12 GiB, 60% of the card, 75% of
// the arena)` and its categories by the same ratio.
//
// The title's mip job (`0x20CF700(free_bytes)`) stores
// `(free_bytes >> 16) as i32` free 64 KiB pages into a signed 16-bit field
// downstream; past 0x7FFF pages (2 GiB free) that wraps negative and the
// job stops streaming. So the unlock is interlocked: it only applies when
// the front end has installed the detour that clamps that argument
// ([`set_mip_clamp_installed`], [`clamp_mip_job_free_bytes`]). Without it
// the title's budget stays exactly as the title set it.

/// Largest free page count `0x20CF700` may store (`i16::MAX`).
pub const MIP_JOB_FREE_PAGES_MAX: i32 = 0x7FFF;
/// Default unlocked pool budget.
const STREAM_POOL_12G_DEFAULT: u64 = 12 << 30;
/// An explicit `--stream-budget` above the title's pool may ask up to this.
const STREAM_POOL_UNLOCK_MAX: u64 = 16 << 30;
/// Least dedicated memory for the unlock (nominal 16 GB cards report ~15.6 GiB).
const STREAM_POOL_MIN_VRAM: u64 = 14 << 30;
/// Mid-tier stream-pool ceiling when `LARP_STREAM_POOL_16G_CAP` is enabled.
const STREAM_POOL_16G_CAP: u64 = 8 << 30;
/// Large-card VRAM threshold (19.5 GiB, matching LMB `heaps::LARGE_CARD_VRAM`).
const LARGE_CARD_VRAM: u64 = 19_968 << 20;

static MIP_CLAMP_INSTALLED: AtomicBool = AtomicBool::new(false);
static STREAM_POOL_UNLOCK_APPLIED: AtomicBool = AtomicBool::new(false);

fn parse_stream_pool_12g(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_none_or(|v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `LARP_STREAM_POOL_12G` (default on; `0`/`off` turns it off): whether the
/// pool may rise past the title's on a card with room. Read once.
pub fn stream_pool_12g_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_stream_pool_12g(std::env::var("LARP_STREAM_POOL_12G").ok().as_deref()))
}

/// The front end says whether its `0x20CF700` free-page clamp detour is
/// installed (and its entry bytes matched). Call before the title runs; the
/// unlock reads it once, in the pager's init.
pub fn set_mip_clamp_installed(installed: bool) {
    MIP_CLAMP_INSTALLED.store(installed, Ordering::Release);
}

/// Whether the `0x20CF700` clamp detour is installed.
pub fn mip_clamp_installed() -> bool {
    MIP_CLAMP_INSTALLED.load(Ordering::Acquire)
}

/// Whether the pool's budget was actually raised past the title's: the
/// detour clamps only then, and passes the title's argument through as given
/// otherwise.
#[inline]
pub fn stream_pool_unlock_applied() -> bool {
    STREAM_POOL_UNLOCK_APPLIED.load(Ordering::Acquire)
}

/// `free_bytes` for `0x20CF700` such that its `free_bytes >> 16` is at most
/// [`MIP_JOB_FREE_PAGES_MAX`]; zero and negative values pass through.
#[inline]
pub fn clamp_mip_job_free_bytes(free_bytes: i64) -> u64 {
    if free_bytes <= 0 {
        free_bytes as u64
    } else {
        ((free_bytes as u64 >> 16).min(MIP_JOB_FREE_PAGES_MAX as u64)) << 16
    }
}

fn stream_pool_16g_cap_enabled() -> bool {
    static CAP: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(&CAP, "LARP_STREAM_POOL_16G_CAP", "cap the mid-tier stream pool at 8 GiB")
}

/// The unlocked pool budget for the title's `own`, an explicit `asked`
/// (0: none), the arena's `reserved` bytes and the card's `physical`
/// dedicated memory; `None` when nothing rises. `clamp` is whether the
/// `0x20CF700` detour is installed: without it nothing ever rises.
fn resolve_unlocked_stream_budget(
    asked: u64, own: u64, reserved: u64, physical: u64, clamp: bool, cap_16g: bool,
) -> Option<u64> {
    if !clamp || own == 0 || physical < STREAM_POOL_MIN_VRAM {
        return None;
    }
    let mut target = if asked > own {
        asked.min(STREAM_POOL_UNLOCK_MAX).min(physical * 3 / 4)
    } else if asked != 0 {
        return None;
    } else {
        STREAM_POOL_12G_DEFAULT.min(physical * 3 / 5)
    };
    if cap_16g && physical < LARGE_CARD_VRAM {
        target = target.min(STREAM_POOL_16G_CAP);
    }
    if reserved > 0 {
        target = target.min(reserved * 3 / 4);
    }
    target &= !0xFFFF;
    (target > own).then_some(target)
}

/// The title's pool budget before an unlock (the elastic budget's floor under
/// card pressure); 0 when none applied.
static UNLOCK_FROM: AtomicU64 = AtomicU64::new(0);

/// Writes `target` over the pool budget `own` at `budget`, scales the category
/// budgets at `categories` (0: none) with it, and has the `0x20CF700` detour
/// clamp from here on. Each category budget before and after.
///
/// # Safety
/// `budget` is a live `u64` and `categories` zero or [`CATEGORIES`] of them,
/// which nothing else uses meanwhile.
pub unsafe fn raise_stream_pool(budget: usize, categories: usize, own: u64, target: u64) -> [[u64; 2]; CATEGORIES] {
    let mut scaled = [[0u64; 2]; CATEGORIES];
    if categories != 0 {
        for (i, c) in scaled.iter_mut().enumerate() {
            let at = (categories + i * 8) as *mut u64;
            // SAFETY: the caller's category budgets.
            unsafe {
                c[0] = at.read_volatile();
                c[1] = ((u128::from(c[0]) * u128::from(target) / u128::from(own)) as u64) & !0xFFFF;
                at.write_volatile(c[1]);
            }
        }
    }
    // SAFETY: the caller's pool budget.
    unsafe { (budget as *mut u64).write_volatile(target) };
    UNLOCK_FROM.store(own, Relaxed);
    STREAM_POOL_UNLOCK_APPLIED.store(true, Ordering::Release);
    scaled
}

/// Raises the pool's budget and its categories by [`resolve_unlocked_stream_budget`]
/// (in the pager's init, before any hand-out). True if it did.
fn unlock_stream_pool(reserved: u64) -> bool {
    if !stream_pool_12g_enabled() {
        return false;
    }
    let asked = ASKED.load(Relaxed) & !0xFFFF;
    let physical = crate::host::host().map_or(0, |h| h.adapter_memory());
    if physical < STREAM_POOL_MIN_VRAM {
        return false;
    }
    let t = title();
    // SAFETY: init is paused in the pager's open; the title's pool budget is live.
    let own = unsafe { (t.budget as *const u64).read_volatile() };
    let clamp = mip_clamp_installed();
    if !clamp && (asked == 0 || asked > own) {
        tracing::info!(
            title_mb = own >> 20,
            "streamed memory: LARP_STREAM_POOL_12G keeps the title's pool budget: the 0x20CF700 0x7FFF free-page \
             clamp is not installed"
        );
        return false;
    }
    let Some(target) = resolve_unlocked_stream_budget(asked, own, reserved, physical, clamp, stream_pool_16g_cap_enabled()) else {
        return false;
    };
    // SAFETY: the title's pool budget and category budgets in its mapped image, during the pager's init.
    let categories = unsafe { raise_stream_pool(t.budget, t.categories, own, target) };
    let mb = |i: usize| categories.iter().map(|c| format!("{:.1}", c[i] as f64 / 1048576.0)).collect::<Vec<_>>().join(", ");
    tracing::info!(
        "streamed memory: pool budget unlocked from {} MB to {} MB (LARP_STREAM_POOL_12G, card {} MB, arena {} MB, \
         0x20CF700 0x7FFF clamp active), category budgets from [{}] MB to [{}] MB",
        own >> 20,
        target >> 20,
        physical >> 20,
        reserved >> 20,
        mb(0),
        mb(1)
    );
    true
}

/// Whole 64 KiB pages for a non-empty arena reservation that fits `u32` page indices.
fn arena_pages(len: usize) -> Option<u32> {
    let pages = u32::try_from(len / PAGE).ok()?;
    (pages > 0).then_some(pages)
}

fn close_current_arena_locked(_lifecycle: &std::sync::MutexGuard<'_, ()>) {
    let prev = {
        let mut g = state();
        ARENA.publish(0, 0);
        g.take()
    };
    // A batch still off-lock owns its pages until it ends: the old state may
    // hold the prefix of a block whose tail is being given back there. With
    // the state detached no other batch can start.
    wait_pending_decommits();
    drop(prev);
}

fn clear_arena() {
    let lifecycle = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    close_current_arena_locked(&lifecycle);
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let Some(pages) = base.checked_add(len).and_then(|_| arena_pages(len)) else {
        tracing::error!(
            base = format_args!("{base:#x}"),
            len = format_args!("{len:#x}"),
            "streamed memory: the pager arena is empty, exceeds the address space, or exceeds the page limit; it stays closed"
        );
        clear_arena();
        return;
    };
    let lifecycle = ARENA_LIFECYCLE.lock().unwrap_or_else(|e| e.into_inner());
    close_current_arena_locked(&lifecycle);
    {
        let mut g = state();
        *g = Some(State::new(base, pages));
        ARENA.publish(base, len);
    }
    drop(lifecycle);
    if !unlock_stream_pool(pages as u64 * PAGE as u64) {
        lower_categories();
    }
    elastic_arm(pages as u64 * PAGE as u64);
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{:#x}", pages as usize * PAGE),
        "streamed memory: the layer's allocator serves the pager's hand-outs from this arena (both of the pager's \
         windows)"
    );
    // A structure buffer made before the range was known may meet it (counted).
    crate::rt::window_opened(base as u64, len as u64);
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    clear_arena();
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked<'a>(&'a Title);

impl Locked<'static> {
    fn take() -> Self {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked<'_> {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    // Adapted from borxR's #1689. A bad counter must never turn a
    // release into a near-u64::MAX charge.
    fn release_used(&self, bytes: u64) {
        let used = self.used();
        if bytes > used {
            breach(format_args!("release of {bytes} bytes exceeds the {used} bytes charged"));
        }
        self.set_used(used.saturating_sub(bytes));
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    /// Checks additional committed bytes, not space reused in a small page.
    fn allows(&self, bytes: u64) -> bool {
        if self.used().checked_add(bytes).is_some_and(|used| used <= self.budget()) {
            return true;
        }
        self.starve();
        add(REFUSED_BUDGET, 1);
        refused_for_budget();
        false
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed and charged: its chunk's.
    committed: u32,
    /// Committed pages after those, kept from a longer chunk before it
    /// ([`keep_commit`]). Not charged to the title.
    tail: u32,
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
    /// Storage can still write these released slots. Only `used` is live.
    resting: u16,
}

impl Small {
    fn occupied(self) -> u16 {
        self.used | self.resting
    }
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32, reserved: impl Iterator<Item = u32>) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        // Cover each free interval between the sorted, already committed pages.
        for end in reserved.chain(std::iter::once(pages)) {
            while at < end {
                let order = at.trailing_zeros().min((end - at).ilog2()).min(MAX_ORDER as u32);
                free[order as usize].insert(at);
                at += 1 << order;
            }
            at = end.saturating_add(1);
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Shared pages with at least one resting slot, once per page.
    resting_small: Vec<u32>,
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle_for_take`]).
    resting: Vec<(u32, usize, u32)>,
    /// Pages inherited from earlier reservations. Drain through decommit
    /// before reuse, since a fresh reservation can have the same address.
    inherited: Vec<u32>,
    /// What is handed out, by the allocator's own count: blocks of chunks
    /// (their chunks' bytes rounded to 64 KiB), small pages (64 KiB each).
    counted: u64,
    arena_gen: u64,
    warm: WarmPool,
    /// Bytes of live blocks' kept tails, within the pool's cap.
    tail_bytes: u64,
    /// Sampled outside both locks at the start of each map operation
    /// ([`Caps`]): `warm_cap` its `keep`.
    warm_cap: u64,
    admit: u64,
    pending_decommits: Vec<PendingDecommit>,
    /// Tail start -> prefix returned while its trim was outside STATE.
    trimming: BTreeMap<u32, Option<(u32, usize, u32)>>,
}

#[derive(Default)]
struct Attempt {
    allow_reclaim: bool,
    used_warm: bool,
    checked_slots: [bool; 2],
}

#[derive(Debug)]
enum TakeError {
    Budget,
    NoRoom,
    /// Warm blocks are in the way of a block of this order.
    ReclaimAndRetry(usize),
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    mut written: impl FnMut(u32, usize) -> bool,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written(page, order) {
            i += 1;
        } else {
            resting.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The low-RAM sweep, once a second on the present thread: with nothing
/// streaming the pool empties too. Skips a busy pager. With [`cap_steps`] it
/// takes the same steps as the threads that stream and leaves the decommits to
/// the background thread. Without that thread it makes at most 16 here.
pub(crate) fn reclaim_kept() {
    if cap_steps() && bg_decommit_on() {
        // What was given back last is still on its way out.
        if BG_ITEMS.load(Ordering::Acquire) != 0 {
            return;
        }
        let caps = cached_caps();
        let pending = {
            let Ok(mut guard) = STATE.try_lock() else { return };
            let Some(st) = guard.as_mut() else { return };
            st.set_caps(caps);
            st.settle_inherited(16);
            st.enforce_cap(caps.keep);
            st.take_pending()
        };
        decommit_off_thread(pending, false);
        return;
    }
    let pending = {
        let Ok(mut guard) = STATE.try_lock() else { return };
        let Some(st) = guard.as_mut() else { return };
        st.settle_inherited(16);
        for _ in st.pending_decommits.len()..16 {
            if !st.warm.evict_oldest(&mut st.pending_decommits) {
                break;
            }
        }
        st.trim_tails(0, 16usize.saturating_sub(st.pending_decommits.len()));
        st.take_pending_up_to(16)
    };
    finish_decommits(pending);
}

impl Drop for State {
    fn drop(&mut self) {
        // The lifecycle lock excludes a reopen. The old state has already
        // been detached from STATE and needs no buddy returns.
        debug_assert_eq!(ACTIVE_DECOMMITS.load(Ordering::Acquire), 0, "a batch still owns pages of this arena");
        self.resting.extend(self.trimming.values().flatten().copied());
        self.resting.extend(self.inherited.drain(..).map(|page| (page, 0, 1)));
        for (page, order, committed) in self.resting.drain(..) {
            if Self::written_at(self.base, page, order) {
                retire_pages(self.base, page, committed);
            } else {
                // Just these pages, not the whole block: a tail whose trim
                // failed is retired on its own.
                self.pending_decommits.push(PendingDecommit { page, order: None, committed });
            }
        }
        // These pages still have owners, whose memory stays as it is. Only
        // keep a destination out of an arena opened over it.
        for page in self.resting_small.drain(..) {
            if Self::written_at(self.base, page, 0) {
                retire_pages(self.base, page, 1);
            }
        }
        self.warm.evict_over(0, &mut self.pending_decommits);
        self.trim_tails(0, usize::MAX);
        decommit_items(self.base, &mut self.pending_decommits);
        for item in self.pending_decommits.drain(..).filter(|item| item.committed != 0) {
            retire_pages(self.base, item.page, item.committed);
        }
    }
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        // Reservations are PAGE-aligned. Split at page granularity so even
        // a shifted or smaller window inherits exactly its overlapping pages.
        let mut retired = RETIRED_PAGES.lock().unwrap_or_else(|e| e.into_inner());
        let inherited: Vec<_> = retired.range(base..base + pages as usize * PAGE)
            .map(|&at| ((at - base) / PAGE) as u32)
            .collect();
        for &page in &inherited {
            retired.remove(&(base + page as usize * PAGE));
        }
        drop(retired);
        State {
            base,
            pages,
            buddy: Buddy::new(pages, inherited.iter().copied()),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            resting_small: Vec::new(),
            resting: Vec::new(),
            inherited,
            counted: 0,
            arena_gen: ARENA_GEN.fetch_add(1, Ordering::AcqRel),
            warm: WarmPool::default(),
            tail_bytes: 0,
            warm_cap: WARM_CAP_NORMAL,
            admit: WARM_CAP_NORMAL,
            pending_decommits: Vec::new(),
            trimming: BTreeMap::new(),
        }
    }

    fn take_pending(&mut self) -> Option<PendingBatch> {
        self.take_pending_up_to(usize::MAX)
    }

    fn take_pending_up_to(&mut self, limit: usize) -> Option<PendingBatch> {
        if self.pending_decommits.is_empty() {
            return None;
        }
        let items = if self.pending_decommits.len() <= limit {
            std::mem::take(&mut self.pending_decommits)
        } else {
            self.pending_decommits.drain(..limit).collect()
        };
        for item in &items {
            if item.order.is_none() {
                self.trimming.insert(item.page, None);
            }
        }
        Some(PendingBatch {
            base: self.base,
            arena_gen: self.arena_gen,
            items,
            _guard: DecommitGuard::acquire(),
        })
    }

    /// Absorb an unstarted trim on rollback or a failed trim on release.
    fn absorb_pending_tail(&mut self, page: u32, order: usize, committed: u32) -> u32 {
        if committed == 1 << order {
            return committed;
        }
        let Some(tail_start) = page.checked_add(committed) else {
            return committed;
        };
        let block_end = page.saturating_add(1u32 << order);
        let Some(idx) = self.pending_decommits.iter().position(|item| {
            item.order.is_none()
                && item.page == tail_start
                && item.page.checked_add(item.committed).is_some_and(|end| end <= block_end)
        }) else {
            return committed;
        };
        let tail = self.pending_decommits.swap_remove(idx);
        committed.saturating_add(tail.committed)
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = u32::try_from(off / PAGE).ok()?;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Each ask walks the storage requests under the scheduler's
    /// lock, with this allocator's held: counted, with its time.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        Self::written_range(base + page as usize * PAGE, PAGE << order)
    }

    fn written_range(at: usize, len: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let started = std::time::Instant::now();
        let written = f(at, len);
        add(IN_FLIGHT_ASKS, 1);
        add(IN_FLIGHT_NS, started.elapsed().as_nanos() as u64);
        written
    }

    /// Never cache, decommit or recycle a destination while storage writes it.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        // A failed trim can be retried while the map's owner is freeing it.
        // Never let a growing reuse race VirtualFree on that same tail.
        if committed < 1 << order && let Some(prefix) = self.trimming.get_mut(&(page + committed)) {
            *prefix = Some((page, order, committed));
            return;
        }
        let committed = self.absorb_pending_tail(page, order, committed);
        if self.written(page, order) {
            self.resting.push((page, order, committed));
            add(RESTED, 1);
        } else if u64::from(committed) * PAGE as u64 > self.warm_cap || self.crowds(committed) {
            self.pending_decommits.push(PendingDecommit { page, order: Some(order), committed });
        } else {
            self.warm.push(page, order, committed);
        }
    }

    /// What is kept, as the cap counts it: tails have a share of it, so many
    /// of them are as good as a pool of that share. At most the cap after
    /// [`State::enforce_cap`].
    fn held(&self) -> u64 {
        (self.warm.bytes + self.tail_bytes).max(self.tail_bytes.saturating_mul(TAIL_SHARE))
    }

    /// Takes a sample's limits. Whether the cap came down under what is kept.
    fn set_caps(&mut self, caps: Caps) -> bool {
        (self.warm_cap, self.admit) = (caps.keep, caps.admit);
        self.held() > caps.keep
    }

    /// Whether a block kept while the cap falls would take the place of what
    /// the steps give back.
    fn crowds(&self, committed: u32) -> bool {
        self.admit < self.warm_cap
            && self.warm.bytes + self.tail_bytes + u64::from(committed) * PAGE as u64 > self.admit
    }

    fn settle_inherited(&mut self, limit: usize) {
        self.inherited.retain(|&page| {
            if self.pending_decommits.len() >= limit || Self::written_at(self.base, page, 0) {
                return true;
            }
            self.pending_decommits.push(PendingDecommit { page, order: Some(0), committed: 1 });
            false
        });
    }

    fn settle_for_take(&mut self) {
        self.settle_inherited(usize::MAX);
        let base = self.base;
        let mut resting = std::mem::take(&mut self.resting);
        settle_resting(
            &mut resting,
            |page, order| Self::written_at(base, page, order),
            |page, order, committed| {
                if self.crowds(committed) {
                    self.pending_decommits.push(PendingDecommit { page, order: Some(order), committed });
                } else {
                    self.warm.push(page, order, committed);
                }
            },
        );
        self.resting = resting;
    }

    /// Brings what is kept for reuse under `cap`: live blocks' tails past
    /// their share go, then the oldest warm blocks.
    fn enforce_cap(&mut self, cap: u64) {
        self.trim_tails(cap / TAIL_SHARE, usize::MAX);
        self.warm.evict_over(cap.saturating_sub(self.tail_bytes), &mut self.pending_decommits);
    }

    /// Stages decommits of live blocks' tails, at most `calls` of them, until
    /// no more than `cap` bytes are kept. Nothing writes a tail: a block is
    /// only reused once no storage read writes any of it.
    fn trim_tails(&mut self, cap: u64, calls: usize) {
        if self.tail_bytes <= cap {
            return;
        }
        for (&page, b) in self.blocks.iter_mut().filter(|(_, b)| b.tail != 0).take(calls) {
            if self.tail_bytes <= cap {
                break;
            }
            let committed = std::mem::take(&mut b.tail);
            self.tail_bytes -= u64::from(committed) * PAGE as u64;
            self.pending_decommits.push(PendingDecommit { page: page + b.committed, order: None, committed });
        }
    }

    /// Makes room for a block of 2^`order` pages: evicts the warm blocks of
    /// the one aligned window that holds only warm and free pages, and of
    /// several the one with the least committed. False if there is none.
    fn reclaim_window(&mut self, order: usize) -> bool {
        let size = 1u32 << order;
        let window = |page: u32| page & !(size - 1);
        // Warm and committed pages by window.
        let mut windows = BTreeMap::<u32, (u32, u32)>::new();
        for (k, blocks) in self.warm.by_order.iter().enumerate() {
            for b in blocks {
                let w = windows.entry(window(b.page)).or_default();
                w.0 += (1u32 << k).min(size);
                w.1 += b.committed;
            }
        }
        let Some((&at, _)) = windows.iter()
            .filter(|&(&at, &(warm, _))| {
                let free: usize = self.buddy.free[..order].iter().enumerate()
                    .map(|(k, free)| free.range(at..at + size).count() << k)
                    .sum();
                warm as usize + free == size as usize
            })
            .min_by_key(|&(_, &(_, committed))| committed)
        else {
            return false;
        };
        for (k, blocks) in self.warm.by_order.iter_mut().enumerate() {
            blocks.retain(|b| {
                if window(b.page) != at {
                    return true;
                }
                self.warm.bytes -= u64::from(b.committed) * PAGE as u64;
                self.pending_decommits.push(PendingDecommit { page: b.page, order: Some(k), committed: b.committed });
                add(WARM_EVICTED, 1);
                false
            });
        }
        true
    }

    /// The first page of a block of 2^`order` with `needed` pages committed,
    /// and the committed pages it keeps after those.
    fn take_pages(&mut self, order: usize, needed: u32, attempt: &mut Attempt) -> Result<(u32, u32), TakeError> {
        // A matching block can be reused immediately even on a cap step-down.
        self.settle_for_take();
        let hit = if keep_commit() {
            self.warm.pop_fitting(order, needed)
        } else {
            self.warm.pop_for(order, needed)
        };
        self.enforce_cap(self.warm_cap);
        if let Some(WarmBlock { page, committed, .. }) = hit {
            add(WARM_HITS, 1);
            attempt.used_warm = true;
            if committed < needed {
                if !self.commit(page + committed, needed - committed) {
                    self.pending_decommits.push(PendingDecommit { page, order: Some(order), committed });
                    return Err(TakeError::NoRoom);
                }
            } else if committed > needed {
                let tail = committed - needed;
                let bytes = self.tail_bytes + u64::from(tail) * PAGE as u64;
                if keep_commit() && bytes <= self.warm_cap / TAIL_SHARE && self.warm.bytes + bytes <= self.warm_cap {
                    return Ok((page, tail));
                }
                // Only the tail is decommitted. The buddy still belongs to
                // the live prefix, unless rollback absorbs the trim first.
                self.pending_decommits.push(PendingDecommit {
                    page: page + needed,
                    order: None,
                    committed: tail,
                });
            }
            return Ok((page, 0));
        }
        add(WARM_MISSES, 1);
        let Some(page) = self.buddy.take(order) else {
            // An earlier warm hit can itself prevent buddy coalescing.
            if attempt.allow_reclaim && (1u32 << order) <= self.pages
                && (attempt.used_warm || self.warm.bytes != 0
                    || self.pending_decommits.iter().any(|p| p.order.is_some())
                    || BG_ITEMS.load(Ordering::Acquire) != 0)
            {
                return Err(TakeError::ReclaimAndRetry(order));
            }
            return Err(TakeError::NoRoom);
        };
        if !self.commit(page, needed) {
            self.buddy.give(page, order);
            return Err(TakeError::NoRoom);
        }
        Ok((page, 0))
    }

    /// Only called for uncommitted pages, including the tail of a growing block.
    fn commit(&self, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let _zone = larp_tracy::zone_fine!("streamed: arena pages committed");
        let started = std::time::Instant::now();
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if done.is_null() {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        add(COMMITS, 1);
        COMMITTED.fetch_add(len as u64, Relaxed);
        true
    }

    /// Decommits `pages` pages from `page`, of which `committed` were.
    fn decommit_at(base: usize, page: u32, pages: u32, committed: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        #[cfg(test)]
        if tests::FAIL_DECOMMIT.swap(false, Relaxed) {
            return false;
        }
        let _zone = larp_tracy::zone_fine!("streamed: arena pages decommitted");
        let started = std::time::Instant::now();
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle_for_take`).
        let done = unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) } != 0;
        add(SYSTEM_NS, started.elapsed().as_nanos() as u64);
        if !done {
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                error = std::io::Error::last_os_error().to_string(),
                "streamed memory: the host refused to decommit pages of the arena; they stay committed"
            );
            return false;
        }
        add(DECOMMITS, 1);
        COMMITTED.fetch_sub(u64::from(committed) * PAGE as u64, Relaxed);
        true
    }

    /// The buddy reserves a power of two, but only whole pages covering
    /// the chunk are committed and charged.
    fn block(&mut self, bytes: u64, kind: Kind, attempt: &mut Attempt) -> Result<usize, TakeError> {
        let order = order_for(bytes);
        if order > MAX_ORDER {
            return Err(TakeError::NoRoom);
        }
        let committed = bytes.div_ceil(PAGE as u64) as u32;
        let (page, tail) = self.take_pages(order, committed, attempt)?;
        self.blocks.insert(page, Block { order: order as u8, kind, committed, tail });
        self.tail_bytes += u64::from(tail) * PAGE as u64;
        self.counted += u64::from(committed) * PAGE as u64;
        Ok(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: its bytes counted, or None (said) if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind, what: &str) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let Some((page, b)) = page.and_then(|p| Some((p, *self.blocks.get(&p)?))) else {
            breach(format_args!("{what}: {address:#x}+{bytes:#x} is no block handed out; nothing is given back"));
            return None;
        };
        // Compare page counts before removal. Rounding a malformed byte
        // count up to a byte boundary could wrap.
        let charged = u64::from(b.committed) * PAGE as u64;
        if b.kind != kind || bytes.div_ceil(PAGE as u64) != u64::from(b.committed) {
            breach(format_args!(
                "{what}: {address:#x}+{bytes:#x} does not match the block handed out there ({:?}, {:#x} bytes); \
                 nothing is given back",
                b.kind,
                charged
            ));
            return None;
        }
        self.blocks.remove(&page);
        self.tail_bytes -= u64::from(b.tail) * PAGE as u64;
        self.give(page, b.order as usize, b.committed + b.tail);
        self.counted = self.counted.saturating_sub(charged);
        // The buffers whose memory lies in it have their pieces released, and the
        // ray-tracing structures named in it end.
        crate::pieces::released(address, PAGE << b.order);
        crate::rt::released(address, PAGE << b.order);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let occupied = s.occupied();
        let run = if occupied == u16::MAX { 0 } else { longest_free(occupied).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// The slots of `mask` a storage read still writes. The answer comes from
    /// the reads themselves, so overlapping, failed and cancelled ones need no
    /// count here. Only split an overlapping range, so unrelated slots stay
    /// reusable.
    fn written_slots(&self, page: u32, mask: u16) -> u16 {
        debug_assert_ne!(mask, 0);
        let base = self.address(page);
        let first = mask.trailing_zeros() as usize;
        let end = 16 - mask.leading_zeros() as usize;
        if !Self::written_range(base + first * SLOT, (end - first) * SLOT) {
            return 0;
        }
        if end == first + 1 {
            return mask;
        }
        let mut written = 0;
        for i in first..end {
            let bit = 1 << i;
            if mask & bit != 0 && Self::written_range(base + i * SLOT, SLOT) {
                written |= bit;
            }
        }
        written
    }

    /// Frees the class's resting slots that no read writes any more.
    fn settle_slots(&mut self, gpu: bool) {
        let mut pages = std::mem::take(&mut self.resting_small);
        pages.retain(|&page| {
            let mut s = self.small[&page];
            if s.gpu == gpu {
                let still = self.written_slots(page, s.resting);
                if still != s.resting {
                    s.resting = still;
                    self.set_small(page, s);
                }
            }
            s.resting != 0
        });
        self.resting_small = pages;
    }

    /// The lowest small page of the class with `n` free slots in a row.
    fn page_with_run(&self, n: u32, gpu: bool) -> Option<u32> {
        (n as usize..=16).filter_map(|run| self.runs[usize::from(gpu)][run].first().copied()).min()
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// if that fits within the budget.
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool, attempt: &mut Attempt) -> Result<usize, TakeError> {
        if n <= 15 {
            let class = usize::from(gpu);
            let mut found = self.page_with_run(n, gpu);
            // Each ask takes the storage scheduler's lock under both of ours.
            // Ask only when the class would need another page, once per map.
            // A page with resting slots has an owner, so whole-page takes
            // never need this.
            if found.is_none() && !self.resting_small.is_empty() && !attempt.checked_slots[class] {
                attempt.checked_slots[class] = true;
                self.settle_slots(gpu);
                found = self.page_with_run(n, gpu);
            }
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.occupied(), n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Ok(self.address(page) + slot as usize * SLOT);
            }
        }
        if !t.allows(PAGE as u64) {
            return Err(TakeError::Budget);
        }
        let (page, _) = self.take_pages(0, 1, attempt)?;
        t.set_used(t.used() + PAGE as u64);
        self.counted += PAGE as u64;
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16, resting: 0 });
        add(SMALL_PAGES, 1);
        Ok(self.address(page))
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count. Returns the
    /// resulting contiguous free slot run on the touched small-page class.
    /// A refused map's slots were never `published` to the title: they came
    /// from space no read writes, and none can have been aimed at them since.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32, what: &str, published: bool) -> FreedSlots {
        let Some(page) = self.page_of(address) else {
            breach(format_args!("{what}: {address:#x} is outside the arena; nothing is given back"));
            return FreedSlots::default();
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            breach(format_args!(
                "{what}: {n} slots from {address:#x} do not lie in one small page; nothing is given back"
            ));
            return FreedSlots::default();
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX, resting: 0 });
                    add(MADE_SMALL, 1);
                }
                _ => {
                    breach(format_args!(
                        "{what}: {n} slots from {address:#x}, a page that is no small page; nothing is given back"
                    ));
                    return FreedSlots::default();
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            breach(format_args!(
                "{what}: {n} slots from {address:#x}, of which some were not handed out (page {:#06x}); nothing is \
                 given back",
                s.used
            ));
            return FreedSlots::default();
        }
        s.used &= !mask;
        // The buffers whose memory lies in the slots have their pieces
        // released, and the ray-tracing structures named in them end.
        crate::pieces::released(address, (n as usize) << 12);
        crate::rt::released(address, (n as usize) << 12);
        if s.used != 0 {
            let written = if published { self.written_slots(page, mask) } else { 0 };
            if written != 0 {
                if s.resting == 0 {
                    self.resting_small.push(page);
                }
                s.resting |= written;
                add(RESTED_SLOTS, u64::from(written.count_ones()));
            }
            self.set_small(page, s);
            return FreedSlots::single(s.gpu, longest_free(s.occupied()).1);
        }
        // The entire page now goes through give's whole-block check.
        if s.resting != 0 {
            self.resting_small.retain(|&p| p != page);
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.release_used(PAGE as u64);
        self.counted = self.counted.saturating_sub(PAGE as u64);
        add(SMALL_EMPTIED, 1);
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        crate::texevents::unmapped(at, PAGE);
        FreedSlots::single(s.gpu, MAX_REUSABLE_SLOTS as u32)
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// Maximum contiguous slot run that can fit inside an already-charged small
/// page. A 16-slot request (`61441` bytes) always needs a fresh 64 KiB page
/// and therefore waits on [`BUDGET_FREE`] rather than slot releases.
const MAX_REUSABLE_SLOTS: usize = 15;
const REFUSAL_KINDS: usize = 1 + 2 * MAX_REUSABLE_SLOTS;

/// Largest contiguous free slot run left in a small page touched by
/// [`free_map`], split by CPU (`gpu = false`) and GPU (`gpu = true`) class.
#[derive(Clone, Copy, Default)]
struct FreedSlots {
    cpu_run: u32,
    gpu_run: u32,
}

impl FreedSlots {
    fn single(gpu: bool, run: u32) -> Self {
        if gpu {
            Self { cpu_run: 0, gpu_run: run }
        } else {
            Self { cpu_run: run, gpu_run: 0 }
        }
    }

    fn merge(&mut self, other: Self) {
        self.cpu_run = self.cpu_run.max(other.cpu_run);
        self.gpu_run = self.gpu_run.max(other.gpu_run);
    }
}

/// Generation and condvar family woken by [`free_map`] after releasing the
/// title's pager lock (`larpcity/larp#3746`).
struct FreeSignal<const N: usize> {
    generations: [AtomicU64; N],
    #[cfg(test)]
    waiters: [AtomicUsize; N],
    #[cfg(test)]
    wait: (Mutex<u64>, Condvar),
}

impl<const N: usize> FreeSignal<N> {
    const fn new() -> Self {
        Self {
            generations: [const { AtomicU64::new(0) }; N],
            #[cfg(test)]
            waiters: [const { AtomicUsize::new(0) }; N],
            #[cfg(test)]
            wait: (Mutex::new(0), Condvar::new()),
        }
    }

    fn epoch(&self, idx: usize) -> u64 {
        self.generations[idx].load(Ordering::Acquire)
    }

    fn notify_up_to(&self, count: usize) {
        let limit = count.min(N);
        if limit == 0 {
            return;
        }
        for g in &self.generations[..limit] {
            g.fetch_add(1, Ordering::SeqCst);
        }
        #[cfg(test)]
        if self.waiters[..limit].iter().any(|w| w.load(Ordering::SeqCst) != 0) {
            let mut guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
            *guard = self.epoch(limit - 1);
            self.wait.1.notify_all();
        }
    }

    #[cfg(test)]
    fn wait_timeout_with_hook(
        &self,
        idx: usize,
        epoch: u64,
        backoff: Duration,
        on_enter_wait: impl FnOnce(),
    ) {
        let guard = self.wait.0.lock().unwrap_or_else(|e| e.into_inner());
        let waiter = WaiterGuard::enter(&self.waiters[idx]);
        if self.generations[idx].load(Ordering::SeqCst) == epoch {
            on_enter_wait();
            let (guard, _) = self
                .wait
                .1
                .wait_timeout_while(guard, backoff, |_| self.generations[idx].load(Ordering::Acquire) == epoch)
                .unwrap_or_else(|e| e.into_inner());
            drop(waiter);
            drop(guard);
        } else {
            drop(waiter);
            drop(guard);
        }
    }
}

static BUDGET_FREE: FreeSignal<1> = FreeSignal::new();
static CPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();
static GPU_SLOT_FREE: FreeSignal<MAX_REUSABLE_SLOTS> = FreeSignal::new();

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RefusalKind {
    Budget,
    CpuSlots(u32),
    GpuSlots(u32),
}

impl RefusalKind {
    fn for_failed_chunk(size: u64, gpu: bool) -> Self {
        if size >= BIG {
            return Self::Budget;
        }
        let slots = slots_for(size);
        if slots > MAX_REUSABLE_SLOTS as u32 {
            return Self::Budget;
        }
        if gpu { Self::GpuSlots(slots) } else { Self::CpuSlots(slots) }
    }

    fn slot_index(n: u32) -> usize {
        (n as usize).saturating_sub(1).min(MAX_REUSABLE_SLOTS - 1)
    }

    fn spin_index(self) -> usize {
        match self {
            Self::Budget => 0,
            Self::CpuSlots(n) => 1 + Self::slot_index(n),
            Self::GpuSlots(n) => 1 + MAX_REUSABLE_SLOTS + Self::slot_index(n),
        }
    }

    fn epoch(self) -> u64 {
        match self {
            Self::Budget => BUDGET_FREE.epoch(0),
            Self::CpuSlots(n) => CPU_SLOT_FREE.epoch(Self::slot_index(n)),
            Self::GpuSlots(n) => GPU_SLOT_FREE.epoch(Self::slot_index(n)),
        }
    }

    #[cfg(test)]
    fn wait_timeout_with_hook(self, epoch: u64, backoff: Duration, on_enter_wait: impl FnOnce()) {
        match self {
            Self::Budget => BUDGET_FREE.wait_timeout_with_hook(0, epoch, backoff, on_enter_wait),
            Self::CpuSlots(n) => {
                CPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
            Self::GpuSlots(n) => {
                GPU_SLOT_FREE.wait_timeout_with_hook(Self::slot_index(n), epoch, backoff, on_enter_wait)
            }
        }
    }
}

const REFUSAL_SPIN_THRESHOLD: u32 = 16;
const REFUSAL_YIELD_THRESHOLD: u32 = 64;

#[derive(Debug, PartialEq, Eq)]
enum RefusalBackoff {
    Spin,
    Yield,
    Sleep(Duration),
}

/// Past [`REFUSAL_YIELD_THRESHOLD`] a sustained refusal parks the worker for
/// 1 ms by default, so a pool that stays full does not burn a core per
/// streaming worker for the whole stall (restored from VODKA `41441a0` A3,
/// GPL-3.0-or-later). `LARP_REFUSAL_PARK=0` opts out and keeps yielding: the
/// park rounds up to the OS timer tick on Windows (1-15.6 ms), which can cost
/// a streaming worker whole frames on long night drives.
fn refusal_backoff(streak: u32) -> RefusalBackoff {
    refusal_backoff_with(streak, refusal_park())
}

fn refusal_backoff_with(streak: u32, park: bool) -> RefusalBackoff {
    match streak {
        ..=REFUSAL_SPIN_THRESHOLD => RefusalBackoff::Spin,
        ..=REFUSAL_YIELD_THRESHOLD => RefusalBackoff::Yield,
        _ if park => RefusalBackoff::Sleep(Duration::from_millis(1)),
        _ => RefusalBackoff::Yield,
    }
}

/// `LARP_REFUSAL_PARK`: on unless explicitly `0`/`off`/`false`/`no`.
fn parse_refusal_park(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether to park 1 ms past the refusal streak instead of yielding
/// (`LARP_REFUSAL_PARK`, default on). Read once.
fn refusal_park() -> bool {
    static PARK: OnceLock<bool> = OnceLock::new();
    *PARK.get_or_init(|| {
        let park = parse_refusal_park(std::env::var("LARP_REFUSAL_PARK").ok().as_deref());
        if !park {
            tracing::info!("streamed memory: sustained refusals keep yielding (LARP_REFUSAL_PARK=0)");
        }
        park
    })
}

fn notify_freed(freed_budget: bool, freed_slots: FreedSlots) {
    if freed_budget {
        BUDGET_FREE.notify_up_to(1);
        CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
        GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS);
    } else {
        CPU_SLOT_FREE.notify_up_to(freed_slots.cpu_run as usize);
        GPU_SLOT_FREE.notify_up_to(freed_slots.gpu_run as usize);
    }
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::RefCell<[RefusalSpin; REFUSAL_KINDS]> = const {
        std::cell::RefCell::new([RefusalSpin { epoch: 0, streak: 0 }; REFUSAL_KINDS])
    };
    static REFUSAL_SPIN_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn reset_refusal_spin() {
    if REFUSAL_SPIN_ACTIVE.replace(false) {
        REFUSAL_SPIN.with(|cell| {
            for spin in cell.borrow_mut().iter_mut() {
                spin.streak = 0;
            }
        });
    }
}

#[cfg(test)]
struct WaiterGuard<'a>(&'a AtomicUsize);

#[cfg(test)]
impl<'a> WaiterGuard<'a> {
    fn enter(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::SeqCst);
        Self(waiters)
    }
}

#[cfg(test)]
impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Count consecutive refusals of this kind since the last success or free.
fn note_refusal(kind: RefusalKind, epoch: u64) -> u32 {
    let idx = kind.spin_index();
    let streak = REFUSAL_SPIN.with(|cell| {
        let mut spins = cell.borrow_mut();
        let spin = &mut spins[idx];
        if spin.streak == 0 || spin.epoch != epoch {
            spin.epoch = epoch;
            spin.streak = 1;
        } else {
            spin.streak = spin.streak.saturating_add(1);
        }
        spin.streak
    });
    REFUSAL_SPIN_ACTIVE.set(true);
    streak
}

// Keep the timed-wait boundary available for the signal and wakeup tests.
#[cfg(test)]
fn backoff_refusal_with_hook(kind: RefusalKind, backoff: Duration, on_enter_wait: impl FnOnce()) {
    if backoff.is_zero() {
        return;
    }
    let epoch = kind.epoch();
    if note_refusal(kind, epoch) > REFUSAL_SPIN_THRESHOLD {
        kind.wait_timeout_with_hook(epoch, backoff, on_enter_wait);
    }
}

#[cfg(test)]
fn backoff_refusal_with(kind: RefusalKind, backoff: Duration) {
    backoff_refusal_with_hook(kind, backoff, || {});
}

/// Keep the short burst and yield from RussianSanta12's larpcity/larp#6659.
/// Sleep only on sustained pressure, after releasing both locks.
fn backoff_refusal(kind: RefusalKind) {
    match refusal_backoff(note_refusal(kind, kind.epoch())) {
        RefusalBackoff::Spin => {}
        RefusalBackoff::Yield => std::thread::yield_now(),
        RefusalBackoff::Sleep(delay) => std::thread::sleep(delay),
    }
}

enum Handed {
    Done,
    ReclaimAndRetry(usize),
    Refused(RefusalKind),
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    for attempt in 0..=MAX_RECLAIM_RETRIES {
        let caps = cached_caps();
        let t = Locked::take();
        let mut g = state();
        let Some(st) = g.as_mut() else {
            breach(format_args!("a resource map's hand-out before the arena was opened; it is refused"));
            return false;
        };
        let step = st.set_caps(caps);
        // SAFETY: the caller's map, with the title's lock held.
        let result = unsafe { alloc_map_locked_inner(&t, st, map, attempt < MAX_RECLAIM_RETRIES) };
        let reclaim = matches!(result, Handed::ReclaimAndRetry(_));
        st.enforce_cap(caps.keep);
        if let Handed::ReclaimAndRetry(order) = result {
            // The blocks in the way first. If the map still does not fit, or
            // no window can be cleared, all of them.
            let cleared = attempt == 0 && keep_commit() && st.reclaim_window(order);
            if !cleared {
                st.warm.evict_over(0, &mut st.pending_decommits);
            }
        }
        let pending = st.take_pending();
        drop(g);
        drop(t);
        // A map that found no room retries once what was given back is
        // in the buddy again: here, and what the decommitter holds.
        decommit_off_thread(pending, reclaim || decommit_urgent(step));
        if reclaim {
            flush_bg_decommits();
        }
        match result {
            Handed::Done => {
                reset_refusal_spin();
                return true;
            }
            Handed::ReclaimAndRetry(_) => continue,
            Handed::Refused(kind) => {
                backoff_refusal(kind);
                return false;
            }
        }
    }
    unreachable!("the final attempt cannot request reclaim")
}

/// Allocates a resource map while the title's lock and allocator state are held.
///
/// # Safety
/// As [`alloc_map`].
#[cfg(test)]
unsafe fn alloc_map_locked(t: &Locked, st: &mut State, map: *mut u8) -> bool {
    // SAFETY: as [`alloc_map`].
    matches!(unsafe { alloc_map_locked_inner(t, st, map, false) }, Handed::Done)
}

/// Allocates a resource map while the title's lock and allocator state are held,
/// returning the refusal kind on failure so [`alloc_map`] can back off after
/// releasing all locks.
///
/// # Safety
/// As [`alloc_map`].
unsafe fn alloc_map_locked_inner(t: &Locked, st: &mut State, map: *mut u8, allow_reclaim: bool) -> Handed {
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    let mut blocks = 0u64;
    for i in 0..count {
        let s = size(i);
        if s >= BIG {
            let Some(total) = s
                .checked_add(0xFFFF)
                .and_then(|rounded| blocks.checked_add(rounded & !0xFFFF))
            else {
                t.starve();
                add(REFUSED_BUDGET, 1);
                refused_for_budget();
                return Handed::Refused(RefusalKind::Budget);
            };
            blocks = total;
        }
    }
    if !t.allows(blocks) {
        return Handed::Refused(RefusalKind::Budget);
    }
    t.set_used(t.used() + blocks);
    let mut attempt = Attempt { allow_reclaim, ..Attempt::default() };
    let mut done = 0;
    let mut failure = None;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots(t, slots_for(s), gpu, &mut attempt)
        } else {
            st.block(s, if gpu { Kind::Gpu } else { Kind::Cpu }, &mut attempt)
        };
        let at = match at {
            Ok(at) => at,
            Err(err) => {
                failure = Some(err);
                break;
            }
        };
        // SAFETY: the current chunk belongs to the caller's live map.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if let Some(error) = failure {
        let refusal_kind = RefusalKind::for_failed_chunk(size(done), done >= virtuals);
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                let _ = st.unslot(t, at, slots_for(s), "a refused map's hand-out back", false);
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, s, kind, "a refused map's hand-out back");
            }
        }
        // The reservation includes blocks after the failed chunk too.
        t.release_used(blocks);
        match error {
            TakeError::ReclaimAndRetry(order) => return Handed::ReclaimAndRetry(order),
            TakeError::NoRoom => {
                add(REFUSED_ROOM, 1);
                refused_any();
            }
            TakeError::Budget => {}
        }
        add(REFUSED_MAPS, 1);
        return Handed::Refused(refusal_kind);
    }
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        if s >= BIG {
            add(if gpu { BLOCKS_GPU } else { BLOCKS_CPU }, 1);
        } else {
            add(if gpu { SLOTS_GPU } else { SLOTS_CPU }, 1);
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    Handed::Done
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    size.div_ceil(SLOT as u64).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let caps = cached_caps();
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        breach(format_args!("a resource map's release before the arena was opened; nothing is given back"));
        return;
    };
    let step = st.set_caps(caps);
    let used_before = t.used();
    let mut freed_slots = FreedSlots::default();
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        freed_slots.merge(trim(st, &t, at, size, kept));
        virtuals -= 1;
    } else if kept != 0 {
        breach(format_args!("a map with a page count and no virtual chunk; the count is not read"));
    }
    if kept != 0 && physicals != 0 {
        breach(format_args!(
            "a map with a page count and {physicals} physical chunks: the title's release walks its chunks from the \
             first to one before the last, as here"
        ));
    }
    let mut unmapped = Unmapped::default();
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            freed_slots.merge(st.unslot(&t, at, slots_for(size), "a map's small chunk", true));
            add(if gpu { FREED_SLOTS_GPU } else { FREED_SLOTS_CPU }, 1);
            continue;
        }
        let kind = if gpu { Kind::Gpu } else { Kind::Cpu };
        let Some(block) = st.unblock(at, size, kind, "a map's chunk") else {
            continue;
        };
        let bytes = u64::from(block.committed) * PAGE as u64;
        t.release_used(bytes);
        add(if gpu { FREED_GPU } else { FREED_CPU }, 1);
        if gpu {
            unmap_block(at, bytes as usize, &mut unmapped);
        }
    }
    let freed_budget = t.used() < used_before;
    st.enforce_cap(caps.keep);
    let pending = st.take_pending();
    drop(g);
    drop(t);
    unmapped.finish();
    decommit_off_thread(pending, decommit_urgent(step));
    notify_freed(freed_budget, freed_slots);
}

/// What the GPU blocks a release unmapped still owe the layer once the
/// allocator's lock and the title's are let go: the placed textures taken
/// out of the table under them (`crate::resource::placed_unmapped_take`),
/// told and retired when dropped, and the ranges whose loose windows go
/// (`crate::shadow::unmapped`). Neither may run under those locks: the
/// retirement may release resources at once, and the windows' table is
/// locked by threads that read title memory.
#[derive(Default)]
struct Unmapped {
    placed: Vec<crate::resource::PlacedEvicted>,
    ranges: Vec<(u64, u64)>,
}

impl Unmapped {
    /// With no lock of the allocator's or the title's held.
    fn finish(self) {
        #[cfg(test)]
        tests::LAST_UNMAP_FINISH.set(Some((self.ranges.clone(), STATE.try_lock().is_ok())));
        drop(self.placed);
        for (at, len) in self.ranges {
            crate::shadow::unmapped(at, len);
        }
    }
}

/// The GPU block `[at, at + len)` went back (with the allocator's lock and the
/// title's held). The placed textures over it leave the table now: the
/// block goes to the warm pool, which hands the block freed last out
/// first, and a texture still in the table once its address is handed out
/// again is never let go (`crate::resource::placed_unmapped_take`).
fn unmap_block(at: usize, len: usize, after: &mut Unmapped) {
    #[cfg(test)]
    tests::LAST_BLOCK_UNMAP.set(Some((at, len)));
    crate::texevents::unmapped(at, len);
    let evicted = crate::resource::placed_unmapped_take(at as u64, len as u64);
    if !evicted.is_empty() {
        after.placed.push(evicted);
    }
    after.ranges.push((at as u64, len as u64));
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
/// Returns any resulting free slot run on the touched small-page class.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) -> FreedSlots {
    add(TRIMS, 1);

    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            breach(format_args!("a trim of {at:#x}+{size:#x}, which is no block; nothing is given back"));
            return FreedSlots::default();
        };
        if b.kind != Kind::Cpu || b.order != 0 || size > PAGE as u64 || kept > 16 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page.
            breach(format_args!(
                "a trim of {at:#x}+{size:#x} to {kept} slots, a block of {} pages: not a shape the title makes; the \
                 chunk is kept whole",
                1u32 << b.order
            ));
            return FreedSlots::default();
        }
        if kept & 0xF != 0 {
            return st.unslot(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF), "a trim", true);
        }
        return FreedSlots::default();
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    if size <= 15 * SLOT as u64 || kept > 16 {
        breach(format_args!(
            "a trim of the small chunk {at:#x}+{size:#x} to {kept} slots, which the title's release would mishandle; \
             its slots past those go back"
        ));
    }
    let n = slots_for(size);
    if u32::from(kept) < n {
        return st.unslot(t, at + (usize::from(kept) << 12), n - u32::from(kept), "a trim of a small chunk", true);
    }
    FreedSlots::default()
}

/// Something the allocator was asked that does not match what it holds:
/// said loudly (the first [`SAID`] of them), counted for the report.
fn breach(what: std::fmt::Arguments) {
    const SAID: u64 = 64;
    let n = BREACHES.fetch_add(1, Relaxed);
    if n < SAID {
        tracing::error!("streamed memory: {what} (an invariant of the allocator broken; {} so far)", n + 1);
    } else if n == SAID {
        tracing::error!("streamed memory: further broken invariants are counted in the report only");
    }
}

// Per-frame counts.
const BLOCKS_CPU: usize = 0;
const BLOCKS_GPU: usize = 1;
const SLOTS_CPU: usize = 2;
const SLOTS_GPU: usize = 3;
const FREED_CPU: usize = 5;
const FREED_GPU: usize = 6;
const FREED_SLOTS_CPU: usize = 7;
const FREED_SLOTS_GPU: usize = 8;
const SMALL_PAGES: usize = 10;
const SMALL_EMPTIED: usize = 11;
const MADE_SMALL: usize = 12;
const TRIMS: usize = 13;
const REFUSED_BUDGET: usize = 14;
const REFUSED_MAPS: usize = 15;
const REFUSED_ROOM: usize = 16;
const RESTED_SLOTS: usize = 20;
const RESTED: usize = 21;
const COMMITS: usize = 22;
const DECOMMITS: usize = 23;
/// Nanoseconds in the system's commits and decommits.
const SYSTEM_NS: usize = 24;
/// Asks whether a storage read writes a block ([`State::written`]), and
/// the nanoseconds in them.
const IN_FLIGHT_ASKS: usize = 25;
const IN_FLIGHT_NS: usize = 26;
const WARM_HITS: usize = 27;
const WARM_MISSES: usize = 28;
const WARM_EVICTED: usize = 29;
const COUNTS: usize = 30;

static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static BREACHES: AtomicU64 = AtomicU64::new(0);
/// Bytes of the arena committed now.
static COMMITTED: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    FRAME[i].fetch_add(n, Relaxed);
}
// ---------------------------------------------------------------------------
// The streaming pressure's figures and the elastic budget.
// (LarpCity PR #5691.)
//
// Refusals are counted twice: per reason above, and here as totals since
// the start that never reset, so a reader takes differences (`crate::cardmem`
// `pressure_tick`).

/// Count disjoint causes. A failure racing a sample belongs to this
/// frame or the next, never both, even if only one frame grows the pool.
static REFUSED_FOR_BUDGET: AtomicU64 = AtomicU64::new(0);
static REFUSED_FOR_SPACE: AtomicU64 = AtomicU64::new(0);

fn refused_any() {
    REFUSED_FOR_SPACE.fetch_add(1, Relaxed);
}

fn refused_for_budget() {
    REFUSED_FOR_BUDGET.fetch_add(1, Relaxed);
}

/// The title's pool use and budget, in bytes; read without its lock, for
/// the pressure.
fn title_use() -> (u64, u64) {
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image.
    unsafe { ((t.used as *const u64).read_volatile(), (t.budget as *const u64).read_volatile()) }
}

/// Cumulative budget and space refusals, pool use and budget in bytes. `None`
/// before the arena is open (the title's counters are not known yet).
pub(crate) fn pressure_sample() -> Option<(u64, u64, u64, u64)> {
    if ARENA.arena().1 == 0 {
        return None;
    }
    let (used, budget) = title_use();
    Some((REFUSED_FOR_BUDGET.load(Relaxed), REFUSED_FOR_SPACE.load(Relaxed), used, budget))
}

// ---------------------------------------------------------------------------
// The elastic budget.
//
// The pool budget the title runs with is its own; a new scene asks for more
// at once, while the old one's memory is still held. At the budget the
// title's pager refuses, and the title retries until its own fit has let the
// old scene go. So while the title is refused for the budget and the card
// has room under its target, the budget rises by [`ELASTIC_STEP`] a frame,
// up to the arena. After ELASTIC_SETTLE refusal-free frames it sheds one
// step per frame, keeping a cushion until ELASTIC_CALM. Over target it
// shrinks immediately without a cushion, never under what
// the pool holds then: a budget lowered under the pool's use had the title
// retry tens of thousands of times a frame and shed slowly
// (`crate::cardmem` module comment), one at its use refuses only what is
// new, as at any budget.
//
// The card's use counts the free space in the texture heaps
// (`crate::texheap`), which the pool's next textures are placed in before
// any heap is made. That room, less the allocator's one spare heap, counts
// as room under the target.

/// The title's own pool budget, and the most the elastic one rises to (the
/// arena's size where it is larger); 0: the arena is not open, nothing moves.
static ELASTIC_BASE: AtomicU64 = AtomicU64::new(0);
static ELASTIC_MOST: AtomicU64 = AtomicU64::new(0);
/// Frames since a budget refusal.
static ELASTIC_CALM_FRAMES: AtomicU64 = AtomicU64::new(0);
const ELASTIC_STEP: u64 = 32 << 20;
const ELASTIC_CALM: u64 = 300;
// Reclaim large bursts early, but leave four growth steps for the next
// road segment until the full quiet window has elapsed.
const ELASTIC_SETTLE: u64 = 90;

/// Arms the elastic budget when the arena of `arena` bytes opens: the
/// title's own pool budget is the floor, the arena's size the ceiling
/// where it is larger (else nothing moves).
fn elastic_arm(arena: u64) {
    // SAFETY: the title's pool budget, eight bytes in its image; read
    // without its lock, for the elastic budget's bounds.
    let own = unsafe { (title().budget as *const u64).read_volatile() };
    ELASTIC_BASE.store(own, Relaxed);
    ELASTIC_MOST.store(own.max(arena), Relaxed);
    // With the pool unlocked (`LARP_STREAM_POOL_12G`) calm frames decay to
    // the unlocked budget, while a card over its target (and after a spill,
    // over the recovery floor) steps back toward the title's own.
    let from = UNLOCK_FROM.load(Relaxed);
    ELASTIC_PRESSURE_BASE.store(if from != 0 { from.min(own) } else { own }, Relaxed);
}

/// The floor the elastic budget steps toward under card pressure: the title's
/// own pool budget, below [`ELASTIC_BASE`] only when the pool was unlocked.
static ELASTIC_PRESSURE_BASE: AtomicU64 = AtomicU64::new(0);

/// The elastic budget's floor this frame: `base` while the card is within
/// `target`, `pressure_base` past it.
fn elastic_floor(base: u64, pressure_base: u64, card: u64, target: u64) -> u64 {
    if card > target && pressure_base != 0 { pressure_base.min(base) } else { base }
}

/// The elastic budget's next value: `budget` now, `base` and `most` its
/// bounds, the pool's use `used`, refusals for the budget this frame,
/// `calm` frames without any, and the card's use against its target, of it
/// `room` free in the texture heaps for the pool's next textures.
/// If growth cannot use that room, being over target takes precedence
/// over continued refusals (VODKA v0.8.1 `7132b81`, #3521, GPL-3.0-or-later).
#[allow(clippy::too_many_arguments)]
fn elastic_next(
    budget: u64,
    base: u64,
    most: u64,
    used: u64,
    refused: u64,
    calm: u64,
    card: u64,
    room: u64,
    target: u64,
) -> u64 {
    // Hold at the ceiling while a step still fits. Falling through there
    // would shrink and then regrow on identical samples above target.
    if refused > 0 && card.saturating_sub(room) + ELASTIC_STEP <= target && budget <= most {
        return budget.saturating_add(ELASTIC_STEP).min(most);
    }
    if budget > base && ((refused == 0 && calm >= ELASTIC_SETTLE) || card > target) {
        // Never under the pool's use, rounded up to a step.
        let cushion = if card <= target && calm < ELASTIC_CALM { 4 * ELASTIC_STEP } else { 0 };
        let floor = base.max(used.next_multiple_of(ELASTIC_STEP).saturating_add(cushion));
        return budget.saturating_sub(ELASTIC_STEP).max(floor).min(budget);
    }
    budget
}

/// One frame's step of the elastic budget (comment above), with the card's
/// use, the free space in the texture heaps and the target: the new budget
/// if it moved, and whether only the PC's own shortage of memory kept it from
/// growing for this frame's refusals.
pub(crate) fn elastic_tick(card: u64, room: u64, target: u64, refused: u64) -> (Option<u64>, bool) {
    let base = ELASTIC_BASE.load(Relaxed);
    if base == 0 || ARENA.arena().1 == 0 {
        return (None, false);
    }
    let calm = if refused > 0 {
        ELASTIC_CALM_FRAMES.store(0, Relaxed);
        0
    } else {
        ELASTIC_CALM_FRAMES.fetch_add(1, Relaxed) + 1
    };
    // No growth while the PC itself is short of memory; shrinking goes on
    // (VODKA v0.9.1 cd44b4d4, GPL-3.0-or-later).
    let most = ELASTIC_MOST.load(Relaxed);
    let low_ram = crate::heaps::low_ram();
    let base = elastic_floor(base, ELASTIC_PRESSURE_BASE.load(Relaxed), card, target);
    let next_to = |most, used, budget| elastic_next(budget, base, most, used, refused, calm, card, room, target);
    let next = |used, budget| next_to(if low_ram { 0 } else { most }, used, budget);
    let (used, budget) = title_use();
    let held = low_ram && next_to(most, used, budget) > budget;
    if next(used, budget) == budget {
        return (None, held);
    }
    (apply_elastic_step(&Locked::take(), next), held)
}

// The unlocked sample only avoids taking the lock on steady frames.
// An allocation can have used the last step while this thread waited.
fn apply_elastic_step(l: &Locked<'_>, step: impl FnOnce(u64, u64) -> u64) -> Option<u64> {
    let budget = l.budget();
    let next = step(l.used(), budget);
    if next == budget {
        return None;
    }
    // SAFETY: the title's pool budget, eight bytes in its image, written
    // under its lock as its pager reads it.
    unsafe { (l.0.budget as *mut u64).write_volatile(next) };
    Some(next)
}

/// The allocator's frame line, in every build, beside the line of changes
/// of title memory's mapping (`crate::host`).
pub(crate) fn line(frames: f64) {
    let (base, size) = ARENA.arena();
    if size == 0 {
        return;
    }
    let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
    let (counted, resting, resting_small, warm, tails, cap) = state().as_ref().map_or((0, 0, 0, 0, 0, 0), |s| {
        let resting = s.resting.len() + s.inherited.len();
        (s.counted, resting, s.resting_small.len(), s.warm.bytes, s.tail_bytes, s.warm_cap)
    });
    let t = title();
    // SAFETY: the title's counters, eight bytes each in its image; read
    // without its lock, for the log.
    let (used, budget) =
        unsafe { ((t.used as *const u64).read_volatile(), (t.budget as *const u64).read_volatile()) };
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    let (textures, texture_bytes, texture_pages) = crate::texevents::placed_in(base as u64, size as u64);
    tracing::debug!(
        "streamed memory per frame (the layer's allocator): handed out {:.1} CPU blocks, {:.1} GPU blocks, {:.1} CPU \
         slot runs, {:.1} GPU slot runs ({:.1} new small pages); given back {:.1} CPU blocks, {:.1} GPU blocks, \
         {:.1} CPU slot runs, {:.1} GPU slot runs ({:.1} small pages emptied, {:.2} trims, {:.2} blocks made small \
         pages); refused {:.2} for the budget, {:.2} maps undone, {:.2} for room in the arena; blocks given back \
         under a read {:.2} (resting now {}), slots of shared pages {:.2} (pages with some now {}); \
         now in use {:.1} MB by its count, {:.1} MB by the title's \
         (g_mem_stream_pool_used, budget {:.1} MB), arena committed {:.1} MB ({:.1} commits and {:.1} decommits a \
         frame, {:.3} ms in them); warm pool {:.1} MB and kept tails {:.1} MB of at most {:.1} MB ({:.1} hits, {:.1} misses, \
         {:.1} evicted); \
         decommit batches since the start {} on the background thread, {} where given back; \
         {:.1} asks whether a storage read writes a range, {:.3} ms in them; \
         textures placed in it now {} of \
         {:.1} MB, {:.1} MB of that on pages that hold nothing else; loaded textures' pages given up to the system \
         since the start {:.1} MB; broken invariants since the start {}",
        c[BLOCKS_CPU],
        c[BLOCKS_GPU],
        c[SLOTS_CPU],
        c[SLOTS_GPU],
        c[SMALL_PAGES],
        c[FREED_CPU],
        c[FREED_GPU],
        c[FREED_SLOTS_CPU],
        c[FREED_SLOTS_GPU],
        c[SMALL_EMPTIED],
        c[TRIMS],
        c[MADE_SMALL],
        c[REFUSED_BUDGET],
        c[REFUSED_MAPS],
        c[REFUSED_ROOM],
        c[RESTED],
        resting,
        c[RESTED_SLOTS],
        resting_small,
        mb(counted),
        mb(used),
        mb(budget),
        mb(COMMITTED.load(Relaxed)),
        c[COMMITS],
        c[DECOMMITS],
        c[SYSTEM_NS] / 1e6,
        mb(warm),
        mb(tails),
        mb(cap),
        c[WARM_HITS],
        c[WARM_MISSES],
        c[WARM_EVICTED],
        BG_DONE.load(Relaxed),
        BG_INLINE.load(Relaxed),
        c[IN_FLIGHT_ASKS],
        c[IN_FLIGHT_NS] / 1e6,
        textures,
        mb(texture_bytes),
        mb(texture_pages),
        mb(crate::mips::given_up_bytes()),
        BREACHES.load(Relaxed),
    );
}

#[cfg(test)]
mod tests;
