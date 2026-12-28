//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`). The shim keeps separate pools by size and use,
//! and takes a piece back when the host destroys the texture placed in it
//! (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The next heap of a pool is made on the heaps' thread
//! (`crate::heaps::ahead`) once none of the pool has half its space free
//! ([`grow_ahead`], `LARP_TEXHEAP_AHEAD`). The system takes 2 to 40 ms to
//! make one, and a drain that needs a texture placed meanwhile waited for
//! it, with the frame. Until something is placed in it such a heap is left out
//! of the card's use and of these heaps' bytes ([`ready`]): what is decided by
//! them stays as it was. It goes back before the card reaches its target.
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, flags: u32, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_empty_bytes(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_keep_empty(heaps: *mut c_void, max_bytes: u64, idle_ms: u64, ahead: i32) -> u64;
    fn larp_d3d12ma_ahead(heaps: *mut c_void, pool: u32, make: i32) -> u64;
    fn larp_d3d12ma_ahead_bytes(heaps: *mut c_void) -> u64;
    // LarpCity PR #5691: heap compaction.
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
    ) -> HRESULT;
    #[cfg(test)]
    fn larp_d3d12ma_info_key_equal(a: *const D3D12_RESOURCE_DESC, b: *const D3D12_RESOURCE_DESC) -> i32;
}

/// `larp_d3d12ma_create`'s flags (`d3d12ma/shim.cpp`).
const INFO_CACHE: u32 = 1;
const NARROW_SEARCH: u32 = 2;
const HEAPS_AHEAD: u32 = 4;

/// Whether the device's answers for a description are kept, and a
/// texture's bytes taken from its placing.
fn info_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXTURE_ALLOC_INFO_CACHE", "placed textures' allocation info cached per thread")
}

/// Whether the allocator's search of a heap looks only where a texture could fit.
fn narrow_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXHEAP_FAST_SEARCH", "placed textures' heap search narrowed")
}

/// Whether the pools' next heaps are made before a texture needs them, and
/// every heap with its pool's lock let go.
fn heaps_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXHEAP_AHEAD", "placed textures' heaps made ahead, outside the pools' locks")
}

fn allocator_flags() -> u32 {
    u32::from(info_cache()) * INFO_CACHE
        | u32::from(narrow_search()) * NARROW_SEARCH
        | u32::from(heaps_ahead()) * HEAPS_AHEAD
}

// Larger blocks amortize driver heap creation. Keep the existing size
// classes and bound retained bytes across all five pools together.
const BLOCK: u64 = 64 << 20;
const BLOCK_COMPACT: u64 = 32 << 20;
const BLOCK_STREAMING: u64 = 128 << 20;

/// Heap sizing and trimming only. Keep the alias, mip cache and copy
/// reuse thresholds independent of this policy.
pub(crate) fn compact_budget(bytes: u64) -> bool {
    bytes != 0 && bytes <= 12 << 30
}

fn select_block_size(override_mb: Option<&str>, figures: Option<crate::cardmem::Figures>, adapter: u64) -> u64 {
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    match figures {
        Some(f) if f.budget == 0 || compact_budget(f.budget) || f.target().saturating_sub(f.used) < 4 << 30 => BLOCK_COMPACT,
        Some(f) if f.budget > 16 << 30 => BLOCK_STREAMING,
        None if compact_budget(adapter) => BLOCK_COMPACT,
        _ => BLOCK,
    }
}

/// The heap size of the pools now: the allocator's base block
/// (`Allocator::block`), or the default before the first texture.
/// (`crate::mips` `compact` sizes the stranded space by it.)
pub(crate) fn block() -> u64 {
    ALLOCATOR.get().and_then(|a| a.as_ref()).map_or(BLOCK, |a| a.block)
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator {
    raw: *mut c_void,
    block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

// Adapted from larp-more-better v0.8.0 (GPL-3.0-or-later). Keep half the
// room below target on >= 20 GiB cards, excluding spares already charged to
// the card. On 8-16 GB cards keep a bounded warm cushion below target so
// preventive compaction and idle rollback actually return emptied heaps to
// D3D12, tightening to two blocks past 80% / target / recovery and shedding
// even the reserve after a second idle when over budget.
fn empty_limits(
    card: Option<crate::cardmem::Figures>,
    large: bool,
    block: u64,
    kept: u64,
    reclaiming: bool,
    recovering: bool,
) -> Option<(u64, u64)> {
    let least = 2 * block;
    let Some(f) = card.filter(|f| f.budget != 0) else { return Some((least, u64::MAX)) };
    let room = f.target().saturating_sub(f.used.saturating_sub(kept));
    if large {
        return Some(((room / 2).clamp(least, 1 << 30), u64::MAX));
    }
    if f.used > f.budget {
        return Some((least, 1_000));
    }
    if f.used < f.target() && !recovering && !compact_budget(f.budget) {
        // Over 12 GiB they stay while there is room (`Figures::spare`). An idle
        // rollback, which counts what goes back, takes them one at a time.
        let most = (room / 2).clamp(least, 1 << 30);
        let one_less = if reclaiming { kept.saturating_sub(block).max(least) } else { u64::MAX };
        return Some((most.min(one_less), u64::MAX));
    }
    if f.used >= f.target() || reclaiming || recovering {
        return Some((least, u64::MAX));
    }
    let cap = if f.trim_cold() { least } else { 4 * block };
    Some(((room / 4).clamp(least, cap), u64::MAX))
}

fn trim_empty(allocator: &Allocator) {
    let (reclaiming, recovering) = (crate::cardmem::idle_rollback(), crate::cardmem::recovering());
    // The heaps made ahead stay while the card has room for them, and then
    // all go. The limits are for the others.
    let ready = ready();
    let ready_go = ready != 0 && (recovering || !crate::cardmem::may_grow(ready + AHEAD_HEADROOM / 2));
    // SAFETY: the allocator and its five pools live for the run.
    let kept = unsafe { larp_d3d12ma_empty_bytes(allocator.raw) };
    if kept == 0 && !ready_go {
        return;
    }
    let large = crate::cardmem::dedicated_bytes() >= 19_968 << 20;
    if let Some((most, idle_ms)) =
        empty_limits(crate::cardmem::figures(), large, allocator.block, kept, reclaiming, recovering)
        && (ready_go || kept > most || idle_ms != u64::MAX)
    {
        let _driver = larp_tracy::zone!("driver: empty heaps let go (streamed textures')");
        // SAFETY: serialized by the shim, which rechecks emptiness under the pool lock.
        unsafe { larp_d3d12ma_keep_empty(allocator.raw, most, idle_ms, ready_go.into()) };
    }
}

/// The pools of streamed textures (`d3d12ma/shim.cpp` `Heaps::pools`), the
/// one that takes nine of ten first.
const STREAMED: [u32; 4] = [2, 0, 3, 4];
/// After a look that could not make every heap wanted: the next is not
/// before this.
const LOOK_AGAIN_MS: u64 = 50;
/// What stays free under the card's target beside a heap made ahead, as beside
/// one of the buffers' (`crate::heaps`); with half of it left those not used
/// yet go back. Past the target far textures are thinned, and a heap that
/// nothing is in must not bring that on.
const AHEAD_HEADROOM: u64 = 256 << 20;
/// When the heaps' thread may be asked to look again (`crate::host::now_ms`);
/// `u64::MAX` from its asking to its look.
static NEXT_LOOK: AtomicU64 = AtomicU64::new(0);
/// Heaps made ahead since the start, and those a texture waited for.
static MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`MADE`], for the card's memory summary.
pub(crate) fn heaps_made() -> [u64; 2] {
    MADE.each_ref().map(|n| n.load(Relaxed))
}

/// The bytes of the heaps made ahead that nothing was placed in yet. They are
/// the next textures' room and go back once the card has less to spare:
/// [`bytes`] and the card's use (`crate::cardmem::Figures`) leave them out, or
/// each would thin textures, move them or refuse a buffer's heap a little
/// sooner. Takes no lock.
pub(crate) fn ready() -> u64 {
    let Some(Some(allocator)) = ALLOCATOR.get() else { return 0 };
    // SAFETY: the allocator and its five pools live for the run.
    unsafe { larp_d3d12ma_ahead_bytes(allocator.raw) }
}

/// Whether the card has better uses for its memory than a heap nothing needs
/// yet: far textures are thinned, or empty heaps are being given back.
fn card_held() -> bool {
    crate::cardmem::pressure_level() >= 1 || crate::cardmem::recovering() || crate::cardmem::idle_rollback()
}

/// A texture's pool wants its next heap: asks the heaps' thread for it. Not on
/// a small card (as `crate::heaps`).
fn ask_ahead() {
    let next = NEXT_LOOK.load(Relaxed);
    if crate::host::now_ms() < next
        || crate::cardmem::tight_budget()
        || NEXT_LOOK.compare_exchange(next, u64::MAX, Acquire, Relaxed).is_err()
    {
        return;
    }
    if !crate::heaps::ahead(grow_ahead) {
        NEXT_LOOK.store(0, Release);
    }
}

/// On the heaps' thread: the next heap of each pool that wants one. None near
/// the card's target ([`AHEAD_HEADROOM`]), nor while it is held ([`card_held`]).
fn grow_ahead() {
    let mut refused = false;
    if let Some(Some(allocator)) = ALLOCATOR.get() {
        for pool in STREAMED {
            // SAFETY: the allocator and its five pools live for the run.
            let size = unsafe { larp_d3d12ma_ahead(allocator.raw, pool, 0) };
            if size == 0 {
                continue;
            }
            if card_held() || !crate::cardmem::may_grow(size + ready() + AHEAD_HEADROOM) {
                refused = true;
                continue;
            }
            let _driver = larp_tracy::zone!("driver: a heap made (streamed textures')");
            let made = crate::heaps::timed("streamed textures, made ahead", size, || {
                // SAFETY: as above.
                unsafe { larp_d3d12ma_ahead(allocator.raw, pool, 1) }
            });
            if made != 0 {
                MADE[0].fetch_add(1, Relaxed);
            } else {
                refused = true;
            }
        }
    }
    let next = if refused { crate::host::now_ms() + LOOK_AGAIN_MS } else { 0 };
    NEXT_LOOK.store(next, Release);
}

// The budget samples bytes() under its own lock. Coalesce frame wakes
// without ever querying the budget or destroying a heap under that lock.
static TRIMMER: OnceLock<std::thread::Thread> = OnceLock::new();

fn start_trimmer() {
    let worker = std::thread::Builder::new().name("larp-texheap-trim".into()).spawn(|| loop {
        std::thread::park();
        if let Some(Some(allocator)) = ALLOCATOR.get() {
            trim_empty(allocator);
        }
    });
    match worker {
        Ok(handle) => {
            let _ = TRIMMER.set(handle.thread().clone());
        }
        Err(error) => tracing::warn!(%error, "texture heap trimming deferred to mip maintenance"),
    }
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(a) = ALLOCATOR.get() {
        return a.as_ref();
    }
    // Query budget before entering `OnceLock::get_or_init` to avoid any re-entrancy
    // through `cardmem::look() -> texheap::bytes()`.
    let override_mb = std::env::var("LARP_TEX_BLOCK_MB").ok();
    let figures = crate::cardmem::figures();
    let adapter = if figures.is_none() && crate::cardmem::small_card_headroom() { host.adapter_memory() } else { 0 };
    let block = select_block_size(override_mb.as_deref(), figures, adapter);
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, allocator_flags(), &mut allocator).ok()?;
                    Ok(Allocator { raw: allocator, block })
                })()
            };
            match made {
                Ok(allocator) => {
                    start_trimmer();
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                         (top block {} MiB)",
                        block >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(allocator.block);
    let mut started = std::time::Instant::now();
    // `LARP_COMMIT_GIVE_BACK`: an out-of-memory refusal gets one emergency
    // reclaim and a single retry (larp-more-better v0.7.0 `texheap.rs`,
    // GPL-3.0-or-later). No lock of this layer is held here.
    let tried = crate::cardmem::commit::retry_once_with(
        crate::cardmem::commit::give_back_on(),
        "placed texture",
        // SAFETY: `desc` is a whole description the caller holds.
        unsafe { (*desc).Width },
        |hr: &windows::core::HRESULT| crate::cardmem::commit::is_oom_hresult(*hr),
        || {
            let reclaimed = crate::cardmem::commit::reclaim_emergency();
            // SAFETY: only the exceptional OOM retry drains all unused blocks.
            reclaimed.saturating_add(unsafe { larp_d3d12ma_keep_empty(allocator.raw, 0, u64::MAX, 1) })
        },
        || {
            texture = std::ptr::null_mut();
            started = std::time::Instant::now();
            // SAFETY: the allocator and the device are live; `desc` is a whole
            // description the caller holds; the out pointers are ours.
            let made = unsafe {
                larp_d3d12ma_texture(
                    allocator.raw,
                    host.device.as_raw(),
                    desc,
                    state.0,
                    grow.into(),
                    &mut texture,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                )
            };
            if made.is_err() || texture.is_null() { Err(made) } else { Ok(made) }
        },
    );
    let made = match tried {
        Ok(hr) | Err(hr) => hr,
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    // SAFETY: a reference the call gave us.
    let texture = unsafe { ID3D12Resource::from_raw(texture) };
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    if how & 8 != 0 {
        ask_ahead();
    }
    if how & 16 != 0 {
        MADE[1].fetch_add(1, Relaxed);
        let took = started.elapsed().as_micros() as u64;
        let (_, size) = placed_in(allocator, &texture);
        crate::heaps::note_made("streamed textures, waited for (with the placing of the texture)", size, took);
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    crate::cutlog::made("textures placed in heaps", bytes);
    Some((texture, bytes))
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use. Without the heaps made ahead ([`ready`]).
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    static LAST_WAKE: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    let last = LAST_WAKE.load(Relaxed);
    if last != frame && LAST_WAKE.compare_exchange(last, frame, Relaxed, Relaxed).is_ok()
        && let Some(worker) = TRIMMER.get()
    {
        worker.unpark();
    }
    let (mut heaps, mut taken) = (0u64, 0u64);
    let ready = ready();
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.raw, &mut heaps, &mut taken) };
    Some([heaps.saturating_sub(ready), taken])
}

/// The heap `texture` was placed in, as a number (never 0); `None` for a
/// texture with a heap of its own, or one not placed here.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    let (heap, _) = placed_in(ALLOCATOR.get()?.as_ref()?, texture);
    (heap != 0).then_some(heap)
}

/// The heap `texture` was placed in, as a number, and its size; zeros where
/// [`heap_of`] has none.
fn placed_in(allocator: &Allocator, texture: &ID3D12Resource) -> (u64, u64) {
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run, the texture is the caller's
    // live reference; the out pointers are ours.
    unsafe { larp_d3d12ma_where(allocator.raw, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap, size)
}

// A preventive pass can evict kept pieces from every selected source
// before the relocation limits apply. Page a few sources at a time in
// the shim (which advances its own cursor), leaving intervening frames
// free of the allocator scan and the mip store's write lock.
const CALM_HEAPS: usize = 4;

fn pace_sparse(f: Option<crate::cardmem::Figures>, level: u32, recovering: bool) -> bool {
    level == 0 && !recovering && f.is_some_and(|f| {
        !compact_budget(f.budget) && f.target().saturating_sub(f.used) >= 2 * f.reserve()
    })
}

fn sparse_limit(last: &AtomicU64, frame: u64, cap: usize, paced: bool) -> Option<usize> {
    if !paced {
        return Some(cap);
    }
    // Measure from the last actual attempt, not frame parity: worker
    // wakes can coalesce or arrive only on odd frames.
    last.fetch_update(Relaxed, Relaxed, |previous| {
        (previous == u64::MAX || frame.saturating_sub(previous) >= 2).then_some(frame)
    }).ok().map(|_| cap.min(CALM_HEAPS))
}

// A scene change can leave every movable heap just above half full.
// Spend one in four idle scans on those sources. Count actual scans,
// since a worker that wakes only on odd frames would miss a frame mask.
fn idle_cutoff(pass: &std::cell::Cell<u8>, cutoff: u64) -> u64 {
    let next = (pass.get() + 1) % 4;
    pass.set(next);
    if next == 0 { cutoff.max(625) } else { cutoff }
}

/// The heaps of the pools for textures that are no targets that hold at
/// most `most_milli` thousandths of their size, those that hold least first
/// (at most `cap`), and the free bytes of the other heaps of those pools.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn sparse(most_milli: u64, cap: usize, idle: bool) -> Option<(Vec<u64>, u64)> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    if TRIMMER.get().is_none() {
        trim_empty(allocator);
    }
    static LAST_CALM: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    let paced = pace_sparse(
        crate::cardmem::sampled_figures(frame),
        crate::cardmem::pressure_level(),
        crate::cardmem::recovering(),
    );
    let cap = sparse_limit(&LAST_CALM, frame, cap, paced || idle)?;
    let most_milli = if idle {
        thread_local! {
            static PASS: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
        }
        PASS.with(|pass| idle_cutoff(pass, most_milli))
    } else {
        most_milli
    };
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; `heaps` has room for `cap`
    // numbers; the out pointers are ours.
    unsafe { larp_d3d12ma_sparse(allocator.raw, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate(count as usize);
    Some((heaps, free))
}

/// A texture like `old` (its description, in the copy-destination state),
/// placed in the free space of a heap that holds more than `old`'s heap: no
/// heap is made for it. `None` where there is no such room, or `old` was not
/// placed in a pool's heap. `old` is left as it is: the caller copies it into
/// the new texture and lets it go, and its heap empties with the last.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut texture = std::ptr::null_mut();
    let mut bytes = 0u64;
    // SAFETY: the allocator, the device and `old` are live; the out pointers
    // are ours.
    let made = unsafe {
        larp_d3d12ma_relocate(
            allocator.raw,
            host.device.as_raw(),
            old.as_raw(),
            D3D12_RESOURCE_STATE_COPY_DEST.0,
            &mut texture,
            &mut bytes,
        )
    };
    if made.is_err() || texture.is_null() {
        return None;
    }
    crate::made::at("texture moved to a fuller heap", bytes);
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// Use the current sample for texture policy. `cardmem::tight_budget` caches
/// the first sample and excludes the exact 10 GiB boundary.
pub(crate) fn tight_texture_budget(budget: u64) -> bool {
    budget != 0 && budget <= 10 << 30
}

const COMPACT_SLACK_BLOCKS: u64 = 3;

/// Wait for three blocks of slack and a quarter of the pool free. On a
/// constrained budget, cap the fraction at 192 MiB (six compact blocks):
/// otherwise even 691 MiB in a 3 GiB pool misses the preventive pass.
/// Past the target, two blocks suffice on those cards. (LarpCity PR #5691.)
///
/// While the card recovers from a spill past its budget
/// (`crate::cardmem::recovering`) it counts as past the target
/// whatever the card, with two blocks of slack: back out of an underground
/// garage the use falls under the target while the textures that left
/// stranded heap space behind are still spread over the heaps, and moving
/// them together is what gives whole heaps back. This takes the place of
/// VODKA v0.7.7's two blocks past the budget (`7132b81`): a sample past the
/// budget is what starts a recovery.
///
/// While an idle rollback runs (`crate::cardmem::idle_rollback`, Tequila
/// v0.4.4) the stranded space has stayed past its floor for seconds:
/// three blocks of slack suffice, whatever the share of the pool. The
/// rollback ends at its floor, so that much stays for the next textures.
///
/// Up to `spare` ([`crate::cardmem::Figures::spare`]) the free space stays as it is
/// unless the card is over, recovers or rolls back.
pub(crate) fn compaction_wanted(heaps: u64, taken: u64, block: u64, card_over: bool, budget: u64, spare: u64) -> bool {
    let free = heaps.saturating_sub(taken);
    if free < spare && !card_over && !crate::cardmem::recovering() && !crate::cardmem::idle_rollback() {
        return false;
    }
    compaction_wanted_with(
        heaps,
        taken,
        block,
        card_over,
        budget,
        crate::cardmem::recovering(),
        crate::cardmem::idle_rollback(),
    )
}

fn compaction_wanted_with(
    heaps: u64,
    taken: u64,
    block: u64,
    card_over: bool,
    budget: u64,
    recovering: bool,
    idle: bool,
) -> bool {
    let compact = compact_budget(budget);
    let free = heaps.saturating_sub(taken);
    let over = card_over || recovering;
    let blocks = if (compact && card_over) || recovering { 2 } else { COMPACT_SLACK_BLOCKS };
    let quarter = heaps.div_ceil(4);
    // Bound stranded space on midrange cards too, while leaving six
    // blocks for reuse even with a larger explicit launch size.
    let preventive = if compact {
        quarter.min(6 * BLOCK_COMPACT)
    } else if budget > 12 << 30 && budget <= 16 << 30 {
        quarter.min(block.max(BLOCK).saturating_mul(6))
    } else {
        quarter
    };
    block != 0 && free / blocks >= block && (over || idle || free >= preventive)
}

/// Count, capacity, total heap bytes and occupied pool bytes. Derive
/// occupancy from the same budget query, including during concurrent frees.
pub(crate) fn blocks() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.raw, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.raw, &mut all, &mut taken);
    }
    Some([count, pooled, all, taken.saturating_sub(all.saturating_sub(pooled))])
}

#[cfg(test)]
mod tests;
