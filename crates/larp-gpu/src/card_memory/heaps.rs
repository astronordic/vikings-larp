// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not, nor is a new
//! heap of the PC's memory zeroed ([`quick_pc_heaps`]). So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and its scratch
//! chunks in card memory that the CPU fills. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`), but for a buffer object's in card
//! memory that the CPU maps, which its maker zeroes (`crate::shadow`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool, and streamed geometry (`crate::sparse`).
//! Their takers write every byte before it is read. Fixed chunks live apart
//! from transient buffers in [`Kind::CardTilesFixed`] and [`Kind::CardGeometryTiles`],
//! but for ray tracing's that found no room there ([`borrows`]).
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers (uploads keep a bounded burst reserve): made and let go every frame, they would
//! otherwise make and release a heap at the boundary. When memory use
//! reaches the target through 12 GiB, or pressure rises on any card,
//! the sweep can release each idle card spare. Past the budget it
//! shortens the wait. Large cards shed surplus spares after twelve idle seconds,
//! those of the frame's buffers after a minute and down to what the run was
//! seen to need ([`card_fit`]).
//! A heap's number stays
//! its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **Locks.** Each kind in `POOLS` protects its own heaps and free pieces.
//! The driver call that makes a heap is made outside the pool lock; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Let buffers made every frame keep reusing the spare under pressure.
const SPARE_IDLE_MS: u64 = 5_000;
/// A speculative card heap can finish after another heap has emptied.
const SURPLUS_IDLE_MS: u64 = 12_000;
/// VGLALALA's vodka-rdna 9cd83d07: one sweep interval past the budget.
const OVER_BUDGET_IDLE_MS: u64 = 1_000;

/// A heap's size for [`Kind::CardTilesFixed`]. Port of the standalone
/// fixed-heap sizing of LarpCity PR #5692 (commit `15e0c686`), without the
/// PR's chunk moves. Its chunks are the ray tracing structures' single
/// tiles (`crate::rt` `BLOCK_CHUNK`, 64 KiB) and the positions' pool's
/// 1 MiB (`crate::rt` `POOL_CHUNK`), let go in no order and never moved, so
/// a heap goes back only once its last chunk does. Among the frame's
/// buffers in the card's [`HEAP`]s they kept those from emptying; in heaps
/// of 16 MiB of their own a 6 GB card still kept 13 of them with 125-145 MB
/// free after the world loaded. In 4 MiB heaps: 39 heaps holding 15-38 MB
/// free, about 90 MB back to the texture streamer, fps unchanged (#5692).
pub(crate) const FIXED_TILE_HEAP: u64 = 4 << 20;

/// A heap's size for [`Kind::CardMapped`]: small, for while the graphics
/// kernel maps the card's memory for the CPU it lets no other call for memory
/// through, whichever thread's it is: 0.22 ms for each MiB, 7 ms for a heap of
/// 32 MiB, and up to 26 behind several (measured with driver 621.14).
const MAPPED_HEAP: u64 = 8 << 20;
/// The largest piece taken of one as a rule, a list's scratch chunk
/// (`crate::host` `SCRATCH_CHUNK`). The next heaps are made once fewer than
/// [`MAPPED_AHEAD`] more of them fit: every recording thread may ask for one
/// in the same millisecond, and eight did.
const MAPPED_CHUNK: u64 = 4 << 20;
const MAPPED_AHEAD: u64 = 8;

/// The same for [`Kind::CardObjects`]. A copy is 256 KiB large on average; one
/// of more than [`OBJECTS_CHUNK`] is a buffer of its own.
const OBJECTS_HEAP: u64 = 4 << 20;
pub(crate) const OBJECTS_CHUNK: u64 = 2 << 20;
const OBJECTS_AHEAD: u64 = 4;
/// Whether the first heaps of the two kinds were made ([`mapped_early`]).
static MAPPED_EARLY: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

/// A heap's size for [`Kind::Shared`], whose only pieces are the sizes the card
/// writes of the structures it built. A thread of the title's makes it in the
/// first frame of the world. One of [`HEAP`] took 6 to 34 ms there (79 runs, 9
/// ms in the middle), nearly all of it the wait until the system had it ready,
/// and what 5 to 12 other threads began to make after it was ready only behind
/// it. The pieces took 2 MiB at the most, but that was seen standing still only
/// (8 runs), with up to 3 structures built a frame; four played sessions built
/// 12 to 26 in the middle and up to 139. So it holds 16 times what was seen: a
/// thread of the title's would make the next one too, with a frame waiting.
const SHARED_HEAP: u64 = MOST;

/// Use the effective budget, falling back to dedicated memory when the
/// system reports no figures. Latched with the chunk size in pieces.
pub(crate) fn geometry_tight() -> bool {
    if crate::cardmem::figures().is_some() {
        crate::cardmem::tight_budget()
    } else {
        heap_size() <= SMALL_CARD_HEAP
    }
}

fn geometry_heap_size(chunk: u64, tight: bool) -> u64 {
    chunk * if tight { 4 } else { 8 }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// The card's memory for [`Tiles`] of chunks that never move: ray
    /// tracing's structures and positions' pool (`crate::sparse`), in heaps
    /// of [`FIXED_TILE_HEAP`] apart from the buffers a frame makes (LarpCity
    /// #5692). [`tiles`] chooses it for them, whose callers ask for
    /// [`Kind::Card`]. Small buffers that stay as long are asked for here (a
    /// list's indirect budget): the next heap stands ready ([`tiles_ahead`]).
    CardTilesFixed = 4,
    /// Streamed geometry chunks must not pin the frame's buffer heaps.
    CardGeometryTiles = 5,
    /// The card's memory that the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`), for
    /// a list's scratch chunks, which the CPU writes and the card reads in
    /// place (`Host::card_mapped_piece`). Its heaps are made ahead or not at
    /// all ([`take`]): a taker that finds no room makes a buffer of its own.
    CardMapped = 6,
    /// The same memory for the copies of buffer objects (`crate::shadow`),
    /// which stay as long as the title uses the object: apart, so that the
    /// chunks' heaps empty once their lists let them go.
    CardObjects = 7,
}

/// How many [`Kind`]s there are.
const KINDS: usize = 8;
const CARD_KINDS: [Kind; 5] =
    [Kind::Card, Kind::CardTilesFixed, Kind::CardGeometryTiles, Kind::CardMapped, Kind::CardObjects];

/// `LARP_CARD_MAPPED_HEAPS` (on by default, `0|off|false|no` turns it off):
/// whether heaps that the CPU maps are in use ([`Kind::mapped`]). Not on a
/// small card, which has better uses for what is free in them.
pub(crate) fn card_mapped_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_CARD_MAPPED_HEAPS")) && !crate::cardmem::tight_budget()
}

/// A heap's size on a card with under [`SMALL_CARD`] of its own memory. A
/// heap goes back only when every piece of it is free, and the buffers a
/// frame makes come and go a few megabytes at a time. Use the smallest
/// heap that still fits [`MOST`] to let a heap empty sooner.
/// (LarpCity PR #5691.)
const SMALL_CARD_HEAP: u64 = 32 << 20;
const MEDIUM_CARD_HEAP: u64 = 64 << 20;
const SMALL_CARD: u64 = 10 << 30;

/// The heap size for a card of `dedicated` bytes of its own memory (0:
/// unknown).
/// (LarpCity PR #5691.)
fn heap_size_for(dedicated: u64) -> u64 {
    if dedicated != 0 && dedicated < SMALL_CARD {
        SMALL_CARD_HEAP
    } else if crate::texheap::compact_budget(dedicated) {
        MEDIUM_CARD_HEAP
    } else {
        HEAP
    }
}

/// The heaps' size for the run, by the adapter's memory at the first heap.
/// (LarpCity PR #5691.)
fn heap_size() -> u64 {
    static SIZE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(&size) = SIZE.get() {
        return size;
    }
    // Before the host is made the default, not kept: each heap keeps its own size.
    let Some(host) = crate::host::host() else { return HEAP };
    *SIZE.get_or_init(|| heap_size_for(host.adapter_memory()))
}

// Isolate the buffer part of iguessrob's LarpCity #4574, following Fr4nzz's
// #5100. Preserve MOST even with a 32 MiB heap so the same buffers stay
// placed in both runs. Smaller heaps could not fit the largest piece.
fn card_heap_override(raw: &str) -> Option<u64> {
    match raw.trim() {
        "32" => Some(32 << 20),
        "64" => Some(64 << 20),
        "128" => Some(128 << 20),
        _ => None,
    }
}

fn selected_heap_size(kind: Kind, automatic: impl FnOnce() -> u64, card: Option<u64>) -> u64 {
    selected_heap_size_with(kind, automatic, card, crate::pieces::geometry_sizing)
}

fn selected_heap_size_with(
    kind: Kind,
    automatic: impl FnOnce() -> u64,
    card: Option<u64>,
    geometry: impl FnOnce() -> (u64, bool),
) -> u64 {
    match kind {
        Kind::CardTilesFixed => FIXED_TILE_HEAP,
        Kind::CardGeometryTiles => {
            let (chunk, tight) = geometry();
            geometry_heap_size(chunk, tight)
        }
        Kind::CardMapped => MAPPED_HEAP,
        Kind::CardObjects => OBJECTS_HEAP,
        Kind::Card => card.unwrap_or_else(automatic),
        Kind::Shared if quick_pc_heaps() => SHARED_HEAP,
        // Preserve system memory heap sizing and the upload refill window.
        Kind::Upload | Kind::ReadBack | Kind::Shared => if automatic() == SMALL_CARD_HEAP { 64 << 20 } else { HEAP },
    }
}

fn heap_size_of(kind: Kind) -> u64 {
    if kind == Kind::Card && card_fit() {
        return SMALL_CARD_HEAP;
    }
    let card = if kind == Kind::Card { card_heap_asked() } else { None };
    selected_heap_size(kind, heap_size, card)
}

/// The size `LARP_CARD_HEAP_MB` asks for the heaps of [`Kind::Card`].
fn card_heap_asked() -> Option<u64> {
    static CARD: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CARD.get_or_init(|| {
        let raw = std::env::var("LARP_CARD_HEAP_MB").ok()?;
        let size = card_heap_override(&raw);
        if let Some(bytes) = size {
            tracing::info!("card buffer heap override: {} MiB", bytes >> 20);
        } else {
            tracing::warn!("LARP_CARD_HEAP_MB expects 32, 64 or 128, using automatic sizing");
        }
        size
    })
}

/// `LARP_CARD_HEAPS_FIT` (on by default, `0|off|false|no` turns it off): on a
/// card of more than 12 GiB too the frame's buffers ([`Kind::Card`]) lie in
/// heaps of [`SMALL_CARD_HEAP`], which can empty and go back. Of [`HEAP`]'s
/// size two or three stayed for good: 66 to 132 MB of buffers held 114 to
/// 317 MB more that nothing else could use, on a card that has textures
/// thinned out for want of memory. As much as before is made ahead
/// ([`card_ready`]), and how many empty heaps stay is learned from what had to
/// be made again ([`card_kept`]): let go of and made all the time, they would
/// hold up every other call into the driver.
fn card_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = crate::optimization("LARP_CARD_HEAPS_FIT");
        tracing::info!(on, "placed buffer heaps: small card heaps on a large card too (LARP_CARD_HEAPS_FIT)");
        on
    });
    card_fit_with(on, card_heap_asked(), heap_size())
}

fn card_fit_with(on: bool, asked: Option<u64>, automatic: u64) -> bool {
    on && asked.is_none() && automatic == HEAP
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self.on_card() { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }

    /// Whether its heaps are in the card's own memory.
    fn on_card(self) -> bool {
        matches!(self, Kind::Card | Kind::CardTilesFixed | Kind::CardGeometryTiles) || self.mapped()
    }

    /// Its heaps, for the log; `ahead`: made before a buffer needs one.
    fn what(self, ahead: bool) -> &'static str {
        match (self, ahead) {
            (Kind::Upload, false) => "upload memory, waited for",
            (Kind::Upload, true) => "upload memory, made ahead",
            (Kind::ReadBack, _) => "read-back memory",
            (Kind::Shared, _) => "the PC's memory for shaders",
            (_, false) => "the card's buffers, waited for",
            (_, true) => "the card's buffers, made ahead",
        }
    }

    /// Whether its heaps are there and the CPU maps them.
    fn mapped(self) -> bool {
        matches!(self, Kind::CardMapped | Kind::CardObjects)
    }
}

struct Heap<H = ID3D12Heap> {
    /// The buffer that keeps a heap that the CPU maps mapped ([`map_whole`]).
    /// Dropped ahead of the heap.
    _mapped: Option<ID3D12Resource>,
    heap: H,
    /// Its size ([`heap_size_of`] its kind).
    size: u64,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// Number of whole MOST-sized allocations still possible, accounting
    /// for holes. Keep prefill checks out of the individual free lists.
    large_slots: u64,
    /// When a DEFAULT or upload heap became completely free, cleared on reuse.
    empty_since: Option<u64>,
    /// No heap of its own but a chunk of one of geometry's ([`lend`]): that
    /// one's number and where the chunk starts in it, as every offset here does.
    lent: Option<(usize, u64)>,
}

impl<H> Heap<H> {
    fn first_fit(&self, len: u64) -> Option<(u64, u64)> {
        if self.free_bytes < len || (len == MOST && self.large_slots == 0) {
            return None;
        }
        self.free.iter().find(|&(_, &n)| n >= len).map(|(&at, &n)| (at, n))
    }

    fn cut(&mut self, at: u64, n: u64, len: u64) {
        self.free.remove(&at);
        if n > len {
            self.free.insert(at + len, n - len);
        }
        self.large_slots -= n / MOST - (n - len) / MOST;
        self.free_bytes -= len;
        self.empty_since = None;
    }

    /// Returns the whole free span it is part of now, with its neighbours'.
    fn give_back(&mut self, at: u64, mut len: u64) -> u64 {
        self.free_bytes += len;
        // Remove the right neighbour once, then extend the left one in place.
        if let Some(right) = self.free.remove(&(at + len)) {
            self.large_slots -= right / MOST;
            len += right;
        }
        if let Some((&left, width)) = self.free.range_mut(..at).next_back()
            && left + *width == at
        {
            self.large_slots -= *width / MOST;
            *width += len;
            self.large_slots += *width / MOST;
            *width
        } else {
            self.large_slots += len / MOST;
            self.free.insert(at, len);
            len
        }
    }

    fn empty(&self) -> bool {
        self.free_bytes == self.size
    }
}

// Prefer the fullest heap that fits, retaining the first on ties. Once
// a candidate fits, skip free-list scans that cannot improve on it.
fn fullest_fit<H>(heaps: &[Option<Heap<H>>], len: u64) -> Option<(usize, u64, u64)> {
    let mut best = None;
    let mut least_free = u64::MAX;
    for (i, heap) in heaps.iter().enumerate() {
        let Some(h) = heap else { continue };
        if best.is_some() && h.free_bytes >= least_free {
            continue;
        }
        if let Some((at, n)) = h.first_fit(len) {
            best = Some((i, at, n));
            least_free = h.free_bytes;
            if least_free == len {
                break;
            }
        }
    }
    best
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    growth: Growth,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
enum Growth {
    #[default]
    Ready,
    RetryAfter(u64),
    Unsupported,
}

impl Growth {
    fn allowed(self, now: u64) -> bool {
        match self {
            Self::Ready => true,
            Self::RetryAfter(deadline) => now >= deadline,
            Self::Unsupported => false,
        }
    }

    fn failed(self, error: Option<HRESULT>, now: u64) -> Self {
        if self != Self::Unsupported && error == Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            Self::RetryAfter(now.saturating_add(1_000))
        } else {
            Self::Unsupported
        }
    }
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #219).
// Isolate independently contended locks and counters, never individual pieces.
#[repr(align(64))]
pub(crate) struct CacheLine<T>(pub(crate) T);

static POOLS: [CacheLine<Mutex<Pool>>; KINDS] =
    [const { CacheLine(Mutex::new(Pool { heaps: Vec::new(), growth: Growth::Ready })) }; KINDS];

static PLACED: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));
static GIVEN: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));
static RELEASED: CacheLine<AtomicU64> = CacheLine(AtomicU64::new(0));

fn pool(kind: Kind) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner())
}

fn free_mb<H>(heaps: &[Option<Heap<H>>]) -> u64 {
    heaps.iter().flatten().map(|h| h.free_bytes).sum::<u64>() >> 20
}

/// Free pieces including empty spares, in CARD_KINDS order. Omit a busy
/// kind from the summary instead of waiting for allocations on the frame thread.
pub(crate) fn card_free_mb() -> [Option<u64>; CARD_KINDS.len()] {
    CARD_KINDS.map(|kind| POOLS[kind as usize].0.try_lock().ok().map(|p| free_mb(&p.heaps)))
}

/// The heaps alive of every kind and what is free in them, for the log.
pub(crate) fn alive() -> String {
    let of = |pool: &CacheLine<Mutex<Pool>>| {
        let pool = pool.0.lock().unwrap_or_else(|e| e.into_inner());
        format!("{}/{}", pool.heaps.iter().flatten().count(), free_mb(&pool.heaps))
    };
    POOLS.iter().map(of).collect::<Vec<_>>().join(" ")
}

// Adapted from iPixzl/larp's upload burst handling. Keep VODKA's
// independent heap kinds, variable sizes and card pressure policy.
static GROWTH: [CacheLine<Mutex<()>>; KINDS] = [const { CacheLine(Mutex::new(())) }; KINDS];
// Foreground uploads and the speculative worker share one bounded gate.
// It is independent of the texture arena, which itself needs upload heaps.
static UPLOAD_GROWTH: crate::refill::Refill = crate::refill::Refill::new();
const UPLOAD_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
/// The upload spares kept on a system without RAM pressure; fewer is
/// pressure.
const UPLOAD_LIMIT: usize = 2;
/// The upload spares kept where RAM and both video memory groups have room
/// ([`ample`]). An ADS zoom (or a Vice City fly-in) streams a burst of finer
/// mips whose uploads outran two spares, so heaps were made and released
/// around every zoom (Tequila 0.3.0 feedback).
const UPLOAD_AMPLE: usize = 4;
/// The RAM headroom (commit and physical) [`ample`] needs.
const UPLOAD_AMPLE_RAM: u64 = 8 << 30;
/// The upload spares kept, and never let go for standing idle, where RAM has
/// [`UPLOAD_KEPT_RAM`] to spare ([`keeps`]). Making a heap of 128 MiB of system
/// memory holds up every other thread's calls into the graphics kernel, the
/// submissions and presents among them, until the system has found, cleared and
/// mapped its pages: 50-165 ms each, eight times in five minutes of driving
/// with two spares and ten seconds of rest (2026-12-21).
const UPLOAD_KEPT: usize = 8;
/// The RAM headroom (commit and physical) [`keeps`] needs.
const UPLOAD_KEPT_RAM: u64 = 12 << 30;
/// The upload heaps alive that are made early where they are kept: on the
/// heaps' thread behind the first one, while the title still loads.
const UPLOAD_EARLY: usize = 6;
const UPLOAD_IDLE_MS: u64 = 10_000;
// Publish the entire reserve policy at once to growth and return paths.
static UPLOAD_SPARES: AtomicUsize = AtomicUsize::new(UPLOAD_LIMIT);
static LOW_RAM: AtomicBool = AtomicBool::new(false);
/// The shared video memory, where the upload heaps lie, is nearly used up.
/// Kept apart from [`LOW_RAM`]: only this makes a heap's release wait on the
/// thread that lets it go. With little RAM left the release thread takes the
/// spares one by one and what it has no room for stays, so that no frame
/// waits for the driver (tens of milliseconds a heap). From VODKA v0.9.1
/// (f1a64c91, 5c40aa0c), GPL-3.0-or-later.
static SHARED_SHORT: AtomicBool = AtomicBool::new(false);

pub(crate) fn low_ram() -> bool {
    LOW_RAM.load(Ordering::Relaxed)
}

// Adapted from JamesCicada's #1675. The arena and upload reserve share
// one sample and stay lean until both commit and physical RAM recover.
fn ram_pressure(previous: bool, headroom: Option<(u64, u64)>) -> bool {
    let Some((commit, physical)) = headroom else { return previous };
    commit.min(physical) < if previous { 3 << 30 } else { 2 << 30 }
}

/// Whether entering RAM pressure (`was` to `now`) with physical RAM the
/// short side asks the driver cache to trim its mappings: commit pressure
/// alone is not relieved by unmapping pages.
fn retrims_on_pressure(was: bool, now: bool, headroom: Option<(u64, u64)>) -> bool {
    now && !was && headroom.is_some_and(|(commit, physical)| physical <= commit)
}

/// Room for [`UPLOAD_AMPLE`] spares: RAM headroom of [`UPLOAD_AMPLE_RAM`]
/// both ways, at most half the shared video memory budget in use (where the
/// upload heaps live), and the card under seven eighths of its own.
fn ample(headroom: Option<(u64, u64)>, video: Option<[u64; 4]>) -> bool {
    headroom.is_some_and(|(commit, physical)| commit.min(physical) >= UPLOAD_AMPLE_RAM)
        && video.is_some_and(|[own_budget, own_used, budget, used]| {
            budget > 0 && used <= budget / 2 && own_budget > 0 && own_used <= own_budget / 8 * 7
        })
}

/// Room to keep [`UPLOAD_KEPT`] spares for good: RAM headroom of
/// [`UPLOAD_KEPT_RAM`] both ways and at most half the shared video memory
/// budget in use. How full the card is says nothing here: the heaps are not on
/// it, and a full card in a system with that much RAM left moves what it must.
fn keeps(headroom: Option<(u64, u64)>, video: Option<[u64; 4]>) -> bool {
    headroom.is_some_and(|(commit, physical)| commit.min(physical) >= UPLOAD_KEPT_RAM)
        && video.is_some_and(|[_, _, budget, used]| budget > 0 && used <= budget / 2)
}

fn shared_short(video: Option<[u64; 4]>) -> bool {
    video.is_some_and(|[_, _, budget, used]| budget > 0 && used > budget / 4 * 3)
}

/// Whether idle upload heaps are left for the sweep, which offers them to the
/// release thread.
fn defers(ram: bool, shared_short: bool) -> bool {
    ram && !shared_short
}

fn upload_spares(ram: bool, headroom: Option<(u64, u64)>, video: Option<[u64; 4]>, previous: usize) -> usize {
    if shared_short(video) {
        return 0; // Preserve the shared video memory budget guard.
    }
    if !ram {
        return if keeps(headroom, video) {
            UPLOAD_KEPT
        } else if ample(headroom, video) {
            UPLOAD_AMPLE
        } else {
            UPLOAD_LIMIT
        };
    }
    // Match the pipeline workers' critical floor. A failed sample must
    // not relax an existing critical limit.
    headroom.map_or(previous.min(1), |(commit, physical)| usize::from(commit.min(physical) >= 1 << 30))
}

/// `LARP_UPLOAD_SPARES_SMALL` (on by default, `0` or `off` turns it off): the
/// size the limits on the upload spares take a heap to be of, its own; without
/// it [`HEAP`], which they were written for. On a card of under 10 GB a heap is
/// half as large. In a PC of 32 GB with 12 GiB of commit left as the loading
/// began and 4 to 7 in play, the spares of the loading were let go of and heaps
/// made again in play, while other threads' allocations wait. One made on its
/// own takes 2 to 15 ms (RTX 4060); long frames in play had 20 to 160 ms of heaps
/// being made, thought to be mostly these (the log gave no kind). Flights of 11
/// minutes had 17 to 36 such frames, and 10 to 14 with this and other changes
/// (three of each).
fn upload_unit() -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = crate::perf_flags::env_bool(
        &ON,
        "LARP_UPLOAD_SPARES_SMALL",
        "upload heaps kept by their size where the card is small",
    );
    if on { heap_size_of(Kind::Upload) } else { HEAP }
}

/// `headroom` as [`ample`] and [`keeps`] are to read it for upload heaps of
/// `heap` bytes: as many of half the size need half the room.
fn upload_room(headroom: Option<(u64, u64)>, heap: u64) -> Option<(u64, u64)> {
    let times = HEAP / heap;
    headroom.map(|(commit, physical)| (commit.saturating_mul(times), physical.saturating_mul(times)))
}

/// How many of the `limit` spares stay however long they stand idle: one of
/// [`HEAP`]. Of smaller ones all: one of those is no more than [`needs_room`]
/// wants free, and so the first piece taken of it had the next one made.
fn upload_stay(limit: usize, heap: u64) -> usize {
    if heap < HEAP { limit } else { 1 }
}

/// The upload heaps alive that are made early: of smaller ones as many as are
/// kept, still fewer bytes.
fn upload_early(heap: u64) -> usize {
    if heap < HEAP { UPLOAD_KEPT } else { UPLOAD_EARLY }
}

fn upload_growth_allowed() -> bool {
    UPLOAD_SPARES.load(Ordering::Relaxed) >= UPLOAD_LIMIT
}

fn needs_room(pool: &Pool) -> bool {
    if pool.growth != Growth::Ready || !upload_growth_allowed() {
        return false;
    }
    let mut chunks = 0u64;
    for h in pool.heaps.iter().flatten() {
        chunks += h.large_slots;
        if chunks >= 2 {
            return false;
        }
    }
    true
}

fn should_prefill_upload(one: bool, kind: Kind, pool: &Pool) -> bool {
    one && kind == Kind::Upload && needs_room(pool)
}

/// The upload heaps alive.
fn upload_heaps() -> usize {
    pool(Kind::Upload).heaps.iter().flatten().count()
}

/// [`keeps`] as things stand, published for the returns that follow.
fn keeps_now() -> bool {
    let video = crate::host::host().and_then(|h| h.video_memory());
    let keep = keeps(upload_room(crate::pipeline::avail_memory_headroom(), upload_unit()), video);
    if keep {
        UPLOAD_SPARES.store(UPLOAD_KEPT, Ordering::Relaxed);
    }
    keep
}

fn request_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let device = device.clone();
        let work = move || {
            let mut early = false;
            while rx.recv().is_ok() {
                let Some(growth) = UPLOAD_GROWTH.begin(UPLOAD_WAIT) else { continue };
                let needed = needs_room(&pool(Kind::Upload));
                if needed {
                    let _ = grow(&device, Kind::Upload, 0);
                }
                drop(growth);
                // The first time only: what a burst while playing would have made. One at a
                // time, so that a thread out of room looks again behind each.
                while !early && upload_heaps() < upload_early(upload_unit()) && keeps_now() {
                    let Some(_growth) = UPLOAD_GROWTH.begin(UPLOAD_WAIT) else { break };
                    if grow(&device, Kind::Upload, 0).is_none() {
                        break;
                    }
                }
                early = true;
            }
        };
        std::thread::Builder::new().name("larp-upload-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// `LARP_CARD_HEAP_PREFILL` (default on; `0`/`off` makes card heaps only
/// on a miss, as before): a card heap is made ahead on a thread of its own
/// when the card pool's room runs low ([`card_needs_room`]) and the card
/// has room to spare ([`card_prefill_size`]), so a translator or submitter
/// that crosses into new cells while driving (streamed, texture and
/// geometry pools grow) finds room instead of waiting on a 128 MiB
/// `CreateHeap`.
fn card_prefill_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_card_prefill(std::env::var("LARP_CARD_HEAP_PREFILL").ok().as_deref());
        tracing::info!(
            on,
            headroom_mb = CARD_PREFILL_HEADROOM >> 20,
            "placed buffer heaps: card heaps made ahead in the background while the card has room \
             (LARP_CARD_HEAP_PREFILL)"
        );
        on
    })
}

fn parse_card_prefill(raw: Option<&str>) -> bool {
    raw.is_none_or(|raw| !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// What the card must keep below its target past a heap made ahead.
const CARD_PREFILL_HEADROOM: u64 = 2 << 30;
/// The same past a heap of [`SMALL_CARD_HEAP`]. A 16 GB card at 4K with ray
/// tracing and neural rendering stays 0.4 to 0.8 GB under its target for a
/// whole session, where the room above is never there: each heap was then
/// made by the thread that found none.
const CARD_PREFILL_SMALL_HEADROOM: u64 = 256 << 20;
/// The least time between two card heaps asked for ahead. Small ones
/// ([`card_fit`]) wait that long only behind a time that none was made.
const CARD_PREFILL_EVERY_MS: u64 = 1_000;

/// Whether the card has room for a heap of `heap` bytes made ahead: figures
/// with a budget, not a card that shares its alias pool for want of
/// memory (`tight`), and more than [`CARD_PREFILL_HEADROOM`] left under the
/// target with the heap made. With no figures, no.
fn card_prefill_room(figures: Option<crate::cardmem::Figures>, heap: u64, tight: bool) -> bool {
    figures.is_some_and(|f| {
        !tight && f.budget != 0 && f.target().saturating_sub(f.used) > CARD_PREFILL_HEADROOM.saturating_add(heap)
    })
}

/// The size of the card heap to make ahead, if any: `heap` bytes where the card has room for
/// one ([`card_prefill_room`]), else a small one, which still fits the largest buffer placed,
/// while [`CARD_PREFILL_SMALL_HEADROOM`] stays under the target with it. None while the card
/// is short (`held`, [`card_held`]): it would be let go again as soon as it was made, one a
/// second for as long as that lasts.
fn card_prefill_size(figures: Option<crate::cardmem::Figures>, heap: u64, tight: bool, held: bool) -> Option<u64> {
    if held {
        None
    } else if card_prefill_room(figures, heap, tight) {
        Some(heap)
    } else {
        let small = SMALL_CARD_HEAP.min(heap);
        let left = figures.filter(|f| !tight && f.budget != 0).map(|f| f.target().saturating_sub(f.used))?;
        (left > CARD_PREFILL_SMALL_HEADROOM + small).then_some(small)
    }
}

/// Whether the card is too short of memory for a heap that nothing needs yet:
/// streamed textures are thinned out, or what the system moved to the PC's
/// memory is on its way back.
fn card_held() -> bool {
    crate::cardmem::pressure_level() >= 1 || crate::cardmem::recovering()
}

/// Whether the card pool's room has run low: it can grow, and its heaps'
/// free bytes are under one heap of `heap` bytes, or none of them has a
/// free piece for the largest buffer placed ([`MOST`]).
fn card_needs_room<H>(growth: Growth, heaps: &[Option<Heap<H>>], heap: u64) -> bool {
    if growth != Growth::Ready {
        return false;
    }
    let (mut free, mut fits) = (0, false);
    for h in heaps.iter().flatten() {
        free += h.free_bytes;
        fits |= h.large_slots != 0;
        if free >= heap && fits {
            return false;
        }
    }
    true
}

/// When a card heap was last asked for ahead ([`CARD_PREFILL_EVERY_MS`]).
static CARD_PREFILL_ASKED: AtomicU64 = AtomicU64::new(0);
/// Card heaps made ahead.
static CARD_PREFILLED: AtomicU64 = AtomicU64::new(0);

/// What is to be free in the card pool for the next buffers: a heap's worth.
/// Of small ones ([`card_fit`]) that is a [`HEAP`]'s while the card has room for
/// it, else one of theirs ([`trim_idle_card_spare`] looks, once a second).
fn card_ready() -> u64 {
    if card_fit() { CARD_READY.load(Ordering::Relaxed) } else { heap_size_of(Kind::Card) }
}
static CARD_READY: AtomicU64 = AtomicU64::new(HEAP);

/// How many small card heaps with nothing in them stay ([`card_fit`]): as many
/// as make up a [`HEAP`] while the card has `room`, else [`CARD_KEPT`]. A card
/// that is short of memory keeps one ([`trim_idle_card_spare`]).
fn card_kept(room: bool) -> usize {
    if room { CARD_KEPT_MOST } else { CARD_KEPT.load(Ordering::Relaxed) }
}
const CARD_KEPT_MOST: usize = (HEAP / SMALL_CARD_HEAP) as usize;
/// Two at first, what these buffers come and go by while the title stands
/// still, and one more ([`kept_after`]) each time that heaps have to be made
/// within [`CARD_AGAIN_MS`] of one let go of.
static CARD_KEPT: AtomicUsize = AtomicUsize::new(2);
/// When the last one was let go of ([`crate::host::now_ms`]; 0: none yet).
static CARD_LET_GO: AtomicU64 = AtomicU64::new(0);
const CARD_AGAIN_MS: u64 = 600_000;
/// A small card heap past those that stay goes once nothing lay in it for so long.
const CARD_IDLE_MS: u64 = 60_000;

/// How many of `kept` empty heaps stay from now on, as one is made.
fn kept_after(kept: usize, let_go: u64, now: u64) -> usize {
    let again = let_go != 0 && now.saturating_sub(let_go) < CARD_AGAIN_MS;
    (kept + usize::from(again)).min(CARD_KEPT_MOST)
}

/// A small card heap is made (by one thread at a time, [`GROWTH`]). What was
/// let go of counts once, or the next load, which makes several in a row,
/// would have the most of them stay for good.
fn card_heap_made() {
    let kept = CARD_KEPT.load(Ordering::Relaxed);
    let more = kept_after(kept, CARD_LET_GO.swap(0, Ordering::Relaxed), crate::host::now_ms());
    if more != kept {
        CARD_KEPT.store(more, Ordering::Relaxed);
        tracing::info!(
            kept = more,
            "placed buffer heaps: a card heap let go of had to be made again, one more stays (LARP_CARD_HEAPS_FIT)"
        );
    }
}

/// Whether a take of the card pool asks for a heap ahead (under the pool
/// lock: the cheap checks first).
fn should_prefill_card(one: bool, kind: Kind, pool: &Pool) -> bool {
    one && kind == Kind::Card
        && card_prefill_on()
        && crate::host::now_ms().saturating_sub(CARD_PREFILL_ASKED.load(Ordering::Relaxed)) >= CARD_PREFILL_EVERY_MS
        && card_needs_room(pool.growth, &pool.heaps, card_ready())
}

/// Asks the card heaps' thread for a heap ahead. It looks again, with the
/// card's figures sampled then, under the card pool's growth lock, so a
/// miss meanwhile waits for its heap instead of making one of its own.
fn request_card_growth(device: &ID3D12Device) {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<()>>> = OnceLock::new();
    let now = crate::host::now_ms();
    let last = CARD_PREFILL_ASKED.load(Ordering::Relaxed);
    if now.saturating_sub(last) < CARD_PREFILL_EVERY_MS
        || CARD_PREFILL_ASKED.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err()
    {
        return;
    }
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(1);
        let device = device.clone();
        let work = move || {
            while rx.recv().is_ok() {
                let mut made = false;
                while make_card_heap_ahead(&device) && card_fit() {
                    made = true;
                }
                if made {
                    // Small ones are used up within milliseconds as the title
                    // loads: the next may be asked for at once, or its own
                    // threads make them (one took 42 ms).
                    CARD_PREFILL_ASKED.store(0, Ordering::Relaxed);
                }
            }
        };
        std::thread::Builder::new().name("larp-card-heaps".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(());
    }
}

/// Makes one card heap if the room is low and the card can spare it: whether
/// it was made. The growth lock is held for this one only, so that a miss
/// never waits for all the small ones that make up what is wanted.
fn make_card_heap_ahead(device: &ID3D12Device) -> bool {
    let _growth = GROWTH[Kind::Card as usize].0.lock().unwrap_or_else(|e| e.into_inner());
    let size = heap_size_of(Kind::Card);
    let whole = if card_fit() { HEAP } else { size };
    let Some(ready) = card_prefill_size(
        crate::cardmem::fresh_figures(), whole, crate::cardmem::tight_budget(), card_held(),
    ) else {
        return false;
    };
    let needed = {
        let pool = pool(Kind::Card);
        card_needs_room(pool.growth, &pool.heaps, ready)
    };
    let heap = size.min(ready);
    if !needed || grow_of(device, Kind::Card, heap, 0).is_none() {
        return false;
    }
    let made = CARD_PREFILLED.fetch_add(1, Ordering::Relaxed) + 1;
    if made == 1 {
        tracing::info!(
            heap_mb = heap >> 20,
            "placed buffer heaps: a card heap was made ahead of a miss (the first; LARP_CARD_HEAP_PREFILL)"
        );
    }
    true
}

/// Runs `work` on the heaps' thread, for what makes a heap before it is
/// needed: its driver call then holds no thread that records a list.
/// `false` where it was not taken.
pub(crate) fn ahead(work: fn()) -> bool {
    use std::sync::{OnceLock, mpsc};
    static WORKER: OnceLock<Option<mpsc::SyncSender<fn()>>> = OnceLock::new();
    WORKER
        .get_or_init(|| {
            let (tx, rx) = mpsc::sync_channel::<fn()>(8);
            let run = move || {
                for work in rx {
                    work();
                }
            };
            std::thread::Builder::new().name("larp-heaps-ahead".into()).spawn(run).ok().map(|_| tx)
        })
        .as_ref()
        .is_some_and(|tx| tx.try_send(work).is_ok())
}

/// The next heap of tiles is made once fewer of the largest chunks fit.
const TILES_AHEAD: u64 = 4;
/// The same for ray tracing's, whose largest chunk is a whole heap: a slab of
/// structures (`crate::rt` `slab_size`). However much is free in heaps with a
/// tile in them, a slab finds no room there, and its heap was made by the
/// thread that asked for it, for up to 40 ms while playing.
const WHOLE_AHEAD: u64 = 2;
/// The least time between two looks at the room of the heaps of tiles.
const TILES_LOOK_MS: u64 = 50;
/// When the heaps of tiles were last looked at, by kind (fixed, geometry; and
/// those the CPU maps), and whether a heap was asked for and is not there yet.
static TILES_LOOKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static TILES_ASKED: [AtomicBool; 4] = [const { AtomicBool::new(false) }; 4];
/// The heaps of ray tracing's tiles kept with nothing in them: one, and
/// [`WHOLE_STAY`] where the next ones are made ahead ([`request_tiles`]).
static WHOLE_KEPT: AtomicUsize = AtomicUsize::new(1);
/// With two of these 4 MiB heaps kept, a card near its target made and let go
/// of one every two seconds in a quiet street.
const WHOLE_STAY: usize = 8;

/// The largest chunk taken of `kind`'s heaps and how many more of it are to
/// fit, for the kinds whose next heap is made ahead whatever the card has
/// left ([`tiles_ahead`]): they are small (4 and 32 MiB), and what is
/// streamed in needs them the moment they run out. Those the CPU maps are
/// made ahead while the card has room ([`mapped_room`]).
fn tile_chunk(kind: Kind) -> Option<(usize, u64, u64)> {
    match kind {
        Kind::CardTilesFixed => Some((0, FIXED_TILE_HEAP, WHOLE_AHEAD)),
        Kind::CardGeometryTiles => Some((1, crate::pieces::chunk_size(), TILES_AHEAD)),
        Kind::CardMapped => Some((2, MAPPED_CHUNK, MAPPED_AHEAD)),
        Kind::CardObjects => Some((3, OBJECTS_CHUNK, OBJECTS_AHEAD)),
        _ => None,
    }
}

/// Whether the card has room for one more heap of `heap` bytes that the CPU
/// maps: its target is kept with it, and it is not short of memory (`held`,
/// [`card_held`]).
fn mapped_room(figures: Option<crate::cardmem::Figures>, heap: u64, held: bool) -> bool {
    !held && figures.is_some_and(|f| f.budget != 0 && f.used.saturating_add(heap) <= f.target())
}

/// How many heaps of `kind` with nothing in them stay for the next pieces. Of
/// the small ones of the frame's buffers ([`card_fit`]) as many as make up a
/// large one. The sweep thins those out, but it does nothing without figures
/// to go by, nor on a large card with a small budget that is not used up.
fn spares_kept(kind: Kind) -> usize {
    if kind == Kind::Card && card_fit() {
        return CARD_KEPT_MOST;
    }
    spares_kept_with(kind, WHOLE_KEPT.load(Ordering::Relaxed), AMPLE_CARD.load(Ordering::Relaxed))
}

/// Whether the card has so much room that the small heaps' empties stay
/// ([`ample_card`]), looked at once a second.
static AMPLE_CARD: AtomicBool = AtomicBool::new(false);
/// What is left under the target before that starts, and once it runs.
const AMPLE_CARD_FROM: u64 = 1536 << 20;
const AMPLE_CARD_UNTIL: u64 = 1 << 30;

/// Whether to keep the small kinds' empty heaps (`was`: now), some 400 MiB of
/// them at the most: on a card with more than 12 GiB while more than that is
/// left under its target and it is not short of memory (`held`,
/// [`card_held`]).
fn ample_card(figures: Option<crate::cardmem::Figures>, was: bool, held: bool) -> bool {
    let least = if was { AMPLE_CARD_UNTIL } else { AMPLE_CARD_FROM };
    !held && figures.is_some_and(|f| f.budget > 12 << 30 && f.target().saturating_sub(f.used) >= least)
}

/// [`spares_kept`] with `whole` kept for ray tracing's slabs. A street full of
/// cars and people makes and lets go of structures all the time: standing
/// still, a heap was made every four seconds and another released, and each of
/// these calls can hold every thread that wants something of the driver. Where
/// the card has room for it (`ample`), what one moment leaves empty stays for
/// the next.
fn spares_kept_with(kind: Kind, whole: usize, ample: bool) -> usize {
    match kind {
        Kind::CardTilesFixed if ample => whole.max(24),
        Kind::CardTilesFixed => whole,
        Kind::CardGeometryTiles if ample => 3,
        Kind::CardMapped | Kind::CardObjects if ample => 16,
        Kind::CardMapped | Kind::CardObjects => 4,
        _ => 1,
    }
}

/// Whether `ahead` more chunks of `chunk` bytes would not fit.
fn tiles_short<H>(growth: Growth, heaps: &[Option<Heap<H>>], chunk: u64, ahead: u64) -> bool {
    if growth != Growth::Ready {
        return false;
    }
    let mut left = ahead;
    // The emptiest heaps are the last ones made, as a rule.
    for &n in heaps.iter().rev().flatten().filter(|h| h.free_bytes >= chunk).flat_map(|h| h.free.values()) {
        left = left.saturating_sub(n / chunk);
        if left == 0 {
            return false;
        }
    }
    true
}

/// Under the pool lock, after `len` bytes of `kind` were taken: whether to
/// ask for the next heap. Behind one of the largest chunks, and behind any
/// piece of a heap that had nothing in it (`opened`: one less for a slab), it
/// looks at once, as the next of them may be asked for in the same frame.
fn should_make_tiles_ahead(kind: Kind, pool: &Pool, len: u64, opened: bool) -> bool {
    let Some((i, chunk, ahead)) = tile_chunk(kind) else { return false };
    if TILES_ASKED[i].load(Ordering::Relaxed) {
        return false;
    }
    let now = crate::host::now_ms();
    let soon = now.saturating_sub(TILES_LOOKED[i].load(Ordering::Relaxed)) < TILES_LOOK_MS;
    if soon && len < chunk && !opened {
        return false;
    }
    TILES_LOOKED[i].store(now, Ordering::Relaxed);
    tiles_short(pool.growth, &pool.heaps, chunk, ahead)
}

fn request_tiles(kind: Kind) {
    let Some((i, ..)) = tile_chunk(kind) else { return };
    // A small card has better uses for a heap nothing is in.
    if crate::cardmem::tight_budget() || TILES_ASKED[i].swap(true, Ordering::Relaxed) {
        return;
    }
    if kind == Kind::CardTilesFixed {
        WHOLE_KEPT.store(WHOLE_STAY, Ordering::Relaxed);
    }
    let work: fn() = match i {
        0 => || tiles_ahead(Kind::CardTilesFixed),
        1 => || tiles_ahead(Kind::CardGeometryTiles),
        2 => || tiles_ahead(Kind::CardMapped),
        _ => || tiles_ahead(Kind::CardObjects),
    };
    if !ahead(work) {
        TILES_ASKED[i].store(false, Ordering::Relaxed);
    }
}

/// How many heaps to make at once for the first piece ever asked of a kind
/// that the CPU maps, where the card has room to keep them: what a busy scene
/// wants of them, while the title still loads and no frame waits.
fn mapped_early(kind: Kind) -> Option<usize> {
    let first = match kind {
        Kind::CardMapped => &MAPPED_EARLY[0],
        Kind::CardObjects => &MAPPED_EARLY[1],
        _ => return None,
    };
    (!first.swap(true, Ordering::Relaxed) && ample_card(crate::cardmem::sweep_figures(), false, card_held()))
        .then(|| spares_kept_with(kind, 0, true))
}

/// On the heaps' thread. A miss meanwhile waits for this heap instead of
/// making one of its own ([`take_or_grow`]); the lock is let go behind each
/// heap, so that it waits for one and not for all that are wanted.
fn tiles_ahead(kind: Kind) {
    let Some((i, chunk, ahead)) = tile_chunk(kind) else { return };
    if let Some(host) = crate::host::host() {
        let early = mapped_early(kind);
        for _ in 0..early.unwrap_or(ahead as usize) {
            if kind.mapped() && !mapped_room(crate::cardmem::sweep_figures(), heap_size_of(kind), card_held()) {
                break;
            }
            let _growth = GROWTH[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner());
            let short = early.is_some() || {
                let pool = pool(kind);
                tiles_short(pool.growth, &pool.heaps, chunk, ahead)
            };
            if !short || grow(&host.device, kind, 0).is_none() {
                break;
            }
        }
    }
    TILES_ASKED[i].store(false, Ordering::Relaxed);
}

/// `LARP_RT_HEAP_BORROW` (on by default, `0|off|false|no` turns it off): what
/// finds no room in ray tracing's heaps takes a piece of the general card heaps
/// where these have more than they need ([`borrow_fit`]), and the next heap is
/// still made ahead ([`tiles_ahead`]). To make it there and then, or to wait for
/// the heaps' thread, held a thread that records the title's structures for up
/// to 55 ms. Not on a small card, whose general heaps are to empty
/// ([`FIXED_TILE_HEAP`]).
fn borrows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_RT_HEAP_BORROW")) && !crate::cardmem::tight_budget()
}

/// Where `len` bytes are borrowed of the general card heaps: in the fullest one
/// with room that something lies in, as a structure's piece may stay for long
/// and an empty heap is to go back. With `opens` in an empty one too, if it is
/// small ([`SMALL_CARD_HEAP`]) and no other has room: of small heaps, nearly
/// all that is made ahead lies in empty ones. Nowhere if less than `reserve`
/// bytes or no piece for the largest buffer ([`MOST`]) were left to the
/// frame's own buffers ([`card_needs_room`]).
fn borrow_fit<H>(heaps: &[Option<Heap<H>>], len: u64, reserve: u64, opens: bool) -> Option<(usize, u64, u64)> {
    let (mut free, mut slots) = (0, 0);
    let mut best: Option<((bool, u64), usize, u64, u64)> = None;
    for (i, h) in heaps.iter().enumerate().filter_map(|(i, h)| Some((i, h.as_ref()?))) {
        free += h.free_bytes;
        slots += h.large_slots;
        let order = (h.empty(), h.free_bytes);
        if (!h.empty() || opens && h.size <= SMALL_CARD_HEAP)
            && best.is_none_or(|(least, ..)| order < least)
            && let Some((at, n)) = h.first_fit(len)
        {
            best = Some((order, i, at, n));
        }
    }
    let (_, i, at, n) = best?;
    (free - len >= reserve && slots > n / MOST - (n - len) / MOST).then_some((i, at, n))
}

/// A piece of the general card heaps for `kind`, if it borrows and they have it
/// to spare: with the kind it goes back to.
fn borrowed(kind: Kind, len: u64) -> Option<(Kind, ID3D12Heap, usize, u64)> {
    static BORROWED: AtomicU64 = AtomicU64::new(0);
    if kind != Kind::CardTilesFixed || !borrows() {
        return None;
    }
    let piece = {
        let mut pool = pool(Kind::Card);
        // One that cannot grow now needs all it has.
        if pool.growth != Growth::Ready {
            return None;
        }
        // (a card short of memory lets go of its empty ones)
        let (i, at, n) = borrow_fit(&pool.heaps, len, heap_size_of(Kind::Card), !card_held())?;
        let h = pool.heaps[i].as_mut()?;
        h.cut(at, n, len);
        (Kind::Card, h.heap.clone(), i, at)
    };
    let times = BORROWED.fetch_add(1, Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        tracing::info!(
            times,
            kb = len >> 10,
            "placed buffer heaps: ray tracing found no room in its own and took a piece of the general ones \
             (LARP_RT_HEAP_BORROW)"
        );
    }
    Some(piece)
}

fn trim_upload(empty: usize, since: Option<u64>, now: u64, limit: usize, newest: bool) -> bool {
    match limit {
        0 => true,
        UPLOAD_KEPT.. => false,
        1 => !newest || since.is_none_or(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
        _ => empty > 1 && !newest && since.is_some_and(|t| now.saturating_sub(t) >= UPLOAD_IDLE_MS),
    }
}

/// [`trim_upload`] for heaps of `heap` bytes, but for the spares that stay ([`upload_stay`]).
fn upload_goes(empty: usize, since: Option<u64>, now: u64, limit: usize, newest: bool, heap: u64) -> bool {
    (limit < UPLOAD_LIMIT || empty > upload_stay(limit, heap)) && trim_upload(empty, since, now, limit, newest)
}

/// Trim one cold spare per tick. Under moderate RAM pressure only the
/// newest warm spare survives, and under critical pressure none do.
/// Freeing a heap can enter the driver, so release after unlocking the table.
pub(crate) fn second() {
    crate::reflex::reports_second();
    if tracing::enabled!(tracing::Level::DEBUG) {
        let [
            placed_card_free_mb, placed_fixed_tiles_free_mb, placed_geometry_tiles_free_mb, placed_mapped_free_mb,
            placed_objects_free_mb,
        ] = card_free_mb();
        tracing::debug!(
            placed_card_free_mb,
            placed_fixed_tiles_free_mb,
            placed_geometry_tiles_free_mb,
            placed_mapped_free_mb,
            placed_objects_free_mb,
            "free space in placed buffer heaps (MiB)"
        );
    }
    let headroom = crate::pipeline::avail_memory_headroom();
    let was = low_ram();
    let ram = ram_pressure(was, headroom);
    LOW_RAM.store(ram, Ordering::Relaxed);
    if retrims_on_pressure(was, ram, headroom) {
        crate::drivercache::physical_pressure_rose();
    }
    if ram {
        crate::pager::reclaim_kept();
    }
    let ample = ample_card(crate::cardmem::sweep_figures(), AMPLE_CARD.load(Ordering::Relaxed), card_held());
    AMPLE_CARD.store(ample, Ordering::Relaxed);
    let video = crate::host::host().and_then(|h| h.video_memory());
    let unit = upload_unit();
    let room = if ram { headroom } else { upload_room(headroom, unit) };
    let limit = upload_spares(ram, room, video, UPLOAD_SPARES.load(Ordering::Relaxed));
    UPLOAD_SPARES.store(limit, Ordering::Relaxed);
    let shared_short = shared_short(video);
    SHARED_SHORT.store(shared_short, Ordering::Relaxed);
    // A full reaper can retry next second without making the presenting
    // thread free scratch arenas or up to 128 MiB of read buffers.
    if let Some(tx) = reaper() {
        let _ = tx.try_send(ReleaseWork::TrimIdle);
    } else {
        crate::detile_gpu::trim_idle();
    }
    let pressure = limit < UPLOAD_LIMIT;
    if !pressure && !crate::perf_flags::upload_heap_retain() {
        return;
    }
    let now = crate::host::now_ms();
    let defer = defers(ram, shared_short) && reaper().is_some();
    let mut retired = Vec::new();
    {
        let mut pool = pool(Kind::Upload);
        let empties = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            h.as_ref().filter(|h| h.empty()).map(|h| (i, h.empty_since))
        });
        let empty = empties.clone().count();
        let newest = empties.max_by_key(|&(_, since)| since).map(|(i, _)| i);
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|h| {
                h.empty() && upload_goes(empty, h.empty_since, now, limit, newest == Some(i), unit)
            }) {
                if defer {
                    *slot = slot.take().and_then(|heap| defer_heap(Kind::Upload, heap));
                } else if let Some(heap) = slot.take() {
                    retired.push((Kind::Upload, heap));
                }
                if !pressure {
                    break;
                }
            }
        }
    }
    if !retired.is_empty() {
        retire_heaps(retired);
    }
}

// Charge the entire batch, including the one in the driver, until destruction
// finishes. A queue slot alone can hold several 128 MiB heaps.
const MAX_DEFERRED_BYTES: u64 = 256 << 20;
static PENDING_RELEASE: AtomicU64 = AtomicU64::new(0);

struct DeferredBytes<'a> {
    pending: &'a AtomicU64,
    bytes: u64,
}

/// Only video memory running short refuses: little RAM is no reason to
/// destroy a heap on the calling thread.
fn reserve_release(
    pending: &AtomicU64,
    bytes: u64,
    shared_short: bool,
    card: Option<crate::cardmem::Figures>,
) -> Option<DeferredBytes<'_>> {
    if shared_short || card.is_some_and(|f| f.budget != 0 && f.used >= f.target()) {
        return None;
    }
    reserve_bytes(pending, bytes, false)
}

// An individual detached allocation can exceed the queue budget. Accept
// one only when idle, with no more work admitted until its drop finishes.
fn reserve_bytes(pending: &AtomicU64, bytes: u64, single: bool) -> Option<DeferredBytes<'_>> {
    pending.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
        used.checked_add(bytes).filter(|&total| total <= MAX_DEFERRED_BYTES || (single && used == 0))
    }).ok()?;
    Some(DeferredBytes { pending, bytes })
}

impl Drop for DeferredBytes<'_> {
    fn drop(&mut self) {
        self.pending.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct ReleaseBatch {
    heaps: Vec<(Kind, Heap)>,
    reservation: Option<DeferredBytes<'static>>,
}

impl Drop for ReleaseBatch {
    fn drop(&mut self) {
        for (kind, heap) in self.heaps.drain(..) {
            release(kind, Some(heap));
        }
        // The reservation drops after every driver release, including on
        // worker startup failure, queue overflow or disconnection.
    }
}

/// WDDM destruction can block a translator for tens of milliseconds. Defer
/// only while there is headroom. Every fallback drops the batch off-lock.
fn retire_heaps(heaps: Vec<(Kind, Heap)>) {
    let bytes = heaps.iter().map(|(_, heap)| heap.size).sum();
    let reservation =
        reserve_release(&PENDING_RELEASE, bytes, SHARED_SHORT.load(Ordering::Relaxed), crate::cardmem::figures());
    let batch = ReleaseBatch { heaps, reservation };
    if batch.reservation.is_none() {
        return;
    }
    if let Some(tx) = reaper() {
        let _ = tx.try_send(ReleaseWork::Heaps(batch));
    }
}

/// Offers a heap in the PC's memory to the release thread without waiting, and
/// gives it back where that has no room. Called with the pool's lock held,
/// once [`reaper`] has started: nothing is destroyed here. The card's state
/// does not matter to such a heap.
fn defer_heap(kind: Kind, heap: Heap) -> Option<Heap> {
    debug_assert!(!kind.on_card());
    let Some(tx) = reaper() else { return Some(heap) };
    let Some(reservation) = reserve_release(&PENDING_RELEASE, heap.size, false, None) else { return Some(heap) };
    let batch = ReleaseBatch { heaps: vec![(kind, heap)], reservation: Some(reservation) };
    use std::sync::mpsc::TrySendError::{Disconnected, Full};
    match tx.try_send(ReleaseWork::Heaps(batch)) {
        Ok(()) => None,
        Err(Full(ReleaseWork::Heaps(mut back)) | Disconnected(ReleaseWork::Heaps(mut back))) => {
            back.heaps.pop().map(|(_, heap)| heap)
        }
        Err(_) => None,
    }
}

/// Offer independent, fence-complete backing after releasing the pool
/// lock. A refusal drops only this allocation on the caller. The worker
/// holds the byte reservation through the final driver release.
pub(crate) fn release_later<T: Send + 'static>(item: T, bytes: u64) {
    let Some(tx) = reaper() else { return };
    let Some(charge) = reserve_bytes(&PENDING_RELEASE, bytes, true) else { return };
    let _ = tx.try_send(ReleaseWork::Backing(Box::new(item), charge));
}

enum ReleaseWork {
    Heaps(ReleaseBatch),
    Backing(Box<dyn Send>, DeferredBytes<'static>),
    TrimIdle,
    TrimCard { kind: Kind, idle_ms: u64, keep: usize },
}

static REAPER: std::sync::OnceLock<Option<std::sync::mpsc::SyncSender<ReleaseWork>>> = std::sync::OnceLock::new();

fn reaper() -> Option<&'static std::sync::mpsc::SyncSender<ReleaseWork>> {
    use std::sync::mpsc;
    const REAPER_QUEUE: usize = 256;
    REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(REAPER_QUEUE);
        std::thread::Builder::new().name("larp-heap-release".into()).spawn(move || {
            // SAFETY: lowers only this background reaper thread's priority so
            // WDDM teardown never preempts title or list-translator threads.
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for work in rx {
                let _zone = larp_tracy::zone!("heap release: one let go");
                match work {
                    ReleaseWork::Heaps(batch) => drop(batch),
                    ReleaseWork::Backing(item, charge) => {
                        drop(item);
                        drop(charge);
                    }
                    ReleaseWork::TrimIdle => {
                        crate::detile_gpu::trim_idle();
                        crate::mips::trim_idle_read_pool();
                    }
                    ReleaseWork::TrimCard { kind, idle_ms, keep } => {
                        // One a sweep, and what was kept for a card with room
                        // at once when it has none left.
                        let small = kind != Kind::Card || card_fit();
                        let most = if idle_ms < SURPLUS_IDLE_MS && small { 8 } else { 1 };
                        for _ in 0..most {
                            let Some(spare) = take_spare(kind, crate::host::now_ms(), idle_ms, keep) else { break };
                            if kind == Kind::Card {
                                CARD_LET_GO.store(crate::host::now_ms().max(1), Ordering::Relaxed);
                            }
                            release(kind, Some(spare));
                        }
                    }
                }
            }
        }).ok().map(|_| tx)
    }).as_ref()
}

/// A piece of `len` bytes of a heap of `kind`: the kind it is of (`kind`, or
/// the one it was [`borrowed`] from), the heap, its number and the offset.
/// Taken from the fullest heap with a free piece that long (module comment,
/// "Heaps go back"), first fit within it; a heap is made when none has room.
///
/// `POOLS` protects the table only: the heap is made outside the pool lock, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Only misses serialize, and only within the same kind.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(Kind, ID3D12Heap, usize, u64)> {
    let one = crate::perf_flags::heap_grow_one();
    // Some(None) is a refusal, not a request for more space.
    let available = || {
        let mut pool = pool(kind);
        if let Some((i, at, n)) = fullest_fit(&pool.heaps, len)
            && let Some(h) = pool.heaps[i].as_mut()
        {
            let opened = h.empty();
            h.cut(at, n, len);
            let result = (kind, h.heap.clone(), i, at);
            // Trigger background upload refill for any allocation size so small
            // command-list scratch chunks cannot drain the pool to zero and hit
            // a synchronous 128 MiB CreateHeap stall on a translator thread.
            let ahead = should_prefill_upload(one, kind, &pool)
                || should_prefill_card(one, kind, &pool)
                || one && should_make_tiles_ahead(kind, &pool, len, opened);
            return Some(Some((result, ahead)));
        }
        let growth = pool.growth;
        drop(pool);
        if let Some(piece) = borrowed(kind, len) {
            return Some(Some((piece, one)));
        }
        (growth != Growth::Ready && !growth.allowed(crate::host::now_ms())).then_some(None)
    };
    let make = || {
        let (heap, number, at) = grow(device, kind, len)?;
        // A miss on the card pool made its heap here: the next one is made
        // ahead if the room runs low again (the thread looks). As for tiles,
        // of which there was none ahead.
        let ahead = one
            && (kind == Kind::Upload && heap_size_of(kind) - len < 2 * MOST
                || kind == Kind::Card && card_prefill_on()
                || tile_chunk(kind).is_some());
        Some(((kind, heap, number, at), ahead))
    };
    // For what the CPU maps, no heap is made here nor waited for: the taker has
    // a way of its own, and the next one finds the heap asked for now.
    let taken = if kind.mapped() { available().flatten() } else { take_or_grow(kind, one, len, available, make) };
    let Some((piece, ahead)) = taken else {
        if one && kind.mapped() {
            request_tiles(kind);
        }
        return None;
    };
    if ahead {
        match kind {
            Kind::Upload if upload_growth_allowed() => request_growth(device),
            Kind::Card => request_card_growth(device),
            _ => request_tiles(kind),
        }
    }
    Some(piece)
}

fn take_or_grow<T>(
    kind: Kind,
    one: bool,
    len: u64,
    available: impl Fn() -> Option<Option<T>>,
    make: impl FnOnce() -> Option<T>,
) -> Option<T> {
    if !one {
        available().unwrap_or_else(make)
    } else if kind == Kind::Upload {
        UPLOAD_GROWTH.get_or_grow(UPLOAD_WAIT, len, available, make)
    } else {
        available().unwrap_or_else(|| {
            let _growth = {
                let _wait = larp_tracy::zone!("placed buffer heaps: wait for one being made");
                GROWTH[kind as usize].0.lock().unwrap_or_else(|e| e.into_inner())
            };
            available().unwrap_or_else(make)
        })
    }
}

// DRED can report released heaps alongside live ones. Pool slots are reused,
// so give each named heap a generation shared across all kinds and devices.
fn heap_name(kind: Kind, size: u64) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let generation = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("placed buffer heap {kind:?} gen={generation} bytes={size}")
}

/// A heap that took the system so long is said in the log: at 60 fps half a
/// frame.
const SLOW_HEAP_US: u64 = 8_000;

/// What `make` returns, which makes a heap of `bytes`: `what`, for the log.
/// Counted for the line of a long frame (`crate::host::HITCH_HEAPS`), as the
/// others' allocations wait for the system meanwhile. One that waited behind
/// another is slow too, and is said right behind it.
pub(crate) fn timed<T>(what: &str, bytes: u64, make: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let made = make();
    note_made(what, bytes, started.elapsed().as_micros() as u64);
    made
}

pub(crate) fn note_made(what: &str, bytes: u64, us: u64) {
    crate::host::note_hitch_us(crate::host::HITCH_HEAPS, us);
    if us >= SLOW_HEAP_US {
        tracing::info!(
            ms = format_args!("{:.1}", us as f64 / 1e3),
            mb = bytes >> 20,
            thread = std::thread::current().name().unwrap_or("of the title"),
            "slow creation of a heap: {what}"
        );
    }
}

fn grow(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    if kind == Kind::CardTilesFixed && let Some(piece) = lend(len) {
        return Some(piece);
    }
    grow_of(device, kind, heap_size_of(kind), len)
}

/// `LARP_RT_HEAP_LEND` (off by default, `1|on|true|yes` turns it on): where
/// geometry's heaps have more chunks free than the next ones it streams in need
/// ([`LEND_PAST`]), one of them serves as ray tracing's next heap, which is as
/// large. No driver call, and no more of the card's memory: geometry's chunks
/// never move, so behind a crowded street hundreds of megabytes lie free
/// between them, while ray tracing made heap after heap.
///
/// What was one's is the other's by the rule under which either's heap may be
/// released: only free pieces are lent and go back, which no submission uses
/// and no tile is mapped to (module comment).
fn lends() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_RT_HEAP_LEND")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    }) && crate::pieces::chunk_size() == FIXED_TILE_HEAP
}

/// The chunks geometry keeps free for itself: twice what has its own next heap
/// made ([`TILES_AHEAD`]).
const LEND_PAST: u64 = 2 * TILES_AHEAD;
/// Chunks lent now.
static LENT: AtomicU64 = AtomicU64::new(0);

/// The bytes of geometry's heaps lent to ray tracing's, for the log.
pub(crate) fn lent_bytes() -> u64 {
    LENT.load(Ordering::Relaxed) * FIXED_TILE_HEAP
}

/// The chunk of geometry's heaps to lend, if they can spare one: of the fullest
/// with one free, so that the others may still empty.
fn chunk_to_lend<H>(heaps: &[Option<Heap<H>>]) -> Option<(usize, u64, u64)> {
    let free: u64 = heaps.iter().flatten().map(|h| h.free_bytes / FIXED_TILE_HEAP).sum();
    if free > LEND_PAST { fullest_fit(heaps, FIXED_TILE_HEAP) } else { None }
}

/// A chunk of geometry's as a heap for ray tracing's tiles, its first `len`
/// bytes taken: as [`grow_of`].
fn lend(len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    if !lends() || len > FIXED_TILE_HEAP {
        return None;
    }
    let (heap, parent, base) = {
        let mut pool = pool(Kind::CardGeometryTiles);
        let (i, at, n) = chunk_to_lend(&pool.heaps)?;
        let h = pool.heaps[i].as_mut()?;
        h.cut(at, n, FIXED_TILE_HEAP);
        (h.heap.clone(), i, at)
    };
    LENT.fetch_add(1, Ordering::Relaxed);
    let made = lent_heap(heap.clone(), parent, base, len);
    let number = install(&mut pool(Kind::CardTilesFixed).heaps, made);
    Some((heap, number, base))
}

fn lent_heap<H>(heap: H, parent: usize, base: u64, len: u64) -> Heap<H> {
    let free_bytes = FIXED_TILE_HEAP - len;
    Heap {
        _mapped: None,
        heap,
        size: FIXED_TILE_HEAP,
        free: (free_bytes > 0).then_some((base + len, free_bytes)).into_iter().collect(),
        free_bytes,
        large_slots: free_bytes / MOST,
        empty_since: (len == 0).then(crate::host::now_ms),
        lent: Some((parent, base)),
    }
}

/// Gives a lent chunk back to geometry's heaps; any other heap is still to be
/// released. No pool may be locked.
fn lent_back(h: Heap) -> Option<Heap> {
    let Some((parent, base)) = h.lent else { return Some(h) };
    // (geometry's heap may go with it: not while this holds a reference)
    drop(h);
    LENT.fetch_sub(1, Ordering::Relaxed);
    put_back(Kind::CardGeometryTiles, parent, base, FIXED_TILE_HEAP);
    None
}

/// Puts a heap in the table: its number.
fn install<H>(heaps: &mut Vec<Option<Heap<H>>>, made: Heap<H>) -> usize {
    match heaps.iter().position(Option::is_none) {
        Some(i) => {
            heaps[i] = Some(made);
            i
        }
        None => {
            heaps.push(Some(made));
            heaps.len() - 1
        }
    }
}

// A zero reservation installs a whole spare. Failure to make a speculative
// heap must never blacklist normal allocations.
fn grow_of(device: &ID3D12Device, kind: Kind, size: u64, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let free_bytes = size.checked_sub(len)?;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card | Kind::CardTilesFixed | Kind::CardGeometryTiles => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::CardMapped | Kind::CardObjects => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() }
            }
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let _driver = match kind {
        Kind::CardTilesFixed => larp_tracy::zone!("driver: a heap made (ray tracing's tiles)"),
        Kind::CardGeometryTiles => larp_tracy::zone!("driver: a heap made (geometry's tiles)"),
        Kind::Card => larp_tracy::zone!("driver: a heap made (the card's buffers)"),
        Kind::CardMapped | Kind::CardObjects => larp_tracy::zone!("driver: a heap made (the card's, the CPU maps)"),
        Kind::Upload | Kind::ReadBack | Kind::Shared => larp_tracy::zone!("driver: a heap made"),
    };
    let made = timed(kind.what(len == 0), size, || create_heap(device, desc, unzeroed(kind)));
    let error = made.as_ref().err().map(|e| e.code());
    let Ok(heap) = made else {
        if len == 0 {
            return None;
        }
        let mut pool = pool(kind);
        let previous = pool.growth;
        pool.growth = previous.failed(error, crate::host::now_ms());
        let state = pool.growth;
        drop(pool);
        if previous == Growth::Ready || (previous != state && state == Growth::Unsupported) {
            tracing::warn!(kind = kind as usize, ?error, ?state, "heap growth failed, falling back to committed buffers");
        }
        return None;
    };
    crate::made::at("heap of placed buffers", size);
    if kind == Kind::Card && card_fit() {
        card_heap_made();
    }
    crate::hostmem::heap_of_pieces(kind.place(), size);
    crate::host::name(&heap, || heap_name(kind, size));
    let mapped = if kind.mapped() {
        // As the buffers of their own that these pieces stand for.
        crate::residency::set_heap(device, &heap, crate::residency::Priority::Elevated);
        map_whole(device, &heap, size)
    } else {
        None
    };
    let mut free = BTreeMap::new();
    if free_bytes > 0 {
        free.insert(len, free_bytes);
    }
    let made = Heap {
        _mapped: mapped, heap: heap.clone(), size, free, free_bytes, large_slots: free_bytes / MOST,
        empty_since: (len == 0).then(crate::host::now_ms),
        lent: None,
    };
    let mut pool = pool(kind);
    // Returns or a pressure sweep can race a speculative CreateHeap.
    if len == 0 && match kind {
        Kind::Upload => !upload_growth_allowed()
            || pool.heaps.iter().flatten().filter(|h| h.empty()).count() >= UPLOAD_SPARES.load(Ordering::Relaxed),
        // (a small one that came too late stays as a spare)
        Kind::Card => card_held() || (!card_fit() && !card_needs_room(pool.growth, &pool.heaps, size)),
        _ => kind.mapped() && card_held(),
    } {
        drop(pool);
        release(kind, Some(made));
        return None;
    }
    if len != 0 && matches!(pool.growth, Growth::RetryAfter(_)) {
        pool.growth = Growth::Ready;
    }
    let number = install(&mut pool.heaps, made);
    Some((heap, number, 0))
}

/// `LARP_PC_HEAPS_QUICK` (on by default, `0` or `off` turns it off): heaps of
/// the PC's memory that take less time to make, for other threads' textures
/// and heaps wait meanwhile. [`Kind::Shared`]'s are small ([`SHARED_HEAP`]),
/// and none is zeroed ([`unzeroed`]).
fn quick_pc_heaps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_PC_HEAPS_QUICK", "the PC's buffer heaps not zeroed, ray tracing's small")
}

/// Whoever takes a piece expects old bytes in it (module comment), so the
/// system need not zero the PC's memory for a heap. Made again and again, one
/// of 64 MiB took 5.5 and 15.9 ms zeroed (two runs), and 1.3 and 1.8 not
/// zeroed. For the card's memory it made no difference.
fn unzeroed(kind: Kind) -> D3D12_HEAP_FLAGS {
    if !kind.on_card() && quick_pc_heaps() { D3D12_HEAP_FLAG_CREATE_NOT_ZEROED } else { D3D12_HEAP_FLAG_NONE }
}

/// The heap of `desc`, without `extra` flags where the system does not know them.
fn create_heap(device: &ID3D12Device, mut desc: D3D12_HEAP_DESC, extra: D3D12_HEAP_FLAGS) -> windows::core::Result<ID3D12Heap> {
    let make = |desc: &D3D12_HEAP_DESC| {
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe { device.CreateHeap(desc, &mut heap) }?;
        heap.ok_or_else(windows::core::Error::empty)
    };
    let plain = desc.Flags;
    desc.Flags |= extra;
    make(&desc).or_else(|e| {
        if extra == D3D12_HEAP_FLAG_NONE || e.code() != windows::Win32::Foundation::E_INVALIDARG {
            return Err(e);
        }
        desc.Flags = plain;
        make(&desc)
    })
}

/// A buffer over the whole of `heap`, mapped as long as the heap lives: the
/// mapping of a piece then never is the heap's first one, which the thread
/// that takes the piece would wait for.
fn map_whole(device: &ID3D12Device, heap: &ID3D12Heap, size: u64) -> Option<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: a heap of ours. Nothing reads or writes this buffer, so the
    // pieces' own may lie over it.
    unsafe {
        device
            .CreatePlacedResource(
                heap, 0, &buffer_desc(size, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COMMON, None, &mut made,
            )
            .ok()?;
        made.as_ref()?.Map(0, None, Some(&mut data)).ok()?;
    }
    made
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: Kind, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    GIVEN.0.fetch_add(1, Ordering::Relaxed);
}

// At moderate pressure keep the newly emptied heap in preference to a
// colder spare. A burst ending just before the sweep still gets reused.
fn retire_on_return(limit: usize, returned: usize, mut others: impl Iterator<Item = usize>) -> Option<usize> {
    match limit {
        0 => Some(returned),
        1 => others.next(),
        _ => others.nth(limit - 1).map(|_| returned),
    }
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare ([`spares_kept`];
/// module comment, "Heaps go back").
fn put_back(kind: Kind, heap: usize, at: u64, len: u64) {
    let retain = kind == Kind::Upload && crate::perf_flags::upload_heap_retain();
    let (released, span) = 'locked: {
        let mut pool = pool(kind);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        let span = h.give_back(at, len);
        if !h.empty() {
            break 'locked (None, span);
        }
        if kind.on_card() || kind == Kind::Upload {
            h.empty_since = Some(crate::host::now_ms());
        }
        // A lent chunk waits in geometry's heaps for whoever needs it next.
        let lent = h.lent.is_some();
        let mut others = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
            (i != heap && h.as_ref().is_some_and(Heap::empty)).then_some(i)
        });
        let limit = UPLOAD_SPARES.load(Ordering::Relaxed);
        let retire = if lent {
            Some(heap)
        } else if kind == Kind::Upload && (retain || limit < UPLOAD_LIMIT) {
            if defers(low_ram(), SHARED_SHORT.load(Ordering::Relaxed)) && limit < UPLOAD_LIMIT {
                None // The next sweep offers it, within the second.
            } else {
                retire_on_return(limit, heap, others)
            }
        } else {
            others.nth(spares_kept(kind) - 1).map(|_| heap)
        };
        // A heap that goes leaves nothing for a waiter.
        let span = if retire == Some(heap) { 0 } else { span };
        (retire.and_then(|i| pool.heaps[i].take()), span)
    };
    // Whoever waits for a heap being made may fit here now.
    // Adapted from Vodka Continued 975d9130 (Ibn-batutta, GPL-3.0-or-later).
    if kind == Kind::Upload && span != 0 {
        UPLOAD_GROWTH.returned(span);
    }
    // The pool lock is gone before either deferred or immediate destruction.
    if let Some(heap) = released.and_then(lent_back) {
        retire_heaps(vec![(kind, heap)]);
    }
}

fn release(kind: Kind, released: Option<Heap>) {
    if let Some(h) = released.and_then(lent_back) {
        let size = h.size;
        {
            let _driver = larp_tracy::zone!("driver: a heap let go of");
            drop(h);
        }
        crate::hostmem::heap_of_pieces_gone(kind.place(), size);
        RELEASED.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CardTrim {
    Surplus,
    Pressure(u64),
}

/// The card heaps' sweep for figures `f`. Past the budget, and while the card
/// recovers from a spill (`crate::cardmem::recovering`) even once
/// back under it, a spare empty for one sweep goes: what the system moved to
/// the PC's memory needs that room to come back.
fn card_trim(f: crate::cardmem::Figures, tight: bool, recovering: bool, level: u32) -> Option<CardTrim> {
    if f.over_budget() || (recovering && f.budget != 0) {
        Some(CardTrim::Pressure(OVER_BUDGET_IDLE_MS))
    } else if f.budget != 0 && (level >= 1 || ((tight || crate::texheap::compact_budget(f.budget)) && f.used >= f.target())) {
        Some(CardTrim::Pressure(SPARE_IDLE_MS))
    } else if !tight && f.budget != 0 {
        Some(CardTrim::Surplus)
    } else {
        None
    }
}

// Adapted from hodenbaer's VODKA #1541. A pool that cannot grow may
// still be able to serve the next allocation from its spare.
fn trim_card_spare(growth: Growth, empty: bool, empty_since: Option<u64>, now: u64, idle_ms: u64) -> bool {
    empty && growth.allowed(now) && empty_since.is_some_and(|since| now.saturating_sub(since) >= idle_ms)
}

// Under normal load remove only surplus spares, oldest first. Keep the
// decision and the removal under the same lock as allocation and return.
fn take_spare(kind: Kind, now: u64, idle_ms: u64, keep: usize) -> Option<Heap> {
    let mut pool = pool(kind);
    let growth = pool.growth;
    take_cold_spare(&mut pool.heaps, growth, now, idle_ms, keep)
}

fn take_cold_spare<H>(
    heaps: &mut [Option<Heap<H>>], growth: Growth, now: u64, idle_ms: u64, keep: usize,
) -> Option<Heap<H>> {
    if keep != 0 && heaps.iter().flatten().filter(|h| h.empty()).nth(keep).is_none() {
        return None;
    }
    heaps.iter_mut()
        .filter(|h| h.as_ref().is_some_and(|h| trim_card_spare(growth, h.empty(), h.empty_since, now, idle_ms)))
        .min_by_key(|h| h.as_ref().and_then(|h| h.empty_since))
        .and_then(Option::take)
}

/// Releases cold, fully empty DEFAULT heaps. Under pressure even the last spare can go.
/// The pool lock covers the age check and removal, so a racing allocation
/// either gets the heap and clears its age or searches for another one.
pub(crate) fn trim_idle_card_spare() {
    let Some(f) = crate::cardmem::figures() else { return };
    let room = card_prefill_room(Some(f), HEAP, crate::cardmem::tight_budget());
    CARD_READY.store(if room { HEAP } else { SMALL_CARD_HEAP }, Ordering::Relaxed);
    let idle_ms = match card_trim(f, crate::cardmem::tight_budget(), crate::cardmem::recovering(), crate::cardmem::pressure_level()) {
        None => return,
        Some(CardTrim::Surplus) => {
            // This sweep runs under the submission lock. Let the reaper
            // check the pool and release any surplus without blocking it.
            if let Some(tx) = reaper() {
                let ample = AMPLE_CARD.load(Ordering::Relaxed);
                let (idle_ms, keep) =
                    if card_fit() { (CARD_IDLE_MS, card_kept(room || ample)) } else { (SURPLUS_IDLE_MS, 1) };
                let _ = tx.try_send(ReleaseWork::TrimCard { kind: Kind::Card, idle_ms, keep });
                if !ample {
                    for kind in CARD_KINDS.into_iter().filter(|&k| k != Kind::Card) {
                        let _ = tx.try_send(ReleaseWork::TrimCard { kind, idle_ms: SURPLUS_IDLE_MS, keep: spares_kept(kind) });
                    }
                }
            }
            return;
        }
        Some(CardTrim::Pressure(idle_ms)) => idle_ms,
    };
    // Queue the cold check itself. A refused offer leaves the spare in
    // the pool, available for reuse or a later sweep. The worker rechecks
    // age and growth under the pool lock and releases after unlocking.
    let Some(tx) = reaper() else { return };
    let small = usize::from(!crate::cardmem::tight_budget());
    for kind in CARD_KINDS {
        // A spare for tiles is 4 or 32 MiB: on a card of 10 GB and more it
        // stays, for what is streamed in next ([`tiles_ahead`]). So does one
        // of the small ones of the frame's buffers: none is made ahead now.
        let keep = match kind {
            Kind::Card if card_fit() => small,
            Kind::Card | Kind::CardMapped | Kind::CardObjects => 0,
            _ => small * spares_kept(kind),
        };
        let _ = tx.try_send(ReleaseWork::TrimCard { kind, idle_ms, keep });
    }
}

#[cfg(test)]
mod tests;

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            let back = GiveBack { kind: piece.kind, heap: piece.heap, at: piece.at, len: piece.len };
            if piece.kind.mapped() {
                crate::host::retire(back);
            } else {
                drop(back);
            }
        }
        left
    }
}

/// A piece no buffer lies in any more, free for the next when dropped. One
/// that the CPU maps on the card waits for the submissions running as its
/// buffer went (`crate::host::retire`): the CPU writes the next buffer's bytes
/// there at once, and the title's objects go while the card may still read
/// them. An upload buffer's holder keeps it until its lists have landed, and
/// any other piece is next written by a later submission.
struct GiveBack {
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

impl Drop for GiveBack {
    fn drop(&mut self) {
        give(self.kind, self.heap, self.at, self.len);
    }
}

/// Only structure slabs opt into this route. A scratch buffer or title
/// block of exactly the same size still belongs to the general card heaps.
/// An own slab has a single long-lived occupant, even if exactly 4 MiB:
/// `None`, a committed buffer, on a card under [`SMALL_CARD`], where it would
/// keep a heap from going back. Elsewhere it lies in the general heaps, which
/// have the room: a commitment is a call into the graphics kernel, 20 to 56 ms
/// of a recording thread each while the city streams in.
pub(crate) fn rt_slab_kind(size: u64, own: bool) -> Option<Kind> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let enabled = *ENABLED.get_or_init(|| {
        !std::env::var("LARP_RT_SLAB_HEAPS").is_ok_and(|v| v.trim() == "0")
    });
    slab_kind(size, own, enabled, heap_size() <= SMALL_CARD_HEAP)
}

fn slab_kind(size: u64, own: bool, enabled: bool, small: bool) -> Option<Kind> {
    if !enabled {
        Some(Kind::Card)
    } else if own {
        (!small).then_some(Kind::Card)
    } else if size == FIXED_TILE_HEAP {
        Some(fixed_kind(Kind::Card, crate::hostmem::Pool::RayTracing, size))
    } else {
        Some(Kind::Card)
    }
}

fn buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let _zone = larp_tracy::zone!("host buffer: made");
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (kind, heap, number, at) = take(device, kind, len)?;
    let desc = buffer_desc(size.max(1), flags);
    let mut made: Option<ID3D12Resource> = None;
    let _driver = larp_tracy::zone!("driver: a buffer placed");
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        put_back(kind, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // Piece::release unconditionally reverses both charges, even if the
    // driver refuses the private data and we immediately undo the placement.
    crate::hostmem::piece(pool, kind.place(), len);
    PLACED.0.fetch_add(1, Ordering::Relaxed);
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // PR #219: destroy the unpublished buffer before releasing the
        // piece for reuse. The caller can now use its committed fallback.
        drop(buffer);
        drop(unknown);
        return None;
    }
    Some(buffer)
}

/// A heap range charged to its pool until dropped. A sparse resource keeps it until
/// its tiles are unmapped. A list's indirect budget instead owns it alongside a
/// placed buffer and drops the buffer first. In either case the range must outlive
/// every submission that can reach it.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (kind, heap, number, at) = take(device, fixed_kind(kind, pool, len), len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// The kind a chunk of `len` bytes for `pool` asked of `kind` is taken from: the card's
/// chunks of ray tracing (the structures' and positions' pool's, `crate::sparse`, which never
/// move) go to heaps of their own of [`FIXED_TILE_HEAP`] (LarpCity #5692, `15e0c686`).
/// Streamed geometry has a separate pool for its larger chunks.
fn fixed_kind(kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Kind {
    fixed_kind_with(kind, pool, len, crate::pieces::chunk_size)
}

fn fixed_kind_with(kind: Kind, pool: crate::hostmem::Pool, len: u64, geometry_chunk: impl FnOnce() -> u64) -> Kind {
    match kind {
        Kind::Card if matches!(pool, crate::hostmem::Pool::RayTracing) && len <= FIXED_TILE_HEAP => {
            Kind::CardTilesFixed
        }
        Kind::Card if matches!(pool, crate::hostmem::Pool::Geometry) && len == geometry_chunk() => {
            Kind::CardGeometryTiles
        }
        kind => kind,
    }
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = POOLS.iter().map(|CacheLine(p)| {
        p.lock().unwrap_or_else(|e| e.into_inner()).heaps.iter().flatten().count() as u64
    }).sum();
    [
        PLACED.0.load(Ordering::Relaxed),
        GIVEN.0.load(Ordering::Relaxed),
        0, // Legacy lost-piece count. Failed attachments now return the piece.
        heaps,
        RELEASED.0.load(Ordering::Relaxed),
    ]
}
