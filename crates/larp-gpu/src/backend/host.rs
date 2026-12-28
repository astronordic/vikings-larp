//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own ([`late`]);
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::askwhy::{Ask, Who};
use crate::hostmem::Pool;

mod cardwait;
mod completion_reaper;
mod slow_submit;
mod sweepfree;
pub(crate) mod sendprep;
mod submit_batch;
mod submit_workers;
mod upload_prelude;
pub(crate) mod vblanks;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// Cached CPU descriptor slots per recording thread for RTVs and DSVs.
/// Sized well above `TARGET_SLOTS` (8) so hot frame targets stay resident and
/// an 8-MRT draw can never evict an earlier RTV from the same `OMSetRenderTargets`.
const RTV_CACHE_SLOTS: usize = 64;
const DSV_CACHE_SLOTS: usize = 32;
/// Minimum age (in calls) before a cached slot may be evicted: strictly above
/// `TARGET_SLOTS` so even a wrapped ring or mid-draw epoch invalidation cannot
/// overwrite a handle already returned for the current `OMSetRenderTargets`.
const RTV_PIN_WINDOW: u64 = 16;
const DSV_PIN_WINDOW: u64 = 4;

/// Monotonic invalidation epoch for per-thread [`TargetViews`] caches.
/// Incremented when a host texture (`HostTexture::drop`), raw target resource
/// or swap-chain back buffer (`ResizeBuffers`) is released so a
/// reused COM pointer can never match a stale cached descriptor.
static TARGET_VIEW_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Draws per presented frame over the last second of the frame report
/// (the figure the log prints as `draws/frame`); 0 before the first report.
static RECENT_DRAWS_PER_FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`RECENT_DRAWS_PER_FRAME`]: a menu or loading screen draws tens, the
/// world thousands (`pipeline::make` keeps every pipeline worker until then).
pub(crate) fn recent_draws_per_frame() -> u64 {
    RECENT_DRAWS_PER_FRAME.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
pub(crate) fn invalidate_target_views() {
    TARGET_VIEW_EPOCH.fetch_add(1, Ordering::Release);
}

type RtvKey = (usize, Option<[u32; 6]>);
type DsvKey = (usize, Option<[u32; 6]>);

/// Deterministic key for a `D3D12_RENDER_TARGET_VIEW_DESC`, reading only the
/// active union member for its `ViewDimension` (zero uninitialized padding).
fn rtv_desc_key(d: &D3D12_RENDER_TARGET_VIEW_DESC) -> Option<[u32; 6]> {
    let fmt = d.Format.0 as u32;
    let dim = d.ViewDimension.0 as u32;
    // SAFETY: reading only the union field matching `d.ViewDimension`.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_RTV_DIMENSION_BUFFER => {
                let b = d.Anonymous.Buffer;
                [fmt, dim, b.FirstElement as u32, (b.FirstElement >> 32) as u32, b.NumElements, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE1D => [fmt, dim, d.Anonymous.Texture1D.MipSlice, 0, 0, 0],
            D3D12_RTV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [fmt, dim, t.MipSlice, t.FirstArraySlice, t.ArraySize, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                [fmt, dim, t.MipSlice, t.PlaneSlice, 0, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [fmt, dim, t.MipSlice, t.FirstArraySlice, t.ArraySize, t.PlaneSlice]
            }
            D3D12_RTV_DIMENSION_TEXTURE2DMS => [fmt, dim, 0, 0, 0, 0],
            D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                [fmt, dim, t.FirstArraySlice, t.ArraySize, 0, 0]
            }
            D3D12_RTV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                [fmt, dim, t.MipSlice, t.FirstWSlice, t.WSize, 0]
            }
            _ => return None,
        })
    }
}

/// Deterministic key for a `D3D12_DEPTH_STENCIL_VIEW_DESC`, reading only the
/// active union member for its `ViewDimension`.
fn dsv_desc_key(d: &D3D12_DEPTH_STENCIL_VIEW_DESC) -> Option<[u32; 6]> {
    let fmt = d.Format.0 as u32;
    let dim = d.ViewDimension.0 as u32;
    let flags = d.Flags.0 as u32;
    // SAFETY: reading only the union field matching `d.ViewDimension`.
    unsafe {
        Some(match d.ViewDimension {
            D3D12_DSV_DIMENSION_TEXTURE1D => [fmt, dim, flags, d.Anonymous.Texture1D.MipSlice, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                [fmt, dim, flags, t.MipSlice, t.FirstArraySlice, t.ArraySize]
            }
            D3D12_DSV_DIMENSION_TEXTURE2D => [fmt, dim, flags, d.Anonymous.Texture2D.MipSlice, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                [fmt, dim, flags, t.MipSlice, t.FirstArraySlice, t.ArraySize]
            }
            D3D12_DSV_DIMENSION_TEXTURE2DMS => [fmt, dim, flags, 0, 0, 0],
            D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                [fmt, dim, flags, t.FirstArraySlice, t.ArraySize, 0]
            }
            _ => return None,
        })
    }
}

/// Fixed-capacity CLOCK-pinned descriptor-slot cache.
///
/// Stores only plain-data keys (never `ID3D12Resource` COM references, so zero
/// VRAM retention). `next` and `last_used` are preserved across `clear()` so a
/// concurrent epoch invalidation mid-draw can never overwrite a slot already
/// returned to the caller for the same `OMSetRenderTargets` call.
struct ViewSlotCache<K: Copy + Eq + std::hash::Hash, const N: usize, const PIN: u64> {
    map: FastMap<K, usize>,
    keys: [Option<K>; N],
    last_used: [u64; N],
    next: usize,
    tick: u64,
}

impl<K: Copy + Eq + std::hash::Hash, const N: usize, const PIN: u64> ViewSlotCache<K, N, PIN> {
    fn new() -> Self {
        Self {
            map: FastMap::default(),
            keys: [None; N],
            last_used: [0; N],
            next: 0,
            tick: PIN,
        }
    }

    /// Invalidates all cached key mappings without resetting `next` or `last_used`
    /// so handles returned within the last `PIN` calls remain untouched.
    fn clear(&mut self) {
        self.map.clear();
        self.keys.fill(None);
    }

    /// Returns `(slot, hit)`. On miss (`hit == false`), reserves a slot not used
    /// within the last `PIN` calls and binds `key` to it for the caller to fill.
    fn lookup_or_alloc(&mut self, key: K) -> (usize, bool) {
        self.tick = self.tick.wrapping_add(1);
        if let Some(&slot) = self.map.get(&key) {
            self.last_used[slot] = self.tick;
            return (slot, true);
        }
        let mut slot = self.next;
        for _ in 0..N {
            if self.tick.wrapping_sub(self.last_used[slot]) >= PIN {
                break;
            }
            slot = (slot + 1) % N;
        }
        if let Some(old) = self.keys[slot].replace(key) {
            self.map.remove(&old);
        }
        self.map.insert(key, slot);
        self.last_used[slot] = self.tick;
        self.next = (slot + 1) % N;
        (slot, false)
    }
}

/// A thread's own host target view heaps ([`Host::rtv`], [`Host::dsv`]):
/// cached CPU-only RTV/DSV descriptor heaps (plus uncached fallback scratch
/// slots at the end of each heap for unknown view dimensions), with heap start
/// handles queried once at thread initialization. The heaps are released when
/// the thread ends; the host device, static, outlives them.
struct TargetViews {
    _rtvs: ID3D12DescriptorHeap,
    _dsvs: ID3D12DescriptorHeap,
    rtv_start: usize,
    dsv_start: usize,
    epoch: u64,
    rtv_cache: ViewSlotCache<RtvKey, RTV_CACHE_SLOTS, RTV_PIN_WINDOW>,
    dsv_cache: ViewSlotCache<DsvKey, DSV_CACHE_SLOTS, DSV_PIN_WINDOW>,
}

thread_local! {
    static TARGET_VIEWS: std::cell::RefCell<Option<TargetViews>> = const { std::cell::RefCell::new(None) };
}

/// A lower bound for one private, monotonically signalled host fence.
/// Never use this for a title fence, which can rewind. A device removal
/// is reported to the caller but is not a completed fence value.
#[derive(Default)]
struct Completion(AtomicU64);

impl Completion {
    fn through(&self, target: u64, query: impl FnOnce() -> u64) -> u64 {
        let known = self.0.load(Ordering::Acquire);
        if known >= target {
            return known;
        }
        let done = query();
        if done > known && done != u64::MAX {
            self.0.fetch_max(done, Ordering::Release);
        }
        done
    }
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    completed: [Completion; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`]).
    copy_waited: Mutex<CopyDependencies>,
    /// Signalled on the graphics queue behind changes to the tile mappings
    /// of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The sizes of render target and depth-stencil descriptors, for the slots
    /// of the threads' own view heaps ([`TargetViews`]).
    rtv_size: u32,
    dsv_size: u32,
    /// With `LARP_D3D12_DEBUG` set: the debug layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Use the unoptimized tiled-shadow shader on affected Blackwell drivers.
    shadow_od: bool,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());
static SMALL_COMPUTE_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());

/// The copy queue's lists ([`Host::copy_send`]), each with the submission
/// it went ahead of and the lease of the allocator it was recorded from:
/// given back, and the list used again, once that submission has finished
/// ([`FINISHED`]), which its queue ran behind the list's copies.
type CopyList = (u64, Option<crate::allocators::Lease>, ID3D12GraphicsCommandList);
static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small(number: u64, small: Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    keep_small_for(false, number, small, held);
}

fn keep_small_for(
    compute: bool,
    number: u64,
    (lease, list): Small,
    held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
) {
    lease.closed();
    // With the completion reaper (`LARP_HOST_BOUNDED_REAP`) the lease and
    // the copies it names go to it at `number`: dropped on its thread once
    // the submission has finished, not by the next taker of the pool.
    let (lease, held) = match completion_reaper() {
        Some(reaper) if !held.is_empty() => {
            reaper.defer(number, 0, Box::new((lease, held)));
            (None, Vec::new())
        }
        Some(reaper) => {
            reaper.defer(number, 0, Box::new(lease));
            (None, held)
        }
        None => (Some(lease), held),
    };
    let pool = if compute { &SMALL_COMPUTE_LISTS } else { &SMALL_LISTS };
    pool.lock().unwrap_or_else(|e| e.into_inner()).push((number, lease, list, held));
}

/// Keeps `copy`, closed and sent ahead of submission `number` on the copy
/// queue ([`COPY_LISTS`]).
fn keep_copy(number: u64, (lease, list): Small) {
    lease.closed();
    let lease = match completion_reaper() {
        Some(reaper) => {
            reaper.defer(number, 0, Box::new(lease));
            None
        }
        None => Some(lease),
    };
    COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, lease, list));
}

/// The completion reaper (`completion_reaper`, `LARP_HOST_BOUNDED_REAP`,
/// default on): what lists sent ahead of a submission held, dropped in
/// bounded batches on `larp-completion-reap` once it has finished. `None`
/// with the switch off or no thread.
fn completion_reaper() -> Option<&'static completion_reaper::Reaper> {
    static REAPER: OnceLock<Option<std::sync::Arc<completion_reaper::Reaper>>> = OnceLock::new();
    if !crate::perf_flags::host_bounded_reap() {
        return None;
    }
    REAPER.get_or_init(completion_reaper::Reaper::start).as_deref()
}

/// The allocator lease reaper (`submit_workers`, `LARP_OPT_RELEASE_HELD`,
/// default on) for leases a list pool gives back itself (the completion
/// reaper off): dropped on `larp-submit-reap`, or by the caller when its
/// queue is full.
fn submit_reaper() -> Option<&'static submit_workers::Reaper<crate::allocators::Lease>> {
    static REAPER: OnceLock<Option<submit_workers::Reaper<crate::allocators::Lease>>> = OnceLock::new();
    if !crate::perf_flags::opt_release_held() {
        return None;
    }
    REAPER.get_or_init(submit_workers::Reaper::start).as_ref()
}

/// Leases of finished submissions a list pool took out ([`completed_leases`]),
/// outside its lock: to the lease reaper, or dropped here.
fn release_submit_leases(leases: Vec<crate::allocators::Lease>) {
    if leases.is_empty() {
        return;
    }
    match submit_reaper() {
        Some(reaper) => leases.into_iter().for_each(|lease| reaper.defer(lease)),
        None => drop(leases),
    }
}

/// Copy-queue work still needs a fence signal ([`Host::signal_copies`]).
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Adapted from VGLALALA/vodka-rdna b6572d08, via iceboerg00/larp-amd
// be97eb5 (GPL-3.0). The extra ordering is opt-in.
fn new_tiles_after_copies(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| v.trim() == "1")
}

#[cfg(test)]
mod tile_copy_tests {
    use super::new_tiles_after_copies;

    #[test]
    fn new_mappings_go_behind_copies_only_when_asked() {
        for setting in [None, Some(""), Some("unknown"), Some(" 0 ")] {
            assert!(!new_tiles_after_copies(setting));
        }
        assert!(new_tiles_after_copies(Some(" 1 ")));
    }
}

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// of them those for which the copy queue had not reached them (a wait was
/// put on the queue), those that watched the copies land instead
/// ([`Host::copies_land_first`]), and the microseconds spent watching.
static COPY_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;
const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries, for drain ordering and counts.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::pieces_send`]).
    Pieces = 3,
}

/// How many [`CopyClass`]es there are.
const COPY_CLASSES: usize = 4;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp<R = ID3D12Resource> {
    pub(crate) class: CopyClass,
    pub(crate) to: R,
    pub(crate) from: R,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

mod copy_stream;

mod copies;
mod retire;
mod clocks;
mod failure;
mod startup;
mod list;
mod plane_pass;
mod scratch;
mod card_compare;
mod deferred;
mod flights;
mod plan;
mod landing;
mod prelude;
mod sends;
mod card_sends;
mod execute;
mod submit;
mod list_record;
mod list_twins;
mod list_copies;
mod title_reads;
mod present;
mod meter;
mod show;
mod window;
mod twins;
mod meter_reports;

pub(crate) use copies::*;
pub(crate) use retire::*;
pub use clocks::*;
pub(crate) use failure::*;
pub use startup::*;
pub(crate) use list::*;
pub(crate) use plane_pass::*;
pub(crate) use scratch::*;
pub(crate) use card_compare::*;
pub(crate) use deferred::*;
pub(crate) use flights::*;
pub(crate) use plan::*;
pub(crate) use landing::*;
pub use prelude::*;
pub(crate) use title_reads::*;
pub(crate) use present::*;
use meter::*;
pub use window::*;
pub(crate) use twins::*;
use meter_reports::*;

// A parked list stays appendable until the submitter has recorded its last
// maintenance command. Only the native Close crosses threads: with
// `LARP_ASYNC_CLOSE` (default on; `0`/`off`/`false`/`no` turns it off,
// promoted after measured drive routes) a `larp-close` worker runs it while the
// submitter prepares the rest of the submission, and the submitter joins
// every close before its lists go to a queue. The lease and pending count
// stay with the list until the submitter observes completion. Adapted from
// VODKA v0.7.7 `f226c2b` (GPL-3.0-or-later).
mod closing;

#[cfg(test)]
mod scratch_pool_tests;

#[cfg(test)]
mod card_compare_tests;

/// A visible top-level window of this process: the one the title made, if
/// it made one.
///
/// Native mods run in this process too and may make their own top-level
/// windows (a trainer's 1x1 menu or ESP overlay, #3989). The title's windows
/// carry the property the HLE `CreateWindowEx` hook leaves on them
/// (`larp.wndproc`), so those win; a window without it is only taken if it
/// is plausibly a game window (not a tool window, not tiny), and only while
/// the title has made no window at all: if its window exists but is not
/// shown yet, a large mod window must not win the race, so the layer makes
/// its own window instead, as it does without mods. Adapted from VODKA
/// v0.8.0 #3996, GPL-3.0-or-later.
fn title_window() -> Option<HWND> {
    #[derive(Default)]
    struct Found {
        title: Option<HWND>,
        other: Option<HWND>,
        title_hidden: bool,
    }
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process != windows::Win32::System::Threading::GetCurrentProcessId() {
                return true.into();
            }
            let found = &mut *(found.0 as *mut Found);
            let hooked = !GetPropW(hwnd, w!("larp.wndproc")).0.is_null();
            if !IsWindowVisible(hwnd).as_bool() {
                found.title_hidden |= hooked;
                return true.into();
            }
            let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) as u32;
            let mut client = RECT::default();
            let _ = GetClientRect(hwnd, &mut client);
            match window_candidate(
                hooked,
                ex_style,
                client.right - client.left,
                client.bottom - client.top,
            ) {
                WindowCandidate::Title => {
                    found.title = Some(hwnd);
                    return false.into();
                }
                WindowCandidate::Other if found.other.is_none() => found.other = Some(hwnd),
                _ => {}
            }
        }
        true.into()
    }
    let mut found = Found::default();
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let chosen = pick_window(found.title, found.other, found.title_hidden);
    if found.title.is_none() && found.other.is_some() {
        if chosen.is_some() {
            tracing::info!("swap chain: the title made no window yet; using another window of this process");
        } else {
            tracing::info!("swap chain: the title's window is not shown yet; not using another window of this process");
        }
    }
    chosen
}

/// The title's shown window, else another plausible window of this process,
/// but only while the title has no window at all (`title_hidden`: it has one
/// that is not shown yet).
fn pick_window<T>(title: Option<T>, other: Option<T>, title_hidden: bool) -> Option<T> {
    title.or(if title_hidden { None } else { other })
}

#[derive(Debug, PartialEq, Eq)]
enum WindowCandidate {
    /// Made by the title (hooked by the HLE `CreateWindowEx`).
    Title,
    /// Not the title's, but could be a game window.
    Other,
    /// A tool or overlay window (a mod's), never presented to.
    No,
}

/// The smallest client area a window not made by the title must have to be
/// presented to.
const MIN_FOREIGN_WINDOW: (i32, i32) = (320, 200);

fn window_candidate(hooked: bool, ex_style: u32, width: i32, height: i32) -> WindowCandidate {
    if hooked {
        WindowCandidate::Title
    } else if ex_style & (WS_EX_TOOLWINDOW.0 | WS_EX_NOACTIVATE.0 | WS_EX_TRANSPARENT.0) != 0
        || width < MIN_FOREIGN_WINDOW.0
        || height < MIN_FOREIGN_WINDOW.1
    {
        WindowCandidate::No
    } else {
        WindowCandidate::Other
    }
}

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title hooks every window it creates. Only a close of the presentation
/// window ends the run. Before the first frame, accept visible root windows.
pub fn closes_game_window(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize) -> bool {
    is_close_message(message, wparam)
        && close_target(hwnd as usize, SHOWN_IN.load(Ordering::Acquire), || {
            let window = HWND(hwnd);
            // SAFETY: Win32 inspects the window handle without dereferencing it here.
            unsafe { IsWindowVisible(window).as_bool() && GetAncestor(window, GA_ROOTOWNER) == window }
        })
}

fn is_close_message(message: u32, wparam: usize) -> bool {
    message == WM_CLOSE || (message == WM_SYSCOMMAND && wparam & 0xfff0 == SC_CLOSE as usize)
}

fn close_target(hwnd: usize, shown: usize, visible_root: impl FnOnce() -> bool) -> bool {
    hwnd != 0 && (hwnd == shown || (shown == 0 && visible_root()))
}

static WINDOW_LOST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// Publish the lost state while present is serialized, then release the
// presenter before entering lifecycle code that might need GPU locks.
fn finish_window_loss<T>(
    presenter: std::sync::MutexGuard<'_, T>,
    lost: &std::sync::atomic::AtomicBool,
    end: impl FnOnce(),
) {
    let first = !lost.swap(true, Ordering::AcqRel);
    drop(presenter);
    if first {
        end();
    }
}

#[cfg(test)]
mod window_close_tests {
    use super::*;

    #[test]
    fn a_mod_window_is_never_presented_to() {
        // #3989: a trainer's hidden 1x1 menu and 64x64 ESP windows.
        assert_eq!(window_candidate(false, 0, 1, 1), WindowCandidate::No);
        assert_eq!(window_candidate(false, 0, 64, 64), WindowCandidate::No);
        assert_eq!(window_candidate(false, WS_EX_TOOLWINDOW.0, 2560, 1440), WindowCandidate::No);
        assert_eq!(
            window_candidate(false, WS_EX_TRANSPARENT.0 | WS_EX_LAYERED.0, 2560, 1440),
            WindowCandidate::No
        );
        assert_eq!(window_candidate(false, 0, 2458, 1353), WindowCandidate::Other);
    }

    #[test]
    fn a_mod_window_never_beats_a_title_window_not_shown_yet() {
        // #3996: the title's window exists but is not visible yet when the
        // swap chain is made; a large mod window must not win.
        assert_eq!(pick_window(None, Some(2), true), None);
        assert_eq!(pick_window(None, Some(2), false), Some(2));
        assert_eq!(pick_window(Some(1), Some(2), true), Some(1));
        assert_eq!(pick_window::<u8>(None, None, false), None);
    }

    #[test]
    fn the_titles_window_wins_whatever_its_shape() {
        assert_eq!(window_candidate(true, 0, 2458, 1353), WindowCandidate::Title);
        assert_eq!(window_candidate(true, WS_EX_TOOLWINDOW.0, 1, 1), WindowCandidate::Title);
    }

    #[test]
    fn native_lists_close_on_the_worker_unless_deferral_is_asked() {
        assert!(!defer_close_requested(None));
        assert!(!defer_close_requested(Some("0")));
        assert!(!defer_close_requested(Some("")));
        assert!(defer_close_requested(Some("1")));
        assert!(defer_close_requested(Some(" On ")));
    }

    #[test]
    fn only_the_presentation_window_ends_the_run() {
        assert!(close_target(5, 5, || unreachable!()));
        assert!(!close_target(4, 5, || unreachable!()));
        assert!(!close_target(0, 0, || unreachable!()));
        assert!(close_target(5, 0, || true));
        assert!(!close_target(4, 0, || false));
    }

    #[test]
    fn window_loss_ends_once_outside_the_presenter_lock() {
        let presenter = Mutex::new(());
        let lost = std::sync::atomic::AtomicBool::new(false);
        let mut calls = 0;
        for _ in 0..2 {
            finish_window_loss(presenter.lock().unwrap(), &lost, || {
                assert!(presenter.try_lock().is_ok());
                assert!(lost.load(Ordering::Acquire));
                calls += 1;
            });
        }
        assert_eq!(calls, 1);
    }

    #[test]
    fn direct_and_user_close_messages_agree() {
        assert!(is_close_message(WM_CLOSE, 0));
        assert!(is_close_message(WM_SYSCOMMAND, SC_CLOSE as usize));
        assert!(is_close_message(WM_SYSCOMMAND, SC_CLOSE as usize | 3));
        assert!(!is_close_message(WM_SYSCOMMAND, SC_KEYMENU as usize));
        assert!(!is_close_message(WM_KEYDOWN, SC_CLOSE as usize));
        assert!(!is_close_message(WM_NCDESTROY, 0));
    }
}

/// What ends the run when the window the picture is shown in is gone
/// ([`window_gone`]): the runtime's (`larp-hle` lifecycle: the title
/// suspended as the console ends it, the pipeline cache saved, the process
/// terminated).
static ON_WINDOW_GONE: OnceLock<fn()> = OnceLock::new();

/// Sets what ends the run when the window the picture is shown in is gone.
pub fn on_window_gone(end: fn()) {
    let _ = ON_WINDOW_GONE.set(end);
}

/// The window the picture is shown in was destroyed under the swap chain
/// (issue #96: a session change, a close that reached the title's own
/// procedure): the run ends rather than going on as a headless process.
/// Not through `std::process::exit`, whose DLL teardown runs while
/// Streamline's frame generation threads still use what it tears down
/// (issue #267: an access violation in nvngx_dlssg after the window
/// closed): the runtime's ending ([`on_window_gone`]) suspends the title
/// and terminates the process; with none set, the pipeline cache is saved
/// and the process terminated here. Once; returns at once, and the presents
/// meanwhile show nothing.
fn window_gone(hwnd: HWND) {
    tracing::error!(?hwnd, "present: game window handle is no longer valid; ending the title");
    match ON_WINDOW_GONE.get() {
        Some(end) => end(),
        None => {
            crate::pipeline::save_pipeline_cache();
            use windows::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
            // SAFETY: ends our own process, with no DLL teardown.
            let _ = unsafe { TerminateProcess(GetCurrentProcess(), 1) };
        }
    }
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut std::ffi::c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0, EFFECTIVE, &mut x, &mut y);
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top).then(|| (y, (client.bottom - client.top) as u32))
    }
}

// The window thread only requests a check. Keep DXGI calls on the presenter
// thread, with just one relaxed load on frames without window events.
static CHECK_FULLSCREEN: AtomicBool = AtomicBool::new(false);

fn exclusive_after_event(pending: &AtomicBool, query: impl FnOnce() -> Option<bool>) -> bool {
    if !pending.load(Ordering::Relaxed) {
        return false;
    }
    pending.store(false, Ordering::Relaxed);
    query() == Some(true)
}

fn leave_dxgi_fullscreen(swap_chain: &IDXGISwapChain3) {
    let exclusive = exclusive_after_event(&CHECK_FULLSCREEN, || {
        let mut full = windows::core::BOOL(0);
        // SAFETY: a live swap chain and a writable BOOL. Request no output interface.
        unsafe { swap_chain.GetFullscreenState(Some(&mut full), None) }.ok()?;
        Some(full.as_bool())
    });
    if !exclusive {
        return;
    }
    // SAFETY: the presenter owns the swap chain. Windowed mode takes no target.
    match unsafe { swap_chain.SetFullscreenState(false, None) } {
        Ok(()) => tracing::info!("display mode: left DXGI exclusive fullscreen"),
        Err(e) => tracing::warn!(error = %e, "display mode: could not leave DXGI exclusive fullscreen"),
    }
}

/// The result of a swap chain's Present: one other than plain success is
/// said once for each result, since a swap chain that shows nothing says
/// why only there.
pub(crate) fn presented(result: windows::core::HRESULT) {
    crate::overlay::perf::presented();
    if result.0 == 0 {
        return;
    }
    static SAID: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&result.0) {
        said.push(result.0);
        tracing::warn!(
            result = format_args!("{:#010x}", result.0 as u32),
            message = %result.message(),
            "swap chain: Present did not plainly succeed (said once per result)"
        );
    }
}

/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// The host adapter's dedicated video memory in bytes (its physical
    /// size), or 0 where it cannot be asked. Unlike [`Self::video_memory`]'s
    /// budget this does not move with other processes or `--card-budget`.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map_or(0, |d| d.DedicatedVideoMemory as u64)
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Counts the swap chain's back buffers in the account's no-pool
    /// attribution (`crate::hostmem::NoPoolKind::SwapChain`) until the swap
    /// chain lets them go (made again at `ResizeBuffers`, or released): what
    /// the card memory summary names in `NoPool!`. No buffer is kept.
    fn tag_back_buffers(&self, swap_chain: &IDXGISwapChain3) {
        for index in 0..buffers() {
            // SAFETY: plain queries of a live swap chain and our device.
            let Ok(back) = (unsafe { swap_chain.GetBuffer::<ID3D12Resource>(index) }) else {
                return;
            };
            // SAFETY: as above.
            let bytes = unsafe { self.device.GetResourceAllocationInfo(0, &[back.GetDesc()]).SizeInBytes };
            crate::hostmem::tag_nopool(&back, crate::hostmem::NoPoolKind::SwapChain, bytes);
        }
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// counted in `pool` (`crate::hostmem`); committed, so zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::made::at("shared buffer", size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let _driver = larp_tracy::zone!("driver: a mapped buffer made");
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);
                    note_buffer("shared", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared buffer");
                None
            }
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    /// [`Host::card_mapped_buffer_as`]'s buffer as a piece of a heap that
    /// stands already (`crate::heaps`: `Kind::CardObjects` for the copies of
    /// buffer objects, else `Kind::CardMapped`), for which the
    /// graphics kernel is asked for nothing. Not zeroed: its bytes are what the
    /// piece's last buffer held. `None` where no heap has room (the next one is
    /// being made then) or the card has none to spare: the caller makes a
    /// buffer of its own.
    #[track_caller]
    pub(crate) fn card_mapped_piece(&self, pool: Pool, size: u64, uav: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !crate::heaps::card_mapped_on() || !self.card_mapped_supported() {
            return None;
        }
        let buffer = crate::heaps::buffer(
            &self.device,
            if pool == Pool::Copies { crate::heaps::Kind::CardObjects } else { crate::heaps::Kind::CardMapped },
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        )?;
        let mut data = std::ptr::null_mut();
        // SAFETY: a live buffer in a heap the CPU maps, mapped whole.
        unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
        if data.is_null() {
            return None;
        }
        note_buffer("mapped in the card's memory, a piece of a heap", &buffer, size);
        Some((buffer, data.cast()))
    }

    pub(crate) fn card_mapped_supported(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            asked.is_ok() && options.GPUUploadHeapSupported.as_bool()
        })
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.card_mapped_supported() {
            return None;
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        let _driver = larp_tracy::zone!("driver: a mapped buffer made");
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);
                    note_buffer("mapped in the card's memory", b, size);
                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let _driver = larp_tracy::zone!("driver: a card buffer made");
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);
                note_buffer("unordered access", b, size);
            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let _driver = larp_tracy::zone!("driver: a card buffer made");
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::hostmem::committed(Pool::Copies, &heap, buffer);
                        note_buffer("unordered access", buffer, size);
                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// [`Host::owned_title_buffer`]'s buffer reserved, its memory the tiles
    /// its caller maps (`crate::poolheap::map`) (larpcity/larp#5693).
    pub(crate) fn owned_title_buffer_reserved(&self, size: u64) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = crate::poolheap::buffer_desc(size);
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain reserved buffer; the out pointer is ours.
        let made = unsafe {
            device.CreateReservedResource2(
                &desc,
                D3D12_BARRIER_LAYOUT_UNDEFINED,
                None,
                None::<&ID3D12ProtectedResourceSession>,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, "host buffers: no reserved GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed at `lead` bytes (a multiple of 64 KiB) over a heap of
    /// `lead + size` bytes of its own in the card's memory, with the heap:
    /// the buffer's bytes are the heap's, so a further buffer placed in the
    /// heap shows the same bytes from another first byte
    /// ([`Host::uav_buffer_from`]), the lead lines included (PR #302:
    /// stride-12 views below 128 KiB). Zeroed, as a committed buffer is:
    /// the heap is new and made zeroed. The heap is counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap(&self, pool: Pool, lead: u64, size: u64) -> Option<(ID3D12Resource, ID3D12Heap)> {
        let heap_size = lead.checked_add(size)?.max(1);
        crate::made::at("card buffer", heap_size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(heap_size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        let _driver = larp_tracy::zone!("driver: a heap made");
        // SAFETY: plain creation.
        let made = crate::heaps::timed("one buffer's own", heap_size, || unsafe { self.device.CreateHeap(&desc, &mut heap) });
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size = heap_size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        crate::hostmem::heap(pool, &heap);
        // A card-local buffer heap: title memory the frame's shaders read.
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Critical);
        let buffer = self.uav_buffer_from(&heap, lead, size)?;
        note_buffer("unordered access, over a heap of its own", &buffer, size);
        Some((buffer, heap))
    }

    /// [`Host::uav_buffer_in_heap`] in card memory the CPU maps
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`, where the host has it), the buffer
    /// mapped: what the CPU writes there the card reads in place, with no
    /// copy (`LARP_HEAP_DIRECT=1`, `crate::heapfeed`; LarpCity #5707). `None`
    /// where the host has no such heaps (Windows 11 before 24H2, or no large
    /// BAR), or one could not be made or mapped: the caller then makes the
    /// default one and feeds it through the copy queue.
    pub(crate) fn uav_buffer_in_mapped_heap(
        &self,
        pool: Pool,
        lead: u64,
        size: u64,
    ) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        if !crate::heapfeed::mapped_heap_allowed(self.card_mapped_supported()) {
            return None;
        }
        let heap_size = lead.checked_add(size)?.max(1);
        crate::made::at("card buffer", heap_size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(heap_size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: heap_size,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        let _driver = larp_tracy::zone!("driver: a heap made");
        // SAFETY: plain creation.
        let made = crate::heaps::timed("one buffer's own", heap_size, || unsafe { self.device.CreateHeap(&desc, &mut heap) });
        let Some(heap) = made.ok().and(heap) else {
            tracing::warn!(size = heap_size, "host buffers: no heap in card memory the CPU maps for an unordered-access buffer");
            return None;
        };
        let buffer = self.uav_buffer_from(&heap, lead, size)?;
        let read = D3D12_RANGE::default();
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a live buffer in a CPU-visible heap; nothing read back:
        // the range is empty, so the mapping is write-only over PCIe.
        if unsafe { buffer.Map(0, Some(&raw const read), Some(&mut data)) }.is_err() || data.is_null() {
            tracing::warn!(size, "host buffers: a buffer in card memory the CPU maps could not be mapped");
            return None;
        }
        crate::hostmem::heap(pool, &heap);
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Elevated);
        note_buffer("unordered access, over a heap of its own the CPU maps", &buffer, size);
        Some((buffer, heap, data.cast()))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let _driver = larp_tracy::zone!("driver: a buffer placed");
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (with
/// `LARP_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    let mut text = String::new();
    for (i, r) in runs.iter().enumerate() {
        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
        for (n, _) in notes.iter().rev().take(6).rev() {
            text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
        }
    }
    text
}

/// The address a device-removed page fault was at, when the runtime gives
/// it cut to 48 bits: bit 47 set and nothing above it (one runtime reports
/// `0xb80210040000` for an allocation it lists at `0xffffb80210040000`).
/// Anything else is the address as it is (`None`).
fn sign_extended_fault(va: u64) -> Option<u64> {
    (va >> 47 == 1).then_some(va | 0xffff_0000_0000_0000)
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads.
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`, `HostList::note_program`: with
/// device-removed data on).
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    // Legacy and enhanced barriers (`ResourceBarrier`, `Barrier`): the
    // layer records both.
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| {
        *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER || *op == D3D12_AUTO_BREADCRUMB_OP_BARRIER
    };
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th.
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} ({}): {marker}", op_text(op)));
    }
    text
}

/// What a device-removed report says in place of the runtime's breadcrumbs
/// when device-removed data was off: its error for them then means only
/// that none were kept.
const DRED_OFF: &str = "; no GPU diagnostics requested. Enable GPU crash details in Settings > Advanced to collect DRED data.";

/// A breadcrumb command for a device-removed report: its number in the
/// runtime's enumeration and the list method that records it.
fn op_text(op: D3D12_AUTO_BREADCRUMB_OP) -> String {
    let name = match op {
        D3D12_AUTO_BREADCRUMB_OP_SETMARKER => "SetMarker",
        D3D12_AUTO_BREADCRUMB_OP_BEGINEVENT => "BeginEvent",
        D3D12_AUTO_BREADCRUMB_OP_ENDEVENT => "EndEvent",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINSTANCED => "DrawInstanced",
        D3D12_AUTO_BREADCRUMB_OP_DRAWINDEXEDINSTANCED => "DrawIndexedInstanced",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT => "ExecuteIndirect",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH => "Dispatch",
        D3D12_AUTO_BREADCRUMB_OP_COPYBUFFERREGION => "CopyBufferRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYTEXTUREREGION => "CopyTextureRegion",
        D3D12_AUTO_BREADCRUMB_OP_COPYRESOURCE => "CopyResource",
        D3D12_AUTO_BREADCRUMB_OP_COPYTILES => "CopyTiles",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCE => "ResolveSubresource",
        D3D12_AUTO_BREADCRUMB_OP_CLEARRENDERTARGETVIEW => "ClearRenderTargetView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARUNORDEREDACCESSVIEW => "ClearUnorderedAccessView",
        D3D12_AUTO_BREADCRUMB_OP_CLEARDEPTHSTENCILVIEW => "ClearDepthStencilView",
        D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER => "ResourceBarrier",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEBUNDLE => "ExecuteBundle",
        D3D12_AUTO_BREADCRUMB_OP_PRESENT => "Present",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVEQUERYDATA => "ResolveQueryData",
        D3D12_AUTO_BREADCRUMB_OP_BEGINSUBMISSION => "BeginSubmission",
        D3D12_AUTO_BREADCRUMB_OP_ENDSUBMISSION => "EndSubmission",
        D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT => "AtomicCopyBufferUINT",
        D3D12_AUTO_BREADCRUMB_OP_ATOMICCOPYBUFFERUINT64 => "AtomicCopyBufferUINT64",
        D3D12_AUTO_BREADCRUMB_OP_RESOLVESUBRESOURCEREGION => "ResolveSubresourceRegion",
        D3D12_AUTO_BREADCRUMB_OP_WRITEBUFFERIMMEDIATE => "WriteBufferImmediate",
        D3D12_AUTO_BREADCRUMB_OP_BUILDRAYTRACINGACCELERATIONSTRUCTURE => "BuildRaytracingAccelerationStructure",
        D3D12_AUTO_BREADCRUMB_OP_EMITRAYTRACINGACCELERATIONSTRUCTUREPOSTBUILDINFO => {
            "EmitRaytracingAccelerationStructurePostbuildInfo"
        }
        D3D12_AUTO_BREADCRUMB_OP_COPYRAYTRACINGACCELERATIONSTRUCTURE => "CopyRaytracingAccelerationStructure",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHRAYS => "DispatchRays",
        D3D12_AUTO_BREADCRUMB_OP_INITIALIZEMETACOMMAND => "InitializeMetaCommand",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEMETACOMMAND => "ExecuteMetaCommand",
        D3D12_AUTO_BREADCRUMB_OP_SETPIPELINESTATE1 => "SetPipelineState1",
        D3D12_AUTO_BREADCRUMB_OP_INITIALIZEEXTENSIONCOMMAND => "InitializeExtensionCommand",
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEEXTENSIONCOMMAND => "ExecuteExtensionCommand",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH => "DispatchMesh",
        D3D12_AUTO_BREADCRUMB_OP_BARRIER => "Barrier",
        D3D12_AUTO_BREADCRUMB_OP_BEGIN_COMMAND_LIST => "BeginCommandList",
        D3D12_AUTO_BREADCRUMB_OP_DISPATCHGRAPH => "DispatchGraph",
        D3D12_AUTO_BREADCRUMB_OP_SETPROGRAM => "SetProgram",
        _ => "video or other",
    };
    format!("op {} {name}", op.0)
}

/// The kind of an allocation a page fault's report names (the runtime's
/// enumeration: a resource, a heap, a descriptor heap and so on).
fn allocation_kind(kind: D3D12_DRED_ALLOCATION_TYPE) -> String {
    let name = match kind {
        D3D12_DRED_ALLOCATION_TYPE_RESOURCE => "resource",
        D3D12_DRED_ALLOCATION_TYPE_HEAP => "heap",
        D3D12_DRED_ALLOCATION_TYPE_DESCRIPTOR_HEAP => "descriptor heap",
        D3D12_DRED_ALLOCATION_TYPE_QUERY_HEAP => "query heap",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_QUEUE => "command queue",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_ALLOCATOR => "command allocator",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_LIST => "command list",
        D3D12_DRED_ALLOCATION_TYPE_COMMAND_SIGNATURE => "command signature",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_STATE => "pipeline state",
        D3D12_DRED_ALLOCATION_TYPE_PIPELINE_LIBRARY => "pipeline library",
        D3D12_DRED_ALLOCATION_TYPE_STATE_OBJECT => "state object",
        D3D12_DRED_ALLOCATION_TYPE_FENCE => "fence",
        _ => return format!("type {}", kind.0),
    };
    name.to_owned()
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Bound the work of scoping a NULL UAV wait. Repeated pieces of the
/// same resource need one wait. Fall back to the original global wait
/// for large sets instead of allocating or issuing a partial set.
fn scoped_inputs<T: Copy>(inputs: impl Iterator<Item = T>, key: impl Fn(T) -> usize) -> Option<smallvec::SmallVec<[T; 8]>> {
    let mut unique = smallvec::SmallVec::<[T; 8]>::new();
    for input in inputs {
        let id = key(input);
        if unique.iter().any(|&item| key(item) == id) {
            continue;
        }
        if unique.len() == unique.inline_size() {
            return None;
        }
        unique.push(input);
    }
    (!unique.is_empty()).then_some(unique)
}

/// Adapted from @frizzynero's Whiskey v0.1.2. The inputs are borrowed
/// from the submission, which holds the buffers or twins through execution.
pub(crate) fn order_uav_inputs<'a>(list: &ID3D12GraphicsCommandList, inputs: impl Iterator<Item = &'a ID3D12Resource>) {
    if crate::barriers::scoped_barriers() {
        order_scoped_uavs(list, inputs);
    } else {
        global_uav_wait(list);
    }
}

pub(crate) fn order_scoped_uavs<'a>(list: &ID3D12GraphicsCommandList, inputs: impl Iterator<Item = &'a ID3D12Resource>) {
    if let Some(unique) = scoped_inputs(inputs, |resource| resource.as_raw() as usize)
    {
        let barriers: smallvec::SmallVec<[_; 8]> = unique.into_iter().map(uav_barrier_for).collect();
        // SAFETY: open list, borrowed resources live through this call.
        unsafe { list.ResourceBarrier(&barriers) };
    } else {
        global_uav_wait(list);
    }
}

fn global_uav_wait(list: &ID3D12GraphicsCommandList) {
    // SAFETY: open list, NULL orders all UAVs.
    unsafe {
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        }]);
    }
}

/// A resource-scoped legacy UAV barrier for `resource` (borrowing `resource`
/// for the duration of the `ResourceBarrier` call), avoiding a full-GPU
/// `pResource = NULL` pipeline drain.
pub(crate) fn uav_barrier_for(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
            }),
        },
    }
}

/// What the input side (`larp-hle` gameinput's mouse and keyboard) does
/// with a window message: `Some(result)` when it handled it (the procedure
/// returns that), `None` to go on.
pub type WindowInput = fn(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize>;

static WINDOW_INPUT: std::sync::OnceLock<WindowInput> = std::sync::OnceLock::new();

/// Sets the input side's handler of window messages, once.
pub fn on_window_input(f: WindowInput) {
    let _ = WINDOW_INPUT.set(f);
}

#[cfg(test)]
mod relay_tests;

#[cfg(test)]
mod group_plan_tests;

#[cfg(test)]
mod target_views_and_card_before_tests;

#[cfg(test)]
mod lazy_touch_and_submit_tests;

#[cfg(test)]
pub(crate) mod wait_test_support;

#[cfg(test)]
mod prelude_sends_tests;

#[cfg(test)]
mod borderless_tests {
    use super::{
        ASKED_BORDERLESS, ASKED_WINDOWED, Borderless, PerMonitorDpiAwareness, fit_aspect,
        startup_borderless,
    };

    #[test]
    fn dxgi_recovery_queries_once_per_event_and_requires_exclusive_mode() {
        use super::{AtomicBool, Ordering, exclusive_after_event};
        let pending = AtomicBool::new(false);
        for state in [None, Some(false), Some(true)] {
            assert!(!exclusive_after_event(&pending, || panic!("unexpected DXGI query")));
            pending.store(true, Ordering::Relaxed);
            assert_eq!(exclusive_after_event(&pending, || state), state == Some(true));
            assert!(!pending.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn fit_aspect_letterboxes_and_pillarboxes_cleanly() {
        assert_eq!(fit_aspect(2560, 1600, 2560, 1440), (0, 80, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1600, 3840, 2160), (0, 80, 2560, 1440));
        assert_eq!(fit_aspect(3440, 1440, 2560, 1440), (440, 0, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1440, 2560, 1440), (0, 0, 2560, 1440));
        assert_eq!(fit_aspect(2560, 1600, 0, 0), (0, 0, 2560, 1600));
        // 4:3 on 16:9, and 16:9 on a portrait monitor.
        assert_eq!(fit_aspect(1920, 1080, 1024, 768), (240, 0, 1440, 1080));
        assert_eq!(fit_aspect(1080, 1920, 1920, 1080), (0, 656, 1080, 608));
    }

    #[test]
    fn fit_aspect_drops_slivers_of_one_percent_or_less() {
        // 16:9 on 1360x768 would leave a 3 px bar; on 1366x768 it fits.
        assert_eq!(fit_aspect(1360, 768, 1920, 1080), (0, 0, 1360, 768));
        assert_eq!(fit_aspect(1366, 768, 1920, 1080), (0, 0, 1366, 768));
        // 16:10 on 16:9 (10% bars) is still pillarboxed.
        assert_eq!(fit_aspect(1920, 1080, 1680, 1050), (96, 0, 1728, 1080));
    }

    #[test]
    fn windows_keeps_a_pixel_off_only_for_composed_flip() {
        assert!(Borderless { exact: false, composed: true }.stays_short());
        assert!(!Borderless { exact: false, composed: false }.stays_short());
        assert!(!Borderless { exact: true, composed: true }.stays_short());
    }

    #[test]
    fn startup_display_mode_defaults_to_borderless_and_respects_windowed() {
        assert!(startup_borderless(0, None));
        assert!(startup_borderless(0, Some("")));
        assert!(startup_borderless(0, Some("borderless")));
        assert!(startup_borderless(0, Some("fullscreen")));
        assert!(!startup_borderless(0, Some("windowed")));
        assert!(!startup_borderless(0, Some("0")));
        assert!(!startup_borderless(ASKED_WINDOWED, Some("borderless")));
        assert!(startup_borderless(ASKED_BORDERLESS, Some("windowed")));
    }

    #[test]
    fn per_monitor_dpi_scope_restores_the_thread_context() {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn GetThreadDpiAwarenessContext() -> isize;
            fn AreDpiAwarenessContextsEqual(first: isize, second: isize) -> i32;
        }
        // SAFETY: only inspects the current test thread's DPI awareness context.
        unsafe {
            let before = GetThreadDpiAwarenessContext();
            {
                let _scope = PerMonitorDpiAwareness::enter();
                let current = GetThreadDpiAwarenessContext();
                assert_ne!(current, 0);
                assert_ne!(AreDpiAwarenessContextsEqual(current, -4), 0);
            }
            let after = GetThreadDpiAwarenessContext();
            assert_ne!(AreDpiAwarenessContextsEqual(before, after), 0);
        }
    }
}

/// Deduplicates upload buffers by key and sums each unique buffer's width
/// once (larpcity/larp#5399).
fn dedup_buffers_by_key<T>(
    buffers: impl IntoIterator<Item = T>,
    mut key_of: impl FnMut(&T) -> usize,
    mut bytes_of: impl FnMut(&T) -> usize,
) -> (Vec<T>, usize) {
    let mut seen = FastSet::default();
    let mut unique = Vec::new();
    let mut total_bytes = 0usize;
    for buffer in buffers {
        if seen.insert(key_of(&buffer)) {
            total_bytes = total_bytes.saturating_add(bytes_of(&buffer));
            unique.push(buffer);
        }
    }
    (unique, total_bytes)
}

/// Retires each distinct upload `ID3D12Resource` once, by raw COM pointer:
/// uploads share arena buffers, and retiring the same buffer twice would
/// count its `GetDesc().Width` twice for the reaper budget and drop it
/// twice. The reaper (`renderopt::reap`) measures every resource it takes, so
/// one retirement each counts each unique buffer's width once. `retire`
/// itself is unchanged (larpcity/larp#5399).
fn retire_unique_upload_buffers(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let (unique, _bytes) = dedup_buffers_by_key(
        buffers,
        |b| b.as_raw() as usize,
        |b| {
            // SAFETY: live D3D12 buffer resource.
            usize::try_from(unsafe { b.GetDesc() }.Width).unwrap_or(usize::MAX)
        },
    );
    for buffer in unique {
        retire(buffer);
    }
}

#[cfg(test)]
mod mip_texture_tests {
    use super::{FastMap, MIP_SCAN, mip_texture_slot, mip_wave};

    #[test]
    fn mip_waves_leave_the_conflict_for_the_next_slice() {
        let ops = [10, 20, 30, 40, 50];
        let mut start = 0;
        assert!(mip_wave(&ops, &mut start, 0).is_empty());
        assert_eq!(mip_wave(&ops, &mut start, 2), &[10, 20]);
        assert_eq!(mip_wave(&ops, &mut start, 3), &[30]);
        assert_eq!(&ops[start..], &[40, 50]);
    }

    #[test]
    fn mip_slots_survive_failed_resolutions_and_index_growth() {
        let mut seen = Vec::new();
        let mut index = FastMap::default();
        let key = |i: usize| (i + 3) * 64;
        let key_of = |value: &usize| *value;
        for i in 0..=2 * MIP_SCAN {
            let k = key(i);
            let failed = mip_texture_slot(&mut seen, &mut index, k, key_of, || None);
            assert_eq!(failed, None);
            assert_eq!(seen.len(), i);
            assert!(!index.contains_key(&k));
            if i <= MIP_SCAN {
                assert_eq!(index.capacity(), 0);
            }
            let slot = mip_texture_slot(&mut seen, &mut index, k, key_of, || Some(k));
            assert_eq!(slot, Some(i));
            if i >= MIP_SCAN {
                assert_eq!(index.len(), i + 1);
            }
            for j in 0..=i {
                let duplicate = || panic!("resolved twice");
                let slot = mip_texture_slot(&mut seen, &mut index, key(j), key_of, duplicate);
                assert_eq!(slot, Some(j));
            }
        }
    }
}

#[cfg(test)]
mod placed_drain_tests;

#[cfg(test)]
mod mips_retire_batch_tests {
    use super::dedup_buffers_by_key;

    #[test]
    fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Buf {
            ptr: usize,
            bytes: usize,
        }

        let arena_a = Buf { ptr: 0x1000, bytes: 32 << 20 };
        let own_b = Buf { ptr: 0x2000, bytes: 12 << 20 };
        let arena_c = Buf { ptr: 0x3000, bytes: 32 << 20 };

        let input = [arena_a, arena_a, own_b, arena_a, arena_c, own_b];
        let (unique, total_bytes) = dedup_buffers_by_key(input, |b| b.ptr, |b| b.bytes);

        assert_eq!(unique, vec![arena_a, own_b, arena_c]);
        assert_eq!(total_bytes, (32 + 12 + 32) << 20);

        let (empty, empty_bytes) = dedup_buffers_by_key(Vec::<Buf>::new(), |b| b.ptr, |b| b.bytes);
        assert!(empty.is_empty());
        assert_eq!(empty_bytes, 0);
    }
}

#[cfg(test)]
mod removal_report_tests;

/// Move the 5-second frame-meter report onto a dedicated background thread so
/// `Present` never waits on telemetry formatting, callbacks, DXGI queries, or
/// stderr/file flushes (`LARP_ASYNC_METER`, default ON; `=0|off|false|no`
/// disables).
fn parse_async_meter(raw: Option<&str>) -> bool {
    !raw.map(str::trim).is_some_and(|v| {
        matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

fn async_meter() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_async_meter(std::env::var("LARP_ASYNC_METER").ok().as_deref()))
}

type ReportJob = Box<dyn FnOnce(u64, &AtomicBool) + Send + 'static>;

struct ReporterState {
    queue: std::collections::VecDeque<ReportJob>,
    worker: Option<std::thread::JoinHandle<()>>,
    active: bool,
    draining: bool,
    spawn_failed: bool,
}

impl ReporterState {
    const fn new() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            worker: None,
            active: false,
            draining: false,
            spawn_failed: false,
        }
    }
}

#[cfg(test)]
mod async_meter_tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn async_meter_is_on_by_default_and_respects_opt_out() {
        assert!(parse_async_meter(None));
        assert!(parse_async_meter(Some("")));
        assert!(parse_async_meter(Some("1")));
        assert!(parse_async_meter(Some("on")));
        assert!(parse_async_meter(Some("true")));
        for off in ["0", "off", "FALSE", " no "] {
            assert!(!parse_async_meter(Some(off)));
        }
    }

    #[test]
    fn reporter_drains_in_order_and_joins_cleanly() {
        let r: &'static Reporter = Box::leak(Box::new(Reporter::new()));
        let seen = Arc::new(Mutex::new(Vec::new()));
        for tag in 0..3u32 {
            let s = Arc::clone(&seen);
            r.send(Box::new(move |lost, _aborted| {
                s.lock().unwrap().push((tag, lost));
            }));
        }
        let summary_ran = Arc::new(AtomicBool::new(false));
        let sr = Arc::clone(&summary_ran);
        r.finish_then(Duration::from_secs(2), move || {
            sr.store(true, Ordering::SeqCst);
        });
        assert!(summary_ran.load(Ordering::SeqCst));
        assert!(r.lock().worker.is_none(), "JoinHandle must be joined on clean drain");
        assert_eq!(*seen.lock().unwrap(), vec![(0, 0), (1, 0), (2, 0)]);
    }

    #[test]
    fn reporter_bounds_wedged_job_and_never_hangs_shutdown() {
        let r: &'static Reporter = Box::leak(Box::new(Reporter::new()));
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        r.send(Box::new(move |_lost, _aborted| {
            let _ = entered_tx.send(());
            let _ = rx.recv();
        }));
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let summary_ran = Arc::new(AtomicBool::new(false));
        let sr = Arc::clone(&summary_ran);
        r.finish_then(Duration::from_millis(25), move || {
            sr.store(true, Ordering::SeqCst);
        });
        assert!(!summary_ran.load(Ordering::SeqCst), "wedged reporter must skip summary");
        assert!(r.aborted.load(Ordering::SeqCst));
        let _ = tx.send(());
    }
}

#[cfg(test)]
mod plane_ring_tests;

#[cfg(test)]
mod retirement_tests {
    use super::*;
    use std::sync::{Arc, Weak};

    #[test]
    fn deferred_drops_in_order_on_the_caller_with_deferred_unlocked() {
        thread_local! {
            static FIELD: std::cell::RefCell<Option<Mutex<Deferred>>> = const { std::cell::RefCell::new(None) };
            static ORDER: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        struct Probe(usize);
        impl Drop for Probe {
            fn drop(&mut self) {
                FIELD.with_borrow(|field| {
                    assert!(field.as_ref().unwrap().try_lock().unwrap().held.is_empty());
                });
                ORDER.with_borrow_mut(|order| order.push(self.0));
            }
        }
        FIELD.set(Some(Mutex::new(Deferred::default())));
        FIELD.with_borrow(|field| {
            let field = field.as_ref().unwrap();
            let mut d = field.lock().unwrap();
            let step = Probe(1);
            d.copies.push(Step::Host(Box::new(move || { let _ = &step; })));
            d.held.push(Box::new(Probe(2)));
            d.held.push(Box::new(Probe(3)));
            d.ends_at_write = true;
            d.budget_zeroed = true;
            d.indirect_used = 24;
            let capacities = (d.copies.capacity(), d.held.capacity());
            drop(d);

            clear_deferred(field, &std::array::from_fn(|_| HeldSet::default()));
            assert_eq!(ORDER.take(), [1, 2, 3]);
            let d = field.lock().unwrap();
            assert!(d.copies.is_empty() && d.held.is_empty());
            assert_eq!((d.copies.capacity(), d.held.capacity()), capacities);
            assert!(!d.ends_at_write && !d.budget_zeroed && d.indirect_used == 0);
        });
    }

    #[test]
    fn mutex_holds_return_storage_after_unlock() {
        struct VecProbe(Weak<Mutex<Vec<VecProbe>>>);
        impl Drop for VecProbe {
            fn drop(&mut self) {
                assert!(self.0.upgrade().unwrap().try_lock().unwrap().is_empty());
            }
        }
        let holds = Arc::new(Mutex::new(Vec::with_capacity(8)));
        holds.lock().unwrap().push(VecProbe(Arc::downgrade(&holds)));
        clear_mutex_vec(&holds);
        let empty = holds.lock().unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.capacity(), 8);

        struct MapProbe(Weak<Mutex<FastMap<usize, MapProbe>>>);
        impl Drop for MapProbe {
            fn drop(&mut self) {
                assert!(self.0.upgrade().unwrap().try_lock().unwrap().is_empty());
            }
        }
        let map = Arc::new(Mutex::new(FastMap::with_capacity_and_hasher(8, Default::default())));
        map.lock().unwrap().insert(1, MapProbe(Arc::downgrade(&map)));
        clear_mutex_map(&map);
        let empty = map.lock().unwrap();
        assert!(empty.is_empty());
        assert!(empty.capacity() >= 8);
    }

    #[test]
    fn groups_hold_retired_shadows_until_submission_unlocks() {
        struct Probe<'a>(&'a Mutex<[u64; 2]>, &'a AtomicU64);
        impl Drop for Probe<'_> {
            fn drop(&mut self) {
                assert_eq!(*self.0.try_lock().unwrap(), [5, 7]);
                self.1.fetch_add(1, Ordering::Relaxed);
            }
        }
        let marks = Mutex::new([0; 2]);
        let drops = AtomicU64::new(0);
        let mut submitted = SubmissionGuard::lock(&marks);
        for (queue, mark) in [(0, 5), (1, 7)] {
            submitted[queue] = mark;
            submitted.shadows.push(Arc::new(Probe(&marks, &drops)));
            assert!(marks.try_lock().is_err());
            assert_eq!(drops.load(Ordering::Relaxed), 0);
        }
        drop(submitted);
        assert_eq!(drops.load(Ordering::Relaxed), 2);
    }
}

#[cfg(test)]
mod fault_address_tests {
    use super::*;

    #[test]
    fn a_fault_cut_to_48_bits_reads_as_the_sign_extended_address() {
        assert_eq!(sign_extended_fault(0xb802_1004_0000), Some(0xffff_b802_1004_0000));
        assert_eq!(sign_extended_fault(0x8000_0000_0000), Some(0xffff_8000_0000_0000));
        assert_eq!(sign_extended_fault(0xffff_ffff_ffff), Some(u64::MAX));
    }

    #[test]
    fn other_faults_are_taken_as_they_are() {
        for va in [0x1_2345_6000, 0x7fff_ffff_ffff, 0xffff_b802_1004_0000, 0x1_8000_0000_0000] {
            assert_eq!(sign_extended_fault(va), None, "{va:#x}");
        }
    }

    #[test]
    fn the_extended_fault_lands_inside_the_source_it_was_cut_from() {
        let source = (0xffff_b802_1000_0000, 0x10_0000);
        let raw = 0xb802_1004_0000;
        assert!(fault_in(raw, source).ends_with("below its source)"));
        let va = sign_extended_fault(raw).unwrap_or(raw);
        assert_eq!(fault_in(va, source), " (fault at source +0x40000)");
    }
}
