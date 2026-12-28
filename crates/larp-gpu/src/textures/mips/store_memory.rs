//! The memory mip levels are read into, in size classes.

use super::*;

/// A transient buffer: the destination of one read of a handle.
pub(super) struct Buffer {
    pub(super) handle: u64,
    /// The change it was asked for; none: its bytes are dropped (a handle
    /// not known, or with no change open).
    pub(super) change: Option<u64>,
    /// Its place in the range's image (from the value of the memory field).
    pub(super) offset: u64,
    /// Its bytes: the map's reference, given up when every byte has landed
    /// (module comment, "Release").
    pub(super) memory: Arc<Memory>,
    /// The pieces said landed ([`landed`]): disjoint ranges from its start,
    /// start to end, those that meet or touch joined; the bytes they cover;
    /// whether a request into it failed.
    pub(super) landed: BTreeMap<usize, usize>,
    pub(super) covered: usize,
    pub(super) failed: bool,
    /// With [`kept_check`], a read of a change answered from the store:
    /// what its bytes are compared with.
    pub(super) check: Option<Box<Check>>,
}

/// A transient buffer's bytes, freed with the last reference to them: the
/// map's, and one per storage request that names memory in them, from the
/// request's enqueue to its end ([`Hold`]).
///
/// With the pool ([`read_pool`], `LARP_MIPS_READ_POOL`, default on) the bytes
/// are a block of a power-of-two size class, taken from the blocks earlier
/// buffers gave back where there is one, and given back to them at the end
/// (up to [`POOL_BYTES`]); reused blocks need no clearing: the storage queue writes
/// every byte of a request's destination, those its decode does not reach
/// as zeros (`larp_hle` dstorage `into_destination`), and a buffer is read
/// only once every byte of it has landed from requests that did not fail.
/// The read's thread then neither zeroes nor faults pages in (14 ms in one
/// frame of a trace, under the handles' lock). Off: zeroed bytes of their
/// own, freed at the end, as before.
pub(super) struct Memory {
    pub(super) at: *mut u8,
    pub(super) len: usize,
    /// The block's size: a class's ([`class_of`]) for a pooled one, else
    /// `len`.
    pub(super) cap: usize,
    pub(super) pooled: bool,
}

// SAFETY: plain heap memory, written by the storage workers through their
// requests' destinations (each request its own bytes) and read by the
// detiling once every byte has landed.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// The alignment of a buffer's bytes.
pub(super) const MEMORY_ALIGN: usize = 64;
/// The smallest size class of the pool: 4 KiB.
pub(super) const POOL_MIN_SHIFT: u32 = 12;
/// The classes, 4 KiB to 2 GiB; a larger buffer is not pooled.
pub(super) const POOL_CLASSES: usize = 20;
/// The most bytes the pool keeps for later buffers.
pub(super) const POOL_BYTES: usize = 128 << 20;
/// What an idle sweep leaves in the pool for the next burst. An ADS zoom
/// asks for a burst of finer levels at once (Tequila 0.3.0 feedback): 16 MiB
/// went back to the allocator between bursts and was allocated again.
pub(super) const POOL_WARM_BYTES: usize = 48 << 20;
pub(super) const POOL_IDLE_MS: u64 = 10_000;

/// The class of a buffer of `len` bytes and its block's size; None past
/// the largest.
pub(super) fn class_of(len: usize) -> Option<(usize, usize)> {
    let cap = len.max(1).checked_next_power_of_two()?.max(1 << POOL_MIN_SHIFT);
    let class = (cap.trailing_zeros() - POOL_MIN_SHIFT) as usize;
    (class < POOL_CLASSES).then_some((class, cap))
}

// Bound the time spent detaching small blocks under the upload pool lock.
pub(super) const TRIM_BLOCKS: usize = 256;
pub(super) type TrimBatch = smallvec::SmallVec<[(usize, usize); TRIM_BLOCKS]>;

/// Blocks given back, by class (their addresses), and their bytes.
pub(super) struct Pool {
    pub(super) free: [Vec<usize>; POOL_CLASSES],
    pub(super) bytes: usize,
    // First idle sweep since the last take or return. No clock read per request.
    pub(super) idle_since: Option<u64>,
}

impl Pool {
    pub(super) const fn new() -> Pool {
        Pool { free: [const { Vec::new() }; POOL_CLASSES], bytes: 0, idle_since: None }
    }

    /// A block of `class` given back before.
    pub(super) fn take(&mut self, class: usize, cap: usize) -> Option<usize> {
        self.idle_since = None;
        let at = self.free.get_mut(class)?.pop()?;
        self.bytes -= cap;
        Some(at)
    }

    /// Keeps the block at `at` of `class` for a later buffer; false (the
    /// caller frees it) when the pool holds [`POOL_BYTES`] already.
    pub(super) fn give(&mut self, class: usize, cap: usize, at: usize) -> bool {
        self.idle_since = None;
        if self.bytes + cap > POOL_BYTES {
            return false;
        }
        let Some(free) = self.free.get_mut(class) else { return false };
        free.push(at);
        self.bytes += cap;
        true
    }

    // Detach large classes first. Only blocks returned by their last owner
    // are in the free lists. Keep smaller blocks ready for the next burst.
    pub(super) fn trim_idle(&mut self, now: u64) -> TrimBatch {
        if self.bytes <= POOL_WARM_BYTES || now.saturating_sub(*self.idle_since.get_or_insert(now)) < POOL_IDLE_MS {
            return TrimBatch::new();
        }
        self.detach_above(POOL_WARM_BYTES)
    }

    pub(super) fn detach_above(&mut self, keep: usize) -> TrimBatch {
        let mut removed = TrimBatch::new();
        for (class, free) in self.free.iter_mut().enumerate().rev() {
            if self.bytes <= keep || removed.len() == TRIM_BLOCKS {
                break;
            }
            if free.is_empty() {
                continue;
            }
            let cap = 1usize << (POOL_MIN_SHIFT as usize + class);
            let count = (self.bytes - keep).div_ceil(cap).min(free.len()).min(TRIM_BLOCKS - removed.len());
            removed.extend(free.drain(free.len() - count..).map(|at| (cap, at)));
            self.bytes -= count * cap;
        }
        removed
    }
}

/// Called on the heap release worker. Deallocate outside the pool lock.
pub(crate) fn trim_idle_read_pool() {
    trim_read_pool(false);
}

// A commit refusal also gives back the warm reserve. Cap the work at
// one pool's worth even if a concurrent reader continually returns blocks.
pub(super) fn trim_read_pool(emergency: bool) -> u64 {
    let now = crate::host::now_ms();
    let mut freed = 0;
    while freed < POOL_BYTES {
        let Ok(mut pool) = POOL.try_lock() else { break };
        let removed = if emergency { pool.detach_above(0) } else { pool.trim_idle(now) };
        drop(pool);
        let full = removed.len() == TRIM_BLOCKS;
        for (cap, at) in removed {
            freed += cap;
            let layout = std::alloc::Layout::from_size_align(cap, MEMORY_ALIGN).expect("a class's layout");
            // SAFETY: for_read allocated this class with this layout. Detaching
            // the returned block under the lock transfers sole ownership here.
            unsafe { std::alloc::dealloc(at as *mut u8, layout) };
        }
        if !full {
            break;
        }
    }
    freed as u64
}

pub(super) static POOL: Mutex<Pool> = Mutex::new(Pool::new());
/// Buffers given a block from the pool, and given one of their own
/// (diagnostics).
pub(super) static POOL_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static POOL_MISSES: AtomicU64 = AtomicU64::new(0);

/// Whether read buffers come from the pool ([`Memory`]).
pub(super) fn read_pool() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_MIPS_READ_POOL", "pooled mip read buffers")
}

impl Memory {
    /// `len` bytes (not 0) for a read: a pooled block ([`read_pool`]) or
    /// zeroed bytes of their own. Call with no lock of this module's held.
    pub(super) fn for_read(len: usize) -> Arc<Memory> {
        if read_pool()
            && let Some((class, cap)) = class_of(len)
        {
            let reused = POOL.lock().unwrap_or_else(|e| e.into_inner()).take(class, cap);
            let at = match reused {
                Some(at) => {
                    POOL_HITS.fetch_add(1, Relaxed);
                    at as *mut u8
                }
                None => {
                    POOL_MISSES.fetch_add(1, Relaxed);
                    let layout = std::alloc::Layout::from_size_align(cap, MEMORY_ALIGN).expect("a class's layout");
                    // SAFETY: a layout of non-zero size.
                    let at = unsafe { std::alloc::alloc_zeroed(layout) };
                    if at.is_null() {
                        std::alloc::handle_alloc_error(layout);
                    }
                    at
                }
            };
            let n = POOL_HITS.load(Relaxed) + POOL_MISSES.load(Relaxed);
            if n.is_power_of_two() && n >= 1024 {
                tracing::debug!(
                    hits = POOL_HITS.load(Relaxed),
                    misses = POOL_MISSES.load(Relaxed),
                    "mips: read buffers from the pool"
                );
            }
            return Arc::new(Memory { at, len, cap, pooled: true });
        }
        Memory::zeroed(len)
    }

    /// `len` zeroed bytes.
    pub(super) fn zeroed(len: usize) -> Arc<Memory> {
        let layout = std::alloc::Layout::from_size_align(len.max(1), MEMORY_ALIGN).expect("a buffer's layout");
        // SAFETY: a layout of non-zero size.
        let at = unsafe { std::alloc::alloc_zeroed(layout) };
        if at.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Arc::new(Memory { at, len, cap: len.max(1), pooled: false })
    }

    /// The bytes, to read.
    ///
    /// # Safety
    /// Every byte has landed: no request writes them but one that brings
    /// bytes already landed again (said, [`OUTSIDE`]).
    pub(super) unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: the allocation lives as long as self. The caller guarantees completion.
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // No request holds the bytes any more (this was the last reference):
        // a pooled block goes back for a later buffer.
        if self.pooled
            && let Some((class, cap)) = class_of(self.len)
            && POOL.lock().unwrap_or_else(|e| e.into_inner()).give(class, cap, self.at as usize)
        {
            return;
        }
        let layout = std::alloc::Layout::from_size_align(self.cap, MEMORY_ALIGN).expect("a buffer's layout");
        // SAFETY: the block `for_read` or `zeroed` allocated with this layout,
        // freed only here.
        unsafe { std::alloc::dealloc(self.at, layout) };
    }
}

/// What a storage request whose destination lies in a transient buffer
/// holds, from its enqueue ([`destination`]) to its end ([`landed`], or the
/// request dropped unrun): the buffer's memory, and the bytes of it the
/// request writes, `[from, from + len)` from its start.
pub struct Hold {
    pub(super) memory: Arc<Memory>,
    pub(super) from: usize,
    pub(super) len: usize,
}

/// A read made only for [`kept_check`]: the found texture and what filled
/// it, and what the read brings had the change not been found.
pub(super) struct Check {
    pub(super) name: Name,
    pub(super) key: [u32; 14],
    pub(super) kind: Kind,
    pub(super) shifted: bool,
    pub(super) first: u32,
    pub(super) new: (u32, u32),
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    pub(super) expected: Option<Arc<Hashes>>,
}

/// An index of handles: its next handle's generation and its record.
pub(super) struct Slot {
    pub(super) generation: u16,
    pub(super) record: Option<Record>,
}

#[derive(Default)]
pub(crate) struct Mips {
    pub(super) slots: Vec<Slot>,
    pub(super) free: VecDeque<u32>,
    /// By the address of their bytes.
    pub(super) buffers: BTreeMap<usize, Buffer>,
    pub(super) store: Store,
}

pub(super) static MIPS: RwLock<Option<Mips>> = RwLock::new(None);
/// Lock-free mirror of `MIPS.store.kept_bytes` for frame-thread and worker checks.
pub(super) static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// The kept textures' cap at the store's last look (`LARP_MIP_TRACE`).
pub(super) static KEPT_LIMIT: AtomicU64 = AtomicU64::new(0);

pub(super) fn sync_kept_bytes(m: &mut Mips) {
    // Reuse, compaction and pressure can all drain the cache. A refill,
    // even within the same frame, must start with a fresh budget sample.
    if m.store.limit != 0 && m.store.kept.is_empty() {
        m.store.looked = None;
        m.store.limit = 0;
        KEPT_LIMIT.store(0, Relaxed);
    }
    KEPT_BYTES.store(m.store.kept_bytes, Relaxed);
}

pub(super) fn with_mips<R>(f: impl FnOnce(&mut Mips) -> R) -> R {
    let lock = larp_tracy::zone!("mips: wait for the handles' lock");
    let mut g = MIPS.write().unwrap_or_else(|e| e.into_inner());
    drop(lock);
    let _zone = larp_tracy::zone!("mips: under the handles' lock");
    let m = g.get_or_insert_with(Mips::default);
    drain_sent(m);
    let r = f(m);
    sync_kept_bytes(m);
    r
}

pub(super) fn with_mips_read<R>(f: impl FnOnce(Option<&Mips>) -> R) -> R {
    let g = MIPS.read().unwrap_or_else(|e| e.into_inner());
    f(g.as_ref())
}

/// Buffers registered and not landed: with none, a request's destination
/// is title memory, with no look at the map ([`destination`]).
pub(super) static BUFFERS: AtomicU64 = AtomicU64::new(0);

/// What a drain puts on the queue for the handles (`Host::texture_send`),
/// in the order queued.
pub(crate) enum Op {
    /// Detiled levels into a change's texture: per subresource, the
    /// footprint of its bytes in `buffer`.
    Upload {
        into: Arc<Hosted>,
        // CPU uploads name their source. For SW4KB this holds the actual
        // destination until the host retires it. Its copies are always
        // empty because the batch records its own texture copies in take().
        buffer: ID3D12Resource,
        copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        untile: Option<Box<crate::streamed::UntileBatch>>,
    },
    /// Raw tiled bytes detiled by compute into a copy-ready footprint.
    GpuUpload { into: Arc<Hosted>, subresource: u32, prepared: crate::detile_gpu::Prepared },
    /// Levels a change keeps, from the texture the handle showed into the
    /// change's: (source subresource, destination subresource).
    Copy { from: Arc<Hosted>, into: Arc<Hosted>, subresources: Vec<(u32, u32)> },
    /// `hosted` is the handle's texture from now on: the copies before
    /// this go ahead of the submission whose drain has it, and the slots
    /// showing the handle are made again after them.
    Shows { handle: u64, hosted: Arc<Hosted> },
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Op {}

// Snapshot visibility at enqueue, before Record::shown is replaced. A
// partial landing can be drained before its Shows, so classify uploads too.
// Never take MIPS from take(): producers already hold it when locking OPS.
pub(super) struct PendingOps {
    pub(super) ops: Vec<Op>,
    pub(super) required: Vec<usize>,
    /// Deferred ops in queue order, with the drains each has waited.
    pub(super) held: Vec<(Op, u32)>,
    /// G3 (VODKA v0.7.7 `c4a948a`): the loaded handles' exchanges by
    /// serial, in the same critical section as their `Shows`. The host
    /// passes only handles back to [`sent`]: never reconstruct the
    /// submitted destination from a possibly newer `Record::shown`. One
    /// outstanding destination per live loaded handle: maintenance requires
    /// `readback.on_card(shown)` before another move, and [`free`] cancels an
    /// unsent destination, so slot reuse cannot grow this queue.
    pub(super) loaded: VecDeque<(u64, u64, Arc<Hosted>)>,
    /// The serial of the last loaded exchange queued.
    pub(super) serial: u64,
}
