//! Scratch and upload chunks, cut for lists and given back when the card is done.

use super::*;

/// The commands of a copy through a stencil plane's buffer
/// ([`record_twin_copy`]), in order: the buffer's transitions `[to_dest,
/// to_source, to_common]` (`barriers`: one `ResourceBarrier` call), the
/// copy into the buffer (`copy_out`) and out of it (`copy_in`). What
/// `carry` holds (due before the first copy) is recorded in one call with
/// `to_dest`; with `batch` (`LARP_TWIN_BATCH_BARRIERS`) `to_common` is left
/// in `carry` for the caller, to be recorded with what is due behind the
/// copy, else recorded at once. Without `batch` `carry` is empty here
/// ([`HostList::own_use_carried`]): one call per transition, as before.
/// The calls left out against one each: what `carry` held.
pub(super) fn through_sequence<B>(
    carry: &mut Vec<B>,
    batch: bool,
    [to_dest, to_source, to_common]: [B; 3],
    mut barriers: impl FnMut(&[B]),
    copy_out: impl FnOnce(),
    copy_in: impl FnOnce(),
) -> usize {
    let saved = carry.len();
    carry.push(to_dest);
    barriers(carry);
    carry.clear();
    copy_out();
    barriers(std::slice::from_ref(&to_source));
    copy_in();
    if batch {
        carry.push(to_common);
    } else {
        barriers(std::slice::from_ref(&to_common));
    }
    saved
}

/// Records what `carry` holds with `record` in one call (none for nothing)
/// and empties it: [`HostList::record_carried`], [`record_twin_copy`]'s
/// carried transitions ahead of a copy with no barrier of its own. The
/// calls this left out against one each.
pub(super) fn drain_carried<B>(carry: &mut Vec<B>, record: impl FnOnce(&[B])) -> usize {
    if carry.is_empty() {
        return 0;
    }
    record(carry);
    let saved = carry.len() - 1;
    carry.clear();
    saved
}

/// Whether device-removed data is on (`LARP_D3D12_DRED`, in every
/// build): the runtime keeps each list's commands by kind and how far the
/// card came in it, and names what a faulting address lies in. A diagnostics
/// build notes every command for it ([`HostList::note_op`]); a build
/// without, the program of each of the title's draws and dispatches
/// ([`HostList::note_program`]), so the report of either names the programs
/// the card stood in.
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("LARP_D3D12_DRED")
            .is_some_and(|v| !v.to_string_lossy().trim().eq_ignore_ascii_case("hw"))
    })
}

/// Hardware DRED (auto-breadcrumbs + page-fault allocation data + resource
/// names) without disabling `fold_barriers` / `can_park` or emitting markers:
/// enabled by either `LARP_D3D12_DRED=1` or `LARP_D3D12_DRED=hw`.
pub(crate) fn dred_hw_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_D3D12_DRED").is_some())
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
pub(super) static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The indirect budget the lists spent since the last frame line (a run
/// late, as [`MESH_GROUPS`]): the most one list's run spent, and the runs
/// that spent all of it (their later records ran empty).
pub(super) static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Recordings whose card budget was zeroed at their previous close and so
/// recorded no zeroing at their first clamp, and closes that zeroed it
/// (`crate::bubbles`, `LARP_BUDGET_ZERO_AT_CLOSE`), since the last report.
pub(super) static BUDGET_BEGINS_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(super) static BUDGET_CLOSE_ZEROS: AtomicU64 = AtomicU64::new(0);

/// `WriteBufferImmediate` parameters zeroing the budget's words at `at`.
pub(super) fn budget_immediate_zeros(at: u64) -> [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; crate::bubbles::BUDGET_WORDS] {
    std::array::from_fn(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
        Dest: at + (word * size_of::<u32>()) as u64,
        Value: 0,
    })
}

/// Budget words 3 and 4, a run late. Largest 1D FinalGather request and
/// number beyond the split capacity, before clamping or budget exhaustion.
#[cfg(feature = "diagnostics")]
pub(super) static GATHER_ASKED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the clamp noted about the records it bounded (budget words 5 and
/// 6, taken as [`MESH_GROUPS`] is): those whose counts it changed, and
/// all.
pub(super) static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`LARP_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `LARP_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
pub(super) fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_some())
}

/// [`timing`] for the other modules.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_run() -> bool {
    timing()
}

/// The heap a host resource was made in, as the device says
/// (diagnostics): its type, and for a custom heap its memory pool (L0 the
/// PC's memory, L1 the card's) and CPU page property.
#[cfg(feature = "diagnostics")]
pub(crate) fn heap_kind(resource: &ID3D12Resource) -> String {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    if unsafe { resource.GetHeapProperties(Some(&mut heap), None) }.is_err() {
        return "heap unknown (reserved?)".into();
    }
    match heap.Type.0 {
        1 => "default".into(),
        2 => "upload (PC memory)".into(),
        3 => "readback (PC memory)".into(),
        5 => "gpu-upload (card memory)".into(),
        4 => format!(
            "custom {} cpu-page {}",
            match heap.MemoryPoolPreference.0 {
                1 => "L0 (PC memory)",
                2 => "L1 (card memory)",
                _ => "pool unknown",
            },
            match heap.CPUPageProperty.0 {
                1 => "not-available",
                2 => "write-combine",
                3 => "write-back",
                _ => "unknown",
            }
        ),
        t => format!("type {t}"),
    }
}

/// Whether host objects are named: with device-removed data on, whose
/// report names the allocations a page fault hit; with NVIDIA's Aftermath
/// on (`crate::aftermath`, a build with the `aftermath` feature), whose dump names the resource a faulting
/// address lay in, alive or destroyed; or with `LARP_NAME_OBJECTS` set
/// (in every build), for a report taken outside the program: the same dump
/// through Nsight's crash-dump monitor.
/// `crate::aftermath::wanted`, in a build with the `aftermath` feature.
pub(super) fn aftermath_wanted() -> bool {
    #[cfg(feature = "aftermath")]
    return crate::aftermath::wanted();
    #[cfg(not(feature = "aftermath"))]
    false
}

pub(crate) fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        dred_hw_on() || aftermath_wanted() || std::env::var_os("LARP_NAME_OBJECTS").is_some()
    })
}

/// Names a host object for such a report ([`names_on`]).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if names_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
pub(super) struct Counted {
    /// Not reset since it was made.
    pub(super) fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    pub(super) fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    pub(super) fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
pub(super) struct Chunk {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    pub(super) gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    pub(super) card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// A chunk leaves the lists for good (past the spare pool's cap, trimmed
/// idle, or with the pool): every list that held it was reset or dropped
/// after its submissions ran, so the single slots those lists wrote with
/// views of it (`crate::draw`'s raw views, `HostHeap::raw_at_fast` without
/// the slot's reference) were given back at their fences and are not read
/// before they are written again. `crate::shows` is told before the buffer's
/// last reference goes, so its record does not take those released slots
/// for descriptors of a destroyed object (the diagnostics builds' 4 MiB /
/// 256 KiB `shows::on` reports). A slot of any other kind that still shows
/// the buffer is still said.
impl Drop for Chunk {
    fn drop(&mut self) {
        crate::shows::lists_done_with(&self.buffer);
    }
}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
pub(super) struct Scratch {
    pub(super) chunks: Vec<(Chunk, u64)>,
    pub(super) current: usize,
    pub(super) used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(&mut self.chunks);
    }
}

pub(super) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
pub(super) const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them (capped so idle
/// `Pool::Bind` scratch never bloats VRAM). At 64 MiB a gunfight went past it
/// now and then: the chunk freed for it, a kernel call of 5 to 18 ms that
/// other threads' creations wait behind, was made again within seconds.
pub(super) const SPARE_MOST: u64 = 96 << 20;
/// Past [`SPARE_MOST`], chunks are still kept while no more of their size are
/// alive than lists held at once lately ([`Spare::wanted`]), up to this many
/// bytes. Driving through the city holds more than 96 MiB at its peaks some
/// times a second: each chunk freed after one was made again at the next, on
/// a recording thread, a creation of 10 to 110 ms.
pub(super) const SPARE_NEEDED_MOST: u64 = 512 << 20;
/// How long a peak of held chunks counts, at least (twice this at most).
pub(super) const SPARE_PEAK_MS: u64 = 60_000;
/// Tighter admission cap on <=10 GiB GPUs (VODKA `f6426ea`, GPL-3.0-or-later).
pub(super) const SPARE_MOST_TIGHT: u64 = 32 << 20;

/// Initial slab size for `HostList::card_constants` (`256 KiB`), avoiding a
/// permanent 1 MiB per-list allocation for lists with a few constant copies.
pub(super) const CARD_CONST_FIRST: u64 = 256 << 10;
/// Overflow slab size for `HostList::card_constants` (`1 MiB`).
pub(super) const CARD_CONST_FULL: u64 = 1 << 20;
/// Global spare VRAM cap for pooled `card_constants` slabs (`32 MiB`).
/// Excess slabs returned on `HostList::reset()` / `Drop` are released outside
/// the pool lock instead of hoarded.
pub(super) const CARD_CONST_SPARE_MOST: u64 = 32 << 20;

/// Pressure-window and cooldown lengths (in frames) for two-window cold
/// `Pool::Bind` trimming during gameplay (VODKA `6cf4b1b` + `f6426ea`,
/// GPL-3.0-or-later).
pub(super) const PRESSURE_WINDOW: u64 = 45;
pub(super) const ALLOCATION_COOLDOWN: u64 = 90;

pub(super) static SPARE_CARD_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static CARD_CONST_SPARE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static BIND_TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(super) fn bind_trimmed(bytes: u64) {
    BIND_TRIMMED_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

// Both pools pop the hot end. Extract only a bounded number from the cold
// end, preserving order and never releasing the removed resources here
// (VODKA `6cf4b1b` / `f6426ea`, GPL-3.0-or-later).
pub(super) fn drain_cold<T>(bin: &mut Vec<T>, count: usize, eligible: fn(&T) -> bool, removed: &mut Vec<T>) {
    if count != 0 {
        removed.extend(bin.extract_if(.., |c| eligible(c)).take(count));
    }
}

/// A spare pool no list took from for longer than this is trimmed to
/// its idle floor ([`trim_idle_spares`], from [`sweep`]).
pub(super) const SPARE_IDLE_MS: u64 = 10_000;
/// Scratch spare bytes kept through an idle stretch (of [`SPARE_MOST`]).
pub(super) const SPARE_IDLE_KEEP: u64 = 16 << 20;
/// `card_constants` spare bytes kept through an idle stretch (of
/// [`CARD_CONST_SPARE_MOST`]).
pub(super) const CARD_CONST_IDLE_KEEP: u64 = 8 << 20;

/// `LARP_SPARE_IDLE_TRIM=0` (or `off`, `false`, `no`) keeps idle `Pool::Bind`
/// spares at their caps. Default on.
pub(super) fn spare_idle_trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| spare_idle_trim_asked(std::env::var("LARP_SPARE_IDLE_TRIM").ok().as_deref()))
}

/// `LARP_BIND_SPARE_TRIM=0` (or `off`, `false`, `no`) disables active-gameplay
/// two-window cold/pressure trimming of `Pool::Bind` spares (VODKA `f6426ea`,
/// GPL-3.0-or-later). Default on.
pub(super) fn bind_spare_trim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| spare_idle_trim_asked(std::env::var("LARP_BIND_SPARE_TRIM").ok().as_deref()))
}

pub(super) fn spare_idle_trim_asked(v: Option<&str>) -> bool {
    !v.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Pops spares, oldest first and large ones before small, until `bytes` is
/// at most `keep`. What it pops is returned so the caller frees it outside
/// the pool lock.
pub(super) fn trim_stacks<T>(
    first: &mut Vec<T>,
    full: &mut Vec<T>,
    bytes: &mut u64,
    (first_size, full_size): (u64, u64),
    keep: u64,
) -> Vec<(T, u64)> {
    let mut out = Vec::new();
    for (stack, size) in [(full, full_size), (first, first_size)] {
        let n = bytes.saturating_sub(keep).div_ceil(size).min(stack.len() as u64) as usize;
        *bytes -= n as u64 * size;
        out.extend(stack.drain(..n).map(|t| (t, size)));
    }
    out
}

/// Whether a pool last taken from at `used_ms` has idled past [`SPARE_IDLE_MS`].
pub(super) fn spare_idle(used_ms: u64, now: u64) -> bool {
    now.saturating_sub(used_ms) > SPARE_IDLE_MS
}

/// Global spare pool for `card_constants` device-local `Pool::Bind` slabs,
/// mirroring [`Spare`] with a tight [`CARD_CONST_SPARE_MOST`] VRAM cap and
/// pressure/16 MiB cooldown-escape trim (VODKA `6cf4b1b`, GPL-3.0-or-later).
pub(super) struct CardConstPool<T> {
    pub(super) first: Vec<T>,
    pub(super) full: Vec<T>,
    pub(super) bytes: u64,
    /// [`now_ms`] at the last take ([`trim_idle_spares`]).
    pub(super) used_ms: u64,
    pub(super) min_unused: [usize; 2],
    pub(super) window_frame: u64,
    pub(super) last_alloc_frame: u64,
}

impl<T> CardConstPool<T> {
    pub(super) fn new() -> Self {
        Self {
            first: Vec::with_capacity((CARD_CONST_SPARE_MOST / CARD_CONST_FIRST) as usize),
            full: Vec::with_capacity((CARD_CONST_SPARE_MOST / CARD_CONST_FULL) as usize),
            bytes: 0,
            used_ms: 0,
            min_unused: [0; 2],
            window_frame: 0,
            last_alloc_frame: 0,
        }
    }

    /// Past [`SPARE_IDLE_MS`] without a take, trims to `keep` bytes.
    pub(super) fn trim_idle(&mut self, now: u64, keep: u64) -> Vec<(T, u64)> {
        if self.bytes <= keep || !spare_idle(self.used_ms, now) {
            return Vec::new();
        }
        let out = trim_stacks(&mut self.first, &mut self.full, &mut self.bytes, (CARD_CONST_FIRST, CARD_CONST_FULL), keep);
        self.min_unused[0] = self.min_unused[0].min(self.first.len());
        self.min_unused[1] = self.min_unused[1].min(self.full.len());
        out
    }

    /// VODKA `6cf4b1b` (GPL-3.0-or-later): under VRAM pressure, trims surplus
    /// `card_constants` slabs that stayed unused across [`PRESSURE_WINDOW`],
    /// escaping [`ALLOCATION_COOLDOWN`] whenever pool bytes exceed 16 MiB.
    pub(super) fn trim(&mut self, frame: u64) -> Vec<T> {
        let mut removed = Vec::new();
        if frame.saturating_sub(self.window_frame) < PRESSURE_WINDOW {
            return removed;
        }
        if frame.saturating_sub(self.last_alloc_frame) >= ALLOCATION_COOLDOWN || self.bytes > (16 << 20) {
            let mut budget = self.bytes.saturating_sub(8 << 20).min(8 << 20);
            for (i, bin, size) in [(1, &mut self.full, CARD_CONST_FULL), (0, &mut self.first, CARD_CONST_FIRST)] {
                let n = self.min_unused[i].saturating_sub(2).min((budget / size) as usize);
                drain_cold(bin, n, |_| true, &mut removed);
                budget -= n as u64 * size;
                self.bytes -= n as u64 * size;
            }
        }
        self.min_unused = [self.first.len(), self.full.len()];
        self.window_frame = frame;
        removed
    }

    pub(super) fn take(&mut self, size: u64) -> Option<T> {
        let slab = match size {
            CARD_CONST_FIRST => self.first.pop()?,
            CARD_CONST_FULL => self.full.pop()?,
            _ => return None,
        };
        let bin = usize::from(size == CARD_CONST_FULL);
        let remaining = if bin == 0 { self.first.len() } else { self.full.len() };
        self.min_unused[bin] = self.min_unused[bin].min(remaining);
        self.bytes -= size;
        Some(slab)
    }

    /// Admits returned slabs up to [`CARD_CONST_SPARE_MOST`]. Excess slabs
    /// remain in `slabs` so the caller drops their COM resources outside the lock.
    pub(super) fn give(&mut self, slabs: &mut Vec<(T, u64)>) {
        let kept = slabs.extract_if(.., |&mut (_, size)| {
            if !matches!(size, CARD_CONST_FIRST | CARD_CONST_FULL)
                || size > CARD_CONST_SPARE_MOST - self.bytes
            {
                return false;
            }
            self.bytes += size;
            true
        });
        for (slab, size) in kept {
            if size == CARD_CONST_FIRST {
                self.first.push(slab);
            } else {
                self.full.push(slab);
            }
        }
    }
}

pub(super) static CARD_CONST_SPARE: std::sync::LazyLock<Mutex<CardConstPool<ID3D12Resource>>> =
    std::sync::LazyLock::new(|| Mutex::new(CardConstPool::new()));

pub(super) fn take_card_const_slab(host: &Host, size: u64) -> Option<ID3D12Resource> {
    let taken = {
        let mut spare = CARD_CONST_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.used_ms = now_ms();
        let slab = spare.take(size);
        if slab.is_none() && matches!(size, CARD_CONST_FIRST | CARD_CONST_FULL) {
            spare.last_alloc_frame = crate::frame::current();
        }
        CARD_CONST_SPARE_BYTES.store(spare.bytes, Ordering::Relaxed);
        slab
    };
    if let Some(slab) = taken {
        return Some(slab);
    }
    let buffer = host.uav_buffer(Pool::Bind, size)?;
    name(&buffer, || "list constants on the card".into());
    Some(buffer)
}

/// Detach active slabs before taking the global pool lock or releasing COM
/// references. This is also used by lists dropped without a final reset.
pub(super) fn return_card_constants(constants: &Mutex<CardConstants>) {
    let _zone = larp_tracy::zone!("list: constant buffers given back");
    let mut slabs = {
        let mut active = constants.lock().unwrap_or_else(|e| e.into_inner());
        active.used = 0;
        active.readable = false;
        std::mem::take(&mut active.slabs)
    };
    if !slabs.is_empty() {
        let mut spare = CARD_CONST_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.give(&mut slabs);
        CARD_CONST_SPARE_BYTES.store(spare.bytes, Ordering::Relaxed);
    }
    // Excess buffers go outside both locks.
    crate::renderopt::hand_over(slabs.into_iter().map(|(slab, size)| (PooledBuffer(slab), size)).collect());
}

/// Per-list active `card_constants` slabs. Returns all slabs to
/// [`CARD_CONST_SPARE`] on `reset()` and `Drop` (zero pinned VRAM on idle lists).
#[derive(Default)]
pub(super) struct CardConstants {
    pub(super) slabs: Vec<(ID3D12Resource, u64)>,
    pub(super) used: u64,
    pub(super) readable: bool,
}

impl CardConstants {
    pub(super) fn alloc(&mut self, host: &Host, room: u64) -> Option<(&ID3D12Resource, u64, bool)> {
        if let Some((_, cap)) = self.slabs.last()
            && self.used + room <= *cap
        {
            let at = self.used;
            self.used += room;
            let was_readable = self.readable;
            return Some((&self.slabs.last()?.0, at, was_readable));
        }
        let size = if self.slabs.is_empty() && room <= CARD_CONST_FIRST {
            CARD_CONST_FIRST
        } else if room <= CARD_CONST_FULL {
            CARD_CONST_FULL
        } else {
            return None;
        };
        let slab = take_card_const_slab(host, size)?;
        self.slabs.push((slab, size));
        self.used = room;
        self.readable = false;
        Some((&self.slabs.last()?.0, 0, false))
    }
}

/// A shared 64 KiB zero-filled upload buffer used by `HostList::card_srv_padded`
/// to zero-pad truncated promoted constant-offset root SRVs without touching
/// `shadow.rs`.
pub(super) fn zeros_copy_source(host: &Host) -> Option<&'static ID3D12Resource> {
    static ZEROS: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    ZEROS
        .get_or_init(|| {
            const LEN: u64 = 0x1_0000;
            let (buffer, data) = host.upload_buffer(Pool::Bind, LEN)?;
            name(&buffer, || "promoted root SRV zero-pad source".into());
            // SAFETY: upload buffer mapped for `LEN` bytes, zero-initialized once.
            unsafe { std::ptr::write_bytes(data, 0, LEN as usize) };
            Some(buffer)
        })
        .as_ref()
}

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is in the PC's memory, and every draw's constants would be
/// read over the bus. A buffer asked for in a GPU upload heap is in the
/// card's memory. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory. Lists ask for
/// it on the threads that record them, up to eight of those at once, and a
/// buffer of its own held them for up to 38 ms while playing: it is a piece of
/// a heap that stands ready where one has room.
#[track_caller]
pub(super) fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let mut made = host.card_mapped_piece(Pool::Bind, size, false);
    if made.is_none() {
        made = host.card_mapped_buffer(Pool::Bind, size);
        if made.is_some() {
            crate::made::at("card-mapped buffer", size);
        }
    }
    if let Some(made) = made {
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some(made);
    }
    host.upload_buffer(Pool::Bind, size)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TrimPressure {
    Calm,
    Target,
    OverBudget,
}

/// The two sizes handed out by HostList::scratch_at share one byte limit.
/// Keep the most recently returned chunk of each size at the end of its stack.
/// Tight-budget admission cap (`SPARE_MOST_TIGHT`) and two-window cold trim
/// ported from VODKA `6cf4b1b` + `f6426ea` (GPL-3.0-or-later).
pub(super) struct Spare<T> {
    pub(super) first: Vec<T>,
    pub(super) full: Vec<T>,
    pub(super) bytes: u64,
    pub(super) card_bytes: u64,
    pub(super) is_card: fn(&T) -> bool,
    pub(super) unused: [usize; 2],
    pub(super) min_unused: [usize; 2],
    pub(super) prev_min: [usize; 2],
    pub(super) window_frame: u64,
    pub(super) last_alloc_frame: [u64; 2],
    pub(super) cap: u64,
    /// [`now_ms`] at the last take ([`trim_idle_spares`]).
    pub(super) used_ms: u64,
    /// Chunks of each size lists hold now, the most they held at once in the
    /// last whole stretch of [`SPARE_PEAK_MS`] and in this one, and this
    /// one's start.
    pub(super) held: [usize; 2],
    pub(super) peaks: [[usize; 2]; 2],
    pub(super) peak_ms: u64,
}

impl<T> Spare<T> {
    #[cfg(test)]
    pub(super) fn new() -> Self {
        Self::with_card(|_| false)
    }

    #[cfg(test)]
    pub(super) fn with_card(is_card: fn(&T) -> bool) -> Self {
        Self::with_budget(is_card, false)
    }

    pub(super) fn with_budget(is_card: fn(&T) -> bool, tight: bool) -> Self {
        // Preallocate both stacks so returns never grow them under the lock.
        let cap = if tight { SPARE_MOST_TIGHT } else { SPARE_MOST };
        Spare {
            first: Vec::with_capacity((cap / SCRATCH_FIRST) as usize),
            full: Vec::with_capacity((if tight { cap } else { SPARE_NEEDED_MOST } / SCRATCH_CHUNK) as usize),
            bytes: 0,
            card_bytes: 0,
            is_card,
            unused: [0; 2],
            min_unused: [0; 2],
            prev_min: [0; 2],
            window_frame: 0,
            last_alloc_frame: [0; 2],
            cap,
            used_ms: 0,
            held: [0; 2],
            peaks: [[0; 2]; 2],
            peak_ms: 0,
        }
    }

    /// A list is to hold one more chunk of `size` (kept or made), at `now`.
    pub(super) fn wanted(&mut self, size: u64, now: u64) {
        let past = now.saturating_sub(self.peak_ms);
        if past >= SPARE_PEAK_MS {
            self.peaks = [if past < 2 * SPARE_PEAK_MS { self.peaks[1] } else { self.held }, self.held];
            self.peak_ms = now;
        }
        let bin = usize::from(size == SCRATCH_CHUNK);
        self.held[bin] += 1;
        self.peaks[1][bin] = self.peaks[1][bin].max(self.held[bin]);
    }

    /// The most chunks of a size lists held at once lately.
    pub(super) fn needed(&self, bin: usize) -> usize {
        self.peaks[0][bin].max(self.peaks[1][bin])
    }

    /// Past [`SPARE_IDLE_MS`] without a take, trims to `keep` bytes.
    pub(super) fn trim_idle(&mut self, now: u64, keep: u64) -> Vec<(T, u64)> {
        if self.bytes <= keep || !spare_idle(self.used_ms, now) {
            return Vec::new();
        }
        let out = trim_stacks(&mut self.first, &mut self.full, &mut self.bytes, (SCRATCH_FIRST, SCRATCH_CHUNK), keep);
        for (chunk, size) in &out {
            if (self.is_card)(chunk) {
                self.card_bytes -= *size;
                let bin = usize::from(*size == SCRATCH_CHUNK);
                self.unused[bin] -= 1;
                self.min_unused[bin] = self.min_unused[bin].min(self.unused[bin]);
            }
        }
        out
    }

    /// VODKA `6cf4b1b` + `f6426ea` (GPL-3.0-or-later): trims card-resident
    /// scratch chunks that stayed unused across two consecutive windows (even
    /// during allocation cooldown) or across one window under VRAM pressure
    /// once cooldown has elapsed.
    pub(super) fn trim(&mut self, frame: u64, level: TrimPressure) -> Vec<T> {
        let pressure = level != TrimPressure::Calm;
        let window = if pressure { PRESSURE_WINDOW } else { 120 };
        let mut removed = Vec::new();
        if frame.saturating_sub(self.window_frame) < window {
            return removed;
        }
        let floor = if level == TrimPressure::OverBudget { 8 << 20 } else { 16 << 20 };
        let mut budget = self.card_bytes.saturating_sub(floor).min(4 * SCRATCH_CHUNK);
        // What the peaks lately needed goes only when the card is full: it
        // would be made again at the next one.
        let keep = [0, 1].map(|i| {
            if level == TrimPressure::OverBudget { 1 } else { self.needed(i).saturating_sub(self.held[i]).max(1) }
        });
        for (i, bin, size) in [(1, &mut self.full, SCRATCH_CHUNK), (0, &mut self.first, SCRATCH_FIRST)] {
            let ready = frame.saturating_sub(self.last_alloc_frame[i]) >= ALLOCATION_COOLDOWN;
            let cold = self.prev_min[i].min(self.min_unused[i]);
            let unused = if pressure && ready { self.min_unused[i] } else { cold };
            let n = unused.saturating_sub(1).min(bin.len().saturating_sub(keep[i])).min((budget / size) as usize);
            drain_cold(bin, n, self.is_card, &mut removed);
            self.unused[i] -= n;
            self.min_unused[i] -= n;
            let bytes = n as u64 * size;
            self.bytes -= bytes;
            self.card_bytes -= bytes;
            budget -= bytes;
        }
        self.prev_min = self.min_unused;
        self.min_unused = self.unused;
        self.window_frame = frame;
        removed
    }

    pub(super) fn take(&mut self, size: u64) -> Option<T> {
        let chunk = match size {
            SCRATCH_FIRST => self.first.pop()?,
            SCRATCH_CHUNK => self.full.pop()?,
            _ => return None,
        };
        self.bytes -= size;
        if (self.is_card)(&chunk) {
            self.card_bytes -= size;
            let bin = usize::from(size == SCRATCH_CHUNK);
            self.unused[bin] -= 1;
            self.min_unused[bin] = self.min_unused[bin].min(self.unused[bin]);
        }
        Some(chunk)
    }

    /// Admit chunks in return order. Leave the rest in the caller's vector
    /// so their resources can be freed after unlocking the pool.
    pub(super) fn give(&mut self, chunks: &mut Vec<(T, u64)>) {
        let cap = self.cap;
        // (a tight card's cap holds as it is)
        let most = if cap < SPARE_MOST { cap } else { SPARE_NEEDED_MOST };
        let mut spares = [self.first.len(), self.full.len()];
        let kept = chunks.extract_if(.., |&mut (_, size)| {
            if !matches!(size, SCRATCH_FIRST | SCRATCH_CHUNK) {
                return false;
            }
            let bin = usize::from(size == SCRATCH_CHUNK);
            self.held[bin] = self.held[bin].saturating_sub(1);
            let needed = self.held[bin] + spares[bin] < self.peaks[0][bin].max(self.peaks[1][bin]);
            if size > if needed { most } else { cap }.saturating_sub(self.bytes) {
                return false;
            }
            spares[bin] += 1;
            self.bytes += size;
            true
        });
        for (chunk, size) in kept {
            if (self.is_card)(&chunk) {
                self.card_bytes += size;
                self.unused[usize::from(size == SCRATCH_CHUNK)] += 1;
            }
            if size == SCRATCH_FIRST {
                self.first.push(chunk);
            } else {
                self.full.push(chunk);
            }
        }
    }
}

/// Scratch chunks made since the last report, by size.
pub(super) static CHUNKS_MADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The lists' scratch chunks, small and large, for the periodic card memory
/// line: held by lists, spare, the most held at once lately, and made since
/// the last call.
pub(crate) fn scratch_figures() -> [[u64; 2]; 4] {
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let each = |f: &dyn Fn(usize) -> usize| [f(0) as u64, f(1) as u64];
    [
        each(&|i| spare.held[i]),
        [spare.first.len() as u64, spare.full.len() as u64],
        each(&|i| spare.needed(i)),
        CHUNKS_MADE.each_ref().map(|n| n.swap(0, Ordering::Relaxed)),
    ]
}

/// Scratch chunks no list holds.
pub(super) static SPARE: std::sync::LazyLock<Mutex<Spare<Chunk>>> =
    std::sync::LazyLock::new(|| Mutex::new(Spare::with_budget(|c: &Chunk| c.card, crate::cardmem::tight_budget())));

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
pub(super) fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    let taken = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_ms();
        spare.used_ms = now;
        spare.wanted(size, now);
        let chunk = spare.take(size);
        if chunk.is_none() && matches!(size, SCRATCH_FIRST | SCRATCH_CHUNK) {
            CHUNKS_MADE[usize::from(size == SCRATCH_CHUNK)].fetch_add(1, Ordering::Relaxed);
            spare.last_alloc_frame[usize::from(size == SCRATCH_CHUNK)] = crate::frame::current();
        }
        SPARE_CARD_BYTES.store(spare.card_bytes, Ordering::Relaxed);
        chunk
    };
    if let Some(chunk) = taken {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let Some((buffer, data)) = scratch_buffer(host, size) else {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let held = &mut spare.held[usize::from(size == SCRATCH_CHUNK)];
        *held = held.saturating_sub(1);
        return None;
    };
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    // SAFETY: as above; a plain query.
    let card = unsafe {
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        buffer.GetHeapProperties(Some(&mut heap), None).is_ok() && heap.Type.0 == 5 // GPU_UPLOAD
    };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] (or
/// [`SPARE_MOST_TIGHT`] on tight-budget GPUs) and without the pool.
pub(super) fn give_chunks(chunks: &mut Vec<(Chunk, u64)>) {
    let _zone = larp_tracy::zone!("list: scratch chunks given back");
    if !chunks.is_empty() {
        let cap = if crate::cardmem::tight_budget() { SPARE_MOST_TIGHT } else { SPARE_MOST };
        SPARE.lock().unwrap_or_else(|e| e.into_inner()).cap = cap;
        crate::renderopt::hand_over(give_chunks_to(chunks, &SPARE, &ALIVE));
    }
}

pub(super) fn trim_scratch<T>(spare: &Mutex<Spare<T>>, alive: &[AtomicU64; 8], frame: u64, pressure: TrimPressure) {
    let removed = {
        let mut pool = spare.lock().unwrap_or_else(|e| e.into_inner());
        let before = pool.card_bytes;
        let removed = pool.trim(frame, pressure);
        if !removed.is_empty() {
            let bytes = before - pool.card_bytes;
            for i in [1, 3] {
                alive[i].fetch_sub(removed.len() as u64, Ordering::Relaxed);
                alive[i + 1].fetch_sub(bytes, Ordering::Relaxed);
            }
            SPARE_CARD_BYTES.store(pool.card_bytes, Ordering::Relaxed);
            bind_trimmed(bytes);
        }
        removed
    };
    drop(removed);
}

/// Once a second ([`sweep`]), runs active-gameplay two-window cold & pressure
/// `Pool::Bind` trimming (VODKA `6cf4b1b` + `f6426ea`, GPL-3.0-or-later) and
/// 10-second full-idle trimming on the `larp-bind-trim` worker thread.
/// If the worker is busy or unavailable the sweep is skipped, never done on
/// the submitting thread.
pub(super) fn trim_idle_spares() {
    static PRESSURE: AtomicBool = AtomicBool::new(false);
    let active_trim = bind_spare_trim();
    let idle_trim = spare_idle_trim();
    if !active_trim && !idle_trim {
        return;
    }
    let figures = crate::cardmem::figures();
    let over = figures.is_some_and(|f| f.budget != 0 && f.used > f.target());
    let pressure = if !PRESSURE.swap(over, Ordering::Relaxed) || !over {
        TrimPressure::Calm
    } else if figures.is_some_and(|f| f.over_budget()) {
        TrimPressure::OverBudget
    } else {
        TrimPressure::Target
    };
    static WORKER: OnceLock<Option<std::sync::mpsc::SyncSender<(u64, TrimPressure, bool, bool)>>> = OnceLock::new();
    if let Some(worker) = WORKER.get_or_init(|| bind_trim_worker(trim_bind_on_worker)) {
        let _ = worker.try_send((now_ms(), pressure, active_trim, idle_trim));
    }
}

/// A worker for [`trim_idle_spares`] that runs `trim` for each message posted.
pub(super) fn bind_trim_worker<M: Send + 'static>(
    mut trim: impl FnMut(M) + Send + 'static,
) -> Option<std::sync::mpsc::SyncSender<M>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("larp-bind-trim".into())
        .spawn(move || {
            while let Ok(msg) = rx.recv() {
                trim(msg);
            }
        })
        .inspect_err(|e| tracing::warn!(error = %e, "could not start Bind trim worker"))
        .ok()?;
    Some(tx)
}

pub(super) fn trim_bind_on_worker((now, pressure, active_trim, idle_trim): (u64, TrimPressure, bool, bool)) {
    if active_trim {
        let frame = crate::frame::current();
        // A card with room keeps the chunks a fight takes and gives back:
        // freeing them to make them again stops frames for no gain.
        if pressure != TrimPressure::Calm || crate::cardmem::tight_budget() {
            trim_scratch(&SPARE, &ALIVE, frame, pressure);
        }
        if pressure != TrimPressure::Calm {
            let removed = {
                let mut pool = CARD_CONST_SPARE.lock().unwrap_or_else(|e| e.into_inner());
                let before = pool.bytes;
                let removed = pool.trim(frame);
                CARD_CONST_SPARE_BYTES.store(pool.bytes, Ordering::Relaxed);
                bind_trimmed(before - pool.bytes);
                removed
            };
            drop(removed);
        }
        let trimmed = BIND_TRIMMED_BYTES.swap(0, Ordering::Relaxed);
        if trimmed != 0 {
            tracing::info!(
                trimmed,
                scratch = SPARE_CARD_BYTES.load(Ordering::Relaxed),
                constants = CARD_CONST_SPARE_BYTES.load(Ordering::Relaxed),
                "idle Bind buffers trimmed (bytes)"
            );
        }
    }
    // A menu or a cutscene is not worth making the chunks again after it
    // while the card has room for them.
    if idle_trim && (pressure != TrimPressure::Calm || crate::cardmem::tight_budget()) {
        let chunks = trim_idle_chunks_in(&SPARE, &ALIVE, now);
        let slabs = {
            let mut pool = CARD_CONST_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let slabs = pool.trim_idle(now, CARD_CONST_IDLE_KEEP);
            CARD_CONST_SPARE_BYTES.store(pool.bytes, Ordering::Relaxed);
            slabs
        };
        if !chunks.is_empty() || !slabs.is_empty() {
            tracing::debug!(
                scratch_mib = chunks.iter().map(|c| c.1).sum::<u64>() >> 20,
                card_constants_mib = slabs.iter().map(|c| c.1).sum::<u64>() >> 20,
                "host: idle Pool::Bind spares trimmed"
            );
        }
        // Both drop here, outside the pool locks.
    }
}

/// Trims `pool`'s idle chunks and takes them out of `alive`'s counts (as
/// [`give_chunks_to`] counts them in). The caller drops what is returned.
pub(super) fn trim_idle_chunks_in<T>(pool: &Mutex<Spare<T>>, alive: &[AtomicU64; 8], now: u64) -> Vec<(T, u64)> {
    let trimmed = {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        let trimmed = spare.trim_idle(now, SPARE_IDLE_KEEP);
        SPARE_CARD_BYTES.store(spare.card_bytes, Ordering::Relaxed);
        trimmed
    };
    if !trimmed.is_empty() {
        let (count, bytes) = (trimmed.len() as u64, trimmed.iter().map(|c| c.1).sum::<u64>());
        alive[1].fetch_sub(count, Ordering::Relaxed);
        alive[2].fetch_sub(bytes, Ordering::Relaxed);
        alive[3].fetch_sub(count, Ordering::Relaxed);
        alive[4].fetch_sub(bytes, Ordering::Relaxed);
    }
    trimmed
}

/// Gives `chunks` to `pool`; those it has no room for come back, for the
/// caller to let go outside the pool's lock.
pub(super) fn give_chunks_to<T>(chunks: &mut Vec<(T, u64)>, pool: &Mutex<Spare<T>>, alive: &[AtomicU64; 8]) -> Vec<(T, u64)> {
    {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        let (count, bytes) = (chunks.len(), spare.bytes);
        spare.give(chunks);
        SPARE_CARD_BYTES.store(spare.card_bytes, Ordering::Relaxed);
        if chunks.len() != count {
            alive[3].fetch_add((count - chunks.len()) as u64, Ordering::Relaxed);
            alive[4].fetch_add(spare.bytes - bytes, Ordering::Relaxed);
        }
    }
    if !chunks.is_empty() {
        alive[1].fetch_sub(chunks.len() as u64, Ordering::Relaxed);
        // Match the atomic counter's wrapping arithmetic even for rejected sizes.
        let released = chunks.iter().fold(0u64, |sum, c| sum.wrapping_add(c.1));
        alive[2].fetch_sub(released, Ordering::Relaxed);
    }
    // Keep at most four empty slots per list (160 bytes on x64) for the
    // next recording.
    if chunks.capacity() > 4 { std::mem::take(chunks) } else { chunks.drain(..).collect() }
}

/// Off-lock submission prep, WDDM batching and the reapers
/// (adapted from larp-more-better v0.6.3, GPL-3.0-or-later).
#[cfg(test)]
pub(super) mod offlock_prep_tests {
    use super::*;
    use submit_batch::Batching;

    #[test]
    fn wddm_batch_gathers_only_synchronous_submissions_that_would_send_one_by_one() {
        // A synchronous submission's helpers are flushed in one call.
        assert_eq!(wddm_batching(Batching::Separate, false, true, true), Batching::Flush);
        // Switched off, or with coalesced sends off: as before.
        assert_eq!(wddm_batching(Batching::Separate, false, true, false), Batching::Separate);
        assert_eq!(wddm_batching(Batching::Separate, false, false, true), Batching::Separate);
        // A submission sent ahead keeps what `submit_batch` chose.
        for b in [Batching::Separate, Batching::Prepend, Batching::Flush] {
            assert_eq!(wddm_batching(b, true, true, true), b);
        }
        // The real choice for a synchronous graphics submission.
        let base = submit_batch::batching(false, false, true, true, true);
        assert_eq!(base, Batching::Separate);
        assert_eq!(wddm_batching(base, false, true, true), Batching::Flush);
    }

    fn host_steps(n: usize) -> Vec<Step> {
        (0..n).map(|_| Step::Host(Box::new(|| {}))).collect()
    }

    #[test]
    fn span_prep_covers_short_clean_and_stale_recordings_without_a_device() {
        let mut prep = SpanPrep::default();
        prep.close(&host_steps(CLOSE_PREP_MIN_STEPS - 1));
        assert!(prep.closed_len.is_none(), "short recordings are scanned at submission");

        let mut clean = host_steps(CLOSE_PREP_MIN_STEPS * 2);
        prep.close(&clean);
        assert_eq!(prep.closed_len, Some(clean.len()));
        assert!(prep.spans.is_empty() && prep.writes.is_empty());

        let mut copies = SubmitCopies::default();
        assert!(copies.gather_spans_prepped(0, &clean, &prep));
        assert!(copies.spans.is_empty() && copies.writes.is_empty());

        // Steps appended after the close are scanned on their own.
        clean.push(Step::Run(Box::new(|| {})));
        assert!(copies.gather_spans_prepped(0, &clean, &prep));

        // A recording shorter than the summary (it cannot be the one the
        // summary is of): nothing gathered, the caller scans it.
        assert!(!copies.gather_spans_prepped(0, &host_steps(3), &prep));
        assert!(copies.spans.is_empty() && copies.writes.is_empty());

        prep.clear();
        assert!(prep.closed_len.is_none());
        assert!(!copies.gather_spans_prepped(0, &clean, &prep));
    }

    #[test]
    fn a_cleared_recording_drops_its_span_summary() {
        let mut deferred = Deferred::default();
        deferred.copies = host_steps(CLOSE_PREP_MIN_STEPS);
        deferred.span_prep.get_or_insert_with(Default::default).close(&deferred.copies);
        assert!(deferred.span_prep.as_ref().unwrap().closed_len.is_some());
        deferred.clear();
        assert!(deferred.span_prep.as_ref().unwrap().closed_len.is_none());
        assert!(deferred.copies.is_empty());
    }

    #[test]
    fn late_admission_does_not_wait_when_the_line_has_room() {
        LATE_FULL.store(false, Ordering::Relaxed);
        late_admission();
        assert!(!LATE_FULL.load(Ordering::Relaxed));
    }

    #[test]
    fn released_leases_take_the_completed_prefix_only() {
        let mut pool = [(1, Some(11)), (3, Some(33)), (2, Some(22))];
        let taken = completed_leases(pool.iter_mut().map(|(n, l)| (*n, l)), 2);
        assert_eq!(taken, [11, 22]);
        assert_eq!(pool[1].1, Some(33));
    }

    /// The spans a submission gathers from close-time summaries (with steps
    /// appended after the close, and lists repeated) are the spans a scan of
    /// the steps gathers, in the same order.
    #[test]
    #[ignore = "requires an isolated D3D12 device and buffer registry"]
    fn prepped_spans_match_a_scan_of_the_steps() {
        let _ = host().expect("D3D12 host");
        let (a, b) = ([0u8; 4096], [0u8; 4096]);
        let (base_a, base_b) = (a.as_ptr() as usize, b.as_ptr() as usize);
        crate::shadow::register(1, base_a as u64, a.len() as u64);
        crate::shadow::register(2, base_b as u64, b.len() as u64);
        let sa = crate::shadow::find(base_a as u64, 64).unwrap();
        let sb = crate::shadow::find(base_b as u64, 64).unwrap();
        let ask = |n| Ask::sized(crate::askwhy::Who::HeapViews, n);
        let mut first = Vec::new();
        for i in 0..CLOSE_PREP_MIN_STEPS {
            first.push(Step::Refresh(sb.clone(), base_b + 64 * i, 32, ask(32)));
            first.push(Step::Host(Box::new(|| {})));
            if i % 5 == 0 {
                first.push(Step::Exact(sa.clone(), base_a + 512 + 8 * i, 8, ask(8)));
                first.push(Step::GpuWrite(sa.clone(), base_a + 16 * i, 16));
            }
        }
        let mut prep_first = SpanPrep::default();
        prep_first.close(&first);
        // Appended after the close: a refresh of a, a write of b.
        first.push(Step::Refresh(sa.clone(), base_a + 2048, 64, ask(64)));
        first.push(Step::GpuWrite(sb.clone(), base_b + 8, 8));
        let second: Vec<Step> = (0..CLOSE_PREP_MIN_STEPS)
            .map(|i| Step::Refresh(sa.clone(), base_a + 32 * i, 16, ask(16)))
            .collect();
        let mut prep_second = SpanPrep::default();
        prep_second.close(&second);
        let lists: [(&[Step], &SpanPrep); 3] = [(&first, &prep_first), (&second, &prep_second), (&first, &prep_first)];

        let summary = |c: &SubmitCopies| {
            (
                c.spans.iter().map(|s| (std::sync::Arc::as_ptr(&s.shadow) as usize, s.ask, s.stale)).collect::<Vec<_>>(),
                c.writes.clone(),
            )
        };
        let mut scanned = SubmitCopies::default();
        let mut prepped = SubmitCopies::default();
        for (i, (steps, prep)) in lists.into_iter().enumerate() {
            scanned.gather_spans(i, steps);
            assert!(prepped.gather_spans_prepped(i, steps, prep));
        }
        assert_eq!(summary(&scanned), summary(&prepped));
        assert_eq!(scanned.spans.len(), 2);
        assert!(scanned.writes.len() > 4);
        drop((first, second, scanned, prepped, sa, sb));
        crate::shadow::unregister(1, base_a as u64);
        crate::shadow::unregister(2, base_b as u64);
    }
}
