// Performance changes adapted from VODKA v0.7.7 (d494eb0, 2475487), GPL-3.0-or-later.
//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes). Decodes and large reads share staging.
//! One oversized read can run alone. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination, an address (a request whose destination is physical pages
//! fails, [`execute`]). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
//!
//! File-backed BCPack and large plain zlib requests can reuse decoded bytes
//! across runs ([`store`]). Plain zlib first checks a working set in RAM.
//! Diagnostics builds count the requests and their time ([`stats`]).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use larp_formats::bcpack::{self, Tables};
use larp_gpu::mips::Destination;
use windows_sys::Win32::System::Threading::{
    THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL,
};

mod destinations;
mod inflate_cache;
mod prefetch;
mod shield;
mod stats;
mod store;

use scratch::Scratch;
use stats::{Phase, Served, Stamp};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too, with
    // the flags as given: the workers read these handles at random, so they
    // are not the title's opens to buffer (`files::opens`).
    let handle = super::files::open_w_as_given(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(archive = basename(&name), %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    tracing::debug!(archive = basename(&name), iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let id = store::FileId::of(&name, &file);
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File::new(file, id));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::debug!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray::new(capacity as usize, scheduling().barrier_prio),
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::debug!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    let queue = Queue {
        id,
        unsubmitted: Arc::clone(&lane.unsubmitted),
    };
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), queue),
    )
}

/// Adapted from VGLALALA/vodka-rdna#80 (@ddxsuperman) and
/// VictoryX-dev/Revive#107. Keep the console budget for low or unknown RAM.
fn staging_floor(ram_gib: Option<u64>) -> u64 {
    match ram_gib {
        Some(20..) => 96 << 20,
        Some(14..) => 64 << 20,
        _ => STAGING,
    }
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let effective = u64::from(size).max(staging_floor(total_ram_gib()));
    tracing::debug!(size, effective, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.set_staging(effective);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

// A pool slot is unique for the lifetime of each worker. Keeping the
// handles in File lets the last request release Windows sharing restrictions
// immediately, even when the worker stays parked indefinitely.
thread_local! {
    static READER_SLOT: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 1)) };
    /// The worker's current read is a texture mip (or a High/Realtime lane):
    /// it reads through the slot's normal-priority handle.
    static READ_FOREGROUND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// Background streaming I/O priority, after larp-more-better (GPL-3.0-or-later)
// `LARP_DSTORAGE_LOW_IO_PRIO` / `LARP_DSTORAGE_MIP_NORMAL_PRIO`. Each worker
// slot keeps two reopened handles per file: bulk reads go through one hinted
// `IoPriorityHintLow`, texture mip reads through one left at normal priority,
// so high-speed driving's mips are not starved by bulk background reads and no
// read pays a `SetFileInformationByHandle` of its own. The title's original
// handle keeps its default priority for serial reads.

/// `FILE_IO_PRIORITY_HINT_INFO` at an eight-byte-aligned address.
#[repr(C, align(8))]
struct AlignedHint(windows_sys::Win32::Storage::FileSystem::FILE_IO_PRIORITY_HINT_INFO);

static LOW_IO_PRIO_ACCEPTED: AtomicUsize = AtomicUsize::new(0);
static LOW_IO_PRIO_REJECTED: AtomicUsize = AtomicUsize::new(0);

/// A default-on switch: unset or anything but `0` / `off` is on.
fn enabled(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

fn default_on(flag: &OnceLock<bool>, name: &str) -> bool {
    *flag.get_or_init(|| enabled(std::env::var(name).ok().as_deref()))
}

/// Off by default since 0.5 test5: bulk reads at low priority left distant
/// building lights late at speed. `LARP_DSTORAGE_LOW_IO_PRIO=1` turns it on.
fn low_io_priority_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_DSTORAGE_LOW_IO_PRIO").ok().is_some_and(|v| enabled(Some(&v))))
}

fn mip_normal_priority_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    default_on(&ON, "LARP_DSTORAGE_MIP_NORMAL_PRIO")
}

/// Whether a read goes at normal I/O priority: texture mips (into a mip
/// handle's transient buffer) and High/Realtime lanes.
fn read_is_foreground(mip_normal: bool, class: usize, into: Option<&Destination>) -> bool {
    mip_normal && (class >= 2 || matches!(into, Some(Destination::Buffer(_))))
}

/// Index of a worker's handle in a file's slots: two per worker (bulk, then
/// mip) when low background priority is on, else one.
fn reader_index(slot: usize, split: bool, foreground: bool) -> usize {
    if split { slot * 2 + usize::from(foreground) } else { slot }
}

/// Hints a reopened bulk reader `IoPriorityHintLow`; a refusal leaves it at
/// normal priority (counted, said once).
fn hint_low_io_priority(reader: &std::fs::File) {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_IO_PRIORITY_HINT_INFO, FileIoPriorityHintInfo, IoPriorityHintLow, SetFileInformationByHandle,
    };
    let hint = AlignedHint(FILE_IO_PRIORITY_HINT_INFO { PriorityHint: IoPriorityHintLow });
    // SAFETY: the reader and the aligned input live through this synchronous call.
    let accepted = unsafe {
        SetFileInformationByHandle(
            reader.as_raw_handle(),
            FileIoPriorityHintInfo,
            (&raw const hint.0).cast(),
            size_of::<FILE_IO_PRIORITY_HINT_INFO>() as u32,
        )
    } != 0;
    let count = if accepted { &LOW_IO_PRIO_ACCEPTED } else { &LOW_IO_PRIO_REJECTED };
    count.fetch_add(1, Ordering::Relaxed);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            accepted,
            error = (!accepted).then(|| std::io::Error::last_os_error().to_string()),
            "dstorage: LARP_DSTORAGE_LOW_IO_PRIO first background reader"
        );
    });
}

struct File {
    generation: u64,
    file: std::fs::File,
    // FILE_SHARE_READ excludes writers for this open. Keep the length off
    // the workers' hot path along with the store's file identity.
    length: Option<u64>,
    mapping: prefetch::Mapping,
    /// Per-worker reopened handles so concurrent `seek_read` calls don't
    /// serialize on Windows' kernel `FILE_OBJECT` lock (#3951, ~4x faster).
    slots: OnceLock<Box<[OnceLock<Option<std::fs::File>>]>>,
    // inflate_cache tests inject a damaged first read and retry on the original.
    #[cfg(test)]
    readers: Mutex<Vec<std::fs::File>>,
    no_readers: AtomicBool,
    /// What the decoded-result store knows it by (`None`: its size and
    /// time could not be read; nothing of it is stored).
    id: Option<store::FileId>,
}

impl File {
    fn new(file: std::fs::File, id: Option<store::FileId>) -> Self {
        static NEXT_OPEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            generation: NEXT_OPEN.fetch_add(1, Ordering::Relaxed),
            length: file.metadata().ok().map(|m| m.len()),
            file,
            mapping: prefetch::Mapping::default(),
            slots: OnceLock::new(),
            #[cfg(test)]
            readers: Mutex::new(Vec::new()),
            no_readers: AtomicBool::new(false),
            id,
        }
    }

    fn reader(&self) -> &std::fs::File {
        let (slot, count) = READER_SLOT.get();
        let split = low_io_priority_enabled();
        let foreground = READ_FOREGROUND.get();
        let slots = self
            .slots
            .get_or_init(|| (0..reader_index(count, split, false)).map(|_| OnceLock::new()).collect());
        slots
            .get(reader_index(slot, split, foreground))
            .and_then(|reader| {
                reader
                    .get_or_init(|| {
                        let reader = self.reopen()?;
                        if split && !foreground {
                            hint_low_io_priority(&reader);
                        }
                        Some(reader)
                    })
                    .as_ref()
            })
            .unwrap_or(&self.file)
    }

    fn reopen(&self) -> Option<std::fs::File> {
        #[cfg(test)]
        if let Some(reader) = self.readers.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Some(reader);
        }
        if self.no_readers.load(Ordering::Relaxed) {
            return None;
        }
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
        const GENERIC_READ: u32 = 0x8000_0000;
        // SAFETY: `self.file` is an open handle; the reopened handle is owned by us.
        let handle = unsafe { ReOpenFile(self.file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, 0) };
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            if !self.no_readers.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %std::io::Error::last_os_error(), "dstorage: ReOpenFile failed; using shared handle");
            }
            return None;
        }
        // SAFETY: freshly opened handle owned exclusively by this `File`.
        Some(unsafe { std::fs::File::from_raw_handle(handle) })
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    // Scheduling hints only. No allocation or clock reads when disabled.
    first_poll: Box<[AtomicU64]>,
}

impl StatusArray {
    fn new(capacity: usize, track_polls: bool) -> Self {
        let count = if track_polls { capacity } else { 0 };
        Self {
            entries: (0..capacity).map(|_| AtomicI32::new(S_OK)).collect(),
            first_poll: (0..count).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    fn begin(&self, index: usize) -> bool {
        let Some(entry) = self.entries.get(index) else { return false };
        if let Some(first) = self.first_poll.get(index) {
            // Unique odd tokens distinguish unpolled generations. A poll
            // delayed across completion and reuse must lose its CAS.
            static NEXT: AtomicU64 = AtomicU64::new(1);
            first.store(NEXT.fetch_add(2, Ordering::Relaxed), Ordering::Release);
        }
        entry.store(E_PENDING, Ordering::Release);
        true
    }

    fn result(&self, index: usize, now: impl FnOnce() -> u64) -> HRESULT {
        let Some(entry) = self.entries.get(index) else { return E_INVALIDARG };
        let Some(first) = self.first_poll.get(index) else { return entry.load(Ordering::Acquire) };
        let token = first.load(Ordering::Acquire);
        let result = entry.load(Ordering::Acquire);
        if result == E_PENDING && token & 1 != 0 {
            let _ = first.compare_exchange(token, now() << 1, Ordering::Relaxed, Ordering::Relaxed);
        }
        result
    }
}

fn poll_clock_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    // Zero is reserved for a slot that was never enqueued.
    1 + START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    unsafe { &*this }.state.result(index as usize, poll_clock_us)
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
    unsubmitted: Arc<Pending>,
}

/// Enqueue only takes this queue's lock. Submit, close and the pager take
/// lanes first, then this lock. Never wait for lanes while holding a batch.
struct Pending {
    batch: Mutex<Batch>,
    unsubmitted_len: AtomicUsize,
}

impl Pending {
    fn lock(&self) -> std::sync::LockResult<MutexGuard<'_, Batch>> {
        self.batch.lock()
    }

    fn push(&self, batch: &mut Batch, command: Command) {
        batch.push(command);
        self.unsubmitted_len.store(batch.commands.len(), Ordering::Release);
    }
}

struct Batch {
    commands: Vec<Command>,
    destinations: Destinations,
    // Upper bound on the batch size at last submit or capacity check.
    // Completions only make more room, so workers never need this lock.
    limit: usize,
    closed: bool,
}

impl Batch {
    fn push(&mut self, command: Command) {
        self.destinations.push(match &command {
            Command::Read(r, _) => r.address_destination(),
            Command::Status(_) => None,
        });
        self.commands.push(command);
    }
}

const GROUP_SIZE: usize = 32;

struct DestinationGroup {
    count: usize,
    min_start: usize,
    max_end: usize,
}

#[derive(Default)]
struct Destinations {
    groups: VecDeque<DestinationGroup>,
    len: usize,
    // Never refill popped positions: a steady queue of 32 reads must
    // eventually lose the bounds of every completed read.
    tail_room: usize,
}

impl Destinations {
    fn push(&mut self, destination: Option<(usize, usize)>) {
        if self.tail_room == 0 || self.groups.is_empty() {
            self.tail_room = GROUP_SIZE;
            // The empty bounds exclude groups containing only statuses or pages.
            self.groups.push_back(DestinationGroup {
                count: 0,
                min_start: usize::MAX,
                max_end: 0,
            });
        }
        self.tail_room -= 1;
        let group = self.groups.back_mut().unwrap();
        group.count += 1;
        self.len += 1;
        if let Some((at, len)) = destination {
            group.min_start = group.min_start.min(at);
            group.max_end = group.max_end.max(at.saturating_add(len.max(1)));
        }
    }

    // Only the lanes popped (their reads are indexed apart now); kept for the
    // grouping tests.
    #[cfg(test)]
    fn pop_front(&mut self) {
        // Removed prefixes may widen the bounds until this group drains.
        let first = self.groups.front_mut().unwrap();
        first.count -= 1;
        self.len -= 1;
        if first.count == 0 {
            self.groups.pop_front();
        }
    }

    fn clear(&mut self) {
        self.groups.clear();
        self.len = 0;
        self.tail_room = 0;
    }

    fn any(
        &self,
        len: usize,
        at: usize,
        end: usize,
        mut scan: impl FnMut(std::ops::Range<usize>) -> bool,
    ) -> bool {
        if len < GROUP_SIZE || len != self.len {
            return scan(0..len);
        }
        // Logical ranges let VecDeque handle wrap in constant time per group.
        let mut start = 0;
        for group in &self.groups {
            let next = start + group.count;
            if group.min_start < end && at < group.max_end && scan(start..next) {
                return true;
            }
            start = next;
        }
        false
    }
}

// SAFETY: the same retained requests and status references as in Lane,
// transferred under the queue mutex and never accessed concurrently.
unsafe impl Send for Batch {}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    // A lone wake must not go to a helper that would decline the read.
    burst_work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 4] = [1000, 100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;
/// Maximum smaller requests that may bypass a blocked minimum-virtual-time
/// winner before `Lanes::start_read` pauses bypasses so in-flight staging drains.
const MAX_HOL_BYPASS: usize = 4;

// The title streams its textures through a ring of 16 realtime (class 3)
// queues and gives the slots back strictly in the order it filled them, so
// realtime reads are served in the order of their submission. Any other
// realtime queue the title already polls carries a read it waits for (a
// packfile read in the middle of its own work): that one goes first, up to
// three times before the oldest gets a turn. From VODKA v0.9.1 (e06be485),
// GPL-3.0-or-later. `LARP_DSTORAGE_BARRIER_PRIO=0` shares the turns between
// the realtime queues by bytes, as before.
const MAX_BARRIER_OVERRIDES: u8 = 3;

struct Scheduling {
    /// The first two readers run at the highest priority while the title waits
    /// for what they read ([`shield`]); `LARP_DSTORAGE_SHIELD=1` or `0` says
    /// so, else only processors with more than 16 threads for frames do.
    shield: bool,
    barrier_prio: bool,
    land_protect: bool,
}

fn storage_opt_in(value: Option<&str>) -> bool {
    value.is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|s| v.trim().eq_ignore_ascii_case(s)))
}

fn storage_default_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|s| v.trim().eq_ignore_ascii_case(s)))
}

/// Whether [`shield`] is on: a priority of the player's own wins.
fn shielded(asked: Option<&str>, own_priority: bool, threads: usize) -> bool {
    !own_priority && if threads > 16 { storage_default_on(asked) } else { storage_opt_in(asked) }
}

fn scheduling() -> &'static Scheduling {
    static POLICY: OnceLock<Scheduling> = OnceLock::new();
    POLICY.get_or_init(|| Scheduling {
        shield: shielded(
            std::env::var("LARP_DSTORAGE_SHIELD").ok().as_deref(),
            std::env::var_os("LARP_DSTORAGE_PRIORITY").is_some()
                || std::env::var("LARP_AUDIO_PRIORITY").is_ok_and(|v| matches!(v.trim(), "0" | "off")),
            crate::modules::placement::effective_frame_threads(),
        ),
        barrier_prio: storage_default_on(std::env::var("LARP_DSTORAGE_BARRIER_PRIO").ok().as_deref()),
        land_protect: storage_opt_in(std::env::var("LARP_DSTORAGE_LAND_PROTECT").ok().as_deref()),
    })
}

struct Lanes {
    barrier_prio: bool,
    barrier_overrides: u8,
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A worker waited for staging space since the last wake.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 4],
    now: u64,
    lane_now: [u64; 4],
    /// Only primary jobs count toward urgent-read contention.
    primary_workers: usize,
    busy_primaries: usize,
    /// No backlog probes when no burst worker started.
    burst_threshold: Option<usize>,
    // Refreshed under the lanes lock whenever a read enters or leaves
    // the queue. Finishes and staging refusals only change the age.
    last_waiting: usize,
    oldest: Option<Instant>,
    urgent: bool,
    stream_yield: bool,
    /// Threads currently waiting on `Scheduler::finished` (`queue` full / `close_lane`).
    finished_waiters: usize,
    /// The address destinations of every lane's submitted reads, waiting
    /// and running, for the pager's O(log N) probe ([`in_flight`]).
    submitted: destinations::Destinations,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Later reads admitted while the front read could not fit.
    bypasses: usize,
    /// Enqueued, not yet submitted.
    unsubmitted: Arc<Pending>,
    /// Submitted, by sequence number: reads not started (with when they
    /// were submitted, and their destination: [`Command::Read`]), status
    /// entries not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, QueuedRequest, Submission, Option<Destination>)>,
    statuses: VecDeque<(u64, Status)>,
    /// Reads running, each with its destination range if it names an
    /// address ([`Request::address_destination`]).
    running: BTreeMap<u64, Option<(usize, usize)>>,
    failures: BTreeMap<u64, HRESULT>,
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// The diagnostics stamp is empty in ordinary builds. Keep a real clock
/// for queue age in both builds, sampled once per batch.
#[derive(Clone, Copy)]
struct Submission {
    stamp: Stamp,
    at: Instant,
}

/// A read a worker runs.
struct Job {
    lane: u64,
    seq: u64,
    burst: bool,
    /// The lane's priority class (low, normal, high, real-time).
    class: usize,
    request: QueuedRequest,
    /// Its destination ([`Command::Read`]), taken when it has run.
    into: Option<Destination>,
    staging: u64,
    queued: Stamp,
    boost: ReadBoost,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

fn total_ram_gib() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `dwLength` is initialized to the struct size and Windows fills the buffer.
    (unsafe { GlobalMemoryStatusEx(&mut mem) } != 0).then_some(mem.ullTotalPhys >> 30)
}

/// Physical-RAM worker tiers matching `larp_gpu::pipeline::make::memory_cap`.
///
/// RAM shared with pipeline compilation, staging and per-worker decode
/// buffers limits the default worker pool. Explicit worker overrides
/// still take precedence.
fn memory_cap(ram_gib: Option<u64>) -> usize {
    match ram_gib {
        Some(gb) if gb <= 16 => 4,
        Some(gb) if gb <= 24 => 6,
        Some(gb) if gb <= 32 => 12,
        Some(gb) if gb <= 64 => 16,
        Some(_) => 24,
        None => 8,
    }
}

fn dstorage_workers_for(ram_gib: Option<u64>, parallelism: usize) -> usize {
    parallelism.max(1).min(memory_cap(ram_gib))
}

// On smaller CPUs a burst of ordinary reads can occupy every logical
// processor alongside title recording and list translation. Leave dedicated E-core
// placement and explicit worker overrides alone. Two workers on a 6C/12T
// host kept the camera transition smooth even on the initial cache miss.
fn streaming_workers(base: usize, parallelism: usize, ecores: usize) -> usize {
    if ecores >= 4 {
        base.min(ecores.min(4))
    } else if parallelism <= 16 {
        base.min(2)
    } else if parallelism <= 24 {
        base.min(4)
    } else {
        base
    }
}

/// Low-priority overflow workers on capped non-hybrid CPUs. They stay
/// asleep during light streaming and only assist during
/// cold-driving bursts or when High/Realtime lanes wait behind busy primaries.
fn burst_workers_for(base: usize, primary: usize, ecores: usize) -> usize {
    if ecores >= 4 {
        0
    } else {
        base.saturating_sub(primary).min(2)
    }
}

/// Opt in to matching the list translators on busy CPUs (@marquezinii, #1276).
/// Unset and unknown values keep normal priority without reading translator settings.
fn worker_priority(asked: Option<&str>, translators: impl FnOnce() -> i32) -> i32 {
    let opt_in = ["match", "above", "1", "on"];
    if asked.map(str::trim).is_some_and(|v| opt_in.iter().any(|s| v.eq_ignore_ascii_case(s))) {
        translators().max(0)
    } else {
        0
    }
}

/// Spend the available spawn attempts on primaries first. A failed attempt
/// must never leave a surviving worker gated on burst demand or priority.
fn spawn_workers(
    primary: usize,
    burst: usize,
    mut spawn: impl FnMut(usize, bool) -> bool,
) -> Option<(usize, usize)> {
    let mut started = 0;
    for i in 0..primary + burst {
        if spawn(i, started >= primary) {
            started += 1;
        }
    }
    (started != 0).then_some((started.min(primary), started.saturating_sub(primary)))
}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Scheduler> = OnceLock::new();
    static STARTED: OnceLock<Option<&'static Scheduler>> = OnceLock::new();
    *STARTED.get_or_init(|| {
        let scheduler = SCHEDULER.get_or_init(|| Scheduler {
            lanes: Mutex::new(Lanes {
                barrier_prio: scheduling().barrier_prio,
                barrier_overrides: 0,
                lanes: HashMap::new(),
                next_id: 0,
                next_seq: 0,
                staged: 0,
                staging: staging_floor(total_ram_gib()),
                starved: false,
                clock: [0; 4],
                now: 0,
                lane_now: [0; 4],
                primary_workers: 0,
                busy_primaries: 0,
                burst_threshold: None,
                last_waiting: 0,
                oldest: None,
                urgent: false,
                stream_yield: false,
                finished_waiters: 0,
                submitted: destinations::Destinations::default(),
            }),
            work: Condvar::new(),
            burst_work: Condvar::new(),
            finished: Condvar::new(),
        });
        let parallelism = std::thread::available_parallelism().map_or(4, |n| n.get());
        let ecores = crate::modules::placement::background_ecores_count();
        let explicit = std::env::var("LARP_DSTORAGE_WORKERS")
            .or_else(|_| std::env::var("DARNER_DSTORAGE_WORKERS"))
            .ok()
            .and_then(|n| n.trim().parse::<usize>().ok());
        let (workers, burst) = match explicit {
            Some(n) => (n.clamp(1, 64), 0),
            None => {
                let base = dstorage_workers_for(total_ram_gib(), parallelism);
                let primary = streaming_workers(base, parallelism, ecores);
                (primary, burst_workers_for(base, primary, ecores))
            }
        };
        let mut slot = 0;
        let (started, burst_started) = spawn_workers(workers, burst, |i, helper| {
            let name = if helper { format!("dstorage burst {i}") } else { format!("dstorage {i}") };
            let reader = (slot, workers + burst);
            let started = std::thread::Builder::new()
                .name(name)
                .spawn(move || {
                    READER_SLOT.set(reader);
                    work(scheduler, helper, reader.0);
                })
                .is_ok();
            slot += usize::from(started);
            started
        })?;
        {
            let mut lanes = scheduler.lock();
            lanes.primary_workers = started;
            lanes.burst_threshold = (burst_started > 0).then_some((started * 2).max(4));
        }
        tracing::info!(
            workers = started,
            requested = workers,
            burst = burst_started,
            shield = scheduling().shield,
            barrier_prio = scheduling().barrier_prio,
            land_protect = scheduling().land_protect,
            "dstorage: workers"
        );
        #[cfg(feature = "diagnostics")]
        larp_gpu::on_report(stats::report);
        Some(scheduler)
    })
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn set_staging(&self, size: u64) {
        let mut lanes = self.lock();
        let previous = std::mem::replace(&mut lanes.staging, size);
        let wake = size > previous && self.take_staging_wake(&mut lanes);
        drop(lanes);
        self.notify_staging(wake);
    }

    fn take_staging_wake(&self, lanes: &mut Lanes) -> bool {
        std::mem::take(&mut lanes.starved)
    }

    fn notify_staging(&self, wake: bool) {
        if wake {
            self.work.notify_all();
            self.burst_work.notify_all();
        }
    }

    fn wake_staging(&self, lanes: &mut Lanes) {
        let wake = self.take_staging_wake(lanes);
        self.notify_staging(wake);
    }

    fn wake_reads(&self, pushed: usize, helper: bool) {
        match pushed {
            0 => {}
            1 if helper => self.burst_work.notify_one(),
            1 => self.work.notify_one(),
            _ => {
                self.work.notify_all();
                if helper {
                    self.burst_work.notify_all();
                }
            }
        }
    }
}

/// Keeps file-backed BCPack and large plain zlib results in the cache
/// directory across runs ([`store`]).
pub fn use_cache(dir: std::path::PathBuf) {
    store::open(dir);
}

/// Requests waiting for a worker and running, over every queue.
#[cfg(feature = "diagnostics")]
fn depth_now() -> (usize, usize) {
    let Some(scheduler) = scheduler() else {
        return (0, 0);
    };
    let lanes = scheduler.lock();
    lanes
        .lanes
        .values()
        .fold((0, 0), |(w, r), l| (w + l.reads.len(), r + l.running.len()))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReadBoost {
    None,
    Normal,
    Urgent,
}

impl ReadBoost {
    fn for_read(burst: bool, waiting: usize, class: usize, age: Duration, stream_yield: bool) -> Self {
        if stream_yield && (age >= Duration::from_millis(30) || class >= 2 && age >= Duration::from_millis(10)) {
            Self::Urgent
        } else if burst || waiting >= 8 || age >= Duration::from_millis(4) {
            Self::Normal
        } else {
            Self::None
        }
    }
}

// On shared CPUs only reader zero may match the frame threads, and only
// for an aged read. Preserve the two leading primaries on larger hosts.
fn active_priority(base: i32, burst: bool, adaptive: bool, boost: ReadBoost, large: bool, reader: usize) -> i32 {
    // Shared CPUs keep ordinary burst work below normal. Urgent streaming
    // may reach normal, but burst workers never get the primary boost.
    if !adaptive || boost == ReadBoost::None || (burst && !large && boost == ReadBoost::Normal) {
        return base;
    }
    if !burst && (large && reader < 2 || reader == 0 && boost == ReadBoost::Urgent) {
        base.max(THREAD_PRIORITY_ABOVE_NORMAL)
    } else {
        base.max(THREAD_PRIORITY_NORMAL)
    }
}

fn set_worker_priority(priority: i32, burst: bool) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    // SAFETY: the pseudo-handle refers to this worker.
    if unsafe { SetThreadPriority(GetCurrentThread(), priority) } == 0 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(priority, burst, %error, "dstorage: setting worker priority failed");
        false
    } else {
        true
    }
}

// A shared-core reader must be back at base priority before taking lanes,
// including the early lock that returns staging. Only the first automatic
// primary may carry (or regain) its aged-read boost for synchronous landing.
fn land_read(
    scheduler: &Scheduler,
    job: &mut Job,
    shared_boost: bool,
    protect_aged: bool,
    protection: &mut Option<shield::Guard>,
    mut set_boost: impl FnMut(bool),
    land: impl FnOnce(Destination),
) {
    let mip = matches!(job.into, Some(Destination::Buffer(_)));
    let release = mip && job.staging != 0;
    let protect = shared_boost && protect_aged && !job.burst && job.boost == ReadBoost::Urgent && mip;
    if shared_boost && (!protect || release) {
        set_boost(false);
    }
    // Let a queued read start while this one schedules GPU uploads.
    if release {
        let mut lanes = shield::lock(&scheduler.lanes, protection);
        lanes.release_staging(job);
        let wake = scheduler.take_staging_wake(&mut lanes);
        drop(lanes);
        scheduler.notify_staging(wake);
    }
    if protect && release {
        set_boost(true);
    }
    if let Some(into) = job.into.take() {
        land(into);
    }
    if protect {
        set_boost(false);
    }
}

/// Run the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler, burst: bool, reader: usize) {
    crate::modules::placement::bind_background_ecores(true);
    let prefetch = !std::env::var("LARP_DSTORAGE_PREFETCH")
        .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"));
    static PRIORITY: OnceLock<(i32, bool)> = OnceLock::new();
    let (primary, auto) = *PRIORITY.get_or_init(|| {
        let asked = std::env::var("LARP_DSTORAGE_PRIORITY").ok();
        (
            worker_priority(asked.as_deref(), larp_gpu::list::translator_priority),
            asked.is_none(),
        )
    });
    let base = if burst {
        THREAD_PRIORITY_BELOW_NORMAL
    } else {
        primary
    };
    let lifted = auto && (burst || reader < 2);
    let allow_above_normal = crate::modules::placement::effective_frame_threads() > 16;
    let protect_aged = scheduling().land_protect && reader == 0 && lifted;
    let mip_normal = mip_normal_priority_enabled();
    let ready = if burst { &scheduler.burst_work } else { &scheduler.work };
    let mut current = base;
    let _ = set_worker_priority(base, burst);
    let mut lanes = scheduler.lock();
    loop {
        let mut job = match lanes.start_for(burst, &scheduler.burst_work) {
            Some(job) => job,
            None => {
                if current != base {
                    // Don't hold lanes across a priority change. Recheck the
                    // predicate before sleeping so Submit cannot lose a wake.
                    drop(lanes);
                    let restored = set_worker_priority(base, burst);
                    lanes = scheduler.lock();
                    if restored {
                        current = base;
                        continue;
                    }
                    // Avoid spinning when the OS rejects demotion; retry on the
                    // next wake/job while keeping `current` accurate.
                    if let Some(next) = lanes.start_for(burst, &scheduler.burst_work) {
                        next
                    } else {
                        lanes = ready.wait(lanes).unwrap_or_else(|e| e.into_inner());
                        continue;
                    }
                } else {
                    lanes = ready.wait(lanes).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
            }
        };
        let next = if prefetch {
            lanes.lanes[&job.lane].reads.front().map(|r| r.1.request)
        } else {
            None
        };
        drop(lanes);
        // A protected read's guard replaces the lift below, whole.
        let guarded = scheduling().shield && auto && shield::eligible(burst, reader, &job);
        let adaptive = lifted && !guarded;
        let priority = active_priority(base, burst, adaptive, job.boost, allow_above_normal, reader);
        if !guarded && priority != current && set_worker_priority(priority, burst) {
            current = priority;
        }
        stats::started(job.queued);
        let mut protection = guarded.then(|| {
            // A large-host primary may still be at +1 from its last job.
            // The guard owns restoration to the automatic base from here.
            current = base;
            shield::raise()
        });
        READ_FOREGROUND.set(read_is_foreground(mip_normal, job.class, job.into.as_ref()));
        let result = execute(&job.request, job.into.as_ref(), next.as_ref().map(|next| (&job.request, next)));
        READ_FOREGROUND.set(false);
        // Larger hosts keep their existing boosts. On shared cores protect
        // only an actual promotion. Track failed OS changes for the retry
        // before sleeping above. Landing still precedes status publication:
        // a view written after the status must have its copy queued.
        let shared_boost = !allow_above_normal && adaptive && current > base && current > THREAD_PRIORITY_NORMAL;
        land_read(
            scheduler,
            &mut job,
            shared_boost,
            protect_aged,
            &mut protection,
            |boost| {
                let target = if boost { priority } else { base };
                if target != current && set_worker_priority(target, burst) {
                    current = target;
                }
            },
            |into| larp_gpu::mips::landed(into, result.is_ok()),
        );
        stats::finished(&job.request, *result.as_ref().unwrap_or(&Served::Failed));
        // Release the file handle before taking the scheduler lock and before
        // `Lanes::finish` publishes status completion (larp #5461).
        job.request.release_file();
        // Diagnostics takes a second mutex in stats::status_written.
        #[cfg(feature = "diagnostics")]
        drop(protection.take());
        lanes = shield::lock(&scheduler.lanes, &mut protection);
        let staging = lanes.finish(&job, result.map(drop));
        let finished = lanes.finished_waiters > 0;
        if staging || finished || protection.is_some() {
            // Let the woken submitter or reader compete for the next turn.
            // Keep the lock through the next dequeue on uncontended finishes.
            drop(lanes);
            drop(protection.take());
            scheduler.notify_staging(staging);
            if finished {
                scheduler.finished.notify_all();
            }
            lanes = scheduler.lock();
        }
    }
}

impl Lanes {
    /// Burst workers only admit work when queued reads build up past the burst
    /// threshold or a High/Realtime lane (`class >= 2`) is waiting while the
    /// primary workers are occupied. Declining due to low load must not mark
    /// staging as starved or count a refusal.
    fn start_for(&mut self, burst: bool, burst_work: &Condvar) -> Option<Job> {
        if burst && !self.burst_needed() {
            return None;
        }
        let job = self.start_read(burst)?;
        if !burst {
            self.busy_primaries += 1;
            // A helper can wake on submit, see an idle primary, and sleep
            // again. Taking the last primary changes that predicate too.
            if self.busy_primaries == self.primary_workers && self.burst_needed() {
                burst_work.notify_all();
            }
        }
        Some(job)
    }

    fn wake_helper(&self, pushed: usize) -> bool {
        pushed != 0 && (pushed > 1 || self.busy_primaries >= self.primary_workers) && self.burst_needed()
    }

    fn burst_needed(&self) -> bool {
        let Some(threshold) = self.burst_threshold else { return false };
        self.last_waiting >= threshold || (self.busy_primaries >= self.primary_workers && self.urgent)
    }

    #[cfg(test)]
    fn start(&mut self) -> Option<Job> {
        self.start_for(false, &Condvar::new())
    }

    // Only lane fronts can move. Reads behind the first status do not help it
    // complete. Class 3 drains in the order of submission, so the slots of the
    // title's ring behind the oldest are never polled: any other polled
    // class-3 lane is a read the title waits for.
    fn polled_realtime(&self, winner: u64, fits: impl Fn(u64) -> bool) -> Option<u64> {
        let (.., id) = self.lanes.iter().filter_map(|(&id, lane)| {
            if lane.class != 3 || id == winner {
                return None;
            }
            let (seq, request, ..) = lane.reads.front()?;
            let (barrier, status) = lane.statuses.front()?;
            if seq >= barrier || !fits(staging_bytes(request)) {
                return None;
            }
            Some((status.first_poll()?, *seq, id))
        }).min()?;
        Some(id)
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes (for realtime queues the one
    /// submitted first, unless `barrier_prio` is off), if the staging buffer
    /// has room for it (or nothing else holds any). If the winning lane's
    /// front request exceeds remaining staging, allows up to `MAX_HOL_BYPASS`
    /// smaller front requests from other lanes to bypass, then pauses bypasses
    /// until in-flight staging drains enough for the blocked winner (or
    /// `staged == 0` for oversized requests).
    fn start_read(&mut self, burst: bool) -> Option<Job> {
        let clock = self.clock;
        let staged = self.staged;
        let staging = self.staging;
        let in_order = self.barrier_prio;
        // On equal service debt, admit urgent work before a background burst fills staging.
        let key = |l: &Lane, seq: u64| {
            let lane = if in_order && l.class == 3 { 0 } else { l.clock };
            (clock[l.class], std::cmp::Reverse(l.class), lane, seq)
        };
        let fits = |bytes: u64| staged == 0 || staged.saturating_add(bytes) <= staging;

        // A full worker probe must never transfer one request's wait to a
        // different lane. Serve fronts at the bypass bound first, breaking
        // ties by the same weighted order as ordinary work.
        let waiting = self.last_waiting;
        if waiting == 0 {
            return None;
        }
        let ((can_bypass, _), winner, bytes) = self
            .lanes
            .iter()
            .filter_map(|(&id, l)| {
                let (seq, req, ..) = l.reads.front()?;
                let order = (l.bypasses < MAX_HOL_BYPASS, key(l, *seq));
                Some((order, id, staging_bytes(req)))
            })
            .min_by_key(|&(k, ..)| k)?;

        let ordinary = if fits(bytes) {
            winner
        } else {
            let next = if can_bypass {
                self.lanes
                    .iter()
                    .filter_map(|(&id, l)| {
                        let (seq, req, ..) = l.reads.front()?;
                        fits(staging_bytes(req)).then_some((key(l, *seq), id))
                    })
                    .min_by_key(|&(k, _)| k)
            } else {
                None
            };
            let Some((admitted, id)) = next else {
                if !can_bypass {
                    stats::capped_probe();
                }
                self.starved = true;
                self.refresh_pressure();
                stats::refused();
                return None;
            };

            // Every earlier front was skipped for lack of space. Count only
            // actual starts, never failed probes or a priority change.
            for lane in self.lanes.values_mut() {
                if let Some((seq, ..)) = lane.reads.front()
                    && key(lane, *seq) < admitted
                {
                    lane.bypasses += 1;
                    stats::bypassed(lane.bypasses);
                }
            }
            id
        };
        // Never replace a staging bypass, a capped front or a different
        // priority class. Charge the actual read but keep new arrivals
        // at the winner's virtual time, even during an override.
        let mut id = ordinary;
        let mut arrival_floor = None;
        if self.barrier_prio {
            if can_bypass && ordinary == winner && self.barrier_overrides < MAX_BARRIER_OVERRIDES
                && self.lanes[&ordinary].class == 3
                && let Some(candidate) = self.polled_realtime(ordinary, fits)
            {
                id = candidate;
                arrival_floor = Some(self.lanes[&ordinary].clock);
                self.barrier_overrides += 1;
            } else if ordinary == winner && self.lanes[&ordinary].class == 3 {
                self.barrier_overrides = 0;
            }
        }
        let lane = self.lanes.get_mut(&id)?;
        let class = lane.class;
        let (seq, request, submitted, into) = lane.reads.pop_front()?;
        if lane.bypasses >= MAX_HOL_BYPASS {
            stats::capped_start();
        }
        lane.bypasses = 0;
        let staging = staging_bytes(&request);
        lane.running.insert(seq, request.address_destination());
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = arrival_floor.unwrap_or(lane.clock);
        lane.clock += size;
        // Consecutive reads in a burst share a timestamp. While this
        // front stays in place only depth changes, even across lanes.
        if lane.reads.front().is_some_and(|r| r.2.at == submitted.at) {
            self.last_waiting -= 1;
            self.refresh_pressure();
        } else {
            self.publish_pressure();
        }
        Some(Job {
            lane: id,
            seq,
            burst,
            class,
            request,
            into,
            staging,
            queued: submitted.stamp,
            boost: ReadBoost::for_read(burst, waiting, class, submitted.at.elapsed(), self.stream_yield),
        })
    }

    fn release_staging(&mut self, job: &mut Job) {
        self.staged -= std::mem::take(&mut job.staging);
    }

    /// Returns whether the caller must wake workers blocked on staging.
    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) -> bool {
        if !job.burst {
            self.busy_primaries -= 1;
        }
        self.staged -= job.staging;
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            if let Some(dest) = lane.running.remove(&job.seq) {
                self.submitted.remove(dest);
            }
            if result.is_ok() {
                post_warmup::read_done(u64::from(job.request.destination_size.max(job.request.source_size)));
            }
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
            }
            lane.flush();
        }
        self.refresh_pressure();
        // Plain reads and mips that returned staging before landing free
        // no staging here. Leave the wake armed for the next real release.
        job.staging != 0 && std::mem::take(&mut self.starved)
    }

    /// Moves a queue's enqueued commands to the workers (on the title's
    /// Submit, or because the queue fills).
    fn submit(&mut self, id: u64) -> usize {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return 0;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let submitted = Submission {
            stamp: Stamp::now(),
            at: Instant::now(),
        };
        // Reuse the lane's allocation across batches (larpcity/larp #1984).
        let mut batch = lane.unsubmitted.lock().unwrap_or_else(|e| e.into_inner());
        tracing::trace!(commands = batch.commands.len(), "dstorage: submit");
        let before = lane.reads.len();
        if !batch.commands.is_empty() {
            // Avoid repeated VecDeque reallocations while holding both locks on cold bursts.
            lane.reads.reserve(batch.commands.len());
        }
        for command in batch.commands.drain(..) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(request, into) => {
                    lane.reads.push_back((seq, request, submitted, into));
                }
                Command::Status(mut status) => {
                    status.submitted = submitted.stamp;
                    lane.statuses.push_back((seq, status));
                }
            }
        }
        let pushed = lane.reads.len() - before;
        batch.destinations.clear();
        batch.limit = lane.room();
        lane.unsubmitted.unsubmitted_len.store(0, Ordering::Release);
        drop(batch);
        // Enqueue can fill the next batch while we index this one. The
        // scheduler lock still excludes the pager, workers and close.
        for (_, request, ..) in lane.reads.range(before..) {
            self.submitted.add(request.address_destination());
        }
        lane.flush();
        // Appending cannot displace an existing front. Only a newly
        // nonempty lane can change the oldest timestamp or urgency.
        if pushed != 0 {
            self.last_waiting += pushed;
            if before == 0 {
                self.oldest = Some(submitted.at.min(self.oldest.unwrap_or(submitted.at)));
                self.urgent |= class >= 2;
            }
            self.stream_yield = larp_gpu::list::update_dstorage_pressure(self.last_waiting, self.oldest, self.urgent);
        } else {
            self.refresh_pressure();
        }
        stats::depth(self.last_waiting);
        pushed
    }

    // The scheduler lock already serializes lane fronts. Publish only scalars,
    // never call into the GPU device or take a second queue lock here.
    // Return queue depth and the GPU scheduler's cached opt-in together so
    // readers and translators always use the same streaming policy.
    fn publish_pressure(&mut self) -> (usize, bool) {
        let mut waiting = 0;
        let mut oldest = None;
        let mut urgent = false;
        for lane in self.lanes.values() {
            if let Some((_, _, submitted, _)) = lane.reads.front() {
                waiting += lane.reads.len();
                oldest = Some(submitted.at.min(oldest.unwrap_or(submitted.at)));
                urgent |= lane.class >= 2;
            }
        }
        let previous = std::mem::replace(&mut self.last_waiting, waiting);
        self.oldest = oldest;
        self.urgent = urgent;
        if waiting != 0 || previous != 0 {
            self.stream_yield = larp_gpu::list::update_dstorage_pressure(waiting, oldest, urgent);
        }
        (waiting, self.stream_yield)
    }

    /// Publish depth and age without rescanning unchanged lane fronts.
    fn refresh_pressure(&mut self) {
        if self.last_waiting != 0 && self.stream_yield {
            larp_gpu::list::update_dstorage_pressure(self.last_waiting, self.oldest, self.urgent);
        }
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        let capacity = usize::from(capacity.max(2)) - 1;
        Lane {
            // 4 priority classes: -1=Low(0), 0=Normal(1), 1=High(2), 2=Realtime(3) (larpcity #4014).
            class: priority.clamp(-1, 2).wrapping_add(1) as usize,
            capacity,
            clock: 0,
            bypasses: 0,
            unsubmitted: Arc::new(Pending {
                batch: Mutex::new(Batch {
                    commands: Vec::new(),
                    destinations: Destinations::default(),
                    limit: capacity,
                    closed: false,
                }),
                unsubmitted_len: AtomicUsize::new(0),
            }),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeMap::new(),
            failures: BTreeMap::new(),
        }
    }

    /// Space for unsubmitted commands, keeping one console slot free.
    fn room(&self) -> usize {
        self.capacity
            .saturating_sub(self.reads.len() + self.statuses.len() + self.running.len())
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        if self.statuses.is_empty() {
            return;
        }
        // Publishing a run of statuses cannot advance either read front.
        // Reads start FIFO within a lane, so running reads precede queued ones.
        let first_read = self.running.first_key_value().map(|r| *r.0)
            .or_else(|| self.reads.front().map(|r| r.0));
        while let Some(&(seq, _)) = self.statuses.front() {
            if first_read.is_some_and(|s| s < seq) {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let first = self.failures.first_key_value().and_then(|(&s, &hr)| (s < seq).then_some(hr));
            if first.is_some() {
                self.failures = self.failures.split_off(&seq);
            }
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
            stats::status_written(status.submitted);
        }
    }
}

/// The one-shot post-warmup memory reclamation (`larp_core::ram_hooks`,
/// after larp-more-better v0.6.3, GPL-3.0-or-later): once the first world
/// load has streamed [`post_warmup::LOADED_BYTES`] and the storage queues have
/// then been quiet for [`post_warmup::QUIET`], the hooks the binary registered
/// (mimalloc's `mi_collect(true)`) run once, on a low-priority thread of
/// their own, purging the warmup's fragmentation for the rest of the session.
mod post_warmup {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
    use std::time::{Duration, Instant};

    /// Bytes read before the load counts as a world's (the menus read far less).
    pub(super) const LOADED_BYTES: u64 = 2 << 30;
    /// Quiet after the load before the hooks run.
    pub(super) const QUIET: Duration = Duration::from_secs(5);

    static READ: AtomicU64 = AtomicU64::new(0);
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    static ARMED: AtomicBool = AtomicBool::new(false);

    fn now_ms() -> u64 {
        static T0: OnceLock<Instant> = OnceLock::new();
        T0.get_or_init(Instant::now).elapsed().as_millis() as u64
    }

    /// Whether the hooks are due: a world's worth read, then quiet.
    pub(super) fn due(read: u64, quiet: Duration) -> bool {
        read >= LOADED_BYTES && quiet >= QUIET
    }

    /// A read of `bytes` finished (under the scheduler's lock: atomics only).
    pub(super) fn read_done(bytes: u64) {
        if ARMED.load(Relaxed) && larp_core::ram_hooks::post_warmup_ran() {
            return;
        }
        LAST_MS.store(now_ms(), Relaxed);
        let read = READ.fetch_add(bytes, Relaxed).saturating_add(bytes);
        if read < LOADED_BYTES || ARMED.swap(true, Relaxed) {
            return;
        }
        let spawned = std::thread::Builder::new().name("larp-post-warmup".into()).spawn(|| {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST};
            // SAFETY: a priority hint for this thread.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
            loop {
                std::thread::sleep(Duration::from_secs(1));
                let quiet = Duration::from_millis(now_ms().saturating_sub(LAST_MS.load(Relaxed)));
                if due(READ.load(Relaxed), quiet) {
                    break;
                }
            }
            if larp_core::ram_hooks::run_post_warmup_once() {
                tracing::info!(
                    read_mb = READ.load(Relaxed) >> 20,
                    "dstorage: the world load is done; post-warmup memory hooks ran"
                );
            }
        });
        if let Err(error) = spawned {
            tracing::warn!(%error, "dstorage: no thread for the post-warmup hooks");
        }
    }
}

/// Memory sources are borrowed. Ordinary plain reads use the worker's
/// bounded scratch allowance. Larger bounce buffers still need admission
/// control because Scratch's retention cap does not bound allocations.
fn staging_bytes(request: &Request) -> u64 {
    let source = if request.options & MEMORY_SOURCE != 0
        || (request.options & (ZLIB | BCPACK) == 0
            && request.source_size as usize <= scratch::RETAIN_CAP)
    {
        0
    } else {
        u64::from(request.source_size)
    };
    // unpacked_source holds the source while inflating into a second buffer.
    // Even borrowed inputs can require a large private BCPack intermediate.
    if request.options & ZLIB != 0 && request.options & BCPACK != 0
        && request.intermediate_size as usize > scratch::RETAIN_CAP
    {
        source + u64::from(request.intermediate_size)
    } else {
        source
    }
}

/// Reads of the title's were dropped unrun, as their queue is closed: their
/// memory keeps what it held, and the title hears nothing of them. Counted,
/// and said at 1, 2, 4, 8 ....
#[cold]
fn say_dropped(reads: usize) {
    static TIMES: AtomicU64 = AtomicU64::new(0);
    let n = TIMES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::warn!(n, reads, "dstorage: reads dropped unrun, their queue is closed (said at 1, 2, 4, 8 ...)");
    }
}

/// Notifies `larp_gpu::mips` that an unrun read's transient mip buffer failed
/// so its buffer and open mip-change counter are released. Must be called
/// without holding the scheduler lock.
fn drop_unrun(command: Command) {
    if matches!(command, Command::Read(..)) {
        say_dropped(1);
    }
    if let Command::Read(_, Some(into)) = command {
        larp_gpu::mips::landed(into, false);
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    scheduler.close_lane(id);
}

impl Scheduler {
    fn close_lane(&self, id: u64) {
        let mut dropped = Vec::new();
        let mut dropped_requests = Vec::new();
        let mut lanes = self.lock();
        let Some(lane) = lanes.lanes.get_mut(&id) else {
            return;
        };
        let pending = {
            let mut batch = lane.unsubmitted.lock().unwrap_or_else(|e| e.into_inner());
            batch.closed = true;
            lane.unsubmitted.unsubmitted_len.store(0, Ordering::Release);
            batch.destinations.clear();
            std::mem::take(&mut batch.commands)
        };
        for command in pending {
            if let Command::Read(r, into) = command {
                dropped_requests.push(r);
                if let Some(into) = into {
                    dropped.push(into);
                }
            }
        }
        let had_reads = !lane.reads.is_empty();
        let mut unrun = Vec::with_capacity(lane.reads.len());
        for (_, r, _, into) in lane.reads.drain(..) {
            unrun.push(r.address_destination());
            dropped_requests.push(r);
            if let Some(into) = into {
                dropped.push(into);
            }
        }
        lane.statuses.clear(); // releases their arrays
        for dest in unrun {
            lanes.submitted.remove(dest);
        }
        if had_reads {
            lanes.publish_pressure();
            // A removed front may have been holding back other lanes. Wake
            // them before waiting for this lane's own outstanding reads.
            self.wake_staging(&mut lanes);
        }
        while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
            lanes.finished_waiters += 1;
            lanes = self
                .finished
                .wait(lanes)
                .unwrap_or_else(|e| e.into_inner());
            lanes.finished_waiters -= 1;
        }
        lanes.lanes.remove(&id);
        if lanes.finished_waiters > 0 {
            self.finished.notify_all();
        }
        drop(lanes);
        if !dropped_requests.is_empty() {
            say_dropped(dropped_requests.len());
        }
        drop(dropped_requests);
        for into in dropped {
            larp_gpu::mips::landed(into, false);
        }
    }
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers (such a request fails, [`execute`]).
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    _page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

impl Request {
    /// The range of title memory the read writes, if it names it by address
    /// (not with `PAGE_DESTINATION`).
    fn address_destination(&self) -> Option<(usize, usize)> {
        (self.options & PAGE_DESTINATION == 0).then_some((self.destination as usize, self.destination_size as usize))
    }

    /// Our file object for a file-backed request (`None` for memory sources,
    /// unsupported options that never dereference `source`, or null; larp #5461).
    fn file_source(&self) -> Option<*mut Instance<File>> {
        (self.options & !(ZLIB | BCPACK) == 0 && !self.source.is_null())
            .then(|| self.source.cast_mut().cast())
    }
}

// Count the entire request lifetime, including local enqueue, automatic
// submit, execution and cancellation. A dropped batch needs no special fixup.
static ACTIVE_ADDR_DESTS: AtomicUsize = AtomicUsize::new(0);

/// A queued read request, holding a reference on its file source (if any) so
/// releasing an `IDStorageFile` after enqueueing cannot free it while the
/// request is still queued or running (larp #5461).
struct QueuedRequest {
    request: Request,
}

impl QueuedRequest {
    fn new(request: Request) -> Self {
        if let Some(file) = request.file_source() {
            add_ref_instance(file);
        }
        if request.address_destination().is_some() {
            ACTIVE_ADDR_DESTS.fetch_add(1, Ordering::Release);
        }
        Self { request }
    }

    fn prefetch_next(&self, next: &Request) {
        let Some(file) = self.file_source() else {
            return;
        };
        // The next request can already have completed. Only our own file is pinned.
        if next.file_source() != Some(file)
            || next.destination.is_null()
            || (next.options == 0 && next.source_size > next.destination_size)
        {
            return;
        }
        // SAFETY: this queued request holds the file reference until release_file.
        let entry = &unsafe { &*file }.state;
        let Some(id) = entry.id.as_ref() else {
            return;
        };
        if store::wanted(next, Some(id)).is_some_and(|wanted| wanted.may_be_cached()) {
            return;
        }
        entry
            .mapping
            .hint(&entry.file, id.size, next.offset, next.source_size);
    }

    /// Releases the held file reference early (outside the scheduler lock and
    /// before status completion is published).
    fn release_file(&mut self) {
        if let Some(file) = self.request.file_source() {
            self.request.source = std::ptr::null();
            release(file);
        }
    }
}

impl Drop for QueuedRequest {
    fn drop(&mut self) {
        if self.address_destination().is_some() {
            ACTIVE_ADDR_DESTS.fetch_sub(1, Ordering::Release);
        }
        self.release_file();
    }
}

impl std::ops::Deref for QueuedRequest {
    type Target = Request;

    fn deref(&self) -> &Request {
        &self.request
    }
}

/// Whether a read the layer serves, enqueued and not finished or dropped,
/// writes title memory in `[at, at + len)` by address: the streaming
/// allocator's question before it hands a released block out again
/// (`larp_gpu::pager` `install`).
///
/// `LARP_DSTORAGE_FAST_EMPTY_PROBE` (default on, `0` off): with no address
/// read alive anywhere, answer from one atomic load, so recording threads
/// never touch `scheduler.lock()` when nothing is in flight (after
/// larp-more-better, GPL-3.0-or-later). A zero after the last removal also
/// acquires the completed writes.
pub fn destination_in_flight(at: usize, len: usize) -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    if fast_empty_probe(default_on(&FAST, "LARP_DSTORAGE_FAST_EMPTY_PROBE"), &ACTIVE_ADDR_DESTS) {
        return false;
    }
    let Some(scheduler) = scheduler() else {
        return false;
    };
    in_flight(&scheduler.lock(), at, len)
}

/// Whether the lock-free probe already answers "nothing in flight".
fn fast_empty_probe(enabled: bool, active: &AtomicUsize) -> bool {
    enabled && active.load(Ordering::Acquire) == 0
}

/// Submitted reads (waiting or running) answer from the scheduler's
/// [`destinations::Destinations`] index in O(log N) (after larp-more-better
/// v0.6.3, GPL-3.0-or-later); reads not yet submitted from each lane's own
/// grouped batch, under that batch's lock.
fn in_flight(lanes: &Lanes, at: usize, len: usize) -> bool {
    if lanes.submitted.meets(at, len) {
        return true;
    }
    let end = at.saturating_add(len.max(1));
    let meets = |d: Option<(usize, usize)>| d.is_some_and(|(a, n)| a < end && at < a.saturating_add(n.max(1)));
    lanes.lanes.values().any(|l| {
        l.unsubmitted.unsubmitted_len.load(Ordering::Acquire) != 0 && {
            let batch = l.unsubmitted.lock().unwrap_or_else(|e| e.into_inner());
            batch.destinations.any(batch.commands.len(), at, end, |range| {
                batch.commands[range]
                    .iter()
                    .any(|c| matches!(c, Command::Read(r, _) if meets(r.address_destination())))
            })
        }
    })
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
/// The destination is physical pages: the title's streaming pager's pool
/// named its pages so, and it does not run (`larp_gpu::pager`), so every
/// read names its destination by address. A request with it fails, said
/// once ([`execute`]).
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

enum Command {
    /// A read, with where its address destination lies, asked at its
    /// enqueue (`larp_gpu::mips::destination`; none for page
    /// destinations): from then on the request names that memory, and one
    /// in a mip handle's transient buffer holds the buffer's memory until
    /// the request has run (`larp_gpu::mips::landed`) or is dropped
    /// unrun (a queue closed).
    Read(QueuedRequest, Option<Destination>),
    Status(Status),
}


/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// When the title submitted it.
    submitted: Stamp,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn state(&self) -> &StatusArray {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state
    }

    fn entry(&self) -> &AtomicI32 {
        &self.state().entries[self.index as usize]
    }

    fn first_poll(&self) -> Option<u64> {
        let stamp = self.state().first_poll.get(self.index as usize)?.load(Ordering::Relaxed);
        (stamp != 0 && stamp & 1 == 0).then_some(stamp >> 1)
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let into = request
        .address_destination()
        .map(|(at, len)| larp_gpu::mips::destination(at, len));
    queue(this, Command::Read(QueuedRequest::new(request), into));
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(state) = (unsafe { array.as_ref() }).map(|a| &a.state) else {
        return;
    };
    if !state.begin(index as usize) {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    }
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
            submitted: Stamp::now(),
        }),
    );
}

/// Adds a command to the queue; blocks while the queue is full. A queue's
/// requests start at the title's Submit and not before.
///
/// The title fills a batch of up to 4,095 requests into a queue of 4,159
/// (`g_xmem_stream_batch_request_limit` 4095, set by sub_1428CB7D0; the
/// queue line in the log says its capacity) and only at its own Submit
/// (`xmem_pager_submit_vfn` 0x1400E88F0) makes their destinations: first
/// `xmem_pager_flush` 0x140F2C470 maps the batch's pages in its CPU window
/// (`XMemMapPhysicalPagesScatter`) and its GPU window (the page-mapping
/// copies) and writes each mapped page's physical frame into
/// `g_xmem_pager_page_frames` (`xmem_pager_set_page_frame` 0x1455AA6A0,
/// called only there), the array a page-destination request names; then
/// it enqueues the status entry and submits. A request started before
/// that reads the page array of the last mapping of those pages (no code
/// clears an entry when a page is unmapped: `xmem_pager_take_page_frame`
/// 0x14221BA60 leaves it) or zeros (`filled`), and an address destination
/// in the CPU window is written before its pages are mapped there: the
/// bytes go to the pages of the range's previous owner, and the pages the
/// title's resource gets keep what they held. The title sees the request
/// complete all the same and places the resource.
///
/// A queue submits on its own only when it is full and the title could
/// otherwise wait for room forever (never with the title's batches, which
/// fit).
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let Some(scheduler) = scheduler() else {
        drop_unrun(command);
        return;
    };
    scheduler.enqueue(queue.id, &queue.unsubmitted, command);
}

impl Scheduler {
    fn enqueue(&self, id: u64, pending: &Pending, command: Command) {
        {
            let mut batch = pending.lock().unwrap_or_else(|e| e.into_inner());
            if !batch.closed && batch.commands.len() < batch.limit {
                pending.push(&mut batch, command);
                return;
            }
        }
        let mut lanes = self.lock();
        loop {
            let Some(lane) = lanes.lanes.get(&id) else {
                break;
            };
            let mut batch = pending.lock().unwrap_or_else(|e| e.into_inner());
            if batch.closed {
                break;
            }
            // A completion since the last submit may have freed slots.
            // Never flush a batch early against a stale capacity estimate.
            batch.limit = lane.room();
            if batch.commands.len() < batch.limit {
                pending.push(&mut batch, command);
                return;
            }
            let submit = !batch.commands.is_empty();
            drop(batch);
            if submit {
                let pushed = lanes.submit(id);
                self.wake_reads(pushed, lanes.wake_helper(pushed));
                continue;
            }
            lanes.finished_waiters += 1;
            lanes = self.finished.wait(lanes).unwrap_or_else(|e| e.into_inner());
            lanes.finished_waiters -= 1;
        }
        drop(lanes);
        drop_unrun(command);
    }
}

extern "system" fn submit(this: QueueRef) {
    let _zone = larp_tracy::zone!("dstorage: the title submits");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    static SKIP_EMPTY: OnceLock<bool> = OnceLock::new();
    let skip_empty = default_on(&SKIP_EMPTY, "LARP_DSTORAGE_SKIP_EMPTY_WAKE");
    let mut lanes = scheduler.lock();
    // Flush, scheduling clocks and depth sampling still run on empty batches.
    let pushed = lanes.submit(id);
    let helper = lanes.wake_helper(pushed);
    // Workers recheck the lane predicate under this lock. Release it first
    // so a woken worker can start a read without contending with Submit.
    drop(lanes);
    scheduler.wake_reads(submit_wakes(pushed, skip_empty), helper);
}

/// Reads to wake for on Submit. `LARP_DSTORAGE_SKIP_EMPTY_WAKE` (default on,
/// after larp-more-better, GPL-3.0-or-later): a batch that pushed no read
/// wakes nobody (credit returns and finishes have their own wakes); `0`
/// wakes every primary worker on each Submit, as upstream did.
fn submit_wakes(pushed: usize, skip_empty: bool) -> usize {
    if pushed == 0 && !skip_empty { usize::MAX } else { pushed }
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\', ':']).next().unwrap_or_default()
}

/// Says why a request failed; its result.
#[cold]
fn fail(request: &Request, hr: HRESULT, why: &str) -> HRESULT {
    fail_with_read(request, hr, why, None)
}

#[cold]
fn fail_with_read(request: &Request, hr: HRESULT, why: &str, read: Option<usize>) -> HRESULT {
    tracing::warn!(
        options = format_args!("{:#x}", request.options),
        archive = request
            .file_source()
            .and_then(|_| file_id(request))
            .and_then(store::FileId::basename),
        offset = request.offset,
        source_size = request.source_size,
        read,
        destination_size = request.destination_size,
        intermediate_size = request.intermediate_size,
        tag = request.tag,
        name = basename(&text(request.name)),
        hr = format_args!("{:#010x}", hr as u32),
        "dstorage: request failed: {why}"
    );
    hr
}

/// Reads, inflates and/or unpacks, and writes one request; how it was
/// served.
/// `prefetch`: the running read (it holds its file) and the next read of its lane, to hint
/// to the system while this one is written (Tequila `LARP_DSTORAGE_PREFETCH`, on by default).
fn execute(
    request: &Request,
    into: Option<&Destination>,
    prefetch: Option<(&QueuedRequest, &Request)>,
) -> Result<Served, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: request", "{} B", request.destination_size);
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| fail(request, hr, why);
    if options & PAGE_DESTINATION != 0 {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                options = format_args!("{options:#x}"),
                destination_size = request.destination_size,
                name = basename(&text(request.name)),
                "dstorage: requests that name their destination by physical pages are not supported: they fail \
                 with their destinations unwritten"
            );
        });
        return Err(E_NOTIMPL);
    }
    if options & !(ZLIB | BCPACK | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if matches!(into, None | Some(Destination::Refused)) {
            return Err(fail(E_INVALIDARG, "copying"));
        }
        // Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
        // A mip hold pins private, unguarded memory until landed(). A
        // failed read may write a prefix, but landed(false) discards the
        // entire buffer. Keep range validation and the exact-read retries.
        if options & MEMORY_SOURCE == 0 && matches!(into, Some(Destination::Buffer(_))) {
            check_file_range(request)?;
            return stats::timed(Phase::Write, || {
                into_destination(request, into, size, |out| {
                    if !out.is_empty() {
                        read_into(request, out)?;
                    }
                    Ok(size)
                })
            })
            .map(|()| Served::Plain);
        }
        // A file read into a title address is the kernel's write, and the
        // kernel does not fault into the GPU side's guard: a block guarded
        // again between `kernel_write_begins` and the read (the guard over all
        // the views of a page protects other views from other threads) made
        // the read fail with ERROR_INVALID_USER_BUFFER, and the title stops
        // at the failed request (runs amd-C and amd-C2, seconds after the
        // world's first frame). It is read beside and copied in: our copy
        // faults into the guard like the title's own writes.
        let bytes = if options & MEMORY_SOURCE == 0 {
            Some(read_file_bytes(request)?)
        } else {
            None
        };
        return stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                if let Some(data) = &bytes {
                    out.copy_from_slice(data);
                    return Ok(size);
                }
                read_into(request, out).map(|()| size)
            })
        })
        .map(|()| Served::Plain)
        .map_err(|hr| fail(hr, "copying"));
    }
    let miss = match inflate_cache::lookup(request) {
        inflate_cache::Lookup::Hit(bytes) => {
            let entry = inflate_cache::Entry::Decoded(bytes);
            return write_decoded(request, into, None, |out| entry.fill(request, out));
        }
        inflate_cache::Lookup::Miss(miss) => Some(miss),
        inflate_cache::Lookup::Direct => None,
    };
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    // Probe the store before reading the archive or allocating decode space.
    let wanted = store::wanted(request, file_id(request));
    let stored = wanted.as_ref().and_then(|w| stats::timed(Phase::Store, || w.get()));
    if let (Some(wanted), Some(stored)) = (&wanted, stored) {
        let bytes = stored.bytes();
        if store::check() {
            let mut decoded = vec![0; size];
            let n = unpacked_source(request, bc)
                .and_then(|source| unpack(request, bc, tables, &source, &mut decoded))
                .ok();
            wanted.checked(request, bytes, n.map(|n| &decoded[..n]));
        }
        let n = bytes.len().min(size);
        stats::timed(Phase::Write, || {
            into_destination(request, into, size, |out| {
                out[..n].copy_from_slice(&bytes[..n]);
                Ok(n)
            })
        })?;
        if let Some(miss) = miss {
            miss.remember_stored(bytes);
        }
        return Ok(Served::Stored);
    }
    let source = unpacked_source(request, bc)?;
    if let Some((running, next)) = prefetch {
        running.prefetch_next(next);
    }
    if let Some(miss) = miss {
        let entry = miss.serve(request, source)?;
        return write_decoded(request, into, wanted, |out| entry.fill(request, out));
    }
    write_decoded(request, into, wanted, |out| unpack(request, bc, tables, &source, out))
}

fn write_decoded(
    request: &Request,
    into: Option<&Destination>,
    wanted: Option<store::Wanted<'_>>,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<Served, HRESULT> {
    let size = request.destination_size as usize;
    let mut kept = None;
    stats::timed(Phase::Write, || {
        into_destination(request, into, size, |out| {
            let n = fill(out)?;
            if let Some(wanted) = &wanted {
                kept = stats::timed(Phase::Store, || wanted.keep(&out[..n]));
            }
            Ok(n)
        })
    })?;
    if let (Some(wanted), Some(kept)) = (wanted, kept) {
        wanted.put(kept);
    }
    tracing::trace!(
        options = format_args!("{:#x}", request.options),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(Served::Decoded)
}

/// The store's name for a request's file (none for a memory source).
fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 {
        return None;
    }
    // SAFETY: a file object we created; the title keeps it open until the
    // request completes.
    unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .id
        .as_ref()
}

enum SourceBytes<'a> {
    Memory(&'a [u8]),
    Buffered(Scratch),
}

impl std::ops::Deref for SourceBytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Memory(bytes) => bytes,
            Self::Buffered(buf) => buf,
        }
    }
}

/// A compressed request's source as the last stage takes it: read, and
/// with zlib before BCPack (the console's order) inflated.
fn unpacked_source(request: &Request, bc: u8) -> Result<SourceBytes<'_>, HRESULT> {
    let source = read_source(request)?;
    if bc != 0 && request.options & ZLIB != 0 {
        let mut packed = Scratch::intermediate(request.intermediate_size as usize)
            .map_err(|_| fail(request, E_OUTOFMEMORY, "allocating zlib intermediate"))?;
        let n = inflate(&source, &mut packed)
            .map_err(|hr| fail_with_read(request, hr, "zlib before BCPack", Some(source.len())))?;
        packed.truncate(n);
        return Ok(SourceBytes::Buffered(packed));
    }
    Ok(source)
}

/// The last stage into `out` (the destination's size): BCPack with
/// `tables`, else zlib. Returns the bytes it produced.
fn unpack(request: &Request, bc: u8, tables: Option<&Tables>, source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    match tables {
        Some(tables) => stats::timed(Phase::Unpack, || {
            let _zone = larp_tracy::zone!("dstorage: BCPack");
            bcpack::decode(bc, source, out, tables)
        })
            .map(|()| out.len())
            .map_err(|e| fail(request, INVALID_DATA, &e.to_string())),
        None => inflate(source, out).or_else(|hr| {
            // A failed recovery must not replace the original decoder HRESULT.
            inflate_cache::recover(request, source, out)
                .map_err(|why| fail_with_read(request, hr, &format!("zlib ({why})"), Some(source.len())))
        }),
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: inflate");
    stats::timed(Phase::Inflate, || inflate_into(source, out))
}

/// Whether `libdeflate` is used for whole-buffer zlib decompression (default ON;
/// set `LARP_INFLATE=zlib` to fall back to `zlib-rs`).
fn use_libdeflate() -> bool {
    static USE: OnceLock<bool> = OnceLock::new();
    *USE.get_or_init(|| {
        let on = !matches!(
            std::env::var("LARP_INFLATE").as_deref().map(str::trim),
            Ok("zlib") | Ok("zlib-rs") | Ok("0")
        );
        if on {
            tracing::info!("dstorage: zlib streams inflated with libdeflate 1.27 (set LARP_INFLATE=zlib for zlib-rs)");
        }
        on
    })
}

fn inflate_into(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    if use_libdeflate() {
        return inflate_libdeflate(source, out);
    }
    inflate_zlib(source, out).map_err(|_| INVALID_DATA)
}

thread_local! {
    static DECOMP: std::cell::RefCell<Option<larp_deflate::Decompressor>> =
        std::cell::RefCell::new(larp_deflate::Decompressor::new());
}

fn inflate_libdeflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    DECOMP.with_borrow_mut(|slot| {
        let Some(d) = slot.as_mut() else {
            return inflate_zlib(source, out).map_err(|_| INVALID_DATA);
        };
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        match d.zlib(source, dest) {
            Ok(written) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: libdeflate zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

fn inflate_zlib(source: &[u8], out: &mut [u8]) -> Result<usize, &'static str> {
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(state.error_message().unwrap_or(match other {
                    Ok(zlib_rs::Status::BufError) => "incomplete stream or insufficient output space",
                    Ok(zlib_rs::Status::StreamEnd) => "output exceeds destination",
                    Err(error) => error.as_str(),
                    _ => "zlib stream did not end",
                }))
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why}");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::trace!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The tables larp ships with.
fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

/// Reject past-EOF and overflowing ranges before writing mip memory or
/// allocating scratch (a title request can be as large as u32::MAX).
fn check_file_range(request: &Request) -> Result<(), HRESULT> {
    if request.source_size == 0 {
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let state = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let file_len = match state.length {
        Some(len) => len,
        None => state
            .file
            .metadata()
            .map_err(|error| fail_with_read(request, from_win32(&error), "querying file length", Some(0)))?
            .len(),
    };
    if request
        .offset
        .checked_add(u64::from(request.source_size))
        .is_none_or(|end| end > file_len)
    {
        return Err(fail_with_read(request, END_OF_FILE, "source range past EOF", Some(0)));
    }
    Ok(())
}

/// Reads `request.source`'s file for `source_size` bytes at `offset`.
fn read_file_bytes(request: &Request) -> Result<Scratch, HRESULT> {
    check_file_range(request)?;
    let size = request.source_size as usize;
    if size == 0 {
        return Scratch::read(0).map_err(|_| E_OUTOFMEMORY);
    }
    let mut bytes = Scratch::read(size)
        .map_err(|_| fail_with_read(request, E_OUTOFMEMORY, "allocating source", Some(0)))?;
    read_into(request, &mut bytes)?;
    Ok(bytes)
}

/// A compressed request's source: borrowed from memory, or read from the
/// file.
fn read_source(request: &Request) -> Result<SourceBytes<'_>, HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read the source");
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        let bytes = unsafe { std::slice::from_raw_parts(request.source.cast(), size) };
        return Ok(SourceBytes::Memory(bytes));
    }
    Ok(SourceBytes::Buffered(read_file_bytes(request)?))
}

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: read");
    stats::timed(Phase::Read, || read_from(request, out))
}

fn read_from(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let entry = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let result = read_exact_at(entry.reader(), out, request.offset);
    result.map_err(|(done, hr)| fail_with_read(request, hr, "reading the source", Some(done)))
}

/// Leave active reads, decoded Arcs and the writer's current batch alone.
#[cold]
fn release_caches() {
    store::release_queued();
    inflate_cache::release_decoded();
}

/// Waits between retries when Windows refuses a read for a transient resource
/// error, in milliseconds (~1.5 s total).
const RETRY_WAITS_MS: [u64; 8] = [2, 5, 10, 20, 50, 100, 300, 1000];

/// Transient Windows resource errors where a read may succeed after shedding
/// cached memory or waiting briefly:
/// `ERROR_NOT_ENOUGH_MEMORY` (8), `ERROR_OUTOFMEMORY` (14),
/// `ERROR_NO_SYSTEM_RESOURCES` (1450), `ERROR_NONPAGED_SYSTEM_RESOURCES` (1451),
/// `ERROR_PAGED_SYSTEM_RESOURCES` (1452), `ERROR_WORKING_SET_QUOTA` (1453),
/// `ERROR_COMMITMENT_LIMIT` (1455).
fn is_transient_resource_error(error: &std::io::Error) -> bool {
    use windows_sys::Win32::Foundation::{
        ERROR_COMMITMENT_LIMIT, ERROR_NONPAGED_SYSTEM_RESOURCES, ERROR_NOT_ENOUGH_MEMORY,
        ERROR_NO_SYSTEM_RESOURCES, ERROR_OUTOFMEMORY, ERROR_PAGED_SYSTEM_RESOURCES,
        ERROR_WORKING_SET_QUOTA,
    };
    matches!(
        error.raw_os_error(),
        Some(code)
            if code == ERROR_NOT_ENOUGH_MEMORY as i32
                || code == ERROR_OUTOFMEMORY as i32
                || code == ERROR_NO_SYSTEM_RESOURCES as i32
                || code == ERROR_NONPAGED_SYSTEM_RESOURCES as i32
                || code == ERROR_PAGED_SYSTEM_RESOURCES as i32
                || code == ERROR_WORKING_SET_QUOTA as i32
                || code == ERROR_COMMITMENT_LIMIT as i32
    )
}

fn note_transient_retry(error: &std::io::Error) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            %error,
            "dstorage: Windows refused a read for a transient resource error; retrying after backoff (logged once)"
        );
    }
}

/// The range has already been checked against the file length. Report the
/// actual prefix read on error, never the size of the allocated buffer.
#[inline]
fn read_exact_at(file: &std::fs::File, out: &mut [u8], offset: u64) -> Result<(), (usize, HRESULT)> {
    read_exact_with(
        out,
        offset,
        |buf, at| shield::file_read(|| file.seek_read(buf, at)),
        release_caches,
        shield::retry_wait,
    )
}

// Recovery and regression cases adapted from Elijah-J, vodka PR #2619,
// extended with bounded backoff for transient Windows resource errors.
#[inline]
fn read_exact_with(
    out: &mut [u8],
    offset: u64,
    mut read: impl FnMut(&mut [u8], u64) -> std::io::Result<usize>,
    release: impl FnOnce(),
    mut wait: impl FnMut(Duration),
) -> Result<(), (usize, HRESULT)> {
    let mut done = 0;
    let mut reclaim = Some(release);
    let mut waited = 0;
    while done < out.len() {
        match read(&mut out[done..], offset + done as u64) {
            Ok(0) => return Err((done, END_OF_FILE)),
            Ok(n) => done += n,
            // Even sub-KiB archive reads can fail at the Windows commit or
            // kernel-resource limit. First shed the decoded cache once and
            // retry immediately; if transient resource pressure persists,
            // back off for ~1.5 s total before failing the request.
            Err(error) if is_transient_resource_error(&error) => {
                if let Some(release) = reclaim.take() {
                    release();
                } else if waited < RETRY_WAITS_MS.len() {
                    note_transient_retry(&error);
                    wait(Duration::from_millis(RETRY_WAITS_MS[waited]));
                    waited += 1;
                } else {
                    return Err((done, from_win32(&error)));
                }
            }
            Err(error) => return Err((done, from_win32(&error))),
        }
    }
    Ok(())
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so the address is written in place.
/// `into` is where the destination lies, asked at the request's enqueue
/// ([`Command::Read`]). One inside a mip handle's transient buffer
/// (`larp_gpu::mips::read_into`) is the layer's own memory: written
/// there, with nothing announced. One that is a handle, or that runs past
/// such a buffer, is no memory to write: the request fails.
fn into_destination(
    request: &Request,
    into: Option<&Destination>,
    len: usize,
    fill: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    let _zone = larp_tracy::zone!("dstorage: into the destination");
    match into {
        Some(Destination::Title) => {}
        Some(Destination::Buffer(_)) => {
            // SAFETY: the buffer holds the request's `destination_size`
            // bytes, at least `len`, and the request's hold keeps them until
            // it has run.
            let whole = request.destination_size as usize;
            let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), whole) };
            let written = fill(&mut out[..len])?;
            // Every byte of the destination is written: those the request
            // does not bring are zeros. The buffer's bytes are not zeroed
            // when it is made (`larp_gpu::mips`, a pooled buffer holds an
            // earlier read's), and its detiling reads every byte.
            zero_rest(out, written);
            return Ok(());
        }
        // (None: a page destination, which `execute` fails before.)
        Some(Destination::Refused) | None => return Err(E_INVALIDARG),
    }
    // Opens the guarded blocks. `fill` writes from user mode (a file read is
    // read beside first, see `execute`), so a block guarded again meanwhile
    // faults into the guard instead of failing the write.
    larp_gpu::kernel_write_begins(request.destination as usize, len);
    // SAFETY: the title's destination holds `destination_size` bytes, at
    // least `len`, and nothing else writes it until completion.
    let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
    let done = fill(out);
    // The GPU side is told the bytes changed once they are in: `fill` reads
    // the file and decodes, and told before it a submission or a texture
    // drain that began meanwhile took the destination half written, with
    // nothing to tell it again. (After a failure too: part may be written.)
    // Complete, so its textures may be detiled off the submitting thread
    // (`LARP_TEXEVENTS_OURS_ASYNC`).
    larp_gpu::texevents::storage_wrote(request.destination as usize, len);
    #[cfg(test)]
    inflate_cache::tests::NOTIFIED.set(Some((request.destination as usize, len)));
    done.map(drop)
}

/// Zeroes `out` from `written` on (nothing when the bytes written fill it).
fn zero_rest(out: &mut [u8], written: usize) {
    if let Some(rest) = out.get_mut(written..) {
        rest.fill(0);
    }
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod queue_tests;

// VODKA v0.7.7 (d494eb0, GPL-3.0-or-later). Keep one pool for archive reads,
// decoded store hits and intermediate stages. Three consecutive conflicts
// of the same size class replace the idle pair within the same 8 MiB cap.
mod scratch {
    //! Reuse initialized file and inflate buffers (adapted from eyyun's
    //! larpcity/larp #1544). Archive reads and decoded store hits use the same
    //! slot. Both slots together retain at most the old store reader's allowance.

    use std::cell::RefCell;
    use std::collections::TryReserveError;
    use std::ops::{Deref, DerefMut};

    pub(super) const RETAIN_CAP: usize = 8 << 20;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Slot {
        Read,
        Intermediate,
    }

    const MIB: usize = 1 << 20;

    struct Pool {
        idle: [Vec<u8>; 2],
        live: usize,
        streak: Option<(Slot, usize, u8)>,
    }

    thread_local! {
        static POOL: RefCell<Pool> = const { RefCell::new(Pool {
            idle: [Vec::new(), Vec::new()],
            live: 0,
            streak: None,
        }) };
    }

    /// A request owns its bytes until its last use, including on decoder replay.
    /// The vector keeps its initialized high-water mark. Only the current prefix
    /// is visible, and file reads must fill it completely before it can be used.
    pub(super) struct Scratch {
        bytes: Vec<u8>,
        len: usize,
        slot: Slot,
        // The live-borrow count belongs to the thread that issued this buffer.
        _local: std::marker::PhantomData<*mut ()>,
    }

    impl Scratch {
        pub(super) fn read(len: usize) -> Result<Self, TryReserveError> {
            Self::take(Slot::Read, len)
        }

        pub(super) fn intermediate(len: usize) -> Result<Self, TryReserveError> {
            Self::take(Slot::Intermediate, len)
        }

        fn take(slot: Slot, len: usize) -> Result<Self, TryReserveError> {
            Self::take_recovering(slot, len, Vec::try_reserve_exact, super::release_caches)
        }

        fn take_recovering(
            slot: Slot,
            len: usize,
            mut reserve: impl FnMut(&mut Vec<u8>, usize) -> Result<(), TryReserveError>,
            release: impl FnOnce(),
        ) -> Result<Self, TryReserveError> {
            Self::take_with(slot, len, &mut reserve).or_else(|_| {
                // The failed checkout has restored live accounting. Free idle
                // buffers too, leaving any nested source or output intact.
                POOL.with_borrow_mut(|pool| pool.idle = [Vec::new(), Vec::new()]);
                release();
                Self::take_with(slot, len, reserve)
            })
        }

        fn take_with(
            slot: Slot,
            len: usize,
            reserve: impl FnOnce(&mut Vec<u8>, usize) -> Result<(), TryReserveError>,
        ) -> Result<Self, TryReserveError> {
            let mut bytes = POOL.with_borrow_mut(|pool| {
                let previous = pool.streak.take();
                pool.live += 1;
                if !(1..=RETAIN_CAP).contains(&len) {
                    return Vec::new();
                }
                let index = slot as usize;
                let other = 1 - index;
                if len + pool.idle[other].capacity() <= RETAIN_CAP {
                    return std::mem::take(&mut pool.idle[index]);
                }
                // The requested slot is too small, but the other idle buffer may
                // already cover the request: they change places, and the smaller
                // one is left for a nested stage. Reused bytes may belong to a
                // previous request: reads fill the slice or fail, and both
                // inflate paths truncate to what they wrote. Ported from Vodka
                // Continued (`ClemEsBot1/vodka-continued`, Ibn-batutta f8e9d46e,
                // GPL-3.0-or-later).
                if pool.idle[other].len() >= len {
                    pool.idle.swap(index, other);
                    return std::mem::take(&mut pool.idle[index]);
                }
                // Nested stages interrupt the streak, even if dropped out of order.
                if pool.live == 1 {
                    let mib = len.div_ceil(MIB);
                    let count = match previous {
                        Some((s, size, n)) if s == slot && size == mib => n + 1,
                        _ => 1,
                    };
                    pool.streak = Some((slot, mib, count));
                }
                Vec::new()
            });
            if bytes.len() < len {
                let extra = len - bytes.len();
                if let Err(error) = reserve(&mut bytes, extra) {
                    POOL.with_borrow_mut(|pool| {
                        pool.live -= 1;
                        pool.streak = None;
                    });
                    return Err(error);
                }
                bytes.resize(len, 0);
            }
            Ok(Self { bytes, len, slot, _local: std::marker::PhantomData })
        }

        pub(super) fn truncate(&mut self, len: usize) {
            self.len = self.len.min(len);
        }
    }

    impl Deref for Scratch {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            &self.bytes[..self.len]
        }
    }

    impl DerefMut for Scratch {
        fn deref_mut(&mut self) -> &mut [u8] {
            &mut self.bytes[..self.len]
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let cap = self.bytes.capacity();
            let _ = POOL.try_with(|cell| {
                let Ok(mut pool) = cell.try_borrow_mut() else {
                    return;
                };
                pool.live -= 1;
                if !(1..=RETAIN_CAP).contains(&cap) {
                    pool.streak = None;
                    return;
                }
                let slot = self.slot as usize;
                if pool.live == 0 && matches!(pool.streak, Some((_, _, 3))) {
                    pool.streak = None;
                    // A conflict always allocated a fresh vector. Its initialized
                    // length still holds the original request after truncate().
                    if pool.idle[slot].capacity() < self.bytes.len() {
                        pool.idle[1 - slot] = Vec::new();
                        pool.idle[slot] = std::mem::take(&mut self.bytes);
                        return;
                    }
                }
                if cap > pool.idle[slot].capacity() && cap + pool.idle[1 - slot].capacity() <= RETAIN_CAP {
                    pool.idle[slot] = std::mem::take(&mut self.bytes);
                }
            });
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn pressure_retries_once_and_preserves_live_source() {
            for succeed in [true, false] {
                let mut source = Scratch::read(16).unwrap();
                source.fill(42);
                let mut attempts = 0;
                let mut releases = 0;
                let result = Scratch::take_recovering(
                    Slot::Intermediate,
                    RETAIN_CAP + 1,
                    |v, extra| {
                        attempts += 1;
                        v.try_reserve_exact(if succeed && attempts == 2 { extra } else { usize::MAX })
                    },
                    || releases += 1,
                );
                assert_eq!(result.is_ok(), succeed);
                assert_eq!((attempts, releases), (2, 1));
                assert_eq!(&*source, &[42; 16]);
                drop(result);
                POOL.with_borrow(|pool| assert_eq!(pool.live, 1));
                drop(source);
                POOL.with_borrow(|pool| assert_eq!(pool.live, 0));
            }
        }

        #[test]
        fn simultaneous_stages_expose_only_their_prefix_and_reuse_initialized_bytes() {
            let mut source = Scratch::read(8192).unwrap();
            source.fill(0x2a);
            let mut packed = Scratch::intermediate(16384).unwrap();
            packed.fill(0x7a);
            packed.truncate(12);
            assert_eq!(&*packed, &[0x7a; 12]);
            assert_eq!(&*source, &[0x2a; 8192]);
            let addresses = (source.as_ptr(), packed.as_ptr());
            drop((source, packed));
            let source = Scratch::read(4).unwrap();
            let packed = Scratch::intermediate(512).unwrap();
            assert_eq!((source.as_ptr(), packed.as_ptr()), addresses);
            assert_eq!(&*source, &[0x2a; 4]);
            assert_eq!(&*packed, &[0x7a; 512]);
        }

        fn warm_pair() {
            drop(Scratch::read(4 * MIB).unwrap());
            drop(Scratch::intermediate(4 * MIB).unwrap());
            assert_eq!(capacities(), [4 * MIB; 2]);
        }

        fn capacities() -> [usize; 2] {
            POOL.with_borrow(|pool| {
                let caps = pool.idle.each_ref().map(Vec::capacity);
                assert!(caps.iter().sum::<usize>() <= RETAIN_CAP);
                caps
            })
        }

        #[test]
        fn third_conflict_replaces_the_idle_pair_and_reuses_the_initialized_prefix() {
            warm_pair();
            let mut allocations = 0;
            for i in 0..6 {
                let mut read = Scratch::take_with(Slot::Read, 5 * MIB, |v, extra| {
                    allocations += 1;
                    v.try_reserve_exact(extra)
                }).unwrap();
                if i == 2 {
                    read[5 * MIB - 1] = 42;
                    read.truncate(7);
                } else if i > 2 {
                    assert_eq!(read[5 * MIB - 1], 42);
                }
                drop(read);
                assert_eq!(capacities(), if i < 2 { [4 * MIB; 2] } else { [5 * MIB, 0] });
            }
            assert_eq!(allocations, 3);
        }

        #[test]
        fn reuse_outliers_failed_reserve_and_nested_borrows_interrupt_conflicts() {
            warm_pair();
            for _ in 0..4 {
                drop(Scratch::read(5 * MIB).unwrap());
                drop(Scratch::read(4 * MIB).unwrap());
            }
            let twice = || {
                for _ in 0..2 {
                    drop(Scratch::read(5 * MIB).unwrap());
                    assert_eq!(capacities(), [4 * MIB; 2]);
                }
            };
            twice();
            drop(Scratch::read(RETAIN_CAP + 1).unwrap());
            twice();
            assert!(Scratch::take_with(Slot::Read, 5 * MIB, |v, _| v.try_reserve_exact(usize::MAX)).is_err());
            twice();
            // Even a retainable request may receive an over-cap allocation.
            let oversized = Scratch::take_with(Slot::Read, 5 * MIB, |v, _| {
                v.try_reserve_exact(RETAIN_CAP + 1)
            }).unwrap();
            drop(oversized);
            twice();
            let third = Scratch::read(5 * MIB).unwrap();
            let live = Scratch::read(1).unwrap();
            drop(third);
            assert_eq!(capacities(), [0, 4 * MIB]);
            drop(live);
            assert_eq!(capacities(), [4 * MIB; 2]);
            POOL.with_borrow(|pool| assert!(pool.live == 0 && pool.streak.is_none()));
        }

        #[test]
        fn streak_requires_the_same_slot_and_rounded_size() {
            warm_pair();
            for (slot, len) in [
                (Slot::Read, 5 * MIB), (Slot::Read, 5 * MIB),
                (Slot::Intermediate, 5 * MIB), (Slot::Intermediate, 5 * MIB),
                (Slot::Intermediate, 5 * MIB + 1), (Slot::Intermediate, 6 * MIB - 1),
            ] {
                drop(Scratch::take(slot, len).unwrap());
                assert_eq!(capacities(), [4 * MIB; 2]);
            }
            drop(Scratch::intermediate(6 * MIB).unwrap());
            assert_eq!(capacities(), [0, 6 * MIB]);
        }

        #[test]
        fn a_large_idle_intermediate_becomes_the_read_buffer() {
            let packed = Scratch::intermediate(RETAIN_CAP).unwrap();
            let at = packed.as_ptr();
            drop(packed);
            for _ in 0..3 {
                let source = Scratch::read(1 << 20).unwrap();
                assert_eq!(source.as_ptr(), at);
                assert_eq!(source.len(), 1 << 20);
            }
            POOL.with_borrow(|pool| assert_eq!(pool.idle.iter().map(Vec::capacity).sum::<usize>(), RETAIN_CAP));
        }

        #[test]
        fn intermediate_can_reuse_a_large_read_buffer_and_keep_both_allocations() {
            let mut read = Scratch::read(RETAIN_CAP - MIB).unwrap();
            let mut small = Scratch::intermediate(MIB).unwrap();
            let addresses = (read.as_ptr(), small.as_ptr());
            read[0] = 0x2a;
            small[0] = 0x7a;
            drop((read, small));

            for _ in 0..3 {
                let mut packed = Scratch::intermediate(2 * MIB).unwrap();
                let read = Scratch::read(4).unwrap();
                assert_eq!((packed.as_ptr(), read.as_ptr()), addresses);
                assert_eq!(packed.len(), 2 * MIB);
                assert_eq!((packed[0], read[0]), (0x2a, 0x7a));
                packed.truncate(12);
                assert_eq!(packed.len(), 12);
            }
        }

        #[test]
        fn a_larger_read_leaves_the_small_buffer_for_concurrent_output() {
            let small = Scratch::read(MIB).unwrap();
            let large = Scratch::intermediate(RETAIN_CAP - MIB).unwrap();
            let addresses = (large.as_ptr(), small.as_ptr());
            drop((small, large));

            for _ in 0..3 {
                let read = Scratch::read(MIB + 512).unwrap();
                let packed = Scratch::intermediate(MIB).unwrap();
                assert_eq!((read.as_ptr(), packed.as_ptr()), addresses);
            }
        }

        #[test]
        fn swapping_idle_buffers_breaks_a_conflict_streak() {
            drop(Scratch::read(7 * MIB).unwrap());
            drop(Scratch::intermediate(MIB).unwrap());
            for _ in 0..2 {
                drop(Scratch::intermediate(RETAIN_CAP).unwrap());
            }
            // Both requests can use the larger allocation without growing it.
            drop(Scratch::intermediate(2 * MIB).unwrap());
            assert_eq!(capacities(), [MIB, 7 * MIB]);
            POOL.with_borrow(|pool| assert!(pool.streak.is_none()));
            drop(Scratch::read(7 * MIB).unwrap());
            drop(Scratch::intermediate(RETAIN_CAP).unwrap());
            assert_eq!(capacities(), [7 * MIB, MIB]);
            POOL.with_borrow(|pool| assert_eq!(pool.live, 0));
        }

        #[test]
        fn two_stages_share_one_retention_limit_and_outliers_leave_warm_storage_intact() {
            let source = Scratch::read(RETAIN_CAP / 2).unwrap();
            let at = source.as_ptr();
            drop(source);
            drop(Scratch::intermediate(RETAIN_CAP / 2).unwrap());
            drop(Scratch::read(RETAIN_CAP / 2 + 1).unwrap());
            drop(Scratch::intermediate(RETAIN_CAP / 2 + 1).unwrap());
            drop(Scratch::read(RETAIN_CAP + 1).unwrap());
            POOL.with_borrow(|pool| {
                assert!(pool.idle.iter().map(Vec::capacity).sum::<usize>() <= RETAIN_CAP)
            });
            assert_eq!(Scratch::read(1).unwrap().as_ptr(), at);
        }
    }
}
