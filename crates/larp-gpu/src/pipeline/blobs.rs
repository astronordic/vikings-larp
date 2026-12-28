//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save: 5.35 GB with the pipelines of earlier translations in it,
//! over 79 s, and a run that ended before a save did lost all
//! it had compiled (two runs compiled the same 2,500 one after
//! the other).
//!
//! - An entry is `blobs/<first two hex digits>/<the rest>` beside the
//!   library's file: a header of ours (a tag, the blob's length and a hash
//!   of it), then the host's blob. A file that is short, of another tag or
//!   whose hash does not match is counted as damaged and taken as absent.
//! - Entries are written by sharded workers (at the compiling workers'
//!   priority while the title is held for its pipelines, below normal in
//!   play), to a temporary name and renamed when complete: a
//!   file under an entry's name is always whole. The locks shared with
//!   creation are the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call, and the count of
//!   bytes queued ([`ByteGate`]), which a pipeline worker waits on, before
//!   it takes the map, while the queue is full (at most 256 MiB, or an
//!   eighth of the commit headroom); a title thread does not wait, and its
//!   blob is then not kept. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter or driver
//!   (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`). The pipeline is then created without it, the code
//!   counted, and the entry replaced.
//! - The blobs a start loads are copied into one file and read from there by
//!   the next (`super::blobs_pack::Copies`); the entries stay as they are,
//!   and one that is gone is written again from its copy.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

/// The cache's folder for pipelines: the entries in `blobs/` under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The entries' folder: one of its own with the GPU capture library in
/// the process, which the host takes no other run's pipelines with
/// (`crate::pix`), else one for each adapter and user-mode driver version
/// ([`Driver::folder`]).
fn entries() -> Option<&'static Path> {
    static ENTRIES: OnceLock<PathBuf> = OnceLock::new();
    let dir = DIR.get()?;
    Some(
        ENTRIES
            .get_or_init(|| {
                if crate::pix::capturing() {
                    dir.join("blobs-pix")
                } else if let Some(folder) = driver().folder() {
                    driver_entries(dir, driver(), &folder)
                } else {
                    dir.join("blobs")
                }
            })
            .as_path(),
    )
}

/// The host adapter (PCI vendor and device) and its user-mode driver's
/// version, as DXGI gives them (`CheckInterfaceSupport(IDXGIDevice)`).
///
/// A blob's layout is the driver's own: a driver update refuses every blob
/// the previous one made (`D3D12_ERROR_DRIVER_VERSION_MISMATCH`), while the
/// D3D12 runtime's modules (which the warm manifest hashes) stay as they were.
/// Without this in the folder's name and the manifest's identity a start
/// after the update passed every pipeline over as warm, and the title then
/// compiled each one at its first draw. All zeros when it is not known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Driver {
    pub(crate) vendor: u32,
    pub(crate) device: u32,
    pub(crate) umd: u64,
}

impl Driver {
    /// The warm manifest's part (`super::manifest`): vendor, device and
    /// version, little-endian.
    pub(crate) fn identity(self) -> [u8; 16] {
        let mut out = [0; 16];
        out[..4].copy_from_slice(&self.vendor.to_le_bytes());
        out[4..8].copy_from_slice(&self.device.to_le_bytes());
        out[8..].copy_from_slice(&self.umd.to_le_bytes());
        out
    }

    /// `blobs-<vendor>-<device>-<driver version>` in hex (4, 4 and 16
    /// digits); `None` when the adapter is not known.
    fn folder(self) -> Option<String> {
        (self.vendor != 0 || self.device != 0)
            .then(|| format!("blobs-{:04x}-{:04x}-{:016x}", self.vendor, self.device, self.umd))
    }

    /// The vendor, device and driver version of a folder [`Driver::folder`]
    /// names; `None` for any other name.
    fn of_folder(name: &str) -> Option<Self> {
        let rest = name.strip_prefix("blobs-")?;
        let mut fields = rest.split('-');
        let (vendor, device, umd) = (fields.next()?, fields.next()?, fields.next()?);
        let hex = |s: &str, len: usize| {
            (s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
                .then(|| u64::from_str_radix(s, 16).ok())
                .flatten()
        };
        if fields.next().is_some() {
            return None;
        }
        Some(Self { vendor: hex(vendor, 4)? as u32, device: hex(device, 4)? as u32, umd: hex(umd, 16)? })
    }

    /// Whether the entries in `other`'s folder were made by an earlier (or
    /// later) driver of this same adapter: never to be read again by it.
    fn superseded(self, other: Self) -> bool {
        self.umd != 0 && other.umd != 0 && (self.vendor, self.device) == (other.vendor, other.device) && self.umd != other.umd
    }
}

/// The host adapter's [`Driver`], read once from the host's device. All
/// zeros under unit tests, with no host device, or when DXGI cannot say.
pub(crate) fn driver() -> Driver {
    static DRIVER: OnceLock<Driver> = OnceLock::new();
    *DRIVER.get_or_init(|| {
        if cfg!(test) {
            return Driver::default();
        }
        let Some(host) = crate::host::host() else { return Driver::default() };
        let found = adapter_driver(&host.device);
        match found {
            Some(driver) => tracing::info!(
                vendor = format_args!("{:#06x}", driver.vendor),
                device = format_args!("{:#06x}", driver.device),
                umd = format_args!("{}.{}.{}.{}", driver.umd >> 48, driver.umd >> 32 & 0xffff, driver.umd >> 16 & 0xffff, driver.umd & 0xffff),
                "pipeline blobs: this adapter's driver keys the pipelines kept on disk"
            ),
            None => tracing::warn!("pipeline blobs: the adapter's driver version is not known; a driver update will not set the kept pipelines apart"),
        }
        found.unwrap_or_default()
    })
}

/// The adapter of `device` and its user-mode driver's version; the version
/// is 0 if DXGI does not give it.
fn adapter_driver(device: &ID3D12Device) -> Option<Driver> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter1, IDXGIDevice, IDXGIFactory4,
    };
    use windows::core::Interface;
    // SAFETY: plain calls on live objects; the description is copied out.
    unsafe {
        let factory = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
        let adapter = factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid()).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let umd = adapter.CheckInterfaceSupport(&IDXGIDevice::IID).map_or(0, |v| v as u64);
        Some(Driver { vendor: desc.VendorId, device: desc.DeviceId, umd })
    }
}

/// The folder `folder` under `dir` for `driver`'s entries. The first start
/// after an upgrade takes over the flat `blobs` of earlier builds (renamed,
/// in place: the driver itself refuses any blob of another version in it,
/// and then the entry is replaced). Folders of this adapter's earlier
/// drivers can never be read again, and are removed on a thread of their own.
fn driver_entries(dir: &Path, driver: Driver, folder: &str) -> PathBuf {
    let entries = dir.join(folder);
    let legacy = dir.join("blobs");
    if !entries.exists() && legacy.symlink_metadata().is_ok_and(|m| m.is_dir()) {
        match std::fs::rename(&legacy, &entries) {
            Ok(()) => tracing::info!(folder, "pipeline blobs: the kept pipelines of earlier builds now keyed by this driver"),
            Err(e) => tracing::debug!(error = %e, "pipeline blobs: earlier builds' folder left as it is"),
        }
    }
    let stale = superseded_folders(dir, driver);
    if !stale.is_empty() {
        let _ = std::thread::Builder::new().name("larp-blob-prune".into()).spawn(move || {
            for path in stale {
                match std::fs::remove_dir_all(&path) {
                    Ok(()) => tracing::info!(path = %path.display(), "pipeline blobs: removed an earlier driver's pipelines"),
                    Err(e) => tracing::debug!(error = %e, path = %path.display(), "pipeline blobs: an earlier driver's pipelines not removed"),
                }
            }
        });
    }
    entries
}

/// The folders under `dir` of `driver`'s adapter made by another version of
/// its driver ([`Driver::superseded`]); nothing that is not a folder of that
/// exact form, nor a link.
fn superseded_folders(dir: &Path, driver: Driver) -> Vec<PathBuf> {
    let Ok(list) = std::fs::read_dir(dir) else { return Vec::new() };
    list.flatten()
        .filter(|entry| entry.file_type().is_ok_and(|t| t.is_dir()))
        .filter(|entry| {
            entry.file_name().to_str().and_then(Driver::of_folder).is_some_and(|other| driver.superseded(other))
        })
        .map(|entry| entry.path())
        .collect()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`), and says so.
pub(crate) fn save_created() {
    static CREATED_SAVE_LOCK: Mutex<()> = Mutex::new(());
    let _guard = CREATED_SAVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    match super::created::save() {
        Some(Ok((new, listed))) if new > 0 => {
            tracing::debug!(new, listed, "pipeline creations: listed for the next start")
        }
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved"),
        _ => {}
    }
    match super::manifest::flush() {
        Some(Ok(entries)) => tracing::debug!(entries, "pipeline warm manifest: saved for the next start"),
        Some(Err(e)) => tracing::warn!(error = %e, "pipeline warm manifest: not saved"),
        None => {}
    }
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// The pipeline creations running now: thread, what (load, make), the
/// pipeline, and since when (`crate::host::now_us`).
type DriverCall = (u32, &'static str, String, u64);
static CALLS: Mutex<Vec<DriverCall>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Names the pipeline this thread makes next: its shaders.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// The pipeline this thread is making ([`label`]).
pub(super) fn label_now() -> String {
    LABEL.with(|l| l.borrow().clone())
}

/// A creation of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64, #[allow(dead_code)] larp_tracy::Zone);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    let zone = larp_tracy::Zone::at(match what {
        "load" => larp_tracy::location!("pipeline: load"),
        _ => larp_tracy::location!("pipeline: create"),
    });
    zone.text(format_args!("{label}"));
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since, zone)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the pipeline creations
/// running at that moment.
pub(crate) fn removal_note() -> String {
    let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
    describe_calls(&calls, 0)
}

/// The progress thread must not wait on a worker or format under its lock.
pub(super) fn stall_note() -> String {
    stall_snapshot(&CALLS)
}

fn stall_snapshot(registry: &Mutex<Vec<DriverCall>>) -> String {
    let Ok(calls) = registry.try_lock() else {
        return "pipeline calls unavailable".into();
    };
    let visible = calls.len().min(4);
    let omitted = calls.len() - visible;
    let snapshot = calls[..visible].to_vec();
    drop(calls);
    describe_calls(&snapshot, omitted)
}

fn describe_calls(calls: &[DriverCall], omitted: usize) -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipelines: ");
    if calls.is_empty() {
        text.push_str("no creation running");
    }
    for (i, (thread, what, name, since)) in calls.iter().enumerate() {
        let _ = write!(
            text,
            "{}{what} of {name} running for {:.1} ms on thread {thread}",
            if i == 0 { "" } else { ", " },
            now.saturating_sub(*since) as f64 / 1000.0
        );
    }
    if omitted > 0 {
        let _ = write!(text, ", {omitted} more");
    }
    text
}

/// A pipeline's name on disk: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// The entry's file for the pipeline named `name` ([`name`], 32 hex
/// digits).
fn path_of(dir: &Path, name: &str) -> PathBuf {
    let split = name.len().min(2);
    dir.join(&name[..split]).join(&name[split..])
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

fn validated_payload(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() <= HEADER || &bytes[..8] != TAG {
        return None;
    }
    let payload = &bytes[HEADER..];
    let expected = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    (expected == payload.len() as u64
        && bytes[16..HEADER] == blake3::hash(payload).as_bytes()[..16])
        .then_some(payload)
}

fn hex_pair(pair: &[u8; 2]) -> Option<u8> {
    let digit = |b: u8| char::from(b).to_digit(16).map(|n| n as u8);
    Some((digit(pair[0])? << 4) | digit(pair[1])?)
}

fn parse_hex<const N: usize>(hex: &str) -> Option<[u8; N]> {
    let (pairs, remainder) = hex.as_bytes().as_chunks::<2>();
    if pairs.len() != N || !remainder.is_empty() {
        return None;
    }
    let mut bytes = [0; N];
    for (byte, pair) in bytes.iter_mut().zip(pairs) {
        *byte = hex_pair(pair)?;
    }
    Some(bytes)
}

/// The 256 pipeline key prefixes. The scan records candidate files from
/// directory metadata; a normal load verifies the header and payload hash.
struct DiskIndex([RwLock<HashSet<[u8; 16]>>; 256]);

impl DiskIndex {
    fn scan(dir: &Path) -> Self {
        let index = Self(std::array::from_fn(|_| RwLock::new(HashSet::new())));
        let Ok(entries) = std::fs::read_dir(dir) else {
            return index;
        };
        let buckets: Vec<_> = entries
            .flatten()
            .filter_map(|entry| {
                if !entry.file_type().ok()?.is_dir() {
                    return None;
                }
                let [prefix] = parse_hex(entry.file_name().to_str()?)?;
                Some((prefix, entry.path()))
            })
            .collect();

        let next = AtomicUsize::new(0);
        let scan_buckets = || {
            while let Some((prefix, path)) = buckets.get(next.fetch_add(1, Relaxed)) {
                let Ok(entries) = std::fs::read_dir(path) else {
                    continue;
                };
                let keys: Vec<_> = entries
                    .flatten()
                    .filter_map(|entry| {
                        let name = entry.file_name();
                        let suffix: [u8; 15] = parse_hex(name.to_str()?)?;
                        if !entry
                            .metadata()
                            .is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
                        {
                            return None;
                        }
                        let mut key = [0; 16];
                        key[0] = *prefix;
                        key[1..].copy_from_slice(&suffix);
                        Some(key)
                    })
                    .collect();
                index.0[usize::from(*prefix)]
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(keys);
            }
        };
        std::thread::scope(|scope| {
            for _ in 1..buckets.len().min(8) {
                let _ = std::thread::Builder::new().spawn_scoped(scope, &scan_buckets);
            }
            scan_buckets();
        });
        index
    }

    fn contains(&self, key: &[u8; 16]) -> bool {
        self.0[usize::from(key[0])]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(key)
    }

    fn insert(&self, key: [u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key);
    }

    fn remove(&self, key: &[u8; 16]) {
        self.0[usize::from(key[0])]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }
}

static DISK_INDEX: OnceLock<DiskIndex> = OnceLock::new();

fn disk_index(dir: &Path) -> &'static DiskIndex {
    DISK_INDEX.get_or_init(|| DiskIndex::scan(dir))
}

/// Takes the entry named `name`, refused or damaged, out of the index and the
/// copies.
fn invalidate_indexed(name: &str) {
    if let (Some(dir), Some(key)) = (entries(), parse_hex(name)) {
        disk_index(dir).remove(&key);
    }
    if let Some(copies) = copies() {
        copies.remove(name);
    }
}

static COPIES: OnceLock<Option<super::blobs_pack::Copies>> = OnceLock::new();

/// The copies of the entries' blobs, opened by the first pipeline asked for.
fn copies() -> Option<&'static super::blobs_pack::Copies> {
    let dir = entries()?;
    COPIES.get_or_init(|| super::blobs_pack::Copies::open(dir)).as_ref()
}

#[derive(Clone, Copy)]
struct CacheOnly {
    remaining: usize,
    idle: fn() -> bool,
}

thread_local! {
    static CACHE_ONLY: std::cell::Cell<Option<CacheOnly>> = const { std::cell::Cell::new(None) };
}

/// Idle hydration must not compile a missing, damaged or refused blob. A
/// racing draw can turn that same claim into ordinary demand (see on_demand).
pub(super) fn cached_only<T>(limit: &mut usize, idle: fn() -> bool, make: impl FnOnce() -> T) -> T {
    let scope = CacheScope(CACHE_ONLY.replace(Some(CacheOnly { remaining: *limit, idle })));
    let made = make();
    *limit = CACHE_ONLY.get().unwrap().remaining;
    drop(scope);
    made
}

struct CacheScope(Option<CacheOnly>);

impl Drop for CacheScope {
    fn drop(&mut self) {
        CACHE_ONLY.set(self.0);
    }
}

pub(super) fn on_demand<T>(make: impl FnOnce() -> T) -> T {
    let _scope = CacheScope(CACHE_ONLY.take());
    make()
}

fn read_for_hydration(copies: Option<&super::blobs_pack::Copies>, dir: &Path, name: &str, limit: usize) -> Option<Vec<u8>> {
    use std::io::Read;
    if let Some(blob) = copies.and_then(|copies| copies.read_at_most(name, limit)) {
        return Some([header(&blob).as_slice(), &blob].concat());
    }
    let path = path_of(dir, name);
    let file = std::fs::File::open(path).ok()?;
    let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
    if len <= HEADER || len - HEADER > limit {
        return None;
    }
    // Even if the entry changes after metadata(), cap the actual read.
    let mut bytes = Vec::with_capacity(len);
    file.take(len as u64 + 1).read_to_end(&mut bytes).ok()?;
    (bytes.len() == len).then_some(bytes)
}

fn hydrate<T>(
    mut pass: CacheOnly,
    read: impl FnOnce(usize) -> Option<Vec<u8>>,
    create: impl FnOnce(&[u8]) -> windows::core::Result<T>,
) -> windows::core::Result<T> {
    let defer = || {
        WARMING.set((false, true));
        windows::core::Error::from(windows::Win32::Foundation::E_ABORT)
    };
    let left = pass.remaining.min(16 << 20);
    if left == 0 || !(pass.idle)() {
        return Err(defer());
    }
    let bytes = read(left).ok_or_else(defer)?;
    let payload = validated_payload(&bytes).ok_or_else(defer)?;
    if payload.len() > left || !(pass.idle)() {
        return Err(defer());
    }
    pass.remaining -= payload.len();
    CACHE_ONLY.set(Some(pass));
    create(payload).map_err(|_| defer())
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// The last graphics or mesh pipeline name for the warm manifest
    /// on this thread ([`take_last_name`]).
    static LAST_NAME: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Takes the graphics or mesh pipeline name recorded for the warm manifest
/// on this thread, whether made, loaded or passed over.
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|name| name.borrow_mut().take())
}

/// The folder this run's blobs are kept in, if a cache folder is configured.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    entries()
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// Record the name once for the manifest and check the cache when warming.
/// A compute pipeline always needs its host object and never uses the manifest.
fn pass_over_if_on_disk(kind: &str, name: &str) -> bool {
    if kind == "compute" {
        return false;
    }
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if WARMING.get().0 && on_disk(name) {
        WARMING.set((true, true));
        return true;
    }
    false
}

/// Whether the entry named `name` is queued for the writer or on disk at
/// its full header's length (a damaged one is found when it is read).
pub(crate) fn on_disk(name: &str) -> bool {
    if QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|q| q.contains_key(name)) {
        return true;
    }
    let Some(dir) = entries() else { return false };
    if let Some(key) = parse_hex(name) {
        return disk_index(dir).contains(&key);
    }
    std::fs::metadata(path_of(dir, name)).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64)
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Arc<[u8]>),
    /// No entry.
    Absent,
    /// An entry that is short, of another tag or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk, its copy
/// first ([`copies`]).
fn read(name: &str) -> Found {
    if let Some(blob) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|q| q.get(name)) {
        return Found::Blob(blob.clone());
    }
    let Some(dir) = entries() else { return Found::Absent };
    let _zone = larp_tracy::zone!("pipeline blob: read");
    let copies = copies();
    let began = Instant::now();
    if let Some(blob) = copies.and_then(|copies| copies.read(name)) {
        COUNTS.from_copies.fetch_add(1, Relaxed);
        COUNTS.read.add(began.elapsed());
        return Found::Blob(blob.into());
    }
    let bytes = std::fs::read(path_of(dir, name));
    let found = match bytes {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Found::Absent,
        Err(_) => Found::Damaged,
        Ok(bytes) => validated_payload(&bytes)
            .map_or(Found::Damaged, |payload| Found::Blob(Arc::from(payload))),
    };
    COUNTS.read.add(began.elapsed());
    found
}

/// The offline preparation hint needs a valid payload, not just a filename.
/// Never use this as a substitute for driver validation when loading a PSO.
/// A damaged entry is taken away: a start that loads its copy sees only that
/// it is gone, and writes it again.
pub(super) fn valid_payload(name: &str) -> bool {
    let Some(dir) = entries() else { return false };
    let path = path_of(dir, name);
    let whole = std::fs::File::open(&path).and_then(whole_entry);
    if matches!(whole, Ok(false)) {
        let _ = std::fs::remove_file(path);
    }
    whole.unwrap_or(false)
}

/// Whether `file` is an entry as it was written; an error if it cannot be read.
fn whole_entry(mut file: std::fs::File) -> std::io::Result<bool> {
    // Check the file in place without building a second, resident PSO.
    use std::io::Read;
    let size = file.metadata()?.len();
    if size <= HEADER as u64 {
        return Ok(false);
    }
    let mut header = [0u8; HEADER];
    file.read_exact(&mut header)?;
    let len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if &header[..8] != TAG || size - HEADER as u64 != len {
        return Ok(false);
    }
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file)?;
    Ok(hash.count() == len && header[16..] == hash.finalize().as_bytes()[..16])
}

/// A time measured many times: how many, the total and the longest, in
/// microseconds.
struct Timed([AtomicU64; 3]);

impl Timed {
    const fn new() -> Timed {
        Timed([const { AtomicU64::new(0) }; 3])
    }

    fn add(&self, took: Duration) {
        let us = took.as_micros() as u64;
        self.0[0].fetch_add(1, Relaxed);
        self.0[1].fetch_add(us, Relaxed);
        self.0[2].fetch_max(us, Relaxed);
    }

    fn n(&self) -> u64 {
        self.0[0].load(Relaxed)
    }

    /// "<n> in <total> ms, longest <longest> ms".
    fn text(&self) -> String {
        let ms = |i: usize| self.0[i].load(Relaxed) as f64 / 1e3;
        format!("{} in {:.1} ms, longest {:.1} ms", self.n(), ms(1), ms(2))
    }
}

/// The kinds of pipeline [`pipeline`] is given.
const KINDS: [&str; 3] = ["compute", "graphics", "mesh"];

struct Counts {
    /// Pipelines whose entry was not on disk, was damaged, or was refused
    /// by the host (and created without it).
    absent: AtomicU64,
    damaged: AtomicU64,
    /// Entries written, and their bytes (header included); writes that
    /// failed; `GetCachedBlob` calls that failed.
    written: AtomicU64,
    written_bytes: AtomicU64,
    write_failed: AtomicU64,
    blob_failed: AtomicU64,
    /// Entries in the writer's queue now, and the most at once.
    queue: AtomicU64,
    queue_peak: AtomicU64,
    /// The most bytes queued at once ([`QUEUED_BYTES`]); blobs not kept
    /// for want of room; the workers' waits for room (of a millisecond or
    /// more).
    queue_bytes_peak: AtomicU64,
    no_room: AtomicU64,
    room_wait: Timed,
    write: Timed,
    get_blob: Timed,
    /// Reads of entries, and how many of them were of a copy ([`copies`]).
    read: Timed,
    from_copies: AtomicU64,
    /// Creation by kind ([`KINDS`]): with a blob (accepted), and without.
    with_blob: [Timed; 3],
    without: [Timed; 3],
    /// The bytes of the blobs pipelines were created with, by kind: what a
    /// pipeline kept alive holds on the host's side is about its blob.
    blob_bytes: [AtomicU64; 3],
}

impl Counts {
    const fn new() -> Self {
        Self {
            absent: AtomicU64::new(0),
            damaged: AtomicU64::new(0),
            written: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            write_failed: AtomicU64::new(0),
            blob_failed: AtomicU64::new(0),
            queue: AtomicU64::new(0),
            queue_peak: AtomicU64::new(0),
            queue_bytes_peak: AtomicU64::new(0),
            no_room: AtomicU64::new(0),
            room_wait: Timed::new(),
            write: Timed::new(),
            get_blob: Timed::new(),
            read: Timed::new(),
            from_copies: AtomicU64::new(0),
            with_blob: [const { Timed::new() }; 3],
            without: [const { Timed::new() }; 3],
            blob_bytes: [const { AtomicU64::new(0) }; 3],
        }
    }

    fn cache_summary(
        &self,
        shader: (u64, u64, u64),
        loaded_with_blob: u64,
        made_without: u64,
        refused: &Mutex<BTreeMap<i32, u64>>,
    ) -> CacheSummary {
        let refused: u64 = refused.lock().unwrap_or_else(|e| e.into_inner()).values().sum();
        CacheSummary {
            shader_hits: shader.0,
            shader_misses: shader.1,
            shader_store_failures: shader.2,
            loaded_with_blob,
            made_without,
            no_entry: self.absent.load(Relaxed),
            damaged: self.damaged.load(Relaxed),
            refused,
            written: self.written.load(Relaxed),
            pending_writes: self.queue.load(Relaxed),
            write_failed: self.write_failed.load(Relaxed),
            no_blob_from_host: self.blob_failed.load(Relaxed),
            not_kept_no_room: self.no_room.load(Relaxed),
        }
    }
}

static COUNTS: Counts = Counts::new();

/// Blobs the host refused at creation, by result code.
static REFUSED: Mutex<BTreeMap<i32, u64>> = Mutex::new(BTreeMap::new());

/// Pipelines not created because their entry was there ([`unless_on_disk`]).
pub(crate) static PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// Blobs handed to the writer and not on disk yet, by name: a second
/// pipeline of the same name meanwhile is given this one.
static QUEUED: Mutex<Option<HashMap<String, Arc<[u8]>>>> = Mutex::new(None);

/// One creation of a pipeline: with its cached blob, or a fresh compilation.
pub(super) struct Attempt<'a> {
    pub(super) cached: Option<&'a [u8]>,
}

impl Attempt<'_> {
    /// The descriptor and everything it references must outlive this call.
    pub(super) unsafe fn create(
        &self,
        desc: larp_shader::emit::host::PipelineDesc<'_>,
    ) -> windows::core::Result<ID3D12PipelineState> {
        // SAFETY: the caller supplies a live descriptor for this attempt.
        unsafe { larp_shader::emit::host::create_pipeline(desc) }
    }
}

/// The waits between the tries of a creation the host has no memory for.
const MEMORY_WAITS: [Duration; 3] = [Duration::from_millis(100), Duration::from_millis(400), Duration::from_secs(1)];

fn no_memory(e: &windows::core::Error) -> bool {
    crate::cardmem::commit::is_oom_hresult(e.code())
}

/// What `create` makes, tried again after each of [`MEMORY_WAITS`] while the
/// host has no memory for it. A failure returned from here is the pipeline's
/// for the whole run, and a shortage passes: the other workers' compiles end.
fn with_memory<T>(
    create: impl Fn() -> windows::core::Result<T>,
    wait: impl Fn(Duration),
) -> windows::core::Result<T> {
    for pause in MEMORY_WAITS {
        match create() {
            Err(e) if no_memory(&e) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(error = %e, "pipeline blobs: no memory for a pipeline, tried again shortly (said once)");
                });
                wait(pause);
            }
            made => return made,
        }
    }
    create()
}

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by a fresh attempt,
/// its blob then queued for the writer. Returned once made; queuing waits
/// only on a pipeline worker while the writers' queue is full ([`queue`]),
/// at most [`ROOM_PATIENCE`], and never on a title thread.
pub(super) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Attempt<'_>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    if pass_over_if_on_disk(kind, name) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    let kind = KINDS.iter().position(|&k| k == kind).unwrap_or(KINDS.len() - 1);
    if let Some(pass) = CACHE_ONLY.get() {
        // Only an actual disk entry. Leave the writer queue, index, refusal
        // counters and normal compile fallback entirely to foreground demand.
        return hydrate(pass, |limit| read_for_hydration(copies(), entries()?, name, limit), |payload| {
            let started = Instant::now();
            let _call = call("hydrate", name);
            let pso = create(Attempt { cached: Some(payload) })?;
            COUNTS.with_blob[kind].add(started.elapsed());
            COUNTS.blob_bytes[kind].fetch_add(payload.len() as u64, Relaxed);
            LOADED.fetch_add(1, Relaxed);
            Ok(pso)
        });
    }
    let began = Instant::now();
    let (found, replace) = match read(name) {
        Found::Blob(blob) => {
            let created = Instant::now();
            let made = {
                let _call = call("load", name);
                with_memory(|| create(Attempt { cached: Some(&blob) }), std::thread::sleep)
            };
            match made {
                // Nothing against the blob: it stays for the next ask or run.
                Err(e) if no_memory(&e) => return Err(e),
                Ok(pso) => {
                    COUNTS.with_blob[kind].add(created.elapsed());
                    COUNTS.blob_bytes[kind].fetch_add(blob.len() as u64, Relaxed);
                    LOADED.fetch_add(1, Relaxed);
                    if let Some(copies) = copies() {
                        copies.add(name, &blob);
                        // Its copy stood in for a file that a power cut took,
                        // or that found no room in the writers' queue.
                        if !on_disk(name) {
                            queue(name, Arc::clone(&blob), false);
                        }
                    }
                    crate::host::trail(|| {
                        format!(
                            "pipeline blobs: created {} from its blob in {:.1} ms",
                            label_now(),
                            began.elapsed().as_secs_f64() * 1e3
                        )
                    });
                    return Ok(pso);
                }
                Err(e) => {
                    invalidate_indexed(name);
                    let first = {
                        let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
                        let first = refused.is_empty();
                        *refused.entry(e.code().0).or_default() += 1;
                        first
                    };
                    if first {
                        tracing::debug!(
                            error = %e,
                            "pipeline blobs: the host refused a cached blob (another driver or \
                             adapter, or a damaged blob), the pipeline is made without it and its entry replaced; the \
                             counts line has them by code"
                        );
                    }
                    (format!("its blob refused: {e}"), true)
                }
            }
        }
        Found::Absent => {
            if let (Some(index), Some(key)) = (DISK_INDEX.get(), parse_hex(name)) {
                index.remove(&key);
            }
            COUNTS.absent.fetch_add(1, Relaxed);
            ("no blob".to_owned(), false)
        }
        Found::Damaged => {
            invalidate_indexed(name);
            COUNTS.damaged.fetch_add(1, Relaxed);
            ("its blob damaged".to_owned(), true)
        }
    };
    let created = Instant::now();
    let pso = {
        let _call = call("make", name);
        with_memory(|| create(Attempt { cached: None }), std::thread::sleep)?
    };
    COUNTS.without[kind].add(created.elapsed());
    MADE.fetch_add(1, Relaxed);
    crate::drivercache::uncached_pipeline_created();
    crate::host::trail(|| {
        format!(
            "pipeline blobs: made {} in {:.1} ms ({found})",
            label_now(),
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if DIR.get().is_none() {
        return Ok(pso);
    }
    let asked = Instant::now();
    let getting = larp_tracy::zone!("pipeline blob: get from the host");
    // SAFETY: a live pipeline; the blob is copied out before it is let go.
    let blob = unsafe { pso.GetCachedBlob() }.map(|blob| {
        // SAFETY: the blob's own bytes, alive until it is released.
        let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()) };
        Arc::<[u8]>::from(bytes)
    });
    drop(getting);
    COUNTS.get_blob.add(asked.elapsed());
    match blob {
        Ok(blob) if !blob.is_empty() => {
            // One made for its blob alone is not loaded by the next start.
            if !WARMING.get().0 && let Some(copies) = copies() {
                copies.add(name, &blob);
            }
            queue(name, blob, replace)
        }
        Ok(_) => {
            COUNTS.blob_failed.fetch_add(1, Relaxed);
        }
        Err(e) => {
            if COUNTS.blob_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, "pipeline blobs: the host gave none for a pipeline, it is compiled again by the next run");
            }
        }
    }
    Ok(pso)
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { name: String, blob: Arc<[u8]>, replace: bool },
    /// Wakes a writer to save the list of the title's creations, and say
    /// the counts' line after it ([`CREATED_WANTED`], [`run_writer`]).
    Created,
}

/// The bytes of the blobs handed to the writers and not written yet, and
/// the creating threads waiting for room among them ([`queue`]).
///
/// Unbounded, the queue outgrew the writers: up to 24 compiling workers at
/// normal priority against 2 to 4 writers below it, each blob held in
/// memory until written, and the commit charge rose with them (issue #129).
struct ByteGate {
    bytes: Mutex<u64>,
    room: Condvar,
}

impl ByteGate {
    const fn new() -> ByteGate {
        ByteGate { bytes: Mutex::new(0), room: Condvar::new() }
    }

    /// Counts `len` bytes in once they fit under `cap`, waiting up to
    /// `patience` for the writers to make room: whether they were. A blob
    /// larger than `cap` goes when nothing else is queued, so no blob waits
    /// for room that can never be.
    fn acquire(&self, len: u64, cap: u64, patience: Duration) -> bool {
        let deadline = Instant::now() + patience;
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *bytes == 0 || bytes.saturating_add(len) <= cap {
                *bytes += len;
                return true;
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            bytes = self.room.wait_timeout(bytes, left).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// `len` bytes were written (or will never be): room for those waiting.
    fn release(&self, len: u64) {
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *bytes = bytes.saturating_sub(len);
        self.room.notify_all();
    }

    fn queued(&self) -> u64 {
        *self.bytes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The blobs' bytes queued for the writers ([`ByteGate`]).
static QUEUED_BYTES: ByteGate = ByteGate::new();

/// The most bytes queued for the writers at once, and at least what an
/// eighth of the commit headroom allows ([`queue_cap`]).
const QUEUE_CAP: u64 = 256 << 20;
const QUEUE_FLOOR: u64 = 16 << 20;

/// How long a pipeline worker (`super::make`) waits for room before its
/// blob is not kept. Bounds the wait where a writer has stopped or the
/// disk does not answer. A blob not kept is compiled again: by the next
/// run, and in this one too for a graphics pipeline made only for its
/// blob and released (`super::make`), at its first draw.
const ROOM_PATIENCE: Duration = Duration::from_secs(5);

thread_local! {
    /// This thread is a pipeline worker, which waits for room ([`waits_for_room`]).
    static WAITS_FOR_ROOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Called by each pipeline worker as it starts: its blobs wait up to
/// [`ROOM_PATIENCE`] for room in the writers' queue. Every other thread
/// (the title's, making a pipeline a draw waits for) waits for none: with
/// the queue full, its blob is not kept.
pub(crate) fn waits_for_room() {
    WAITS_FOR_ROOM.set(true);
}

/// How long this thread's blobs wait for room ([`waits_for_room`]).
fn room_patience() -> Duration {
    if WAITS_FOR_ROOM.get() { ROOM_PATIENCE } else { Duration::ZERO }
}

/// What this thread does with a blob the writers' queue has no room for.
/// Adapted from Vodka Continued v0.9.2-vram.1.2.0 (9266d16d4, Ibn-batutta),
/// GPL-3.0-or-later.
enum WriterWait {
    /// It waits for room.
    Normal,
    /// The pipeline is published first, if a draw has asked for it by then.
    Watching(Arc<super::make::Pending>),
    /// The blob held back until the pipeline is published.
    Held { name: String, blob: Arc<[u8]>, replace: bool },
}

thread_local! {
    static WRITER_WAIT: RefCell<WriterWait> = const { RefCell::new(WriterWait::Normal) };
}

/// Runs a worker's `make` of `p`. With the writers' queue full the worker
/// waited up to [`ROOM_PATIENCE`] with a finished pipeline in hand that a draw
/// was waiting for. Its blob is held instead, and queued, with that wait, once
/// `make` has published the pipeline.
pub(super) fn publish_before_wait(p: &Arc<super::make::Pending>, make: impl FnOnce()) {
    publish(p, make, |name, blob, replace| queue(&name, blob, replace));
}

/// Whether a draw waits for what this worker makes. Asked as its blob is
/// queued: a draw can ask for a pipeline while the driver compiles it.
pub(super) fn draw_waiting() -> bool {
    WRITER_WAIT.with_borrow(|wait| matches!(wait, WriterWait::Watching(p) if p.first_request_frame().is_some()))
}

fn publish(p: &Arc<super::make::Pending>, make: impl FnOnce(), save: impl FnOnce(String, Arc<[u8]>, bool)) {
    struct Restore(WriterWait);
    impl Drop for Restore {
        fn drop(&mut self) {
            WRITER_WAIT.replace(std::mem::replace(&mut self.0, WriterWait::Normal));
        }
    }
    let _restore = Restore(WRITER_WAIT.replace(WriterWait::Watching(Arc::clone(p))));
    make();
    if let WriterWait::Held { name, blob, replace } = WRITER_WAIT.replace(WriterWait::Normal) {
        save(name, blob, replace);
    }
}

/// Whether `gate` has room for `blob` within `patience`. None: the blob is held
/// until the draw that waits for its pipeline has it ([`publish_before_wait`]).
fn admit(gate: &ByteGate, cap: u64, patience: Duration, name: &str, blob: &Arc<[u8]>, replace: bool) -> Option<bool> {
    let defer = !patience.is_zero() && draw_waiting();
    let room = gate.acquire(blob.len() as u64, cap, if defer { Duration::ZERO } else { patience });
    if !room && defer {
        WRITER_WAIT.replace(WriterWait::Held { name: name.to_owned(), blob: Arc::clone(blob), replace });
        return None;
    }
    Some(room)
}

/// What the writers' queue may hold: an eighth of the commit headroom
/// (`crate::host::available_commit_headroom`), between [`QUEUE_FLOOR`] and
/// [`QUEUE_CAP`]; the cap if the headroom is not known.
fn queue_cap(headroom: Option<u64>) -> u64 {
    headroom.map_or(QUEUE_CAP, |h| (h / 8).clamp(QUEUE_FLOOR, QUEUE_CAP))
}

/// Set by [`save_soon`]: the next writer to take a job appends the list of
/// the title's creations first, ahead of the entries queued before it.
static CREATED_WANTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A writer's loop: each job, and before it the list's save if one is
/// wanted (`created`), once for all writers. On shard 0's channel the save
/// waited behind every entry queued there before it, and the title's
/// creations noted meanwhile stayed in memory (`super::created`); a
/// [`Job::Created`] now only wakes an idle writer. Ends when the channel's
/// senders are gone.
fn run_writer(
    jobs: std::sync::mpsc::Receiver<Job>,
    created: &std::sync::atomic::AtomicBool,
    mut entry: impl FnMut(String, Arc<[u8]>, bool),
    mut save: impl FnMut(),
) {
    for job in jobs {
        if created.swap(false, AcqRel) {
            save();
        }
        if let Job::Entry { name, blob, replace } = job {
            entry(name, blob, replace);
        }
    }
}

// A caller at the shutdown fence depends on every writer. Give those
// jobs startup priority and the same EcoQoS opt-out for the bounded wait.
static FLUSH_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn follow_writer_priority(current: &mut Option<bool>) {
    let raised = super::make::bulk_building() || FLUSH_WAITERS.load(Acquire) != 0;
    super::make::sync_writer_priority(raised, current);
}

static FLUSH: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static CREATED_DIRS: OnceLock<RwLock<HashSet<PathBuf>>> = OnceLock::new();
static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn writer_count(logical: usize) -> usize {
    (logical / 4).clamp(2, 4)
}

fn shard(name: &str, count: usize) -> usize {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    name.hash(&mut hash);
    hash.finish() as usize % count
}

fn created_dirs() -> &'static RwLock<HashSet<PathBuf>> {
    CREATED_DIRS.get_or_init(|| RwLock::new(HashSet::new()))
}

fn ensure_parent_dir(parent: &Path) -> std::io::Result<()> {
    let cache = created_dirs();
    if !cache
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains(parent)
    {
        std::fs::create_dir_all(parent)?;
        cache
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(parent.to_path_buf());
    }
    Ok(())
}

/// Hands `blob` to the writer, once the writers' queue has room for it
/// ([`QUEUED_BYTES`]): waited for here, before [`QUEUED`] is taken, so the
/// lookups of other creating threads go on meanwhile. A blob that finds no
/// room in this thread's patience ([`room_patience`]: a worker's
/// [`ROOM_PATIENCE`], none for a title thread) is not kept.
fn queue(name: &str, blob: Arc<[u8]>, replace: bool) {
    let cap = queue_cap(crate::host::available_commit_headroom());
    let patience = room_patience();
    let began = Instant::now();
    let Some(room) = admit(&QUEUED_BYTES, cap, patience, name, &blob, replace) else { return };
    let waited = began.elapsed();
    if waited >= Duration::from_millis(1) {
        COUNTS.room_wait.add(waited);
    }
    if !room {
        if COUNTS.no_room.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                queued_mb = QUEUED_BYTES.queued() / 1_000_000,
                cap_mb = cap / 1_000_000,
                waited_ms = patience.as_millis() as u64,
                "pipeline blobs: the writers' queue had no room for a blob, it is not kept and is compiled again \
                 (the first; the counts line has them all)"
            );
        }
        return;
    }
    COUNTS.queue_bytes_peak.fetch_max(QUEUED_BYTES.queued(), Relaxed);
    let mut queued = QUEUED.lock().unwrap_or_else(|e| e.into_inner());
    queued
        .get_or_insert_with(HashMap::new)
        .insert(name.to_owned(), Arc::clone(&blob));
    COUNTS
        .queue_peak
        .fetch_max(COUNTS.queue.fetch_add(1, Relaxed) + 1, Relaxed);
    // Keep insertion and submission in the same order for jobs sharing a key.
    let sent = send(Job::Entry {
        name: name.to_owned(),
        blob: Arc::clone(&blob),
        replace,
    });
    drop(queued);
    if !sent {
        forget(name, &blob);
    }
}

/// Removes a finished job's entry if a later job has not replaced it, and
/// gives its bytes back to the queue ([`QUEUED_BYTES`]): by its own blob,
/// which a replacement under the same name does not change.
fn forget(name: &str, blob: &Arc<[u8]>) {
    QUEUED_BYTES.release(blob.len() as u64);
    if let Some(queued) = QUEUED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && queued
            .get(name)
            .is_some_and(|entry| Arc::ptr_eq(entry, blob))
    {
        queued.remove(name);
    }
    if COUNTS.queue.fetch_sub(1, AcqRel) == 1 {
        let (lock, done) = &FLUSH;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Sends `job` to a writer shard, starting the pool on first use.
fn send(job: Job) -> bool {
    static WRITERS: OnceLock<Vec<Sender<Job>>> = OnceLock::new();
    let writers = WRITERS.get_or_init(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let count = writer_count(logical);
        let mut writers = Vec::with_capacity(count);
        for i in 0..count {
            let (sender, jobs) = channel();
            let worker = std::thread::Builder::new().name(format!("larp-pipeline-blobs-{i}")).spawn(move || {
                // At the compiling workers' priority while the title is held
                // for its pipelines, so the queue they fill is written as
                // fast; below the title's threads in play
                // (`super::make::sync_writer_priority`).
                let mut current_bulk = None;
                follow_writer_priority(&mut current_bulk);
                run_writer(
                    jobs,
                    &CREATED_WANTED,
                    |name, blob, replace| {
                        follow_writer_priority(&mut current_bulk);
                        if let Some(dir) = entries() {
                            write(dir, disk_index(dir), &name, &blob, replace);
                        }
                        forget(&name, &blob);
                    },
                    || {
                        save_created();
                        say("a save of the list");
                    },
                );
            });
            match worker {
                Ok(_) => writers.push(sender),
                Err(error) => tracing::warn!(%error, worker = i, "pipeline blobs: writer thread did not start"),
            }
        }
        writers
    });
    if writers.is_empty() {
        return false;
    }
    let index = match &job {
        Job::Entry { name, .. } => shard(name, writers.len()),
        Job::Created => 0,
    };
    writers[index].send(job).is_ok()
}

/// Writes to a unique temporary path beside the entry, then renames it when whole.
fn write(dir: &Path, index: &DiskIndex, name: &str, blob: &[u8], replace: bool) {
    let _zone = larp_tracy::zone!("pipeline blob: write");
    let path = path_of(dir, name);
    let key = parse_hex(name);
    if !replace && std::fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() > HEADER as u64) {
        if let Some(key) = key {
            index.insert(key);
        }
        return;
    }
    let began = Instant::now();
    let seq = TMP_SEQ.fetch_add(1, Relaxed);
    let tmp = path.with_extension(format!("{}.{seq}.tmp", std::process::id()));
    let written = (|| -> std::io::Result<()> {
        let parent = path.parent().expect("blob path has a parent");
        ensure_parent_dir(parent)?;
        let mut file = match std::fs::File::create(&tmp) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                created_dirs()
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(parent);
                ensure_parent_dir(parent)?;
                std::fs::File::create(&tmp)?
            }
            result => result?,
        };
        use std::io::Write;
        thread_local! {
            static WRITE_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        }
        WRITE_BUF.with(|buf| {
            let mut buf = buf.borrow_mut();
            buf.reserve(HEADER + blob.len());
            buf.extend_from_slice(&header(blob));
            buf.extend_from_slice(blob);
            let result = file.write_all(&buf);
            buf.clear();
            if buf.capacity() > (4 << 20) {
                buf.shrink_to(1 << 20);
            }
            result
        })?;
        drop(file);
        std::fs::rename(&tmp, &path)
    })();
    COUNTS.write.add(began.elapsed());
    match written {
        Ok(()) => {
            if let Some(key) = key {
                index.insert(key);
            }
            COUNTS.written.fetch_add(1, Relaxed);
            COUNTS.written_bytes.fetch_add((HEADER + blob.len()) as u64, Relaxed);
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(error = %e, path = %path.display(), "pipeline blobs: an entry was not written");
            }
        }
    }
}

/// The host's sweep checks once per second. Start a save at most every
/// 20 s here, including a rebuilt manifest that only reused existing blobs.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if WRITTEN.load(Relaxed) == written && !metadata_pending() {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    request_save();
}

fn metadata_pending() -> bool {
    super::created::waiting() || super::manifest::waiting()
}

/// Cumulative shader-translation and pipeline-blob cache counts since start
/// (`pending_writes` is the live writer queue depth). Non-destructive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheSummary {
    shader_hits: u64,
    shader_misses: u64,
    shader_store_failures: u64,
    loaded_with_blob: u64,
    made_without: u64,
    no_entry: u64,
    damaged: u64,
    refused: u64,
    written: u64,
    pending_writes: u64,
    write_failed: u64,
    no_blob_from_host: u64,
    not_kept_no_room: u64,
}

/// The first drain may occur either before or after the render-phase fence.
/// Report cumulative totals at both, without draining counters or flushing the writer.
pub(super) fn report_cache_reuse(checkpoint: &'static str) {
    let (shader_hits, shader_misses) = crate::shader_cache::counts();
    let summary = COUNTS.cache_summary(
        (shader_hits, shader_misses, crate::shader_cache::store_failures()),
        LOADED.load(Relaxed),
        MADE.load(Relaxed),
        &REFUSED,
    );
    // Normal launcher logs use info. Distinguish a manifest refresh
    // from driver refusals or a cache that cannot be persisted.
    tracing::info!(
        checkpoint,
        shader_hits = summary.shader_hits,
        shader_misses = summary.shader_misses,
        shader_store_failures = summary.shader_store_failures,
        loaded_with_blob = summary.loaded_with_blob,
        made_without = summary.made_without,
        no_entry = summary.no_entry,
        damaged = summary.damaged,
        refused = summary.refused,
        written = summary.written,
        pending_writes = summary.pending_writes,
        write_failed = summary.write_failed,
        no_blob_from_host = summary.no_blob_from_host,
        not_kept_no_room = summary.not_kept_no_room,
        from_copies = COUNTS.from_copies.load(Relaxed),
        blob_reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        "pipelines: {checkpoint} cache reuse (times are summed over the threads)"
    );
    crate::shader_links::report(checkpoint);
}

/// Checkpoint a short startup even if the next sweep or normal exit
/// never happens. The progress thread never waits for disk I/O.
pub(super) fn startup_drained() {
    if metadata_pending() {
        request_save();
    }
    if let Some(Some(copies)) = COPIES.get() {
        copies.flush(Duration::ZERO);
    }
    report_cache_reuse("startup");
}

fn request_save() {
    // The flag has the next writer to take a job save first
    // ([`run_writer`]); the job wakes one if all are idle.
    CREATED_WANTED.store(true, Release);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written, then says the counts.
pub(crate) fn end() {
    let until = Instant::now() + Duration::from_secs(2);
    FLUSH_WAITERS.fetch_add(1, Release);
    let (lock, done) = &FLUSH;
    let held = lock.lock().unwrap_or_else(|e| e.into_inner());
    drop(
        done.wait_timeout_while(held, Duration::from_secs(2), |_| {
            COUNTS.queue.load(Acquire) > 0
        })
        .unwrap_or_else(|e| e.into_inner()),
    );
    if let Some(Some(copies)) = COPIES.get() {
        copies.flush(until.saturating_duration_since(Instant::now()));
    }
    FLUSH_WAITERS.fetch_sub(1, Release);
    say("the end");
}

fn by_kind(timed: &[Timed; 3]) -> String {
    KINDS.iter().zip(timed).map(|(kind, t)| format!("{kind} {}", t.text())).collect::<Vec<_>>().join("; ")
}

/// The counts' line, said `at` a save of the list, the end, or the
/// diagnostics report.
fn say(at: &str) {
    let refused = {
        let refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
        let n: u64 = refused.values().sum();
        let codes: Vec<String> = refused.iter().map(|(code, n)| format!("{n} with {:#x}", *code as u32)).collect();
        if codes.is_empty() { "0".to_owned() } else { format!("{n} ({})", codes.join(", ")) }
    };
    let blob_mb = KINDS
        .iter()
        .zip(&COUNTS.blob_bytes)
        .map(|(kind, b)| format!("{kind} {:.0}", b.load(Relaxed) as f64 / 1e6))
        .collect::<Vec<_>>()
        .join("; ");
    let loaded: u64 = COUNTS.with_blob.iter().map(Timed::n).sum();
    let made: u64 = COUNTS.without.iter().map(Timed::n).sum();
    tracing::debug!(
        at,
        loaded_with_blob = loaded,
        made_without = made,
        no_entry = COUNTS.absent.load(Relaxed),
        damaged = COUNTS.damaged.load(Relaxed),
        refused = %refused,
        written = COUNTS.written.load(Relaxed),
        written_mb = format_args!("{:.1}", COUNTS.written_bytes.load(Relaxed) as f64 / 1e6),
        write_failed = COUNTS.write_failed.load(Relaxed),
        no_blob_from_host = COUNTS.blob_failed.load(Relaxed),
        queue_now = COUNTS.queue.load(Relaxed),
        queue_peak = COUNTS.queue_peak.load(Relaxed),
        queue_peak_mb = format_args!("{:.1}", COUNTS.queue_bytes_peak.load(Relaxed) as f64 / 1e6),
        not_kept_no_room = COUNTS.no_room.load(Relaxed),
        waits_for_room = %COUNTS.room_wait.text(),
        writes = %COUNTS.write.text(),
        get_cached_blob = %COUNTS.get_blob.text(),
        reads = %COUNTS.read.text(),
        create_with_blob = %by_kind(&COUNTS.with_blob),
        create_without = %by_kind(&COUNTS.without),
        blob_mb = %blob_mb,
        "pipeline blobs since the start: pipelines created with their blob and made without one (no entry \
         on disk, a damaged entry, or a blob the host refused, by result code), entries written by the writer \
         thread and their MB, its queue now and at most (entries and MB), blobs not kept for want of room in it, \
         and the times: waits for room, writes, GetCachedBlob, reads, creation with a blob and without by kind, \
         and the MB of the blobs created with by kind"
    );
}

/// The diagnostics report's line (`copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    say("the diagnostics report");
}

#[cfg(test)]
mod tests;
