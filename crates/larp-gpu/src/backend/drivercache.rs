//! Trims cold NVIDIA DXCache mappings from the Windows working set.

use std::sync::{Mutex, Once, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Memory::WIN32_MEMORY_REGION_INFORMATION;

/// Scheduled looks, independent of uncached pipeline notifications.
const LOOKS: u32 = 5;
const PIECE: usize = 64 << 20;
const PAGE: usize = 4096;

// Advisory only. The pipeline queue always has its own deadline and never
// waits for this idle thread to finish or assumes a trim freed any RAM.
static PRESSURE_CHECK: AtomicBool = AtomicBool::new(false);

pub(crate) fn pressure_check_pending() -> bool {
    PRESSURE_CHECK.load(Ordering::Relaxed)
}

// Only native NVIDIA automatic/pressure schedules publish a worker. A warm
// startup can leave DXCache unmapped until the first in-world compilation.
static WORKER: OnceLock<std::thread::Thread> = OnceLock::new();
static PENDING: AtomicBool = AtomicBool::new(false);
static RETRIM: AtomicBool = AtomicBool::new(false);
static CRITICAL: AtomicBool = AtomicBool::new(false);
static PROBING: AtomicBool = AtomicBool::new(false);
static WARM_MAPPED: AtomicBool = AtomicBool::new(false);
static LAST_MAPPED_MB: AtomicU64 = AtomicU64::new(0);

pub(crate) fn adaptive() -> bool {
    WORKER.get().is_some()
}

pub(crate) fn warm_mapped() -> bool {
    WARM_MAPPED.load(Ordering::Acquire) && !is_probing()
}

pub(crate) fn is_probing() -> bool {
    PROBING.load(Ordering::Acquire)
}

pub(crate) fn last_mapped_mb() -> u64 {
    LAST_MAPPED_MB.load(Ordering::Relaxed)
}

/// The driver can fault a previously trimmed mapping back in before a
/// compile returns. Request a pass even without a completion notification.
pub(crate) fn long_wait() {
    if let Some(worker) = WORKER.get()
        && request_retrim(crate::pipeline::recovering_preloads())
    {
        worker.unpark();
    }
}

/// Physical RAM just ran short ([`crate::heaps::second`]): the driver's
/// shader cache mappings are the largest pages to give back. Request a pass
/// now rather than at the next completion.
pub(crate) fn physical_pressure_rose() {
    if let Some(worker) = WORKER.get()
        && request_retrim(crate::pipeline::recovering_preloads())
    {
        worker.unpark();
    }
}

fn request_retrim(preloading: bool) -> bool {
    if preloading {
        return false;
    }
    RETRIM.store(true, Ordering::Relaxed);
    PENDING.store(true, Ordering::Release);
    true
}

fn take_retrim(look: Option<u32>) -> bool {
    look.is_none() && RETRIM.swap(false, Ordering::Relaxed)
}

/// Every pass that trims earlier views again goes through [`BurstTimer`] and
/// so shares its cooldown: lasting pressure must not trim back to back.
fn request_critical(critical: &AtomicBool, pending: &AtomicBool) {
    critical.store(true, Ordering::Relaxed);
    pending.store(true, Ordering::Release);
}

/// A critical request trims earlier views again, as the driver faults them
/// back in, unless the pass it waited for has already returned the RAM.
fn take_critical(flag: &AtomicBool, look: Option<u32>, still_low: impl FnOnce() -> bool) -> bool {
    look.is_none() && flag.swap(false, Ordering::Relaxed) && still_low()
}

fn ram_low() -> bool {
    crate::pipeline::compile_budget(usize::MAX).1 == Some(crate::pipeline::MemoryLimit::Ram)
}

// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later
/// A pass asked for by the end of startup's pipeline warming
/// ([`startup_warming_finished`]), not yet run.
static AFTER_STARTUP: AtomicBool = AtomicBool::new(false);

/// Trim once after pipeline warming by default, even with ample headroom.
fn parse_after_startup(raw: Option<&str>) -> bool {
    raw.is_none_or(|raw| !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn after_startup_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_after_startup(std::env::var("LARP_DRIVER_CACHE_TRIM_AFTER_STARTUP").ok().as_deref()))
}

/// Warming can bring GiBs of mapped DXCache pages back into the working set.
/// Revisit all views, including those in DONE. Only native NVIDIA automatic
/// and pressure schedules publish a worker. Report mode remains read-only.
pub(crate) fn startup_warming_finished() {
    if !after_startup_enabled() {
        return;
    }
    if let Some(worker) = WORKER.get() {
        request_after_startup(&AFTER_STARTUP, &PENDING);
        worker.unpark();
    }
}

fn request_after_startup(after: &AtomicBool, pending: &AtomicBool) {
    after.store(true, Ordering::Release);
    pending.store(true, Ordering::Release);
}

fn take_after_startup(after: &AtomicBool) -> bool {
    after.swap(false, Ordering::Acquire)
}

fn request_check(pending: &AtomicBool, preloading: bool) -> bool {
    !preloading && !pending.swap(true, Ordering::AcqRel)
}

pub(crate) fn uncached_pipeline_created() {
    if let Some(worker) = WORKER.get()
        && request_check(&PENDING, crate::pipeline::recovering_preloads())
    {
        worker.unpark();
    }
}

// Coalesce a burst from its first completion, without letting continuous
// compilation push the deadline back. A completion during a scan requests
// one more pass after the cooldown. Only the idle worker owns this timer.
#[derive(Default)]
struct BurstTimer {
    due: Option<Instant>,
    allowed: Option<Instant>,
}

impl BurstTimer {
    const DEBOUNCE: Duration = Duration::from_millis(150);
    const COOLDOWN: Duration = Duration::from_secs(5);

    fn delay(&mut self, now: Instant, pending: bool) -> Option<Duration> {
        if !pending {
            return None;
        }
        let due = *self.due.get_or_insert_with(|| {
            let first = now + Self::DEBOUNCE;
            self.allowed.map_or(first, |allowed| allowed.max(first))
        });
        Some(due.saturating_duration_since(now))
    }

    fn completed(&mut self, now: Instant) {
        self.due = None;
        self.cool_down(now);
    }

    /// A scheduled look trimmed as well. A request it left pending waits as
    /// long as after any other pass.
    fn cool_down(&mut self, now: Instant) {
        let allowed = now + Self::COOLDOWN;
        self.allowed = Some(allowed);
        self.due = self.due.map(|due| due.max(allowed));
    }

    /// After a scheduled look. One that RAM pressure pulled forward wants the
    /// views trimmed before as well, as they can be what came back. It never
    /// trims those itself: the request waits for the shared cooldown.
    fn looked(&mut self, now: Instant, trimmed: bool, early: bool, critical: &AtomicBool, pending: &AtomicBool) {
        if trimmed {
            self.cool_down(now);
        }
        if early {
            request_critical(critical, pending);
        }
    }

    // A proactive pass neither consumes a scheduled look nor restarts the
    // pressure sample interval. After the last look, park until notified.
    fn wait(&mut self, until: Option<Instant>, mut inspect: impl FnMut()) {
        loop {
            let now = Instant::now();
            if until.is_some_and(|end| now >= end) {
                return;
            }
            let delay = self.delay(now, PENDING.load(Ordering::Acquire));
            if delay == Some(Duration::ZERO) {
                PENDING.store(false, Ordering::Release);
                inspect();
                self.completed(Instant::now());
                continue;
            }
            match (delay, until.map(|end| end - now)) {
                (Some(a), Some(b)) => std::thread::park_timeout(a.min(b)),
                (Some(dt), None) | (None, Some(dt)) => std::thread::park_timeout(dt),
                (None, None) => std::thread::park(),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Schedule {
    Automatic,
    // Trial: a view first observed at a later look can fault back in before
    // the render-phase fence. Allow one pressure-triggered pass in five looks.
    Pressure,
    Report,
    Seconds(u64),
}

impl Schedule {
    fn configured() -> Option<Self> {
        static SCHEDULE: OnceLock<Option<Schedule>> = OnceLock::new();
        *SCHEDULE.get_or_init(|| Self::parse(std::env::var("LARP_DRIVER_CACHE_TRIM").ok().as_deref()))
    }

    fn parse(value: Option<&str>) -> Option<Self> {
        match value.unwrap_or("1").trim() {
            "report" => Some(Self::Report),
            "pressure" => Some(Self::Pressure),
            "1" => Some(Self::Automatic),
            s => s.parse::<u64>().ok().filter(|&n| n >= 2).map(Self::Seconds),
        }
    }

    fn interval(self) -> Duration {
        Duration::from_secs(match self {
            Self::Automatic | Self::Pressure | Self::Report => 60,
            Self::Seconds(n) => n,
        })
    }

    fn adaptive(self) -> bool {
        matches!(self, Self::Automatic | Self::Pressure)
    }

    fn keep_waiting(self, look: u32, accelerated: bool) -> bool {
        self == Self::Pressure && !accelerated && look < LOOKS
    }
}

/// Free physical RAM and free commit above which the automatic schedule
/// leaves the driver's cache in the working set ([`skips_trim`]).
const AMPLE_MEMORY: u64 = 8 << 30;

/// `LARP_DRIVER_CACHE_TRIM_PRESSURE` (default on; `0`/`off` trims
/// unconditionally, as before): the automatic schedule trims the driver's
/// cache only under memory pressure.
fn parse_pressure_gate(raw: Option<&str>) -> bool {
    raw.is_none_or(|raw| !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn pressure_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_pressure_gate(std::env::var("LARP_DRIVER_CACHE_TRIM_PRESSURE").ok().as_deref());
        tracing::info!(
            on,
            ample_mb = AMPLE_MEMORY >> 20,
            "driver shader cache: automatic trims only under RAM or commit pressure (LARP_DRIVER_CACHE_TRIM_PRESSURE)"
        );
        on
    })
}

/// Whether `headroom` (free commit, free physical RAM; bytes) leaves
/// [`AMPLE_MEMORY`] of both. Unknown is not ample.
pub(crate) fn ample_memory(headroom: Option<(u64, u64)>) -> bool {
    matches!(headroom, Some((commit, physical)) if commit > AMPLE_MEMORY && physical > AMPLE_MEMORY)
}

/// Whether a pass of `schedule` leaves the cache's pages in the working
/// set: the automatic schedule with the pressure gate on, a pass not
/// advanced by startup pressure (`early`) nor asked for by the end of
/// startup's warming (`after_startup`, [`startup_warming_finished`]), and
/// ample memory. Trimming then frees nothing anyone needs and costs every
/// page the driver reads next a fault: a page fault per 4 KiB of cache on
/// each in-world compile after every burst. Explicit schedules (`pressure`,
/// `report`, seconds) keep their own behaviour.
fn skips_trim(
    schedule: Schedule,
    gate: bool,
    early: bool,
    after_startup: bool,
    headroom: Option<(u64, u64)>,
) -> bool {
    schedule == Schedule::Automatic && gate && !early && !after_startup && ample_memory(headroom)
}

/// Passes that left the cache in the working set ([`skips_trim`]).
static TRIMS_SKIPPED: AtomicU64 = AtomicU64::new(0);

fn physical_pressure(sample: Option<(u64, u64)>, floor: Option<u64>) -> bool {
    matches!((sample, floor), (Some((commit, ram)), Some(limit)) if ram < limit && commit >= limit)
}

// A large mapped DXCache can consume physical RAM before a normal check.
// Pull one check forward after two consecutive low samples.
// This idle worker never takes the pipeline queue lock. Commit pressure alone
// cannot be addressed by trimming file-backed pages.
fn wait_for_pressure(
    mut remaining: Duration,
    step: Duration,
    mut sleep: impl FnMut(Duration),
    mut sample: impl FnMut() -> bool,
) -> bool {
    let mut low = false;
    while remaining > step {
        sleep(step);
        remaining -= step;
        let now = sample();
        if low && now {
            return true;
        }
        low = now;
    }
    sleep(remaining);
    false
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
/// Whether a mapped file is the driver's shader cache, by its path as the
/// system gives it (`\Device\HarddiskVolumeN\...\NVIDIA\DXCache\x.nvph`).
///
/// @HombaGay420 (#3816): a relocated cache (`%LOCALAPPDATA%\NVIDIA\DXCache` as a junction or
/// symlink to another folder, #3815) maps under its target's path instead, so
/// views under the resolved cache folder count as well.
fn is_driver_cache(path: &str) -> bool {
    in_driver_cache(path, resolved_cache_dir())
}

fn in_driver_cache(path: &str, resolved: Option<&str>) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("\\nvidia\\dxcache\\") || resolved.is_some_and(|dir| path.starts_with(dir))
}

/// The folder of the driver's shader cache: the one this program's driver profile names
/// (`crate::nvprofile`), else the driver's own, which every program shares and which can hold tens
/// of gigabytes that this process never maps.
fn cache_dir() -> Option<std::path::PathBuf> {
    match crate::nvprofile::profile_dxcache() {
        Some(dir) => Some(dir.to_owned()),
        None => Some(std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("NVIDIA").join("DXCache")),
    }
}

// read_dir follows the same directory junction as final_nt_path. Its NT
// device name is for matching mapped views, not a Win32 directory path.
// Count only top-level files, without opening their contents. An incomplete
// estimate must not authorize a potentially expensive probe.
fn cache_bytes(dir: &std::path::Path) -> Option<u64> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(0),
        Err(_) => return None,
    };
    let mut bytes = 0u64;
    for (i, entry) in entries.enumerate() {
        if i >= 65_536 {
            return None;
        }
        let metadata = entry.ok()?.metadata().ok()?;
        if metadata.is_file() {
            bytes = bytes.checked_add(metadata.len())?;
        }
    }
    Some(bytes)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WarmMode {
    Off,
    On,
    Auto,
}

impl WarmMode {
    fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => Self::Off,
            "1" | "on" | "true" => Self::On,
            _ => Self::Auto,
        }
    }
}

const RAM_MARGIN: u64 = 512 << 20;

fn fits_in_ram(available: Option<u64>, cache: Option<u64>) -> bool {
    let required = cache.and_then(|n| n.checked_add(RAM_MARGIN));
    matches!((available, required), (Some(avail), Some(needed)) if avail >= needed)
}

/// `\Device\HarddiskVolumeN\...\` (lowercase, trailing backslash) of the
/// folder [`cache_dir`] finally resolves to, once. The
/// system follows junctions and symlinks while opening (a reparse loop just
/// fails to open), and this only widens which mapped views count. It never
/// deletes or writes anything there; a trim only drops pages from our working set.
fn resolved_cache_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = cache_dir()?;
        let resolved = final_nt_path(&dir)?;
        tracing::debug!(dir = %dir.display(), %resolved, "driver shader cache folder");
        Some(resolved)
    })
    .as_deref()
}

fn final_nt_path(dir: &std::path::Path) -> Option<String> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, RawHandle};
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const VOLUME_NAME_NT: u32 = 2;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFinalPathNameByHandleW(file: RawHandle, path: *mut u16, len: u32, flags: u32) -> u32;
    }

    // Follow reparse points with zero requested access and the default
    // read/write/delete sharing. The File closes the handle on every exit.
    let file = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(dir)
        .ok()?;
    let mut name = [0u16; 1024];
    // SAFETY: a live file handle and space for name.len() UTF-16 words.
    let n = unsafe {
        GetFinalPathNameByHandleW(file.as_raw_handle(), name.as_mut_ptr(), name.len() as u32, VOLUME_NAME_NT)
    };
    let n = n as usize;
    if n == 0 || n >= name.len() {
        return None;
    }
    cache_prefix(&String::from_utf16_lossy(&name[..n]))
}

/// Lowercase with one trailing backslash, so `...\DXCache2` never matches.
/// Refuses a bare volume root, which would accept every mapped file on it.
fn cache_prefix(nt: &str) -> Option<String> {
    let trimmed = nt.trim_end_matches('\\');
    let rest = trimmed.strip_prefix("\\Device\\")?;
    // At least volume plus one folder.
    (rest.matches('\\').count() >= 1).then(|| format!("{}\\", trimmed.to_ascii_lowercase()))
}

/// Called before pipeline workers start and from periodic host maintenance.
/// Publish the pending check before an idle worker can be delayed by compilation.
pub(crate) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let Some(schedule) = Schedule::configured() else {
            return;
        };
        let adaptive = schedule.adaptive();
        PRESSURE_CHECK.store(adaptive, Ordering::Relaxed);
        match std::thread::Builder::new()
            .name("larp-driver-cache".into())
            .spawn(move || run(schedule, adaptive))
        {
            Ok(handle) if adaptive => {
                let _ = WORKER.set(handle.thread().clone());
            }
            Ok(_) => {}
            Err(error) => {
                PRESSURE_CHECK.store(false, Ordering::Relaxed);
                tracing::warn!(%error, "could not start the driver cache trimmer");
            }
        }
    });
}

#[derive(Clone, PartialEq, Eq)]
struct CacheView {
    base: usize,
    len: usize,
    path: String,
}

// Serialize scans and trims so a stale snapshot cannot forget a mapping the
// other thread just trimmed. Never hold this lock across a driver compile.
struct TrimState {
    done: Vec<CacheView>,
    // Only a successful startup check permits later trims to open the
    // inline compilation gate. A skipped probe keeps bounded worker waits.
    allow_inline: bool,
}

static STATE: Mutex<TrimState> = Mutex::new(TrimState { done: Vec::new(), allow_inline: false });

#[derive(Debug, PartialEq, Eq)]
enum WarmAction {
    Skip,
    Probe,
    Trim,
}

impl TrimState {
    fn begin_warm(&mut self, mode: WarmMode, views: &[CacheView], has_headroom: impl FnOnce() -> bool) -> WarmAction {
        // Only a new probe needs RAM for the driver's CRC walk. Off still
        // permits trimming existing views, but never enables inline compiles.
        self.allow_inline = false;
        match mode {
            WarmMode::On => WarmAction::Probe,
            _ if !needs_probe(views) => {
                self.allow_inline = mode == WarmMode::Auto;
                WarmAction::Trim
            }
            WarmMode::Auto if has_headroom() => WarmAction::Probe,
            _ => WarmAction::Skip,
        }
    }

    fn publish_warm(&self) -> bool {
        let mapped = self.allow_inline && !is_probing() && !needs_probe(&self.done);
        WARM_MAPPED.store(mapped, Ordering::Release);
        mapped
    }
}

// The startup thread sets PROBING under STATE before releasing it to
// compile. Check under the same lock and keep it through every take_out.
fn lock_for_trim() -> Option<std::sync::MutexGuard<'static, TrimState>> {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    (!is_probing()).then_some(state)
}

struct ProbeGuard<'a>(&'a AtomicBool);

impl<'a> ProbeGuard<'a> {
    fn begin(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn needs_probe(views: &[CacheView]) -> bool {
    !views.iter().any(|v| v.len >= 1 << 30)
}

/// Whether the thread trims before its first wait. Explicit intervals and
/// reports keep their timing.
fn trims_at_start(adaptive: bool, views: &[CacheView]) -> bool {
    adaptive && !needs_probe(views)
}

fn trim_views(
    done: &mut Vec<CacheView>,
    fresh: &[&CacheView],
    retrim: bool,
    mut trim: impl FnMut(&CacheView) -> u64,
) -> u64 {
    let earlier = done.len();
    let mut skipped = 0;
    for &view in fresh {
        let missed = trim(view);
        skipped += missed;
        if missed == 0 {
            done.push(view.clone());
        }
    }
    if retrim {
        for view in &done[..earlier] {
            skipped += trim(view);
        }
    }
    skipped
}

/// An internal, never dispatched PSO. Its literal changes on every launch
/// and survives optimization because the shader writes it to the UAV.
fn compile_probe() -> windows::core::Result<()> {
    use crate::host;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER_TYPE_UAV,
        D3D12_SHADER_BYTECODE, ID3D12PipelineState,
    };
    use windows::core::s;

    let device = &host::host().ok_or_else(windows::core::Error::empty)?.device;
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_millis() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let code = host::compile(&source, s!("main"), s!("cs_5_1"))?;
    let params = [host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)];
    let root = host::root_signature_from_params(device, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: the signature and shader bytes live through creation.
    let result = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
    result.map(drop)
}

fn wait_for_probe(
    recv: &std::sync::mpsc::Receiver<bool>,
    interval: Duration,
    limit: Duration,
    mut progress: impl FnMut(Duration),
) -> Result<bool, std::sync::mpsc::RecvTimeoutError> {
    use std::sync::mpsc::RecvTimeoutError;
    let start = Instant::now();
    loop {
        let remaining = limit.saturating_sub(start.elapsed());
        match recv.recv_timeout(interval.min(remaining)) {
            Err(RecvTimeoutError::Timeout) if start.elapsed() < limit => progress(start.elapsed()),
            result => return result,
        }
    }
}

fn probe(guard: ProbeGuard<'static>) -> Result<(), &'static str> {
    use std::sync::mpsc::RecvTimeoutError;
    let (send, recv) = std::sync::mpsc::channel();
    let worker = std::thread::Builder::new().name("larp-cache-probe".into()).spawn(move || {
        let ok = compile_probe().is_ok();
        drop(guard);
        let _ = send.send(ok);
    });
    let worker = worker.map_err(|_| "spawn failed")?;
    // Mapping the file precedes the driver's CRC walk. Keep the render
    // phase held and the watchdog fed until the driver actually returns.
    let result = wait_for_probe(&recv, Duration::from_secs(15), Duration::from_secs(600), |elapsed| {
        tracing::info!(elapsed_s = elapsed.as_secs(), "driver shader cache: waiting for startup probe");
    });
    if result == Err(RecvTimeoutError::Timeout) {
        // Never release the title into the driver's global lock.
        crate::host::fail_without_device(
            "NVIDIA driver cache probe exceeded 600 s. Retry with LARP_DRIVER_CACHE_WARM=0.",
        );
    }
    worker.join().map_err(|_| "thread exited")?;
    match result {
        Ok(true) => Ok(()),
        Ok(false) => Err("compile failed"),
        Err(_) => Err("thread exited"),
    }
}

pub(crate) fn warm_at_startup() {
    let started = Instant::now();
    let mode = WarmMode::parse(std::env::var("LARP_DRIVER_CACHE_WARM").ok().as_deref());
    if mode == WarmMode::Off {
        tracing::info!(status = "disabled", "driver shader cache: startup warm-map disabled");
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut views = find();
    let action = state.begin_warm(mode, &views, || {
        let cache = cache_dir().and_then(|dir| cache_bytes(&dir));
        let available = crate::host::available_physical_ram();
        if !fits_in_ram(available, cache) {
            let mb = |n: Option<u64>| n.map_or_else(|| "unknown".to_owned(), |n| (n >> 20).to_string());
            tracing::info!(
                status = "skipped_low_ram", avail_phys_mb = %mb(available), cache_mb = %mb(cache),
                margin_mb = RAM_MARGIN >> 20,
                "driver shader cache: insufficient or unknown RAM headroom, keeping compiles on workers"
            );
            return false;
        }
        true
    });
    if action == WarmAction::Skip {
        return;
    }
    let forced = action == WarmAction::Probe;
    let status = if forced {
        let guard = ProbeGuard::begin(&PROBING);
        drop(state);
        let result = probe(guard);
        state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        views = find();
        state.allow_inline = result.is_ok();
        result.err().unwrap_or("compiled")
    } else {
        "already mapped"
    };
    state.done.retain(|view| views.contains(view));
    // The probe itself used to evict the mapping even if the subsequent
    // scheduled pass skipped trimming. done tracks actual trims only.
    let keep = Schedule::configured().is_some_and(|schedule| {
        skips_trim(schedule, pressure_gate(), false, false, crate::pipeline::avail_memory_headroom())
    });
    let (skipped, mapped) = if keep {
        let mapped = state.allow_inline && !is_probing() && !needs_probe(&views);
        WARM_MAPPED.store(mapped, Ordering::Release);
        (0, mapped)
    } else {
        let fresh: Vec<_> = views.iter().filter(|v| !state.done.contains(v)).collect();
        let skipped = trim_views(&mut state.done, &fresh, false, |view| take_out(view, || {}));
        (skipped, state.publish_warm())
    };
    tracing::info!(
        forced, status, keep, views = views.len(), mapped_mb = last_mapped_mb(), warm_mapped = mapped,
        skipped, elapsed_ms = started.elapsed().as_millis(),
        "driver shader cache: startup warm-map"
    );
}

fn set_pass_priority(bulk: bool) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_NORMAL,
    };
    let priority = if bulk { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_IDLE };
    // SAFETY: a plain call on our own thread.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), priority);
    }
}

/// A pass of the trimmer's own thread, which is IDLE so VirtualQuery /
/// VirtualUnlock address-space walks never preempt title or D3D12 threads on
/// 6C/12T CPUs. Only a bulk preload pass raises it while compile workers wait
/// for the RAM it returns.
struct Pass {
    bulk: std::cell::Cell<bool>,
}

impl Pass {
    fn begin(bulk: bool) -> Self {
        set_pass_priority(bulk);
        Self { bulk: std::cell::Cell::new(bulk) }
    }

    /// Called for each piece: the world can start in the middle of a pass.
    fn follow(&self, bulk: bool) {
        if self.bulk.replace(bulk) != bulk {
            set_pass_priority(bulk);
        }
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        set_pass_priority(false);
    }
}

fn run(schedule: Schedule, mut adaptive: bool) {
    set_pass_priority(false);
    let trim = schedule != Schedule::Report;
    let every = schedule.interval();
    let trial = adaptive && schedule == Schedule::Pressure;
    let step = Duration::from_millis(if trial { 500 } else { 1000 });
    // Returns whether it trimmed anything.
    let inspect = |look: Option<u32>, early: bool| {
        let pass = Pass::begin(crate::pipeline::recovering_preloads());
        let take_out = |view: &CacheView| take_out(view, || pass.follow(crate::pipeline::recovering_preloads()));
        let t0 = Instant::now();
        let after_startup = take_after_startup(&AFTER_STARTUP);
        if trim
            && skips_trim(schedule, pressure_gate(), early, after_startup, crate::pipeline::avail_memory_headroom())
        {
            // Consume a retrim request: nothing was trimmed for the driver to
            // fault back in.
            let _ = take_retrim(look);
            let skipped = TRIMS_SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
            // No address-space walk unless the claim gate is still closed:
            // the cache's view mapped is all it asks for (a mapped view in
            // the working set serves a compile on a title thread as well
            // as a trimmed one).
            if !warm_mapped()
                && let Some(state) = lock_for_trim()
                && state.allow_inline
                && !needs_probe(&find())
            {
                WARM_MAPPED.store(true, Ordering::Release);
            }
            if look.is_some() || skipped == 1 {
                let headroom = crate::pipeline::avail_memory_headroom().map(|(c, p)| (c >> 20, p >> 20));
                tracing::info!(
                    ?look, skipped, commit_physical_mb = ?headroom, elapsed_ms = t0.elapsed().as_millis(),
                    "driver shader cache: left in the working set, RAM and commit are ample \
                     (LARP_DRIVER_CACHE_TRIM_PRESSURE)"
                );
            }
            return false;
        }
        let Some(mut state) = lock_for_trim() else {
            tracing::debug!(look, "driver shader cache: skipping trim while startup probe is active");
            return false;
        };
        // After startup every view is taken out again: warming faulted the
        // ones trimmed earlier (`warm_at_startup`) back in.
        let retrim = take_retrim(look) | after_startup | take_critical(&CRITICAL, look, ram_low);
        let done = &mut state.done;
        let views = find();
        done.retain(|view| views.contains(view));
        let headroom = || crate::pipeline::avail_memory_headroom().map(|(c, p)| (c >> 20, p >> 20));
        let before_trim = (trial && early).then(headroom).flatten();
        let mapped_mb = last_mapped_mb();
        let fresh: Vec<_> = views.iter().filter(|v| !done.contains(v)).collect();
        // `resident()` issues hundreds of `K32QueryWorkingSetEx` syscalls across
        // gigabytes of DXCache mappings, holding the process working-set lock
        // for ~15-19 seconds per look. Only query working-set residency in
        // diagnostic `report` mode where no trimming occurs.
        let back: u64 = if !trim {
            done.iter().map(|v| resident(v.base, v.len)).sum()
        } else {
            0
        };
        let before: u64 = if !trim {
            fresh.iter().map(|v| resident(v.base, v.len)).sum()
        } else {
            0
        };
        let earlier = done.len();
        let skipped = if trim { trim_views(done, &fresh, retrim, take_out) } else { 0 };
        // A fresh cache may first reach full size after the startup probe.
        // Only a successful startup check allows opening the inline gate.
        state.publish_warm();
        let trimmed = trim && (!fresh.is_empty() || retrim && earlier != 0);
        if trial && early {
            tracing::info!(
                look, new_views = fresh.len(), before_commit_physical_mb = ?before_trim,
                after_commit_physical_mb = ?headroom(), elapsed_ms = t0.elapsed().as_millis(),
                "driver shader cache: startup RAM pressure check finished"
            );
        }
        drop(state);
        if trial && (early || !fresh.is_empty()) {
            crate::pipeline::resample_drawn_preloads();
        }
        let mb = |b: u64| b >> 20;
        if after_startup && trim {
            tracing::info!(
                mapped_mb, views = views.len(), skipped, elapsed_ms = t0.elapsed().as_millis(),
                "driver shader cache: taken out of the working set after startup pipeline warming, its pages stay \
                 in the system's file cache (LARP_DRIVER_CACHE_TRIM_AFTER_STARTUP)"
            );
        }
        let Some(look) = look else {
            if retrim || !fresh.is_empty() {
                tracing::info!(
                    mapped_mb, new_views = fresh.len(), retrim, skipped, elapsed_ms = t0.elapsed().as_millis(),
                    "driver shader cache: checked views during pipeline creation"
                );
            }
            return trimmed;
        };
        tracing::info!(
            "driver shader cache (LARP_DRIVER_CACHE_TRIM), look {look} of {LOOKS}: {} views of {} MB mapped; new views {} \
             {}; pieces skipped as the range was no longer that view {} (must be 0); {} ms",
            views.len(),
            mapped_mb,
            fresh.len(),
            if trim {
                if fresh.is_empty() {
                    "already trimmed".to_owned()
                } else {
                    "trimmed from working set".to_owned()
                }
            } else {
                format!(
                    "with {} MB in the working set (report: left in); earlier views {} MB resident",
                    mb(before),
                    mb(back),
                )
            },
            skipped,
            t0.elapsed().as_millis(),
        );
        trimmed
    };
    let proactive = adaptive;
    let mut bursts = BurstTimer::default();
    // The pool is being sized right now, and a mapped cache can hold most of
    // the RAM. This takes none of the scheduled looks.
    if trims_at_start(adaptive, &find()) {
        tracing::info!(mapped_mb = last_mapped_mb(), "driver shader cache: already mapped, trimming at the start");
        inspect(None, false);
        bursts.completed(Instant::now());
    }
    for look in 1..=LOOKS {
        let mut sleep = |dt| {
            if proactive {
                bursts.wait(Some(Instant::now() + dt), || {
                    inspect(None, false);
                });
            } else {
                std::thread::sleep(dt);
            }
        };
        let early = if adaptive {
            wait_for_pressure(every, step, &mut sleep, || {
                if !crate::pipeline::recovering_preloads() {
                    return false;
                }
                if trial {
                    physical_pressure(
                        crate::pipeline::avail_memory_headroom(),
                        crate::pipeline::drawn_preload_floor(),
                    )
                } else {
                    ram_low()
                }
            })
        } else {
            sleep(every);
            false
        };
        if early {
            tracing::info!(look, "driver shader cache: advancing check under sustained startup RAM pressure");
        }
        let trimmed = inspect(Some(look), early);
        bursts.looked(Instant::now(), trimmed, early, &CRITICAL, &PENDING);
        adaptive &= schedule.keep_waiting(look, early);
        PRESSURE_CHECK.store(adaptive, Ordering::Relaxed);
    }
    if proactive {
        bursts.wait(None, || {
            inspect(None, false);
        });
    }
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

fn mapped_path(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 1024];
    // SAFETY: queries a mapping in this process and writes at most name.len() words.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    (n > 0 && (n as usize) < name.len()).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// Query the whole allocation containing `at`, even across protection changes.
/// Cache only the API address. The mapping can change between pieces.
fn allocation_info(at: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    use std::ffi::c_void;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::MemoryRegionInfo;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type Query = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;
    static API: std::sync::OnceLock<Option<Query>> = std::sync::OnceLock::new();
    let query = API.get_or_init(|| {
        // SAFETY: the memory API set resolves to an already loaded system
        // module. The signature matches QueryVirtualMemoryInformation.
        unsafe {
            let module = GetModuleHandleA(c"api-ms-win-core-memory-l1-1-4.dll".as_ptr().cast());
            if module.is_null() {
                return None;
            }
            let proc = GetProcAddress(module, c"QueryVirtualMemoryInformation".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(proc))
        }
    });
    let query = query.as_ref()?;

    let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: the query inspects our own address space and fills the
    // supplied structure. The allocation can disappear between queries.
    let ok = unsafe {
        query(
            GetCurrentProcess(),
            at as *const _,
            MemoryRegionInfo,
            std::ptr::from_mut(&mut info).cast(),
            size_of_val(&info),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(info)
}

fn allocation_end(base: usize, from: usize) -> Option<usize> {
    let info = allocation_info(base)?;
    let end = base.checked_add(info.RegionSize)?;
    (info.AllocationBase as usize == base && end >= from && end.is_multiple_of(PAGE)).then_some(end)
}

/// Skip the allocation in one query where possible, falling back to
/// galloping and binary search with `VirtualQuery` from `from`.
/// Avoids walking tens of thousands of 4KB/64KB sub-regions inside fragmented
/// `MEM_PRIVATE` game arenas or 16 GB DXCache `MEM_MAPPED` views (cut `find()`
/// from ~80,000 ms / 35% kernel CPU down to <50 ms).
fn skip_allocation(alloc_base: usize, from: usize) -> usize {
    allocation_end(alloc_base, from).unwrap_or_else(|| walk_allocation(alloc_base, from))
}

fn walk_allocation(alloc_base: usize, from: usize) -> usize {
    let mut lo = from;
    let mut step = 64usize << 10; // start at 64 KiB
    let mut hi: Option<usize> = None;
    while let Some(probe) = lo.checked_add(step) {
        if let Some(m) = query(probe)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            step = step.saturating_mul(2).min(1usize << 30);
        } else {
            hi = Some(probe);
            break;
        }
    }
    let Some(mut hi) = hi else {
        return lo;
    };
    while lo < hi {
        let mid = lo + ((hi - lo) / 2);
        let aligned = mid & !(PAGE - 1);
        if aligned <= lo {
            if let Some(m) = query(lo)
                && m.AllocationBase as usize == alloc_base
            {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            }
            break;
        }
        if let Some(m) = query(aligned)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        } else {
            hi = aligned;
        }
    }
    lo
}

// memoryapi.h: MappedDataFile is the second bit, independent of other attributes.
const MAPPED_DATA_FILE: u32 = 1 << 1;

/// At an allocation boundary the region query gives us its complete extent
/// without first walking the page table of a potentially multi-GiB region.
/// A hole, an interior address after a concurrent remap, or unavailable
/// metadata goes through the original VirtualQuery walk.
fn allocation_span(at: usize, info: &WIN32_MEMORY_REGION_INFORMATION) -> Option<(usize, bool)> {
    let end = at.checked_add(info.RegionSize)?;
    if at == 0 || info.AllocationBase as usize != at || end <= at || !end.is_multiple_of(PAGE) {
        return None;
    }
    // SAFETY: the query initializes this union. All bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    Some((end, flags & MAPPED_DATA_FILE != 0))
}

fn scan_region(at: usize) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    if let Some(span) = allocation_info(at).and_then(|info| allocation_span(at, &info)) {
        return Some(span);
    }
    let m = query(at)?;
    let base = m.BaseAddress as usize;
    let alloc = m.AllocationBase as usize;
    let next = base.checked_add(m.RegionSize)?;
    if alloc == 0 {
        return Some((next, false));
    }
    if m.Type == MEM_MAPPED && alloc == base && base == at {
        let len = view_len(base);
        return if len == 0 { Some((next, false)) } else { Some((base.checked_add(len)?, true)) };
    }
    Some((skip_allocation(alloc, next), false))
}

/// The views of the driver's shader cache in the process.
fn find() -> Vec<CacheView> {
    const MIN_CACHE_REGION: usize = 4 << 20;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut steps = 0u32;
    while let Some((end, file)) = scan_region(at) {
        if end <= at {
            break;
        }
        let len = end - at;
        if file && len >= MIN_CACHE_REGION
            && let Some(path) = mapped_path(at).filter(|p| is_driver_cache(p))
        {
            views.push(CacheView { base: at, len, path });
        }
        at = end;
        steps = steps.wrapping_add(1);
        if steps.is_multiple_of(128) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mapped: u64 = views.iter().map(|v| v.len as u64).sum();
    LAST_MAPPED_MB.store(mapped >> 20, Ordering::Relaxed);
    views
}

/// The length of the view at `base`: its regions while they share it as
/// their allocation base (O(log N) via [`skip_allocation`]).
fn view_len(base: usize) -> usize {
    let Some(m) = query(base) else {
        return 0;
    };
    if m.AllocationBase as usize != base {
        return 0;
    }
    let end = skip_allocation(base, (m.BaseAddress as usize).saturating_add(m.RegionSize));
    end.saturating_sub(base)
}

/// A single allocation snapshot must cover both endpoints of `[at, last]`.
fn covers_piece(
    view: &CacheView,
    at: usize,
    last: usize,
    info: &WIN32_MEMORY_REGION_INFORMATION,
) -> bool {
    // SAFETY: the query initialized the union; all bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    flags & MAPPED_DATA_FILE != 0
        && info.AllocationBase as usize == view.base
        && info.RegionSize == view.len
        && view.base <= at
        && at <= last
        && view
            .base
            .checked_add(info.RegionSize)
            .is_some_and(|end| last < end)
}

fn still_view(view: &CacheView, at: usize, last: usize) -> bool {
    // VirtualQuery can scan the whole remaining run of identical pages
    // at each endpoint, repeatedly walking the tail of a multi-GiB view.
    if let Some(info) = allocation_info(at) {
        return covers_piece(view, at, last, &info);
    }
    // Older Windows, or a failed query. Never retry a known mismatch.
    [at, last].into_iter().all(|addr| {
        query(addr).is_some_and(|m| {
            m.Type == windows_sys::Win32::System::Memory::MEM_MAPPED
                && m.AllocationBase as usize == view.base
        })
    })
}

/// Bytes of `[base, base + len)` in the working set, by `QueryWorkingSetEx`
/// a piece at a time with a 1 ms pause between.
fn resident(base: usize, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut q: Vec<[usize; 2]> = Vec::with_capacity(PIECE / PAGE);
    let mut pages = 0u64;
    let mut at = base;
    while at < base + len {
        let n = PIECE.min(base + len - at);
        q.clear();
        q.extend((0..n / PAGE).map(|i| [at + i * PAGE, 0]));
        // SAFETY: our own process; `q` holds that many entries of two words
        // (address, attributes), as the call's structure is laid out.
        if unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                q.as_mut_ptr().cast(),
                size_of_val(&q[..]) as u32,
            )
        } != 0
        {
            pages += q.iter().filter(|e| e[1] & 1 != 0).count() as u64;
        }
        at += n;
        std::thread::sleep(Duration::from_millis(1));
    }
    pages * PAGE as u64
}

/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with 2 ms between, each piece only while the range is still that
/// view. Returns the pieces skipped (must be 0).
fn take_out(view: &CacheView, mut on_piece: impl FnMut()) -> u64 {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut at = view.base;
    let Some(end) = view.base.checked_add(view.len) else {
        return view.len.div_ceil(PIECE) as u64;
    };
    let mut skipped = 0;
    while at < end {
        on_piece();
        let n = PIECE.min(end - at);
        if !still_view(view, at, at + n - 1)
            || mapped_path(at).as_deref() != Some(view.path.as_str())
        {
            skipped += (end - at).div_ceil(PIECE) as u64;
            break;
        }
        // SAFETY: a view of the process's own, checked just above; on memory
        // that is not locked the call fails with ERROR_NOT_LOCKED and has
        // taken the pages out of the working set.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::sleep(Duration::from_millis(2));
    }
    skipped
}

#[cfg(test)]
mod tests;
