//! Offline shader preparation. Scan large files in windows and send distinct
//! containers to workers as they are decoded. Only the scanner owns the hash set.
use std::collections::{HashSet, VecDeque};
use std::io::Write as _;
use std::path::PathBuf;
use std::sync::{Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use anyhow::Result;
use larp_gpu::pipeline::MemoryLimit;
use larp_hle::modules::d3d12x;
use larp_shader::HwStage;
use larp_shader::emit::host;

use super::discovery::{self, Found};
use super::{VertexStubs, check_pipeline, lock, open_host, worker_threads};

mod working_set;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum PrepareMode {
    /// Translate shaders without the additional D3D12 pipeline checks.
    Fast,
    /// Also warm compute and shaders from previously drawn graphics pipelines.
    Balanced,
    /// Request a host pipeline for every successfully translated shader.
    Full,
}

impl PrepareMode {
    fn wants_pipeline(self, stage: HwStage, drawn: bool) -> bool {
        match self {
            Self::Fast => false,
            Self::Balanced => matches!(stage, HwStage::Cs) || drawn,
            Self::Full => true,
        }
    }

    // Adapted from hodenbaer (6d68f383, #1430). A replacement can supply
    // the stage, and only a definitive negative should bypass the driver.
    fn check_resolved(
        self,
        stage: HwStage,
        drawn: bool,
        mesh_support: Option<bool>,
        check: impl FnOnce() -> bool,
    ) -> PipelineCheck {
        if !self.wants_pipeline(stage, drawn) {
            PipelineCheck::NotRequested
        } else if stage == HwStage::Ms && mesh_support == Some(false) {
            PipelineCheck::UnsupportedMesh
        } else {
            PipelineCheck::Attempted(check())
        }
    }
}

enum PipelineCheck {
    NotRequested,
    UnsupportedMesh,
    Attempted(bool),
}

const MAX_BYTES: usize = 256 << 20;
const LIMIT_INTERVAL: Duration = Duration::from_millis(250);
const SCAN_REPORT_INTERVAL: Duration = Duration::from_secs(2);
const PROGRESS_INTERVAL: Duration = Duration::from_secs(2);

fn byte_budget(slots: usize) -> usize {
    // Keep the queue small when pressure has throttled workers.
    if slots <= 2 {
        MAX_BYTES / 8
    } else {
        MAX_BYTES
    }
}

#[derive(Default)]
struct State {
    waiting: VecDeque<(Vec<u8>, blake3::Hash)>,
    // Includes containers being processed. Admit a single oversized item alone.
    bytes: usize,
    active: usize,
    limit: Option<(MemoryLimit, usize)>,
    closed: bool,
    aborted: bool,
}

/// How the queue stood at a look of [`Queue::report_status`].
#[derive(Clone, Copy)]
struct Look {
    active: usize,
    closed: bool,
    aborted: bool,
}

#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    ready: Condvar,
    space: Condvar,
    limit_changed: Condvar,
}

impl Queue {
    fn push(
        &self,
        bytes: Vec<u8>,
        hash: blake3::Hash,
        limit: impl FnMut() -> usize,
        on_wait: impl FnMut(),
    ) -> Result<()> {
        self.push_with(bytes, hash, limit, LIMIT_INTERVAL, on_wait)
    }

    fn push_with(
        &self,
        bytes: Vec<u8>,
        hash: blake3::Hash,
        mut limit: impl FnMut() -> usize,
        interval: Duration,
        mut on_wait: impl FnMut(),
    ) -> Result<()> {
        let size = bytes.capacity();
        let interval = interval.max(Duration::from_millis(1));
        let mut q = lock(&self.state);
        let mut next_wait = None;
        loop {
            if q.closed {
                anyhow::bail!("shader worker exited during discovery");
            }
            if q.bytes == 0 || size == 0 || size <= limit().saturating_sub(q.bytes) {
                break;
            }
            let now = Instant::now();
            let deadline = *next_wait.get_or_insert_with(|| now + interval);
            let remaining = deadline.saturating_duration_since(now);
            if remaining.is_zero() {
                drop(q);
                on_wait();
                next_wait = Some(Instant::now() + interval);
                q = lock(&self.state);
                continue;
            }
            q = self
                .space
                .wait_timeout(q, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        q.bytes += size;
        q.waiting.push_back((bytes, hash));
        self.ready.notify_one();
        Ok(())
    }

    fn take(&self, budget: &impl Fn() -> (usize, Option<MemoryLimit>)) -> Option<(Vec<u8>, blake3::Hash)> {
        let mut q = lock(&self.state);
        loop {
            if q.waiting.is_empty() {
                if q.closed {
                    return None;
                }
                q = self.ready.wait(q).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let (slots, reason) = budget();
            let limit = reason.map(|why| (why, slots));
            if q.limit != limit {
                q.limit = limit;
                self.limit_changed.notify_one();
            }
            if q.active < slots.max(1) {
                break;
            }
            // Adapted from hodenbaer #1201. Discovery can be blocked on
            // bytes while active workers are in the driver. Memory can
            // recover without a queue event, even after discovery ends.
            q = self
                .ready
                .wait_timeout(q, LIMIT_INTERVAL)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        let bytes = q.waiting.pop_front()?;
        q.active += 1;
        Some(bytes)
    }

    // A stalled driver can keep every active worker from reporting progress.
    // Share the limit listener, but keep a separate deadline so limit changes
    // cannot starve slow batches. Never call a callback under the queue lock.
    fn report_status(
        &self,
        interval: Duration,
        mut report: impl FnMut(String),
        mut progress: impl FnMut(Look),
        mut recover_ram: impl FnMut(),
    ) {
        let mut reported = None;
        let mut next_limit = Instant::now();
        let mut next_progress = next_limit + interval;
        let mut scan_finished = false;
        let mut q = lock(&self.state);
        loop {
            let now = Instant::now();
            let drained = q.closed && q.waiting.is_empty();
            if q.limit != reported && (drained || now >= next_limit) {
                let limit = q.limit;
                drop(q);
                reported = limit;
                report(match limit {
                    Some((MemoryLimit::Commit, n)) => format!("COMPILE_LIMIT commit {n}"),
                    Some((MemoryLimit::Ram, n)) => format!("COMPILE_LIMIT ram {n}"),
                    None => "COMPILE_LIMIT none 0".into(),
                });
                next_limit = Instant::now() + LIMIT_INTERVAL;
                q = lock(&self.state);
                continue;
            }
            // Admission ends before the last driver calls return, after a
            // worker's panic too: the others can still be in the driver.
            if drained && q.active == 0 {
                return;
            }
            // The scanner and the compiler run together. Check at the end of
            // the scan and on the existing timer, including while discovery is
            // blocked on queue space. Never trim under the admission lock.
            let tick = now >= next_progress;
            if tick || (q.closed && !scan_finished) {
                scan_finished = q.closed;
                let ram_limited = !drained && matches!(q.limit, Some((MemoryLimit::Ram, _)));
                let look = Look { active: q.active, closed: q.closed, aborted: q.aborted };
                drop(q);
                if ram_limited {
                    recover_ram();
                }
                if tick {
                    // During the scan too: with every worker stuck the queue
                    // stays full and the scan never ends.
                    progress(look);
                    next_progress = Instant::now() + interval;
                }
                q = lock(&self.state);
                continue;
            }
            let deadline = if q.limit == reported {
                next_progress
            } else {
                next_progress.min(next_limit)
            };
            q = self.limit_changed
                .wait_timeout(q, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    fn finish(&self, size: usize) {
        let mut q = lock(&self.state);
        q.bytes -= size;
        q.active -= 1;
        if q.closed && q.active == 0 && q.waiting.is_empty() {
            self.limit_changed.notify_one();
        }
        self.space.notify_one();
        // Another worker may have been held back by a low commit limit.
        self.ready.notify_one();
    }
}

/// A container being worked on: finished when done with, on unwinding too.
struct Working<'a>(&'a Queue, usize);

impl Drop for Working<'_> {
    fn drop(&mut self) {
        self.0.finish(self.1);
    }
}

// Close on EOF and on unwinding either side. A failed worker must not leave
// discovery blocked on the byte budget, or peers waiting for an active slot.
struct Close<'a>(&'a Queue);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        let mut q = lock(&self.0.state);
        q.closed = true;
        if std::thread::panicking() {
            q.aborted = true;
            q.waiting.clear();
        }
        self.0.ready.notify_all();
        self.0.space.notify_all();
        self.0.limit_changed.notify_one();
    }
}

#[derive(Default)]
struct Stats {
    done: usize,
    skipped: usize,
    skipped_reasons: super::Skipped,
    pipelines: usize,
    failed_pipelines: usize,
    unsupported_mesh: usize,
    shader_time: Duration,
    pipeline_time: Duration,
    total: Option<usize>,
    last_reported: Option<usize>,
}

impl Stats {
    // Fast mode, policy exclusions and failed translations never attempt a
    // pipeline. A driver rejection does not undo a successful translation.
    fn record(&mut self, failure: Option<(&str, blake3::Hash)>, check: PipelineCheck) {
        self.done += 1;
        if let Some((error, hash)) = failure {
            self.skipped += 1;
            self.skipped_reasons.add(error, hash);
        }
        match check {
            PipelineCheck::Attempted(true) => self.pipelines += 1,
            PipelineCheck::Attempted(false) => self.failed_pipelines += 1,
            PipelineCheck::UnsupportedMesh => self.unsupported_mesh += 1,
            PipelineCheck::NotRequested => {}
        }
    }

    fn report_completion(&mut self, emit: impl FnOnce(String)) {
        if self.done.is_multiple_of(64) || self.total == Some(self.done) {
            self.report(emit);
        }
    }

    // The total is exact only at EOF. Serialize progress with completions so
    // delayed workers cannot move the launcher's counter backwards.
    fn report(&mut self, emit: impl FnOnce(String)) {
        if let Some(total) = self.total
            && self.last_reported != Some(self.done)
        {
            emit(format!("PROGRESS {}/{total}", self.done));
            self.last_reported = Some(self.done);
        }
    }
}

fn print_status(line: String) {
    println!("{line}");
    let _ = std::io::stdout().flush();
}

/// How long no shader may finish before the preparation leaves the rest to
/// the game. `LARP_PREPARE_STALL_S`, in seconds; 0 waits for ever.
fn prepare_stall_limit() -> Option<Duration> {
    let seconds = std::env::var("LARP_PREPARE_STALL_S")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(300);
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

/// Tells when no job has finished for a while. A driver call that never
/// returns keeps its worker, and nothing can take it back.
struct StallClock {
    done: usize,
    idle: Duration,
    seen: Instant,
}

impl StallClock {
    fn new(now: Instant) -> Self {
        Self { done: 0, idle: Duration::ZERO, seen: now }
    }

    /// One look counts for two intervals at most: a PC that slept is no stall.
    /// Nor is a scan that has found no work: a slow disk.
    fn stalled(&mut self, done: usize, active: usize, now: Instant, limit: Duration) -> bool {
        let step = now.saturating_duration_since(self.seen).min(PROGRESS_INTERVAL * 2);
        self.seen = now;
        if done != self.done || active == 0 {
            self.done = done;
            self.idle = Duration::ZERO;
        } else {
            self.idle += step;
        }
        self.idle >= limit
    }
}

/// Ends the preparation with what it has. Every finished shader is already in
/// its own file; the game makes the others when it needs them. The scope
/// cannot be left while a worker sits in the driver, and an ordinary exit
/// would run the driver's own teardown, so the process ends at once. `total`
/// is not known while the scan runs; `failed`: the scan or a worker failed.
fn leave_stalled(done: usize, total: Option<usize>, failed: bool, idle: Duration, failures: u64) -> ! {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
    }
    let of = total.map_or(String::new(), |total| format!(" of {total}"));
    print_status(format!(
        "stalled      no shader finished for {} s, the graphics driver does not answer: \
         {done}{of} are kept, the game makes the rest while playing (LARP_PREPARE_STALL_S)",
        idle.as_secs()
    ));
    if failed {
        eprintln!("Shader preparation incomplete: the scan or a shader worker failed.");
    }
    let code = match check_cache_writes(failures) {
        Ok(()) => u32::from(failed),
        Err(error) => {
            eprintln!("{error}");
            1
        }
    };
    // SAFETY: the pseudo handle always names this process.
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
    std::process::abort()
}

struct ScanReporter<F> {
    last: Option<(usize, usize, usize)>,
    emit: F,
}

impl<F: FnMut(String)> ScanReporter<F> {
    fn new(emit: F) -> Self {
        Self { last: None, emit }
    }

    fn report(&mut self, files: usize, unique: usize, processed: usize) {
        let counts = (files, unique, processed);
        if self.last == Some(counts) {
            return;
        }
        self.last = Some(counts);
        (self.emit)(format!(
            "containers   scanning for shaders (files scanned: {files}, unique shaders: {unique}, processed: {processed})"
        ));
    }
}

// An inaccessible game file is skippable. Running out of memory means
// preparation is incomplete and must surface to the launcher.
fn check_read(path: &std::path::Path, result: std::io::Result<()>) -> Result<()> {
    if let Err(error) = result
        && error.kind() == std::io::ErrorKind::OutOfMemory
    {
        return Err(anyhow::Error::new(error)
            .context(format!("out of memory scanning shaders in {}", path.display())));
    }
    Ok(())
}

fn scan(
    paths: &[PathBuf],
    submit: impl FnMut(Vec<u8>, blake3::Hash, &mut dyn FnMut()) -> Result<()>,
    report: impl FnMut(usize, usize),
) -> Result<(usize, Duration)> {
    scan_with_interval(paths, SCAN_REPORT_INTERVAL, submit, report)
}

fn scan_with_interval(
    paths: &[PathBuf],
    report_interval: Duration,
    submit: impl FnMut(Vec<u8>, blake3::Hash, &mut dyn FnMut()) -> Result<()>,
    report: impl FnMut(usize, usize),
) -> Result<(usize, Duration)> {
    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    let files = super::input_files(paths)
        .map(walkdir::DirEntry::into_path)
        .filter(|path| !discovery::never_holds_shaders(path));
    scan_files(files, discovery::readers(logical), report_interval, submit, report)
}

/// The scan over `files` with `readers` reading distinct files at once.
/// Containers are submitted in the order one reader would find them, each
/// distinct one once: the readers hash, this thread dedups in order.
fn scan_files(
    files: impl Iterator<Item = PathBuf>,
    readers: usize,
    report_interval: Duration,
    mut submit: impl FnMut(Vec<u8>, blake3::Hash, &mut dyn FnMut()) -> Result<()>,
    mut report: impl FnMut(usize, usize),
) -> Result<(usize, Duration)> {
    let seen = RwLock::new(HashSet::new());
    let known = |hash: &blake3::Hash| seen.read().unwrap_or_else(|e| e.into_inner()).contains(hash);
    let mut last = Instant::now();
    let mut failure = None;
    let hashing = discovery::read_ordered(files, readers, &known, |index, path, found| {
        let files = index + 1;
        let mut tick = |unique| {
            if last.elapsed() >= report_interval {
                report(files, unique);
                last = Instant::now();
            }
        };
        match found {
            Found::Container(bytes, hash) => {
                let (fresh, unique) = {
                    let mut seen = seen.write().unwrap_or_else(|e| e.into_inner());
                    (seen.insert(hash), seen.len())
                };
                if fresh {
                    // A stopped worker queue must interrupt this file and
                    // propagate its original error.
                    let mut on_wait = || tick(unique);
                    if let Err(error) = submit(bytes, hash, &mut on_wait) {
                        failure = Some(error);
                        return false;
                    }
                }
                tick(unique);
            }
            // Keep skipping unreadable files; running out of memory stops.
            Found::End(read) => {
                if let Err(error) = check_read(path, read) {
                    failure = Some(error);
                    return false;
                }
                tick(seen.read().unwrap_or_else(|e| e.into_inner()).len());
            }
        }
        true
    })?;
    if let Some(error) = failure {
        return Err(error);
    }
    let unique = seen.into_inner().unwrap_or_else(|e| e.into_inner()).len();
    Ok((unique, hashing))
}

/// Resolve the same profile as run.rs without mounting the title, creating
/// storage or touching saves. Standalone archive scans use the configured title.
pub(crate) fn settings_path(cfg: &larp_core::Config, paths: &[PathBuf]) -> PathBuf {
    let dir = match paths {
        [path] if path.is_dir() => Some(path),
        _ => cfg.game_dir.as_ref(),
    };
    let manifest = dir
        .and_then(|dir| std::fs::read_to_string(dir.join("MicrosoftGame.config")).ok())
        .unwrap_or_default();
    let mut title = larp_hle::runtime::Title::from_manifest(&manifest);
    title.storage = cfg.data_dir.join(format!("{:08X}/storage", title.id));
    title.settings_file()
}

/// How many workers may run now. Fast translates on the CPU alone and
/// never calls the driver's compiler, whose memory the compile budget
/// guards: it keeps every thread.
fn worker_budget(
    pipelines: bool,
    threads: usize,
    compile_budget: impl FnOnce(usize) -> (usize, Option<MemoryLimit>),
) -> (usize, Option<MemoryLimit>) {
    if pipelines { compile_budget(threads) } else { (threads, None) }
}

fn preparation_device<H>(
    mode: PrepareMode,
    prepare_cache: impl FnOnce() -> Result<(), &'static str>,
    make_device: impl FnOnce() -> Result<H, String>,
) -> Result<Option<H>> {
    let pipelines = mode != PrepareMode::Fast;
    if !pipelines {
        // Only pipeline validation supports WARP. Never warm Fast's cache
        // with fallback settings after an unsuccessful hardware probe.
        prepare_cache().map_err(anyhow::Error::msg)?;
    }
    open_host(pipelines, make_device)
}

/// The files of a complete game folder that hold shaders: the executable, the
/// shader archive and the libraries beside them. The other archives, about
/// 44 GB up to the size limit, hold none: all 25,985 containers of 1.0.2.1 are
/// in these. Any other folder or file is read as asked.
/// Ported from Vodka Continued (`ClemEsBot1/vodka-continued` fc639879,
/// GPL-3.0-or-later).
fn shader_files(paths: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut inputs = Vec::new();
    for path in paths {
        let main = ["game_scarlett_master.exe", "shaders.rpf"].map(|name| path.join(name));
        let Some(files) = main.iter().all(|p| p.is_file()).then(|| std::fs::read_dir(&path).ok()).flatten() else {
            inputs.push(path);
            continue;
        };
        inputs.extend(main);
        let mut libraries: Vec<_> = files
            .flatten()
            .map(|file| file.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("dll")))
            .collect();
        libraries.sort();
        inputs.extend(libraries);
    }
    inputs
}

pub fn prepare_shaders(paths: Vec<PathBuf>, mode: PrepareMode, jobs: Option<usize>) -> Result<()> {
    let failures_before = larp_gpu::shader_cache::store_failures();
    let pipelines = mode != PrepareMode::Fast;
    let paths = crate::default_paths(paths)?;
    let cfg = larp_core::Config::load()?;
    let settings = settings_path(&cfg, &paths);
    // `LARP_PREPARE_ALL_FILES=1` reads every file of the game folder, as before.
    let all_files = std::env::var("LARP_PREPARE_ALL_FILES").is_ok_and(|v| v.trim() == "1");
    let paths = if all_files { paths } else { shader_files(paths) };
    // As for a run: Windows may otherwise slow a preparation in the background.
    larp_hle::runtime::disable_ecoqos();
    larp_hle::settings::prepare_screen_effects(&settings);
    larp_hle::settings::prepare_beer(&settings);
    // The pipeline folder gameplay keeps its blobs and the drawn pipelines'
    // history in (`d3d12x::use_shader_cache` names the same one beside the
    // shaders): Balanced reads that history (`drawn_shaders_to_prepare`), and
    // pipeline checks keep their blobs there. Made first, so a first
    // preparation finds it.
    larp_gpu::pipeline::use_pipeline_cache(cfg.cache_subdir("pipelines")?);
    let cache_dir = cfg.cache_subdir("shaders")?;
    d3d12x::use_shader_cache(cache_dir.clone());
    d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    let device = preparation_device(mode, d3d12x::prepare_host_for_cache, larp_gpu::shader_cache::pipeline_host)?
        .map(|h| (h, host::stub_ps()));
    let mesh_support = device
        .as_ref()
        .and_then(|(h, _)| larp_gpu::mesh_shader_support(&h.device));
    #[cfg(feature = "diagnostics")]
    if pipelines {
        tracing::debug!(?mesh_support, "shader preparation: selected device validation capability");
    }

    println!("cache_dir    {}", cache_dir.display());
    println!(
        "host         wave32={} view_heap_limit={} view_title_limit={}",
        larp_shader::emit::host_uses_wave32(),
        larp_shader::emit::view_heap_limit(),
        larp_shader::emit::view_title_limit()
    );
    println!("containers   scanning for shaders");
    let _ = std::io::stdout().flush();

    let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
    // This pool starts before discovery, so unlike a batch it cannot cap
    // an excessive --jobs value by the number of containers in advance.
    let threads = worker_threads(jobs, logical, pipelines, |n| n).min(logical.max(24));
    let slots = || worker_budget(pipelines, threads, larp_gpu::pipeline::compile_budget);
    let queue = Queue::default();
    let stats = Mutex::new(Stats::default());
    // A failed stub pair does not identify a failing gameplay pipeline.
    // Keep a small sample of actual check errors.
    #[cfg(feature = "diagnostics")]
    let rejection_samples = std::sync::atomic::AtomicUsize::new(0);
    let start = Instant::now();
    let drawn = if mode == PrepareMode::Balanced {
        larp_gpu::pipeline::drawn_shaders_to_prepare()
    } else {
        HashSet::new()
    };
    let history = start.elapsed();
    let mut blocked = Duration::ZERO;
    let ((total, hashing), discovery) = std::thread::scope(|scope| -> Result<_> {
        let _producer = Close(&queue);
        std::thread::Builder::new().name("larp-prepare-limits".into()).spawn_scoped(scope, || {
            let limit = prepare_stall_limit();
            let mut clock = StallClock::new(Instant::now());
            let mut recovery = working_set::Recovery::from_env();
            queue.report_status(PROGRESS_INTERVAL, print_status, |look| {
                let (done, total) = {
                    let mut stats = lock(&stats);
                    stats.report(print_status);
                    (stats.done, stats.total)
                };
                if let Some(limit) = limit
                    && clock.stalled(done, look.active, Instant::now(), limit)
                {
                    let failures = larp_gpu::shader_cache::store_failures().saturating_sub(failures_before);
                    // The total is set before the queue closes, unless the scan failed.
                    let failed = look.aborted || (look.closed && total.is_none());
                    leave_stalled(done, total, failed, clock.idle, failures);
                }
            }, || {
                // The last admission sample may be stale after a long driver call.
                if pipelines && recovery.try_trim(|| slots().1) {
                    print_status("memory       physical memory was short, the process's idle pages were given back".into());
                    queue.ready.notify_all();
                }
            });
        })?;
        super::spawn_workers(scope, threads, || {
            let _worker = Close(&queue);
            let mut stubs = VertexStubs::default();
            while let Some((bytes, hash)) = queue.take(&slots) {
                let working = Working(&queue, bytes.capacity());
                let before = Instant::now();
                let mut shader = d3d12x::warm_container(&bytes);
                let shader_time = before.elapsed();
                let mut pipeline_time = Duration::ZERO;
                let mut check = PipelineCheck::NotRequested;
                if let Some(device) = &device {
                    let before = Instant::now();
                    let hex = hash.to_hex();
                    let name = &hex[..16];
                    let used = !drawn.is_empty() && drawn.contains(name);
                    // An untranslated program can still have a replacement with
                    // its own interface. Only then do we learn its stage here.
                    if shader.as_ref().map_or(true, |s| mode.wants_pipeline(s.stage, used)) {
                        shader = larp_gpu::pipeline::shader_for_preparation(&bytes, name, shader);
                        if let Ok(s) = &shader {
                            check = mode.check_resolved(s.stage, used, mesh_support, || {
                                let result = check_pipeline(device, s, &mut stubs);
                                #[cfg(feature = "diagnostics")]
                                if let Err(error) = &result
                                    && rejection_samples.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4
                                {
                                    tracing::debug!(container = name, stage = ?s.stage, %error, "shader preparation: pipeline check failed");
                                }
                                result.is_ok()
                            });
                        }
                    }
                    pipeline_time = before.elapsed();
                }
                drop(bytes);
                drop(working);
                let mut s = lock(&stats);
                s.record(shader.as_ref().err().map(|why| (why.as_str(), hash)), check);
                s.shader_time += shader_time;
                s.pipeline_time += pipeline_time;
                s.report_completion(print_status);
            }
        })?;
        let mut reporter = ScanReporter::new(print_status);
        let counts = scan(
            &paths,
            |bytes, hash, on_wait| {
                let before = Instant::now();
                queue.push(bytes, hash, || byte_budget(slots().0), on_wait)?;
                blocked += before.elapsed();
                Ok(())
            },
            |files, unique| reporter.report(files, unique, lock(&stats).done),
        )?;
        let mut s = lock(&stats);
        s.total = Some(counts.0);
        s.report(print_status);
        Ok((counts, start.elapsed().saturating_sub(blocked + history)))
    })?;

    if total == 0 {
        println!("prepared     0/0 shaders (no shader containers found)");
        return Ok(());
    }
    let s = stats.into_inner().unwrap();
    if s.unsupported_mesh != 0 {
        eprintln!(
            "Shader preparation: {} mesh pipeline checks unsupported on this device.",
            s.unsupported_mesh,
        );
    }
    if s.failed_pipelines != 0 {
        eprintln!(
            "Shader preparation: {} pipeline checks failed. These pipelines may need to compile during play.",
            s.failed_pipelines,
        );
    }
    let (hits, misses) = d3d12x::shader_cache_stats();
    println!(
        "timing       wall_ms={} scan_ms={} dedup_ms={} enqueue_ms={} shader_worker_ms={} pipeline_worker_ms={} workers={threads} mode={mode:?} history_ms={}",
        start.elapsed().as_millis(),
        discovery.as_millis(),
        hashing.as_millis(),
        blocked.as_millis(),
        s.shader_time.as_millis(),
        s.pipeline_time.as_millis(),
        history.as_millis(),
    );
    println!(
        "prepared     {}/{total} shaders ({hits} cached, {misses} newly translated, {} pipelines, {} skipped)",
        s.done - s.skipped,
        s.pipelines,
        s.skipped,
    );
    for line in s.skipped_reasons.lines() {
        println!("{line}");
    }
    // A usable shader in this process is not a warm entry for the next
    // launch. Finish all work and preserve the summary before failing.
    let failures = larp_gpu::shader_cache::store_failures().saturating_sub(failures_before);
    check_cache_writes(failures)
}

fn check_cache_writes(failures: u64) -> Result<()> {
    if failures != 0 {
        eprintln!("Shader preparation: {failures} shader cache errors.");
        anyhow::bail!(
            "Shader preparation incomplete. Check free space and write access in the cache folder, then retry."
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
