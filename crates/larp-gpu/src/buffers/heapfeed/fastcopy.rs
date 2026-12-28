// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::Thread;
use std::time::{Duration, Instant};

const DEFAULT_HELPERS: usize = 2;
const MOST_HELPERS: usize = 8;
const DEFAULT_MIN_BYTES: usize = 256 << 10;
const DEFAULT_SPIN_US: usize = 20;
const MOST_SPIN_US: usize = 1000;
const PAGE: usize = 4096;

pub(super) type Copier = fn(usize, *mut u8, usize) -> bool;

fn flag(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|v| v.trim().to_owned())
}

fn parse_on(value: Option<&str>) -> bool {
    matches!(
        value.map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "on" | "yes")
    )
}

fn parse_count(value: Option<&str>, default: usize, most: usize) -> usize {
    value.and_then(|v| v.parse::<usize>().ok()).unwrap_or(default).min(most)
}

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_on(flag("LARP_HEAPFEED_FAST_COPY").as_deref()))
}

pub(super) fn min_bytes() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_MIN").as_deref(),
            DEFAULT_MIN_BYTES,
            usize::MAX,
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) src: usize,
    pub(super) dst: usize,
    pub(super) len: usize,
}

pub(super) fn overlapping(pieces: &[Piece]) -> bool {
    let mut spans: Vec<(usize, usize)> = pieces
        .iter()
        .filter(|p| p.len > 0)
        .map(|p| (p.dst, p.dst + p.len))
        .collect();
    spans.sort_unstable();
    spans.windows(2).any(|w| w[1].0 < w[0].1)
}

pub(super) fn sharing_a_page(pieces: &[Piece]) -> bool {
    let mut pages: Vec<(usize, usize)> = pieces
        .iter()
        .filter(|p| p.len > 0)
        .map(|p| (p.src / PAGE, (p.src + p.len - 1) / PAGE))
        .collect();
    pages.sort_unstable();
    pages.windows(2).any(|w| w[1].0 <= w[0].1)
}

fn store_fence() {
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
}

#[repr(align(64))]
struct Line<T>(T);

pub(super) struct Landed {
    pub(super) faulted: Vec<bool>,
    pub(super) helped: bool,
}

struct Job {
    pieces: Vec<Piece>,
    next: Line<AtomicUsize>,
    done: Line<AtomicUsize>,
    faulted: Vec<AtomicBool>,
    helped: AtomicBool,
    copy: Copier,
    lock: Mutex<()>,
    landed: Condvar,
}

impl Job {
    fn work(&self, helper: bool) -> bool {
        let mut copied = 0;
        loop {
            let i = self.next.0.fetch_add(1, Ordering::Relaxed);
            let Some(p) = self.pieces.get(i) else { break };
            if !(self.copy)(p.src, p.dst as *mut u8, p.len) {
                self.faulted[i].store(true, Ordering::Relaxed);
            }
            copied += 1;
        }
        if copied == 0 {
            return false;
        }
        if helper {
            self.helped.store(true, Ordering::Relaxed);
        }
        store_fence();
        self.done.0.fetch_add(copied, Ordering::Release) + copied >= self.pieces.len()
    }

    fn finished(&self) -> bool {
        self.done.0.load(Ordering::Acquire) >= self.pieces.len()
    }

    fn tell_landed(&self) {
        let _held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.landed.notify_all();
    }

    fn wait_landed(&self, spin: Duration) {
        let waiting = Instant::now();
        while !self.finished() {
            if waiting.elapsed() >= spin {
                let mut held = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                while !self.finished() {
                    held = self
                        .landed
                        .wait_timeout(held, Duration::from_millis(1))
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                return;
            }
            std::hint::spin_loop();
        }
    }
}

pub(super) struct Pool {
    helpers: usize,
    spin: Duration,
    threads: OnceLock<Vec<Thread>>,
    job: Mutex<Option<Arc<Job>>>,
    generation: AtomicUsize,
    busy: AtomicBool,
}

impl Pool {
    pub(super) fn new(helpers: usize, spin: Duration) -> Self {
        Pool {
            helpers,
            spin,
            threads: OnceLock::new(),
            job: Mutex::new(None),
            generation: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
        }
    }

    fn threads(&'static self) -> &'static [Thread] {
        self.threads.get_or_init(|| {
            let seen = self.generation.load(Ordering::Acquire);
            (0..self.helpers)
                .filter_map(|i| {
                    std::thread::Builder::new()
                        .name(format!("larp-heapfeed-copy-{i}"))
                        .spawn(move || self.serve(seen))
                        .ok()
                        .map(|h| h.thread().clone())
                })
                .collect()
        })
    }

    fn serve(&'static self, mut seen: usize) {
        loop {
            let idle = Instant::now();
            while self.generation.load(Ordering::Acquire) == seen {
                if idle.elapsed() < self.spin {
                    std::hint::spin_loop();
                } else {
                    std::thread::park();
                }
            }
            seen = self.generation.load(Ordering::Acquire);
            let job = self.job.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some(job) = job
                && job.work(true)
            {
                job.tell_landed();
            }
        }
    }

    pub(super) fn has_helpers(&self) -> bool {
        self.helpers > 0
    }

    pub(super) fn run(&'static self, pieces: &[Piece], copy: Copier) -> Option<Landed> {
        let threads = self.threads();
        if threads.is_empty() || self.busy.swap(true, Ordering::Acquire) {
            return None;
        }
        let job = Arc::new(Job {
            pieces: pieces.to_vec(),
            next: Line(AtomicUsize::new(0)),
            done: Line(AtomicUsize::new(0)),
            faulted: pieces.iter().map(|_| AtomicBool::new(false)).collect(),
            helped: AtomicBool::new(false),
            copy,
            lock: Mutex::new(()),
            landed: Condvar::new(),
        });
        *self.job.lock().unwrap_or_else(|e| e.into_inner()) = Some(job.clone());
        self.generation.fetch_add(1, Ordering::Release);
        for t in threads {
            t.unpark();
        }
        job.work(false);
        job.wait_landed(self.spin);
        *self.job.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.busy.store(false, Ordering::Release);
        Some(Landed {
            faulted: job.faulted.iter().map(|f| f.load(Ordering::Relaxed)).collect(),
            helped: job.helped.load(Ordering::Relaxed),
        })
    }
}

#[cfg(feature = "diagnostics")]
static BATCHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
pub(super) fn tally(shared: bool, bytes: usize) {
    let at = if shared { 0 } else { 2 };
    BATCHES[at].fetch_add(1, Ordering::Relaxed);
    BATCHES[at + 1].fetch_add(bytes as u64, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn line(frames: f64) {
    let b: [u64; 4] = std::array::from_fn(|i| BATCHES[i].swap(0, Ordering::Relaxed));
    if b[0] + b[2] == 0 {
        return;
    }
    tracing::debug!(
        "the fed graphics heap's enqueue batches per frame (LARP_HEAPFEED_FAST_COPY): shared {:.1} ({:.2} MB), on this thread alone {:.1} ({:.2} MB)",
        b[0] as f64 / frames,
        b[1] as f64 / 1e6 / frames,
        b[2] as f64 / frames,
        b[3] as f64 / 1e6 / frames,
    );
}

pub(super) fn shared() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let helpers = parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_THREADS").as_deref(),
            DEFAULT_HELPERS,
            MOST_HELPERS,
        );
        let spin = parse_count(
            flag("LARP_HEAPFEED_FAST_COPY_SPIN_US").as_deref(),
            DEFAULT_SPIN_US,
            MOST_SPIN_US,
        );
        Pool::new(helpers, Duration::from_micros(spin as u64))
    })
}

/// Split one private destination only. Splitting across announcements could
/// reorder overlapping writes or let a helper run past a writer's epoch.
fn split(src: usize, dst: usize, len: usize) -> Option<Vec<Piece>> {
    let end = src.checked_add(len)?;
    dst.checked_add(len)?;
    let mut pieces = Vec::new();
    let mut at = src;
    let step = (len / 4).clamp(PAGE, 512 << 10);
    while at < end {
        let next = at.saturating_add(step).min(end);
        let to = if next == end { end } else { next & !(PAGE - 1) };
        pieces.push(Piece {
            src: at,
            dst: dst + (at - src),
            len: to - at,
        });
        at = to;
    }
    debug_assert!(!overlapping(&pieces) && !sharing_a_page(&pieces));
    (pieces.len() > 1).then_some(pieces)
}

pub(super) fn copy(src: usize, dst: *mut u8, len: usize) -> Option<Landed> {
    let pieces = split(src, dst as usize, len)?;
    shared().run(&pieces, |s, d, n| crate::safecopy::copy_known(s as *const u8, d, n))
}

#[cfg(test)]
mod tests;
