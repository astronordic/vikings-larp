//! W11 constant observations (`LARP_UBER_DUMP=<path>`): what a profile for
//! `LARP_UBER_CONSTS_SPEC` ([`crate::uber_spec`]) is made of.
//!
//! Like the promoted CBV path, observe CPU-authored title bytes even when
//! the host copy is in card memory. These recording-time samples nominate
//! constants only. They cannot authorize a twin at execution time.
//!
//! For each compute and pixel program bound, each root constant it reads and
//! each dword it loads from a fixed place of a table constant view is a
//! location; each command counts the value found there (the eight most
//! common kept, the rest as overflow). The file is rewritten whole, one
//! `larp-w11-v1` JSON line per location, by a background thread every
//! [`FLUSH_EVERY`] (started by the first observation) and by [`flush`].
//!
//! The draw path observes each bound command (`crate::draw::State::bind`):
//! a program's watched words are found once a thread ([`stage_words`]),
//! each constant view once a command, and a command's counts are added
//! under one lock.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::pipeline::host::Stage;
use crate::uber_guard::{BoundCbv, ConstKind, Hazards};

pub(crate) const DUMP_ENV: &str = "LARP_UBER_DUMP";
pub(crate) const SCHEMA: &str = "larp-w11-v1";
/// Distinct values kept per location, as the profile expects.
pub(crate) const VALUES: usize = 8;
/// Dwords watched of one constant view, and locations of one program: the
/// heaviest programs read many hundred; a profile needs the first.
pub(crate) const VIEW_DWORDS: u32 = 64;
pub(crate) const STAGE_WORDS: usize = 256;
/// Locations kept in all: past this a new location is not watched.
pub(crate) const LOCATIONS: usize = 1 << 18;
/// Short enough that a one-minute run is written several times over.
const FLUSH_EVERY: Duration = Duration::from_secs(10);

/// The program stages a profile admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ProgramStage {
    Cs,
    Ps,
}

impl ProgramStage {
    fn of(stage: &str) -> Option<Self> {
        match stage {
            "compute" => Some(Self::Cs),
            "pixel" => Some(Self::Ps),
            _ => None,
        }
    }

    fn text(self) -> &'static str {
        match self {
            Self::Cs => "cs",
            Self::Ps => "ps",
        }
    }
}

/// One watched word: a root constant (`table_slot`: the title's root
/// parameter, `byte_off`: its dword) or a dword of a table's constant view
/// (`entry_idx`: the view's entry in table `table_slot`, `byte_off`: bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Word {
    pub(crate) kind: ConstKind,
    pub(crate) table_slot: u8,
    pub(crate) ud_index: u8,
    pub(crate) entry_idx: u16,
    pub(crate) byte_off: u32,
}

/// What one command found at a word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Seen {
    Value(u32),
    /// The GPU writes it, or may.
    GpuWritten,
    /// Not bound, outside its view, or not CPU-visible.
    Unmapped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Location {
    hash: u64,
    stage: ProgramStage,
    word: Word,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Counts {
    draws: u64,
    gpu_written: u64,
    unmapped: u64,
    /// At most [`VALUES`], each value once.
    values: Vec<(u32, u64)>,
    overflow: u64,
}

impl Counts {
    fn add(&mut self, seen: Seen) {
        self.draws += 1;
        match seen {
            Seen::GpuWritten => self.gpu_written += 1,
            Seen::Unmapped => self.unmapped += 1,
            Seen::Value(v) => {
                if let Some(slot) = self.values.iter_mut().find(|(value, _)| *value == v) {
                    slot.1 += 1;
                } else if self.values.len() < VALUES {
                    self.values.push((v, 1));
                } else {
                    self.overflow += 1;
                }
            }
        }
    }
}

#[derive(Default)]
struct Observed {
    at: BTreeMap<Location, Counts>,
    /// Locations refused for lack of room.
    dropped: u64,
}

impl Observed {
    fn add(&mut self, location: Location, seen: Seen) {
        let room = self.at.len() < LOCATIONS;
        match self.at.get_mut(&location) {
            Some(counts) => counts.add(seen),
            None if room => self.at.entry(location).or_default().add(seen),
            None => self.dropped += 1,
        }
    }

    /// One JSON line per location, in location order.
    fn render(&self) -> String {
        let mut out = String::new();
        for (l, c) in &self.at {
            let values: Vec<String> = c.values.iter().map(|(v, n)| format!("[{v},{n}]")).collect();
            out += &format!(
                "{{\"schema\":\"{SCHEMA}\",\"hash\":\"{:016x}\",\"stage\":\"{}\",\"source_kind\":\"{}\",\"slot\":{},\
                 \"ud_index\":{},\"entry_idx\":{},\"cbv_byte_off\":{},\"total_draws\":{},\"gpu_written_skipped\":{},\
                 \"unmapped_or_oob\":{},\"unique_values_capped_8\":[{}],\"overflow_draws\":{}}}\n",
                l.hash,
                l.stage.text(),
                match l.word.kind {
                    ConstKind::Ud => "ud",
                    ConstKind::Cbv => "cbv",
                },
                l.word.table_slot,
                l.word.ud_index,
                l.word.entry_idx,
                l.word.byte_off,
                c.draws,
                c.gpu_written,
                c.unmapped,
                values.join(","),
                c.overflow,
            );
        }
        out
    }
}

static OBSERVED: Mutex<Option<Observed>> = Mutex::new(None);
static COMMANDS: AtomicU64 = AtomicU64::new(0);
static MISSING_VIEWS: AtomicU64 = AtomicU64::new(0);
static INVALID_VIEWS: AtomicU64 = AtomicU64::new(0);
static FAILED_READS: AtomicU64 = AtomicU64::new(0);

/// The file named by [`DUMP_ENV`], if any.
pub(crate) fn path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = std::env::var_os(DUMP_ENV).filter(|p| !p.is_empty()).map(PathBuf::from);
        if let Some(path) = &path {
            tracing::info!(path = %path.display(), "W11 constant observations: dumped ({DUMP_ENV})");
        }
        path
    })
    .as_deref()
}

pub(crate) fn enabled() -> bool {
    path().is_some()
}

/// The words of a program the dump watches: the root constants it reads
/// and the dwords it loads from fixed places of its tables' constant views,
/// at most [`STAGE_WORDS`]. Empty for any stage a profile cannot use.
pub(crate) fn words(stage: &Stage) -> Vec<Word> {
    if ProgramStage::of(stage.shader.stage).is_none() || stage.quad || stage.lean || stage.fallback {
        return Vec::new();
    }
    let t = stage.translated();
    if t.replaced {
        return Vec::new();
    }
    words_of(&t.host)
}

fn words_of(host: &larp_shader::emit::HostShader) -> Vec<Word> {
    let mut words = Vec::new();
    for u in host.user_data.iter().filter(|u| u.root == larp_shader::RootType::Constants) {
        let Ok(ud_index) = u8::try_from(u.index) else { continue };
        words.push(Word { kind: ConstKind::Ud, table_slot: u.slot, ud_index, entry_idx: 0, byte_off: u.dword });
    }
    for &(slot, dword, end, _) in &host.constant_reads {
        // Match folded_constants: an interior descriptor offset must
        // never nominate the preceding aligned entry.
        if !dword.is_multiple_of(8) {
            continue;
        }
        // The table's user-data dword: what the profile's `ud_index` names.
        let ud_index = host
            .user_data
            .iter()
            .find(|u| u.slot == slot && u.root == larp_shader::RootType::Table)
            .and_then(|u| u8::try_from(u.index).ok())
            .unwrap_or(0);
        let Ok(entry_idx) = u16::try_from(dword / 8) else { continue };
        for n in 0..end.div_ceil(4).min(VIEW_DWORDS) {
            words.push(Word { kind: ConstKind::Cbv, table_slot: slot, ud_index, entry_idx, byte_off: n * 4 });
        }
    }
    words.sort_unstable();
    words.dedup();
    words.truncate(STAGE_WORDS);
    words
}

/// Counts what one command of `stage` (guest hash `hash`) found at each of
/// `seen`'s words, under one lock.
pub(crate) fn observe_all(hash: &str, stage: &'static str, seen: &[(Word, Seen)]) {
    let (Some(stage), Ok(hash)) = (ProgramStage::of(stage), u64::from_str_radix(hash, 16)) else {
        return;
    };
    if seen.is_empty() {
        return;
    }
    start_flusher();
    let mut observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
    let observed = observed.get_or_insert_with(Observed::default);
    for &(word, seen) in seen {
        observed.add(Location { hash, stage, word }, seen);
    }
}

/// [`words`] of `stage`, found once a thread per program and variant.
fn stage_words(stage: &Stage) -> Arc<[Word]> {
    type Key = (u64, &'static str, u8);
    thread_local! {
        static WORDS: RefCell<HashMap<Key, Arc<[Word]>>> = RefCell::new(HashMap::new());
    }
    let Ok(hash) = u64::from_str_radix(&stage.shader.hash, 16) else {
        return Arc::from(words(stage));
    };
    let key = (hash, stage.shader.stage, u8::from(stage.quad) | u8::from(stage.lean) << 1 | u8::from(stage.fallback) << 2);
    if let Some(words) = WORDS.with_borrow(|w| w.get(&key).cloned()) {
        return words;
    }
    let found: Arc<[Word]> = Arc::from(words(stage));
    WORDS.with_borrow_mut(|w| {
        if w.len() >= 1 << 14 {
            w.clear();
        }
        w.insert(key, Arc::clone(&found));
    });
    found
}

/// What one command found at each of `words`: root constants from
/// `constants`, view dwords read through `cbv` (each table entry resolved
/// once: the words come sorted by slot and entry).
fn resolve_words<'a, V>(
    words: &[Word],
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut cbv: impl FnMut(u8, u16, u32) -> Option<V>,
    mut read: impl FnMut(&V, u32) -> Seen,
) -> Vec<(Word, Seen)> {
    let mut seen = Vec::with_capacity(words.len());
    let key = |w: &Word| (w.kind, w.table_slot, w.entry_idx);
    for group in words.chunk_by(|a, b| key(a) == key(b)) {
        let (kind, slot, entry) = key(&group[0]);
        match kind {
            ConstKind::Ud => {
                let roots = constants(slot).unwrap_or_default();
                for &w in group {
                    seen.push((w, roots.get(w.byte_off as usize).copied().map_or(Seen::Unmapped, Seen::Value)));
                }
            }
            ConstKind::Cbv => {
                // words_of emits a sorted prefix. Don't snapshot the rest
                // of the descriptor when the shader asks for just one word.
                let end = group.last().unwrap().byte_off.saturating_add(4);
                let view = cbv(slot, entry, end);
                for &w in group {
                    seen.push((w, view.as_ref().map_or(Seen::Unmapped, |v| read(v, w.byte_off))));
                }
            }
        }
    }
    seen
}

/// The binding callback has decoded the descriptor (including its full VA).
/// The GPU address identifies the backing allocation, never a CPU pointer.
/// In particular, offset_in includes a slab offset while span is title-relative.
fn capture_view(view: BoundCbv, end: u32, hazards: &Hazards<'_>) -> Snapshot {
    let BoundCbv { shadow, title_address: base, byte_len, bound_gpu_va } = view;
    if base.checked_add(byte_len).is_none()
        || shadow.offset_in(base).is_none()
        || bound_gpu_va == 0
        || bound_gpu_va.checked_add(byte_len).is_none()
        || shadow.gpu(base) != bound_gpu_va
    {
        INVALID_VIEWS.fetch_add(1, Relaxed);
        return Snapshot::default();
    }

    // A descriptor can include alignment padding. Never sample padding
    // or reject valid leading words because the very last byte is absent.
    let byte_len = byte_len.min(shadow.left(base)).min(u64::from(end));
    // Uploaded objects can leave the CPU-only class after a GPU write.
    // Like promoted_constant_shadow, allow fed memory only outside the
    // GPU-written frame heaps. Before their first publication this fails closed.
    let gpu_only = shadow.owned() || shadow.pieces_buffer() || shadow.readback().is_some();
    Snapshot::capture(base, byte_len, hazards, |at, len| {
        gpu_only
            || (shadow.fed() && crate::heapfeed::touches_cards_own(at as u64, len as u64))
            || (shadow.uploaded() && !crate::bufobj::in_one(at, len))
    })
}

struct Snapshot([Seen; VIEW_DWORDS as usize]);

impl Default for Snapshot {
    fn default() -> Self {
        Self([Seen::Unmapped; VIEW_DWORDS as usize])
    }
}

impl Snapshot {
    fn word(&self, byte_off: u32) -> Seen {
        if !byte_off.is_multiple_of(4) {
            return Seen::Unmapped;
        }
        self.0.get((byte_off / 4) as usize).copied().unwrap_or(Seen::Unmapped)
    }

    /// Snapshot the title bytes that feed the upload, before submission.
    /// The shadow may still hold the previous frame or be write-combined.
    /// This is profiling evidence only. A twin still needs its own guard.
    fn capture(base: u64, len: u64, hazards: &Hazards<'_>, gpu_only: impl Fn(usize, usize) -> bool) -> Self {
        let mut snapshot = Self::default();
        if crate::shadow::in_null_page(base) || !base.is_multiple_of(4) || base.checked_add(len).is_none() {
            return snapshot;
        }
        let count = (len / 4).min(u64::from(VIEW_DWORDS)) as usize;
        let out = &mut snapshot.0[..count];
        if count == 0 {
            return snapshot;
        }
        if hazards.repeated || hazards.unknown_writes {
            out.fill(Seen::GpuWritten);
            return snapshot;
        }
        // Check the actual flight ranges, not writes_pending() on a whole
        // ring. Batch the usual clean prefix into one checked title read.
        let busy = |at: usize, n: usize| {
            let end = at + n;
            gpu_only(at, n)
                || crate::regions::touches_owned(at, n)
                || crate::host::flights_write(at, end)
                || hazards.gpu_writes.iter().chain(hazards.copies).any(|&(dst, size)| {
                    size != 0 && dst.checked_add(size).is_none_or(|to| dst < end as u64 && (at as u64) < to)
                })
        };
        let mut bytes = [0; VIEW_DWORDS as usize * 4];
        let bytes = &mut bytes[..count * 4];
        if !busy(base as usize, bytes.len()) && crate::host::read_into(base as *const u8, bytes) {
            for (slot, word) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *slot = Seen::Value(u32::from_le_bytes(*word));
            }
        } else {
            // A partial overlap or missing page does not invalidate neighbors.
            for (i, slot) in out.iter_mut().enumerate() {
                let at = base as usize + 4 * i;
                let mut word = [0; 4];
                if busy(at, 4) {
                    *slot = Seen::GpuWritten;
                } else if crate::host::read_into(at as *const u8, &mut word) {
                    *slot = Seen::Value(u32::from_le_bytes(word));
                } else {
                    FAILED_READS.fetch_add(1, Relaxed);
                }
            }
        }
        snapshot
    }
}

/// Observes one command of `stage`: each of its [`words`], root constants
/// from `constants` (the title's root parameter → its dwords), view words
/// through `cbv` (table root parameter, entry → the bound view).
pub(crate) fn observe_stage<'a>(
    stage: &Stage,
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
    hazards: &Hazards<'_>,
) {
    if !enabled() || ProgramStage::of(stage.shader.stage).is_none() {
        return;
    }
    let words = stage_words(stage);
    if words.is_empty() {
        return;
    }
    COMMANDS.fetch_add(1, Relaxed);
    let seen = resolve_words(
        &words,
        &mut constants,
        |slot, entry, end| {
            let view = cbv(slot, entry);
            if view.is_none() {
                MISSING_VIEWS.fetch_add(1, Relaxed);
            }
            view.map(|v| capture_view(v, end, hazards))
        },
        Snapshot::word,
    );
    observe_all(&stage.shader.hash, stage.shader.stage, &seen);
}

fn start_flusher() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Relaxed) || path().is_none() {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-uber-dump".into()).spawn(|| {
        loop {
            std::thread::sleep(FLUSH_EVERY);
            if let Some(Err(e)) = flush() {
                tracing::warn!(error = %e, "W11 constant observations: not written");
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "W11 constant observations: no writer thread, written only when asked");
    }
}

/// Writes every observation so far to [`path`], whole (a temporary file
/// renamed over it). `None` without a dump file; else the lines written.
pub(crate) fn flush() -> Option<std::io::Result<usize>> {
    let path = path()?;
    let (text, lines, dropped) = {
        let observed = OBSERVED.lock().unwrap_or_else(|e| e.into_inner());
        let observed = observed.as_ref()?;
        (observed.render(), observed.at.len(), observed.dropped)
    };
    Some(write_whole(path, text.as_bytes()).map(|()| {
        tracing::info!(
            lines,
            dropped,
            commands = COMMANDS.load(Relaxed),
            missing_cbv_views = MISSING_VIEWS.load(Relaxed),
            invalid_cbv_views = INVALID_VIEWS.load(Relaxed),
            failed_cbv_word_reads = FAILED_READS.load(Relaxed),
            path = %path.display(),
            "W11 constant observations: written"
        );
        lines
    }))
}

fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(".partial");
    let temporary = PathBuf::from(temporary);
    {
        let mut file = std::fs::File::create(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    std::fs::rename(&temporary, path)
}

#[cfg(test)]
mod tests;

// The runtime W11 loader accepts files and caches the first lookup for the
// process. Export separately, before starting the title. With an absolute,
// new LARP_UBER_CONSTS_SPEC path, run:
// cargo test -p larp-gpu --lib diagnostics::uber_dump::openworld::export_profile -- --ignored
#[cfg(test)]
mod openworld;
