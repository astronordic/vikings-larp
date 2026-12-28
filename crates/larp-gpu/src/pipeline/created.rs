//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_drawn`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). The first save indexes the
//! files a record at a time, keeping only their keys. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::rc::Rc;
use std::sync::{Arc, Mutex, Weak};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::PCSTR;

use super::Shader;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// The keys of the pipelines actually drawn in earlier runs, a line each, so
/// the next launch preloads them into RAM during startup (`make::listed`).
const DRAWN_FILE: &str = "drawn-pipelines.txt";
/// The run each drawn pipeline was last drawn in, a line each
/// (`<key> <run>`, [`RunLine`]), appended once per key and run by [`save`].
/// [`DRAWN_FILE`] only ever grows: every pipeline any run drew (cutscenes,
/// interiors, the wardrobe of a month ago) was preloaded at every start and
/// its host pipeline held for the whole run, the driver's code of each in
/// the card's memory in no pool. On a card of at most [`DRAWN_TRIM_CARD`]
/// [`drawn`] keeps those drawn in the last [`DRAWN_KEEP_RUNS`] runs; the rest
/// are made and let go at the start as any listed pipeline, and made again
/// from their blob on disk at their first draw.
const DRAWN_RUNS_FILE: &str = "drawn-runs.txt";
/// Runs a drawn pipeline stays in a tight card's startup preload after the
/// last run that drew it (`LARP_DRAWN_KEEP_RUNS`: a count, or `0` for all).
const DRAWN_KEEP_RUNS: u32 = 8;
/// Cards whose budget is at most this trim the drawn preload ([`drawn`]).
const DRAWN_TRIM_CARD: u64 = 12 << 30;
/// Entries of [`DRAWN_RUNS_FILE`] older than this many runs are left out
/// when it is rewritten ([`runs_and_this_run`]): they are trimmed either way.
const DRAWN_RUNS_FORGET: u32 = 64;

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: smallvec::SmallVec<[u8; 32]>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: smallvec::SmallVec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// The stream's subobjects as taken down: all the graphics state was
    /// read from. `None` for a description that is no stream.
    pub(super) fn state(&self) -> Option<&[u8]> {
        self.state.as_deref()
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let start = state.len();
        state.extend_from_slice(&kind.to_le_bytes());
        // Write directly into the stream and fill in the variable payload
        // length afterwards. Offsets stay valid across reallocations.
        state.extend_from_slice(&0u32.to_le_bytes());
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    state.truncate(start);
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                state.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    state.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    state.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        state.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            state.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        let len = (state.len() - start - 8) as u32;
        state[start + 4..start + 8].copy_from_slice(&len.to_le_bytes());
    }

    fn body(&self) -> Vec<u8> {
        let state = self.state.as_deref().unwrap_or_default();
        let mut body = Vec::with_capacity(2 + self.shaders.len() + state.len());
        body.push(self.count);
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(state);
        body
    }
}

/// A pipeline key (`make::key_of`, `make::quad_key`: 32 lowercase hex digits)
/// as its 16 bytes. The sets below hold one per creation the title makes
/// (~94k) for the whole run, twice over (this run's and the files'): as a
/// `String` each was 24 bytes inline plus a 32-byte heap block and its
/// allocator overhead, as bytes it is 16 inline.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key([u8; 16]);

/// A shader container's hash as logged (`Shader::hash`: the first 16 hex
/// digits of its BLAKE3) as its 8 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ShaderKey([u8; 8]);

/// `N` bytes from their `2 * N` lowercase hex digits; anything else (never a
/// key `make` gives) by the BLAKE3 of its text, so equal text still meets.
fn packed<const N: usize>(text: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let hex = text.as_bytes();
    let nibble = |b: u8| match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    };
    if hex.len() == 2 * N
        && out.iter_mut().zip(hex.chunks_exact(2)).all(|(o, pair)| match (nibble(pair[0]), nibble(pair[1])) {
            (Some(hi), Some(lo)) => {
                *o = hi << 4 | lo;
                true
            }
            _ => false,
        })
    {
        return out;
    }
    out.copy_from_slice(&blake3::hash(hex).as_bytes()[..N]);
    out
}

impl Key {
    fn of(key: &str) -> Key {
        Key(packed(key))
    }
}

impl ShaderKey {
    fn of(hash: &str) -> ShaderKey {
        ShaderKey(packed(hash))
    }
    /// A container's, as `Shader::hash` names it.
    fn of_container(container: &[u8]) -> ShaderKey {
        let mut out = [0u8; 8];
        out.copy_from_slice(&blake3::hash(container).as_bytes()[..8]);
        ShaderKey(out)
    }
}

/// The 32 hex digits the key files hold, a line each.
impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash).
#[derive(Default)]
struct Noted {
    keys: crate::host::FastSet<Key>,
    fresh: Vec<(Key, Vec<u8>)>,
    shaders: crate::host::FastSet<ShaderKey>,
    // The shared shader already owns its immutable container until the end of the run.
    fresh_shaders: Vec<Arc<Shader>>,
}

// Only the checkpoint side deduplicates history. Each Pending sends at
// most once (the winning first request), even across recording workers.
type DrawHint = (Key, Option<Key>);

struct History {
    tx: std::sync::mpsc::Sender<DrawHint>,
    inbox: Mutex<Inbox>,
}

struct Inbox {
    rx: std::sync::mpsc::Receiver<DrawHint>,
    hints: Hints,
}

impl History {
    fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        Self { tx, inbox: Mutex::new(Inbox { rx, hints: Hints::default() }) }
    }

    fn collect(&self) -> std::sync::MutexGuard<'_, Inbox> {
        let mut guard = self.inbox.lock().unwrap_or_else(|e| e.into_inner());
        let Inbox { rx, hints } = &mut *guard;
        for (key, base) in rx.try_iter() {
            hints.record(key, base);
        }
        guard
    }
}

#[derive(Default)]
struct Hints {
    quads: crate::host::FastSet<Key>,
    fresh_quads: Vec<Key>,
    drawn: crate::host::FastSet<Key>,
    fresh_drawn: Vec<Key>,
}

static NOTED: std::sync::LazyLock<Mutex<Noted>> = std::sync::LazyLock::new(Mutex::default);
static HISTORY: std::sync::LazyLock<History> = std::sync::LazyLock::new(History::new);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let key = Key::of(key);
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    if noted.keys.insert(key) {
        noted.fresh.push((key, record.body()));
        for s in shaders {
            if noted.shaders.insert(ShaderKey::of(&s.hash)) {
                noted.fresh_shaders.push(Arc::clone(s));
            }
        }
    }
}

impl Hints {
    fn record(&mut self, key: Key, quad_base: Option<Key>) {
        if self.drawn.insert(key) {
            self.fresh_drawn.push(key);
        }
        if let Some(base) = quad_base && self.quads.insert(base) {
            self.fresh_quads.push(base);
        }
    }
}

/// Publish both preload hints for a variant in one message. The drawn
/// file uses the variant key, the quad file its base pipeline's key.
pub(super) fn note_drawn(key: &str, quad_base: Option<&str>) {
    if super::blobs::dir().is_none() {
        return;
    }
    let key = Key::of(key);
    let base = quad_base.map(Key::of);
    // The static receiver lives for the process. No checkpoint lock on a bind.
    let _ = HISTORY.tx.send((key, base));
}

#[test]
fn draws_during_checkpoint_are_collected_once_at_the_next_snapshot() {
    let history = History::new();
    let (base, variant) = (Key([1; 16]), Key([2; 16]));
    history.tx.send((base, None)).unwrap();
    let mut snapshot = history.collect();
    assert_eq!(std::mem::take(&mut snapshot.hints.fresh_drawn), [base]);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| history.tx.send((variant, Some(base))).unwrap());
        }
    });
    assert!(snapshot.hints.fresh_quads.is_empty());
    drop(snapshot);
    let next = history.collect();
    assert_eq!(next.hints.fresh_drawn, [variant]);
    assert_eq!(next.hints.fresh_quads, [base]);
}

#[test]
fn quad_hint_is_independent_of_prior_draw_history() {
    let mut hints = Hints::default();
    let (base, variant) = (Key([1; 16]), Key([2; 16]));
    hints.record(base, None);
    hints.record(variant, None);
    hints.record(variant, Some(base));
    hints.record(variant, Some(base));
    assert_eq!(hints.fresh_drawn, [base, variant]);
    assert_eq!(hints.fresh_quads, [base]);
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    {
        let n = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        if !n.fresh.is_empty() || !n.fresh_shaders.is_empty() {
            return true;
        }
    }
    let h = &HISTORY.collect().hints;
    !h.fresh_quads.is_empty() || !h.fresh_drawn.is_empty()
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, and the pipelines with a quad mask variant.
struct Disk {
    keys: HashSet<Key>,
    whole: u64,
    shaders: HashSet<ShaderKey>,
    shaders_whole: u64,
    quads: HashSet<Key>,
    drawn: HashSet<Key>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

const IO_BUFFER: usize = 1024 * 1024;

/// A missing file has no entries. Propagate other errors so a subsequent
/// save retries the scan before truncating either file.
fn index_file<K: Eq + std::hash::Hash>(
    path: &Path,
    tag: &[u8; 8],
    key: fn(&[u8]) -> Option<K>,
) -> io::Result<(HashSet<K>, u64)> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((HashSet::new(), 0)),
        Err(e) => return Err(e),
    };
    index_records(BufReader::with_capacity(IO_BUFFER, file), tag, key)
}

/// The save index leaves the record buffer in place for the next read.
fn index_records<K: Eq + std::hash::Hash>(
    input: impl Read,
    tag: &[u8; 8],
    key: fn(&[u8]) -> Option<K>,
) -> io::Result<(HashSet<K>, u64)> {
    let mut keys = HashSet::new();
    let whole = read_records(input, tag, |body| {
        let Some(key) = key(body) else { return false };
        keys.insert(key);
        true
    })?;
    Ok((keys, whole))
}

/// Only a short read ending in Ok(0) is a torn tail. Propagate actual
/// errors (even UnexpectedEof) so a failed save scan cannot truncate the file.
fn read_field(input: &mut impl Read, mut field: &mut [u8]) -> io::Result<bool> {
    while !field.is_empty() {
        match input.read(field) {
            Ok(0) => return Ok(false),
            Ok(n) => field = &mut field[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

/// Stop before the first incomplete or rejected record. Both indexes need
/// only one copy of consecutive empty records, but every length counts.
fn read_records(
    mut input: impl Read,
    tag: &[u8; 8],
    mut accept: impl FnMut(&mut Vec<u8>) -> bool,
) -> io::Result<u64> {
    let mut header = [0; 8];
    if !read_field(&mut input, &mut header)? || &header != tag {
        return Ok(0);
    }
    let mut whole = tag.len() as u64;
    let mut body = Vec::new();
    let mut previous_empty = false;
    let mut len = [0; 4];
    while read_field(&mut input, &mut len)? {
        let len = u32::from_le_bytes(len) as usize;
        if len == 0 && previous_empty {
            whole += 4;
            continue;
        }
        previous_empty = len == 0;
        body.clear();
        // A torn length can claim up to 4 GiB. Grow large records only as
        // bytes arrive, reserving a complete buffer only for small records.
        if body.capacity() == 0 && len <= IO_BUFFER {
            body.try_reserve_exact(len).map_err(io::Error::other)?;
        }
        if input.by_ref().take(len as u64).read_to_end(&mut body)? != len || !accept(&mut body) {
            break;
        }
        whole += 4 + len as u64;
    }
    Ok(whole)
}

fn load_disk(dir: &Path) -> io::Result<Disk> {
    let (keys, whole) = index_file(&dir.join(FILE), TAG, |body| indexed_key(body).map(|key| Key::of(&key)))?;
    let (shaders, shaders_whole) =
        index_file(&dir.join(SHADERS_FILE), SHADERS_TAG, |body| Some(ShaderKey::of_container(body)))?;
    Ok(Disk {
        keys,
        whole,
        shaders,
        shaders_whole,
        quads: read_packed_keys(&dir.join(QUADS_FILE)),
        drawn: read_packed_keys(&dir.join(DRAWN_FILE)),
    })
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append<'a>(path: &Path, whole: u64, tag: &[u8; 8], bodies: impl Iterator<Item = &'a [u8]>) -> std::io::Result<u64> {
    let mut file = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.set_len(whole)?;
    file.seek(SeekFrom::End(0))?;
    let mut out = BufWriter::with_capacity(IO_BUFFER, file);
    if whole == 0 {
        out.write_all(tag)?;
    }
    for body in bodies {
        let len = u32::try_from(body.len()).map_err(|_| std::io::ErrorKind::InvalidInput)?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
    }
    out.flush()?;
    out.get_ref().sync_data()?;
    out.stream_position()
}

/// Keep the text lists streaming too. Repeated lines after a failed
/// append are harmless because the reader collects them into a set.
fn append_keys(path: &Path, keys: &[impl std::fmt::Display]) -> io::Result<()> {
    let mut file = std::fs::OpenOptions::new().create(true).read(true).append(true).open(path)?;
    // A kill can cut the last line short. End it so the next key stands
    // alone, preserving even a complete key missing only its newline.
    let torn = file.seek(SeekFrom::End(0))? > 0 && {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        last != [b'\n']
    };
    let mut out = BufWriter::new(file);
    if torn {
        out.write_all(b"\n")?;
    }
    for key in keys {
        writeln!(out, "{key}")?;
    }
    out.flush()
}

fn read_keys(path: &Path) -> HashSet<String> {
    let Ok(file) = std::fs::File::open(path) else { return HashSet::new() };
    read_key_lines(BufReader::new(file))
}

/// [`read_keys`] for the save's index, as bytes ([`Key`]).
fn read_packed_keys(path: &Path) -> HashSet<Key> {
    let Ok(file) = std::fs::File::open(path) else { return HashSet::new() };
    read_key_lines_as(BufReader::new(file), Key::of)
}

fn read_key_lines(reader: impl BufRead) -> HashSet<String> {
    read_key_lines_as(reader, str::to_owned)
}

// Adapted from hodenbaer #1521 (dd6bfd84), following HailLucifer666 #1090.
fn read_key_lines_as<K: Eq + std::hash::Hash>(mut reader: impl BufRead, of: impl Fn(&str) -> K) -> HashSet<K> {
    // Both files contain the 32 lowercase hex digits of key_of or quad_key.
    // A corrupt line must neither end the scan at an invalid UTF-8 byte nor
    // grow the line buffer indefinitely. Accept LF, CRLF and a whole final
    // key without a terminator. Stop on a real read error.
    // Use one read bound. Only the prefix check below decides where a
    // text editor's UTF-8 signature is allowed.
    const BOM: &[u8] = b"\xef\xbb\xbf";
    const MAX_LINE: usize = BOM.len() + 32 + 2 + 1; // BOM, key, CRLF, overflow byte
    let mut first = true;
    let mut keys = HashSet::new();
    let mut buf = Vec::with_capacity(MAX_LINE);
    loop {
        buf.clear();
        let at_start = std::mem::take(&mut first);
        match (&mut reader).take(MAX_LINE as u64).read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(MAX_LINE) => {
                if !buf.ends_with(b"\n") && reader.skip_until(b'\n').is_err() {
                    break;
                }
                continue;
            }
            Ok(_) => {}
        }
        let buf = if at_start { buf.strip_prefix(BOM).unwrap_or(&buf) } else { &buf };
        let line = buf.strip_suffix(b"\r\n").or_else(|| buf.strip_suffix(b"\n")).unwrap_or(buf);
        if line.len() == 32 && line.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            keys.insert(of(std::str::from_utf8(line).expect("ASCII hex")));
        }
    }
    keys
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<std::io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    let disk = match disk.as_mut() {
        Some(disk) => disk,
        None if !waiting() => return None,
        // A metadata checkpoint can beat the first blob writer, and some
        // drivers never return a blob. The history needs its own directory.
        None => match std::fs::create_dir_all(dir).and_then(|()| load_disk(dir)) {
            Ok(index) => disk.insert(index),
            Err(e) => return Some(Err(e)),
        },
    };
    // Collect draws before taking the creation snapshot. A later draw
    // stays queued for the next checkpoint, even during file writes.
    let (fresh, fresh_shaders, fresh_quads, fresh_drawn) = {
        let hints = &mut HISTORY.collect().hints;
        let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut hints.fresh_quads),
            std::mem::take(&mut hints.fresh_drawn),
        )
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() && fresh_drawn.is_empty() {
        return None;
    }
    // Every key this run drew, whether the list has it or not ([`DRAWN_RUNS_FILE`]).
    // Best effort: a key whose run is not written only ages out of a tight
    // card's preload sooner, to be made from its blob at its next draw.
    if !fresh_drawn.is_empty() {
        let run = this_run(dir);
        let lines: Vec<_> = fresh_drawn.iter().map(|&key| RunLine(key, run)).collect();
        if let Err(e) = append_keys(&dir.join(DRAWN_RUNS_FILE), &lines) {
            tracing::debug!(error = %e, "pipelines: the runs of the drawn pipelines could not be written");
        }
    }
    let new_shaders: Vec<_> =
        fresh_shaders.into_iter().filter(|s| !disk.shaders.contains(&ShaderKey::of(&s.hash))).collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let new_drawn: Vec<_> = fresh_drawn.into_iter().filter(|key| !disk.drawn.contains(key)).collect();
    let put_back = |new_shaders, new, new_quads: Vec<Key>, new_drawn: Vec<Key>| {
        {
            let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
            noted.fresh_shaders.extend::<Vec<_>>(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
        }
        let hints = &mut HISTORY.inbox.lock().unwrap_or_else(|e| e.into_inner()).hints;
        hints.fresh_quads.extend(new_quads);
        hints.fresh_drawn.extend(new_drawn);
    };
    if !new_shaders.is_empty() {
        let bodies = new_shaders.iter().map(|s| s.container.as_slice());
        match append(&dir.join(SHADERS_FILE), disk.shaders_whole, SHADERS_TAG, bodies) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.iter().map(|s| ShaderKey::of(&s.hash)));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice())) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        match append_keys(&dir.join(QUADS_FILE), &new_quads) {
            Ok(()) => disk.quads.extend(new_quads),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new_drawn.is_empty() {
        match append_keys(&dir.join(DRAWN_FILE), &new_drawn) {
            Ok(()) => disk.drawn.extend(new_drawn),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), Vec::new(), new_drawn);
                return Some(Err(e));
            }
        }
    }
    Some(Ok((count, disk.keys.len())))
}

// Bound both the payload and the number of records awaiting hashing.
// Duplicate containers can be released between batches, even in a long file.
const BATCH_BYTES: usize = 16 * IO_BUFFER;
const BATCH_RECORDS: usize = 4096;

fn parse_shaders(
    input: impl Read,
    needed: Option<&HashSet<&str>>,
) -> io::Result<(HashMap<String, StoredShader>, u64)> {
    let mut stored = HashMap::new();
    let mut batch = Vec::new();
    let mut bytes = 0;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let whole = read_records(input, SHADERS_TAG, |body| {
        // Do not pin spare capacity from incremental growth in a shared shader.
        body.shrink_to_fit();
        bytes += body.len();
        batch.push(std::mem::take(body));
        if batch.len() == BATCH_RECORDS || bytes >= BATCH_BYTES {
            index_shader_batch(&mut stored, &mut batch, bytes, threads, needed);
            bytes = 0;
        }
        true
    })?;
    index_shader_batch(&mut stored, &mut batch, bytes, threads, needed);
    Ok((stored, whole))
}

/// Hash large batches in parallel, then insert in file order. A repeated
/// short key must always select the last complete record, even across batches.
fn index_shader_batch(
    stored: &mut HashMap<String, StoredShader>,
    batch: &mut Vec<Vec<u8>>,
    bytes: usize,
    max_threads: usize,
    needed: Option<&HashSet<&str>>,
) {
    let mut insert = |hash: blake3::Hash, container| {
        let hex = hash.to_hex();
        let key = &hex[..16];
        if needed.is_none_or(|keys| keys.contains(key)) {
            stored.insert(key.to_owned(), StoredShader::Bytes(hash, container));
        }
    };
    let threads = max_threads.min(batch.len() / 64);
    if threads <= 1 || bytes < 256 * 1024 {
        for container in batch.drain(..) {
            insert(blake3::hash(&container), container);
        }
        return;
    }

    let chunk_size = (batch.len() / (threads * 4)).clamp(16, 256);
    let mut hashes: Vec<Vec<blake3::Hash>> = vec![Vec::new(); batch.len().div_ceil(chunk_size)];
    let work = Mutex::new(batch.chunks(chunk_size).zip(&mut hashes));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let Some((chunk, output)) = work.lock().unwrap_or_else(|e| e.into_inner()).next() else {
                    break;
                };
                output.extend(chunk.iter().map(|container| blake3::hash(container)));
            });
        }
    });
    for (container, hash) in batch.drain(..).zip(hashes.into_iter().flatten()) {
        insert(hash, container);
    }
}

/// A listed shader may be used by thousands of pipelines. The listing thread
/// hands over its bytes once and caches the shared shader for this replay.
/// The short key identifies a record in this file. The shared table still
/// compares full content hashes with shaders supplied by the title.
pub(crate) enum StoredShader {
    Bytes(blake3::Hash, Vec<u8>),
    Shared(Arc<Shader>),
}

impl StoredShader {
    pub(crate) fn resolve(&mut self, stage: &'static str) -> Arc<Shader> {
        match self {
            Self::Shared(shader) => Arc::clone(shader),
            Self::Bytes(hash, bytes) => {
                let shader = super::shared_shader(stage, *hash, Cow::Owned(std::mem::take(bytes)));
                *self = Self::Shared(Arc::clone(&shader));
                shader
            }
        }
    }
}

/// The container of every shader a listed creation names, by its hash as
/// logged; empty with no cache folder or no file.
pub(crate) fn containers() -> HashMap<String, StoredShader> {
    load_containers(None)
}

/// Keep only requested containers between batches. Later records can
/// replace an earlier short hash, so a nonempty request scans to the end.
pub(crate) fn selected_containers(needed: &HashSet<&str>) -> HashMap<String, StoredShader> {
    if needed.is_empty() {
        return HashMap::new();
    }
    load_containers(Some(needed))
}

fn load_containers(needed: Option<&HashSet<&str>>) -> HashMap<String, StoredShader> {
    let Some(dir) = super::blobs::dir() else { return HashMap::new() };
    let Ok(file) = std::fs::File::open(dir.join(SHADERS_FILE)) else { return HashMap::new() };
    parse_shaders(BufReader::with_capacity(IO_BUFFER, file), needed).unwrap_or_default().0
}

#[cfg(test)]
mod replay_tests;

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    let Some(dir) = super::blobs::dir() else { return HashSet::new() };
    read_keys(&dir.join(QUADS_FILE))
}

/// The keys of the graphics pipelines actually drawn in earlier runs: on a
/// card of at most [`DRAWN_TRIM_CARD`], those drawn in the last
/// [`DRAWN_KEEP_RUNS`] runs ([`DRAWN_RUNS_FILE`]). With no figures (offline
/// preparation, or no card yet) every one.
pub(crate) fn drawn() -> HashSet<String> {
    let Some(dir) = super::blobs::dir() else { return HashSet::new() };
    let keys = read_keys(&dir.join(DRAWN_FILE));
    let asked = std::env::var("LARP_DRAWN_KEEP_RUNS").ok();
    let Some(keep) = keep_runs(crate::cardmem::figures().map(|f| f.budget), asked.as_deref()) else {
        return keys;
    };
    if keys.is_empty() {
        return keys;
    }
    let (runs, run) = runs_and_this_run(dir);
    let (kept, trimmed) = trim_drawn(keys, &runs, run, keep);
    if trimmed > 0 {
        tracing::info!(
            kept = kept.len(),
            trimmed,
            run,
            keep,
            "pipelines: drawn preload kept to the last {keep} runs on a card of at most 12 GiB; the {trimmed} others \
             are made again from their blobs at their first draw (LARP_DRAWN_KEEP_RUNS=0 keeps all)"
        );
    }
    kept
}

/// How many runs [`drawn`] keeps for a card of `budget` (`None`: every key):
/// [`DRAWN_KEEP_RUNS`] or the count `asked` (`LARP_DRAWN_KEEP_RUNS`) on a card
/// of at most [`DRAWN_TRIM_CARD`]; never with no usable budget, nor when
/// `asked` is `0` (or `off`).
fn keep_runs(budget: Option<u64>, asked: Option<&str>) -> Option<u32> {
    let keep = match asked.map(str::trim) {
        Some("0" | "off" | "false" | "no") => return None,
        Some(v) => v.parse::<u32>().ok().filter(|&n| n > 0).unwrap_or(DRAWN_KEEP_RUNS),
        None => DRAWN_KEEP_RUNS,
    };
    budget.filter(|&b| b != 0 && b <= DRAWN_TRIM_CARD).map(|_| keep)
}

/// Whether a key last drawn in run `last` (`None`: before runs were kept,
/// counted as run 0) is among the last `keep` runs before run `run`.
fn recent(last: Option<u32>, run: u32, keep: u32) -> bool {
    run.saturating_sub(last.unwrap_or(0)) <= keep
}

/// `keys` less those not drawn recently ([`recent`]), and how many went.
fn trim_drawn(mut keys: HashSet<String>, runs: &HashMap<Key, u32>, run: u32, keep: u32) -> (HashSet<String>, usize) {
    let before = keys.len();
    keys.retain(|key| recent(runs.get(&Key::of(key)).copied(), run, keep));
    let trimmed = before - keys.len();
    (keys, trimmed)
}

/// A line of [`DRAWN_RUNS_FILE`]: a key and the run that drew it.
struct RunLine(Key, u32);

impl std::fmt::Display for RunLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.0, self.1)
    }
}

/// This run's number: one past the last [`DRAWN_RUNS_FILE`] names, fixed at
/// its first reading. Runs that draw nothing (and so write nothing) are not
/// counted.
static RUN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// [`DRAWN_RUNS_FILE`] read (the last run of each key) and this run's
/// number. The first reading of a run rewrites a file that has grown past
/// twice its keys, leaving out those older than [`DRAWN_RUNS_FORGET`] runs.
fn runs_and_this_run(dir: &Path) -> (HashMap<Key, u32>, u32) {
    let path = dir.join(DRAWN_RUNS_FILE);
    let (runs, lines) = read_runs(&path);
    let run = *RUN.get_or_init(|| {
        let run = runs.values().max().map_or(1, |&last| last.saturating_add(1));
        if lines > 2 * runs.len() + 4096
            && let Err(e) = rewrite_runs(&path, &runs, run)
        {
            tracing::debug!(error = %e, "pipelines: the drawn runs file could not be rewritten");
        }
        run
    });
    (runs, run)
}

fn this_run(dir: &Path) -> u32 {
    RUN.get().copied().unwrap_or_else(|| runs_and_this_run(dir).1)
}

/// Rewrites `path` with one line per key of `runs` drawn within the last
/// [`DRAWN_RUNS_FORGET`] runs before `run`: a whole new file, then renamed
/// over the old, so a kill leaves one or the other.
fn rewrite_runs(path: &Path, runs: &HashMap<Key, u32>, run: u32) -> io::Result<()> {
    let fresh = path.with_extension("txt.new");
    {
        let mut out = BufWriter::new(std::fs::File::create(&fresh)?);
        for (&key, &last) in runs {
            if recent(Some(last), run, DRAWN_RUNS_FORGET) {
                writeln!(out, "{}", RunLine(key, last))?;
            }
        }
        out.flush()?;
        out.get_ref().sync_data()?;
    }
    std::fs::rename(&fresh, path)
}

fn read_runs(path: &Path) -> (HashMap<Key, u32>, usize) {
    let Ok(file) = std::fs::File::open(path) else { return (HashMap::new(), 0) };
    read_run_lines(BufReader::new(file))
}

/// The last run of each key in `<32 hex digits> <run>` lines, and how many
/// lines read. As [`read_key_lines_as`]: a corrupt or overlong line is
/// passed over, LF, CRLF and an unterminated last line all read.
fn read_run_lines(mut reader: impl BufRead) -> (HashMap<Key, u32>, usize) {
    const MAX_LINE: usize = 32 + 1 + 10 + 2 + 1;
    let mut runs: HashMap<Key, u32> = HashMap::new();
    let mut lines = 0;
    let mut buf = Vec::with_capacity(MAX_LINE);
    loop {
        buf.clear();
        match (&mut reader).take(MAX_LINE as u64).read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => break,
            Ok(MAX_LINE) => {
                if !buf.ends_with(b"\n") && reader.skip_until(b'\n').is_err() {
                    break;
                }
                continue;
            }
            Ok(_) => {}
        }
        let line = buf.strip_suffix(b"\r\n").or_else(|| buf.strip_suffix(b"\n")).unwrap_or(&buf);
        let Some((key, run)) = line.split_at_checked(32) else { continue };
        let Some(run) = run.strip_prefix(b" ") else { continue };
        if !key.iter().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            || run.is_empty()
            || !run.iter().all(u8::is_ascii_digit)
        {
            continue;
        }
        let Some(run) = std::str::from_utf8(run).ok().and_then(|r| r.parse::<u32>().ok()) else { continue };
        lines += 1;
        let last = runs.entry(Key::of(std::str::from_utf8(key).expect("ASCII hex"))).or_insert(run);
        *last = (*last).max(run);
    }
    (runs, lines)
}

/// Host pipelines no draw has used for minutes, let go while the
/// card's memory is short, and made again in the background.
///
/// The driver puts a pipeline's shader code in the card's memory at its
/// first bind, in no pool, and keeps it there for as long as the pipeline
/// lives: over an hour or two of open-world play what no pool names grew by
/// 1.5 to 3 GB, none of it given back. One made and never bound has nothing
/// on the card.
///
/// [`Cold`] keeps each bound pipeline's last draw. Its sweep
/// ([`Cold::sweep`]) does nothing unless memory is short (`crate::cardmem`
/// `cold_pipelines_wanted`: streaming pressure 1 or more, a spill recovery,
/// or what no pool names past 30% of the budget of a card of at most
/// 12 GiB), at most once a second, and then lets go of at most
/// [`SWEEP_MOST`] pipelines, oldest first, none drawn within [`after_us`].
/// Compute, lasting and the culling chain's never enter it (`make`
/// `cold_pinned`), nor does one that was never bound: it holds nothing that
/// could be won, and what an earlier run drew and this one has not yet is
/// the next night's. (Up to 0.5 those went first, for nothing, and distant
/// lamps came late at dusk.) `make` holds each made pipeline in a
/// replaceable slot, empties it for a pipeline let go, keeps the host
/// pipeline past every recording and submission that may name it, drops it,
/// and has a worker make it again from its blob, unbound (`make::again`), so
/// that its next draw finds it made.
///
/// `LARP_COLD_PSO_EVICT` (`1`/`on`: while memory is short; `0`/`off`, the
/// default: nothing is let go, [`cold::when_from`] says why; `always`: whatever
/// the card's memory, for a test) and `LARP_COLD_PSO_AFTER_S` (seconds without
/// a draw: default [`cold::COLD_AFTER_S`], [`cold::OVER_COLD_AFTER_S`] past the
/// budget; at least [`cold::LEAST_AFTER_S`]).
pub(crate) mod cold;

type Shaders = Vec<(&'static str, String)>;

/// One creation read back from the file.
pub(crate) struct Listed {
    /// Stage and container hash, as `Shader` has them.
    pub(crate) shaders: Shaders,
    /// Validated subobjects in file order. An empty stream is distinct from no stream.
    state: Option<Rc<Stream>>,
}

/// How many of `list` have a compute or pixel stage a W11 profile names
/// (`crate::uber_spec`): those whose host pipelines may make a twin.
pub(crate) fn profiled(list: &[Listed]) -> usize {
    let Some(profile) = crate::uber_spec::profile() else {
        return 0;
    };
    profiled_by(list, |hash| profile.assumptions(hash).is_some())
}

fn profiled_by(list: &[Listed], named: impl Fn(&str) -> bool) -> usize {
    list.iter()
        .filter(|l| l.shaders.iter().any(|(stage, hash)| matches!(*stage, "compute" | "pixel") && named(hash)))
        .count()
}

#[cfg(test)]
pub(super) fn replay_record(record: &Record) -> Listed {
    listed(&record.body(), &mut HashMap::new()).unwrap()
}

/// Adapted from @frizzynero's Whiskey v0.1.1. A previous draw predicts
/// alternate state only for the *entire* ordered set of graphics stages.
/// Collect families before selecting so a late draw can seed an earlier
/// creation. Borrow the names and return only bounded, distinct PSO keys.
pub(super) fn sibling_keys(list: &[Listed], drawn: &HashSet<String>, limit: usize) -> HashSet<String> {
    if limit == 0 || drawn.is_empty() {
        return HashSet::new();
    }
    let families: HashSet<_> = list.iter()
        .filter(|r| r.shaders.iter().any(|(stage, _)| *stage == "pixel") && drawn.contains(&r.key()))
        .map(|r| r.shaders.as_slice())
        .collect();
    let mut keys = HashSet::new();
    for record in list {
        if families.contains(record.shaders.as_slice()) {
            let key = record.key();
            if !drawn.contains(&key) && keys.insert(key) && keys.len() == limit {
                break;
            }
        }
    }
    keys
}

/// The reader shares byte-identical streams within one file. A pending
/// pipeline keeps the decoded state alive. The index only needs a weak
/// reference so a key lookup alone never pins a full description.
struct Stream {
    bytes: Box<[u8]>,
    decoded: std::cell::RefCell<Weak<GraphicsState>>,
}

impl Stream {
    fn new(bytes: &[u8]) -> Rc<Self> {
        Rc::new(Self { bytes: Box::from(bytes), decoded: Default::default() })
    }

    fn decode(bytes: &[u8]) -> Option<GraphicsState> {
        let mut at = Reader(bytes);
        let mut graphics = GraphicsState::default();
        while !at.0.is_empty() {
            let (kind, data) = at.subobject()?;
            if kind == INPUT_LAYOUT {
                let Some((names, elements)) = input_layout(data) else { continue };
                let layout =
                    D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 };
                let mut subobject = [0u64; 3];
                subobject[0] = u64::from(kind);
                // SAFETY: the layout fits at +8 of the 24 bytes; the state
                // copies the elements and their names (`names` and
                // `elements` live until after the call).
                unsafe {
                    subobject.as_mut_ptr().cast::<u8>().add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().write_unaligned(layout);
                    graphics.read(kind, subobject.as_ptr().cast());
                }
                drop(names);
            } else {
                // The type, then the data as the title had it at +4; the
                // room of the largest subobject, so a short record reads
                // zeros.
                let mut subobject = [0u8; 4 + 336];
                subobject[..4].copy_from_slice(&kind.to_le_bytes());
                let len = data.len().min(336);
                subobject[4..4 + len].copy_from_slice(&data[..len]);
                // SAFETY: a whole subobject of any type the state reads.
                unsafe { graphics.read(kind, subobject.as_ptr()) };
            }
        }
        Some(graphics)
    }
}

impl Listed {
    pub(crate) fn graphics(&self) -> Option<Arc<GraphicsState>> {
        let stream = self.state.as_ref()?;
        if let Some(state) = stream.decoded.borrow().upgrade() {
            return Some(state);
        }
        let state = Arc::new(Stream::decode(&stream.bytes)?);
        if Rc::strong_count(stream) > 1 {
            stream.decoded.replace(Arc::downgrade(&state));
        }
        Some(state)
    }

    /// The bytes [`Listed::graphics`] reads the state from.
    pub(super) fn stream(&self) -> Option<&[u8]> {
        self.state.as_ref().map(|stream| &*stream.bytes)
    }

    /// The key the title pipeline has across runs (`make::key_of`).
    pub(crate) fn key(&self) -> String {
        // Decode by value so key-only scans leave no Arc allocations behind.
        let graphics = self.state.as_ref().and_then(|stream| Stream::decode(&stream.bytes));
        record_key(&self.shaders, graphics.as_ref())
    }
}

/// An input layout's names and elements from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<D3D12_INPUT_ELEMENT_DESC>)> {
    let mut at = Reader(data);
    let count = at.u32()?;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    let elements = names
        .iter()
        .zip(fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some((names, elements))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn subobject(&mut self) -> Option<(u32, &'a [u8])> {
        let kind = self.u32()?;
        let len = self.u32()?;
        Some((kind, self.bytes(len as usize)?))
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// Both readers use the same header. The remaining bytes belong to the stream.
fn header(body: &[u8]) -> Option<(Shaders, Option<&[u8]>)> {
    let mut at = Reader(body);
    let count = at.u8()?;
    let mut shaders = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, format!("{:016x}", at.u64()?)));
    }
    Some((shaders, (at.u8()? != 0).then_some(at.0)))
}

fn record_key(shaders: &[(&str, String)], graphics: Option<&GraphicsState>) -> String {
    super::make::key_of(shaders.iter().map(|(stage, hash)| (*stage, hash.as_str())), graphics)
}

/// The save index reuses the record buffer. Decode directly from that borrow.
fn indexed_key(body: &[u8]) -> Option<String> {
    let (shaders, bytes) = header(body)?;
    let graphics = match bytes {
        Some(bytes) => Some(Stream::decode(bytes)?),
        None => None,
    };
    Some(record_key(&shaders, graphics.as_ref()))
}

fn listed<'a>(body: &'a [u8], streams: &mut HashMap<&'a [u8], Rc<Stream>>) -> Option<Listed> {
    let (shaders, bytes) = header(body)?;
    let state = if let Some(bytes) = bytes {
        // Validate before interning so replay stops at the same record as the save index.
        let mut at = Reader(bytes);
        while !at.0.is_empty() {
            at.subobject()?;
        }
        Some(Rc::clone(streams.entry(bytes).or_insert_with(|| Stream::new(bytes))))
    } else {
        None
    };
    Some(Listed { shaders, state })
}

/// The records of a file's bytes, and the length up to the last whole one
/// (0 for a file of another tag, or none).
fn parse(bytes: &[u8]) -> (Vec<Listed>, u64) {
    // Borrow the keys from the input. Only complete stream bytes survive parsing.
    let mut streams = HashMap::new();
    let mut records = Vec::new();
    if !bytes.starts_with(TAG) {
        return (records, 0);
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body, &mut streams).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        records.push(record.1);
    }
    (records, whole as u64)
}

#[cfg(test)]
mod stream_tests;

/// Every creation the file holds; empty with no cache
/// folder or no file.
pub(crate) fn list() -> Vec<Listed> {
    let Some(dir) = super::blobs::dir() else { return Vec::new() };
    parse(&std::fs::read(dir.join(FILE)).unwrap_or_default()).0
}

#[cfg(test)]
mod tests;
