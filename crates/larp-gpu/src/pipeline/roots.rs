//! Ported from larp-more-better v0.6.3 (pipeline/roots.rs, GPL-3.0-or-later).
//!
//! The root signatures of the title's host pipelines: one object each for
//! the whole run, made in the same order in every run.
//!
//! What the driver's shader cache has of a pipeline depends on the root
//! signatures alive when the pipeline is made and on the order they were
//! made in, not on the pipeline alone. A serialized root signature has one
//! object, kept for the run ([`get`]), and the list of them is kept on disk
//! in the order they were first made ([`FILE`] beside the pipelines' blobs:
//! a tag, then each behind its length). A run makes the listed ones first,
//! in that order, before the first of the title's pipelines ([`replay`], or
//! the first [`get`]), and appends what it meets new.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

pub(super) const FILE: &str = "root-signatures.bin";
pub(super) const LOCK: &str = "root-signatures.lock";
pub(super) const TAG: &[u8; 8] = b"VICROOT1";
/// A record longer than this is damage, not a root signature: D3D12 caps a
/// root signature at 64 DWORDs of parameters plus 2032 static samplers.
const MAX_RECORD: usize = 1 << 20;

/// What this process knows of the list's file: the length of its whole
/// part it has read, and the hash of each record in it. An append reads
/// only what other writers added past `seen`, so a run that meets
/// thousands of new root signatures does not read the list again each time.
#[derive(Default)]
struct Known {
    seen: usize,
    listed: HashSet<[u8; 32]>,
}

impl Known {
    fn has(&self, root: &[u8]) -> bool {
        self.listed.contains(blake3::hash(root).as_bytes())
    }

    fn note(&mut self, root: &[u8]) {
        self.listed.insert(*blake3::hash(root).as_bytes());
    }
}

/// Each serialized description's one object, and the list it is kept in.
struct Registry<T> {
    /// By serialized description.
    made: HashMap<Vec<u8>, T>,
    /// The folder of the list; `None` once it cannot be written.
    dir: Option<PathBuf>,
    known: Known,
}

impl<T: Clone> Registry<T> {
    /// The listed descriptions in `dir`, each made by `make` in the list's
    /// order, and the list's file cut back to its last whole record (a
    /// kill can leave half of one). Returns how many `make` refused.
    fn listed(
        dir: Option<&Path>,
        mut make: impl FnMut(&[u8]) -> windows::core::Result<T>,
    ) -> (Self, u32) {
        let mut made = HashMap::new();
        let mut known = Known::default();
        let Some(dir) = dir else {
            return (Self { made, dir: None, known }, 0);
        };
        let path = dir.join(FILE);
        let mut refused = 0u32;
        let cut = with_list_lock(dir, || {
            // Replay and repair use the same snapshot, including when
            // thousands of older, per-PSO signatures precede shared ones.
            let bytes = match std::fs::read(&path) {
                Ok(bytes) => bytes,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
                Err(e) => return Err(e),
            };
            let (records, whole) = parse(&bytes);
            made.reserve(records.len());
            known.listed.reserve(records.len());
            for root in records {
                known.note(root);
                if made.contains_key(root) {
                    continue;
                }
                match make(root) {
                    Ok(again) => {
                        made.insert(root.to_vec(), again);
                    }
                    Err(_) => refused += 1,
                }
            }
            if whole == 0 {
                std::fs::write(&path, TAG)?;
                known.seen = TAG.len();
            } else {
                if whole != bytes.len() {
                    std::fs::OpenOptions::new().write(true).open(&path)?.set_len(whole as u64)?;
                }
                known.seen = whole;
            }
            Ok(())
        });
        if let Err(e) = &cut {
            tracing::warn!(
                error = %e,
                path = %path.display(),
                "host root signatures: the list cannot be written, the next run makes those of this one in another order"
            );
        }
        (Self { made, dir: cut.ok().map(|()| dir.to_path_buf()), known }, refused)
    }

    /// The run's one object for `bytes`: made by `make` and appended to the
    /// list when new.
    fn get(
        &mut self,
        bytes: &[u8],
        make: impl FnOnce(&[u8]) -> windows::core::Result<T>,
    ) -> windows::core::Result<T> {
        if let Some(root) = self.made.get(bytes) {
            return Ok(root.clone());
        }
        let root = make(bytes)?;
        self.made.insert(bytes.to_vec(), root.clone());
        if let Some(dir) = self.dir.as_deref()
            && let Err(e) = append(dir, bytes, &mut self.known)
        {
            tracing::warn!(
                error = %e,
                "host root signatures: the list is not written, the next run makes those of this one in another order"
            );
            self.dir = None;
        }
        Ok(root)
    }
}

static ROOTS: Mutex<Option<Registry<ID3D12RootSignature>>> = Mutex::new(None);

fn create(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    // SAFETY: a serialized root signature, whole (made by
    // `D3D12SerializeVersionedRootSignature` or listed by a run that did).
    unsafe { device.CreateRootSignature(0, bytes) }
}

fn registry<'a>(
    roots: &'a mut Option<Registry<ID3D12RootSignature>>,
    device: &ID3D12Device,
) -> &'a mut Registry<ID3D12RootSignature> {
    roots.get_or_insert_with(|| {
        let began = std::time::Instant::now();
        let (registry, refused) =
            Registry::listed(super::blobs::dir().map(PathBuf::as_path), |bytes| create(device, bytes));
        tracing::info!(
            listed = registry.made.len(),
            refused,
            ms = began.elapsed().as_millis() as u64,
            "host root signatures: those of earlier runs are made again, in the order they were first made (the \
             driver's shader cache has a pipeline by them); the run keeps each and lists what it meets new"
        );
        registry
    })
}

/// The root signature of the serialized description `bytes`: the run's one
/// object for it. The first call makes the listed ones, in their order;
/// one not listed is made here and appended to the list.
pub(crate) fn get(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    registry(&mut roots, device).get(bytes, |bytes| create(device, bytes))
}

/// Makes the listed root signatures now, in their order, if no pipeline has
/// yet: at startup, before the first pipeline worker takes a job, so that
/// the order never depends on which pipeline a worker happens to make first.
pub(crate) fn replay(device: &ID3D12Device) -> usize {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    registry(&mut roots, device).made.len()
}

/// Runs `f` holding the list's file lock, shared by every process that
/// writes this folder's list (a game and an offline precompile alike).
pub(super) fn with_list_lock<T>(dir: &Path, f: impl FnOnce() -> std::io::Result<T>) -> std::io::Result<T> {
    // The very first start comes here before anything else has made the
    // folder. Without it that run's order was lost, and the second start
    // made its pipelines anew instead of finding them in the driver's cache.
    std::fs::create_dir_all(dir)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(dir.join(LOCK))?;
    lock.lock()?;
    // The lock is released when `lock` is dropped, after `f`.
    f()
}

/// The whole records of a list, and the length of its whole part (0 when
/// it does not begin with [`TAG`]).
pub(super) fn parse(bytes: &[u8]) -> (Vec<&[u8]>, usize) {
    let Some(rest) = bytes.strip_prefix(TAG) else {
        return (Vec::new(), 0);
    };
    let (list, whole) = records(rest);
    (list, TAG.len() + whole)
}

/// The whole records at the start of `rest` (a list past its tag, or past
/// a whole part already read), and their length.
fn records(mut rest: &[u8]) -> (Vec<&[u8]>, usize) {
    let (mut list, mut whole) = (Vec::new(), 0);
    while let Some((len, after)) = rest.split_first_chunk::<4>() {
        let len = u32::from_le_bytes(*len) as usize;
        if len == 0 || len > MAX_RECORD {
            break;
        }
        let Some((root, after)) = after.split_at_checked(len) else {
            break;
        };
        list.push(root);
        whole += 4 + root.len();
        rest = after;
    }
    (list, whole)
}

/// Appends `root` to the list in `dir` unless it is listed already: by any
/// run or process, `known` holding what this one has read of it.
fn append(dir: &Path, root: &[u8], known: &mut Known) -> std::io::Result<()> {
    with_list_lock(dir, || {
        let (file, whole) = open_cut(&dir.join(FILE), known.seen, |added, whole_file| {
            if whole_file {
                // Read from its start (first, or the file was replaced):
                // nothing known before holds.
                known.listed.clear();
            }
            for &record in added {
                known.note(record);
            }
            known.has(root)
        })?;
        known.seen = whole;
        if let Some(mut file) = file {
            let mut record = (root.len() as u32).to_le_bytes().to_vec();
            record.extend_from_slice(root);
            file.write_all(&record)?;
            known.seen += record.len();
            known.note(root);
        }
        Ok(())
    })
}

/// The list's file open at the end of its whole part, cut there, with the
/// tag written if it had none, and that end; `None` for the file when `has`
/// finds what is wanted listed already. `from`: the length of a whole part
/// read before, of which only what follows is read and given to `has` (all
/// of it, and `has` told so, when the file is shorter or no longer tagged).
fn open_cut(
    path: &Path,
    from: usize,
    has: impl FnOnce(&[&[u8]], bool) -> bool,
) -> std::io::Result<(Option<std::fs::File>, usize)> {
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?;
    let len = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    let mut head = [0u8; TAG.len()];
    let tagged = len >= TAG.len() && file.read_exact(&mut head).is_ok() && &head == TAG;
    let from = if tagged && (TAG.len()..=len).contains(&from) { from } else { 0 };
    file.seek(SeekFrom::Start(from as u64))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let (added, whole) = if from == 0 {
        parse(&bytes)
    } else {
        let (added, read) = records(&bytes);
        (added, from + read)
    };
    if has(&added, from == 0) {
        return Ok((None, whole));
    }
    if whole != len {
        file.set_len(whole as u64)?;
        file.seek(SeekFrom::Start(whole as u64))?;
    }
    if whole == 0 {
        file.write_all(TAG)?;
        return Ok((Some(file), TAG.len()));
    }
    Ok((Some(file), whole))
}

#[cfg(test)]
mod tests;
