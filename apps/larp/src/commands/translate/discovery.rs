//! Locate possible shader containers before reading their bodies. An archive can
//! carry its SGD5 signature after the records, and packed shaders precede raw
//! ones in the preparation order regardless of their offsets.
//!
//! [`read_ordered`] reads distinct files on a few threads at once and hands
//! back what each found in the order a single reader would have: files in
//! their listed order, each file's containers in [`visit`]'s.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use larp_game::sgd5;
use larp_shader::Container;
use memchr::memmem;

use super::MAX_FILE;

const BLOCK: usize = 1 << 20;
/// Files up to this size are read once, whole, and searched in memory; a
/// larger one is searched in [`BLOCK`]s and its candidates read again
/// ([`scan`]). Both find the same containers in the same order.
const WHOLE: usize = 8 << 20;

/// Extensions of files that never hold a shader container: media, text and
/// debug files. Archives, executables and files without an extension are
/// always read.
const NOT_SHADERS: [&str; 12] = ["bik", "wem", "bnk", "mp4", "dds", "png", "jpg", "json", "txt", "ini", "pdb", "log"];

/// Whether `path` is a file [`NOT_SHADERS`] says to pass over.
pub(super) fn never_holds_shaders(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| NOT_SHADERS.iter().any(|n| n.eq_ignore_ascii_case(e)))
}

/// How many files are read at once on `logical` processors: 2 to 4, the
/// rest are the translating workers'.
pub(super) fn readers(logical: usize) -> usize {
    (logical / 4).clamp(2, 4)
}

/// What a reader found in a file, in the file's own order.
pub(super) enum Found {
    /// A container not yet known when it was read, and its BLAKE3 hash.
    Container(Vec<u8>, blake3::Hash),
    /// The file is done: how reading it ended.
    End(io::Result<()>),
}

/// Containers of one file a reader may read ahead of the consumer.
const READ_AHEAD: usize = 64;

/// Reads `files` on up to `readers` threads and gives `consume` what each
/// holds, on this thread, in the order one reader would: file by file in
/// `files`' order (`consume`'s index), each file's containers in [`visit`]'s
/// order, then its [`Found::End`]. A container whose hash `known` already
/// has is not copied or sent (the consumer dedups the rest, in order). Stops
/// as soon as `consume` returns `false`. Returns the readers' time hashing.
pub(super) fn read_ordered(
    files: impl Iterator<Item = PathBuf>,
    readers: usize,
    known: &(dyn Fn(&blake3::Hash) -> bool + Sync),
    mut consume: impl FnMut(usize, &Path, Found) -> bool,
) -> io::Result<Duration> {
    type Job = (PathBuf, SyncSender<Found>);
    let hashing = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let (jobs, queued) = mpsc::channel::<Job>();
    let queued = Mutex::new(queued);
    std::thread::scope(|scope| -> io::Result<()> {
        let mut spawned = 0;
        for n in 0..readers.max(1) {
            let (queued, stop, hashing) = (&queued, &stop, &hashing);
            let reader = move || loop {
                let job = queued.lock().unwrap_or_else(|e| e.into_inner()).recv();
                let Ok((path, out)) = job else { return };
                if stop.load(Ordering::Relaxed) {
                    continue;
                }
                let mut spent = Duration::ZERO;
                let read = visit(&path, |bytes| {
                    let began = Instant::now();
                    let hash = blake3::hash(&bytes);
                    spent += began.elapsed();
                    if known(&hash) {
                        return !stop.load(Ordering::Relaxed);
                    }
                    out.send(Found::Container(bytes.into_owned(), hash)).is_ok()
                });
                hashing.fetch_add(spent.as_nanos() as u64, Ordering::Relaxed);
                let _ = out.send(Found::End(read));
            };
            match std::thread::Builder::new().name(format!("larp-prepare-scan-{n}")).spawn_scoped(scope, reader) {
                Ok(_) => spawned += 1,
                Err(e) if spawned == 0 => return Err(e),
                Err(_) => break,
            }
        }
        // Jobs are taken in order, so the oldest pending file is always
        // being read (or done): draining it in order never waits on a
        // reader that waits on a later file's room.
        let lookahead = spawned * 2;
        let mut files = files;
        let mut pending: VecDeque<(PathBuf, Receiver<Found>)> = VecDeque::new();
        let mut index = 0;
        'files: loop {
            while pending.len() < lookahead {
                let Some(path) = files.next() else { break };
                let (out, found) = mpsc::sync_channel(READ_AHEAD);
                if jobs.send((path.clone(), out)).is_err() {
                    break;
                }
                pending.push_back((path, found));
            }
            let Some((path, found)) = pending.pop_front() else { break };
            loop {
                // A reader that went away mid-file (it panicked: the scope
                // says so when it ends) leaves the file unread.
                let next = found
                    .recv()
                    .unwrap_or_else(|_| Found::End(Err(io::Error::other("shader discovery reader stopped"))));
                let end = matches!(next, Found::End(_));
                if !consume(index, &path, next) {
                    break 'files;
                }
                if end {
                    break;
                }
            }
            index += 1;
        }
        // Readers still on a file see their receiver gone and end it.
        stop.store(true, Ordering::Relaxed);
        drop(jobs);
        drop(pending);
        Ok(())
    })?;
    Ok(Duration::from_nanos(hashing.into_inner()))
}
// Match larp-shader/src/dxbc.rs. Reject impossible tables before a large
// body can coalesce every other valid candidate into a single read.
const MAX_DXBC_PARTS: usize = 256;

fn reserve(buf: &mut Vec<u8>, size: usize) -> io::Result<()> {
    buf.try_reserve_exact(size)
        .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))
}

// Cover a marker at the last byte of a block, including the preceding
// kind and size in an SGD5 record or the rest of a raw DXBC header.
const BEFORE: usize = 6;
const AFTER: usize = 31;

// Nearby candidates share a read. Never split an overlapping pair:
// a nested marker must be visited only once, in its original order.
fn cover(spans: &mut Vec<Range<usize>>, bytes: Range<usize>) {
    if let Some(last) = spans.last_mut()
        && (bytes.start < last.end || bytes.end - last.start <= BLOCK)
    {
        last.end = last.end.max(bytes.end);
    } else {
        spans.push(bytes);
    }
}

// A small file and a candidate window use the same streaming paths. Stop
// before parsing the next container if the queue closes.
fn visit_slice(data: &[u8], packed: bool, emit: &mut impl FnMut(Cow<'_, [u8]>) -> bool) -> bool {
    if packed {
        return sgd5::unpacked(data).all(|bytes| emit(Cow::Owned(bytes)));
    }
    for at in memmem::find_iter(data, b"DXBC") {
        if let Ok(shader) = Container::parse(&data[at..])
            && !emit(Cow::Borrowed(shader.raw))
        {
            return false;
        }
    }
    true
}

/// Stop reading candidates as soon as the downstream queue declines a record.
pub(super) fn visit(path: &Path, mut emit: impl FnMut(Cow<'_, [u8]>) -> bool) -> io::Result<()> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if len > MAX_FILE {
        return Ok(());
    }
    let len = len as usize;
    if len <= WHOLE {
        let mut data = Vec::new();
        reserve(&mut data, len)?;
        file.take(len as u64).read_to_end(&mut data)?;
        if sgd5::is_sgd5(&data) && !visit_slice(&data, true, &mut emit) {
            return Ok(());
        }
        visit_slice(&data, false, &mut emit);
        return Ok(());
    }
    scan(&mut file, len, emit)
}

fn scan(
    input: &mut (impl Read + Seek),
    mut len: usize,
    mut emit: impl FnMut(Cow<'_, [u8]>) -> bool,
) -> io::Result<()> {
    let mut raw = Vec::new();
    let mut packed = Vec::new();
    let mut archive = false;
    let mut buf = Vec::new();
    reserve(&mut buf, len.min(BLOCK + BEFORE + AFTER))?;
    let mut previous = 0;
    let mut start = 0usize;
    while start < len {
        let left = start.saturating_sub(BEFORE);
        let right = (start + BLOCK + AFTER).min(len);
        buf.drain(..left - previous);
        previous = left;
        // A file can shrink between metadata and either read. Only inspect
        // the bytes we received, including any complete records before EOF.
        let need = right - left - buf.len();
        if input.by_ref().take(need as u64).read_to_end(&mut buf)? < need {
            len = left + buf.len();
        }
        let until = (start + BLOCK).min(len);
        let data = &buf[..];
        archive = archive || sgd5::is_sgd5(data);
        let from = start - left;
        let markers = &data[from..(until - left + 3).min(data.len())];
        for pos in memmem::find_iter(markers, b"DXBC") {
            // Size is only a read hint. Container::parse still validates
            // the complete header, offsets and parts below.
            let at = start + pos;
            if len - at >= 32 {
                let word = from + pos + 24;
                let size = u32::from_le_bytes(data[word..word + 4].try_into().unwrap()) as usize;
                let parts =
                    u32::from_le_bytes(data[word + 4..word + 8].try_into().unwrap()) as usize;
                if (32..=len - at).contains(&size)
                    && parts <= MAX_DXBC_PARTS
                    && parts <= (size - 32) / 4
                {
                    cover(&mut raw, at..at + size);
                }
            }
        }
        for (offset, size) in sgd5::record_headers(data) {
            let at = left + offset;
            if (start..until).contains(&at) && size <= len - at {
                cover(&mut packed, at - BEFORE..at + size);
            }
        }
        start = until;
    }

    for (spans, is_packed) in [(&packed, true), (&raw, false)] {
        if is_packed && !archive {
            continue;
        }
        for range in spans {
            if range.start >= len {
                break;
            }
            input.seek(SeekFrom::Start(range.start as u64))?;
            let size = range.end.min(len) - range.start;
            buf.clear();
            reserve(&mut buf, size)?;
            if input.by_ref().take(size as u64).read_to_end(&mut buf)? < size {
                len = range.start + buf.len();
            }
            if !visit_slice(&buf, is_packed, &mut emit) {
                return Ok(());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
