// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, pipeline/{blobs,created}.rs.

//! Disk operations for one pipeline cache. Blob files are driver-specific.
//! Hold one BlobStore per entries directory for the lifetime of its writers.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use larp_pipeline::packfile::{MAX_PAYLOAD_LEN, ReadOutcome, packfile_cache_enabled};

use super::BlobsPack;

const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 32;

pub(crate) struct BlobStore {
    dir: PathBuf,
    pack: Option<BlobsPack>,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "pipeline::blobs still owns the live IO calls")
)]
impl BlobStore {
    pub(crate) fn open(entries: &Path, max_queue_bytes: u64) -> Self {
        Self::open_with(entries, max_queue_bytes, packfile_cache_enabled())
    }

    fn open_with(entries: &Path, max_queue_bytes: u64, enabled: bool) -> Self {
        Self {
            dir: entries.to_owned(),
            pack: if enabled {
                BlobsPack::open(entries, max_queue_bytes)
            } else {
                None
            },
        }
    }

    /// Keep the legacy directory index lazy. A pack hit needs no file probes.
    pub(crate) fn contains(&self, name: &str, legacy_contains: impl FnOnce() -> bool) -> bool {
        self.pack.as_ref().is_some_and(|pack| pack.contains(name)) || legacy_contains()
    }

    pub(crate) fn read(&self, name: &str) -> ReadOutcome {
        if let Some(pack) = &self.pack {
            match pack.read(name) {
                ReadOutcome::Miss => {}
                ReadOutcome::Hit(bytes) if bytes.is_empty() => return ReadOutcome::Corrupt,
                other => return other,
            }
        }
        if !valid_name(name) {
            return ReadOutcome::Miss;
        }
        let path = legacy_path(&self.dir, name);
        // Tequila and LMB use <first two hex digits>/<remaining digits>
        // without an extension. Also accept explicit .blob files.
        let mut legacy = read_legacy(&path);
        if legacy == ReadOutcome::Miss {
            legacy = read_legacy(&path.with_extension("blob"));
        }
        if legacy == ReadOutcome::Miss {
            legacy = read_legacy(&self.dir.join(name).with_extension("blob"));
        }
        if let (Some(pack), ReadOutcome::Hit(bytes)) = (&self.pack, &legacy) {
            pack.promote(name, bytes);
        }
        legacy
    }

    /// Called by the blob writer. Do not fall through to loose writes on
    /// queue pressure or a read-only pack held by a second process.
    pub(crate) fn write(
        &self,
        name: &str,
        blob: Arc<[u8]>,
        replace: bool,
        patience: Duration,
    ) -> io::Result<bool> {
        if blob.is_empty() || blob.len() > MAX_PAYLOAD_LEN || !valid_name(name) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        if let Some(pack) = &self.pack {
            return Ok(pack.write(name, blob, replace, patience));
        }
        let path = legacy_path(&self.dir, name);
        if !replace && matches!(read_legacy(&path), ReadOutcome::Hit(_)) {
            return Ok(true);
        }
        write_legacy(&path, &blob)?;
        Ok(true)
    }

    pub(crate) fn invalidate(&self, name: &str) {
        if let Some(pack) = &self.pack {
            pack.invalidate(name);
        }
    }

    pub(crate) fn flush(&self, timeout: Duration) -> bool {
        self.pack.as_ref().is_none_or(|pack| pack.flush(timeout))
    }
}

fn valid_name(name: &str) -> bool {
    name.len() == 32 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn legacy_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(&name[..2]).join(&name[2..])
}

fn read_legacy(path: &Path) -> ReadOutcome {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return ReadOutcome::Miss,
        Err(_) => return ReadOutcome::Corrupt,
    };
    let mut header = [0; HEADER];
    if file.read_exact(&mut header).is_err() || &header[..8] != TAG {
        return ReadOutcome::Corrupt;
    }
    let len = u64::from_le_bytes(header[8..16].try_into().unwrap());
    if len == 0
        || len > MAX_PAYLOAD_LEN as u64
        || file.metadata().ok().map(|m| m.len()) != Some(HEADER as u64 + len)
    {
        return ReadOutcome::Corrupt;
    }
    let mut bytes = Vec::new();
    if bytes.try_reserve_exact(len as usize).is_err() {
        return ReadOutcome::Corrupt;
    }
    bytes.resize(len as usize, 0);
    if file.read_exact(&mut bytes).is_err()
        || file.read(&mut [0]).ok() != Some(0)
        || header[16..] != blake3::hash(&bytes).as_bytes()[..16]
    {
        return ReadOutcome::Corrupt;
    }
    ReadOutcome::Hit(bytes)
}

fn write_legacy(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().unwrap())?;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}.{}.tmp", std::process::id(), seq));
    let mut file = File::create_new(&tmp)?;
    let result = (move || {
        file.write_all(TAG)?;
        file.write_all(&(bytes.len() as u64).to_le_bytes())?;
        file.write_all(&blake3::hash(bytes).as_bytes()[..16])?;
        file.write_all(bytes)?;
        file.sync_data()
    })()
    .and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(test)]
mod tests;
