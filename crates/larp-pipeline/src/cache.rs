use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    /// The key of `input` converted by version `version` of the converter `id`.
    pub fn for_version(id: &str, version: u32, input: &[u8]) -> Self {
        Self::for_version_parts(id, version, &[input])
    }

    /// [`CacheKey::for_version`] of the concatenation of `parts`, streamed
    /// into the hash: the same key without copying a large input together.
    pub fn for_version_parts(id: &str, version: u32, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(id.as_bytes());
        h.update(&[0]);
        h.update(&version.to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    /// The raw digest identifying this conversion.
    pub fn as_bytes(&self) -> &[u8; 32] {
        self.0.as_bytes()
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// The two-hex-digit buckets an entry's path starts with.
const BUCKETS: usize = 256;

/// Content-addressed store under the user's cache directory.
#[derive(Debug, Clone)]
pub struct Cache {
    root: PathBuf,
    /// Per bucket (`path_for`'s first two hex digits): its folder was made or
    /// found by this process, so a store skips `create_dir_all`. A cold
    /// preparation stores tens of thousands of entries into 256 folders; on
    /// NTFS each `create_dir_all` is a metadata round trip of its own.
    made: Arc<[AtomicBool; BUCKETS]>,
}

impl Cache {
    /// Opens (creating) a cache at `root`. Refuses locations inside the repo.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        larp_core::ensure_outside_repo(&root)?;
        std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
        Ok(Cache { root, made: Arc::new([const { AtomicBool::new(false) }; BUCKETS]) })
    }

    /// The bucket of `key`: its digest's first byte, the folder `path_for`
    /// names with two hex digits.
    fn bucket(key: &CacheKey) -> usize {
        usize::from(key.as_bytes()[0])
    }

    /// Makes `dir`, the folder of `key`'s bucket, unless this process
    /// already made or found it.
    fn ensure_bucket(&self, key: &CacheKey, dir: &Path) -> std::io::Result<()> {
        let made = &self.made[Self::bucket(key)];
        if made.load(Ordering::Acquire) {
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        made.store(true, Ordering::Release);
        Ok(())
    }

    pub fn path_for(&self, key: &CacheKey) -> PathBuf {
        let hex = key.to_hex();
        self.root.join(&hex[..2]).join(&hex[2..])
    }

    /// Atomically publish a completed conversion. The caller retains its output
    /// even on failure. Adapted from Whiskey v0.1.1 by @frizzynero (nerofrizzy),
    /// GPL-3.0-or-later.
    pub fn store(&self, key: &CacheKey, output: &[u8]) -> Result<()> {
        let path = self.path_for(key);
        let _zone = larp_tracy::zone!("cache: write");
        let dir = path.parent().expect("hashed path has a parent");
        self.ensure_bucket(key, dir)?;
        // Write-then-rename so readers never see partial output.
        let tmp = tempfile_in(dir);
        let create = || std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp);
        let mut file = match create() {
            // The bucket was removed behind our back (the user cleared the
            // cache while we ran): make it again, once.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                self.made[Self::bucket(key)].store(false, Ordering::Release);
                self.ensure_bucket(key, dir)?;
                create()?
            }
            other => other?,
        };
        let written = file.write_all(output);
        drop(file);
        if let Err(error) = written.and_then(|()| std::fs::rename(&tmp, &path)) {
            let _ = std::fs::remove_file(&tmp);
            // Windows can refuse replacement while another writer's result
            // is open for reading. Only identical contents settle that race.
            if !std::fs::read(&path).is_ok_and(|bytes| bytes == output) {
                return Err(error.into());
            }
        }
        Ok(())
    }
}

fn tempfile_in(dir: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".tmp-{}-{n}", std::process::id()))
}

#[cfg(test)]
mod tests;
