// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, pipeline/blobs_pack.rs.

//! Adapter for LMB's driver-scoped blobs.data and blobs.index.
//! The cache directory has already been selected for the adapter, driver,
//! capture mode and host. Never share a pack across those scopes.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use larp_pipeline::packfile::{PackfileOptions, PackfileStore, ReadOutcome, WriterHook, packfile_cache_enabled};

use super::make;

#[path = "disk.rs"]
pub(crate) mod disk;

const PACK_NAME: &str = "blobs";
const SCOPE_DOMAIN: &[u8] = b"larp-gpu-blobs-pack-v1\0";

fn scope_digest(dir: &Path) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(SCOPE_DOMAIN);
    if let Some(leaf) = dir.file_name() {
        h.update(leaf.as_encoded_bytes());
    }
    *h.finalize().as_bytes()
}

fn key_for_name(name: &str) -> [u8; 32] {
    *blake3::hash(name.as_bytes()).as_bytes()
}

fn writer_policy() -> WriterHook {
    let current_bulk = Mutex::new(None);
    WriterHook(Arc::new(move || {
        make::sync_worker_priority(
            make::bulk_building(),
            &mut current_bulk.lock().unwrap_or_else(|e| e.into_inner()),
        );
    }))
}

/// Bytes of copies waiting for their writer; a blob beyond them is copied by
/// the next start that loads it.
const COPIES_QUEUE: u64 = 64 << 20;
/// A pack this large starts over, as much of it is of earlier translations.
/// Well above the 2.4 GB of all the title's pipelines, which a start loads
/// under `LARP_KEEP_GRAPHICS_PIPELINES=all`: a pack that cannot hold one
/// start's blobs is thrown away and written again by every second one.
const COPIES_MAX: u64 = 4 << 30;
/// Least room on the disk for new copies.
const COPIES_FREE: u64 = 8 << 30;

/// Whether the disk of `dir` has `least` bytes free. The folder is made first:
/// Windows says nothing of one that is not there, as at a first start, the one
/// that writes the most.
fn has_room(dir: &Path, least: u64) -> bool {
    std::fs::create_dir_all(dir).is_ok() && crate::cache_space::space(dir).is_some_and(|free| free >= least)
}

pub(super) struct BlobsPack {
    store: PackfileStore,
}

/// Second copies of the blobs a start loads, all in one file, read in place
/// of the blobs' own files (`LARP_PACKFILE_CACHE`, on unless `0`).
///
/// A start loads some 17,500 blobs, and a virus scanner may look at each
/// small file as it is opened. Eight threads on a busy PC with Windows
/// Defender took 22.5 s for 2,611 blobs (72 MB) in files of their own, and
/// 0.12 s for the same bytes, by then in memory, in one file.
///
/// The blobs' own files stay complete, so nothing rests on this one: a blob
/// that is missing or damaged here is read from its file and copied again,
/// and without the pack a start is slower and loses nothing. A file that is
/// gone is written again when its copy is loaded; the preparation takes away
/// those it finds damaged (`super::blobs::valid_payload`), which a start that
/// reads the copy does not see.
///
/// Adapted from larpcity f7fa77e1f (vanya890, GPL-3.0-or-later), which keeps
/// the blobs in packs alone, and larp-more-better 0d3544b (GPL-3.0-or-later).
pub(super) struct Copies {
    pack: BlobsPack,
    /// The disk has room for more.
    grows: bool,
}

impl Copies {
    pub(super) fn open(dir: &Path) -> Option<Self> {
        if !packfile_cache_enabled() {
            tracing::info!("pipeline blobs: each read from its own file (LARP_PACKFILE_CACHE=0)");
            return None;
        }
        Self::open_with(dir, COPIES_MAX, has_room(dir, COPIES_FREE))
    }

    fn open_with(dir: &Path, max: u64, grows: bool) -> Option<Self> {
        let [data, index] = ["data", "index"].map(|ext| dir.join(format!("{PACK_NAME}.{ext}")));
        if std::fs::metadata(&data).is_ok_and(|m| m.len() > max) {
            // The data first: an index without it is discarded at the open.
            let removed = std::fs::remove_file(&data).and_then(|()| std::fs::remove_file(&index));
            tracing::info!(?removed, max_mb = max >> 20, "pipeline blobs: the pack was full, it starts over");
        }
        let pack = BlobsPack::open(dir, COPIES_QUEUE)?;
        let stats = pack.store.open_stats();
        tracing::info!(
            blobs = stats.live_entries, mb = stats.data_bytes >> 20, grows,
            read_only = pack.store.is_read_only(), index_rebuilt = stats.rebuilt_index,
            "pipeline blobs: those of earlier starts are read from one file (LARP_PACKFILE_CACHE)"
        );
        Some(Self { pack, grows })
    }

    /// The blob named `name`, if there is a whole copy of it.
    pub(super) fn read(&self, name: &str) -> Option<Vec<u8>> {
        match self.pack.read(name) {
            ReadOutcome::Hit(blob) if !blob.is_empty() => Some(blob),
            _ => None,
        }
    }

    /// [`Copies::read`], of at most `max` bytes, that waits for no other thread.
    pub(super) fn read_at_most(&self, name: &str, max: usize) -> Option<Vec<u8>> {
        match self.pack.store.get_persisted_bounded(&key_for_name(name), max) {
            Some(ReadOutcome::Hit(blob)) if !blob.is_empty() => Some(blob),
            _ => None,
        }
    }

    /// Copies a blob the host took, unless there is one. Never waits: with
    /// the queue full, the next start that loads it copies it.
    pub(super) fn add(&self, name: &str, blob: &Arc<[u8]>) {
        if self.grows {
            self.pack.write(name, Arc::clone(blob), false, Duration::ZERO);
        }
    }

    /// Takes out a blob the host refused.
    pub(super) fn remove(&self, name: &str) {
        if self.pack.contains(name) {
            self.pack.invalidate(name);
        }
    }

    /// Has the writer put on the disk all that was added, and waits for it up
    /// to `timeout`. What a run that is killed had not flushed is found again
    /// by the next open, or is copied again.
    pub(super) fn flush(&self, timeout: Duration) -> bool {
        self.pack.flush(timeout)
    }
}

impl BlobsPack {
    fn open(dir: &Path, max_queue_bytes: u64) -> Option<Self> {
        let options = PackfileOptions {
            max_queue_bytes,
            writer_thread_name: Some("larp-blob-pack".to_owned()),
            before_batch: Some(writer_policy()),
            ..PackfileOptions::default()
        };
        match PackfileStore::open_with_options(dir, PACK_NAME, scope_digest(dir), options) {
            Ok(store) => {
                let st = store.open_stats();
                tracing::debug!(
                    dir = %dir.display(),
                    entries = st.live_entries,
                    data_mb = st.data_bytes >> 20,
                    rebuilt = st.rebuilt_index,
                    merged_shards = st.merged_shards,
                    read_only = store.is_read_only(),
                    "pipeline blobs: packfile opened"
                );
                Some(Self { store })
            }
            Err(error) => {
                tracing::warn!(%error, dir = %dir.display(),
                    "pipeline blobs: packfile open failed, using legacy files");
                None
            }
        }
    }

    fn contains(&self, name: &str) -> bool {
        self.store.contains(&key_for_name(name))
    }

    fn read(&self, name: &str) -> ReadOutcome {
        self.store.get_checked(&key_for_name(name))
    }

    fn write(&self, name: &str, blob: Arc<[u8]>, replace: bool, patience: Duration) -> bool {
        self.store
            .put_waiting(key_for_name(name), blob, replace, patience, || true)
    }

    fn promote(&self, name: &str, bytes: &[u8]) {
        // A concurrent replacement takes precedence. Copy the payload only
        // after the writer reserves queue space, without waiting for room.
        self.store
            .put_bytes_waiting(key_for_name(name), bytes, false, Duration::ZERO, || false);
    }

    fn invalidate(&self, name: &str) {
        self.store.delete(key_for_name(name));
    }

    fn flush(&self, timeout: Duration) -> bool {
        matches!(self.store.flush_timeout(timeout), Ok(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WAIT: Duration = Duration::from_secs(10);

    #[test]
    fn a_folder_nothing_has_made_yet_is_asked_for_room_too() {
        let root = std::env::temp_dir().join(format!("larp-blob-room-{}", std::process::id()));
        assert!(!has_room(&root.join("full"), u64::MAX));
        assert!(has_room(&root.join("free"), 0));
        std::fs::remove_dir_all(root).unwrap();
    }

    fn blob(name: &str) -> Arc<[u8]> {
        Arc::from(name.repeat(40).as_bytes())
    }

    #[test]
    fn copies_outlive_the_run_and_are_replaced_only_once_taken_out() {
        let dir = std::env::temp_dir().join(format!("larp-blob-second-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let open = || Copies::open_with(&dir, COPIES_MAX, true).unwrap();
        let copies = open();
        assert_eq!(copies.read("a"), None);
        copies.add("a", &blob("a"));
        copies.add("b", &blob("b"));
        copies.add("a", &blob("other"));
        assert!(copies.flush(WAIT));
        drop(copies);

        let copies = open();
        assert_eq!(copies.read("a").as_deref(), Some(&*blob("a")), "the first stays");
        assert_eq!(copies.read_at_most("b", 40).as_deref(), Some(&*blob("b")));
        assert_eq!(copies.read_at_most("b", 39), None);
        copies.remove("a");
        copies.remove("never there");
        assert_eq!(copies.read("a"), None);
        copies.add("a", &blob("remade"));
        assert_eq!(copies.read("a").as_deref(), Some(&*blob("remade")));
        assert!(copies.flush(WAIT));
        // A second process reads the same copies and adds none.
        let second = open();
        second.add("c", &blob("c"));
        assert_eq!((second.read("a").as_deref(), second.read("c")), (Some(&*blob("remade")), None));
        drop((copies, second));

        // Damaged on the disk: not served, and copied again.
        let data = dir.join("blobs.data");
        let mut bytes = std::fs::read(&data).unwrap();
        let at = bytes.windows(40).position(|w| *w == *blob("b")).unwrap();
        bytes[at + 7] ^= 1;
        std::fs::write(&data, bytes).unwrap();
        let copies = open();
        assert_eq!((copies.read("b"), copies.read("a").as_deref()), (None, Some(&*blob("remade"))));
        copies.add("b", &blob("b"));
        assert!(copies.flush(WAIT));
        drop(copies);
        // The end lost, as by a power cut: what is before it stays.
        let file = std::fs::File::options().write(true).open(&data).unwrap();
        file.set_len(file.metadata().unwrap().len() - 5).unwrap();
        drop(file);
        let copies = open();
        assert_eq!((copies.read("b"), copies.read("a").as_deref()), (None, Some(&*blob("remade"))));
        copies.add("b", &blob("b"));
        assert_eq!(copies.read("b").as_deref(), Some(&*blob("b")));
        assert!(copies.flush(WAIT));
        drop(copies);

        // A full disk takes no more; a full pack starts over.
        let copies = Copies::open_with(&dir, COPIES_MAX, false).unwrap();
        copies.add("c", &blob("c"));
        assert_eq!((copies.read("c"), copies.read("a").as_deref()), (None, Some(&*blob("remade"))));
        drop(copies);
        let copies = Copies::open_with(&dir, 100, true).unwrap();
        assert_eq!(copies.read("a"), None);
        copies.add("a", &blob("a"));
        assert!(copies.flush(WAIT));
        drop(copies);
        assert_eq!(open().read("a").as_deref(), Some(&*blob("a")));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
