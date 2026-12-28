// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3.

//! Crash-safe append-only packfile store (`<name>.data` + `<name>.index`) with
//! concurrent positional reads, bounded single-writer background flushing,
//! multi-process `.shard-<pid>.bin` auto-merge, tombstones, and generational
//! compaction.

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};

/// Magic headers for the packfile family (16 bytes each).
const DATA_MAGIC: &[u8; 16] = b"larp packdata\0\0\0";
const INDEX_MAGIC: &[u8; 16] = b"larp packidx\0\0\0\0";
const SHARD_MAGIC: &[u8; 16] = b"larp packshd\0\0\0\0";

/// Format version stored in file headers.
const FORMAT_VERSION: u32 = 1;
/// File header size: 16B magic + 4B version + 32B scope digest.
pub const FILE_HEADER_LEN: u64 = 52;

/// Data record magic values.
const LIVE_RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LPKR");
const TOMBSTONE_RECORD_MAGIC: u32 = u32::from_le_bytes(*b"LPKT");

/// Data record header: 4B magic + 32B key + 4B payload_len + 4B payload_crc + 4B header_crc.
pub const DATA_RECORD_HEAD: usize = 48;
/// Index record: 32B key + 8B offset + 4B payload_len + 4B payload_crc + 4B own_crc.
pub const INDEX_RECORD_LEN: usize = 52;
/// Sentinel `payload_len` in an index record indicating a tombstone.
const TOMBSTONE_INDEX_LEN: u32 = u32::MAX;
/// Maximum payload size accepted by a packfile record (512 MiB).
pub const MAX_PAYLOAD_LEN: usize = 512 << 20;

/// Default bounded writer queue budget (256 MiB).
pub const DEFAULT_MAX_QUEUE_BYTES: u64 = 256 << 20;
const MAX_QUEUED_PUTS: usize = 16_384;
/// Records read per chunk when loading `.index` (~64 KiB).
const INDEX_CHUNK_RECORDS: usize = 1260;
const INDEX_RESERVE_LIMIT: usize = 65_536;
const MERGE_CHUNK_BYTES: usize = 8 << 20;
const STREAM_CHUNK_BYTES: usize = 1 << 20;
const INDEX_COMMIT_BYTES: usize = INDEX_RECORD_LEN * 1024;
/// Maximum records coalesced per writer batch.
const WRITER_BATCH_OPS: usize = 64;
/// Maximum payload bytes coalesced per writer batch.
const WRITER_BATCH_BYTES: usize = 4 << 20;
/// Compaction incomplete sentinel filename inside a staging generation dir.
const COMPACT_INCOMPLETE: &str = ".compact.incomplete";
const ROOM_POLL: Duration = Duration::from_millis(10);

/// Checks whether `LARP_PACKFILE_CACHE` is enabled (default ON; `0`/`false`/`off` disables).
pub fn packfile_cache_enabled() -> bool {
    packfile_cache_switch(std::env::var("LARP_PACKFILE_CACHE").ok().as_deref())
}

/// Pure parser for `LARP_PACKFILE_CACHE`.
pub fn packfile_cache_switch(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")
    })
}

/// Fast identity-like hasher for pre-hashed 32-byte BLAKE3 keys.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() >= 8 {
            self.0 = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        } else {
            for &b in bytes {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
}

type IndexMap = HashMap<[u8; 32], EntryLoc, BuildHasherDefault<KeyHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EntryLoc {
    offset: u64,
    len: u32,
    crc: u32,
}

impl EntryLoc {
    #[inline]
    fn record_len(self) -> u64 {
        DATA_RECORD_HEAD as u64 + u64::from(self.len)
    }
}

/// Runs on the background writer thread before each batch it writes.
#[derive(Clone)]
pub struct WriterHook(pub Arc<dyn Fn() + Send + Sync>);

impl std::fmt::Debug for WriterHook {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WriterHook")
    }
}

/// Configuration for [`PackfileStore::open_with_options`].
#[derive(Debug, Clone)]
pub struct PackfileOptions {
    /// Maximum queued bytes waiting for the background writer thread.
    pub max_queue_bytes: u64,
    /// Optional thread name for the background writer.
    pub writer_thread_name: Option<String>,
    /// Optional per-batch hook on the writer thread, e.g. to follow a thread priority policy.
    pub before_batch: Option<WriterHook>,
    /// How often [`PackfileStore::put_waiting`] rechecks its `may_wait` between wakes.
    pub room_poll: Duration,
}

impl Default for PackfileOptions {
    fn default() -> Self {
        Self {
            max_queue_bytes: DEFAULT_MAX_QUEUE_BYTES,
            writer_thread_name: None,
            before_batch: None,
            room_poll: ROOM_POLL,
        }
    }
}

/// Statistics collected when opening a [`PackfileStore`].
#[derive(Debug, Clone, Default)]
pub struct OpenStats {
    pub generation: u64,
    pub live_entries: usize,
    pub data_bytes: u64,
    pub rebuilt_index: bool,
    pub scope_reset: bool,
    pub truncated_data_bytes: u64,
    pub truncated_index_bytes: u64,
    pub merged_shards: usize,
    pub merged_shard_records: usize,
    pub busy_shards: usize,
    pub kept_shards: usize,
    pub unlink_failed: bool,
}

/// Statistics returned by [`PackfileStore::compact`].
#[derive(Debug, Clone, Default)]
pub struct CompactStats {
    pub generation: u64,
    pub live_entries: usize,
    pub old_data_bytes: u64,
    pub new_data_bytes: u64,
    pub dead_bytes_reclaimed: u64,
}

/// Outcome of a validated read from [`PackfileStore::get_checked`].
#[derive(Debug, PartialEq, Eq)]
pub enum ReadOutcome {
    Hit(Vec<u8>),
    Miss,
    Corrupt,
}

struct Active {
    generation: u64,
    dir: PathBuf,
    data_reader: Option<Arc<File>>,
    index: IndexMap,
    data_end: u64,
}

#[derive(Clone)]
enum PendingValue {
    Put(Arc<[u8]>),
    Tombstone,
}

enum WriteOp {
    Put {
        seq: u64,
        key: [u8; 32],
        payload: Arc<[u8]>,
        replace: bool,
    },
    Delete {
        seq: u64,
        key: [u8; 32],
    },
    Flush {
        seq: u64,
    },
    Compact {
        reply: std::sync::mpsc::Sender<Result<CompactStats>>,
    },
}

struct PendingState {
    entries: HashMap<[u8; 32], (u64, PendingValue), BuildHasherDefault<KeyHasher>>,
    queue: VecDeque<WriteOp>,
    queued_bytes: u64,
    queued_puts: usize,
    next_seq: u64,
    flushed_seq: u64,
    closed: bool,
}

struct Shared {
    root: PathBuf,
    name: String,
    scope_digest: [u8; 32],
    read_only: bool,
    max_queue_bytes: u64,
    room_poll: Duration,
    active: RwLock<Active>,
    pending: Mutex<PendingState>,
    wake: Condvar,
    space: Condvar,
    flushed: Condvar,
    write_failed: AtomicBool,
    dropped_puts: AtomicU64,
    written_records: AtomicU64,
    written_bytes: AtomicU64,
    corrupt_reads: AtomicU64,
}

/// Crash-safe append-only packfile store backed by `<name>.data` and `<name>.index`.
pub struct PackfileStore {
    shared: Arc<Shared>,
    open_stats: OpenStats,
    writer: Mutex<Option<JoinHandle<()>>>,
    _lock: Option<File>,
}

impl Shared {
    fn new(
        root: PathBuf,
        name: String,
        scope_digest: [u8; 32],
        max_queue_bytes: u64,
        active: Active,
        read_only: bool,
    ) -> Self {
        Self {
            root,
            name,
            scope_digest,
            read_only,
            max_queue_bytes: max_queue_bytes.max(1 << 20),
            room_poll: ROOM_POLL,
            active: RwLock::new(active),
            pending: Mutex::new(PendingState {
                entries: HashMap::default(),
                queue: VecDeque::new(),
                queued_bytes: 0,
                queued_puts: 0,
                next_seq: 1,
                flushed_seq: 0,
                closed: read_only,
            }),
            wake: Condvar::new(),
            space: Condvar::new(),
            flushed: Condvar::new(),
            write_failed: AtomicBool::new(false),
            dropped_puts: AtomicU64::new(0),
            written_records: AtomicU64::new(0),
            written_bytes: AtomicU64::new(0),
            corrupt_reads: AtomicU64::new(0),
        }
    }
}

impl std::fmt::Debug for PackfileStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackfileStore")
            .field("root", &self.shared.root)
            .field("name", &self.shared.name)
            .field("live_entries", &self.len())
            .finish()
    }
}

impl PackfileStore {
    /// Opens (or creates) a packfile store `<dir>/<name>.{data,index}` scoped by `scope_digest`.
    pub fn open(
        dir: impl AsRef<Path>,
        name: impl Into<String>,
        scope_digest: [u8; 32],
    ) -> Result<Self> {
        Self::open_with_options(dir, name, scope_digest, PackfileOptions::default())
    }

    /// Opens (or creates) a packfile store with custom options.
    pub fn open_with_options(
        dir: impl AsRef<Path>,
        name: impl Into<String>,
        scope_digest: [u8; 32],
        options: PackfileOptions,
    ) -> Result<Self> {
        let root = dir.as_ref().to_path_buf();
        let name = name.into();
        std::fs::create_dir_all(&root)
            .with_context(|| format!("creating packfile dir {}", root.display()))?;

        let Some(lock) = acquire_lock(&root, &name) else {
            let (active, stats) = load_read_only(&root, &name, scope_digest);
            let shared = Shared::new(
                root,
                name,
                scope_digest,
                options.max_queue_bytes,
                active,
                true,
            );
            return Ok(Self {
                shared: Arc::new(Shared {
                    room_poll: options.room_poll,
                    ..shared
                }),
                open_stats: stats,
                writer: Mutex::new(None),
                _lock: None,
            });
        };

        let (mut writer_files, mut index, mut stats) = open_or_recover(&root, &name, scope_digest)?;

        merge_shards(
            &root,
            &name,
            scope_digest,
            &mut writer_files,
            &mut index,
            &mut stats,
        )?;
        stats.live_entries = index.len();
        stats.data_bytes = writer_files.data_end;

        let data_path = data_file_path(&writer_files.dir, &name);
        let data_reader = Arc::new(
            open_read_handle(&data_path)
                .with_context(|| format!("opening packfile reader {}", data_path.display()))?,
        );

        let active = Active {
            generation: writer_files.generation,
            dir: writer_files.dir.clone(),
            data_reader: Some(data_reader),
            index,
            data_end: writer_files.data_end,
        };
        let read_only = stats.unlink_failed || stats.kept_shards > 0 || stats.busy_shards > 0;
        let shared = Arc::new(Shared {
            room_poll: options.room_poll,
            ..Shared::new(
                root,
                name.clone(),
                scope_digest,
                options.max_queue_bytes,
                active,
                read_only,
            )
        });
        if read_only {
            if let Err(err) = writer_files.sync() {
                tracing::warn!(error = %err, name = %name, "packfile: syncing merged shards failed");
            }
            tracing::warn!(name = %name, root = %shared.root.display(), kept = stats.kept_shards, busy = stats.busy_shards, "packfile: a shard beside the pack was not merged or could not be removed, so this handle stays read-only");
            return Ok(Self {
                shared,
                open_stats: stats,
                writer: Mutex::new(None),
                _lock: None,
            });
        }

        let thread_name = options
            .writer_thread_name
            .unwrap_or_else(|| format!("larp-pack-{name}"));
        let writer_shared = Arc::clone(&shared);
        let before_batch = options.before_batch;
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || writer_loop(writer_shared, writer_files, before_batch))
            .context("spawning packfile writer thread")?;

        Ok(Self {
            shared,
            open_stats: stats,
            writer: Mutex::new(Some(handle)),
            _lock: Some(lock),
        })
    }

    pub fn open_stats(&self) -> &OpenStats {
        &self.open_stats
    }

    /// Whether another handle or process holds `<name>.lock`, so this one only
    /// serves what is on disk and never truncates, merges, or appends.
    pub fn is_read_only(&self) -> bool {
        self.shared.read_only
    }

    /// Whether the writer hit an I/O error, after which no put is accepted or persisted.
    pub fn write_failed(&self) -> bool {
        self.shared.write_failed.load(Ordering::Relaxed)
    }

    pub fn root(&self) -> &Path {
        &self.shared.root
    }

    pub fn name(&self) -> &str {
        &self.shared.name
    }

    pub fn scope_digest(&self) -> [u8; 32] {
        self.shared.scope_digest
    }

    /// Number of live indexed entries currently on disk (excluding unmerged pending deltas).
    pub fn len(&self) -> usize {
        self.shared
            .active
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .index
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dropped_puts(&self) -> u64 {
        self.shared.dropped_puts.load(Ordering::Relaxed)
    }

    pub fn written_records(&self) -> u64 {
        self.shared.written_records.load(Ordering::Relaxed)
    }

    pub fn written_bytes(&self) -> u64 {
        self.shared.written_bytes.load(Ordering::Relaxed)
    }

    pub fn corrupt_reads(&self) -> u64 {
        self.shared.corrupt_reads.load(Ordering::Relaxed)
    }

    /// O(1) in-memory membership check (includes pending writes and tombstones).
    pub fn contains(&self, key: &[u8; 32]) -> bool {
        {
            let pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((_, val)) = pending.entries.get(key) {
                return matches!(val, PendingValue::Put(_));
            }
        }
        self.shared
            .active
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .index
            .contains_key(key)
    }

    /// Positional read of `key`. Never returns corrupt bytes; returns `None` on miss or corruption.
    pub fn get(&self, key: &[u8; 32]) -> Option<Vec<u8>> {
        match self.get_checked(key) {
            ReadOutcome::Hit(bytes) => Some(bytes),
            ReadOutcome::Miss | ReadOutcome::Corrupt => None,
        }
    }

    /// Positional read distinguishing `Miss` from `Corrupt`.
    pub fn get_checked(&self, key: &[u8; 32]) -> ReadOutcome {
        self.read_checked(key, None)
            .expect("unbounded packfile read")
    }

    /// Validate a persisted entry without updating the pack index or reading
    /// more than the payload budget. None means the lookup was deferred.
    pub fn get_persisted_bounded(&self, key: &[u8; 32], max_payload: usize) -> Option<ReadOutcome> {
        self.read_checked(key, Some(max_payload))
    }

    fn read_checked(&self, key: &[u8; 32], max_payload: Option<usize>) -> Option<ReadOutcome> {
        {
            let pending = if max_payload.is_some() {
                self.shared.pending.try_lock().ok()?
            } else {
                self.shared
                    .pending
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
            };
            if let Some((_, val)) = pending.entries.get(key) {
                if max_payload.is_some() {
                    return None;
                }
                return Some(match val {
                    PendingValue::Put(bytes) => ReadOutcome::Hit(bytes.to_vec()),
                    PendingValue::Tombstone => ReadOutcome::Miss,
                });
            }
        }

        let (reader, loc, generation) = {
            let active = if max_payload.is_some() {
                self.shared.active.try_read().ok()?
            } else {
                self.shared.active.read().unwrap_or_else(|e| e.into_inner())
            };
            let (Some(&loc), Some(reader)) = (active.index.get(key), active.data_reader.as_ref())
            else {
                return Some(ReadOutcome::Miss);
            };
            (Arc::clone(reader), loc, active.generation)
        };
        if max_payload.is_some_and(|max| loc.len as usize > max) {
            return None;
        }

        let corrupt = || {
            if max_payload.is_none() {
                self.evict_corrupt(key, loc, generation);
            }
            Some(ReadOutcome::Corrupt)
        };
        if loc.len as usize > MAX_PAYLOAD_LEN {
            return corrupt();
        }
        let total_len = DATA_RECORD_HEAD + loc.len as usize;
        let mut buf = vec![0u8; total_len];
        match read_all_at(&reader, &mut buf, loc.offset) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return corrupt(),
            Err(e) => {
                tracing::warn!(error = %e, name = %self.shared.name, "packfile: read failed, keeping the entry");
                return Some(ReadOutcome::Miss);
            }
        }

        let Some((magic, rec_key, payload_len, payload_crc)) =
            parse_data_head(&buf[..DATA_RECORD_HEAD])
        else {
            return corrupt();
        };

        let payload = &buf[DATA_RECORD_HEAD..];
        if magic != LIVE_RECORD_MAGIC
            || &rec_key != key
            || payload_len != loc.len
            || payload_crc != loc.crc
            || crc32(payload) != loc.crc
        {
            return corrupt();
        }

        buf.drain(..DATA_RECORD_HEAD);
        Some(ReadOutcome::Hit(buf))
    }

    fn evict_corrupt(&self, key: &[u8; 32], expected: EntryLoc, generation: u64) {
        self.shared.corrupt_reads.fetch_add(1, Ordering::Relaxed);
        let mut active = self
            .shared
            .active
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if active.generation == generation && active.index.get(key) == Some(&expected) {
            active.index.remove(key);
        }
    }

    /// Non-blocking enqueue for background persistence. Returns `false` if the
    /// bounded queue is full (or writer failed) and the entry was dropped.
    pub fn try_put(&self, key: [u8; 32], payload: Arc<[u8]>, replace: bool) -> bool {
        self.put_waiting(key, payload, replace, Duration::ZERO, || false)
    }

    /// Enqueues `payload` for background persistence, waiting up to `patience`
    /// for queue room while `may_wait` allows it. Returns `false` when the entry
    /// was not accepted (queue still full, writer failed, store closed or read-only).
    pub fn put_waiting(
        &self,
        key: [u8; 32],
        payload: Arc<[u8]>,
        replace: bool,
        patience: Duration,
        may_wait: impl Fn() -> bool,
    ) -> bool {
        self.put_waiting_with(key, payload.len(), || payload, replace, patience, may_wait)
    }

    /// Copies borrowed bytes only after the writer admits the put.
    pub fn put_bytes_waiting(
        &self,
        key: [u8; 32],
        bytes: &[u8],
        replace: bool,
        patience: Duration,
        may_wait: impl Fn() -> bool,
    ) -> bool {
        self.put_waiting_with(
            key,
            bytes.len(),
            || Arc::from(bytes),
            replace,
            patience,
            may_wait,
        )
    }

    fn put_waiting_with(
        &self,
        key: [u8; 32],
        len: usize,
        payload: impl FnOnce() -> Arc<[u8]>,
        replace: bool,
        patience: Duration,
        may_wait: impl Fn() -> bool,
    ) -> bool {
        if len > MAX_PAYLOAD_LEN {
            return self.drop_put();
        }
        let len = len as u64;
        let deadline = Instant::now() + patience;
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        loop {
            if pending.closed || self.shared.write_failed.load(Ordering::Relaxed) {
                return self.drop_put();
            }
            if !replace && self.has_entry(&pending, &key) {
                return true;
            }
            if self.has_write_room(&pending, len) {
                break;
            }
            let Some(left) = deadline
                .checked_duration_since(Instant::now())
                .filter(|l| !l.is_zero())
            else {
                return self.drop_put();
            };
            if !may_wait() {
                return self.drop_put();
            }
            let (next, _) = self
                .shared
                .space
                .wait_timeout(pending, left.min(self.shared.room_poll))
                .unwrap_or_else(|e| e.into_inner());
            pending = next;
        }
        // Keep admission and publication under the same lock. Borrowed
        // payloads are copied here, after both queue limits are checked.
        self.enqueue_put(&mut pending, key, payload(), replace);
        true
    }

    fn has_write_room(&self, pending: &PendingState, len: u64) -> bool {
        pending.queued_puts < MAX_QUEUED_PUTS
            && (pending.queued_bytes == 0
                || pending.queued_bytes.saturating_add(len) <= self.shared.max_queue_bytes)
    }

    fn drop_put(&self) -> bool {
        self.shared.dropped_puts.fetch_add(1, Ordering::Relaxed);
        false
    }

    fn has_entry(&self, pending: &PendingState, key: &[u8; 32]) -> bool {
        match pending.entries.get(key) {
            Some((_, PendingValue::Put(_))) => true,
            Some((_, PendingValue::Tombstone)) => false,
            None => self
                .shared
                .active
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .index
                .contains_key(key),
        }
    }

    /// Blocking enqueue that waits for bounded queue room before accepting `payload`.
    pub fn put(&self, key: [u8; 32], payload: impl Into<Arc<[u8]>>) -> Result<()> {
        self.put_with_replace(key, payload.into(), true)
    }

    /// Blocking enqueue with explicit `replace` control.
    pub fn put_with_replace(&self, key: [u8; 32], payload: Arc<[u8]>, replace: bool) -> Result<()> {
        if payload.len() > MAX_PAYLOAD_LEN {
            bail!("packfile payload too large: {} bytes", payload.len());
        }
        if self.shared.read_only {
            bail!(
                "packfile store {} is open read-only: another handle owns it",
                self.shared.name
            );
        }
        if self.shared.write_failed.load(Ordering::Relaxed) {
            bail!("packfile writer is in a failed state");
        }
        let len = payload.len() as u64;
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !pending.closed
            && !self.shared.write_failed.load(Ordering::Relaxed)
            && !self.has_write_room(&pending, len)
        {
            pending = self
                .shared
                .space
                .wait(pending)
                .unwrap_or_else(|e| e.into_inner());
        }
        if pending.closed {
            bail!("packfile store is closed");
        }
        if self.shared.write_failed.load(Ordering::Relaxed) {
            bail!("packfile writer is in a failed state");
        }
        self.enqueue_put(&mut pending, key, payload, replace);
        Ok(())
    }

    fn enqueue_put(
        &self,
        pending: &mut PendingState,
        key: [u8; 32],
        payload: Arc<[u8]>,
        replace: bool,
    ) {
        let seq = pending.next_seq;
        pending.next_seq += 1;
        pending.queued_bytes = pending.queued_bytes.saturating_add(payload.len() as u64);
        pending.queued_puts += 1;
        pending
            .entries
            .insert(key, (seq, PendingValue::Put(Arc::clone(&payload))));
        pending.queue.push_back(WriteOp::Put {
            seq,
            key,
            payload,
            replace,
        });
        self.shared.wake.notify_one();
    }

    /// Appends a tombstone for `key`, making it immediately invisible to reads and persistent across restarts.
    pub fn delete(&self, key: [u8; 32]) {
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pending.closed {
            return;
        }
        let failed = self.shared.write_failed.load(Ordering::Relaxed);
        if failed && !self.has_entry(&pending, &key) {
            return;
        }
        let seq = pending.next_seq;
        pending.next_seq += 1;
        pending.entries.insert(key, (seq, PendingValue::Tombstone));
        if failed {
            return;
        }
        pending.queue.push_back(WriteOp::Delete { seq, key });
        self.shared.wake.notify_one();
    }

    /// Waits until all writes queued prior to this call are persisted to `.data` and `.index`.
    pub fn flush(&self) -> Result<()> {
        let target = {
            let mut pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if pending.closed {
                return Ok(());
            }
            let seq = pending.next_seq;
            pending.next_seq += 1;
            pending.queue.push_back(WriteOp::Flush { seq });
            self.shared.wake.notify_one();
            seq
        };
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !pending.closed && pending.flushed_seq < target {
            pending = self
                .shared
                .flushed
                .wait(pending)
                .unwrap_or_else(|e| e.into_inner());
        }
        if self.shared.write_failed.load(Ordering::Relaxed) {
            bail!("packfile writer encountered an I/O error during flush");
        }
        Ok(())
    }

    /// Bounded flush waiting up to `timeout`. Returns `Ok(true)` if flushed within `timeout`,
    /// `Ok(false)` on timeout, and an error once the writer has failed, as [`Self::flush`] does.
    pub fn flush_timeout(&self, timeout: Duration) -> Result<bool> {
        let target = {
            let mut pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.shared.write_failed.load(Ordering::Relaxed) {
                bail!("packfile writer is in a failed state");
            }
            if pending.closed {
                return Ok(true);
            }
            let seq = pending.next_seq;
            pending.next_seq += 1;
            pending.queue.push_back(WriteOp::Flush { seq });
            self.shared.wake.notify_one();
            seq
        };
        let deadline = Instant::now() + timeout;
        let mut pending = self
            .shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while !pending.closed && pending.flushed_seq < target {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                return Ok(false);
            };
            let (next, _) = self
                .shared
                .flushed
                .wait_timeout(pending, left)
                .unwrap_or_else(|e| e.into_inner());
            pending = next;
        }
        if self.shared.write_failed.load(Ordering::Relaxed) {
            bail!("packfile writer encountered an I/O error during flush");
        }
        Ok(pending.flushed_seq >= target)
    }

    /// Rewrites all live entries into a new `generation-N` directory, calls `sync_all`,
    /// verifies every compacted record, and atomically switches active readers to the new generation.
    pub fn compact(&self) -> Result<CompactStats> {
        if self.shared.read_only {
            bail!(
                "packfile store {} is open read-only: another handle owns it",
                self.shared.name
            );
        }
        let (tx, rx) = std::sync::mpsc::channel();
        {
            let mut pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if pending.closed {
                bail!("packfile store is closed");
            }
            pending.queue.push_back(WriteOp::Compact { reply: tx });
            self.shared.wake.notify_one();
        }
        rx.recv()
            .map_err(|_| anyhow!("packfile writer exited before compaction completed"))?
    }
}

impl Drop for PackfileStore {
    fn drop(&mut self) {
        {
            let mut pending = self
                .shared
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            pending.closed = true;
            self.shared.wake.notify_all();
            self.shared.space.notify_all();
            self.shared.flushed.notify_all();
        }
        if let Some(handle) = self.writer.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

/// Per-process append-only shard writer (`<name>.shard-<pid>.bin`) for multi-process precompile.
pub struct PackfileShardWriter {
    path: PathBuf,
    file: File,
    buf: Vec<u8>,
    records: usize,
}

impl PackfileShardWriter {
    /// Creates `<dir>/<name>.shard-<pid>.bin` with a validated shard header.
    pub fn create(
        dir: impl AsRef<Path>,
        name: &str,
        scope_digest: [u8; 32],
        pid: u32,
    ) -> Result<Self> {
        Self::create_tagged(dir, name, scope_digest, &pid.to_string())
    }

    /// Creates `<dir>/<name>.shard-<tag>.bin`, failing if that file exists, and keeps it locked
    /// until [`Self::finish`] so no merge reads a shard that is still being written.
    pub fn create_tagged(
        dir: impl AsRef<Path>,
        name: &str,
        scope_digest: [u8; 32],
        tag: &str,
    ) -> Result<Self> {
        if tag.is_empty() || !tag.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
            bail!("shard tag {tag:?} must be ASCII letters, digits and dashes");
        }
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating shard dir {}", dir.display()))?;
        let path = dir.join(format!("{name}.shard-{tag}.bin"));
        if path
            .try_exists()
            .with_context(|| format!("checking shard {}", path.display()))?
        {
            bail!("shard {} already exists", path.display());
        }
        let creating = dir.join(format!(".creating-{name}.shard-{tag}.tmp"));
        let mut file = OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&creating)
            .with_context(|| format!("creating shard {}", creating.display()))?;
        if let Err(err) = publish_locked_shard(&mut file, &creating, &path, scope_digest) {
            drop(file);
            let _ = std::fs::remove_file(&creating);
            return Err(err);
        }
        Ok(Self {
            path,
            file,
            buf: Vec::with_capacity(64 << 10),
            records: 0,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn records(&self) -> usize {
        self.records
    }

    /// Appends a live record to the shard.
    pub fn append(&mut self, key: [u8; 32], payload: &[u8]) -> Result<()> {
        if payload.len() > MAX_PAYLOAD_LEN {
            bail!("shard payload too large: {} bytes", payload.len());
        }
        let crc = crc32(payload);
        let head = encode_data_head(LIVE_RECORD_MAGIC, &key, payload.len() as u32, crc);
        self.buf.clear();
        self.buf.reserve(DATA_RECORD_HEAD + payload.len());
        self.buf.extend_from_slice(&head);
        self.buf.extend_from_slice(payload);
        self.file.write_all(&self.buf)?;
        self.records += 1;
        Ok(())
    }

    /// Appends a tombstone record to the shard.
    pub fn delete(&mut self, key: [u8; 32]) -> Result<()> {
        let head = encode_data_head(TOMBSTONE_RECORD_MAGIC, &key, 0, 0);
        self.file.write_all(&head)?;
        self.records += 1;
        Ok(())
    }

    /// Syncs and closes the shard so it is ready for [`PackfileStore::open`] to merge.
    pub fn finish(self) -> Result<PathBuf> {
        self.file.sync_all()?;
        Ok(self.path)
    }
}

fn publish_locked_shard(
    file: &mut File,
    creating: &Path,
    path: &Path,
    scope_digest: [u8; 32],
) -> Result<()> {
    file.lock()
        .with_context(|| format!("locking shard {}", creating.display()))?;
    file.write_all(&encode_file_header(SHARD_MAGIC, scope_digest))?;
    file.sync_data()?;
    #[cfg(test)]
    faults::shard_unpublished(creating);
    if path
        .try_exists()
        .with_context(|| format!("checking shard {}", path.display()))?
    {
        bail!("shard {} already exists", path.display());
    }
    std::fs::rename(creating, path).with_context(|| {
        format!(
            "publishing shard {} as {}",
            creating.display(),
            path.display()
        )
    })
}

struct WriterFiles {
    generation: u64,
    dir: PathBuf,
    data: File,
    index: File,
    data_end: u64,
    index_end: u64,
    index_pending: Vec<u8>,
}

impl WriterFiles {
    fn new(
        generation: u64,
        dir: &Path,
        data: File,
        index: File,
        data_end: u64,
        index_end: u64,
    ) -> Self {
        Self {
            generation,
            dir: dir.to_path_buf(),
            data,
            index,
            data_end,
            index_end,
            index_pending: Vec::new(),
        }
    }

    fn sync(&mut self) -> io::Result<()> {
        self.data.sync_data()?;
        #[cfg(test)]
        faults::event("data-sync");
        if !self.index_pending.is_empty() {
            #[cfg(test)]
            faults::event("index-write");
            write_all_at(&self.index, &self.index_pending, self.index_end)?;
            self.index_end += self.index_pending.len() as u64;
            self.index_pending.clear();
        }
        self.index.sync_data()
    }

    fn stage_index(&mut self, records: &[u8]) -> io::Result<()> {
        self.index_pending.extend_from_slice(records);
        if self.index_pending.len() >= INDEX_COMMIT_BYTES {
            self.sync()?;
        }
        Ok(())
    }
}

fn writer_loop(shared: Arc<Shared>, mut files: WriterFiles, before_batch: Option<WriterHook>) {
    let mut data_buf: Vec<u8> = Vec::with_capacity(64 << 10);
    let mut index_buf: Vec<u8> = Vec::with_capacity(INDEX_RECORD_LEN * WRITER_BATCH_OPS);
    let mut batch: Vec<WriteOp> = Vec::with_capacity(WRITER_BATCH_OPS);

    loop {
        batch.clear();
        let mut flush_target = 0u64;
        let mut compact_req = None;
        let shutting_down;

        {
            let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
            while pending.queue.is_empty() && !pending.closed {
                pending = shared.wake.wait(pending).unwrap_or_else(|e| e.into_inner());
            }
            shutting_down = pending.closed && pending.queue.is_empty();
            let mut batch_bytes = 0usize;
            while let Some(op) = pending.queue.pop_front() {
                match op {
                    WriteOp::Flush { seq } => {
                        flush_target = flush_target.max(seq);
                        if batch.len() >= WRITER_BATCH_OPS {
                            break;
                        }
                    }
                    WriteOp::Compact { reply } => {
                        compact_req = Some(reply);
                        break;
                    }
                    WriteOp::Put {
                        seq,
                        key,
                        payload,
                        replace,
                    } => {
                        batch_bytes = batch_bytes.saturating_add(payload.len());
                        batch.push(WriteOp::Put {
                            seq,
                            key,
                            payload,
                            replace,
                        });
                        if batch.len() >= WRITER_BATCH_OPS || batch_bytes >= WRITER_BATCH_BYTES {
                            break;
                        }
                    }
                    WriteOp::Delete { seq, key } => {
                        batch.push(WriteOp::Delete { seq, key });
                        if batch.len() >= WRITER_BATCH_OPS {
                            break;
                        }
                    }
                }
            }
        }

        if shutting_down {
            if let Err(err) = files.sync() {
                tracing::warn!(error = %err, name = %shared.name, "packfile: sync at close failed");
            }
            break;
        }

        if !batch.is_empty() {
            if shared.write_failed.load(Ordering::Relaxed) {
                hold_unwritten(&shared, &batch);
            } else {
                if let Some(hook) = &before_batch {
                    (hook.0)();
                }
                apply_batch(&shared, &mut files, &batch, &mut data_buf, &mut index_buf);
            }
        }

        if flush_target > 0 {
            if let Err(err) = files.sync() {
                tracing::warn!(error = %err, name = %shared.name, "packfile: sync failed");
                shared.write_failed.store(true, Ordering::Relaxed);
            }
            let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.flushed_seq = pending.flushed_seq.max(flush_target);
            shared.flushed.notify_all();
        }

        if let Some(reply) = compact_req {
            let res = if shared.write_failed.load(Ordering::Relaxed) {
                Err(anyhow!("packfile writer is in a failed state"))
            } else {
                run_compaction(&shared, &mut files)
            };
            let _ = reply.send(res);
        }
    }
}

fn hold_unwritten(shared: &Shared, batch: &[WriteOp]) {
    let mut released_bytes = 0u64;
    let mut released_puts = 0usize;
    for op in batch {
        if let WriteOp::Put { payload, .. } = op {
            released_bytes += payload.len() as u64;
            released_puts += 1;
        }
    }
    let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.queued_bytes = pending.queued_bytes.saturating_sub(released_bytes);
    pending.queued_puts = pending.queued_puts.saturating_sub(released_puts);
    shared.space.notify_all();
}

fn apply_batch(
    shared: &Shared,
    files: &mut WriterFiles,
    batch: &[WriteOp],
    data_buf: &mut Vec<u8>,
    index_buf: &mut Vec<u8>,
) {
    data_buf.clear();
    index_buf.clear();

    let mut staged_updates: Vec<([u8; 32], Option<EntryLoc>)> = Vec::with_capacity(batch.len());
    let mut cursor = files.data_end;
    let mut released_bytes = 0u64;
    let mut released_puts = 0usize;
    let mut written_count = 0u64;

    {
        let active = shared.active.read().unwrap_or_else(|e| e.into_inner());
        let mut present: HashMap<[u8; 32], bool, BuildHasherDefault<KeyHasher>> =
            HashMap::default();
        for op in batch {
            match op {
                WriteOp::Put {
                    key,
                    payload,
                    replace,
                    ..
                } => {
                    released_bytes = released_bytes.saturating_add(payload.len() as u64);
                    released_puts += 1;
                    let exists = present
                        .get(key)
                        .copied()
                        .unwrap_or_else(|| active.index.contains_key(key));
                    if !replace && exists {
                        continue;
                    }
                    present.insert(*key, true);
                    let crc = crc32(payload);
                    let len = payload.len() as u32;
                    let head = encode_data_head(LIVE_RECORD_MAGIC, key, len, crc);
                    data_buf.extend_from_slice(&head);
                    data_buf.extend_from_slice(payload);
                    let loc = EntryLoc {
                        offset: cursor,
                        len,
                        crc,
                    };
                    let idx_rec = encode_index_record(key, cursor, len, crc);
                    index_buf.extend_from_slice(&idx_rec);
                    cursor = cursor.saturating_add(loc.record_len());
                    staged_updates.push((*key, Some(loc)));
                    written_count += 1;
                }
                WriteOp::Delete { key, .. } => {
                    present.insert(*key, false);
                    let head = encode_data_head(TOMBSTONE_RECORD_MAGIC, key, 0, 0);
                    data_buf.extend_from_slice(&head);
                    let idx_rec = encode_index_record(key, cursor, TOMBSTONE_INDEX_LEN, 0);
                    index_buf.extend_from_slice(&idx_rec);
                    cursor = cursor.saturating_add(DATA_RECORD_HEAD as u64);
                    staged_updates.push((*key, None));
                    written_count += 1;
                }
                WriteOp::Flush { .. } | WriteOp::Compact { .. } => {}
            }
        }
    }

    let io_ok = if !data_buf.is_empty() {
        #[cfg(test)]
        faults::event("data-write");
        write_all_at(&files.data, data_buf, files.data_end)
    } else {
        Ok(())
    };

    let unwritten = io_ok.is_err();
    match io_ok {
        Ok(()) => {
            if !data_buf.is_empty() {
                files.data_end = cursor;
                if let Err(err) = files.stage_index(index_buf) {
                    tracing::warn!(error = %err, name = %shared.name, "packfile: index commit failed");
                    shared.write_failed.store(true, Ordering::Relaxed);
                }
                shared
                    .written_records
                    .fetch_add(written_count, Ordering::Relaxed);
                shared
                    .written_bytes
                    .fetch_add((data_buf.len() + index_buf.len()) as u64, Ordering::Relaxed);

                let mut active = shared.active.write().unwrap_or_else(|e| e.into_inner());
                for (key, loc) in staged_updates {
                    match loc {
                        Some(loc) => {
                            active.index.insert(key, loc);
                        }
                        None => {
                            active.index.remove(&key);
                        }
                    }
                }
                active.data_end = files.data_end;
            }
        }
        Err(err) => {
            tracing::warn!(error = %err, name = %shared.name, "packfile: write failed, keeping its records in memory");
            shared.write_failed.store(true, Ordering::Relaxed);
        }
    }

    let mut pending = shared.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.queued_bytes = pending.queued_bytes.saturating_sub(released_bytes);
    pending.queued_puts = pending.queued_puts.saturating_sub(released_puts);
    let settled: &[WriteOp] = if unwritten { &[] } else { batch };
    for op in settled {
        let (key, seq) = match op {
            WriteOp::Put { seq, key, .. } | WriteOp::Delete { seq, key } => (key, *seq),
            _ => continue,
        };
        if pending.entries.get(key).is_some_and(|(s, _)| *s == seq) {
            pending.entries.remove(key);
        }
    }
    shared.space.notify_all();
}

fn run_compaction(shared: &Shared, files: &mut WriterFiles) -> Result<CompactStats> {
    files.sync()?;

    let old_data_bytes = files.data_end;
    let next_gen = files
        .generation
        .checked_add(1)
        .ok_or_else(|| anyhow!("packfile generation overflow"))?;
    let gen_dir = generation_dir(&shared.root, &shared.name, next_gen);
    if gen_dir.exists() {
        let _ = std::fs::remove_dir_all(&gen_dir);
    }
    std::fs::create_dir_all(&gen_dir)?;
    let incomplete = gen_dir.join(COMPACT_INCOMPLETE);
    let compacted = File::create(&incomplete)
        .map_err(anyhow::Error::from)
        .and_then(|_| write_compacted(shared, &gen_dir, next_gen))
        .and_then(|compacted| {
            std::fs::remove_file(&incomplete)?;
            Ok(compacted)
        });
    let (new_files, new_map, new_reader) = match compacted {
        Ok(compacted) => compacted,
        Err(err) => {
            let _ = std::fs::remove_dir_all(&gen_dir);
            return Err(err);
        }
    };
    let new_data_end = new_files.data_end;

    {
        let mut active = shared.active.write().unwrap_or_else(|e| e.into_inner());
        active.generation = next_gen;
        active.dir = gen_dir.clone();
        active.data_reader = Some(new_reader);
        active.index = new_map.clone();
        active.data_end = new_data_end;
    }

    *files = new_files;

    Ok(CompactStats {
        generation: next_gen,
        live_entries: new_map.len(),
        old_data_bytes,
        new_data_bytes: new_data_end,
        dead_bytes_reclaimed: old_data_bytes.saturating_sub(new_data_end),
    })
}

fn write_compacted(
    shared: &Shared,
    gen_dir: &Path,
    generation: u64,
) -> Result<(WriterFiles, IndexMap, Arc<File>)> {
    let (old_reader, mut live): (Arc<File>, Vec<([u8; 32], EntryLoc)>) = {
        let active = shared.active.read().unwrap_or_else(|e| e.into_inner());
        let entries = active.index.iter().map(|(&k, &v)| (k, v)).collect();
        let reader = active
            .data_reader
            .clone()
            .ok_or_else(|| anyhow!("packfile writer has no data reader"))?;
        (reader, entries)
    };
    live.sort_unstable_by_key(|(_, loc)| loc.offset);

    let new_data_path = data_file_path(gen_dir, &shared.name);
    let new_index_path = index_file_path(gen_dir, &shared.name);
    let new_data = open_rw_handle(&new_data_path)?;
    let new_index = open_rw_handle(&new_index_path)?;

    write_all_at(
        &new_data,
        &encode_file_header(DATA_MAGIC, shared.scope_digest),
        0,
    )?;

    let mut new_data_end = FILE_HEADER_LEN;
    let mut new_map = IndexMap::with_capacity_and_hasher(live.len(), Default::default());
    let mut index_out =
        Vec::with_capacity(FILE_HEADER_LEN as usize + live.len() * INDEX_RECORD_LEN);
    index_out.extend_from_slice(&encode_file_header(INDEX_MAGIC, shared.scope_digest));
    let mut copy_buf = Vec::new();

    for (key, old_loc) in &live {
        let total = DATA_RECORD_HEAD + old_loc.len as usize;
        copy_buf.resize(total, 0);
        read_all_at(&old_reader, &mut copy_buf, old_loc.offset).with_context(|| {
            format!(
                "reading the live record at {} for compaction",
                old_loc.offset
            )
        })?;
        let intact = parse_data_head(&copy_buf[..DATA_RECORD_HEAD]).is_some_and(
            |(magic, rec_key, plen, pcrc)| {
                magic == LIVE_RECORD_MAGIC
                    && &rec_key == key
                    && plen == old_loc.len
                    && pcrc == old_loc.crc
                    && crc32(&copy_buf[DATA_RECORD_HEAD..]) == old_loc.crc
            },
        );
        if !intact {
            bail!(
                "the live record at {} does not validate, compaction aborted",
                old_loc.offset
            );
        }
        #[cfg(test)]
        faults::event("data-write");
        write_all_at(&new_data, &copy_buf, new_data_end)?;
        index_out.extend_from_slice(&encode_index_record(
            key,
            new_data_end,
            old_loc.len,
            old_loc.crc,
        ));
        new_map.insert(
            *key,
            EntryLoc {
                offset: new_data_end,
                len: old_loc.len,
                crc: old_loc.crc,
            },
        );
        new_data_end = new_data_end.saturating_add(total as u64);
    }

    new_data.sync_all()?;
    #[cfg(test)]
    faults::event("data-sync");
    #[cfg(test)]
    faults::event("index-write");
    write_all_at(&new_index, &index_out, 0)?;
    new_index.sync_all()?;
    let new_index_end = index_out.len() as u64;

    if new_map.len() != live.len() {
        bail!(
            "compaction kept {} of {} live records",
            new_map.len(),
            live.len()
        );
    }
    verify_compacted_files(&new_data, &new_index, shared.scope_digest, &new_map)
        .context("packfile verify-after-compact failed")?;

    let new_reader = Arc::new(open_read_handle(&new_data_path)?);
    let files = WriterFiles::new(
        generation,
        gen_dir,
        new_data,
        new_index,
        new_data_end,
        new_index_end,
    );
    Ok((files, new_map, new_reader))
}

fn verify_compacted_files(
    data: &File,
    index: &File,
    scope_digest: [u8; 32],
    expected: &IndexMap,
) -> Result<()> {
    let mut hdr = [0u8; FILE_HEADER_LEN as usize];
    read_all_at(data, &mut hdr, 0)?;
    if hdr != encode_file_header(DATA_MAGIC, scope_digest) {
        bail!("compacted data header mismatch");
    }
    read_all_at(index, &mut hdr, 0)?;
    if hdr != encode_file_header(INDEX_MAGIC, scope_digest) {
        bail!("compacted index header mismatch");
    }

    let index_len = index.metadata()?.len();
    let expected_index_len = FILE_HEADER_LEN + (expected.len() * INDEX_RECORD_LEN) as u64;
    if index_len != expected_index_len {
        bail!("compacted index length mismatch: got {index_len}, expected {expected_index_len}");
    }

    let mut rec = [0u8; INDEX_RECORD_LEN];
    let mut buf = Vec::new();
    let mut seen = 0usize;
    let mut at = FILE_HEADER_LEN;
    while at < index_len {
        read_all_at(index, &mut rec, at)?;
        let (key, offset, len, crc) = parse_index_record(&rec)
            .ok_or_else(|| anyhow!("corrupt compacted index record at {at}"))?;
        let Some(&exp) = expected.get(&key) else {
            bail!("unexpected key in compacted index");
        };
        if exp.offset != offset || exp.len != len || exp.crc != crc {
            bail!("compacted index entry mismatch for key");
        }
        let total = DATA_RECORD_HEAD + len as usize;
        buf.resize(total, 0);
        read_all_at(data, &mut buf, offset)?;
        let (magic, rec_key, plen, pcrc) = parse_data_head(&buf[..DATA_RECORD_HEAD])
            .ok_or_else(|| anyhow!("corrupt compacted data header at {offset}"))?;
        if magic != LIVE_RECORD_MAGIC
            || rec_key != key
            || plen != len
            || pcrc != crc
            || crc32(&buf[DATA_RECORD_HEAD..]) != crc
        {
            bail!("corrupt compacted data payload at {offset}");
        }
        seen += 1;
        at += INDEX_RECORD_LEN as u64;
    }
    if seen != expected.len() {
        bail!("compacted record count mismatch");
    }
    Ok(())
}

fn acquire_lock(root: &Path, name: &str) -> Option<File> {
    let path = root.join(format!("{name}.lock"));
    let file = match OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&path)
    {
        Ok(file) => file,
        Err(err) => {
            tracing::warn!(error = %err, path = %path.display(), "packfile: lock file unavailable, opening read-only");
            return None;
        }
    };
    match file.try_lock() {
        Ok(()) => Some(file),
        Err(std::fs::TryLockError::WouldBlock) => None,
        Err(std::fs::TryLockError::Error(err)) => {
            tracing::warn!(error = %err, path = %path.display(), "packfile: lock failed, opening read-only");
            None
        }
    }
}

fn load_read_only(root: &Path, name: &str, scope_digest: [u8; 32]) -> (Active, OpenStats) {
    match find_read_only(root, name, scope_digest) {
        Ok(Some(found)) => found,
        Ok(None) => (empty_active(root), OpenStats::default()),
        Err(err) => {
            tracing::warn!(error = %err, root = %root.display(), name, "packfile: read-only open failed, serving nothing");
            (empty_active(root), OpenStats::default())
        }
    }
}

fn empty_active(root: &Path) -> Active {
    Active {
        generation: 0,
        dir: root.to_path_buf(),
        data_reader: None,
        index: IndexMap::default(),
        data_end: FILE_HEADER_LEN,
    }
}

fn find_read_only(
    root: &Path,
    name: &str,
    scope_digest: [u8; 32],
) -> io::Result<Option<(Active, OpenStats)>> {
    for (generation, dir) in list_generations(root, name)? {
        if dir.join(COMPACT_INCOMPLETE).try_exists()? {
            continue;
        }
        if let Some(found) = read_pair(&dir, name, scope_digest, generation)? {
            return Ok(Some(found));
        }
    }
    read_pair(root, name, scope_digest, 0)
}

fn read_pair(
    dir: &Path,
    name: &str,
    scope_digest: [u8; 32],
    generation: u64,
) -> io::Result<Option<(Active, OpenStats)>> {
    let data = match open_read_handle(&data_file_path(dir, name)) {
        Ok(data) => data,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err),
    };
    let data_len = data.metadata()?.len();
    if !header_matches(
        &data,
        data_len,
        &encode_file_header(DATA_MAGIC, scope_digest),
    )? {
        return Ok(None);
    }
    let loaded = open_read_handle(&index_file_path(dir, name))
        .ok()
        .and_then(|index| {
            let index_len = index.metadata().ok()?.len();
            if !header_matches(
                &index,
                index_len,
                &encode_file_header(INDEX_MAGIC, scope_digest),
            )
            .ok()?
            {
                return None;
            }
            try_load_index(&index, index_len, data_len).ok().flatten()
        });
    let mut stats = OpenStats {
        generation,
        ..Default::default()
    };
    let (mut map, from) = match loaded {
        Some((map, data_end, _)) => (map, data_end),
        None => {
            stats.rebuilt_index = true;
            (IndexMap::default(), FILE_HEADER_LEN)
        }
    };
    let data_end = scan_data(&data, from, data_len, &mut map, &mut |_| Ok(()))?;
    stats.live_entries = map.len();
    stats.data_bytes = data_end;
    let active = Active {
        generation,
        dir: dir.to_path_buf(),
        data_reader: Some(Arc::new(data)),
        index: map,
        data_end,
    };
    Ok(Some((active, stats)))
}

fn header_matches(
    file: &File,
    len: u64,
    expected: &[u8; FILE_HEADER_LEN as usize],
) -> io::Result<bool> {
    let mut found = [0u8; FILE_HEADER_LEN as usize];
    Ok(len >= FILE_HEADER_LEN && read_or_torn(file, &mut found, 0)? && &found == expected)
}

fn read_or_torn(file: &File, buf: &mut [u8], offset: u64) -> io::Result<bool> {
    match read_all_at(file, buf, offset) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(err) => Err(err),
    }
}

type Opened = (WriterFiles, IndexMap, OpenStats);

fn open_or_recover(root: &Path, name: &str, scope_digest: [u8; 32]) -> Result<Opened> {
    let gens = list_generations(root, name)
        .with_context(|| format!("listing packfile generations in {}", root.display()))?;
    remove_stale_rebuilds(root, name);
    let mut unusable = Vec::new();
    for (gen_num, gen_dir) in &gens {
        let incomplete = gen_dir
            .join(COMPACT_INCOMPLETE)
            .try_exists()
            .with_context(|| format!("checking {}", gen_dir.display()))?;
        if incomplete {
            let _ = std::fs::remove_dir_all(gen_dir);
            continue;
        }
        remove_stale_rebuilds(gen_dir, name);
        let opened = open_pair(gen_dir, name, scope_digest, *gen_num, false)
            .with_context(|| format!("opening packfile generation {}", gen_dir.display()))?;
        match opened {
            Some(opened) => {
                remove_generations(&gens, |num| num < *gen_num || unusable.contains(&num));
                let _ = std::fs::remove_file(data_file_path(root, name));
                let _ = std::fs::remove_file(index_file_path(root, name));
                return Ok(opened);
            }
            None => unusable.push(*gen_num),
        }
    }

    let opened = open_pair(root, name, scope_digest, 0, true)?.ok_or_else(|| {
        anyhow!(
            "packfile root pair in {} could not be created",
            root.display()
        )
    })?;
    remove_generations(&gens, |num| unusable.contains(&num));
    Ok(opened)
}

fn rebuild_prefix(name: &str) -> String {
    format!("{name}.index.rebuild.")
}

fn remove_stale_rebuilds(dir: &Path, name: &str) {
    let prefix = rebuild_prefix(name);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if entry
            .file_name()
            .to_str()
            .is_some_and(|n| n.starts_with(&prefix))
        {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

fn open_pair(
    dir: &Path,
    name: &str,
    scope_digest: [u8; 32],
    generation: u64,
    create_if_missing: bool,
) -> Result<Option<Opened>> {
    let data_path = data_file_path(dir, name);
    let index_path = index_file_path(dir, name);

    let data_existed = match std::fs::metadata(&data_path) {
        Ok(meta) => meta.len() > 0,
        Err(err) if err.kind() == io::ErrorKind::NotFound => false,
        Err(err) => return Err(err).with_context(|| format!("reading {}", data_path.display())),
    };
    if !create_if_missing && !data_existed {
        return Ok(None);
    }

    let data =
        open_rw_handle(&data_path).with_context(|| format!("opening {}", data_path.display()))?;

    let expected_data_hdr = encode_file_header(DATA_MAGIC, scope_digest);
    let expected_index_hdr = encode_file_header(INDEX_MAGIC, scope_digest);

    let data_len = data.metadata()?.len();
    let mut stats = OpenStats {
        generation,
        ..Default::default()
    };

    if !header_matches(&data, data_len, &expected_data_hdr)? {
        if !create_if_missing {
            return Ok(None);
        }
        stats.scope_reset = data_existed;
        let index = open_rw_handle(&index_path)?;
        data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&data, &expected_data_hdr, 0)?;
        data.sync_data()?;
        write_all_at(&index, &expected_index_hdr, 0)?;
        index.sync_data()?;
        let files = WriterFiles::new(
            generation,
            dir,
            data,
            index,
            FILE_HEADER_LEN,
            FILE_HEADER_LEN,
        );
        return Ok(Some((files, IndexMap::default(), stats)));
    }

    let index =
        open_rw_handle(&index_path).with_context(|| format!("opening {}", index_path.display()))?;
    let index_len = index.metadata()?.len();
    let loaded = if header_matches(&index, index_len, &expected_index_hdr)? {
        try_load_index(&index, index_len, data_len)?
    } else {
        None
    };
    if let Some((mut map, indexed_end, valid_index_end)) = loaded {
        if index_len > valid_index_end {
            stats.truncated_index_bytes = index_len - valid_index_end;
            index.set_len(valid_index_end)?;
        }
        if data_len > indexed_end {
            data.sync_data()?;
        }
        let mut index_end = valid_index_end;
        let data_end = scan_data(&data, indexed_end, data_len, &mut map, &mut |records| {
            write_all_at(&index, records, index_end)?;
            index_end += records.len() as u64;
            Ok(())
        })?;
        if data_len > data_end {
            stats.truncated_data_bytes = data_len - data_end;
            data.set_len(data_end)?;
        }
        let files = WriterFiles::new(generation, dir, data, index, data_end, index_end);
        return Ok(Some((files, map, stats)));
    }
    drop(index);

    stats.rebuilt_index = true;
    data.sync_data()?;
    let (map, data_end) = rebuild_index_file(dir, name, &data, data_len, scope_digest)?;
    if data_len > data_end {
        stats.truncated_data_bytes = data_len - data_end;
        data.set_len(data_end)?;
    }
    let index = open_rw_handle(&index_path)?;
    let index_end = index.metadata()?.len();
    let files = WriterFiles::new(generation, dir, data, index, data_end, index_end);
    Ok(Some((files, map, stats)))
}

fn try_load_index(
    index: &File,
    index_len: u64,
    data_len: u64,
) -> Result<Option<(IndexMap, u64, u64)>> {
    let whole = (index_len - FILE_HEADER_LEN) as usize / INDEX_RECORD_LEN;
    let mut map =
        IndexMap::with_capacity_and_hasher(whole.min(INDEX_RESERVE_LIMIT), Default::default());
    let mut max_data_end = FILE_HEADER_LEN;
    let mut valid_records = 0usize;

    let mut chunk = vec![0u8; INDEX_CHUNK_RECORDS.min(whole.max(1)) * INDEX_RECORD_LEN];
    let mut remaining = whole;
    let mut at = FILE_HEADER_LEN;
    let mut saw_bad_tail = false;

    while remaining > 0 {
        let take = remaining.min(INDEX_CHUNK_RECORDS);
        let bytes = take * INDEX_RECORD_LEN;
        read_all_at(index, &mut chunk[..bytes], at)?;
        for (i, record) in chunk[..bytes].chunks_exact(INDEX_RECORD_LEN).enumerate() {
            let parsed = parse_index_record(record);
            let Some((key, offset, len, crc)) = parsed else {
                let is_last_record = remaining == take && i + 1 == take;
                if is_last_record {
                    saw_bad_tail = true;
                    break;
                }
                return Ok(None);
            };
            if len == TOMBSTONE_INDEX_LEN {
                let rec_end = offset.saturating_add(DATA_RECORD_HEAD as u64);
                if offset < FILE_HEADER_LEN || rec_end > data_len {
                    let is_last_record = remaining == take && i + 1 == take;
                    if is_last_record {
                        saw_bad_tail = true;
                        break;
                    }
                    return Ok(None);
                }
                map.remove(&key);
                max_data_end = max_data_end.max(rec_end);
            } else {
                let loc = EntryLoc { offset, len, crc };
                let rec_end = offset.saturating_add(loc.record_len());
                if offset < FILE_HEADER_LEN || rec_end > data_len || len as usize > MAX_PAYLOAD_LEN
                {
                    let is_last_record = remaining == take && i + 1 == take;
                    if is_last_record {
                        saw_bad_tail = true;
                        break;
                    }
                    return Ok(None);
                }
                map.insert(key, loc);
                max_data_end = max_data_end.max(rec_end);
            }
            valid_records += 1;
        }
        if saw_bad_tail {
            break;
        }
        remaining -= take;
        at += bytes as u64;
    }

    let valid_index_end = FILE_HEADER_LEN + (valid_records * INDEX_RECORD_LEN) as u64;
    Ok(Some((map, max_data_end, valid_index_end)))
}

fn rebuild_index_file(
    dir: &Path,
    name: &str,
    data: &File,
    data_len: u64,
    scope_digest: [u8; 32],
) -> Result<(IndexMap, u64)> {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let temp_path = dir.join(format!(
        "{}{}.{nonce}",
        rebuild_prefix(name),
        std::process::id()
    ));
    let temp = OpenOptions::new()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&temp_path)
        .with_context(|| format!("creating {}", temp_path.display()))?;
    let built = (|| -> Result<(IndexMap, u64)> {
        write_all_at(&temp, &encode_file_header(INDEX_MAGIC, scope_digest), 0)?;
        let mut map = IndexMap::default();
        let mut index_end = FILE_HEADER_LEN;
        let data_end = scan_data(data, FILE_HEADER_LEN, data_len, &mut map, &mut |records| {
            write_all_at(&temp, records, index_end)?;
            index_end += records.len() as u64;
            Ok(())
        })?;
        temp.sync_all()?;
        Ok((map, data_end))
    })();
    drop(temp);
    let replaced = built.and_then(|built| {
        replace_file(&temp_path, &index_file_path(dir, name))?;
        Ok(built)
    });
    if replaced.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    replaced
}

fn replace_file(from: &Path, to: &Path) -> Result<()> {
    std::fs::rename(from, to)
        .with_context(|| format!("replacing {} with {}", to.display(), from.display()))
}

fn scan_data(
    data: &File,
    from: u64,
    data_len: u64,
    map: &mut IndexMap,
    index_out: &mut dyn FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<u64> {
    let mut index_buf = Vec::with_capacity(INDEX_RECORD_LEN * 256);
    let mut payload_buf = Vec::new();
    let mut head_buf = [0u8; DATA_RECORD_HEAD];
    let mut cursor = from;

    while cursor + DATA_RECORD_HEAD as u64 <= data_len {
        if !read_or_torn(data, &mut head_buf, cursor)? {
            break;
        }
        let Some((magic, key, len, crc)) = parse_data_head(&head_buf) else {
            break;
        };
        if magic == TOMBSTONE_RECORD_MAGIC {
            if len != 0 || crc != 0 {
                break;
            }
            map.remove(&key);
            index_buf.extend_from_slice(&encode_index_record(&key, cursor, TOMBSTONE_INDEX_LEN, 0));
            cursor += DATA_RECORD_HEAD as u64;
        } else if magic == LIVE_RECORD_MAGIC {
            let total = DATA_RECORD_HEAD as u64 + u64::from(len);
            if len as usize > MAX_PAYLOAD_LEN || cursor.saturating_add(total) > data_len {
                break;
            }
            payload_buf.resize(len as usize, 0);
            if !read_or_torn(data, &mut payload_buf, cursor + DATA_RECORD_HEAD as u64)? {
                break;
            }
            if crc32(&payload_buf) != crc {
                break;
            }
            map.insert(
                key,
                EntryLoc {
                    offset: cursor,
                    len,
                    crc,
                },
            );
            index_buf.extend_from_slice(&encode_index_record(&key, cursor, len, crc));
            cursor += total;
        } else {
            break;
        }

        if index_buf.len() >= INDEX_RECORD_LEN * 1024 {
            index_out(&index_buf)?;
            index_buf.clear();
        }
    }

    if !index_buf.is_empty() {
        index_out(&index_buf)?;
    }
    Ok(cursor)
}

fn merge_shards(
    root: &Path,
    name: &str,
    scope_digest: [u8; 32],
    files: &mut WriterFiles,
    map: &mut IndexMap,
    stats: &mut OpenStats,
) -> Result<()> {
    let mut shards = Vec::new();
    if let Err(err) = list_shards(root, name, &mut shards) {
        tracing::warn!(error = %err, dir = %root.display(), "packfile: shard listing failed, merging no shard");
        stats.kept_shards += shards.len().max(1);
        return Ok(());
    }
    shards.sort();

    let expected_hdr = encode_file_header(SHARD_MAGIC, scope_digest);
    let mut buffers = MergeBuffers::default();
    let mut updates = Vec::new();

    let total = shards.len();
    for (at, shard_path) in shards.into_iter().enumerate() {
        let shard = match File::open(&shard_path) {
            Ok(shard) => shard,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(err) => {
                tracing::warn!(error = %err, shard = %shard_path.display(), "packfile: shard unreadable, keeping it and every later shard");
                stats.kept_shards += total - at;
                break;
            }
        };
        if shard.try_lock().is_err() {
            stats.busy_shards += 1;
            stats.kept_shards += total - at - 1;
            break;
        }
        let mut hdr = [0u8; FILE_HEADER_LEN as usize];
        let shard_len = match shard.metadata().and_then(|meta| {
            if meta.len() >= FILE_HEADER_LEN {
                read_all_at(&shard, &mut hdr, 0)?;
            }
            Ok(meta.len())
        }) {
            Ok(len) => len,
            Err(err) => {
                tracing::warn!(error = %err, shard = %shard_path.display(), "packfile: shard unreadable, keeping it and every later shard");
                stats.kept_shards += total - at;
                break;
            }
        };
        if shard_len < FILE_HEADER_LEN || hdr != expected_hdr {
            continue;
        }

        let (data_start, index_start) = (files.data_end, files.index_end);
        updates.clear();
        match merge_shard(&shard, shard_len, files, &mut updates, &mut buffers) {
            Ok(merged) => {
                drop(shard);
                if let Err(err) = remove_shard(&shard_path) {
                    tracing::warn!(error = %err, shard = %shard_path.display(), "packfile: merged shard could not be removed, undoing its merge and keeping it and every later shard");
                    roll_back_merge(files, data_start, index_start).with_context(|| {
                        format!("rolling back the merge of {}", shard_path.display())
                    })?;
                    stats.kept_shards += total - at;
                    stats.unlink_failed = true;
                    break;
                }
                for (key, loc) in updates.drain(..) {
                    match loc {
                        Some(loc) => map.insert(key, loc),
                        None => map.remove(&key),
                    };
                }
                stats.merged_shards += 1;
                stats.merged_shard_records += merged;
            }
            Err(err) => {
                tracing::warn!(error = %err, shard = %shard_path.display(), "packfile: shard merge failed, keeping it and every later shard");
                roll_back_merge(files, data_start, index_start).with_context(|| {
                    format!("rolling back the merge of {}", shard_path.display())
                })?;
                stats.kept_shards += total - at;
                break;
            }
        }
    }

    Ok(())
}

fn list_shards(root: &Path, name: &str, shards: &mut Vec<PathBuf>) -> io::Result<()> {
    let prefix = format!("{name}.shard-");
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(s) = fname.to_str() else {
            continue;
        };
        if !s.starts_with(&prefix) || !s.ends_with(".bin") {
            continue;
        }
        #[cfg(test)]
        faults::check_listing(&entry.path())?;
        if entry.file_type()?.is_file() {
            shards.push(entry.path());
        }
    }
    Ok(())
}

fn remove_shard(path: &Path) -> io::Result<()> {
    #[cfg(test)]
    faults::check_remove(path)?;
    match std::fs::remove_file(path) {
        Err(err) if err.kind() != io::ErrorKind::NotFound => Err(err),
        _ => Ok(()),
    }
}

#[derive(Default)]
struct MergeBuffers {
    data: Vec<u8>,
    index: Vec<u8>,
    stream: Vec<u8>,
}

fn merge_shard(
    shard: &File,
    shard_len: u64,
    files: &mut WriterFiles,
    updates: &mut Vec<([u8; 32], Option<EntryLoc>)>,
    buf: &mut MergeBuffers,
) -> io::Result<usize> {
    buf.data.clear();
    buf.index.clear();
    let mut head = [0u8; DATA_RECORD_HEAD];
    let mut cursor = FILE_HEADER_LEN;
    let mut written = files.data_end;
    let mut merged = 0usize;

    while cursor + DATA_RECORD_HEAD as u64 <= shard_len {
        if !read_or_torn(shard, &mut head, cursor)? {
            break;
        }
        let Some((magic, key, len, crc)) = parse_data_head(&head) else {
            break;
        };
        let total = DATA_RECORD_HEAD + len as usize;
        let loc = if magic == TOMBSTONE_RECORD_MAGIC {
            if len != 0 || crc != 0 {
                break;
            }
            make_room(files, buf, &mut written, DATA_RECORD_HEAD)?;
            buf.index.extend_from_slice(&encode_index_record(
                &key,
                written + buf.data.len() as u64,
                TOMBSTONE_INDEX_LEN,
                0,
            ));
            buf.data.extend_from_slice(&head);
            None
        } else if magic == LIVE_RECORD_MAGIC {
            if len as usize > MAX_PAYLOAD_LEN || cursor.saturating_add(total as u64) > shard_len {
                break;
            }
            let at = if total > MERGE_CHUNK_BYTES {
                write_merged_data(files, buf, &mut written)?;
                if !stream_record(
                    shard,
                    cursor,
                    &head,
                    len,
                    crc,
                    files,
                    written,
                    &mut buf.stream,
                )? {
                    files.data.set_len(written)?;
                    break;
                }
                written += total as u64;
                written - total as u64
            } else {
                make_room(files, buf, &mut written, total)?;
                let start = buf.data.len();
                if buf.data.capacity() < start + total {
                    buf.data.reserve_exact(MERGE_CHUNK_BYTES - start);
                }
                buf.data.extend_from_slice(&head);
                buf.data.resize(start + total, 0);
                let payload = &mut buf.data[start + DATA_RECORD_HEAD..];
                if !read_or_torn(shard, payload, cursor + DATA_RECORD_HEAD as u64)?
                    || crc32(payload) != crc
                {
                    buf.data.truncate(start);
                    break;
                }
                written + start as u64
            };
            buf.index
                .extend_from_slice(&encode_index_record(&key, at, len, crc));
            Some(EntryLoc {
                offset: at,
                len,
                crc,
            })
        } else {
            break;
        };
        #[cfg(test)]
        faults::note_merge_buffers(buf.data.capacity() + buf.stream.capacity());
        updates.push((key, loc));
        cursor += total as u64;
        merged += 1;
        if buf.index.len() >= MERGE_CHUNK_BYTES {
            append_merged(files, buf, &mut written)?;
        }
    }

    append_merged(files, buf, &mut written)?;
    Ok(merged)
}

fn make_room(
    files: &WriterFiles,
    buf: &mut MergeBuffers,
    written: &mut u64,
    need: usize,
) -> io::Result<()> {
    if !buf.data.is_empty() && buf.data.len() + need > MERGE_CHUNK_BYTES {
        write_merged_data(files, buf, written)?;
    }
    Ok(())
}

fn write_merged_data(
    files: &WriterFiles,
    buf: &mut MergeBuffers,
    written: &mut u64,
) -> io::Result<()> {
    if !buf.data.is_empty() {
        #[cfg(test)]
        faults::event("data-write");
        write_all_at(&files.data, &buf.data, *written)?;
        *written += buf.data.len() as u64;
        buf.data.clear();
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stream_record(
    shard: &File,
    cursor: u64,
    head: &[u8; DATA_RECORD_HEAD],
    len: u32,
    crc: u32,
    files: &WriterFiles,
    at: u64,
    chunk: &mut Vec<u8>,
) -> io::Result<bool> {
    #[cfg(test)]
    faults::event("data-write");
    write_all_at(&files.data, head, at)?;
    chunk.resize(STREAM_CHUNK_BYTES, 0);
    let len = u64::from(len);
    let mut running = 0u32;
    let mut done = 0u64;
    while done < len {
        let take = usize::try_from(len - done)
            .map_or(STREAM_CHUNK_BYTES, |left| left.min(STREAM_CHUNK_BYTES));
        let part = &mut chunk[..take];
        if !read_or_torn(shard, part, cursor + DATA_RECORD_HEAD as u64 + done)? {
            return Ok(false);
        }
        running = extend_crc32(running, part);
        write_all_at(&files.data, part, at + DATA_RECORD_HEAD as u64 + done)?;
        done += take as u64;
    }
    Ok(running == crc)
}

fn append_merged(
    files: &mut WriterFiles,
    buf: &mut MergeBuffers,
    written: &mut u64,
) -> io::Result<()> {
    write_merged_data(files, buf, written)?;
    if !buf.index.is_empty() {
        files.data.sync_data()?;
        #[cfg(test)]
        faults::event("data-sync");
        #[cfg(test)]
        faults::event("index-write");
        write_all_at(&files.index, &buf.index, files.index_end)?;
        files.index.sync_data()?;
        files.index_end += buf.index.len() as u64;
        buf.index.clear();
    }
    files.data_end = *written;
    Ok(())
}

fn roll_back_merge(files: &mut WriterFiles, data_end: u64, index_end: u64) -> io::Result<()> {
    files.index.set_len(index_end)?;
    files.index.sync_data()?;
    files.data.set_len(data_end)?;
    files.data.sync_data()?;
    files.data_end = data_end;
    files.index_end = index_end;
    Ok(())
}

fn data_file_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.data"))
}

fn index_file_path(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.index"))
}

fn generation_dir(root: &Path, name: &str, generation: u64) -> PathBuf {
    root.join(format!("{name}-generation-{generation:016x}"))
}

fn list_generations(root: &Path, name: &str) -> io::Result<Vec<(u64, PathBuf)>> {
    let prefix = format!("{name}-generation-");
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err),
    };
    let mut out = Vec::new();
    for entry in entries {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            continue;
        }
        let fname = entry.file_name();
        let Some(hex) = fname.to_str().and_then(|n| n.strip_prefix(&prefix)) else {
            continue;
        };
        if hex.len() != 16 {
            continue;
        }
        if let Ok(num) = u64::from_str_radix(hex, 16) {
            out.push((num, entry.path()));
        }
    }
    out.sort_unstable_by_key(|(num, _)| std::cmp::Reverse(*num));
    Ok(out)
}

fn remove_generations(gens: &[(u64, PathBuf)], remove: impl Fn(u64) -> bool) {
    for (num, path) in gens {
        if remove(*num) {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

// CRC-32/ISO-HDLC, matching LMB's zlib checksum (including incremental shard reads).
// larp-pipeline has no zlib dependency. Fold eight bytes per step using tables
// computed at compile time, with the scalar recurrence for trailing bytes.
#[inline]
fn extend_crc32(previous: u32, bytes: &[u8]) -> u32 {
    const TABLE: [[u32; 256]; 8] = {
        let mut table = [[0u32; 256]; 8];
        let mut i = 0;
        while i < 256 {
            let mut crc = i as u32;
            let mut row = 0;
            while row < 8 {
                let mut bit = 0;
                while bit < 8 {
                    crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
                    bit += 1;
                }
                table[row][i] = crc;
                row += 1;
            }
            i += 1;
        }
        table
    };
    let mut crc = !previous;
    let (chunks, tail) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let [a, b, c, d, e, f, g, h] = (u64::from_le_bytes(*chunk) ^ u64::from(crc)).to_le_bytes();
        crc = TABLE[7][a as usize]
            ^ TABLE[6][b as usize]
            ^ TABLE[5][c as usize]
            ^ TABLE[4][d as usize]
            ^ TABLE[3][e as usize]
            ^ TABLE[2][f as usize]
            ^ TABLE[1][g as usize]
            ^ TABLE[0][h as usize];
    }
    for &byte in tail {
        crc = (crc >> 8) ^ TABLE[0][(crc as u8 ^ byte) as usize];
    }
    !crc
}

#[inline]
fn crc32(bytes: &[u8]) -> u32 {
    extend_crc32(0, bytes)
}

fn encode_file_header(magic: &[u8; 16], scope_digest: [u8; 32]) -> [u8; FILE_HEADER_LEN as usize] {
    let mut hdr = [0u8; FILE_HEADER_LEN as usize];
    hdr[..16].copy_from_slice(magic);
    hdr[16..20].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    hdr[20..52].copy_from_slice(&scope_digest);
    hdr
}

fn encode_data_head(
    magic: u32,
    key: &[u8; 32],
    len: u32,
    payload_crc: u32,
) -> [u8; DATA_RECORD_HEAD] {
    let mut head = [0u8; DATA_RECORD_HEAD];
    head[0..4].copy_from_slice(&magic.to_le_bytes());
    head[4..36].copy_from_slice(key);
    head[36..40].copy_from_slice(&len.to_le_bytes());
    head[40..44].copy_from_slice(&payload_crc.to_le_bytes());
    let hcrc = crc32(&head[..44]);
    head[44..48].copy_from_slice(&hcrc.to_le_bytes());
    head
}

fn parse_data_head(head: &[u8]) -> Option<(u32, [u8; 32], u32, u32)> {
    if head.len() < DATA_RECORD_HEAD {
        return None;
    }
    let stored_hcrc = u32::from_le_bytes(head[44..48].try_into().ok()?);
    if crc32(&head[..44]) != stored_hcrc {
        return None;
    }
    let magic = u32::from_le_bytes(head[0..4].try_into().ok()?);
    let key: [u8; 32] = head[4..36].try_into().ok()?;
    let len = u32::from_le_bytes(head[36..40].try_into().ok()?);
    let payload_crc = u32::from_le_bytes(head[40..44].try_into().ok()?);
    Some((magic, key, len, payload_crc))
}

fn encode_index_record(
    key: &[u8; 32],
    offset: u64,
    len: u32,
    payload_crc: u32,
) -> [u8; INDEX_RECORD_LEN] {
    let mut rec = [0u8; INDEX_RECORD_LEN];
    rec[0..32].copy_from_slice(key);
    rec[32..40].copy_from_slice(&offset.to_le_bytes());
    rec[40..44].copy_from_slice(&len.to_le_bytes());
    rec[44..48].copy_from_slice(&payload_crc.to_le_bytes());
    let own = crc32(&rec[..48]);
    rec[48..52].copy_from_slice(&own.to_le_bytes());
    rec
}

fn parse_index_record(rec: &[u8]) -> Option<([u8; 32], u64, u32, u32)> {
    if rec.len() < INDEX_RECORD_LEN {
        return None;
    }
    let own = u32::from_le_bytes(rec[48..52].try_into().ok()?);
    if crc32(&rec[..48]) != own {
        return None;
    }
    let key: [u8; 32] = rec[0..32].try_into().ok()?;
    let offset = u64::from_le_bytes(rec[32..40].try_into().ok()?);
    let len = u32::from_le_bytes(rec[40..44].try_into().ok()?);
    let payload_crc = u32::from_le_bytes(rec[44..48].try_into().ok()?);
    Some((key, offset, len, payload_crc))
}

fn open_rw_handle(path: &Path) -> io::Result<File> {
    #[cfg(test)]
    faults::check_open(path)?;
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const FILE_SHARE_DELETE: u32 = 4;
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(path)
}

fn open_read_handle(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const FILE_SHARE_DELETE: u32 = 4;
    OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .open(path)
}

fn read_all_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    #[cfg(test)]
    faults::check_read(file, offset, buf.len())?;
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "short packfile read",
                ));
            }
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &File, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    #[cfg(test)]
    faults::check_write()?;
    use std::os::windows::fs::FileExt;
    while !bytes.is_empty() {
        match file.seek_write(bytes, offset)? {
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "zero packfile write",
                ));
            }
            n => {
                bytes = &bytes[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod faults {
    use std::cell::{Cell, RefCell};
    use std::fs::File;
    use std::io;
    use std::path::{Path, PathBuf};

    thread_local! {
        static READ: Cell<Option<(Option<u64>, u64)>> = const { Cell::new(None) };
        static WRITE: Cell<bool> = const { Cell::new(false) };
        static OPEN: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
        static MERGE_PEAK: Cell<usize> = const { Cell::new(0) };
        static EVENTS: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
        static LISTING: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
        static REMOVE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
        static UNPUBLISHED: RefCell<Option<Box<dyn FnMut(&Path)>>> = const { RefCell::new(None) };
    }

    pub(super) fn fail_listing_of(path: &Path) {
        LISTING.with(|l| *l.borrow_mut() = Some(path.to_path_buf()));
    }

    pub(super) fn fail_removes_of(path: &Path) {
        REMOVE.with(|r| *r.borrow_mut() = Some(path.to_path_buf()));
    }

    pub(super) fn on_shard_unpublished(look: impl FnMut(&Path) + 'static) {
        UNPUBLISHED.with(|u| *u.borrow_mut() = Some(Box::new(look)));
    }

    pub(super) fn check_listing(path: &Path) -> io::Result<()> {
        if LISTING.with(|l| l.borrow().as_deref() == Some(path)) {
            return Err(io::Error::other("injected listing failure"));
        }
        Ok(())
    }

    pub(super) fn check_remove(path: &Path) -> io::Result<()> {
        if REMOVE.with(|r| r.borrow().as_deref() == Some(path)) {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "injected remove failure",
            ));
        }
        Ok(())
    }

    pub(super) fn shard_unpublished(creating: &Path) {
        let look = UNPUBLISHED.with(|u| u.borrow_mut().take());
        if let Some(mut look) = look {
            look(creating);
        }
    }

    pub(super) fn record_events() {
        EVENTS.with(|e| *e.borrow_mut() = Some(Vec::new()));
    }

    pub(super) fn event(what: &'static str) {
        EVENTS.with(|e| {
            if let Some(events) = e.borrow_mut().as_mut() {
                events.push(what);
            }
        });
    }

    pub(super) fn take_events() -> Vec<&'static str> {
        EVENTS.with(|e| {
            e.borrow_mut()
                .as_mut()
                .map(std::mem::take)
                .unwrap_or_default()
        })
    }

    pub(super) fn fail_reads_covering(file_len: Option<u64>, at: u64) {
        READ.with(|r| r.set(Some((file_len, at))));
    }

    pub(super) fn fail_writes() {
        WRITE.with(|w| w.set(true));
    }

    pub(super) fn fail_opens_of(path: &Path) {
        OPEN.with(|o| *o.borrow_mut() = Some(path.to_path_buf()));
    }

    pub(super) fn clear() {
        READ.with(|r| r.set(None));
        WRITE.with(|w| w.set(false));
        OPEN.with(|o| *o.borrow_mut() = None);
        MERGE_PEAK.with(|p| p.set(0));
        EVENTS.with(|e| *e.borrow_mut() = None);
        LISTING.with(|l| *l.borrow_mut() = None);
        REMOVE.with(|r| *r.borrow_mut() = None);
        UNPUBLISHED.with(|u| *u.borrow_mut() = None);
    }

    pub(super) fn check_read(file: &File, offset: u64, len: usize) -> io::Result<()> {
        let Some((file_len, at)) = READ.with(Cell::get) else {
            return Ok(());
        };
        let covers = offset <= at && at < offset + len as u64;
        let same_file = file_len.is_none_or(|want| file.metadata().is_ok_and(|m| m.len() == want));
        if covers && same_file {
            return Err(io::Error::other("injected read failure"));
        }
        Ok(())
    }

    pub(super) fn check_write() -> io::Result<()> {
        if WRITE.with(Cell::get) {
            return Err(io::Error::other("injected write failure"));
        }
        Ok(())
    }

    pub(super) fn check_open(path: &Path) -> io::Result<()> {
        if OPEN.with(|o| o.borrow().as_deref() == Some(path)) {
            return Err(io::Error::other("injected sharing violation"));
        }
        Ok(())
    }

    pub(super) fn note_merge_buffers(bytes: usize) {
        MERGE_PEAK.with(|p| p.set(p.get().max(bytes)));
    }

    pub(super) fn merge_peak() -> usize {
        MERGE_PEAK.with(Cell::get)
    }
}

#[cfg(test)]
mod tests;
