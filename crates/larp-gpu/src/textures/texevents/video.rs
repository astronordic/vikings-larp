//! Video frames uploaded through a pool of their own.

use super::*;

/// The first copies of the textures placed at `addresses`, which a drain before
/// could not make, are sent. The slots that wait for them are held ([`due`]); a
/// staged view that read null meanwhile is made again at its next use.
pub(crate) fn filled(addresses: impl IntoIterator<Item = u64>) {
    addresses.into_iter().for_each(told);
}

/// `len` bytes of the upload memory the registry's copies are cut from: the
/// buffer, the offset in it, where the CPU writes them (`crate::mips`).
pub(crate) fn upload_memory(len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    upload_then(len, |_| true, |_, cut| cut)
}

/// The memory `[start, start + len)` holds no texture any more: the entries
/// starting there leave the registry, their queued uploads are dropped,
/// and the slots showing textures of the range show released textures from
/// here on ([`linger`], from the next drain). The entries removed.
pub(super) fn release(start: u64, len: u64, why: usize) -> u64 {
    if len == 0 {
        return 0;
    }
    add(why, 1);
    let end = start.saturating_add(len);
    with_objects(|o| o.release_range(start, end));
    // The staged views' entries of every view written of the range end,
    // whether or not the registry has an entry there.
    crate::descriptor::stage::left(start, end);
    // A final upload-buffer release can enter the driver. Hold the
    // cancelled buffers until both registry and queue are unlocked.
    let mut retired = Vec::new();
    with_registry(|r| {
        let gone: Vec<u64> = r.entries.range(start..end).map(|(a, _)| *a).collect();
        for a in &gone {
            r.remove_entry(*a);
            told(*a);
        }
        add(REMOVED, gone.len() as u64);
        if r.entries.range(..start).next_back().is_some_and(|(a, e)| e.shape.meets(*a, start, end)) {
            add(OVERLAP_LEFT, 1);
        }
        let addresses: Vec<u64> = r.by_address.range(start..end).map(|(a, _)| *a).collect();
        let mut unbind = Vec::new();
        for a in addresses {
            for (handle, hosted) in r.by_address.remove(&a).unwrap_or_default() {
                // Still SHOWN: no membership change during the handover.
                if let Some(shown) = r.by_handle.remove(&handle) {
                    r.lingering.insert(handle, (shown, hosted.clone()));
                    r.publish_slot(handle);
                }
                unbind.push((handle, hosted));
            }
        }
        with_queue(|q| {
            // Before the memory goes: a read of it that has not ended is
            // thrown away (`read_late`), and none starts.
            let mut freed = 0;
            for p in q.uploads.iter().filter(|p| (start..end).contains(&p.late.address)) {
                if let Some(bytes) = p.late.discard(&mut retired) {
                    freed += bytes;
                    add(DROPPED, 1);
                }
            }
            q.bytes = q.bytes.saturating_sub(freed);
            q.unbind.extend(unbind);
        });
        gone.len() as u64
    })
}

/// A write of the layer's own into title memory `[at, at + len)`
/// (`crate::watch::writing`): an entry whose range it meets is counted and
/// uploaded again at the next drain. `at` may be the pager's CPU window.
pub(crate) fn ours(at: usize, len: usize) {
    ours_read_by(at, len, false);
}

/// A completed DirectStorage fill of title memory `[at, at + len)`
/// (including a partial write on failure): as [`ours`], but its bytes are
/// in, so the texture threads may detile them ahead of the drain
/// (`LARP_TEXEVENTS_OURS_ASYNC`, default on).
pub fn storage_wrote(at: usize, len: usize) {
    crate::watch::storage_wrote(at, len);
}

/// Whether a completed storage write's textures are detiled by the texture
/// threads (`LARP_TEXEVENTS_OURS_ASYNC`, default on; after larp-more-better
/// v0.6.3, GPL-3.0-or-later). Off: only the drain reads them, at the next
/// submission, on the submitting thread.
pub(crate) fn ours_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXEVENTS_OURS_ASYNC", "detile completed storage writes on the texture threads")
}

/// [`ours`]; `background`: the write is complete (no reader can see it half
/// done), so either reader may take it ([`ReadBy::Either`]).
pub(crate) fn ours_read_by(at: usize, len: usize, background: bool) {
    if len == 0 {
        return;
    }
    for from in [Some(at), crate::streamed::alias(at)].into_iter().flatten() {
        let (start, end) = (from as u64, (from as u64).saturating_add(len as u64));
        with_registry(|r| {
            let hit = r.meeting(start, end);
            if hit.is_empty() {
                return;
            }
            let shards = texture_shards();
            with_queue(|q| {
                for a in hit {
                    let Some(e) = r.entries.get(&a) else { continue };
                    add(OWN_WRITES, 1);
                    // Followed until the entry has a later event or leaves.
                    #[cfg(feature = "diagnostics")]
                    follow(
                        OWN_WRITE,
                        (a, e.serial),
                        None,
                        crate::frame::current(),
                        format!("write {start:#x}+{:#x}", end - start),
                    );
                    let read_by = if background { ReadBy::Either } else { ReadBy::DrainOnly };
                    let late = Late::new(e.hosted.clone(), e.shape.clone(), a, read_by);
                    q.enqueue(late, crate::frame::current(), shards);
                }
            });
        });
    }
}

// The Bink staging pool (`LARP_BINK_POOL`, default on; after
// larp-more-better v0.6.3, GPL-3.0-or-later).
//
// Video planes (512x512 looping billboards, 1080p movies) are written back
// whole every decoded frame. Cut from the shared upload arenas they churn
// 32 MiB arenas under the queue lock with every other texture event; here
// each plane takes a buffer of its own from a small pool of power-of-two
// buckets, reused once the submission that copied from it has finished.
// A buffer is busy from its take until [`take_objects`] hands its upload to
// a submission (stamped with the next submission's number) and that
// submission is finished ([`crate::host::finished`]).

pub(super) const VIDEO_POOL_MIN_BUCKET: u64 = 64 << 10;
pub(super) const VIDEO_POOL_MAX_BUCKET: u64 = 4 << 20;
pub(super) const VIDEO_POOL_MAX_ENTRIES: usize = 32;
pub(super) const VIDEO_POOL_MAX_BYTES: u64 = 24 << 20;

pub(super) fn parse_bink_pool(raw: Option<&str>) -> bool {
    !matches!(raw.map(str::trim), Some("0" | "off" | "OFF" | "false" | "FALSE" | "no" | "NO"))
}

pub(super) fn bink_pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_bink_pool(std::env::var("LARP_BINK_POOL").ok().as_deref());
        if !on {
            tracing::info!("texture events: the video planes' staging pool is off (LARP_BINK_POOL=0)");
        }
        on
    })
}

/// The pool bucket for a plane of `size` bytes; `None` past the largest.
pub(super) fn video_pool_bucket(size: u64) -> Option<u64> {
    if size == 0 || size > VIDEO_POOL_MAX_BUCKET {
        return None;
    }
    Some(size.max(VIDEO_POOL_MIN_BUCKET).next_power_of_two())
}

/// One pooled buffer: its bucket, what it holds (an upload buffer and its
/// mapping), and until when it is busy: `None` while its upload waits for a
/// submission, `Some(n)` until submission `n` is finished.
pub(super) struct StagingEntry<T> {
    pub(super) cap: u64,
    pub(super) buf: T,
    pub(super) busy_until: Option<u64>,
}

/// The pool's entries, bounded in count and bytes; only idle entries are
/// evicted.
pub(super) struct StagingPool<T> {
    pub(super) entries: Vec<StagingEntry<T>>,
    pub(super) total_bytes: u64,
    pub(super) max_entries: usize,
    pub(super) max_bytes: u64,
}

impl<T> StagingPool<T> {
    pub(super) const fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self { entries: Vec::new(), total_bytes: 0, max_entries, max_bytes }
    }

    pub(super) fn idle(entry: &StagingEntry<T>, finished: u64) -> bool {
        entry.busy_until.is_some_and(|n| n <= finished)
    }

    /// An idle buffer of `bucket`, marked busy.
    pub(super) fn try_acquire(&mut self, bucket: u64, finished: u64) -> Option<&T> {
        let entry = self.entries.iter_mut().find(|e| e.cap == bucket && Self::idle(e, finished))?;
        entry.busy_until = None;
        Some(&entry.buf)
    }

    /// Adds a new busy buffer, evicting idle ones to stay in the bounds;
    /// false (not pooled) when busy ones fill them.
    pub(super) fn insert(&mut self, cap: u64, buf: T, finished: u64) -> bool {
        let mut i = 0;
        while i < self.entries.len()
            && (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(cap) > self.max_bytes)
        {
            if Self::idle(&self.entries[i], finished) {
                let removed = self.entries.swap_remove(i);
                self.total_bytes = self.total_bytes.saturating_sub(removed.cap);
            } else {
                i += 1;
            }
        }
        if self.entries.len() < self.max_entries && self.total_bytes.saturating_add(cap) <= self.max_bytes {
            self.total_bytes += cap;
            self.entries.push(StagingEntry { cap, buf, busy_until: None });
            return true;
        }
        false
    }

    /// The entries `is` names, still waiting, are busy until `until`.
    pub(super) fn sent(&mut self, mut is: impl FnMut(&T) -> bool, until: u64) {
        for e in &mut self.entries {
            if e.busy_until.is_none() && is(&e.buf) {
                e.busy_until = Some(until);
            }
        }
    }
}

/// A pooled upload buffer and its persistent mapping.
pub(super) struct VideoStaging {
    pub(super) buffer: ID3D12Resource,
    pub(super) data: *mut u8,
}
// SAFETY: D3D12 resources are free-threaded; the mapping is written only by
// the thread that took the buffer while it is busy.
unsafe impl Send for VideoStaging {}

pub(super) static VIDEO_STAGING: Mutex<StagingPool<VideoStaging>> =
    Mutex::new(StagingPool::new(VIDEO_POOL_MAX_ENTRIES, VIDEO_POOL_MAX_BYTES));
/// Planes served from the pool and those that made a buffer, since the start.
pub(super) static VIDEO_POOL_HITS: AtomicU64 = AtomicU64::new(0);
pub(super) static VIDEO_POOL_MISSES: AtomicU64 = AtomicU64::new(0);

/// Staging for a video plane of `size` bytes from the pool, or a new pooled
/// buffer; `None` (the arena's turn) past the largest bucket or with no
/// device.
pub(super) fn take_video_staging(size: u64) -> Option<Cut> {
    let bucket = video_pool_bucket(size)?;
    let finished = crate::host::finished();
    {
        let mut pool = lock(&VIDEO_STAGING);
        if let Some(s) = pool.try_acquire(bucket, finished) {
            VIDEO_POOL_HITS.fetch_add(1, Relaxed);
            return Some((s.buffer.clone(), 0, s.data));
        }
    }
    let host = crate::host::host()?;
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bucket)?;
    if data.is_null() {
        return None;
    }
    crate::host::name(&buffer, || "texture events' video plane staging".into());
    VIDEO_POOL_MISSES.fetch_add(1, Relaxed);
    // Not pooled when busy buffers fill the bounds: then it is used once.
    lock(&VIDEO_STAGING).insert(bucket, VideoStaging { buffer: buffer.clone(), data }, finished);
    Some((buffer, 0, data))
}

/// A taken buffer whose plane was not uploaded after all: idle at once.
pub(super) fn video_staging_unused(buffer: &ID3D12Resource) {
    use windows::core::Interface;
    let mut pool = lock(&VIDEO_STAGING);
    pool.sent(|s| s.buffer.as_raw() == buffer.as_raw(), 0);
}

/// The uploads [`take_objects`] hands to the submission being made: pooled
/// buffers among them are busy until it (at most the next one started) is
/// finished.
pub(super) fn video_staging_sent<'a>(buffers: impl Iterator<Item = &'a ID3D12Resource>) {
    use windows::core::Interface;
    let mut pool = lock(&VIDEO_STAGING);
    if pool.entries.iter().all(|e| e.busy_until.is_some()) {
        return;
    }
    let raws: Vec<_> = buffers.map(|b| b.as_raw()).collect();
    let until = crate::host::started() + 1;
    pool.sent(|s| raws.contains(&s.buffer.as_raw()), until);
}

/// Why the video write-back did nothing (`tex_bink_writeback_frame_planes`,
/// read by the front end's detour after the function ran).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoSkip {
    /// The player has no plane textures of its own (byte player+408 is not
    /// 0): it decodes nothing and no texture is drawn.
    NoTextures,
    /// The player is not playing (byte player+452 is not 9): no frame is
    /// decoded.
    NotPlaying,
    /// The set index (player+108) is past the sets a player has.
    SetIndex,
}

/// The write-back did nothing, and why (counted).
pub fn video_skipped(why: VideoSkip) {
    add(
        match why {
            VideoSkip::NoTextures => VIDEO_SKIP_NO_TEXTURES,
            VideoSkip::NotPlaying => VIDEO_SKIP_NOT_PLAYING,
            VideoSkip::SetIndex => VIDEO_SKIP_SET,
        },
        1,
    );
}

/// An upload into a title texture object's host copy, which the lists'
/// state tracking moves ([`take_objects`]).
pub(crate) struct ObjectUpload {
    pub(crate) host: Arc<crate::resource::HostTexture>,
    /// The upload memory, and per subresource the footprint of its bytes
    /// in it.
    pub(crate) buffer: ID3D12Resource,
    pub(crate) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for ObjectUpload {}

/// What last filled the host copies of the textures at an address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) enum Fill {
    /// A host copy was made, filled from what the memory holds (what the
    /// texture's last event left there).
    #[default]
    Made,
    /// The resource whose last Unmap closed locks that may have written.
    Unmap(usize),
    /// The video write-back of plane `plane` (Y, cR, cB, A, H) of set `set`.
    Video { plane: u32, set: u32 },
}

/// The texture memory at an address, by its window-B address: what its last
/// event read.
#[derive(Default)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) struct Filled {
    // The title object that supplied this event. Placed views share
    // the bytes, and an older object may outlive reuse of its address.
    pub(super) owner: usize,
    pub(super) fill: Fill,
    /// Whether an event of the title's (an Unmap after a write, a video
    /// write-back) has filled the memory: only then does a host copy made
    /// later take its contents from it and count as fed.
    pub(super) told: bool,
    /// The first title level the last event showed (0: all), and the pieces
    /// of the memory that hold its levels ([`runs`]; none: all `size`).
    pub(super) from: u32,
    pub(super) runs: Vec<(u64, u64)>,
    /// Events at the address so far.
    pub(super) events: u64,
    /// The bytes the last event's textures take (the runs lie in them),
    /// the hash of the runs read (with the check), its frame, and the frame
    /// of the last check at a use.
    pub(super) size: usize,
    pub(super) hash: Option<blake3::Hash>,
    pub(super) frame: u64,
    pub(super) checked: u64,
}

/// How a title texture is detiled into its host copy: for the host copy it
/// was worked out for.
pub(super) struct Fed {
    pub(super) host: std::sync::Weak<crate::resource::HostTexture>,
    pub(super) layout: larp_formats::texture::Layout,
    /// By the first level uploaded (0: all).
    pub(super) footprints: Vec<(u32, Arc<Footprints>)>,
}

/// A title texture's lock pairing: the frames of the Maps open (oldest
/// first; an Unmap closes the newest), and whether a lock among them may
/// have written.
#[derive(Default)]
pub(super) struct Open {
    pub(super) maps: Vec<u64>,
    pub(super) written: bool,
    /// A lock among them stated a mode that may write (an Unmap with no
    /// mode is taken as a write for a texture the title fills only).
    pub(super) stated: bool,
}

impl Open {
    /// Whether a Map open now is recent: not one kept by its title.
    pub(super) fn recent(&self, frame: u64) -> bool {
        self.maps.last().is_some_and(|&f| f + KEPT_OPEN >= frame)
    }
}

/// Frames after which a Map still open is taken for one its title keeps
/// (a pointer kept for reading; not read in the title): an Unmap after a
/// write whose remaining open Maps are all older is then the event
/// although they stay open (counted).
pub(super) const KEPT_OPEN: u64 = 2;
