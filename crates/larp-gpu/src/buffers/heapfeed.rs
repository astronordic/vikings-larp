//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its whole range goes up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread, and a copy of them into the card buffer is queued.
//! Before each host submission, `Host::heap_send` sends the copies queued
//! so far in one drain, via graphics scatter (`LARP_HEAP_SCATTER`) or the
//! copy queue (`Host::copy_send`), and orders the submission behind them
//! (`Host::behind_copies`). Nothing comes back from the card
//! and only known CPU snapshots are compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! The feed's lock protects what the feed holds; upload memory is made with
//! no lock held, since every submission takes the lock, and the range it
//! was made for is worked out again under the lock before it is cut
//! (`Feed`).
//!
//! Diagnostics builds, `LARP_HEAP_CHECK=1`: the feed keeps a model in
//! the PC's memory of every byte it queued, the first fill's included, and
//! at each flip ([`flipped`]) compares title memory with it over the heap's
//! range but the transient pool ([`transient_pool`]), whose pages of
//! contexts still recording differ rightly. A difference is a CPU write no
//! announcement carried; one in the card's own ranges is a CPU write where
//! the design has the CPU write nothing. And at each list's submission
//! ([`Reads`]) it compares title memory with the model over the ranges of
//! the heap the list's binds read, the transient pool's included: a
//! difference there is bytes a list is sent to read that had not gone up
//! as they are, announced after the list or written after their
//! announcement.
//!
//! Such a difference is one of three things, which the submission alone
//! cannot tell apart: bytes the title wrote for the list's frame and
//! announced only after the submission (the card is stale for the list);
//! bytes inside a wide view that no shader of the list reads; bytes the
//! title already wrote for a later frame, or a list submitted late (a part
//! a queue held behind a wait). So each differing range is said with the
//! list's host queue, whether it is a released part, how many frame-heap
//! flips lie between the recording of its binds and its submission, the
//! program whose bind asked and the runs of differing bytes in it (where in
//! a view they lie); and it is followed ([`Follow`]) to the announcements
//! that cover its runs afterwards: which announcement, before the list's
//! flight landed or by which flip, and whether it carried the bytes the
//! list was sent beside, or never within [`FOLLOW_FLIPS`] flips.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{CopyClass, CopyUp};
use crate::shadow::Shadow;
mod fastcopy;
mod keep;
mod known;
pub(crate) mod lend;
use crate::staging::{Piece, Staging};
use keep::{Made, Want};

/// `LARP_HEAP_DIRECT`: write announcements in place on supported hosts.
mod direct;

mod coalesce;
mod feed;
mod shards;
mod writers;
mod fill;
mod check;
mod send;

pub(crate) use coalesce::*;
pub use feed::*;
use shards::*;
use writers::*;
pub use fill::*;
pub(crate) use check::*;
pub(crate) use send::*;

// Most announcements cover a single range. Spill only when the card's
// own ranges split a write into more than four pieces.
type InPlace = smallvec::SmallVec<[(usize, *mut u8, usize); 4]>;

/// `LARP_HEAP_DIRECT`: whether the fed heap is asked for in card memory the
/// CPU maps ([`direct`]).
pub(crate) fn direct_wanted() -> bool {
    direct::wanted()
}

/// Whether the fed heap may be made in card memory the CPU maps
/// ([`direct::mapped_heap_allowed`]).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    direct::mapped_heap_allowed(upload_heaps)
}

/// A requested mapping must track submissions before its first fill too:
/// the execute guard always advances, even when there is no heap yet.
/// Once the heap is published we know whether mapping succeeded.
fn track_heap_cuts(requested: bool, heap: &OnceLock<Arc<Shadow>>) -> bool {
    requested && heap.get().is_none_or(|shadow| shadow.fed_mapping().is_some())
}

/// `Host::submit`, under the submission lock, right after its last take of
/// the queued copies ([`send`]) and of the buffer objects' uploads
/// (`crate::shadow::owned_sends`): host submission `number` is cut, and a
/// write in place decided from here on is first seen by the next one; waits
/// for the bytes of those decided before ([`direct`]).
/// Nothing with `LARP_HEAP_DIRECT` and `LARP_OBJECT_DIRECT` off (two loads).
pub(crate) fn cut(number: u64) {
    let heap = track_heap_cuts(direct::wanted(), &FED);
    let obj = crate::bufobj::direct_wanted();
    if !heap && !obj {
        return;
    }
    // The heap's cut, under the feed's lock while heap-direct writes are
    // decided there (without them the numbering alone still moves, as
    // before, since object-direct stamps read it).
    let epoch = if heap {
        let mut guard = feed();
        // A snapshot that missed the last drain has a new potential
        // reader. Require the entire cut to retire before replaying it.
        guard.protected_prefix = guard.scratch.len();
        direct::cut_locked(number)
    } else {
        direct::cut_locked(number)
    };
    // P2: a second epoch bump serialized against object-direct closes (under
    // `OWNED_SENDS`), so the waits below cannot miss one in flight.
    let obj_epoch = if obj { Some(crate::shadow::cut_objdirect_epoch()) } else { None };
    let mut since = direct::wait_sharded();
    since = since.or(direct::wait_written(epoch));
    if let Some(obj_epoch) = obj_epoch {
        since = since.or(direct::wait_written(obj_epoch));
    }
    if let Some(since) = since {
        waited(since.elapsed());
    }
}

/// A submission waited so long for title threads' writes.
fn waited(time: std::time::Duration) {
    crate::host::note_hitch_us(crate::host::HITCH_HEAPFEED, time.as_micros() as u64);
    lend::waited(time);
}

/// Submission `number`'s lists were handed to the card (`Host::submit`,
/// right after `send_groups` / `send_lists`, on every path past [`cut`]
/// via a guard): closes the post-cut window ([`direct`]).
pub(crate) fn executed(number: u64) {
    direct::executed(number);
    // The submission lock excludes a drain here. Include every snapshot
    // taken before or during this cut, even on a different shard.
    if direct::in_use() && direct::sharded() {
        PROTECTED_SEQ.store(SEQ.0.load(Ordering::Acquire), Ordering::Release);
    }
}

/// Whether a cut submission has not been handed to the card yet: writes in
/// place must fall back to their queued copies meanwhile ([`direct`]).
pub(crate) fn post_cut() -> bool {
    direct::post_cut()
}

/// The cut's second epoch bump for object-direct closes
/// (`crate::shadow`, which holds `OWNED_SENDS` across it).
pub(crate) fn bump_direct_epoch() -> u64 {
    direct::bump_epoch_locked()
}

/// An object-direct close enters the shared write epoch: `n` writes decided
/// (call with `OWNED_SENDS` held, before dropping it).
pub(crate) fn direct_write_enter(n: usize) -> u64 {
    direct::writing(n)
}

/// The `n` writes of `epoch` entered by [`direct_write_enter`] have landed.
pub(crate) fn direct_write_done(epoch: u64, n: usize) {
    direct::written(epoch, n)
}

/// The newest host submission past its cut ([`cut`]): a write in place now
/// is first seen by the next one.
pub(crate) fn direct_cut() -> u64 {
    direct::cut_now()
}

/// GPU completion for mapped stores only. CPU retirement still uses host::finished.
pub(crate) fn direct_finished() -> u64 {
    direct::finished()
}

/// The rule of a write in place ([`direct`]), for the buffer objects'
/// (`crate::shadow`, `LARP_OBJECT_DIRECT`): marks `copy` and `direct`
/// against the submissions finished and cut.
pub(crate) fn direct_may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    direct::may_write(copy, direct, finished, cut)
}

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

#[cfg(feature = "diagnostics")]
impl Event {
    /// The announcement in words, for the check's lines.
    fn words(self) -> &'static str {
        match self {
            Event::WriteBack => "a cache write-back",
            Event::Flip => "the frame heaps' flip",
            Event::TransientRelease => "a transient release",
            Event::TransientKick => "a transient kick",
            Event::TransientRetired => "a retired transient page at an enqueue",
            Event::Material => "the material constants",
            Event::RecordPool => "the record pool",
            Event::InstanceLists => "a view's instance lists",
            Event::Layer => "a write of ours",
        }
    }
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/larp` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A named part of the heap's title memory, `[from, to)`, for the check's
/// report ([`regions`]).
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub name: &'static str,
    pub from: usize,
    pub to: usize,
}

/// Each sharded chunk owns one resource reference in send's pieces vector.
/// Indices survive reallocation and sorting the queue across conflict epochs.
enum Upload {
    Direct { buffer: ID3D12Resource, data: usize },
    Chunk(usize),
}

impl Upload {
    fn buffer<'a>(&'a self, chunks: &'a [Piece]) -> &'a ID3D12Resource {
        match self {
            Self::Direct { buffer, .. } => buffer,
            Self::Chunk(i) => &chunks[*i].buffer,
        }
    }
}

/// A copy queued: `len` bytes from `offset` of upload buffer `source` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
struct Queued {
    /// Its place among all copies queued, whichever shard queued it
    /// ([`SEQ`]): the last sequence number of a contiguous run.
    seq: u64,
    source: Upload,
    offset: u64,
    arena: Option<usize>,
    at: u64,
    len: u64,
    /// Number of staging cuts this copy holds.
    pieces: u32,
    /// Mapped bytes available through the end of the last cut's padding.
    room: u64,
}

impl Queued {
    /// Extend only across adjacent cuts of the same mapped arena. Keep
    /// one retirement per cut, including the last cut's padding in room.
    fn extend_cut(&mut self, piece: &Piece, at: u64, len: u64, room: u64) -> bool {
        if !matches!(&self.source, Upload::Direct { buffer, .. } if *buffer == piece.buffer) {
            return false;
        }
        let Some(merged) = can_coalesce_span(
            self.arena, self.offset, self.at, self.len, self.pieces, piece.arena, piece.offset, at, len,
        ) else {
            return false;
        };
        self.room = self.len + room;
        self.len = merged;
        self.pieces += 1;
        true
    }
}

/// A later upload can update the last staged snapshot in place if it
/// starts inside it or directly after it and fits its arena reservation
/// (`Staging::cut` rounds arena pieces to 16 bytes). A gap would copy
/// unannounced bytes over the card's data.
fn staged_offset(at: u64, len: u64, room: u64, next: u64, bytes: u64) -> Option<u64> {
    let offset = next.checked_sub(at)?;
    (offset <= len && bytes <= room - offset).then_some(offset)
}

/// Extending into staging padding bypasses push_queued. Protect the new
/// tail too, since its destination can be in the next stripe.
fn extend_staged(
    at: u64,
    len: &mut u64,
    room: u64,
    next: u64,
    bytes: u64,
    mark: impl FnOnce(usize, usize),
) -> Option<u64> {
    let offset = staged_offset(at, *len, room, next, bytes)?;
    let end = offset + bytes;
    if end > *len {
        mark((at + *len) as usize, (at + end) as usize);
        *len = end;
    }
    Some(offset)
}

/// The card buffer and what it is of.
struct Heap {
    /// Title memory `[start, end)`: the heap's title buffer.
    start: usize,
    end: usize,
    /// Its copy, the fed heap (`Shadow::fed`), which holds the card buffer.
    shadow: Arc<Shadow>,
}

#[cfg(test)]
mod shard_inflight_tests {
    use super::*;

    #[test]
    fn sixteen_padded_in_flight_shards_by_default_eight_without() {
        assert_eq!(shard_count(true), 16);
        assert_eq!(shard_count(false), 8);
        assert!(shard_count(true) <= MAX_SHARDS && SHARD_WRITING.len() >= shard_count(true));
        // One shard's counters never share a cache line with another's.
        assert!(std::mem::align_of::<ShardWriting>() >= 64);
        assert!(std::mem::size_of::<ShardWriting>() >= 64);
        let a = std::ptr::from_ref(&SHARD_WRITING[0]) as usize;
        let b = std::ptr::from_ref(&SHARD_WRITING[1]) as usize;
        assert!(b - a >= 64);
        // The batch mask has a bit for every shard.
        assert!(shard_count(true) <= u32::BITS as usize);
    }

    #[test]
    fn sixteen_threads_take_sixteen_distinct_shards() {
        let counters: Vec<std::sync::atomic::AtomicUsize> =
            (0..shard_count(true)).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        // The assignment rule of `my_shard`: round robin at first use.
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..shard_count(true) {
                s.spawn(|| {
                    let mine = next.fetch_add(1, Ordering::Relaxed) % shard_count(true);
                    counters[mine].fetch_add(1, Ordering::Relaxed);
                });
            }
        });
        assert!(counters.iter().all(|c| c.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn local_counts_reach_the_shared_line_when_flushed() {
        let local = LocalCounts {
            counts: [const { std::cell::Cell::new(0) }; 2 * EVENTS + 6],
            adds: std::cell::Cell::new(17),
        };
        local.counts[FAULTED].set(3);
        let before = COUNTS[FAULTED].load(Ordering::Relaxed);
        flush_local_counts(&local);
        assert!(COUNTS[FAULTED].load(Ordering::Relaxed) >= before + 3);
        assert_eq!(local.counts[FAULTED].get(), 0);
        assert_eq!(local.adds.get(), 0);
        // A thread's counts are all in the shared line at its 256th.
        std::thread::spawn(|| {
            let before = COUNTS[DROPPED + 1].load(Ordering::Relaxed);
            for _ in 0..LOCAL_COUNT_FLUSH {
                count(DROPPED + 1, 1);
            }
            assert!(COUNTS[DROPPED + 1].load(Ordering::Relaxed) >= before + u64::from(LOCAL_COUNT_FLUSH));
            LOCAL_COUNTS.with(|l| assert_eq!(l.counts[DROPPED + 1].get(), 0));
        })
        .join()
        .unwrap();
    }
}

#[cfg(test)]
mod recovery_tests;

#[cfg(test)]
mod staged_tests {
    use super::staged_offset;

    #[test]
    fn last_staged_upload_absorbs_overwrites_and_adjacent_bytes_without_crossing_gaps() {
        assert_eq!(staged_offset(100, 23, 32, 105, 4), Some(5));
        assert_eq!(staged_offset(100, 23, 32, 118, 14), Some(18));
        assert_eq!(staged_offset(100, 23, 32, 123, 9), Some(23));
        assert_eq!(staged_offset(100, 23, 32, 124, 1), None);
        assert_eq!(staged_offset(100, 23, 32, 123, 10), None);
        assert_eq!(staged_offset(100, 23, 32, 99, 8), None);
        assert_eq!(staged_offset(100, 23, 23, 123, 1), None);
        assert_eq!(staged_offset(100, 23, 23, 120, 3), Some(20));
    }
}

#[cfg(test)]
mod coalesce_tests;

#[cfg(test)]
mod tests;
