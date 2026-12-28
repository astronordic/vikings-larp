//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! Root views of the engine's size are taken exactly that far, whole
//! (`crate::rootsize`, `Shadow::take_exact`).
//! The rules about ranges shaders write are the same there.
//!
//! The copy-back of what shaders wrote runs on a thread of its own (the
//! relay), beside the submitting thread and outside the submission lock;
//! `crate::host::late` says what it does (it is off in the timing run;
//! what follows is not). So a copy keeps:
//!
//! - the ranges shaders may be writing are counted per submission
//!   ([`Pending`]): a range two flights declared stays closed to refreshes
//!   until both have been copied back;
//! - the merge of what the card wrote never stores into memory the card
//!   may be writing ([`merge_piece`]): what it learns goes into title
//!   memory and into the copy's reference (the snapshot, or the CPU's side
//!   of a copy in the card's memory), under that reference's lock. Into
//!   title memory it stores only the bytes the card changed: the title's
//!   threads may be writing the bytes between them ([`store_runs`]);
//! - what goes up to a copy in the card's memory is numbered
//!   ([`card_dirty`]), so that a merge can tell the title's bytes the card
//!   had not received from bytes the card wrote.
//!
//! The table of title buffers' lock, and the lock of the uploads waiting
//! ([`first_sends`]), protect what they hold; a host call that makes memory
//! is made with no such lock held, since the frame's threads wait for
//! them, and its result is stored under the lock with the entry looked up
//! again ([`lookup`], [`owned_upload`], `crate::staging`).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ID3D12Heap, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::heapfeed::lend;
use crate::host::{HostList, host};

/// `LARP_OBJECT_DIRECT` (default on): buffer objects written in place.
mod objdirect;

/// `LARP_SHADOW_RADIX` (default on): the lock-free 2-level 64 KiB direct
/// radix page table mirroring [`BUFFERS`] ([`RADIX`]). Adapted from
/// larp-more-better v0.7.0 (GPL-3.0-or-later). Readers use
/// `lookup_with_tls`; tests compare it with `holding_locked`.
mod radix;

/// `LARP_OBJECT_DIRECT`'s line with the frame line, when in use.
pub(crate) fn object_direct_line(frames: f64) {
    objdirect::line(frames);
    OWNED_WRITERS.line(frames);
}

/// Diagnostics, `LARP_OBJECT_DIRECT`: at a submission, the next copies
/// written in place re-checked (never read back over PCIe).
#[cfg(feature = "diagnostics")]
pub(crate) fn object_check_sweep() {
    objdirect::check::sweep();
}
pub(crate) mod cold_skip;

use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    // Retire the slice before dropping its resource (directslab's COM baseline).
    direct_slab: Option<crate::directslab::DirectLease>,
    copy_slab: Option<crate::copyslab::Slab>,
    prefetched: AtomicBool,
    pub(crate) buffer: ID3D12Resource,
    /// `buffer`'s bytes and creation flags, asked of the host once
    /// ([`Shadow::host_shape`]).
    host_shape: std::sync::OnceLock<(u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS)>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    _journal_pins: cold_skip::JournalPins,
    /// Per 2 MiB chunk (`cold_skip::CHUNK_PAGES`) from `start`: last journal
    /// mark seen when a walk left every page fresh.
    verified: Mutex<Vec<u64>>,
    /// Clean spans `(from, to) -> (guarded, asked_at, region_epoch)` for O(1)
    /// skip checks without scanning `copied`.
    clean_spans: Mutex<CleanSpans>,
    /// Whether the memory is write-watched: unknown, yes, no, or guarded view.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Pending>,
    /// One bit per 64 KiB page, wrapping every 64 pages. A zero mask
    /// means empty. A disjoint mask proves a refresh needs no lock.
    pending_pages: AtomicU64,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// The frame a title buffer's copy was last asked for in (for the
    /// count of small copies asked for per frame, [`SMALL`]).
    seen: AtomicU64,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// `buffer` is in the card's memory and `data` maps it there
    /// (write-combined, over the bus): the CPU writes it and must not read
    /// it ([`WINDOW_MAPPED_MOST`]).
    mapped: bool,
    /// The memory is the GPU's
    /// ([`Shadow::owned`]). `buffer` is in the card's memory and the only
    /// holder of the bytes; `data` is null and nothing is copied either way.
    owned: bool,
    /// Of such a copy: a buffer of the write-combined heap the GPU owns from
    /// its creation to its release (`crate::wcheap`), not the alias pool.
    taken: bool,
    /// Of such a copy: a buffer of pieces (`crate::pieces`), over the
    /// pieces' addresses of its slots, not a title buffer's.
    pieces: bool,
    /// Of such a copy: the title's graphics heap fed in the card's memory
    /// (`crate::heapfeed`, [`Shadow::fed_copy`]). Shaped as the copy of
    /// memory the GPU owns, but its truth is title memory, whose bytes go
    /// up to it at its making and at each range the title announces
    /// written; what shaders write stays in it.
    fed: bool,
    /// Of the fed heap: the host heap `buffer` is placed over, for buffers
    /// of the same bytes on another element grid ([`Shadow::on_element`]).
    lines: Option<Lines>,
    /// Of such a copy: a buffer object the CPU writes and the GPU only
    /// reads (`crate::bufobj`). Shaped as the copy of memory the GPU owns,
    /// but its truth is title memory, whose bytes go up to it at its first
    /// use and at each close of a write lock on it.
    uploaded: Option<Arc<crate::bufobj::Object>>,
    /// Of such a copy, with `LARP_OBJECT_DIRECT`: in card memory the CPU
    /// maps, written in place at first use and closes ([`objdirect`]); `None` otherwise.
    /// Never read back over PCIe: every snapshot, compare and merge path
    /// only ever takes copies the GPU owns without one (`owned`).
    object_direct: Option<Box<objdirect::Direct>>,
    /// Serializes ordinary closes from before their cut through the read.
    /// Always taken before OWNED_SENDS, never while holding it.
    closing: Mutex<()>,
    /// Of a taken buffer's copy: a readback object (`crate::copyback`),
    /// whose ranges the lists declare written are copied back into title
    /// memory behind their submission.
    readback: Option<Arc<crate::copyback::readbacks::Readback>>,
    /// What the copy holds of final ranges (streamed chunks, the
    /// write-combined heap's buffers), and at which generation
    /// (`crate::finals`).
    held: crate::finals::Held,
    /// Its place in a heap shared with other copies (`crate::ownedslab`).
    slab: Option<crate::ownedslab::Placed>,
    pub(crate) place: crate::cardmem::placeline::Mark,
}

/// 64 KiB: the placement line of buffers placed in a heap.
const LINE_BYTES: u64 = 1 << 16;

/// Lead 64 KiB lines of the fed heap's host heap ahead of the copy's own
/// buffer (PR #302), so that a 12-byte typed view at any 4-byte-aligned
/// offset (below 128 KiB too) lies on an element of a buffer placed on an
/// earlier line ([`Shadow::on_element`]).
const FED_LEAD_LINES: u64 = 2;

/// The host heap a copy's buffer is placed over, and the buffers placed in
/// it from another 64 KiB line on ([`Shadow::on_element`]): the fed heap's
/// own heap, or a loose window's heap of its own (with lead lines for the
/// aliases, issue #266 / PR #302).
struct Lines {
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    /// Where in `heap` the copy's own buffer begins (a multiple of 64 KiB):
    /// the lines before it are zeroes no write reaches.
    lead: u64,
    /// The heap's bytes: `lead` and the copy's buffer's.
    bytes: u64,
    /// Where the CPU maps the copy's buffer, when it is in card memory
    /// the CPU maps (`LARP_HEAP_DIRECT`, `crate::heapfeed`); 0 otherwise.
    mapped: usize,
    /// By its first byte in the heap: the buffer from there to the heap's
    /// end. Made at the first view that needs it and kept while the copy
    /// stands.
    made: Mutex<Vec<(u64, ID3D12Resource)>>,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: ID3D12Resource,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// Lock-free hint: true whenever `dirty` may be non-empty (LarpCity #5646).
    has_dirty: AtomicBool,
    /// The offsets that went from `dirty` to the card's side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<Vec<(usize, usize, u64)>>,
    /// Lock-free hint: true whenever `sent` is non-empty (tracked in [`CARD_ACTIVE_SENT`]).
    has_sent: AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

// Shared by the card mirror and readback object paths.
pub(crate) use crate::copyback::joined;

mod card_copies;
mod snapshots;
mod wide;
mod diff;
mod idle;
mod shadow_state;
mod shadow_update;
mod registry;
mod uploads;
mod lookup;
mod memory_windows;

pub(crate) use card_copies::*;
pub(crate) use snapshots::*;
pub(crate) use wide::*;
pub(crate) use diff::*;
pub(crate) use idle::*;
#[cfg(feature = "diagnostics")]
pub(crate) use shadow_state::memory;
pub(crate) use registry::*;
pub(crate) use uploads::*;
pub(crate) use lookup::*;
pub(crate) use memory_windows::*;

// The snapshots of a submission's shader-written ranges, and the compare
// that finds what the shaders wrote, run on several threads across ranges.
//
// Both ran range by range on the submitting thread, a range on several
// threads only if it was 16 MiB or more. The ranges left on the CPU's side
// since the big buffers went to the card are small and many: in one run,
// 7,024 declared ranges a frame, 375 MB of them compared after the card
// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
// and 35 ms of comparing, one thread, bound by one core's memory speed.
//
// So a submission's snapshots are noted as it is prepared
// and taken together when its refreshes are done, just before it goes to
// the card ([`take_snapshots`]), and the compares of everything declared
// run together after the card ([`find_all`]), both cut into pieces of
// work of about 1 MiB for a few threads that are kept ([`wide`]). The
// bytes taken and the bytes compared are the same ones: a range's bytes
// cannot change between the moment it is declared and the end of the
// preparing (a declared range is left alone by every refresh, the title's
// own copies write title memory and not the copy, and the card runs the
// lists only afterwards).

mod wide_small;
use wide_small::Work;

#[cfg(test)]
pub(crate) mod first_upload_tests;

#[cfg(test)]
mod idle_sweep_tests;

/// Lock-free `card_dirty` fast path and its acquire/release protocol,
/// ported from LarpCity PR #5646.
#[cfg(test)]
mod card_dirty_tests;

/// Mirror windows clipped to the taken-free gap, and the 64 KiB-shifted
/// alias lines for stride-12 views (issue #266).
#[cfg(test)]
mod taken_memory_tests;

#[cfg(test)]
mod pending_tests {
    use super::*;

    #[test]
    fn closures_promote_once_and_partial_landings_preserve_the_reference() {
        let mut p = Pending::default();
        let (a, b) = ((3, 19), (9, 25));
        assert!(p.declare(a, 1, true, false));
        assert!(!p.declare(a, 1, true, false));
        assert!(p.declare(b, 1, false, false));
        p.cover(b, |part| assert_eq!(part, b));
        assert!(p.declare(a, 1, false, false));
        p.cover(a, |part| assert_eq!(part, (3, 9)));
        assert!(!p.declare(a, 1, false, false));
        assert!(!p.declare(a, 2, false, false));
        assert_eq!(p.flights[&a].count, 2);
        assert_eq!(p.done(&[a, b]), Some(1));
        assert_eq!(p.list, [a]);
        assert_eq!(p.covered, [a]);
        assert!(p.declare(b, 3, false, false));
        let mut parts = Vec::new();
        p.cover(b, |part| parts.push(part));
        assert_eq!(parts, [(19, 25)]);
        assert_eq!(p.done(&[a]), Some(1));
        assert_eq!(p.covered, [b]);
        assert_eq!(p.done(&[b]), Some(0));
        assert!(p.covered.is_empty());
        assert!(p.declare(a, 4, true, true));
        assert!(!p.declare(a, 4, false, true));
        assert!(p.flights[&a].closed);
    }

    #[test]
    fn fragmented_snapshot_jobs_match_byte_coverage_and_reuse_storage() {
        let mut p = Pending::default();
        let mut expected = [false; 512];
        for i in (0..512).step_by(4).rev() {
            p.cover((i, i + 2), |_| {});
            expected[i..i + 2].fill(true);
        }
        let allocation = p.covered.as_ptr();
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize % 512
        };
        for _ in 0..1024 {
            let (a, b) = (next(), next());
            let (from, to) = (a.min(b), a.max(b) + 1);
            let mut actual = expected;
            p.cover((from, to), |(lo, hi)| {
                assert!(lo >= from && lo < hi && hi <= to);
                assert!(!actual[lo..hi].contains(&true), "a byte was captured twice");
                actual[lo..hi].fill(true);
            });
            expected[from..to].fill(true);
            assert_eq!(actual, expected);
            assert!(p.covered.windows(2).all(|pair| pair[0].1 < pair[1].0));
        }
        assert_eq!(p.covered.as_ptr(), allocation);
    }

    #[test]
    fn relay_and_submit_keep_the_newer_hold_across_duplicate_declarations() {
        let p = Mutex::new(Pending::default());
        let sync = std::sync::Barrier::new(2);
        let range = (PAGE - 1, PAGE + 1);
        assert!(p.lock().unwrap().declare(range, 1, false, false));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 2..=1024 {
                    sync.wait();
                    assert_eq!(p.lock().unwrap().done(&[range]), None);
                    sync.wait();
                }
            });
            for n in 2..=1024 {
                assert!(!p.lock().unwrap().declare(range, n, false, false));
                sync.wait();
                assert!(!p.lock().unwrap().declare(range, n, true, false));
                sync.wait();
                assert_eq!(p.lock().unwrap().flights[&range].count, 1);
            }
        });
        assert_eq!(p.lock().unwrap().done(&[range]), Some(0));
    }

    #[test]
    fn pending_mask_never_excludes_an_overlapping_page() {
        assert_eq!(page_mask((0, 0)), 0);
        assert_eq!(page_mask((0, PAGE)) & page_mask((PAGE, PAGE + 1)), 0);
        assert_eq!(page_mask((64 * PAGE - 1, 64 * PAGE + 1)), (1 << 63) | 1);
        assert_eq!(page_mask((PAGE, 65 * PAGE)), u64::MAX);
        for first in 0..128 {
            for count in 1..=67 {
                let from = first * PAGE + 1;
                let to = (first + count) * PAGE;
                let expected = (first..first + count).fold(0u64, |m, i| m | (1 << (i % 64)));
                assert_eq!(page_mask((from, to)), expected);
            }
        }
    }

    #[test]
    fn snapshots_wait_for_the_final_refresh_and_reuse_the_job_list() {
        let mut src = [1u8; 32];
        let mut dst = [0u8; 32];
        let mut p = Pending::default();
        let data = src.as_mut_ptr();
        let target = dst.as_mut_ptr() as usize;
        let mut sn = |(a, b): Span| SNAPS.with_borrow_mut(|jobs| {
            jobs.push((data as usize + a, target + a, b - a));
        });
        p.cover((5, 12), &mut sn);
        p.cover((2, 16), &mut sn);
        let storage = SNAPS.with_borrow(|jobs| {
            assert_eq!(jobs.len(), 3);
            jobs.as_ptr()
        });
        // SAFETY: data points to the entire local source array.
        unsafe { data.write_bytes(3, 32) };
        take_snapshots();
        assert_eq!(&dst[..2], &[0; 2]);
        assert_eq!(&dst[2..16], &[3; 14]);
        assert_eq!(&dst[16..], &[0; 16]);
        SNAPS.with_borrow(|jobs| {
            assert!(jobs.is_empty());
            assert_eq!(storage, jobs.as_ptr());
        });
    }
}

#[cfg(test)]
mod snapshot_pool_tests {
    use super::*;

    #[test]
    fn snapshot_pool_caps_at_kept_and_rejects_oversized_single_buffers() {
        let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
        give_back(Vec::with_capacity(SNAPSHOT_POOL_KEPT + 4096));
        assert!(POOL.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        for _ in 0..3 {
            give_back(Vec::with_capacity(30 << 20));
        }
        {
            let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            let total: usize = pool.iter().map(Vec::capacity).sum();
            assert!(total <= SNAPSHOT_POOL_KEPT, "total {total} exceeded {SNAPSHOT_POOL_KEPT}");
            assert_eq!(pool.len(), 2);
        }

        let reused = pooled(20 << 20);
        assert!(reused.capacity() >= (20 << 20));
        assert_eq!(POOL.lock().unwrap_or_else(|e| e.into_inner()).len(), 1);
        drop(reused);
        let _drain = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    }
}

#[cfg(test)]
mod wide_pool_tests;

#[cfg(test)]
mod wide_chunk_tests;

/// Where [`Shadow::on_element`] places a buffer in a copy's host heap of
/// `heap_bytes` bytes, whose own buffer starts `lead` bytes in, so that the
/// copy's byte `offset` lies a whole number of `element`s into it:
/// `(first byte in the heap, offset of the byte in the buffer, the buffer's
/// bytes)`, the buffer running to the heap's end. A lead line before the
/// copy's buffer first (PR #302: offsets below 128 KiB had none), then a
/// later line; `None` where no 64 KiB line puts the byte on an element (an
/// offset off 4 bytes for 12-byte elements, an element of 0) or the byte
/// is past the heap.
fn element_grid_line(lead: u64, heap_bytes: u64, offset: u64, element: u64) -> Option<(u64, u64, u64)> {
    if element == 0 {
        return None;
    }
    let at = lead.checked_add(offset)?;
    if at >= heap_bytes {
        return None;
    }
    let lead_lines = lead / LINE_BYTES;
    let lines_back = (1..=lead_lines).map(|back| lead - back * LINE_BYTES);
    let lines_on = (1..element).map_while(|k| k.checked_mul(LINE_BYTES).and_then(|d| lead.checked_add(d)));
    let from = lines_back.chain(lines_on).find(|&from| from <= at && (at - from).is_multiple_of(element))?;
    Some((from, at - from, heap_bytes - from))
}

#[cfg(test)]
mod element_grid_tests {
    use super::*;

    #[test]
    fn low_element_12_offsets_are_on_a_lead_line() {
        let lead = FED_LEAD_LINES * LINE_BYTES;
        let copy = 0xae0_0000; // a fed heap's 174 MiB
        let heap = lead + copy;
        // Offsets from issue #266 and the logs (`offset=27136 element=12`
        // was left null), all below 128 KiB.
        for offset in [4u64, 8, 16720, 18880, 20624, 27136, 36800, 42400, 46832, 86000, 92816] {
            let (from, at, bytes) =
                element_grid_line(lead, heap, offset, 12).unwrap_or_else(|| panic!("no line for {offset}"));
            assert_eq!(from % LINE_BYTES, 0);
            assert!(from < lead, "offset {offset}: a lead line, not {from:#x}");
            assert_eq!(from + at, lead + offset);
            assert_eq!(at % 12, 0);
            assert_eq!(from + bytes, heap);
            assert!(at < bytes);
        }
    }

    #[test]
    fn every_four_byte_offset_has_a_line_for_12_byte_elements() {
        let lead = GRID12_SLACK;
        let heap = lead + (4 << 20);
        // (An offset on the copy's own grid is read through the copy's buffer.)
        for offset in (0..4u64 << 20).step_by(4).filter(|o| o % 12 != 0) {
            let (from, at, _) = element_grid_line(lead, heap, offset, 12)
                .unwrap_or_else(|| panic!("offset {offset:#x} left null"));
            assert_eq!((from + at, at % 12), (lead + offset, 0));
            // Never further back than the lead, never past the copy's end.
            assert!(from <= lead + offset);
        }
    }

    #[test]
    fn no_line_off_grid_or_past_the_heap() {
        let lead = FED_LEAD_LINES * LINE_BYTES;
        let heap = lead + (1 << 20);
        assert_eq!(element_grid_line(lead, heap, 2, 12), None);
        assert_eq!(element_grid_line(lead, heap, 16720, 0), None);
        assert_eq!(element_grid_line(lead, heap, 1 << 20, 12), None);
        // An element the lead lines cannot reach goes to a later line.
        let (from, at, _) = element_grid_line(lead, heap, 4 * LINE_BYTES + 8, 20).unwrap();
        assert!(from > lead);
        assert_eq!((from + at, at % 20), (lead + 4 * LINE_BYTES + 8, 0));
        // Without lead lines (a heap of the old shape) the old rule holds:
        // nothing below the first line.
        assert_eq!(element_grid_line(0, 1 << 20, 4, 12), None);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires isolated D3D12 GPU_UPLOAD device and title registrations"]
fn directslab_uploads_land_in_their_own_slices() {
    let host = host().expect("D3D12 host");
    let mut guest = [vec![0x3bu8; 4099], vec![0x8cu8; 4099]];
    let copies = guest.each_mut().map(|bytes| {
        let start = bytes.as_mut_ptr() as usize;
        let size = bytes.len() as u64;
        assert!(crate::regions::take(start, bytes.len()));
        insert(start, start as u64, size, Registered::Taken(true));
        let copy = find(start as u64, size).expect("taken shadow");
        assert!(copy.direct_slab.is_some());
        assert_eq!(copy.offset_in(start as u64 + 5), Some(copy.base_offset() + 5));
        assert_eq!(copy.room(start as u64), copy.copy_capacity());
        assert_eq!(copy.host_shape().0, copy.base_offset() + copy.copy_capacity());
        copy
    });
    assert_eq!(copies[0].buffer, copies[1].buffer);
    assert!(copies[1].base_offset() >= copies[0].base_offset() + copies[0].copy_capacity());
    for round in 0..2 {
        if round == 1 {
            guest[1].fill(0xff);
            assert_eq!(taken_written(copies[1].start), Some(true));
        }
        let list = host.new_list().unwrap();
        let size = copies[0].len;
        let out = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size * 2).unwrap();
        list.note_gpu_work();
        for (i, copy) in copies.iter().enumerate() {
            // SAFETY: the resources remain live until synchronous execution returns.
            unsafe { list.list.CopyBufferRegion(&out, i as u64 * size, &copy.buffer, copy.offset(copy.start), size) };
        }
        list.close();
        host.execute(&[&list]);
        let mut data = std::ptr::null_mut();
        // SAFETY: the readback holds two complete buffers after the submission.
        unsafe {
            out.Map(0, None, Some(&mut data)).unwrap();
            let result = std::slice::from_raw_parts(data.cast::<u8>(), (size * 2) as usize);
            assert_eq!(result, guest.concat());
            out.Unmap(0, None);
        }
    }
    for copy in copies {
        unregister_from(buffers_mut, copy.start as usize, copy.start, crate::descriptor::stage::changed, drop);
        crate::regions::untake(copy.start as usize);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires an isolated D3D12 device and buffer registry"]
fn bufahead_uses_a_standing_copyslab_within_its_budget() {
    use std::time::{Duration, Instant};
    host().expect("D3D12 host");
    let deadline = Instant::now() + Duration::from_secs(5);
    crate::copyslab::warm();
    while crate::copyslab::summary().0 == 0 {
        assert!(Instant::now() < deadline, "no standing copy heaps");
        std::thread::sleep(Duration::from_millis(1));
    }
    let guest = vec![0x35u8; 4099];
    let address = guest.as_ptr() as u64;
    insert(address as usize, address, guest.len() as u64, Registered::Mirrored);
    assert!(precreate(address, 16, 4096).is_none());
    crate::bufahead::written(address, 16);
    loop {
        if buffers()[&(address, address as usize)].shadow.as_ref()
            .is_some_and(|copy| copy.prefetched.load(Ordering::Acquire))
        {
            break;
        }
        assert!(Instant::now() < deadline, "prefetch did not finish");
        std::thread::sleep(Duration::from_millis(1));
    }
    let copy = find(address, 16).unwrap();
    assert!(copy.copy_slab.is_some());
    assert!(!copy.prefetched.load(Ordering::Relaxed));
    unregister_from(buffers_mut, address as usize, address, crate::descriptor::stage::changed, drop);
    assert!(precreate(address, 16, 1 << 20).is_none());
}

/// `LARP_SHADOW_RCU` (adapted from larp-more-better v0.6.3's `shadow.rs`
/// tests, GPL-3.0-or-later): the snapshot answers as the table's walk does,
/// readers see whole snapshots across publication, and an old snapshot
/// pins no copy.
#[cfg(test)]
mod shadow_rcu_tests {
    use super::*;

    fn index_of(map: &BTreeMap<(u64, usize), Entry<u32>>, epoch: u64) -> BufferIndex<Option<u32>> {
        BufferIndex { epoch, entries: map.iter().map(|(&(from, _), e)| (from, e.end, e.shadow)).collect() }
    }

    #[test]
    fn snapshot_answers_as_holding_entry_over_random_tables() {
        // A small xorshift: deterministic, no dependency.
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..64 {
            let mut map = BTreeMap::<(u64, usize), Entry<u32>>::new();
            for id in 0..(next() % 40 + 1) as u32 {
                let start = (next() % 0x40) << 8;
                let len = (next() % 0x10 + 1) << 8;
                // Duplicate starts (another resource) and unmade copies too.
                let shadow = (next() % 4 != 0).then_some(id);
                map.insert(
                    (start, (next() % 3) as usize + id as usize * 4),
                    Entry { end: start + len, shadow, taken: false, upload: false, object: None },
                );
            }
            let index = index_of(&map, round);
            for _ in 0..256 {
                let address = next() % 0x5000;
                let end = address + next() % 0x800 + 1;
                let walked = holding_entry(&map, address, end).map(|(_, e, _)| e.shadow);
                assert_eq!(index.holding(address, end).copied(), walked, "round {round}: {address:#x}..{end:#x}");
            }
        }
    }

    #[test]
    fn unmade_copy_masks_an_older_overlapping_one() {
        let mut map = BTreeMap::<(u64, usize), Entry<u32>>::new();
        map.insert((0x1000, 1), Entry { end: 0x4000, shadow: Some(1), taken: false, upload: false, object: None });
        map.insert((0x2000, 2), Entry { end: 0x3000, shadow: None, taken: false, upload: false, object: None });
        let index = index_of(&map, 1);
        // The newer buffer holds the ask but has no copy: no answer here,
        // the caller asks the table (which makes the copy).
        assert_eq!(index.holding(0x2100, 0x2200), Some(&None));
        // Past its end the outer buffer holds it.
        assert_eq!(index.holding(0x2100, 0x3100), Some(&Some(1)));
        assert_eq!(index.holding(0x4000, 0x4001), None);
        assert_eq!(index.holding(0x0, 0x10), None);
    }

    #[test]
    fn readers_see_whole_snapshots_across_concurrent_publication() {
        let make = |epoch| {
            Arc::new(BufferIndex { epoch, entries: vec![(8, 64, Some(epoch)), (16, 24, Some(2 * epoch)), (16, 23, None)] })
        };
        let published = std::sync::RwLock::new(make(1));
        let start = std::sync::Barrier::new(5);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    start.wait();
                    for _ in 0..2000 {
                        let index = published.read().unwrap().clone();
                        let epoch = index.epoch;
                        assert_eq!(index.holding(18, 22), Some(&None));
                        assert_eq!(index.holding(18, 24), Some(&Some(epoch * 2)));
                        assert_eq!(index.holding(18, 25), Some(&Some(epoch)));
                        assert_eq!(index.holding(18, 65), None);
                    }
                });
            }
            start.wait();
            for epoch in 2..2000 {
                *published.write().unwrap() = make(epoch);
            }
        });
    }

    #[test]
    fn retired_copies_are_not_kept_by_old_snapshots() {
        let copy = Arc::new(());
        let index = BufferIndex { epoch: 1, entries: vec![(16, 32, Arc::downgrade(&copy))] };
        assert!(index.holding(16, 32).unwrap().upgrade().is_some());
        drop(copy);
        assert!(index.holding(16, 32).unwrap().upgrade().is_none());
    }

    #[test]
    fn a_change_to_the_table_invalidates_the_snapshot() {
        // Every change goes through `buffers_mut`, which bumps the epoch
        // before anything changes: a snapshot of the old epoch is stale.
        let before = OPENED.load(Ordering::Acquire);
        drop(buffers_mut());
        let after = OPENED.load(Ordering::Acquire);
        assert!(after > before);
        let stale = BufferIndex::<Option<u32>> { epoch: before, entries: vec![] };
        assert_ne!(stale.epoch, after);
    }

    #[test]
    fn setting_and_rebuild_pacing() {
        assert!(shadow_rcu_from(None));
        assert!(shadow_rcu_from(Some("1")));
        assert!(shadow_rcu_from(Some("on")));
        for off in ["0", "off", "OFF", " false ", "no"] {
            assert!(!shadow_rcu_from(Some(off)), "{off}");
        }
        // The first snapshot is built at once; a large one waits for the
        // asks that pay for it, at most 4096.
        assert!(rcu_rebuild_due(0, 0));
        assert!(rcu_rebuild_due(0, 7));
        assert!(!rcu_rebuild_due(10, 800));
        assert!(rcu_rebuild_due(100, 800));
        assert!(!rcu_rebuild_due(4095, 1 << 20));
        assert!(rcu_rebuild_due(4096, 1 << 20));
    }
}

/// `LARP_SHADOW_RADIX`: every change [`buffers_mut`] makes to [`BUFFERS`]
/// is mirrored in [`RADIX`], whose epoch is odd only while the table is
/// open.
#[cfg(test)]
mod shadow_radix_tests {
    use super::*;

    #[test]
    fn register_and_unregister_are_mirrored_in_the_radix() {
        assert!(shadow_radix_enabled());
        // High in the 1 TiB aperture: no other test registers there.
        let start = 0x7A_0000_0000u64 + 0x3000;
        let len = 3 * radix::GRANULE_SIZE;
        let resource = 0x5A_D1C5;
        insert(resource, start, len, Registered::Mirrored);
        // Mirrored (no copy made yet): the radix knows its holder but leaves
        // the ask to `lookup`, which makes the copy.
        assert_eq!(holder_of(start + len - 16, start + len), Some((start, resource)));
        assert!(matches!(shadow_from_radix(start + 16, start + 32), RadixOutcome::SlowPath));
        assert!(mirror_has(start, resource));
        unregister(resource, start);
        assert!(!mirror_has(start, resource));
        assert_eq!(holder_of(start + 16, start + 32), None);
        // Other tests may hold the table open, but never across a return.
        let map = buffers();
        assert_eq!(RADIX.epoch() & 1, 0, "even while no writer holds the table");
        drop(map);
    }

    #[test]
    fn touch_used_at_skips_redundant_writes_within_the_same_frame() {
        let used = AtomicU64::new((7u64 << 32) | 42);
        let calls = AtomicU64::new(0);
        // Same frame: neither `moment()` nor an atomic store runs.
        assert!(!touch_used_at(&used, 7, || {
            calls.fetch_add(1, Ordering::Relaxed);
            (7u64 << 32) | 99
        }));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(used.load(Ordering::Relaxed), (7u64 << 32) | 42);
        // Concurrent advance to frame 8 across 6 threads: stored once.
        let stored = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                let used = &used;
                let stored = &stored;
                scope.spawn(move || {
                    for _ in 0..500 {
                        if touch_used_at(used, 8, || (8u64 << 32) | 50) {
                            stored.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(stored.load(Ordering::Relaxed), 1);
        assert_eq!(used.load(Ordering::Relaxed), (8u64 << 32) | 50);
    }

    #[test]
    fn concurrent_radix_lookups_and_view_extent_scale_without_locking_buffers() {
        assert!(shadow_radix_enabled());
        // Dedicated high-aperture range untouched by other tests.
        let base = 0x7C_0000_0000u64;
        let len = 2 * radix::GRANULE_SIZE;
        let resource = 0x5A_D1C6;
        insert(resource, base, len, Registered::Mirrored);
        let miss_addr = base + 16 * radix::GRANULE_SIZE;
        let saw_miss = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                let saw_miss = &saw_miss;
                scope.spawn(move || {
                    for _ in 0..500 {
                        // Registered but unmaterialized: must be SlowPath, never Miss.
                        assert!(matches!(shadow_from_radix(base + 16, base + 32), RadixOutcome::SlowPath));
                        // Empty granule: lock-free Miss (or SlowPath only if another test holds BUFFERS.write()).
                        match shadow_from_radix(miss_addr, miss_addr + 64) {
                            RadixOutcome::Miss => {
                                saw_miss.fetch_add(1, Ordering::Relaxed);
                            }
                            RadixOutcome::SlowPath => {}
                            RadixOutcome::Hit(_) => panic!("empty granule must never hit"),
                        }
                        assert!(precreate(miss_addr, 64, 1 << 20).is_none());
                        assert_eq!(view_extent(miss_addr, 256, miss_addr + 256), 256);
                        // Held inside registered entry: view_extent returns width via radix.
                        assert_eq!(view_extent(base, 256, base + 256), 256);
                    }
                });
            }
        });
        assert!(saw_miss.load(Ordering::Relaxed) > 0, "expected lock-free radix misses");
        unregister(resource, base);
        assert_eq!(holder_of(base + 16, base + 32), None);
        assert!(!matches!(shadow_from_radix(base + 16, base + 32), RadixOutcome::Hit(_)));
    }

    /// The radix's holder, read as its locked readers do (under the table's
    /// lock); the table's own walk where the radix cannot answer.
    fn holder_of(address: u64, end: u64) -> Option<(u64, usize)> {
        let map = buffers();
        match RADIX.holding_locked(address, end) {
            Ok(holder) => holder.map(|h| h.key),
            Err(()) => holding(&map, address, end),
        }
    }

    fn mirror_has(start: u64, resource: usize) -> bool {
        let _map = buffers();
        RADIX_MIRROR.lock().unwrap_or_else(|e| e.into_inner()).handles.contains_key(&(start, resource))
    }
}

#[cfg(test)]
mod close_upload_tests;
