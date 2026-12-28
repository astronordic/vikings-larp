//! Diagnostics: what each host descriptor shows, and the descriptors that
//! show a host object the host has destroyed.
//!
//! A descriptor holds no reference: a slot that shows a texture stays as
//! it was written when the texture is destroyed, and a program that reads
//! it then reads memory the card has unmapped, a page fault of the card.
//! The layer keeps a slot's texture alive by a reference beside the slot
//! (`crate::descriptor::host`, `HostHeap::kept`; a list's and a staged
//! view's own). This record does not rest on those references: every
//! write of a view descriptor tells it the object written ([`wrote`]), and
//! the host tells it each such object's end (`crate::host::watch_shown`).
//! A descriptor that shows the object then is one the references missed:
//! it is said with the place that wrote it ([`gone`]), counted until it is
//! written again, and said again when a stage's list of slots names it
//! ([`listed`]): that stage's program reads the destroyed object.
//!
//! A list's single slots (`HostHeap::raw_at_fast` without the slot's own
//! reference) are the list's until its submission has run: the list holds
//! what they show (`crate::draw`'s held buffers, the host list's scratch
//! chunks) and gives the slots back after that submission's fence
//! (`State::tables_done`), without writing them. Nothing reads such a slot
//! again before it is taken and written anew. An object only lists ever
//! showed that way, let go of by the host once every list that used it has
//! run (a list's scratch chunk, `crate::host`), is told here first
//! ([`lists_done_with`]): its single-slot records end there, and only a
//! descriptor of another kind that still shows it at its end is said.
//!
//! In a build without diagnostics the functions are empty.

use windows::Win32::Graphics::Direct3D12::{D3D12_CPU_DESCRIPTOR_HANDLE, ID3D12Resource};

#[cfg(feature = "diagnostics")]
pub(crate) use on::{WHAT, gone, heap, line, listed, stale_any};

/// The descriptor at `at` was written by `by`: a view of `object`, or one
/// of no host object (a null view, a constant view, a structure's).
#[inline]
pub(crate) fn wrote(at: D3D12_CPU_DESCRIPTOR_HANDLE, object: Option<&ID3D12Resource>, by: &'static str) {
    #[cfg(feature = "diagnostics")]
    on::wrote(at.ptr, object, by);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (at, object, by);
}

/// `object` is let go of by the host after every list that used it has run
/// (their submissions' fences reached): the lists' single slots that show
/// it are theirs no more, and are not read before they are written again.
/// Called before the host's last reference goes.
#[inline]
pub(crate) fn lists_done_with(object: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    on::lists_done_with(object);
    #[cfg(not(feature = "diagnostics"))]
    let _ = object;
}

/// The record itself: no locks, no host calls, so that its rules can be
/// tested in any build.
#[cfg(any(test, feature = "diagnostics"))]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod record;

#[cfg(feature = "diagnostics")]
mod on;

#[cfg(test)]
mod tests {
    use super::record::{Record, Region, locate};

    /// One view heap: title slots 0..100, a list's single slots 100..200,
    /// staged views 200..300, handles 32 bytes apart from 0x1000.
    const CPU: usize = 0x1000;
    const STEP: u32 = 32;
    fn at(slot: usize) -> usize {
        CPU + slot * STEP as usize
    }
    fn record() -> Record {
        let mut r = Record::default();
        assert_eq!(r.heap(CPU, STEP, [100, 200, 300]), 0);
        r
    }
    const CHUNK: usize = 0xC0FFEE;
    const TEXTURE: usize = 0xBEEF;

    #[test]
    fn places_of_the_three_regions() {
        let r = record();
        assert_eq!(locate(&r.heaps, at(5)), Some((5, Region::Title)));
        assert_eq!(locate(&r.heaps, at(150)), Some((150, Region::Single)));
        assert_eq!(locate(&r.heaps, at(250)), Some((250, Region::Staged)));
        assert_eq!(locate(&r.heaps, at(300)), None);
    }

    /// What a diagnostics build reported: a list scratch chunk (4 MiB, 256 KiB) was
    /// shown through single slots of lists that had run, and the host let
    /// go of it after they had: no stale descriptor once the lists are done
    /// with it, and a write of the same slot later starts afresh.
    #[test]
    fn a_chunk_let_go_after_its_lists_ran_leaves_no_stale_single_slot() {
        let mut r = record();
        for slot in [150, 151, 160] {
            r.wrote(at(slot), CHUNK, "as a buffer view", 6434);
        }
        assert_eq!(r.objects[&CHUNK], 3);
        assert_eq!(r.lists_done_with(CHUNK), 3);
        assert_eq!(r.objects[&CHUNK], 0);
        assert!(r.gone(CHUNK, "4194304x1x1", 6436).is_none());
        assert!(r.stale.is_empty());
        assert!(r.shown.is_empty());
        // The slot is taken by another list and written with another object.
        let w = r.wrote(at(150), TEXTURE, "as a buffer view", 6440);
        assert!(w.first && !w.rewrote_stale);
    }

    /// Without the lists being done with it (the bug as it was), the same
    /// end is said: 3 stale single slots.
    #[test]
    fn without_lists_done_the_end_is_said_as_before() {
        let mut r = record();
        for slot in [150, 151, 160] {
            r.wrote(at(slot), CHUNK, "as a buffer view", 6434);
        }
        let said = r.gone(CHUNK, "4194304x1x1", 6436).expect("said");
        assert_eq!(said.len(), 3);
        assert!(said.iter().all(|s| s.contains("a single slot of a list's") && s.contains("frame 6434")));
        assert_eq!(r.stale.len(), 3);
    }

    /// A title slot or a staged view that still shows the chunk is not a
    /// list's to give back: its end is still said (a genuine use after free).
    #[test]
    fn other_regions_still_report_a_destroyed_object() {
        let mut r = record();
        r.wrote(at(150), CHUNK, "as a buffer view", 10);
        r.wrote(at(5), CHUNK, "as a buffer view", 10);
        r.wrote(at(250), CHUNK, "as a buffer view", 10);
        assert_eq!(r.lists_done_with(CHUNK), 1);
        assert_eq!(r.objects[&CHUNK], 2);
        let said = r.gone(CHUNK, "262144x1x1", 12).expect("said");
        assert_eq!(said.len(), 2);
        assert!(said.iter().any(|s| s.contains("a title slot")));
        assert!(said.iter().any(|s| s.contains("a staged view's slot")));
        assert!(r.stale.contains_key(&at(5)) && r.stale.contains_key(&at(250)));
        assert!(!r.stale.contains_key(&at(150)));
    }

    /// Other objects' single slots are untouched, and an object never shown
    /// is a no-op.
    #[test]
    fn lists_done_with_touches_only_its_object() {
        let mut r = record();
        r.wrote(at(150), CHUNK, "as a buffer view", 1);
        r.wrote(at(151), TEXTURE, "as a buffer view", 1);
        assert_eq!(r.lists_done_with(0xDEAD), 0);
        assert_eq!(r.lists_done_with(CHUNK), 1);
        assert_eq!(r.lists_done_with(CHUNK), 0);
        assert_eq!(r.objects[&TEXTURE], 1);
        assert!(r.gone(TEXTURE, "texture", 2).is_some());
    }

    #[test]
    fn rewriting_a_slot_moves_its_count_and_clears_its_staleness() {
        let mut r = record();
        assert!(r.wrote(at(5), TEXTURE, "a", 1).first);
        assert!(r.gone(TEXTURE, "t", 2).is_some());
        assert_eq!(r.stale.len(), 1);
        let w = r.wrote(at(5), CHUNK, "b", 3);
        assert!(w.rewrote_stale && w.first);
        assert!(r.stale.is_empty());
        // Same object again: nothing changes.
        assert_eq!(r.wrote(at(5), CHUNK, "b", 4), super::record::Wrote { rewrote_stale: false, first: false });
        // A null write lets go of the count.
        r.wrote(at(5), 0, "null", 5);
        assert_eq!(r.objects[&CHUNK], 0);
        assert!(r.gone(CHUNK, "c", 6).is_none());
    }

    #[test]
    fn a_new_heap_over_old_handles_drops_their_records() {
        let mut r = record();
        r.wrote(at(5), TEXTURE, "a", 1);
        r.wrote(at(150), CHUNK, "b", 1);
        assert!(r.gone(TEXTURE, "t", 2).is_some());
        assert_eq!(r.heap(CPU, STEP, [100, 200, 300]), 0);
        assert!(r.shown.is_empty());
        assert_eq!(r.objects[&CHUNK], 0);
        assert_eq!(r.heaps.len(), 1);
    }
}
