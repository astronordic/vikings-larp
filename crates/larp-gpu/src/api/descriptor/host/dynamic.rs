//! Slots of a heap lent to lists.

use super::*;

impl DynamicSlots {
    pub(super) fn take(&mut self, n: usize) -> Option<usize> {
        if n == 0 || n > self.free as usize || n >= self.too_long as usize {
            return None;
        }
        let Some(first) = self.find_and_take(n) else {
            self.too_long = n as u32;
            return None;
        };
        self.free -= n as u32;
        Some(first)
    }

    /// Takes the `n` free slots from `first` (found by [`find_runs`]).
    ///
    /// [`find_runs`]: DynamicSlots::find_runs
    pub(super) fn take_at(&mut self, first: usize, n: usize) {
        self.set_range(first, n);
        self.next = ((first + n) % self.len as usize) as u32;
        self.free -= n as u32;
    }

    pub(super) fn find_and_take(&mut self, n: usize) -> Option<usize> {
        if n == 1 {
            return self.take_one();
        }
        let first = self.find_runs(n, n).0?;
        self.set_range(first, n);
        self.next = ((first + n) % self.len as usize) as u32;
        Some(first)
    }

    /// The first free run of `want` slots from `next` round to it, and the
    /// first of `min` (no more than `want`), each where a search for it
    /// alone would find it. A run never lies across the end of the slots.
    pub(super) fn find_runs(&self, want: usize, min: usize) -> (Option<usize>, Option<usize>) {
        let next = self.next as usize;
        let len = self.len as usize;
        let (found, first_min) = self.find_runs_in(next, len, want, min);
        if found.is_some() {
            return (found, first_min);
        }
        // The second search reaches `want - 1` past `next`: a run that lies
        // across `next` starts before it and is missed by the first.
        let (found, second_min) = self.find_runs_in(0, (next + want - 1).min(len), want, min);
        // A search for `min` alone would end `min - 1` past `next`.
        let min_end = (next + min - 1).min(len);
        (found, first_min.or(second_min.filter(|&at| at + min <= min_end)))
    }

    /// One free run of `n` slots in `start..end`: its first slot.
    #[cfg(test)]
    pub(super) fn find_run_in(&self, start: usize, end: usize, n: usize) -> Option<usize> {
        self.find_runs_in(start, end, n, n).0
    }

    /// The first free run of `want` slots in `start..end`, and the first of
    /// `min` (`min <= want`) found on the way to it (or to the end).
    pub(super) fn find_runs_in(&self, start: usize, end: usize, want: usize, min: usize) -> (Option<usize>, Option<usize>) {
        debug_assert!(min <= want && min > 0);
        if end.saturating_sub(start) < min {
            return (None, None);
        }
        let mut first_min = None;
        let mut run = 0usize;
        let mut pos = start;
        let end_word = end.div_ceil(64);
        // `free` more free slots at `pos`, after `run` of them: the wanted
        // run's first slot if it is had.
        let grow = |first_min: &mut Option<usize>, run: &mut usize, pos: &mut usize, free: usize| -> Option<usize> {
            if first_min.is_none() && *run + free >= min {
                *first_min = Some(*pos - *run);
            }
            if *run + free >= want {
                return Some(*pos - *run);
            }
            *run += free;
            *pos += free;
            None
        };
        while pos < end {
            let w = pos / 64;
            let b = pos % 64;
            let word = self.words[w];
            if word == u64::MAX {
                // A full stretch: on to the next word with a free slot.
                run = 0;
                pos = self.open_word(w + 1, end_word).map_or(end, |open| open * 64);
                continue;
            }
            if b == 0 && word == 0 {
                let avail = (end - pos).min(64);
                if let Some(at) = grow(&mut first_min, &mut run, &mut pos, avail) {
                    return (Some(at), first_min);
                }
                continue;
            }
            let limit = (end - w * 64).min(64);
            let mut rem = limit - b;
            let mut bits = word >> b;
            while rem > 0 {
                if bits & 1 != 0 {
                    let taken = (bits.trailing_ones() as usize).min(rem);
                    run = 0;
                    pos += taken;
                    rem -= taken;
                    bits = if taken >= 64 { 0 } else { bits >> taken };
                } else {
                    let free = (bits.trailing_zeros() as usize).min(rem);
                    if let Some(at) = grow(&mut first_min, &mut run, &mut pos, free) {
                        return (Some(at), first_min);
                    }
                    rem -= free;
                    bits = if free >= 64 { 0 } else { bits >> free };
                }
            }
        }
        (None, first_min)
    }

    pub(super) fn take_one(&mut self) -> Option<usize> {
        let len = self.len as usize;
        if len == 0 {
            return None;
        }
        let start = self.next as usize;
        let start_w = start / 64;
        let start_b = start % 64;
        let words = self.words.len();
        let head = (!self.words[start_w]) & (!0u64 << start_b);
        let first_free = |w: usize| w * 64 + (!self.words[w]).trailing_zeros() as usize;
        let idx = if head != 0 {
            start_w * 64 + head.trailing_zeros() as usize
        } else if let Some(w) = self.open_word(start_w + 1, words) {
            first_free(w)
        } else if let Some(w) = self.open_word(0, start_w) {
            first_free(w)
        } else if start_b > 0 {
            let tail = (!self.words[start_w]) & ((1u64 << start_b) - 1);
            if tail == 0 {
                return None;
            }
            start_w * 64 + tail.trailing_zeros() as usize
        } else {
            return None;
        };
        self.words[idx / 64] |= 1u64 << (idx % 64);
        self.note_word(idx / 64);
        self.next = if idx + 1 == len { 0 } else { (idx + 1) as u32 };
        Some(idx)
    }

    pub(super) fn set_range(&mut self, start: usize, len: usize) {
        let mut pos = start;
        let end = start + len;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            self.words[w] |= word_mask(lo, hi);
            self.note_word(w);
            pos = w * 64 + hi;
        }
    }

    /// Clears all of `start..end` (the tests' release): how many were taken.
    #[cfg(test)]
    pub(super) fn clear_range_count(&mut self, start: usize, end: usize) -> u32 {
        let mut given = 0u32;
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            let mask = word_mask(lo, hi);
            let prev = self.words[w];
            given += (prev & mask).count_ones();
            self.words[w] = prev & !mask;
            self.note_word(w);
            pos = w * 64 + hi;
        }
        if given > 0 {
            self.free += given;
            self.lift_too_long(start, end);
        }
        given
    }

    /// Clears the slots of `masks` (per word from `start`'s, as
    /// [`DynamicSlots::taken_masks`] read them), and no other slot of
    /// `start..end`: one free when the masks were read may have been taken
    /// since. How many were taken.
    pub(super) fn clear_masks(&mut self, start: usize, end: usize, masks: &[u64]) -> u32 {
        let first = start / 64;
        let mut given = 0u32;
        for (k, &mask) in masks.iter().enumerate() {
            let w = first + k;
            given += (self.words[w] & mask).count_ones();
            self.words[w] &= !mask;
            self.note_word(w);
        }
        if given > 0 {
            self.free += given;
            self.lift_too_long(start, end);
        }
        given
    }

    /// Slots of `start..end` were given back: the failed search's size
    /// ([`DynamicSlots::too_long`]) stands unless the free run they joined
    /// reaches it (counted no further than it). With all of `start..end`
    /// free that run is the only one that grew; otherwise it is lifted.
    pub(super) fn lift_too_long(&mut self, start: usize, end: usize) {
        if self.too_long == u32::MAX {
            return;
        }
        if !self.range_free(start, end) {
            self.too_long = u32::MAX;
            return;
        }
        let need = self.too_long as usize;
        let inside = end - start;
        let joined =
            inside + self.free_before(start, need.saturating_sub(inside)) + self.free_from(end, need.saturating_sub(inside));
        if joined >= need {
            self.too_long = u32::MAX;
        }
    }

    /// Whether every slot of `start..end` is free.
    pub(super) fn range_free(&self, start: usize, end: usize) -> bool {
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            if self.words[w] & word_mask(lo, hi) != 0 {
                return false;
            }
            pos = w * 64 + hi;
        }
        true
    }

    /// Free slots just before `pos`, counted up to `cap` at least (whole
    /// words at a time).
    pub(super) fn free_before(&self, pos: usize, cap: usize) -> usize {
        let mut count = 0;
        let mut at = pos;
        while at > 0 && count < cap {
            let w = (at - 1) / 64;
            let hi = (at - 1) % 64 + 1;
            // Bits `0..hi` of the word, at the top.
            let bits = self.words[w] << (64 - hi);
            let zeros = if bits == 0 { hi } else { (bits.leading_zeros() as usize).min(hi) };
            count += zeros;
            at -= zeros;
            if zeros < hi {
                break;
            }
        }
        count
    }

    /// Free slots from `pos` on, counted up to `cap` at least (whole words
    /// at a time; the padding past `len` is taken).
    pub(super) fn free_from(&self, pos: usize, cap: usize) -> usize {
        let len = self.len as usize;
        let mut count = 0;
        let mut at = pos;
        while at < len && count < cap {
            let w = at / 64;
            let b = at % 64;
            let bits = self.words[w] >> b;
            let zeros = if bits == 0 { 64 - b } else { (bits.trailing_zeros() as usize).min(64 - b) };
            count += zeros;
            at += zeros;
            if zeros < 64 - b {
                break;
            }
        }
        count.min(len.saturating_sub(pos))
    }

    /// The allocated slots of `start..end`, a mask per word from `start`'s
    /// (what [`take_kept`] takes resources from).
    pub(super) fn taken_masks(&self, start: usize, end: usize) -> smallvec::SmallVec<[u64; 8]> {
        let mut masks = smallvec::SmallVec::new();
        let mut pos = start;
        while pos < end {
            let w = pos / 64;
            let lo = pos % 64;
            let hi = (end - w * 64).min(64);
            masks.push(word_mask(lo, hi) & self.words[w]);
            pos = w * 64 + hi;
        }
        masks
    }

    /// Takes resources from slots that are still allocated.
    #[cfg(test)]
    pub(super) fn take_kept<T>(
        &self,
        start: usize,
        end: usize,
        base: usize,
        kept_bits: &[std::sync::atomic::AtomicU64],
        kept: &[Mutex<Option<T>>],
    ) -> Vec<T> {
        take_kept(start, &self.taken_masks(start, end), base, kept_bits, kept)
    }
}

/// Whether any slot of `masks` (per word from `start`'s, [`DynamicSlots::taken_masks`])
/// holds a resource by `kept_bits`.
pub(super) fn any_kept(start: usize, masks: &[u64], kept_bits: &[std::sync::atomic::AtomicU64]) -> bool {
    let first = start / 64;
    masks
        .iter()
        .enumerate()
        .any(|(k, &mask)| mask != 0 && kept_bits[first + k].load(std::sync::atomic::Ordering::Acquire) & mask != 0)
}

/// Takes the resources of the slots of `masks` (per word from `start`'s)
/// out of `kept`. The slots stay allocated meanwhile (the caller clears
/// them after), so no next owner's resource is taken; no allocator lock is
/// held, so a slot's lock waits for nothing but its own.
pub(super) fn take_kept<T>(
    start: usize,
    masks: &[u64],
    base: usize,
    kept_bits: &[std::sync::atomic::AtomicU64],
    kept: &[Mutex<Option<T>>],
) -> Vec<T> {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let mut old = Vec::new();
    let first = start / 64;
    for (k, &mask) in masks.iter().enumerate() {
        let w = first + k;
        let word = &kept_bits[w];
        if mask == 0 || word.load(Acquire) & mask == 0 {
            continue;
        }
        let mut set = word.fetch_and(!mask, AcqRel) & mask;
        while set != 0 {
            let bit = set.trailing_zeros() as usize;
            set &= set - 1;
            let slot = &kept[base + w * 64 + bit];
            if let Some(resource) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                old.push(resource);
            }
        }
    }
    old
}

/// Rounds [`release_range`] takes resources again when a slot's resource
/// was kept between its look and the allocator's lock.
pub(super) const RELEASE_ROUNDS: u32 = 4;

/// Gives back dynamic slots `start..end` of `next` ([`HostHeap::release`]):
/// the resources their slots kept, to be retired.
///
/// The slots that are allocated are read under the allocator's lock. Those
/// holding resources have them taken out with the allocator unlocked (each
/// slot's lock alone, never under the one every list's taking waits for),
/// and only then are the slots cleared: the next owner, which can take a
/// slot only once it is clear, never has its resource taken. Only the
/// slots read as allocated are cleared, so a slot of the range that was
/// free and was taken meanwhile stays its taker's. Most releases hold none
/// and clear at once, under one lock.
pub(super) fn release_range<T>(
    next: &Mutex<DynamicSlots>,
    start: usize,
    end: usize,
    base: usize,
    kept_bits: &[std::sync::atomic::AtomicU64],
    kept: &[Mutex<Option<T>>],
) -> Vec<T> {
    let mut old = Vec::new();
    let mut guard = next.lock().unwrap_or_else(|e| e.into_inner());
    let masks = guard.taken_masks(start, end);
    let mut rounds = 0;
    while rounds < RELEASE_ROUNDS && any_kept(start, &masks, kept_bits) {
        drop(guard);
        old.extend(take_kept(start, &masks, base, kept_bits, kept));
        rounds += 1;
        guard = next.lock().unwrap_or_else(|e| e.into_inner());
    }
    guard.clear_masks(start, end, &masks);
    old
}
