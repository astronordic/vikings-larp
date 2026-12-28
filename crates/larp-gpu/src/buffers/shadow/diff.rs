//! Which bytes changed since they were last taken.

use super::*;

/// For each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let _zone = larp_tracy::zone!("what shaders wrote: find changed pieces");
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            if shadow.mapped {
                mapped_read(1, to.saturating_sub(from));
            }
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => {
                    if from < to {
                        let id = shadow.id;
                        race(4, || format!("copy {id}: compare of {address:#x}..{end:#x} found no snapshot"));
                    }
                    (0, 0, 0, 0, 0)
                }
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
pub(super) fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // Jobs and their parts retain input order, including split scans.
    type Part = (usize, usize, usize, usize, usize, usize);
    let mut groups: Vec<Vec<Part>> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let mut at = from;
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which));
            bytes += next - at;
            at = next;
            if bytes >= WIDE_JOB {
                groups.push(std::mem::take(&mut group));
                bytes = 0;
            }
        }
    }
    if !group.is_empty() {
        groups.push(group);
    }
    let found = wide_map(groups, |group| {
        let mut mine = Vec::with_capacity(group.len());
        for (data, before, start, from, to, which) in group {
            let mut pieces = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the copy's mapping and its snapshot
                // (which holds the copy's bytes at the copy's offsets);
                // nothing writes either while a submission's results
                // are compared.
                let (now, old) = unsafe {
                    (
                        std::slice::from_raw_parts((data + at) as *const u8, n),
                        std::slice::from_raw_parts((before + at) as *const u8, n),
                    )
                };
                if now != old {
                    pieces.push((at, n));
                }
                at += n;
            }
            mine.push((which, pieces));
        }
        mine
    });
    let mut out = vec![Vec::new(); count];
    for (which, pieces) in found.into_iter().flatten() {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
pub(super) static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search ([`CARD_LEAST`]); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    cold_skip_log(frames);
    #[cfg(feature = "diagnostics")]
    {
        let s = STORED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        if s[0] > 0.0 {
            tracing::debug!(
                "what the card changed, stored into title memory per frame: {:.1} stores of {:.1} runs, {:.1} KB stored \
                 of {:.1} KB from each store's first run to its last",
                s[0],
                s[1],
                s[3] / 1024.0,
                s[2] / 1024.0,
            );
        }
    }
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::debug!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (the card would look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

/// What [`Shadow::copy_back_with`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in ([`merge_piece`])
/// and `host` takes the result. The stretch's offset in the piece, with
/// `runs` (scratch) holding the runs to store, as offsets in the stretch
/// (the bytes are `title`'s); none if nothing differs or title memory is
/// not there.
pub(super) fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<usize> {
    // From the first byte that differs to the last: title memory is read
    // there only (a shader that sets a few words of a piece cost a read, a
    // walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn (a title write after the read marks its page written,
    // and the copy's next refresh takes it).
    runs.clear();
    merge_piece(host, old, title, 0, runs);
    host.copy_from_slice(title);
    (!runs.is_empty()).then_some(first)
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
pub(super) static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
pub(super) fn changed_runs(now: &[u8], was: &[u8]) -> impl Iterator<Item = (usize, usize)> {
    // Keep the scan lazy. Callers stop at their copy budget, even on a
    // whole page of alternating bytes.
    let mut vector = (now.len().min(was.len()) >= 32 && std::is_x86_feature_detected!("avx2"))
        .then(|| changed_runs_avx2(now, was));
    let mut scalar = changed_runs_scalar(now, was);
    std::iter::from_fn(move || {
        if let Some(runs) = &mut vector {
            return runs.next();
        }
        scalar.next()
    })
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn difference_mask(now: &[u8], was: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller supplies at least 32 bytes in both slices.
    let (a, b) = unsafe {
        (_mm256_loadu_si256(now.as_ptr().cast()), _mm256_loadu_si256(was.as_ptr().cast()))
    };
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32)
}

pub(super) fn changed_runs_avx2(now: &[u8], was: &[u8]) -> impl Iterator<Item = (usize, usize)> {
    let n = now.len().min(was.len());
    let mut start = None;
    let mut edges = 0u32;
    let mut i = 0;
    std::iter::from_fn(move || {
        loop {
            while edges != 0 {
                let pos = i - 32 + edges.trailing_zeros() as usize;
                edges &= edges - 1;
                if let Some(begin) = start.take() {
                    return Some((begin, pos - begin));
                }
                start = Some(pos);
            }
            if n - i < 32 {
                break;
            }
            // SAFETY: changed_runs checked AVX2 and both slices have a full block.
            let diff = unsafe { difference_mask(&now[i..], &was[i..]) };
            // Bit zero compares with the final byte of the preceding block.
            edges = diff ^ ((diff << 1) | u32::from(start.is_some()));
            i += 32;
        }
        while i < n {
            let pos = i;
            i += 1;
            match (start, now[pos] != was[pos]) {
                (None, true) => start = Some(pos),
                (Some(begin), false) => {
                    start = None;
                    return Some((begin, pos - begin));
                }
                _ => {}
            }
        }
        start.take().map(|begin| (begin, n - begin))
    })
}

#[cfg(test)]
pub(super) mod changed_run_avx2_tests {
    fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        super::changed_runs(now, was).collect()
    }

    #[test]
    fn changed_runs_preserve_boundaries_and_unequal_lengths() {
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 130] {
            let old = vec![42; len + 1];
            for offset in [0, 23, 29, 31, 32, 59, 63, 65, 95] {
                for bits in 0u32..256 {
                    let mut now = old[..len].to_vec();
                    let mut expected = Vec::new();
                    for bit in 0..8 {
                        let pos = offset + bit;
                        if pos < len && bits & (1 << bit) != 0 {
                            now[pos] ^= 17;
                            if let Some((begin, count)) = expected.last_mut()
                                && *begin + *count == pos
                            {
                                *count += 1;
                            } else {
                                expected.push((pos, 1));
                            }
                        }
                    }
                    assert_eq!(changed_runs(&now, &old), expected);
                    assert_eq!(changed_runs(&old, &now), expected);
                }
            }
        }
    }

    #[test]
    fn changed_runs_handle_whole_blocks_and_dense_transitions() {
        let old = vec![0; 65_536];
        let mut now = vec![1; old.len()];
        assert_eq!(changed_runs(&now, &old), [(0, old.len())]);
        for byte in now.iter_mut().skip(1).step_by(2) {
            *byte = 0;
        }
        let expected: Vec<_> = (0..old.len()).step_by(2).map(|offset| (offset, 1)).collect();
        assert_eq!(changed_runs(&now, &old), expected);
        assert!(changed_runs(&old, &old).is_empty());
    }

    #[test]
    fn changed_runs_avx2_matches_scalar_on_random_buffers() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }

        // Fixed seed for reproducible failures. Vary the density of changes so
        // that equal bytes and runs spanning multiple blocks are both common.
        let mut seed = 0x4683_abcd_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        };
        for len in (0..=129).chain([255, 256, 257, 65_535, 65_536]) {
            for density in [0, 8, 128, 248] {
                let longer = len + 1 + usize::from(next() % 32);
                let was: Vec<_> = (0..longer).map(|_| next()).collect();
                let mut now = was.clone();
                for byte in &mut now {
                    if next() < density {
                        *byte ^= next() | 1;
                    }
                }
                for (n, m) in [(len, len), (len, longer), (longer, len)] {
                    let (now, was) = (&now[..n], &was[..m]);
                    let expected: Vec<_> = super::changed_runs_scalar(now, was).collect();
                    let actual = changed_runs(now, was);
                    assert_eq!(actual, expected, "now={n}, was={m}, density={density}");
                }
            }
        }
    }
}

pub(super) fn changed_runs_scalar(now: &[u8], was: &[u8]) -> impl Iterator<Item = (usize, usize)> {
    let n = now.len().min(was.len());
    let mut i = 0;
    std::iter::from_fn(move || {
        i += first_difference(&now[i..n], &was[i..n])?;
        let first = i;
        i += 1;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        Some((first, i - first))
    })
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
pub(crate) static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Of them, copies of memory the GPU owns ([`Shadow::owned`]): how many,
/// their buffers' bytes in the card's memory, and how many are windows
/// outside buffers.
pub(super) static OWNED_LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// For the reservations' lines: [`OWNED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn owned_copies() -> [u64; 3] {
    std::array::from_fn(|i| OWNED_LIVE[i].load(Ordering::Relaxed))
}

/// For the alias pool's line (`crate::regions::log_pool`): the copies of
/// memory the GPU owns that start in `[from, to)` and are not taken
/// buffers' ([`Shadow::owned`]), each once: its title memory (start,
/// length) and whether it is a window outside buffers. Read only.
#[cfg(feature = "diagnostics")]
pub(crate) fn owned_in(from: u64, to: u64) -> Vec<(u64, u64, bool)> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    let mut add = |s: &Arc<Shadow>| {
        if s.owned && !s.taken && !s.fed && !s.pieces && s.uploaded.is_none() && seen.insert(Arc::as_ptr(s) as usize) {
            out.push((s.start, s.len, s.window));
        }
    };
    for entry in buffers().range((from, 0)..(to, 0)) {
        if let Some(s) = &entry.1.shadow {
            add(s);
        }
    }
    for s in LOOSE.read().unwrap_or_else(|e| e.into_inner()).range((from, 0)..(to, 0)) {
        add(s.1);
    }
    out
}

/// Of them, copies of taken buffers of the write-combined heap
/// ([`Shadow::taken`]): how many, and their buffers' bytes in the card's
/// memory.
pub(super) static TAKEN_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the write-combined heap's lines: [`TAKEN_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn taken_copies() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_LIVE[i].load(Ordering::Relaxed))
}

/// Copies of buffer objects of `crate::bufobj` ([`Shadow::uploaded_copy`]): how
/// many, and their buffers' bytes in the card's memory. Not among
/// [`OWNED_LIVE`].
pub(super) static UPLOADED_LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Copies of buffer objects made: in a slab, in a buffer of their own, the
/// bytes of the objects of the latter, and how many of them would have fit
/// a slab.
pub(super) static OBJECT_COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`OBJECT_COPIES`], for the card memory summary.
pub(crate) fn object_copies() -> [u64; 4] {
    std::array::from_fn(|i| OBJECT_COPIES[i].load(Ordering::Relaxed))
}

/// For the buffer objects' lines: [`UPLOADED_LIVE`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn uploaded_copies() -> [u64; 2] {
    std::array::from_fn(|i| UPLOADED_LIVE[i].load(Ordering::Relaxed))
}

impl Drop for Shadow {
    fn drop(&mut self) {
        let _zone = larp_tracy::zone!("mirror: a copy dropped");
        if *self.prefetched.get_mut() {
            crate::bufahead::discarded(self.len);
        }
        if let Some(slab) = self.copy_slab.take() {
            crate::copyslab::give_back(slab);
        }
        // Never counted (`Shadow::pieces`).
        if self.pieces {
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.window;
        if self.mapped {
            MAPPED[0].fetch_sub(self.len, Ordering::Relaxed);
        }
        if self.uploaded.is_some() {
            UPLOADED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_sub(self.copy_capacity(), Ordering::Relaxed);
        } else if self.fed {
            // Not among the copies of memory the GPU owns.
        } else if self.owned {
            OWNED_LIVE[0].fetch_sub(1, Ordering::Relaxed);
            OWNED_LIVE[1].fetch_sub(self.copy_capacity(), Ordering::Relaxed);
            if window {
                OWNED_LIVE[2].fetch_sub(1, Ordering::Relaxed);
            }
            if self.taken {
                TAKEN_LIVE[0].fetch_sub(1, Ordering::Relaxed);
                TAKEN_LIVE[1].fetch_sub(self.copy_capacity(), Ordering::Relaxed);
            }
        } else if self.card.is_none() && !window && !self.mapped && self.len.next_multiple_of(1 << 16) < CARD_LEAST {
            SMALL[0].fetch_sub(1, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}
