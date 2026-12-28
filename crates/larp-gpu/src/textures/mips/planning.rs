//! What a streaming step may keep, drop and load.

use super::*;

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
pub(super) struct Plan {
    pub(super) parts: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
    pub(super) total: u64,
    pub(super) rows: u32,
    pub(super) row_bytes: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
}

impl Plan {
    pub(super) fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
pub(super) fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let (_, slices) = subresource_grid(d);
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(d, sub, 1, total, Some(&mut f), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
pub(super) unsafe fn tight(base: *const u8, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    let mut out = Vec::with_capacity(parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum());
    for (_, f) in parts {
        let pitch = f.Footprint.RowPitch as usize;
        for row in 0..f.Footprint.Depth as usize * rows {
            // SAFETY: the caller's.
            let from = unsafe { std::slice::from_raw_parts(base.add(f.Offset as usize + row * pitch), row_bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips_read(|m| {
        notes
            .iter()
            .map(|&(h, ..)| m.is_some_and(|m| record_ref(m, h).is_ok_and(|r| r.loaded.is_some())))
            .collect()
    });
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    let shared = whole_pages(&mut ranges, SMALL);
    add(SHARED_BYTES, shared as u64);
    ranges
}

pub(super) fn whole_pages(ranges: &mut Vec<(usize, usize)>, page: usize) -> usize {
    ranges.sort_unstable();
    // Merge before rounding so adjacent notes can cover a page together.
    ranges.dedup_by(|next, prev| {
        if next.0 > prev.1 {
            return false;
        }
        prev.1 = prev.1.max(next.1);
        true
    });
    let mut shared = 0;
    ranges.retain_mut(|(a, b)| {
        shared += *b - *a;
        *a = a.next_multiple_of(page);
        *b = *b / page * page;
        shared -= b.saturating_sub(*a);
        *a < *b
    });
    shared
}

#[test]
pub(super) fn whole_pages_merges_touching_notes_but_preserves_holes() {
    let mut ranges = vec![(12, 22), (2, 10), (10, 14), (4, 6), (23, 24), (24, 32), (35, 37)];
    let ptr = ranges.as_ptr();
    assert_eq!(whole_pages(&mut ranges, 8), 15);
    assert_eq!(ranges, [(8, 16), (24, 32)]);
    assert_eq!(ranges.as_ptr(), ptr);
}

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
pub(super) static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
pub(super) const UNKNOWN: usize = 0;
pub(super) const STALE: usize = 1;
pub(super) const OTHER_DESC: usize = 2;
pub(super) const OUTSIDE: usize = 3;
pub(super) const UNLANDED: usize = 4;
pub(super) const PLACE: usize = 5;
pub(super) const NO_CHANGE: usize = 6;
pub(super) const OTHER_KIND: usize = 7;
pub(super) const LAYOUT: usize = 8;
pub(super) const MAPPED: usize = 9;
pub(super) const ARENA: usize = 10;
pub(super) const READ_OBJECT: usize = 11;
pub(super) const NOT_READ: usize = 12;
pub(super) const NOT_GIVEN: usize = 13;
pub(super) const KEPT_UNNAMED: usize = 14;
pub(super) const KEPT_OTHER_DESC: usize = 15;
pub(super) const KEPT_READ: usize = 16;
pub(super) const KEPT_DIFFERENT: usize = 17;
pub(super) const KEPT_NO_BUDGET: usize = 18;
pub(super) const PREMISES: usize = 19;
pub(super) const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
pub(super) static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
pub(super) fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

/// Always count and report the premise. Format repeated failures only
/// when the caller needs the reason for a specific handle.
pub(super) fn unread(kind: usize, detail: bool, what: impl FnOnce() -> String) -> String {
    if !detail {
        premise(kind, what);
        return String::new();
    }
    let what = what();
    let whole = format!("{}: {what}", PREMISE_NAMES[kind]);
    premise(kind, || what);
    whole
}

// Per-frame counts (diagnostics builds).
pub(super) const HANDED_WHOLE: usize = 0;
pub(super) const HANDED_IN_PLACE: usize = 1;
pub(super) const GROWN: usize = 2;
pub(super) const SHRUNK: usize = 3;
pub(super) const RELEASED: usize = 4;
pub(super) const READS: usize = 5;
pub(super) const READ_BYTES: usize = 6;
pub(super) const DETILED_BYTES: usize = 7;
pub(super) const CARD_COPIES: usize = 8;
pub(super) const CARD_BYTES: usize = 9;
pub(super) const VIEWS: usize = 10;
pub(super) const VIEWS_DEVICE: usize = 11;
pub(super) const EXCHANGED: usize = 12;
pub(super) const SLOTS_REMADE: usize = 13;
pub(super) const OBJECTS_ASKED: usize = 14;
pub(super) const NO_UPLOAD: usize = 15;
pub(super) const NOT_DETILED: usize = 16;
pub(super) const LOADED_HANDED: usize = 17;
pub(super) const LOADED_RELEASED: usize = 18;
pub(super) const LOADED_BYTES: usize = 19;
pub(super) const UNNAMED: usize = 20;
pub(super) const OBJECTS_MADE: usize = 21;
pub(super) const IMAGES_UPLOAD: usize = 22;
pub(super) const IMAGES_CARD: usize = 23;
pub(super) const WAIT_US: usize = 24;
pub(super) const DISCARDED_BYTES: usize = 25;
pub(super) const RESET_BYTES: usize = 26;
pub(super) const SHARED_BYTES: usize = 27;
pub(super) const OUTSIDE_ARENA: usize = 28;
pub(super) const OUTSIDE_BYTES: usize = 29;
pub(super) const NOTES_UNUSED: usize = 30;
pub(super) const FROM_SHOWN: usize = 31;
pub(super) const FROM_KEPT: usize = 32;
pub(super) const NOT_FOUND: usize = 33;
pub(super) const READS_SAVED: usize = 34;
pub(super) const READ_BYTES_SAVED: usize = 35;
pub(super) const KEPT_ENTERED: usize = 36;
pub(super) const DROPPED: usize = 37;
pub(super) const DROPPED_BYTES: usize = 38;
pub(super) const SUPERSEDED: usize = 39;
pub(super) const NOT_INDEXED: usize = 40;
pub(super) const CHECK_COMPARED: usize = 41;
pub(super) const CHECK_DIFFERENT: usize = 42;
pub(super) const CHECK_UNCOMPARED: usize = 43;
pub(super) const EARLY_MADE: usize = 44;
pub(super) const EARLY_NOT_MADE: usize = 45;
pub(super) const EARLY_ALREADY: usize = 46;
pub(super) const EARLY_UNHELD: usize = 47;
pub(super) const EARLY_HELD_BACK: usize = 48;
pub(super) const EARLY_FULL: usize = 49;
pub(super) const EARLY_NO_THREAD: usize = 50;
pub(super) const EARLY_PANICKED: usize = 51;
pub(super) const DEFERRED: usize = 52;
pub(super) const FALLBACK: usize = 53;
pub(super) const LANDING_US: usize = 54;
pub(super) const PACED_OPS: usize = 55;
pub(super) const PACED_BYTES: usize = 56;
pub(super) const UNLANDED_VIEWS: usize = 57;
pub(super) const LAND_TIMEOUTS: usize = 58;
pub(super) const COUNTS: usize = 59;

pub(super) static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
pub(super) fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame; in every build the
/// premises found wrong since the start, when one of the counts moved since
/// the line last said them.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let (live, buffers) = with_mips_read(|m| {
                m.map_or((0, 0), |m| (m.slots.iter().filter(|s| s.record.is_some()).count(), m.buffers.len()))
            });
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            if c[PACED_OPS] > 0.0 {
                tracing::debug!(
                    "mip handles per frame: {:.1} ops held for a later drain ({:.2} MB of uploads; budget {} MB a drain)",
                    c[PACED_OPS],
                    mb(PACED_BYTES),
                    pace_budget() >> 20,
                );
            }
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled {:.2} MB ({:.2} queued, {:.2} inline, {:.3} ms waiting); {:.2} unlanded views, {:.2} worker timeouts; {:.2} MB staged; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[DEFERRED],
                c[FALLBACK],
                c[LANDING_US] / 1e3,
                c[UNLANDED_VIEWS],
                c[LAND_TIMEOUTS],
                STAGED.load(Relaxed) as f64 / 1e6,
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        if (EARLY_MADE..=EARLY_PANICKED).any(|i| c[i] > 0.0) {
            let (undrained, most) = crate::texevents::early_undrained();
            tracing::debug!(
                "mip handles' textures made early per frame: made {:.2}, no memory {:.2}, already {:.2}, unheld {:.2}; held back {:.2}, full {:.2}, no thread {:.2}, panics {:.2}; undrained {undrained}, most {most}",
                c[EARLY_MADE],
                c[EARLY_NOT_MADE],
                c[EARLY_ALREADY],
                c[EARLY_UNHELD],
                c[EARLY_HELD_BACK],
                c[EARLY_FULL],
                c[EARLY_NO_THREAD],
                c[EARLY_PANICKED],
            );
        }
        let (kept, kept_bytes, stored, limit) = with_mips_read(|m| {
            m.map_or((0, 0, 0, 0), |m| (m.store.kept.len(), m.store.kept_bytes, m.store.by_name.len(), m.store.limit))
        });
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                let heaps = crate::texheap::bytes().map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        asked_free(f) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.base_target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, limit {} MiB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                limit >> 20,
                stored - kept,
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!("mip handles: premises found wrong since the start (each said once): {}", all.join("; "));
    }
}
