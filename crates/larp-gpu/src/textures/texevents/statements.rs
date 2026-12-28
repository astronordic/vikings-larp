//! What the title says about a texture's contents.

use super::*;

/// One event at a time: its registry decision, host texture and upload.
pub(super) static EVENT: Mutex<()> = Mutex::new(());

pub(super) const WARM_READ: usize = 256 << 10;

thread_local! {
    pub(super) static READ: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Who reads title memory through [`with_runs`] (counted apart where pages
/// are not there): an entry's read by the texture thread, by a drain (one
/// it reached first, over the upload bound, or again after a write of
/// ours), a texture object's host copy at its event or making, the check's
/// hash.
#[derive(Clone, Copy)]
pub(super) enum Reader {
    Thread,
    Drain,
    Object,
    #[cfg(feature = "diagnostics")]
    Check,
}

/// `f` with `size` bytes from `address` of which only the pieces `runs`
/// (offset, length) are read from title memory (pages not there read as
/// zeros; counted by `reader`); the bytes between them are whatever this
/// thread's buffer held, and nothing may look at them. Also returns, in
/// diagnostics builds, the bytes of the runs that were not there (by
/// 64 KiB block, `crate::texture::mapped_bytes`; 0 in other builds).
pub(super) fn with_runs<R>(address: u64, size: usize, runs: &[(u64, u64)], reader: Reader, f: impl FnOnce(&[u8]) -> R) -> (R, u64) {
    READ.with(|read| {
        let mut read = read.borrow_mut();
        if read.len() < size {
            read.resize(size, 0);
        }
        let bytes = &mut read[..size];
        let mut missing = 0;
        for &(at, len) in runs {
            let (at, len) = (at as usize, len as usize);
            let Some(piece) = bytes.get_mut(at..at + len) else { continue };
            let from = address + at as u64;
            if !crate::host::read_title(from as *const u8, piece) {
                add(UNREADABLE + reader as usize, 1);
                if cfg!(feature = "diagnostics") || filled_on() {
                    missing += (len as u64).saturating_sub(crate::texture::mapped_bytes(from as *const u8, len));
                }
                // The piecewise copy skips what is not there: zeros first,
                // not the bytes of an earlier read of this thread's.
                piece.fill(0);
                crate::host::copy_mapped(piece.as_mut_ptr(), from as *const u8, len, false);
            }
        }
        let result = f(bytes);
        if read.capacity() > WARM_READ {
            read.clear();
            read.shrink_to(WARM_READ);
        }
        (result, missing)
    })
}

/// Diagnostics: the levels an entry shows were not all there at its read
/// (`missing` bytes of them, read as zeros): counted, and followed until a
/// later event at the address or the entry's release ([`NOT_THERE`]), so
/// the report says how long such zeros were shown. Called with the
/// registry's lock held.
#[cfg(feature = "diagnostics")]
pub(super) fn not_there(r: &Registry, entry: (u64, u64), shape: &Shape, missing: u64, at_drain: bool, frame: u64) {
    if missing == 0 {
        return;
    }
    add(MISSING_READS, 1);
    add(MISSING_BYTES, missing);
    let shown: u64 = shape.runs.iter().map(|r| r.1).sum();
    let seen = format!(
        "{missing:#x} of the {shown:#x} bytes of its shown levels not there at its {} read",
        if at_drain { "drain's" } else { "event's" },
    );
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::warn!(
            entry = %described(r, entry.0, frame),
            seen = %seen,
            "texture events: the levels an entry shows were not all there at its read (zeros shown until a later \
             event at its address or its release; followed)"
        );
    }
    follow(NOT_THERE, entry, None, frame, seen);
}

/// The first title level of `shape` from which every level's
/// bytes at `address` are there now (by 64 KiB block,
/// `crate::texture::mapped_bytes`), the levels from `l` on being the pieces
/// [`runs`] gives for `l` (the smaller levels first in each slice). Where
/// the layout's slices are not the title's (3D, thick), all or nothing.
/// `NONE_THERE`: not even the smallest level.
pub(super) fn complete_from(address: u64, shape: &Shape) -> u32 {
    let there = |pieces: &[(u64, u64)]| {
        pieces.iter().all(|&(at, len)| crate::texture::mapped_bytes((address + at) as *const u8, len as usize) >= len)
    };
    (shape.held..shape.layout.desc.mips.max(shape.held + 1))
        .find(|&level| match runs(&shape.layout, level) {
            Some(pieces) => there(&pieces),
            None => level == shape.held && there(&shape.runs),
        })
        .unwrap_or(NONE_THERE)
}

/// `LARP_FILLED_LEVELS` (on; `=0` or `=off` disables it), ported from DILIH's
/// `DILIH_FILLED_LEVELS` and `DILIH_FILLED_WATCH`: a placed texture whose read
/// found pages of its finer levels not there (zeros, black) is shown from the
/// first level whose bytes were all there ([`find`], [`shown_from`]); its slots
/// are made again when that level changes ([`filled_read`]), and its memory is
/// looked at again every [`WATCH_FRAMES`] frames until all its levels are there,
/// read again once more of them are ([`filled_watch`]).
pub(super) fn filled_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::enabled_by_default("LARP_FILLED_LEVELS");
        tracing::info!(on, "textures: views start at the first level whose bytes are there (LARP_FILLED_LEVELS)");
        on
    })
}

/// The first title level a view of an entry shows: `held`, or with
/// [`filled_on`] the first level whose bytes were there at its last read
/// (`present`) where that is a later level below `end` (the host
/// texture's last level + 1, in title levels).
pub(super) fn shown_from(held: u32, present: u32, end: u32) -> u32 {
    if filled_on() { shown_from_levels(held, present, end) } else { held }
}

pub(super) fn shown_from_levels(held: u32, present: u32, end: u32) -> u32 {
    if present > held && present < end { present } else { held }
}

/// A texture's first level with all bytes there at its last read
/// ([`Hosted`]'s `present`): no read of it went into a copy yet.
pub(crate) const NEVER_READ: u32 = u32::MAX;
/// Its last read found not even the smallest level's bytes all there.
pub(crate) const NONE_THERE: u32 = u32::MAX - 1;

/// Frames between looks at the memory of textures that lack levels.
pub(super) const WATCH_FRAMES: u64 = 8;
/// Textures looked at in one pass: at least (or all, if fewer lack levels)...
pub(super) const WATCH_MOST_MIN: usize = 256;
/// ...and at most, half the backlog in between ([`watch_batch`]).
pub(super) const WATCH_MOST_MAX: usize = 1024;
/// A pass's time on the drain, at most (microseconds): a large backlog of
/// textures that lack levels cannot stall a submission.
pub(super) const WATCH_BUDGET_US: u64 = 500;

/// The entries whose last read lacked levels ([`filled_watch`]): their
/// starts, each with the frame it was first found lacking, and where the
/// last pass stopped.
///
/// Ported from larp-more-better v0.6.1 (GPL-3.0-or-later, its A1 rotating
/// watch). The set was walked from its lowest address each pass, at most
/// [`WATCH_MOST_MIN`] a pass: with more low-address textures lacking levels
/// for good (streamed out, never complete), those at higher addresses were
/// never looked at again and stayed on a coarse level (blurry or black
/// mips that popped only when the title read them again). A pass now
/// begins past the last one's end and wraps, so every entry is looked at.
pub(super) struct LackingWatch {
    pub(super) entries: BTreeMap<u64, u64>,
    pub(super) cursor: Option<u64>,
}

impl LackingWatch {
    pub(super) const fn new() -> Self {
        Self { entries: BTreeMap::new(), cursor: None }
    }

    /// `address` lacks levels, first found so at `frame` unless already
    /// watched. The count watched.
    pub(super) fn insert(&mut self, address: u64, frame: u64) -> usize {
        self.entries.entry(address).or_insert(frame);
        self.entries.len()
    }

    /// `address` has all its levels: watched no more. The frames it was
    /// watched and the count left, if it was.
    pub(super) fn complete(&mut self, address: u64, frame: u64) -> Option<(u64, usize)> {
        let first = self.entries.remove(&address)?;
        if self.entries.is_empty() {
            self.cursor = None;
        }
        Some((frame.saturating_sub(first), self.entries.len()))
    }

    /// Up to `most` starts from just past the cursor, wrapping to the
    /// lowest: each with whether it was reached by the wrap.
    pub(super) fn take_batch(&self, most: usize) -> Vec<(u64, bool)> {
        let want = most.min(self.entries.len());
        let mut out = Vec::with_capacity(want);
        if want == 0 {
            return out;
        }
        match self.cursor {
            Some(last) => {
                use std::ops::Bound::{Excluded, Included, Unbounded};
                out.extend(self.entries.range((Excluded(last), Unbounded)).take(want).map(|(&a, _)| (a, false)));
                let rest = want - out.len();
                out.extend(self.entries.range((Unbounded, Included(last))).take(rest).map(|(&a, _)| (a, true)));
            }
            None => out.extend(self.entries.keys().take(want).map(|&a| (a, false))),
        }
        out
    }

    /// A pass ended at `last` (the last entry it looked at, so entries a
    /// budget cut short are first next time): those `done` (complete, or
    /// gone from the registry) are watched no more. The count left.
    pub(super) fn commit_scan(&mut self, last: Option<u64>, done: &[u64]) -> usize {
        for address in done {
            self.entries.remove(address);
        }
        if self.entries.is_empty() {
            self.cursor = None;
        } else if let Some(last) = last {
            self.cursor = Some(last);
        }
        self.entries.len()
    }
}

/// Textures a pass looks at for `lacking` watched: all up to
/// [`WATCH_MOST_MIN`], then half the backlog up to [`WATCH_MOST_MAX`].
pub(super) fn watch_batch(lacking: usize) -> usize {
    if lacking <= 2 * WATCH_MOST_MIN {
        lacking.min(WATCH_MOST_MIN)
    } else {
        (lacking / 2).clamp(WATCH_MOST_MIN, WATCH_MOST_MAX)
    }
}

pub(super) static LACKING: Mutex<LackingWatch> = Mutex::new(LackingWatch::new());
/// Mirror of the count [`LACKING`] watches, so a complete read takes no
/// lock while nothing is watched.
pub(super) static LACKING_COUNT: AtomicU64 = AtomicU64::new(0);
/// Since the start: reads that lacked levels, slots made again for a change
/// of the first level with bytes, reads again for levels come since.
pub(super) static FILLED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(super) fn lacking() -> std::sync::MutexGuard<'static, LackingWatch> {
    LACKING.lock().unwrap_or_else(|e| e.into_inner())
}

/// After `late`'s read ([`read_late`]), whose texture noted `before` as its
/// first level with bytes at the read before: one that lacks levels is
/// watched, and if the level its views start at changed, the slots showing
/// it are made again at the drain that sends this copy: the staged views
/// that answer for its address answer no more and its kept copies end
/// (`crate::descriptor::stage::placed_mip_changed`; larp-more-better v0.6.1,
/// GPL-3.0-or-later, A1: `left` alone kept the staged SRVs of the old first
/// level answering, and a draw that found one by its record went on showing
/// the coarser or black level until something else moved it).
pub(super) fn filled_read(late: &Late, before: u32) {
    let (held, end) = (late.shape.held, late.shape.base + late.shape.levels);
    let now = late.hosted.present.load(Relaxed);
    if now != held {
        let total = lacking().insert(late.address, crate::frame::current());
        LACKING_COUNT.store(total as u64, Relaxed);
        let n = FILLED[0].fetch_add(1, Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                reads = n,
                remade = FILLED[1].load(Relaxed),
                read_again = FILLED[2].load(Relaxed),
                address = format_args!("{:#x}", late.address),
                held,
                first_with_bytes = now,
                "textures: a read found levels without bytes; its views start at the first level with bytes (LARP_FILLED_LEVELS; said at powers of two)"
            );
        }
    } else if LACKING_COUNT.load(Relaxed) > 0 {
        let mut l = lacking();
        if l.complete(late.address, crate::frame::current()).is_some() {
            LACKING_COUNT.store(l.entries.len() as u64, Relaxed);
        }
    }
    if shown_from_levels(held, before, end) == shown_from_levels(held, now, end) {
        return;
    }
    let slots = slots_showing(&[late.address]);
    crate::descriptor::stage::placed_mip_changed(late.address);
    FILLED[1].fetch_add(slots.len() as u64, Relaxed);
    with_queue(|q| q.remakes.extend(slots));
}

/// Every [`WATCH_FRAMES`] frames (at a drain): the entries whose last read
/// lacked levels are looked at again, a batch at a time from where the last
/// pass stopped ([`LackingWatch`]), and one with more levels there now is
/// read again, as an event of the same view would ([`placed`]).
pub(super) fn filled_watch() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Relaxed);
    if frame < last + WATCH_FRAMES || LAST.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let addresses = {
        let l = lacking();
        l.take_batch(watch_batch(l.entries.len()))
    };
    if addresses.is_empty() {
        return;
    }
    let began = std::time::Instant::now();
    let over_budget = || began.elapsed().as_micros() as u64 >= WATCH_BUDGET_US;
    let mut done = Vec::new();
    let mut last_looked = None;
    for (i, (address, _wrapped)) in addresses.into_iter().enumerate() {
        if i > 0 && i % 16 == 0 && over_budget() {
            break;
        }
        last_looked = Some(address);
        let Some((shape, hosted)) = with_registry(|r| r.entries.get(&address).map(|e| (e.shape.clone(), e.hosted.clone())))
        else {
            done.push(address);
            continue;
        };
        let present = hosted.present.load(Relaxed);
        if present == shape.held {
            done.push(address);
            continue;
        }
        // (Not read yet, or a read queued: that read notes the levels.)
        if present == NEVER_READ || hosted.queued.load(Relaxed) > 0 {
            continue;
        }
        if complete_from(address, &shape) >= present {
            continue;
        }
        let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
        with_registry(|r| {
            if !r.entries.get(&address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted)) {
                return;
            }
            FILLED[2].fetch_add(1, Relaxed);
            let late = Late::new(hosted.clone(), shape.clone(), address, ReadBy::Either);
            let shards = texture_shards();
            with_queue(|q| q.enqueue(late, frame, shards));
        });
        // A read queued is the heavier path: look at the budget at once.
        if over_budget() {
            break;
        }
    }
    let left = lacking().commit_scan(last_looked, &done);
    LACKING_COUNT.store(left as u64, Relaxed);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds `view` (a placed
/// view of the registry's): its levels against those its host texture has
/// bytes of (`crate::texlevels`).
#[cfg(feature = "diagnostics")]
pub(super) fn drawn(view: &View, e: &Entry) {
    let View::Placed(_, _, desc) = view else { return };
    let mips = e.shape.layout.desc.mips;
    let first = crate::resource::first_mip(desc);
    let end = if desc[5] == u32::MAX { mips } else { first.saturating_add(desc[5]).min(mips) };
    let held = e.shape.held;
    let shown = first.max(held);
    let present = e.hosted.present.load(Relaxed);
    let kind = if present == NEVER_READ {
        if e.hosted.ready() { crate::texlevels::NEVER } else { crate::texlevels::NOT_DRAINED }
    } else if present > shown {
        crate::texlevels::MISSING
    } else if e.hosted.ready() {
        crate::texlevels::FULL
    } else {
        crate::texlevels::NOT_DRAINED
    };
    let tex = || {
        let (width, height, slices, levels, format) = crate::resource::ResourceDesc::brief_of(&e.key);
        crate::texlevels::Tex {
            address: address(desc),
            bytes: e.shape.len,
            width,
            height,
            slices,
            mips: levels,
            format,
            registry: true,
        }
    };
    crate::texlevels::bound(kind, first < held, tex, (first, end), held, present);
}

/// Diagnostics, `crate::draw` `readable`: a stage binds a view of the
/// texture object `resource`: of a host copy the title's events feed,
/// whether pages were not there at its last fill (`crate::texlevels`). A
/// use of one no statement fed is counted by `crate::texture::used`.
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn_object(resource: crate::object::This) {
    if resource.is_null() || !crate::resource::evented(resource) {
        return;
    }
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let missing = with_objects(|o| o.seen.get(&(resource as usize)).map_or(0, |s| s.missing));
    let kind = match crate::resource::host_copy_fed(resource) {
        Some(true) if missing > 0 => crate::texlevels::OBJ_MISSING,
        Some(true) => crate::texlevels::OBJ_FED,
        _ => return,
    };
    let (width, height, slices, mips, format) = desc.brief();
    let tex = || crate::texlevels::Tex {
        address: memory as u64,
        bytes: crate::resource::texture_layout(&desc).and_then(|t| t.planes.first().map(|p| p.layout.size)).unwrap_or(0),
        width,
        height,
        slices,
        mips,
        format,
        registry: false,
    };
    crate::texlevels::bound(kind, false, tex, (0, mips), 0, 0);
}

/// The entries other than the one at `address` that a placement of `len`
/// bytes there meets ([`placed`]): whether there is one, and (diagnostics)
/// each with its event, for [`follow`].
#[derive(Default)]
pub(super) struct Overlaps {
    pub(super) any: bool,
    #[cfg(feature = "diagnostics")]
    pub(super) list: Vec<(u64, u64)>,
}

impl Overlaps {
    pub(super) fn any(&self) -> bool {
        self.any
    }
}

/// [`Overlaps`] of a placement at `address` of `len` bytes, under the
/// registry lock: allocates only in diagnostics, and only for an overlap.
pub(super) fn overlapping(r: &Registry, address: u64, len: u64) -> Overlaps {
    let mut out = Overlaps::default();
    r.each_meeting(address, address + len.max(1), |a, _e| {
        if a != address {
            out.any = true;
            #[cfg(feature = "diagnostics")]
            out.list.push((a, _e.serial));
        }
    });
    out
}

/// Device method 0x230 wrote `view` (a texture view the registry takes,
/// [`takes`]): the levels it shows go up, into the host texture made for
/// them or into the entry's own. Called before the record is written, so a
/// copy of the record finds the entry.
pub(crate) fn placed(view: &View) {
    let View::Placed(false, resource, desc) = view else { return };
    // (Thousands a second while the title streams: the profile's long
    // frames are runs of these.)
    let _zone = larp_tracy::zone!("texture events: a view placed");
    let _one = EVENT.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    let address = address(desc);
    // A mip slot's texture object before its first levels: no memory
    // (`tex_mip_slot_texture_create_unplaced` 0x14501F1A0 views GPU
    // address 0, with 15 levels and 4095 slices, unclamped). The title
    // reads it only after the swap-in gave it a handle and wrote the view
    // again; until then its slot is null.
    if address == 0 {
        add(NO_MEMORY, 1);
        return;
    }
    // (A handle's views are `crate::mips::view`'s.)
    if crate::mips::is_handle(address) {
        return;
    }
    // A loaded texture of a resource's chunks is at a handle: a view in a
    // resource's chunk is counted (`crate::mips::arena_texture`, must be 0),
    // and served as before.
    if crate::pager::in_arena(address as usize, 1) {
        crate::mips::arena_texture(address, true, resource);
    }
    let key = crate::resource::placed_desc_key(resource);
    let first = crate::resource::first_mip(desc);
    let serial = SERIAL.fetch_add(1, Relaxed);
    let Some(shape) = shape(&key, first, false) else {
        add(NO_LAYOUT, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    };
    let (kind, refill, others) = with_registry(|r| {
        let found = match r.entries.get(&address) {
            Some(e) if e.key == key && e.first == first => (AGAIN, Some(e.hosted.clone())),
            Some(e) if e.key == key => (LEVELS, None),
            Some(_) => (OTHER, None),
            None => (NEW, None),
        };
        // Other entries this event's range meets, with their events (kept
        // for diagnostics only: else just whether there is one).
        let others = overlapping(r, address, shape.len);
        if others.any() {
            add(OVERLAPS, 1);
        }
        (found.0, found.1, others)
    });
    add(EVENTS + kind, 1);
    let refilled = refill.is_some();
    let hosted = match refill {
        Some(h) => h,
        // (Described here; made by the first that needs it, [`Hosted`].)
        None => match Hosted::make(&shape, kind) {
            Some(h) => Arc::new(h),
            None => {
                add(REFUSED, 1);
                with_registry(|r| r.unplace(address));
                told(address);
                return;
            }
        },
    };
    if shape.footprints(&hosted.desc).is_none() {
        add(REFUSED, 1);
        with_registry(|r| r.unplace(address));
        told(address);
        return;
    }
    // (Its bytes are read after this call: `Late`.)
    let hash = None;
    let frame = crate::frame::current();
    #[cfg(feature = "diagnostics")]
    let chain = if check_on() { crate::writers::title_chain() } else { Default::default() };
    with_registry(|r| {
        if !refilled {
            hosted.enter();
            hosted.expose();
            let replaced = r.entries.insert(
                address,
                Entry {
                    key,
                    first,
                    serial,
                    kind,
                    shape: shape.clone(),
                    hosted: hosted.clone(),
                    hash,
                    frame,
                    #[cfg(feature = "diagnostics")]
                    chain,
                },
            );
            if let Some(old) = replaced {
                old.hosted.leave();
            }
            told(address);
        } else if let Some(e) = r.entries.get_mut(&address)
            && Arc::ptr_eq(&e.hosted, &hosted)
        {
            (e.hash, e.frame, e.serial, e.kind) = (hash, frame, serial, kind);
            #[cfg(feature = "diagnostics")]
            {
                e.chain = chain;
            }
        }
        // Each overlap is followed until one of the two entries has a later
        // event or leaves; so are shown levels not there at the read.
        #[cfg(feature = "diagnostics")]
        {
            for &other in &others.list {
                follow(OVERLAP, other, Some((address, serial)), frame, String::new());
            }
        }
        // Under the registry's lock: the queue's order is the registry's.
        let late = Late::new(hosted, shape, address, ReadBy::Either);
        let _zone = larp_tracy::zone!("texture events: the placement handed to the reader");
        let shards = texture_shards();
        with_queue(|q| q.enqueue(late, frame, shards));
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = others;
    #[cfg(feature = "diagnostics")]
    add(EVENT_US, began.elapsed().as_micros() as u64);
}

/// The record of an event, of key `key` (as `crate::descriptor::host`
/// `HostHeap::mirror` reads it), is about to be written at `handle`: the
/// title's own slot of the texture ([`hold`]). Noted with the record
/// written under the lock every making holds over its read of the record
/// and its judgement (`crate::descriptor` `event_record`), so a making
/// that reads the record finds it noted, and one that reads the record
/// before finds the note before.
pub(crate) fn slot_writing(handle: u64, key: u64) {
    with_slot(handle, |r| r.written.insert(handle, key));
}

/// The record of an event was written at `handle` ([`slot_writing`]): its
/// slot is made at the next drain, after the event's copy.
pub(crate) fn slot_written(handle: u64) {
    with_queue(|q| q.mirrors.push(handle));
}

/// Tests: whether `handle` was queued for a drain mirror, taking it (and
/// its note as written) back out (VODKA v0.7.7 7b81822).
#[cfg(test)]
pub(crate) fn take_test_mirror(handle: u64) -> bool {
    with_slot(handle, |r| r.written.remove(&handle));
    with_queue(|q| {
        let before = q.mirrors.len();
        q.mirrors.retain(|&h| h != handle);
        q.mirrors.len() != before
    })
}

/// A placed texture view the registry leaves at its 0x230 call, because a
/// texture object lies at its address (counted).
#[cfg(feature = "diagnostics")]
pub(crate) fn left(view: &View) {
    if let View::Placed(false, resource, desc) = view
        && resource[0] != BUFFER
    {
        match crate::resource::object_at(address(desc)) {
            Some(crate::resource::ObjectAt::HostWritten) => add(LEFT_HOST_WRITTEN, 1),
            Some(crate::resource::ObjectAt::Created) => add(LEFT_CREATED, 1),
            None => {}
        }
    }
}

/// The entry at `address` is another's, or none, from now on: a staged view
/// of it (`crate::descriptor::stage`) is made again at its next use.
pub(super) fn told(address: u64) {
    if crate::mips::is_handle(address) {
        crate::descriptor::stage::mips_changed(&[address]);
    } else {
        crate::descriptor::stage::changed(address, address + 1);
    }
}

/// Why [`lookup`] found no host texture for a record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No entry at the view's address.
    NoEntry,
    /// An entry of another description (or a view that is not of a
    /// texture's levels).
    Other,
    /// The view names address 0: a mip slot's texture before it has memory
    /// ([`placed`]).
    NoMemory,
    /// The view is of a mip handle with no texture yet: its creation view,
    /// written before its reads (`crate::mips`).
    Creation,
    /// The entry's texture has no contents yet: a drain could not make its
    /// first copy ([`Hosted::unfilled`]).
    NotFilled,
}

/// Diagnostics, since the last line: copies drained by the frames from
/// their event (0, 1, 2, 3-4, 5-8, more), of an entry's first copy and of
/// a later one; the most frames; stage binds' picks of a registry texture
/// with a copy queued and not drained (its first, a later one), and picks
/// in all.
#[cfg(feature = "diagnostics")]
pub(super) static WAITS: [[AtomicU64; 6]; 2] = [const { [const { AtomicU64::new(0) }; 6] }; 2];
