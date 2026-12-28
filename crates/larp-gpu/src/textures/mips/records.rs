//! The records behind the title's mip handles.

use super::*;

/// [`record`], in the handles' slots alone (beside the store).
pub(super) fn record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    let (index, generation) = parts(handle).ok_or(UNKNOWN)?;
    let slot = slots.get_mut(index as usize).ok_or(UNKNOWN)?;
    if generation == 0 {
        return Err(UNKNOWN);
    }
    if slot.generation != generation {
        return Err(STALE);
    }
    slot.record.as_mut().ok_or(STALE)
}

/// Opens a change of `r` to the levels from `first` on, bringing `new`:
/// with the store's texture of its name if it has one (no read), else a
/// texture of its own.
pub(super) fn open_change(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32)) {
    let shape = crate::texevents::handle_shape(&r.key, first);
    open_with_shape(store, r, first, new, shape);
}

pub(super) fn open_with_shape(store: &mut Store, r: &mut Record, first: u32, new: (u32, u32), shape: Option<Arc<Shape>>) {
    let name = r.range.content.filter(|_| !r.range.cpu_read).map(|c| Name { path: c.path, index: c.index, first });
    let found = match (&shape, name) {
        (Some(_), Some(name)) => store.find(name, &r.key, r.range.texinfo),
        _ => None,
    };
    let (hosted, found, found_hashes) = match found {
        Some((hosted, hashes)) => (Some(hosted), true, hashes),
        None => {
            let h = shape.as_deref().and_then(Hosted::for_handle);
            // Pre-create the D3D12 host texture on `larp-mips-textures` immediately
            // while dstorage reads + detiles (5-20 ms head start) so Host::mips_send
            // does not stall on D3D12MA::CreateResource (larpcity #3092).
            // A drop has no reads to overlap. Queue only its mandatory
            // confirmation at issue time so it never needs two queue slots.
            if new.0 < new.1 && let Some(ref hosted) = h {
                made_ahead(hosted);
            }
            (h, false, None)
        }
    };
    if shape.is_none() {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of texinfo {:#x}'s description (class {:#x}): its levels \
                 are not uploaded",
                r.range.texinfo, r.range.class
            )
        });
    }
    let id = r.next_change;
    r.next_change += 1;
    r.target = first;
    r.changes.push_back(Change {
        id,
        first,
        new,
        shape,
        hosted,
        open: 0,
        issued: false,
        done: PieceMasks::default(),
        name,
        found,
        found_hashes,
        hashes: Hashes::new(),
        at: trace::stamp(new),
    });
}

/// The levels of `r`'s description.
pub(super) fn levels_of(r: &Record) -> u32 {
    crate::texevents::handle_shape(&r.key, 0).map_or(0, |s| s.layout().desc.mips)
}

/// A handle for `range`, with a host texture of its levels being filled: the
/// change is open until [`issued`]. Never 0.
pub fn hand_out(range: &Range) -> u64 {
    add(if range.kind == Kind::Whole { HANDED_WHOLE } else { HANDED_IN_PLACE }, 1);
    let key = crate::resource::placed_desc_key(&range.desc);
    if range.content.is_none() && !range.cpu_read {
        let texinfo = range.texinfo;
        premise(KEPT_UNNAMED, || format!("texinfo {texinfo:#x} handed out with no name: its textures are not kept"));
    }
    let mut record = Record {
        range: *range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: range.first,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: None,
    };
    // A shape always carries the full title layout. Look it up once, before
    // taking MIPS, so a cache miss never builds this layout under both locks.
    let shape = crate::texevents::handle_shape(&key, range.first);
    let mips = shape.as_ref().map_or(0, |s| s.layout().desc.mips);
    with_mips(|m| {
        open_with_shape(&mut m.store, &mut record, range.first, (range.first, mips.max(range.first)), shape);
        insert(m, record)
    })
}

/// `record` under a handle of its own: [`HANDLE`] (no record's) when every
/// index is in use.
pub(super) fn insert(m: &mut Mips, record: Record) -> u64 {
    let index = match m.free.pop_front() {
        Some(i) => i,
        None if m.slots.len() < 1 << INDEX_BITS => {
            m.slots.push(Slot { generation: 1, record: None });
            m.slots.len() as u32 - 1
        }
        None => {
            premise(UNKNOWN, || "every handle index is in use: a handle of no record is handed out".into());
            let_go(&mut m.store, &record);
            return HANDLE;
        }
    };
    let slot = &mut m.slots[index as usize];
    slot.record = Some(record);
    handle_of(index, slot.generation)
}

/// The record of a mip handle, or the premise its use breaks ([`record`]'s,
/// or [`OTHER_KIND`] for a loaded handle).
pub(super) fn mip_record(m: &mut Mips, handle: u64) -> Result<&mut Record, usize> {
    mip_record_in(&mut m.slots, handle)
}

pub(super) fn mip_record_in(slots: &mut [Slot], handle: u64) -> Result<&mut Record, usize> {
    record_in(slots, handle).and_then(|r| if r.loaded.is_some() { Err(OTHER_KIND) } else { Ok(r) })
}

/// `handle`'s record goes and its index is free: a handle used from now on
/// names no record. Its registry entry leaves with it
/// (`crate::texevents::handle_released`, under the handles' lock: a change
/// that completes on a worker finds the record gone, and shows nothing at
/// the handle again).
pub(super) fn free(m: &mut Mips, handle: u64) {
    let Some((index, _)) = parts(handle) else { return };
    let Some(slot) = m.slots.get_mut(index as usize) else { return };
    if let Some(r) = &slot.record
        && let Some(l) = &r.loaded
        && let Some((_, _, shown)) = &r.shown
        && l.landing.is_none()
        && !l.readback.on_card(shown)
    {
        // Only a release ahead of its upload or relocation needs a search.
        // Leave a hole in the serials, never renumber an in-flight prefix.
        let mut q = OPS.queued.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = q.loaded.iter().position(|&(_, h, _)| h == handle) {
            q.loaded.remove(i);
        }
    }
    if let Some(landing) = slot.record.as_ref().and_then(|r| r.loaded.as_ref()?.landing.as_ref()) {
        // A queued job no longer needs its snapshot. A worker already
        // detiling will fail the identity check at publication.
        drop(landing.claim());
        landing.finish();
    }
    slot.record = None;
    slot.generation = slot.generation.wrapping_add(1).max(1);
    m.free.push_back(index);
    crate::texevents::handle_released(handle);
}

/// A volume growth normally copies the levels from the previous target.
/// A refused change leaves the shown texture coarser (or absent), and any
/// earlier queued change could still be the last one to succeed. If that
/// leaves a gap, use the whole requested suffix from the growth's own read.
/// Detiling a partial volume is still refused. Drops bring no bytes.
///
/// Any other growth brings the levels down to the one the handle will hold
/// when its turn comes ([`held_from`]): after a change that failed that is
/// coarser than the target, and a growth of the levels above the target
/// alone would be refused as well, and every one after it. The front end
/// reads what the change brings ([`change_end`]).
pub(super) fn level_delta(r: &Record, first: u32) -> (u32, u32) {
    let before = r.target;
    if first < before
        && r.key[0] == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 as u32
        && (!r.shown_whole
            || r.shown.as_ref().is_none_or(|(base, ..)| *base > before)
            || r.changes.iter().any(|c| c.first > before))
    {
        return (first, levels_of(r).max(first));
    }
    if first < before {
        return (first, before.max(held_from(r)));
    }
    (first, first)
}

/// The first level the handle holds once its queued changes are through, as
/// far as is known now: one that builds on a level nothing before it brings
/// is dropped ([`advance_until`]), and what was shown stays.
pub(super) fn held_from(r: &Record) -> u32 {
    let shown = r.shown.as_ref().map_or_else(|| levels_of(r), |(base, ..)| *base);
    r.changes.iter().fold(shown, |held, c| if c.found || c.new.1 >= held { c.first } else { held })
}

/// The level the levels end at that the handle's open change brings
/// ([`set_levels`]): the front end reads those from there up. That is the
/// first level the title takes the handle to hold, or a coarser one after a
/// change that failed. `None` for a handle not known, or with no change open.
pub fn change_end(handle: u64) -> Option<u32> {
    with_mips_read(|m| {
        let r = mip_record_ref(m?, handle).ok()?;
        r.changes.back().filter(|c| !c.issued).map(|c| c.new.1)
    })
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// A failed growth can leave the shown texture coarser than the target.
// A partial first upload can lack pieces even at the expected base.
// Only a complete, unshifted 2D read can supply extra levels here.
// A queued predecessor can still fail while we detile. Keep the normal
// delta until every replacement piece is accounted for at publication.
pub(super) fn read_levels(r: &Record, c: &Change, shape: &Shape, offset: u64, len: usize) -> (u32, u32) {
    let layout = shape.layout();
    if offset == 0 && len as u64 >= layout.size && r.range.kind == Kind::InPlace
        && !r.range.shifted && !c.found && c.new.0 < c.new.1 && c.new.1 < layout.desc.mips
        && layout.desc.dimension == larp_formats::texture::Dimension::Tex2d
        && (!r.shown_whole
            || r.shown.as_ref().is_none_or(|(base, ..)| *base > c.new.1)
            || r.changes.front().is_some_and(|front| front.id != c.id))
    {
        return (c.first, layout.desc.mips);
    }
    c.new
}

// Layouts have at most 16 mip levels. Keep a mask of completed title
// levels per slice, with up to four slices inline. A volume uses slice 0.
#[derive(Default)]
pub(super) struct PieceMasks {
    pub(super) by_slice: smallvec::SmallVec<[u16; 4]>,
}

impl PieceMasks {
    pub(super) fn insert(&mut self, (level, slice): (u32, u32)) {
        let Some(bit) = 1u16.checked_shl(level) else { return };
        let slice = slice as usize;
        if slice >= self.by_slice.len() {
            self.by_slice.resize(slice + 1, 0);
        }
        self.by_slice[slice] |= bit;
    }
}

impl Extend<(u32, u32)> for PieceMasks {
    fn extend<T: IntoIterator<Item = (u32, u32)>>(&mut self, pieces: T) {
        for piece in pieces {
            self.insert(piece);
        }
    }
}

// The title can request a range extending past the layout. In particular,
// an exclusive end of 16 must include the top bit without wrapping to 0.
pub(super) fn level_mask((start, end): (u32, u32)) -> u16 {
    let from = |level| u16::MAX.checked_shl(level).unwrap_or(0);
    from(start) & !from(end)
}

pub(super) fn missing_in_range(done: &PieceMasks, levels: (u32, u32), slices: u32) -> usize {
    let mask = level_mask(levels);
    let expected = levels.1.saturating_sub(levels.0) as usize * slices as usize;
    let present: usize = done.by_slice
        .iter()
        .take(slices as usize)
        .map(|bits| (bits & mask).count_ones() as usize)
        .sum();
    expected - present
}

pub(super) fn record_pieces(c: &mut Change, new: (u32, u32), slices: u32, pieces: Vec<(u32, u32)>) {
    // Only a slice belonging to this layout can grow the masks or
    // satisfy the requested-level test at publication.
    c.done.extend(pieces.into_iter().filter(|&(_, slice)| slice < slices));
    if new.1 > c.new.1 && missing_in_range(&c.done, new, slices) == 0 {
        c.new = new;
    }
}

/// The in-place handle's level set becomes the levels from `first` on
/// (fewer than it holds: a growth, whose new levels' reads follow; more: a
/// drop, with no read). The change is open until [`issued`]; the handle
/// shows its levels as before until the change is complete. A change may be
/// opened while an earlier one of the handle still waits for its reads: they
/// complete in the order they were opened.
pub fn set_levels(handle: u64, first: u32) {
    with_mips(|m| {
        let r = match mip_record_in(&mut m.slots, handle) {
            Ok(r) => r,
            Err(kind) => return premise(kind, || format!("set_levels({handle:#x}, {first})")),
        };
        add(if first < r.target { GROWN } else { SHRUNK }, 1);
        let new = level_delta(r, first);
        open_change(&mut m.store, r, first, new);
    });
}

/// Whether the front end makes the storage reads of the handle's open
/// change: not for one whose texture was found in the store (but with
/// [`kept_check`], which reads it to compare). A handle not known reads, as
/// before ([`read_into`] counts it).
pub fn wants_reads(handle: u64) -> bool {
    with_mips_read(|m| match m.map(|m| mip_record_ref(m, handle)) {
        Some(Ok(r)) => kept_check() || !r.changes.back().is_some_and(|c| !c.issued && c.found),
        _ => true,
    })
}

/// The front end made no read of `len` bytes for a change answered from
/// the store (counted).
pub fn not_read(len: u64) {
    add(READS_SAVED, 1);
    add(READ_BYTES_SAVED, len);
}

/// The destination of one read of the handle's open change: real memory of
/// `len` bytes, for the bytes the title's memory held from `offset` (from
/// the value of the memory field) on. The title's read is issued with this
/// address; the bytes that land in it are this module's. Never null: for a
/// handle not known, or with no open change, the bytes are dropped when they
/// have landed (counted, said once).
pub fn read_into(handle: u64, offset: u64, len: u64) -> *mut u8 {
    if len == 0 {
        return std::ptr::NonNull::<u8>::dangling().as_ptr();
    }
    add(READS, 1);
    add(READ_BYTES, len);
    trace::read(len);
    // Made before the handles' lock is taken: other threads wait for that.
    let memory = Memory::for_read(len as usize);
    with_mips(|m| {
        let mut check = None;
        let change = match mip_record(m, handle) {
            Err(kind) => {
                premise(kind, || format!("read_into({handle:#x}, {offset:#x}, {len:#x})"));
                None
            }
            Ok(r) => {
                if offset.saturating_add(len) > r.range.size {
                    let size = r.range.size;
                    premise(PLACE, || {
                        format!("a read {offset:#x}+{len:#x} of handle {handle:#x} runs past its range of {size:#x} bytes")
                    });
                }
                let (key, kind, shifted) = (r.key, r.range.kind, r.range.shifted);
                match r.changes.back_mut().filter(|c| !c.issued) {
                    // A change answered from the store: read only for the
                    // check, which the change does not wait for.
                    Some(c) if c.found => {
                        if let (true, Some(name), Some(shape), Some(hosted)) =
                            (kept_check(), c.name, c.shape.clone(), c.hosted.clone())
                        {
                            check = Some(Box::new(Check {
                                name,
                                key,
                                kind,
                                shifted,
                                first: c.first,
                                new: c.new,
                                shape,
                                hosted,
                                expected: c.found_hashes.clone(),
                            }));
                        } else {
                            premise(KEPT_READ, || {
                                format!("read_into({handle:#x}, {offset:#x}, {len:#x}) of a change answered from the store")
                            });
                        }
                        None
                    }
                    Some(c) => {
                        c.open += 1;
                        Some(c.id)
                    }
                    None => {
                        premise(NO_CHANGE, || format!("read_into({handle:#x}, {offset:#x}, {len:#x}) with no change open"));
                        None
                    }
                }
            }
        };
        let at = memory.at;
        m.buffers.insert(
            at as usize,
            Buffer { handle, change, offset, memory, landed: BTreeMap::new(), covered: 0, failed: false, check },
        );
        BUFFERS.fetch_add(1, Relaxed);
        at
    })
}

/// Every read of the handle's open change has been asked for
/// ([`read_into`]). Publication also waits for a usable host texture. A
/// read-free drop may finish on the creation worker after this returns.
pub fn issued(handle: u64) {
    let mut pending = None;
    with_mips(|m| {
        let r = match mip_record_in(&mut m.slots, handle) {
            Ok(r) => r,
            Err(kind) => return premise(kind, || format!("issued({handle:#x})")),
        };
        match r.changes.iter_mut().rev().find(|c| !c.issued) {
            Some(c) => c.issued = true,
            None => return premise(NO_CHANGE, || format!("issued({handle:#x}) with no change open")),
        }
        pending = advance_ready(&mut m.store, handle, r);
    });
    if let Some(job) = pending {
        // An in-place drop is issued immediately, without a storage read
        // to hide resource creation. Keep that work off the title thread.
        if job.drop_only && texture_maker().is_some_and(|maker| {
            maker.give(TextureJob::Confirm(job.clone())) == Given::Queued
        }) {
            return;
        }
        // The bounded worker may be full or unavailable. A confirmation
        // is mandatory, unlike speculative creation.
        confirm_allocations(Some(job));
    }
}

/// Whether a read or its allocation confirmation is pending (the title's question
/// before it releases or drops: `tex_mip_release_ready_q`,
/// `tex_mip_drop_ready_q` are true when this is false).
pub fn reads_pending(handle: u64) -> bool {
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| mip_record_ref(m, handle)) {
        Ok(r) => r.changes.iter().any(|c| c.open > 0),
        Err(kind) => {
            premise(kind, || format!("reads_pending({handle:#x})"));
            false
        }
    })
}

/// The handle is the title's no longer. Its texture is freed when no
/// submission in flight can read it and no slot shows it.
pub fn release(handle: u64) {
    with_mips(|m| {
        let r = match mip_record_in(&mut m.slots, handle) {
            Ok(r) => r,
            Err(kind) => return premise(kind, || format!("release({handle:#x})")),
        };
        if r.changes.iter().any(|c| c.open > 0) {
            premise(UNLANDED, || format!("handle {handle:#x} released with reads still to land (dropped as they land)"));
        }
        add(RELEASED, 1);
        let_go(&mut m.store, r);
        free(m, handle);
    });
}

/// The store's textures `r` uses (its found changes', the one it shows) are
/// let go: those no other user holds are kept ([`Store::release`]).
pub(super) fn let_go(store: &mut Store, r: &Record) {
    for c in r.changes.iter().filter(|c| c.found) {
        if let (Some(name), Some(hosted)) = (c.name, &c.hosted) {
            store.release(name, hosted);
        }
    }
    if let (Some(name), Some((_, _, hosted))) = (r.shown_name, &r.shown) {
        store.release(name, hosted);
    }
}

/// The title's view write for a texture whose memory field is a handle: the
/// arguments of the console's device method 0x230 as the title's view writer
/// built them (`resource` the texture's description, `desc` the view's, with
/// the handle where the address was: words 10 and 11), and the slot. The
/// slot is made at the next submission after the texture's copies; a handle
/// with no texture yet, or not known, gets a null slot.
///
/// # Safety
/// `resource` and `desc` are readable for the call; `slot` is a descriptor
/// slot the title owns, or 0.
pub unsafe extern "system" fn view(resource: *const [u32; 14], desc: *const [u32; 16], slot: u64) {
    if resource.is_null() || desc.is_null() {
        premise(UNKNOWN, || "a view of a handle with no description".into());
        return;
    }
    // SAFETY: the caller's descriptions.
    let (resource, desc) = unsafe { (resource.read_unaligned(), desc.read_unaligned()) };
    view_of(&resource, &desc, slot, false);
}

/// [`view`], also for device method 0x230 called with a handle
/// (`via_device`: a view writer the front end does not replace; counted).
pub(crate) fn view_of(resource: &[u32; 14], desc: &[u32; 16], slot: u64, via_device: bool) {
    let _zone = larp_tracy::zone_fine!("mips: a view of a handle");
    let handle = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    add(if via_device { VIEWS_DEVICE } else { VIEWS }, 1);
    let first = crate::resource::first_mip(desc);
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| record_ref(m, handle)) {
        Err(kind) => premise(kind, || format!("a view of {handle:#x} at slot {slot:#x}")),
        Ok(r) => {
            if crate::resource::placed_desc_key(resource) != r.key {
                let (texinfo, class) = (r.range.texinfo, r.range.class);
                premise(OTHER_DESC, || {
                    format!(
                        "a view of handle {handle:#x} (texinfo {texinfo:#x}, class {class:#x}) with description \
                         {resource:x?}, not the handle's {:x?}",
                        r.key
                    )
                });
            }
            if slot != 0 && let Some(loading) = &r.loaded {
                loading.needed(handle);
            }
            // Levels below those shown that a change still on its way
            // brings: the title swapped them in before their reads landed.
            if let Some((shown, ..)) = r.shown
                && first < shown
                && r.changes.iter().any(|c| c.first <= first)
            {
                premise(UNLANDED, || {
                    format!("a view of handle {handle:#x} from level {first}, whose reads have not all landed (shown from {shown})")
                });
            }
        }
    });
    if slot != 0 {
        crate::descriptor::write_mip_view(slot, View::Placed(false, *resource, *desc));
    }
}

/// Where a storage request's destination `[at, at + len)` lies.
pub enum Destination {
    /// In title memory (none of this module's).
    Title,
    /// Inside a transient buffer ([`read_into`]): written there, in the
    /// memory the hold keeps until the request has ended ([`landed`]).
    Buffer(Hold),
    /// At a handle, or partly inside a buffer: no memory to write (counted,
    /// said once).
    Refused,
}

/// Where the storage queue writes a request's bytes, asked when the request
/// is enqueued and kept with it to its end (`larp_hle` dstorage
/// `enqueue_request`, `into_destination`, [`landed`]): from then on the
/// request names the memory, so a buffer's memory is held from then on.
pub fn destination(at: usize, len: usize) -> Destination {
    if is_handle(at as u64) {
        premise(OUTSIDE, || format!("a read names {at:#x}+{len:#x}: a handle, as its destination"));
        return Destination::Refused;
    }
    if BUFFERS.load(Relaxed) == 0 {
        return Destination::Title;
    }
    let end = at.saturating_add(len);
    let found = with_mips_read(|m| {
        let Some(m) = m else {
            return Some(Destination::Title);
        };
        // Live allocations are disjoint. A hit needs only the predecessor
        // lookup, including when a request crosses its end (refused).
        if let Some((&a, b)) = m.buffers.range(..=at).next_back()
            && at < a + b.memory.len
        {
            return (end <= a + b.memory.len).then(|| Destination::Buffer(Hold { memory: b.memory.clone(), from: at - a, len }));
        }
        m.buffers.range(at..end).next().is_none().then_some(Destination::Title)
    });
    found.unwrap_or_else(|| {
        premise(OUTSIDE, || format!("a read into {at:#x}+{len:#x} runs past a mip handle's buffer"));
        Destination::Refused
    })
}

/// Adds `[from, to)` to `landed` (a buffer's pieces landed: disjoint ranges,
/// start to end), joined with those it meets or touches: the bytes it adds
/// to those covered, and whether it meets bytes already landed.
pub(super) fn cover(landed: &mut BTreeMap<usize, usize>, from: usize, to: usize) -> (usize, bool) {
    let joined: smallvec::SmallVec<[(usize, usize); 2]> =
        landed.range(..=to).rev().take_while(|&(_, &end)| end >= from).map(|(&s, &e)| (s, e)).collect();
    let (mut start, mut end, mut before, mut twice) = (from, to, 0, false);
    for (s, e) in joined {
        landed.remove(&s);
        twice |= s < to && e > from;
        before += e - s;
        start = start.min(s);
        end = end.max(e);
    }
    landed.insert(start, end);
    (end - start - before, twice)
}
