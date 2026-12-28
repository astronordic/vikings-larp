//! Objects and arenas a handle can stand for.

use super::*;

/// The answer to an object asked for at a handle (`crate::resource`
/// `create_at_address`, device method 0x428).
pub(crate) enum AtHandle {
    /// A mip handle, or one not known: success with no object, as before.
    Mip,
    /// A loaded handle: an object whose texture is this one, in this
    /// resting state (a host resource state).
    Loaded(ID3D12Resource, u32),
    /// Refused (said).
    Refused,
}

/// An object of description `words` in initial layout `layout` (the title's
/// barrier layout) asked for at `handle`. At a loaded handle the object
/// names the handle from here until [`object_gone`] (also when its texture
/// cannot be made: then it is gone here).
pub(crate) fn object_asked(handle: u64, words: &[u32; 14], layout: u32) -> AtHandle {
    let hosted = with_mips(|m| {
        let r = match record(m, handle) {
            Ok(r) => r,
            Err(kind) => {
                add(OBJECTS_ASKED, 1);
                premise(kind, || format!("a resource object asked for at {handle:#x}"));
                return Err(AtHandle::Mip);
            }
        };
        if r.loaded.is_none() {
            add(OBJECTS_ASKED, 1);
            return Err(AtHandle::Mip);
        }
        let texinfo = r.range.texinfo;
        // The description's layout word (11) names how the memory at the
        // address is tiled. The title leaves it 0 where the place named
        // one, in the place's own tracked path (`tex_create_d3d_resource`,
        // its description made with no swizzle allowed, 0x14193E066) and in
        // the promotion of a placed texture
        // (`tex_ensure_d3d_resource_at_address` 0x1456F7FC0): the object is
        // of the same texels, which the handle's texture holds detiled, so
        // a 0 there is the handle's own.
        let mut asked = crate::resource::placed_desc_key(words);
        if asked[11] == 0 {
            asked[11] = r.key[11];
        }
        if asked != r.key {
            premise(OTHER_DESC, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) with description \
                     {words:x?}, not the handle's {:x?}: refused",
                    r.key
                )
            });
            return Err(AtHandle::Refused);
        }
        // The layouts that write: render target, unordered access, depth
        // write, copy and resolve destination, and the queue-specific
        // unordered access and copy destination ones.
        const WRITES: [u32; 9] = [2, 3, 4, 8, 10, 20, 23, 26, 29];
        if WRITES.contains(&layout) {
            premise(LAYOUT, || {
                format!(
                    "a resource object asked for at loaded handle {handle:#x} (texture {texinfo:#x}) in layout {layout}, \
                     which writes"
                )
            });
        }
        let Some((_, _, hosted)) = r.shown.clone() else {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, which has no texture: refused"));
            return Err(AtHandle::Refused);
        };
        if let Some(l) = r.loaded.as_mut() {
            l.objects += 1;
        }
        Ok(hosted)
    });
    let hosted = match hosted {
        Ok(hosted) => hosted,
        Err(answer) => return answer,
    };
    // Made outside the handles' lock (the object names the handle already,
    // so it lives meanwhile).
    match hosted.texture(crate::texevents::Maker::Slot) {
        Some(texture) => {
            // The reference acquired above pins the record. Invalidate before
            // publishing the object, even if it starts in a read-only layout.
            with_mips(|m| {
                if let Ok(r) = record(m, handle)
                    && let Some(l) = r.loaded.as_mut()
                {
                    l.invalidate_rows();
                    l.needed(handle);
                }
            });
            add(OBJECTS_MADE, 1);
            AtHandle::Loaded(texture.clone(), hosted.rest().0 as u32)
        }
        None => {
            premise(PLACE, || format!("a resource object asked for at loaded handle {handle:#x}, whose texture the host did not make: refused"));
            object_gone(handle);
            AtHandle::Refused
        }
    }
}

/// The layer's object at loaded handle `handle` is gone (the title's last
/// Release landed, or the object was refused): it names the handle no
/// more.
pub(crate) fn object_gone(handle: u64) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        l.objects = l.objects.saturating_sub(1);
        if !l.told || l.field || l.objects > 0 {
            return;
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}

/// The title mapped the layer's object at loaded handle `handle`: it is
/// given the handle, which faults where it is used as an address.
pub(crate) fn object_mapped(handle: u64) {
    premise(MAPPED, || format!("the resource object at loaded handle {handle:#x} was mapped: given the handle"));
}

/// A texture view (`view`) or object of the title's, of description `desc`,
/// at `address` in the streaming arena. A resource's texture there is a
/// loaded texture, at its handle; the title's kind-3 external allocations
/// are in the arena too and hold textures of their own at their address
/// (the video planes, the composed sets, the render targets made in them),
/// which no place
/// covers. So the premise is broken by a texture in a resource's physical
/// chunk: one already placed (a streamed final range,
/// `crate::streamed::placed`), or one this thread's place is making, which
/// is known only at its end ([`placed_arena_textures`]): the texture is
/// noted for this thread until then.
pub(crate) fn arena_texture(address: u64, view: bool, desc: &[u32; 14]) {
    if crate::finals::in_class(crate::finals::Class::Streamed, address as usize) {
        in_chunk(address, view, desc);
        return;
    }
    ARENA_NOTES.with(|n| {
        let mut n = n.borrow_mut();
        if n.len() == ARENA_NOTED {
            n.pop_front();
        }
        n.push_back((address, view, *desc));
    });
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's physical chunks): the arena textures noted on this thread
/// since its last place that lie in one of them break the premise; the
/// notes go, whatever they were.
pub(crate) fn placed_arena_textures(chunks: &[(usize, usize)]) {
    let notes = ARENA_NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    for (address, view, desc) in notes {
        let at = address as usize;
        if chunks.iter().any(|&(c, n)| at >= c && at - c < n) {
            in_chunk(address, view, &desc);
        }
    }
}

/// A texture of the title's in a resource's chunk ([`arena_texture`]).
/// Beside the premise's count, each kind and description is said the first
/// time it is seen, so a run names what the title makes there (the first
/// [`ARENA_SAID`] of them).
pub(super) fn in_chunk(address: u64, view: bool, desc: &[u32; 14]) {
    let kind = if view { "view" } else { "object" };
    premise(ARENA, || format!("a texture {kind} at {address:#x}, in a resource's chunk, of description {desc:x?}"));
    let mut seen = ARENA_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < ARENA_SAID && seen.insert((view, *desc)) {
        tracing::debug!(
            "mip handles: a texture {kind} in a resource's chunk of a description not seen there before \
             (number {} of at most {ARENA_SAID} said): at {address:#x}, description {desc:x?}",
            seen.len()
        );
    }
}

/// How many distinct textures in a resource's chunk [`in_chunk`] says.
pub(super) const ARENA_SAID: usize = 64;
pub(super) static ARENA_SEEN: Mutex<BTreeSet<(bool, [u32; 14])>> = Mutex::new(BTreeSet::new());

/// The arena textures a thread notes at most until its next place ends:
/// the oldest go first (a thread that never places, a view writer, holds
/// no more).
pub(super) const ARENA_NOTED: usize = 256;

thread_local! {
    /// The arena textures not in a placed chunk made on this thread since
    /// its last place ended ([`arena_texture`]): address, view, description.
    pub(super) static ARENA_NOTES: std::cell::RefCell<VecDeque<(u64, bool, [u32; 14])>> =
        const { std::cell::RefCell::new(VecDeque::new()) };
}

/// Only under `MIPS.write()`, including before any CPU read of a loaded
/// level. Detach the submitted prefix before dropping any D3D resources.
pub(super) fn drain_sent(m: &mut Mips) {
    let end = SENT.load(Acquire);
    let start = APPLIED.load(Relaxed);
    if start == end {
        return;
    }
    let ready = {
        let mut q = OPS.queued.lock().unwrap_or_else(|e| e.into_inner());
        let n = q.loaded.partition_point(|&(serial, ..)| serial <= end);
        q.loaded.drain(..n).collect::<Vec<_>>()
    };
    for (_, handle, hosted) in ready {
        if let Ok(r) = record(m, handle)
            && let Some(l) = r.loaded.as_mut()
        {
            l.readback.submitted(&hosted);
        }
    }
    APPLIED.store(end, Relaxed);
}

pub(super) fn try_drain_sent() -> bool {
    let mut guard = match MIPS.try_write() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    drain_sent(guard.get_or_insert_with(Mips::default));
    true
}

/// Uploaded levels can be read on the card after their command list is
/// submitted (larpcity/larp#5698). G3 (VODKA v0.7.7 `c4a948a`): never wait
/// for `MIPS` on the submitting thread. Publish the taken prefix, apply it
/// now if the lock is free, else wake a worker; every `with_mips` applies a
/// published prefix first. There is no per-submit backlog: the prefix
/// covers all earlier batches, and the worker needs at most one
/// outstanding wake, including behind a raw maintenance lock.
pub(crate) fn sent(handles: &[u64]) {
    if handles.is_empty() {
        return;
    }
    let end = OPS.taken.load(Relaxed);
    if SENT.load(Relaxed) == end {
        return;
    }
    SENT.store(end, Release);
    if try_drain_sent() {
        return;
    }
    // Publish before try_write. Clear the wake bit before draining: a
    // racing publisher either joins this wake (the swap acquires its
    // prefix), or schedules another, even if the worker is still busy.
    static DRAIN: OnceLock<Option<Ahead<()>>> = OnceLock::new();
    static WAKING: AtomicBool = AtomicBool::new(false);
    let worker = DRAIN.get_or_init(|| {
        Ahead::start("larp-mip-sent", 1, |()| {
            WAKING.swap(false, Acquire);
            with_mips(|_| ());
        })
    });
    if let Some(worker) = worker
        && !WAKING.swap(true, Release)
    {
        let _ = worker.give(());
    }
}

/// A reader's plain image of title level `level` of loaded handle
/// `handle`'s texture: tight rows (of blocks), slices in order. From its
/// upload memory after any deferred detile finishes and while the drain
/// has not sent its upload; else copied into a read-back buffer by the
/// layer's own list on the graphics queue, behind the upload, which this
/// thread waits for (`Host::read_now`). The texture is in its resting
/// state, which a copy reads, as no list moves a texture with no object.
/// None, with the premise said: not a live loaded handle, a texture with a
/// resource object (its state is the title's lists'), a level not held.
pub fn level_image(handle: u64, level: u32) -> Option<CpuImage> {
    read_level(handle, level, false).ok()
}

/// Row reconstruction needs the failure reason for its per-handle warning.
/// Other CPU readers only need the existing per-kind diagnostic.
pub(super) fn read_level(handle: u64, level: u32, detail: bool) -> Result<CpuImage, String> {
    let _zone = larp_tracy::zone!("mips: a loaded level's image");
    enum Got {
        Image(CpuImage),
        Card(Arc<Hosted>, Plan),
        Wait(Arc<Landing>),
    }
    let look = || with_mips(|m| {
        let r = record(m, handle).map_err(|kind| unread(kind, detail, || format!("level_image({handle:#x}, {level})")))?;
        let texinfo = r.range.texinfo;
        let Some(l) = r.loaded.as_ref() else {
            return Err(unread(OTHER_KIND, detail, || format!("level_image({handle:#x}, {level}) of a mip handle")));
        };
        if l.objects > 0 {
            return Err(unread(READ_OBJECT, detail, || {
                format!("level {level} of loaded texture {texinfo:#x} (handle {handle:#x}) asked for: it has a resource object")
            }));
        }
        let Some((_, shape, hosted)) = r.shown.clone() else {
            return Err(unread(NOT_READ, detail, || format!("level {level} of loaded handle {handle:#x} asked for: it has no texture")));
        };
        if let Some(landing) = &l.landing {
            return Ok(Got::Wait(landing.clone()));
        }
        let Some(plan) = plan(&shape, &hosted, level) else {
            return Err(unread(NOT_READ, detail, || format!("level {level} of loaded handle {handle:#x} asked for: it does not hold it")));
        };
        let missing = |sub| unread(NOT_READ, detail, || {
            format!("level {level} of loaded handle {handle:#x} asked for: subresource {sub} was not detiled")
        });
        match l.readback.for_parts(&plan.parts).map_err(missing)? {
            Readback::Upload(u, _) => {
                // Each piece where the detiling put it.
                let mut at = Vec::with_capacity(plan.parts.len());
                for &(sub, _) in &plan.parts {
                    let Some(&(_, f)) = u.copies.iter().find(|c| c.0 == sub) else {
                        return Err(missing(sub));
                    };
                    at.push((sub, f));
                }
                // SAFETY: the upload memory's mapping holds each footprint
                // (the buffer is kept under the lock held here).
                let bytes = unsafe { tight(u.base, &at, plan.rows, plan.row_bytes) };
                add(IMAGES_UPLOAD, 1);
                Ok(Got::Image(plan.image(bytes)))
            }
            // The replacement has identical footprints. The source is the
            // one whose copy is already on the graphics queue.
            Readback::Card(source, _) => Ok(Got::Card(source.clone(), plan)),
            Readback::Unavailable => Err(unread(NOT_READ, detail, || {
                format!("level {level} of loaded handle {handle:#x} asked for: it had no upload memory")
            })),
        }
    });
    let (hosted, plan) = loop {
        match look()? {
            Got::Image(image) => return Ok(image),
            Got::Card(hosted, plan) => break (hosted, plan),
            Got::Wait(landing) => {
                let began = std::time::Instant::now();
                landing.wait();
                add(LANDING_US, began.elapsed().as_micros() as u64);
            }
        }
    };
    let began = std::time::Instant::now();
    let host = crate::host::host();
    let texture = hosted.made();
    let read = host.zip(texture).and_then(|(host, texture)| host.read_now(texture, &plan.parts, plan.total));
    add(WAIT_US, began.elapsed().as_micros() as u64);
    let Some(bytes) = read else {
        let cause = if host.is_none() {
            "there is no host"
        } else if texture.is_none() && hosted.unmade() {
            "host texture creation failed"
        } else if texture.is_none() {
            "its texture is not made"
        } else {
            "the copy or its wait failed"
        };
        return Err(unread(NOT_READ, detail, || {
            format!("level {level} of loaded handle {handle:#x} could not be read back from the card ({cause})")
        }));
    };
    add(IMAGES_CARD, 1);
    // SAFETY: the read-back buffer's bytes hold each footprint.
    let bytes = unsafe { tight(bytes.as_ptr(), &plan.parts, plan.rows, plan.row_bytes) };
    Ok(plan.image(bytes))
}

/// The start of a loaded texture's memory for the linear CPU row reader.
/// A short placement can still contain a complete row terminated early.
/// Otherwise, if the prefix is unavailable, rebuild the requested levels
/// with their original layout. Only successful reads are cached.
pub fn memory_start(handle: u64, len: usize) -> Result<Arc<[u8]>, String> {
    enum Source {
        Saved(Arc<[u8]>),
        Rebuild(Arc<Shape>, u64),
    }
    let source = with_mips(|m| {
        let r = record(m, handle).map_err(|kind| unread(kind, true, || format!("reading rows of handle {handle:#x}")))?;
        let Some(l) = &r.loaded else {
            return Err(unread(OTHER_KIND, true, || format!("reading rows of mip handle {handle:#x}")));
        };
        if let Some(bytes) = &l.row_prefix
            && bytes.len() >= len.min(r.range.size as usize)
        {
            return Ok(Source::Saved(bytes.clone()));
        }
        if l.objects > 0 {
            return Err(unread(READ_OBJECT, true, || format!("loaded handle {handle:#x} has a resource object")));
        }
        let Some((_, shape, _)) = &r.shown else {
            return Err(unread(NOT_READ, true, || format!("loaded handle {handle:#x} has no texture")));
        };
        Ok(Source::Rebuild(shape.clone(), l.row_epoch))
    })?;
    let (shape, epoch) = match source {
        Source::Saved(bytes) => return Ok(bytes),
        Source::Rebuild(shape, epoch) => (shape, epoch),
    };
    let _zone = larp_tracy::zone!("mips: a loaded texture's memory rebuilt");
    let layout = shape.layout();
    let len = len.min(layout.size as usize);
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let mut tiled = vec![0u8; layout.size as usize];
    for level in 0..layout.desc.mips.min(layout.mips.len() as u32) {
        let mut image = None;
        for slice in 0..slices {
            if place(layout, level, slice).0 >= len as u64 {
                continue;
            }
            let i: &CpuImage = match image {
                Some(ref i) => i,
                None => image.insert(read_level(handle, level, true)?),
            };
            let slice_bytes = i.row_bytes as usize * i.rows as usize;
            let rows = if three_d { i.bytes.get(..) } else { i.bytes.get(slice as usize * slice_bytes..) };
            let put = rows.map(|rows| layout.tile(&mut tiled, level, slice, rows, i.row_bytes as usize, slice_bytes));
            if !matches!(put, Some(Ok(()))) {
                return Err(unread(NOT_READ, true, || {
                    format!("the memory of loaded handle {handle:#x} asked for: level {level} of slice {slice} is not put back by its layout ({put:?})")
                }));
            }
        }
    }
    let bytes: Arc<[u8]> = Arc::from(&tiled[..len]);
    // Readback ran without the handles' lock. Never repopulate the cache
    // if an object could have changed the texture in the meantime.
    with_mips(|m| {
        let r = record(m, handle).map_err(|kind| unread(kind, true, || format!("finishing row read of handle {handle:#x}")))?;
        let Some(l) = &mut r.loaded else {
            return Err(unread(OTHER_KIND, true, || format!("finishing row read of mip handle {handle:#x}")));
        };
        if l.row_epoch != epoch {
            return Err(unread(READ_OBJECT, true, || format!("loaded handle {handle:#x} changed during row readback")));
        }
        if l.row_prefix.as_ref().is_none_or(|old| old.len() < bytes.len()) {
            l.row_prefix = Some(bytes.clone());
        }
        Ok(bytes)
    })
}
