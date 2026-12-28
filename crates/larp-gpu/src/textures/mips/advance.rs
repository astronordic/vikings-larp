//! Allocations brought to the levels the title asked for.

use super::*;

pub(super) fn advance_ready(store: &mut Store, handle: u64, r: &mut Record) -> Option<Allocation> {
    advance_until(store, handle, r, exchange, true)
}

// Device-free fixtures supply inert Hosted identities for successful copies.
#[cfg(test)]
pub(super) fn advance(store: &mut Store, handle: u64, r: &mut Record) {
    advance_with(store, handle, r, exchange);
}

#[cfg(test)]
pub(super) fn advance_with(
    store: &mut Store,
    handle: u64,
    r: &mut Record,
    show: impl FnMut(u64, &Record, u32, Arc<Shape>, Arc<Hosted>, Vec<Op>),
) {
    assert!(advance_until(store, handle, r, show, false).is_none());
}

pub(super) fn advance_until(
    store: &mut Store,
    handle: u64,
    r: &mut Record,
    mut show: impl FnMut(u64, &Record, u32, Arc<Shape>, Arc<Hosted>, Vec<Op>),
    confirm: bool,
) -> Option<Allocation> {
    while let Some(c) = r.changes.front_mut().filter(|c| c.issued && c.open == 0) {
        let drop_only = c.new.0 == c.new.1;
        if !c.found {
            let shown = r.shown.as_ref().map(|(base, ..)| *base);
            // A failed growth can leave the actual source coarser than the
            // target. A delta relying on missing levels cannot replace it.
            let gap = c.shape.as_ref().is_some_and(|shape| c.new.1 < shape.layout().desc.mips)
                && shown.is_none_or(|base| base > c.new.1);
            // A widened recovery read can supply extra retained pieces
            // while failing to detile any of the requested new levels.
            let requested = level_mask(c.new);
            let no_new = !drop_only && !c.done.by_slice.iter().any(|bits| bits & requested != 0);
            if gap || (drop_only && shown == Some(c.first)) || no_new {
                r.changes.pop_front();
                continue;
            }
        }
        if confirm && let Some(hosted) = &c.hosted
            && hosted.made().is_none() && !hosted.unmade()
        {
            // A failed slice has already ruled this change out. Do not
            // wait for or initiate allocation on the storage thread.
            if !c.found && let Some(shape) = &c.shape {
                let layout = shape.layout();
                let volume = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
                if (volume || r.shown_whole)
                    && (c.first >= layout.desc.mips
                        || missing_pieces(shape, c.new, &c.done) != 0)
                {
                    r.changes.pop_front();
                    continue;
                }
            }
            // Keep reads_pending true and this FIFO head exclusively ours
            // while the lock is released. Later changes cannot pass it.
            c.open = 1;
            return Some(Allocation { handle, id: c.id, hosted: hosted.clone(), drop_only });
        }
        let Some(c) = r.changes.pop_front() else { break };
        complete(store, handle, r, c, &mut show);
    }
    None
}

pub(super) fn missing_pieces(shape: &Shape, new: (u32, u32), done: &PieceMasks) -> usize {
    let layout = shape.layout();
    let volume = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if volume { 1 } else { layout.slices };
    missing_in_range(done, (new.0, new.1.min(layout.desc.mips)), slices)
}

pub(super) fn retained_levels(first: u32, end: u32, new: (u32, u32)) -> std::iter::Peekable<impl Iterator<Item = u32>> {
    (first..end).filter(move |level| !(new.0..new.1).contains(level)).peekable()
}

/// The change `c` of `handle` is complete: the levels it keeps are copied on
/// the card from the texture the handle shows into its own, which the
/// handle shows from now on, and the drain makes the slots showing the
/// handle again after those copies. Its texture enters the store if it
/// holds every piece of its levels; the texture shown before is let go
/// ([`Store::release`]). A change found in the store shows its texture with
/// no copy (module comment, "Kept textures": the order).
pub(super) fn complete(
    store: &mut Store,
    handle: u64,
    r: &mut Record,
    c: Change,
    show: impl FnOnce(u64, &Record, u32, Arc<Shape>, Arc<Hosted>, Vec<Op>),
) {
    let at = c.at;
    let (Some(shape), Some(hosted)) = (c.shape, c.hosted) else { return };
    if hosted.unmade() {
        if c.found && let Some(name) = c.name {
            store.release(name, &hosted);
        }
        return;
    }
    if c.found {
        let Some(name) = c.name else { return };
        // The texture it shows already: the change's hold is let go.
        if r.shown.as_ref().is_some_and(|(_, _, h)| Arc::ptr_eq(h, &hosted)) {
            store.release(name, &hosted);
            return;
        }
        show(handle, r, c.first, shape.clone(), hosted.clone(), Vec::new());
        trace::shown(at, true);
        if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
            store.release(old_name, old);
        }
        r.shown = Some((c.first, shape, hosted));
        (r.shown_name, r.shown_whole, r.shown_hashes) = (Some(name), true, c.found_hashes);
        return;
    }
    let layout = shape.layout();
    let three_d = layout.desc.dimension == larp_formats::texture::Dimension::Tex3d;
    let slices = if three_d { 1 } else { layout.slices };
    let missing = missing_pieces(&shape, c.new, &c.done);
    if missing > 0 {
        premise(PLACE, || {
            format!(
                "handle {handle:#x}: {missing} of the (level, slice) pieces of levels {}..{} it brings were in no read \
                 whole: not uploaded",
                c.new.0, c.new.1
            )
        });
    }
    // Whether it will hold every piece of its levels, and their hashes.
    let mut whole = missing == 0;
    let mut hashes = c.hashes;
    let mut copy = None;
    let mut kept = retained_levels(c.first, layout.desc.mips, c.new);
    if kept.peek().is_some() {
        match &r.shown {
            Some((_, old_shape, old)) => {
                whole &= r.shown_whole;
                let mut subresources = Vec::new();
                let mut lacking = 0;
                let mut bytes = 0;
                // Only diagnostics and tracing consume this byte count.
                // CopyTextureRegion needs just the subresource indices.
                let count_bytes = cfg!(feature = "diagnostics") || trace::on();
                for level in kept {
                    for slice in 0..slices {
                        match (subresource(old_shape, old, level, slice), subresource(&shape, &hosted, level, slice)) {
                            (Some(from), Some(to)) => {
                                subresources.push((from, to));
                                if count_bytes {
                                    bytes += shape.mip_footprint(to, || footprint(hosted.desc(), to)).map_or(0, |f| f.3);
                                }
                                if let Some(&h) = r.shown_hashes.as_ref().and_then(|h| h.get(&(level, slice))) {
                                    hashes.insert((level, slice), h);
                                }
                            }
                            _ => lacking += 1,
                        }
                    }
                }
                if lacking > 0 {
                    whole = false;
                    premise(PLACE, || format!("handle {handle:#x}: {lacking} pieces of the levels it keeps are not in its texture"));
                }
                if !subresources.is_empty() {
                    copy = Some((old, subresources, bytes));
                }
            }
            None => {
                whole = false;
                premise(PLACE, || {
                    let kept: Vec<_> = kept.collect();
                    format!("handle {handle:#x} keeps levels {kept:?} it never held (its first change brought none): not uploaded")
                });
            }
        }
    }
    // The view exposes every array slice. A failed read of one slice
    // must not displace the complete source for later retained copies.
    // Preserve the initial 2D fallback when only some pieces are present.
    if (three_d || r.shown_whole) && (!whole || c.first >= layout.desc.mips) {
        return;
    }
    let mut ops = Vec::new();
    if let Some((old, subresources, bytes)) = copy {
        add(CARD_COPIES, subresources.len() as u64);
        add(CARD_BYTES, bytes);
        trace::copied(bytes);
        ops.push(Op::Copy { from: old.clone(), into: hosted.clone(), subresources });
    }
    show(handle, r, c.first, shape.clone(), hosted.clone(), ops);
    trace::shown(at, false);
    let hashes = kept_check().then(|| Arc::new(hashes));
    let indexed = match c.name {
        Some(name) if whole => store.enter(name, r.key, &hosted, hashes.clone()).then_some(name),
        _ => None,
    };
    if let (Some(old_name), Some((_, _, old))) = (r.shown_name, &r.shown) {
        store.release(old_name, old);
    }
    r.shown = Some((c.first, shape, hosted));
    (r.shown_name, r.shown_whole, r.shown_hashes) = (indexed, whole, hashes);
}

/// `hosted` (of `shape`, from title level `first`) is `handle`'s texture
/// from now on, after `ops`: the registry's entry and the ops under the
/// queue's lock, so a drain takes both or neither (its making of the
/// handle's slots finds the new entry). A texture no drain has sent waits
/// behind the handle's entry until the drain that takes these ops has
/// sent them (`crate::texevents::handle_shows`, `handles_sent`): that drain
/// finds it waiting, as the registry has it before the ops are queued.
pub(super) fn exchange(handle: u64, r: &Record, first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>, mut ops: Vec<Op>) {
    ops.push(Op::Shows { handle, hosted: hosted.clone() });
    add(EXCHANGED, 1);
    OPS.publish(|queued| {
        if r.loaded.is_some() {
            queued.loaded_show(handle, &hosted);
        }
        crate::texevents::handle_shows(handle, r.key, first, shape, hosted);
        queued.extend(ops, pace_budget() != 0 && !optional_upgrade(r.shown.as_ref(), first));
    });
}

/// A plain image of a texture's level ([`cpu_image`]: level 0;
/// [`level_image`]: the level asked for): tight rows (of blocks for a
/// block-compressed format), slices in order.
#[derive(Clone, Debug)]
pub struct CpuImage {
    pub bytes: std::sync::Arc<[u8]>,
    /// The level's width and height in texels, and its depth (a volume's)
    /// or slices.
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    /// The bytes of one row (of blocks) in `bytes`, and the rows of a slice.
    pub row_bytes: u32,
    pub rows: u32,
}

/// The plain image of level 0 kept for a handle handed out with
/// [`Range::cpu_read`]; none while level 0 has not been detiled for it.
pub fn cpu_image(handle: u64) -> Option<CpuImage> {
    with_mips_read(|m| match m.map_or(Err(UNKNOWN), |m| mip_record_ref(m, handle)) {
        Ok(r) => r.cpu_image.clone(),
        Err(kind) => {
            premise(kind, || format!("cpu_image({handle:#x})"));
            None
        }
    })
}

// ---------------------------------------------------------------------------
// Kept textures (module comment).

/// Frames after a drop when its bytes are taken to be free space of the
/// heaps by the allocator's own count: the slots that showed the texture keep it for up to
/// `crate::texevents`' two frames of linger, and its memory goes when the
/// submissions running at the drop have finished (`crate::host::retire`).
pub(super) const GOING_FRAMES: u64 = 3;
