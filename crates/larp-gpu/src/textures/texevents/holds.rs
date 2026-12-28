//! Textures held for the lists and slots that show them.

use super::*;

/// Whether the host slot of the title slot at `handle`, about to be made
/// from the record `key` naming `view` (a record of the registry's,
/// [`takes`]), keeps showing what it shows instead (`crate::descriptor::
/// host` `HostHeap::mirror`, every path that makes a slot: the drain's,
/// a bind's (`for_draw`), a copy's).
///
/// The host writes a slot from the CPU, and the root signatures declare
/// their tables' descriptors volatile: a list reads the slot when it runs.
/// A list of a submission sent before the copy into the new texture can run
/// after the write and before the copy: it would read the new texture
/// unfilled and in the copy state. Such a write waits while the slot shows
/// the same texture at other levels, or at the same levels at another
/// address or in a host texture made since (the title's own slot rewritten
/// by a mip swap-in or drop, a fresh range's swap-in, a drop and a load
/// back, [`same_but_place`]), which every list can read:
/// the slot is held on it
/// until the new texture's copy is on the queue and every submission sent
/// before it has finished ([`Hosted`]'s `sent`); then the drain makes it
/// ([`due`]). A slot that showed nothing is held as it is in the same way:
/// the title's lists sent before the write do not bind it, but a program
/// that picks its textures by index reads whatever slot its data names, and
/// no list's binds show which. The new texture is a piece of a heap that
/// stays (`crate::texheap`) and holds what the texture before it held, so
/// read before its copy it shows that texture's texels: seen by the user as
/// textures flashing garbage where they load in, in a driven run with
/// nothing kept and the heaps not growing (`crate::cardmem`), 1.8 such
/// makings a frame, and not with them held. A slot that showed another
/// texture, or a record copied into it, is made at once, as the console's
/// write is: a slot of another texture is the title's to reuse once no list
/// reads it, and every list sent after the write is ordered after the copy.
///
/// A record at the mip handle the slot shows (`crate::mips`) is not such a
/// write, whoever wrote it: a handle names one texture, so the slot shows
/// that texture at another residency, and it is held as the title's own
/// slot is. The layer makes every slot showing a handle again when the
/// handle's texture is exchanged (`Host::mips_send`), the copied entries of
/// the title's tables among them (`crate::descriptor` `copy_simple`), from
/// records the title did not write then: lists sent before read those slots,
/// and made at once they read the new texture before the copy of the levels
/// it keeps.
///
/// What a slot shows includes a texture whose memory the title released
/// since ([`linger`]): the console's slot names that memory until this
/// write. A record with no texture yet (a creation view's) leaves such a
/// slot as it is. A slot the title freed since shows nothing
/// ([`slot_freed`]): the record written there next is another view's, and
/// is made as from nothing. (Until the title's pool has the slot back its
/// host slot keeps what it showed at the free: [`freed_held`], asked before
/// this.)
///
/// A texture whose first copy a drain could not make ([`Hosted::unfilled`]) is
/// shown by no slot. One that shows the same texture at another residency is
/// held on that as above; every other is made null, and held so whoever wrote
/// its record: nothing else would make a copied one again.
///
/// The slot is made of the texture judged here ([`Hold::Make`]'s
/// [`Found`]), read under the same lock: a mip handle's texture is
/// exchanged by a storage worker (`crate::mips` `complete`) or made the
/// entry by a drain ([`handles_sent`]), and a second reading after the
/// decision could find the next one with no hold. A mip handle's texture
/// that no drain has sent waits behind its entry and is not found here
/// ([`handle_shows`]).
///
/// A slot made is noted under that texture in the same step (by handle and
/// by address, [`Registry`]'s `by_handle`), or as showing nothing of the
/// registry when there is none. So a change of the registry comes either
/// before the judgement, which sees it, or after the note, and finds the
/// slot: an exchange of a mip handle's texture ([`handle_shows`],
/// [`handles_sent`]) makes it again ([`slots_showing_batch`]), and a release lets
/// it linger on the texture ([`release`]), both under the lock over the
/// made keys (`crate::descriptor::host` `HostHeap::remake`,
/// `HostHeap::unmake_shown`), which the making holds until the slot is
/// written. A making that finds the texture cannot be shown takes the note
/// back ([`unshown`]).
pub(crate) fn hold(handle: u64, key: u64, view: &View, for_draw: bool) -> Hold {
    // In a batched drain remake (`crate::descriptor::drain_batch`) the
    // reason carries the batch's level refresh. Whether the slot was made
    // from this very record is known only under the host heap's made lock,
    // so `same_key` is false here and the drain never skips: it judges as
    // a write does.
    let reason = match (for_draw, crate::descriptor::drain_remake_refresh()) {
        (true, _) => HoldFor::Draw,
        (false, Some(force_level_refresh)) => HoldFor::Drain { same_key: false, force_level_refresh },
        (false, None) => HoldFor::Write,
    };
    match hold_for(handle, key, view, reason) {
        Judged::Hold(hold) => hold,
        // Only `HoldFor::Drain { same_key: true, .. }` may skip.
        Judged::Unchanged => unreachable!("a making that cannot skip was judged unchanged"),
    }
}

/// [`hold`] for `reason`: a drain's remake of a slot made from this very
/// record (`same_key`), with no level refresh forced, of the same ready
/// texture whose resolved words are what the slot shows, is
/// [`Judged::Unchanged`] (nothing is rotated, noted or made).
pub(crate) fn hold_for(handle: u64, key: u64, view: &View, reason: HoldFor) -> Judged {
    let View::Placed(false, resource, desc) = view else {
        return Judged::Hold(Hold::Make(None, Found::none(Miss::Other, None)));
    };
    let for_draw = matches!(reason, HoldFor::Draw);
    let address = address(desc);
    let new_key = crate::resource::placed_desc_key(resource);
    with_slot(handle, |r| {
        let mut may_skip = matches!(reason, HoldFor::Drain { same_key: true, force_level_refresh: false });
        if let Some(h) = r.held.get(&handle) {
            if h.key == key && !h.due {
                if for_draw {
                    add(HELD_BINDS, 1);
                }
                return Judged::Hold(Hold::Keep);
            }
            // A due flip or a hold for a different record still needs cleanup.
            may_skip = false;
        }
        // A free may have won since mirror checked freed_held. The
        // record read before the free must not replace its held texture.
        if r.freed.contains_key(&handle) {
            return Judged::Hold(Hold::Keep);
        }
        slots::publish(handle, slots::CHANGING);
        // What the slot is made of if it is made: read under the lock the
        // decision is taken under.
        let entry = r.entries.get(&address);
        let texture = find_entry(entry, address, new_key, desc);
        // What the slot shows: a texture of the registry, or one whose
        // memory the title released since (`released`), which the slot
        // shows until it is made again or its lists have finished.
        let (showing, released, position) = match r.by_handle.get(&handle) {
            Some(s) => {
                let slot = r.by_address.get(&s.address)
                    .and_then(|v| v.iter().enumerate().find(|(_, (h, _))| *h == handle));
                (slot.map(|(_, (_, old))| (s, old)), false, slot.map(|(i, _)| i))
            }
            None => (r.lingering.get(&handle).map(|(s, old)| (s, old)), true, None),
        };
        let Some(new) = entry.filter(|e| e.key == new_key).map(|e| &e.hosted) else {
            if let Some(h) = r.held.remove(&handle) {
                h.given_up(GAVE_UP_NO_TEXTURE);
            }
            // No texture yet: keep a released texture until the lists
            // finish or a record with a texture comes. Otherwise make null,
            // as for a released texture that never had contents.
            if released && showing.is_some_and(|(_, old)| !old.unfilled()) {
                add(LINGER_KEPT, 1);
                return Judged::Hold(Hold::Keep);
            }
            r.show(handle, view, &texture, position);
            return Judged::Hold(Hold::Make(None, texture));
        };
        let own = r.written.get(&handle) == Some(&key);
        // The record names the mip handle the slot shows: the same texture
        // by its name, the slot's own record or not.
        let same_mip_handle = |s: &Shown| s.address == address && crate::mips::is_handle(address);
        let class = match showing {
            None => SHOWED_NOTHING,
            Some((_, old)) if Arc::ptr_eq(old, new) => SHOWED_SAME,
            Some((s, _)) if !own && !same_mip_handle(s) => SHOWED_COPIED,
            Some((s, _)) if same_texture(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            // (At the same address too: the texture's levels dropped and
            // loaded again, or its memory released and given out again for
            // the same view, since the slot was made. The record names the
            // view the slot shows, of a host texture made since and not
            // filled yet.)
            Some((s, _)) if same_but_place(&s.key, &s.view, &new_key, desc) => {
                if s.address == address { SHOWED_IN_PLACE } else { SHOWED_MOVED }
            }
            Some(_) => SHOWED_OTHER,
        };
        // Hosted::made is write-once. Compare the resolved words too:
        // present may change before the forced refresh reaches this drain.
        // An unready view still has work (including mips::needed).
        if may_skip
            && class == SHOWED_SAME
            && !released
            && new.ready()
            && let Some((shown, _)) = showing
            && shown.address == address
            && let Ok((_, words)) = &texture.texture
            && shown.resolved == *words
        {
            return Judged::Unchanged;
        }
        let new = new.clone();
        if released && showing.is_some() {
            add(LINGER_MADE + usize::from(matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)), 1);
        }
        // Judged on the entry's texture while a newer one of the handle
        // waits for the drain that sends it ([`handle_shows`]).
        #[cfg(feature = "diagnostics")]
        if !r.waiting.is_empty() && r.waiting.contains_key(&address) {
            add(HANDLE_MADE_WAITING, 1);
        }
        // The same texture at two residencies, a volume's ([`same_texture`]).
        if desc[1] == 8 && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED) {
            add(VOLUME_SAME, 1);
        }
        #[cfg(feature = "diagnostics")]
        let diag = {
            let shown = showing.map(|(s, _)| s);
            let moved = matches!(class, SHOWED_OTHER | SHOWED_MOVED).then_some(shown).flatten().and_then(|s| {
                (s.address != address && same_but_place(&s.key, &s.view, &new_key, desc)).then(|| {
                    r.entries.get(&s.address).is_some_and(|e| showing.is_some_and(|(_, o)| Arc::ptr_eq(o, &e.hosted)))
                })
            });
            MakingSeen {
                handle,
                before_sub: copy_before(&new),
                moved,
                before: if own { crate::texlevels::BEFORE_OWN } else { crate::texlevels::BEFORE_COPIED },
                address,
                first: crate::resource::first_mip(desc),
                key: new_key,
                old_address: shown.map(|s| s.address),
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        let diag = ();
        // Held on what it shows (below), or made of `texture` and noted so.
        let early = if class == SHOWED_SAME { None } else { exposure(&new) };
        // As [`find_entry`] judged it: a drain may send the copy since, and a
        // slot made null here and not held is not made again.
        let unfilled = matches!(texture.texture, Err(Miss::NotFilled));
        let keep = (unfilled || early.is_some()) && matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED | SHOWED_NOTHING);
        // Held null instead: a texture with no contents, but in a slot that
        // shows the same texture at a residency that has them.
        let shows_unfilled = showing.is_some_and(|(_, old)| old.unfilled());
        let null = if unfilled {
            shows_unfilled || !matches!(class, SHOWED_IN_PLACE | SHOWED_MOVED)
        } else {
            keep && shows_unfilled
        };
        let texture = if null { Found::none(Miss::NotFilled, None) } else { texture };
        if keep || null {
            if null {
                r.show(handle, view, &texture, position);
            }
            let held = &mut r.held;
            match held.get_mut(&handle) {
                Some(h) => {
                    if !Arc::ptr_eq(&h.hosted, &new) {
                        add(HELD_NEWER, 1);
                    }
                    (h.key, h.hosted, h.due) = (key, new, false);
                    h.nothing = null || (h.nothing && class == SHOWED_NOTHING);
                }
                None => {
                    held.insert(
                        handle,
                        Held {
                            key,
                            hosted: new,
                            started: crate::host::started(),
                            frame: crate::frame::current(),
                            due: false,
                            nothing: null || class == SHOWED_NOTHING,
                        },
                    );
                    exposed(class, early);
                    #[cfg(feature = "diagnostics")]
                    if early == Some(false) {
                        let in_flight = crate::texlevels::in_flight(handle, diag.before_sub);
                        crate::texlevels::exposed(class, true, diag.moved, 0, in_flight, String::new);
                    }
                }
            }
            if for_draw {
                add(HELD_BINDS, 1);
            }
            return Judged::Hold(if null { Hold::Make(None, texture) } else { Hold::Keep });
        }
        r.show(handle, view, &texture, position);
        if let Some(h) = r.held.remove(&handle) {
            match class {
                SHOWED_IN_PLACE | SHOWED_MOVED => h.flipped(),
                SHOWED_NOTHING if h.nothing => h.flipped(),
                SHOWED_NOTHING => h.given_up(GAVE_UP_NOTHING),
                // (The same texture: a later record names what it waited for.)
                SHOWED_SAME => h.flipped(),
                _ => h.given_up(GAVE_UP_OTHER),
            }
        }
        Judged::Hold(Hold::Make(Some(Making { class, early, diag }), texture))
    })
}

/// Whether a slot's view `old` (its resource description key and view
/// words) and the view `new` written there are one texture at two
/// residencies: the same view dimension (2D, 2D array, 3D, cube, cube
/// array), format and slices; the same resource description, or one with
/// its levels shifted (a cube's rewrite passes the description shifted right
/// by the first level); other levels shown. Of
/// the title's own slot, such a pair is a mip swap-in or drop: a slot the
/// title frees and gives to another texture of the same description shows
/// nothing from the free on ([`slot_freed`]), and is not compared.
///
/// The dimensions are those the title's level rewrite writes
/// (`desc_rewrite_texture_srv_mip_range`, and the layer's `rewrite_view`
/// in its place: 2D, 2D array, 3D, cube), with the cube array. A volume's
/// depth is in the slices' half-word of the description, which a shifted
/// description halves: a volume is the same texture only with its
/// description unshifted. No rewrite writes a 1D view, and the level a 1D
/// view shows is not read (`crate::resource::first_mip`): 1D views are not
/// compared.
pub(super) fn same_texture(old_key: &[u32; 14], old: &[u32; 10], new_key: &[u32; 14], new: &[u32; 16]) -> bool {
    let dimension = new[1];
    if old[0] != new[0] || old[1] != dimension || !matches!(dimension, 4 | 5 | 8 | 9 | 10) {
        return false;
    }
    // Arrays: the first slice (face) and the count.
    if matches!(dimension, 5 | 10) && (old[6], old[7]) != (new[6], new[7]) {
        return false;
    }
    // The description's words but size and levels: dimension, alignment,
    // format, samples, layout, flags; slices (the low half of word 7).
    if [0, 2, 3, 8, 9, 10, 11, 12].iter().any(|&i| old_key[i] != new_key[i]) || old_key[7] & 0xFFFF != new_key[7] & 0xFFFF {
        return false;
    }
    if old_key == new_key {
        return crate::resource::first_mip(old) != crate::resource::first_mip(new);
    }
    let (old_levels, new_levels) = (old_key[7] >> 16, new_key[7] >> 16);
    let (big, small, shift) = if old_levels > new_levels {
        (old_key, new_key, old_levels - new_levels)
    } else {
        (new_key, old_key, new_levels.saturating_sub(old_levels))
    };
    // Width (word 4; word 5 its high half) and height (word 6).
    (1..16).contains(&shift)
        && big[5] == 0
        && small[5] == 0
        && (big[4] >> shift).max(1) == small[4]
        && (big[6] >> shift).max(1) == small[6]
}

/// The held slots whose texture's copy now runs before every list that can
/// read them, or whose texture left the registry, marked due: the drain
/// makes each again (`Host::texture_send`, at every submission), and
/// [`hold`] decides it from its record.
pub(crate) fn due() -> Vec<u64> {
    with_registry(|r| {
        let mut due = Vec::new();
        for (&handle, h) in &mut r.held {
            if h.hosted.left.load(Relaxed) || h.hosted.copied_before_any_reader() {
                h.due = true;
                due.push(handle);
            }
        }
        due
    })
}

/// A slot that shows a texture whose memory the title released.
pub(super) struct Lingering {
    /// The submission whose lists were the last sent when the drain heard
    /// of it.
    pub(super) number: u64,
    /// The frame then.
    pub(super) since: u64,
    /// The submission after the last started once [`linger_frames`] frames
    /// had gone by and nothing was queued ahead
    /// (`crate::slotfree::may_stamp`); 0 until then.
    pub(super) stamp: u64,
    pub(super) handle: u64,
    pub(super) hosted: Arc<Hosted>,
}

impl Lingering {
    /// Two-phase: stamps the linger once `wait` frames have gone by
    /// since it began (`frame`) and `can_stamp`, with the submission after
    /// the last `started`; whether it is over: stamped, and that submission
    /// `finished`. The old test named submission `number` of `wait` frames
    /// before, while up to 64 submissions queued on `crate::submitahead`'s
    /// line (not counted yet) could still pick the slot by index and read
    /// the released texture's host copy as nothing. A stamp is always past
    /// `started`, so a linger is never stamped and over in one call.
    pub(super) fn step(&mut self, frame: u64, started: u64, finished: u64, wait: u64, can_stamp: bool) -> bool {
        if self.stamp == 0 && can_stamp && self.since.saturating_add(wait) <= frame {
            self.stamp = started.saturating_add(1).max(self.number);
        }
        self.stamp != 0 && self.number <= finished && self.stamp <= finished
    }
}

pub(super) static LINGER: Mutex<Vec<Lingering>> = Mutex::new(Vec::new());
pub(super) static LINGERING: AtomicU64 = AtomicU64::new(0);

/// Frames a slot keeps a released texture at the least: the title's own
/// wait between a range's last view and its free (`g_frame_render_counter +
/// 2`), which assumed double buffering; [`linger_frames`] raises it.
pub(super) const LINGER_FRAMES: u64 = 2;

/// Frames a slot keeps a released texture before its stamp: the swap
/// chain's buffers, at least three (and never under [`LINGER_FRAMES`]).
pub(super) fn linger_frames_for(buffers: u64) -> u64 {
    buffers.max(3).max(LINGER_FRAMES)
}

pub(super) fn linger_frames() -> u64 {
    linger_frames_for(crate::slotfree::swap_buffers())
}

/// The slot at `handle` shows `hosted`, whose memory the title released
/// (the drain ahead of submission `number`, `Host::texture_drain`). The
/// console's slot goes on naming that memory until the title writes the
/// slot again, and a list that picks the slot by index reads the old
/// texture till then. So the host slot keeps the texture (the layer's own
/// copy): until it is made from a record ([`hold`] takes the released
/// texture for what the slot shows, and a record of the same texture is
/// held on it until its copy runs before every reader), or else until
/// [`linger_frames`] frames have gone by, nothing is queued ahead, and the
/// submission after the last started then (and so submission `number`) and
/// every one before it have finished ([`lingered`], [`Lingering::step`]).
pub(crate) fn linger(handle: u64, hosted: Arc<Hosted>, number: u64) {
    add(LINGER_BEGUN, 1);
    LINGER.lock().unwrap_or_else(|e| e.into_inner()).push(Lingering {
        number,
        since: crate::frame::current(),
        stamp: 0,
        handle,
        hosted,
    });
    LINGERING.fetch_add(1, Relaxed);
}

/// The slots of [`linger`] whose time is over (`finished`: the last
/// submission finished), with the texture each showed: the drain makes
/// each null if it still shows it and its linger is still over then
/// ([`linger_over`]). One held on its released texture stays
/// until its hold ends (the flip makes it), and so does one the title freed
/// until `crate::slotfree` gives it back ([`slot_returning`] makes it); one
/// made from a record since is not among them.
pub(crate) fn lingered(finished: u64) -> Vec<(u64, Arc<Hosted>)> {
    if LINGERING.load(Relaxed) == 0 {
        return Vec::new();
    }
    let frame = crate::frame::current();
    let (started, wait, can_stamp) = (crate::host::started(), linger_frames(), crate::slotfree::may_stamp());
    let mut over = Vec::new();
    {
        let mut all = LINGER.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < all.len() {
            let one = &mut all[i];
            if one.step(frame, started, finished, wait, can_stamp)
                && !slots::may_have(one.handle, slots::HELD | slots::FREED)
            {
                over.push(all.swap_remove(i));
            } else {
                i += 1;
            }
        }
    }
    if over.is_empty() {
        return Vec::new();
    }
    with_registry(|r| {
        let mut ended = over.len() as u64;
        let mut done = Vec::with_capacity(over.len());
        for one in over {
            let handle = one.handle;
            // A hold may have begun since the scan. Keep the linger and
            // its texture until a later drain in that case.
            if r.held.contains_key(&handle) || r.freed.contains_key(&handle) {
                LINGER.lock().unwrap_or_else(|e| e.into_inner()).push(one);
                ended -= 1;
                continue;
            }
            if r.lingering.get(&handle).is_some_and(|(_, h)| Arc::ptr_eq(h, &one.hosted)) {
                r.lingering.remove(&handle);
                r.publish_slot(handle);
            }
            // One made again since shows what the registry records for it.
            if !r.by_handle.contains_key(&handle) {
                done.push((handle, one.hosted));
            }
        }
        LINGERING.fetch_sub(ended, Relaxed);
        done
    })
}

/// Whether the linger of the slot at `handle`, over by [`lingered`], is
/// still over: the slot is not held ([`hold`]), not held as freed
/// ([`freed_held`]), and shows no texture of the registry. [`lingered`]
/// decides with no making kept out, and the drain makes the slot null
/// later; asked again by that null under the lock every making holds over
/// its judgement (`crate::descriptor::host` `HostHeap::unmake_shown`), so a
/// hold begun or a making of a registry texture between the two keeps the
/// slot.
pub(crate) fn linger_over(handle: u64) -> bool {
    with_registry(|r| {
        !r.by_handle.contains_key(&handle) && !r.held.contains_key(&handle) && !r.freed.contains_key(&handle)
    })
}

/// Whether the host slot of the title slot at `handle` still shows a texture
/// whose memory the title released ([`linger`]) although one of the same
/// description is placed at its address since: the words the slot was made
/// from name that one now.
pub(crate) fn placed_again(handle: u64) -> bool {
    slots::may_have(handle, slots::LINGERS)
        && with_registry(|r| {
            r.lingering
                .get(&handle)
                .is_some_and(|(shown, _)| r.entries.get(&shown.address).is_some_and(|e| e.key == shown.key))
        })
}

/// A making of the slot at `handle` off a bind found its record as the slot
/// was made (`crate::descriptor::host` `HostHeap::mirror`): the title wrote
/// back the view the slot shows, and a hold of the slot for another record
/// is over.
pub(crate) fn record_as_made(handle: u64) {
    give_up(handle, GAVE_UP_REVERTED);
}

/// After the drain made the due slot at `handle` again: one still due was
/// not made (no shader-visible heap has the handle: every other making
/// ends the hold), and the hold is given up.
pub(crate) fn tried(handle: u64) {
    if slots::may_have(handle, slots::HELD) {
        with_slot(handle, |r| {
            if r.held.get(&handle).is_some_and(|h| h.due)
                && let Some(h) = r.held.remove(&handle)
            {
                h.given_up(GAVE_UP_NOT_MADE);
            }
        });
    }
}

/// Diagnostics: the drain's makings of due slots took `us`.
pub(crate) fn flips_took(_us: u64) {
    add(FLIP_US, _us);
}

/// The title gave the placed chunk `[start, start + len)` (window-B
/// address) back to the pager (`crate::streamed::released`).
pub(crate) fn released(start: usize, len: usize) {
    let _ = release(start as u64, len as u64, RELEASES);
}

/// GPU memory `[at, at + len)` of the streaming allocator's arena went
/// back (`crate::pager`: a release of GPU chunks, or the mip code's unmap).
/// Called with the allocator's lock held. Release the objects lock
/// before taking the staged views' locks, then the registry and queue.
pub fn unmapped(at: usize, len: usize) {
    let _ = release(at as u64, len as u64, UNMAPS);
}

/// The title is giving the view slot at `handle` back to its pool of
/// single views (`crate::descriptor` `view_slot_freeing`, before the free):
/// it is no texture's slot from here on. The pool gives out the slot freed
/// last, with no frame count, so
/// the record written there next is as a rule another texture's, and while
/// the title streams often one of the same description: compared with what
/// the slot showed ([`same_texture`], [`same_but_place`]) it would pass for
/// that texture at another residency. So the slot shows nothing of the
/// registry from here on, its record is no longer its own, and a hold of it
/// ([`hold`]) is over.
///
/// The title waits for no GPU work at the free itself: a streamed
/// resource's slots go once the streamer's keep-alive has run out, the
/// frames that drew it finished; a material's parameter change and the mip
/// record3 release free one with frames in flight, whose lists pick the
/// slot by an index in their data, some of them recorded after the free.
/// The console's slot names the old memory
/// for them until it is written again. So a slot that showed a texture of
/// the registry, or a released one, keeps showing it ([`freed_held`]) while
/// `crate::slotfree` keeps the slot from the title's pool, which it does
/// until those lists have run; it ends the hold just before it gives the
/// slot back ([`slot_returning`]). Where `desc_view_pool_free` is not
/// detoured this is never called.
pub(crate) fn slot_freed(handle: u64) {
    // Include the title's own written record, even before its first making.
    if slots::get(handle) == 0 {
        return;
    }
    let began = crate::host::started();
    let frame = crate::frame::current();
    let old = with_slot(handle, |r| {
        slots::publish(handle, slots::CHANGING);
        r.written.remove(&handle);
        let lingering = r.lingering.get(&handle).map(|(_, hosted)| hosted.clone());
        let shows = r.by_handle.get(&handle).and_then(|s| {
            let slots = r.by_address.get(&s.address)?;
            slots.iter().find(|(h, _)| *h == handle).map(|(_, hosted)| hosted.clone())
        });
        r.forget_slot(handle);
        // (One released before is with the drain or lingers already.)
        if let Some(hosted) = &shows {
            with_queue(|q| q.unbind.push((handle, hosted.clone())));
        }
        let showed = shows.or(lingering);
        if showed.is_some() {
            add(FREED_SHOWING, 1);
        }
        if r.freed.contains_key(&handle) {
            // Freed again while held back from the pool: the title freed
            // it twice (must be 0).
            add(FREED_RENEWED, 1);
        } else if let Some(showed) = showed {
            r.freed.insert(handle, Freed { began, frame, _showed: showed });
            add(FREED_BEGUN, 1);
        }
        r.held.remove(&handle)
    });
    if let Some(h) = old {
        h.given_up(GAVE_UP_OTHER_VIEW);
        add(FREED_HELD, 1);
    }
}

/// `crate::slotfree` is about to give the slot at `handle` back to the
/// title's pool: the lists that may pick it by an index from before the
/// free have run. A hold of it ([`slot_freed`]) ends, and its host slot is
/// made from its record, which names no view (null), before the texture it
/// showed is let go. After the push the pool may give the slot to a view on
/// any thread, whose making finds no hold and is made as from nothing.
pub(crate) fn slot_returning(handle: u64) {
    if !slots::may_have(handle, slots::FREED) {
        return;
    }
    let Some(f) = with_slot(handle, |r| r.freed.remove(&handle)) else { return };
    add(FREED_ENDED, 1);
    #[cfg(feature = "diagnostics")]
    {
        let subs = crate::host::started().saturating_sub(f.began);
        let frames = crate::frame::current().saturating_sub(f.frame);
        add(FREED_SUBMISSIONS, subs);
        add(FREED_FRAMES, frames);
        FREED_MOST[0].fetch_max(subs, Relaxed);
        FREED_MOST[1].fetch_max(frames, Relaxed);
    }
    crate::descriptor::mirror_now(handle);
    drop(f);
}

/// A title slot the title freed ([`slot_freed`]) while it showed a texture
/// of the registry or a released one: its host slot keeps showing that
/// texture ([`freed_held`]) until `crate::slotfree` gives the slot back to
/// the title's pool ([`slot_returning`]).
pub(super) struct Freed {
    /// Submissions started and the frame at the free.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) began: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// The texture the slot shows, kept alive while it does.
    pub(super) _showed: Arc<Hosted>,
}

/// Diagnostics, since the last line: the most submissions and frames a
/// freed slot was held for.
#[cfg(feature = "diagnostics")]
pub(super) static FREED_MOST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the host slot of the title slot at `handle` keeps showing what
/// it showed when the title freed the slot ([`slot_freed`]), instead of
/// being made from the record there now, naming `view` (none: no view, as
/// after the free). Asked by every making that would change the slot,
/// before anything else is judged.
///
/// While the hold stands `crate::slotfree` keeps the slot from the title's
/// pool, so the record names no view and the slot is kept: lists that pick
/// it by an index from before the free may still run, and the console's
/// slot names the old memory for them. A view there would be the title's
/// write into a slot it freed (counted, must be 0): the hold ends and the
/// slot is made from it, as the console's slot shows it from the write on.
pub(crate) fn freed_held(handle: u64, view: Option<&View>, for_draw: bool) -> bool {
    let flags = slots::get(handle);
    if flags & (slots::FREED | slots::CHANGING) == 0 {
        return false;
    }
    if view.is_some() {
        if with_slot(handle, |r| r.freed.remove(&handle)).is_some() {
            add(FREED_WRITTEN, 1);
        }
        return false;
    }
    if flags == slots::CHANGING && !with_registry(|r| r.freed.contains_key(&handle)) {
        return false;
    }
    if for_draw {
        add(FREED_BINDS, 1);
    }
    true
}

/// The mip handle `handle` was released (`crate::mips::release`): its
/// entry leaves, and the slots showing its texture show a released texture
/// from here on ([`linger`]).
pub(crate) fn handle_released(handle: u64) {
    let _ = release(handle, 1, HANDLE_RELEASES);
}

/// The mip handle `handle` (`crate::mips`) shows `hosted`, of `shape`, of
/// description `key` from title level `first` on, from now on (its
/// exchange, queued behind the texture's copies under the ops queue's
/// lock). `hosted` may be the entry of other handles already, or one that
/// left the registry and is kept (`crate::mips`, the kept textures): it is
/// in the registry again.
///
/// What a making finds at the handle ([`find`], [`hold`]) is the entry's
/// texture. A storage worker exchanges at any time, a drain's among them:
/// after the drain took the queued ops (`Host::mips_send`) the new
/// texture's copies go ahead of the next submission's lists, not this one's,
/// and a slot this drain made of it (a record the events wrote, a slot made
/// again, a due flip) would be read by this submission's lists unfilled and
/// in the copy state, with no hold if it showed nothing or another texture.
/// So a texture no drain has sent ([`Hosted::set_sent`]) does not replace
/// the entry: it waits behind it ([`Registry`]'s `waiting`), and makings go
/// on showing the entry's texture, whose copies are ahead of every list
/// sent from here on, until the drain that sends the new texture's copies
/// makes it the entry ([`handles_sent`]) and then the slots that show the
/// handle again ([`slots_showing_batch`]) under [`hold`], which keeps each on the
/// old texture until the new one's copy runs before every list that can
/// read it. A making on a bind or a copy shows the older texture too: the
/// slot it writes is read by every list that names it, those of a
/// submission in its drain among them.
///
/// A texture already sent (a kept one drained before) replaces the entry
/// at once, and those waiting before it are passed over; so does any
/// texture at a handle with no entry yet (its first: no older texture to
/// show; the records written before it are its creation view, null).
/// Either way a staged view of the handle is made again at its next use.
pub(crate) fn handle_shows(handle: u64, key: [u32; 14], first: u32, shape: Arc<Shape>, hosted: Arc<Hosted>) {
    let serial = SERIAL.fetch_add(1, Relaxed);
    let frame = crate::frame::current();
    let replaced = with_registry(|r| {
        let waits = hosted.sent.load(Relaxed) == 0 && r.entries.contains_key(&handle);
        hosted.enter();
        let entry = Entry {
            key,
            first,
            serial,
            kind: LEVELS,
            shape,
            hosted,
            hash: None,
            frame,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        };
        if waits {
            r.waiting.entry(handle).or_default().push(entry);
            add(HANDLE_WAITED, 1);
            return false;
        }
        entry.hosted.expose();
        if let Some(old) = r.entries.insert(handle, entry) {
            old.hosted.leave();
        }
        if let Some(passed) = r.waiting.remove(&handle) {
            add(HANDLE_PASSED, passed.len() as u64);
            for e in passed {
                e.hosted.leave();
            }
        }
        true
    });
    if replaced {
        told(handle);
    }
}

/// Publish a drain's completed exchanges in queue order. Each handle
/// advances only through the matching texture. Notify watchers outside
/// the registry lock (larpcity/larp#5698).
pub(crate) fn handles_sent(sent: &[(u64, Arc<Hosted>)]) {
    if sent.is_empty() {
        return;
    }
    let mut changed = with_registry(|r| {
        // First publications and already-sent textures have no waiting
        // entry. Nothing can join the queue while this lock is held.
        let mut changed = Vec::with_capacity(sent.len().min(r.waiting.len()));
        for (handle, hosted) in sent {
            if r.waiting.is_empty() {
                break;
            }
            if handle_sent_in(r, *handle, hosted) {
                changed.push(*handle);
            }
        }
        changed
    });
    // All exchanges above run in queue order under one registry lock.
    // Only the final entry can be observed, even if a handle advanced
    // several times. Keep first-notification order outside that lock.
    distinct_handles(&mut changed, None);
    crate::descriptor::stage::mips_changed(&changed);
}

pub(super) fn handle_sent_in(r: &mut Registry, handle: u64, hosted: &Arc<Hosted>) -> bool {
    let Some(waiting) = r.waiting.get_mut(&handle) else { return false };
    let Some(at) = waiting.iter().position(|e| Arc::ptr_eq(&e.hosted, hosted)) else { return false };
    // Take the matching entry directly from the drain. Avoid allocating
    // a temporary Vec for every exchange (usually just the one entry).
    let entry = {
        let mut ahead = waiting.drain(..=at);
        let Some(entry) = ahead.next_back() else { return false };
        add(HANDLE_PASSED, ahead.len() as u64);
        for e in ahead {
            e.hosted.leave();
        }
        entry
    };
    if waiting.is_empty() {
        r.waiting.remove(&handle);
    }
    // (The handle's entry leaves only at its release, which takes
    // those waiting with it.)
    let Some(shown) = r.entries.get_mut(&handle) else {
        entry.hosted.leave();
        return false;
    };
    entry.hosted.expose();
    std::mem::replace(shown, entry).hosted.leave();
    add(HANDLE_SENT, 1);
    true
}

/// Collects every distinct title slot showing a texture at any of `addresses`,
/// preserving first-seen order without repeating duplicate addresses or slots
/// (larpcity/larp#5399).
pub(super) fn collect_slots_showing<T>(
    addresses: &[u64],
    by_address: &BTreeMap<u64, Vec<(u64, T)>>,
) -> Vec<u64> {
    let mut seen_addrs = crate::host::FastSet::default();
    let mut seen_slots = crate::host::FastSet::default();
    let mut out = Vec::new();
    for &address in addresses {
        if !seen_addrs.insert(address) {
            continue;
        }
        if let Some(entries) = by_address.get(&address) {
            for &(slot, _) in entries {
                if seen_slots.insert(slot) {
                    out.push(slot);
                }
            }
        }
    }
    out
}

/// All distinct title slots whose host slot shows a texture at any of
/// `addresses` (a mip handle's, `crate::mips`), gathered under one registry
/// lock (larpcity/larp#5399).
pub(crate) fn slots_showing_batch(addresses: &[u64]) -> Remakes {
    // A mip handle's exchange changes the levels its slots show: a forced
    // level refresh (VODKA v0.7.7 7b81822).
    Remakes::new(slots_showing(addresses), true)
}

/// [`slots_showing_batch`]'s slots.
pub(super) fn slots_showing(addresses: &[u64]) -> Vec<u64> {
    if addresses.is_empty() {
        return Vec::new();
    }
    with_registry(|r| collect_slots_showing(addresses, &r.by_address))
}

/// The drain could not fill the textures of `entries`, by address, and has said
/// so ([`Hosted::unfilled`]): the slots made of them before, for the caller to
/// make again ([`hold`] makes each null until a copy is sent). A staged view of
/// one is made again at its next use.
pub(crate) fn slots_unfilled(entries: &[(u64, Arc<Hosted>)]) -> Vec<u64> {
    if entries.is_empty() {
        return Vec::new();
    }
    let is_unfilled = |shown: &Arc<Hosted>| entries.iter().any(|(_, h)| Arc::ptr_eq(h, shown));
    let slots = with_registry(|r| {
        let mut slots: Vec<u64> = entries
            .iter()
            .filter_map(|(address, _)| r.by_address.get(address))
            .flatten()
            .filter(|(_, shown)| is_unfilled(shown))
            .map(|&(slot, _)| slot)
            .collect();
        // (A release before the drain takes a slot out of `by_address`.)
        slots.extend(r.lingering.iter().filter(|(_, (_, shown))| is_unfilled(shown)).map(|(&slot, _)| slot));
        // One held on such a texture, for a newer one, is judged again.
        for slot in &slots {
            if let Some(h) = r.held.get_mut(slot) {
                h.due = true;
            }
        }
        slots
    });
    filled(entries.iter().map(|&(address, _)| address));
    slots
}
