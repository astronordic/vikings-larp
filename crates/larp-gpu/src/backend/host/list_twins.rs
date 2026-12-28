//! `HostList`: a texture's layouts and its copies in another format.

use super::*;

impl HostList {
    pub(crate) fn invalidate_twin_contents(&self) {
        if self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
        if self.has_dirty(DIRTY_SYNCED_TWIN) {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// Invalidates tracked depth/twin sync proofs touching `tex_raw` while
    /// preserving synchronized proofs of unrelated depth/twin pairs (`LARP_TWIN_VERSIONING`).
    pub(crate) fn invalidate_twin_for(&self, tex_raw: usize) {
        if !self.has_dirty(DIRTY_SYNCED_TWIN) {
            return;
        }
        let mut tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
        tracker.invalidate_resource(tex_raw);
        if tracker.is_empty() && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED {
            self.gpu_work.store(GPU_COMMANDS, Ordering::Relaxed);
        }
    }

    pub(super) fn note_twin_write(&self, dest: usize) {
        // (Copies still due are of other pairs: this one leaves them be.)
        self.note_commands(|| {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).retain_after_write(dest, twin_versioning())
        });
    }

    /// Tracks a title barrier call while the list can still be folded.
    pub(crate) fn note_barriers(&self, globals: &[crate::barriers::Global], textures: &[crate::barriers::Texture]) {
        if self.gpu_work.load(Ordering::Relaxed) < GPU_COMMANDS {
            self.mark_dirty(DIRTY_BARRIER_BATCHES);
            self.barrier_batches
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(crate::barriers::Batch::new(globals, textures));
            self.gpu_work.store(GPU_BARRIERS, Ordering::Relaxed);
        }
    }

    /// Whether any GPU-observable command was recorded since the list opened.
    #[inline(always)]
    pub(crate) fn has_gpu_work(&self) -> bool {
        self.gpu_work.load(Ordering::Relaxed) != GPU_EMPTY
    }

    /// Keep native recordings for diagnostic command traces and for lists
    /// with work besides the recorded title barrier batches.
    pub(super) fn fold_barriers(&self, enabled: bool, take: bool, merges: impl FnOnce() -> bool) -> Option<Vec<crate::barriers::Batch>> {
        if enabled && self.gpu_work.load(Ordering::Relaxed) == GPU_BARRIERS && merges() {
            self.zones.reset();
            let mut batches = self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner());
            return Some(if take { std::mem::take(&mut *batches) } else { batches.clone() });
        }
        None
    }

    /// Bumps the list's indirect-argument invalidation epoch when a GPU
    /// command (barrier, dispatch, copy, clear, or foreign pass) may alter
    /// indirect argument buffers.
    #[inline(always)]
    pub(crate) fn bump_indirect_epoch(&self) {
        self.split_record.store(0, Ordering::Relaxed);
        self.indirect_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// [`HostList::bump_indirect_epoch`] for a dispatch of the title. What it
    /// stores reaches an indirect execution, or the clamp's read of the
    /// record, only behind a title barrier that names the buffer: the last
    /// split record stands until one does (`crate::barriers::split_record_kept`).
    #[inline(always)]
    pub(crate) fn bump_dispatch_epoch(&self) {
        self.indirect_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// The title address of the dispatch record last split on this list
    /// while it stands: whoever dispatches it again may take the same parts.
    /// 0: none.
    #[inline(always)]
    pub(crate) fn split_record(&self) -> u64 {
        self.split_record.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub(crate) fn set_split_record(&self, record: u64) {
        self.split_record.store(record, Ordering::Relaxed);
    }

    /// Current indirect-argument invalidation epoch for this recording.
    #[inline(always)]
    pub(crate) fn indirect_epoch(&self) -> u64 {
        self.indirect_epoch.load(Ordering::Relaxed)
    }

    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(&self, resource: crate::object::This, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> bool {
        let write = wanted & WRITE_STATES != 0;
        // (A shader's writes, state 0x8, go to the twin: its dispatch or
        // draw is noted.)
        if write && wanted != 0x8 && self.twins_due() {
            self.give_twins();
        }
        let legal = legal_for(copy.flags(), wanted);
        let copy_ptr = std::sync::Arc::as_ptr(copy) as usize;
        let cacheable = !cfg!(feature = "diagnostics") && !write && copy.rest().is_none() && !crate::copyback::writes(legal);
        let set = &self.used_lately[held_lately_set(copy_ptr)];
        let hit = cacheable && set.hit(copy_ptr, wanted);
        // A read preserves a synced twin. Keep the original flush point if
        // a barrier is queued, even for callers outside the draw path.
        if hit && self.gpu_work.load(Ordering::Relaxed) >= GPU_COMMANDS
            && !self.has_pending_barriers.load(Ordering::Relaxed)
        {
            return false;
        }
        if write && twin_versioning() {
            // Preserve synchronized depth/twin pairs of unrelated resources;
            // only invalidate pairs that reference the written texture itself.
            self.note_gpu_commands(|| true);
            self.invalidate_twin_for(copy.texture.as_raw() as usize);
        } else {
            self.note_gpu_commands(|| !write);
        }
        if hit {
            return false;
        }
        // Its memory stays while lists use it, named by a barrier or not, and
        // comes back for this one if it was let go (`crate::coldtargets`).
        copy.used();
        if copy.rest().is_some() {
            self.own_use(copy, wanted);
        }
        if crate::copyback::writes(legal) {
            self.deferred().wrote.entry(resource as usize).or_insert_with(|| copy.clone());
            // Diagnostics: a GPU writer of a texture whose lock writes go
            // into its host copy (`crate::texevents` `lock_written`).
            #[cfg(feature = "diagnostics")]
            copy.note_list_write();
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let class = use_class(wanted);
        let (before, _new) = {
            self.mark_dirty(DIRTY_NAMED);
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            let n = named.entry(copy_ptr).or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            if before != class {
                n.seen = 0;
            }
            let new = n.seen & wanted != wanted || wanted == 0 && before != class;
            n.seen |= wanted;
            n.write |= write;
            set.update(copy_ptr, cacheable.then_some(wanted));
            (before, new)
        };
        // Diagnostics: what the title's barriers say of the texture where
        // the use stands. (Unordered access asked of a depth texture is
        // its twin's: the title has the texture in that layout all the
        // same.)
        #[cfg(feature = "diagnostics")]
        if _new && copy.rest().is_none() {
            const UNORDERED_ACCESS: u32 = 0x8;
            let needed = if wanted == UNORDERED_ACCESS { wanted } else { legal };
            crate::barriers::used(self, resource as usize, needed, std::panic::Location::caller());
        }
        if before == class {
            return false;
        }
        self.uses_changed.fetch_add(1, Ordering::Relaxed);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.load(Ordering::Relaxed)
    }

    /// Notes that this list recorded a ray-tracing traversal read so cross-queue
    /// submissions carrying RT structure/positions writes are ordered against it.
    pub(crate) fn note_rt_read(&self) {
        self.rt_read.store(true, Ordering::Relaxed);
    }

    /// Notes that this list recorded a ray-tracing structure/positions write so
    /// cross-queue submissions carrying RT reads or writes are ordered against it.
    pub(crate) fn note_rt_write(&self) {
        self.rt_write.store(true, Ordering::Relaxed);
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if it has one:
    /// for the diagnostics that read a texture inside the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        named.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|n| n.last).filter(|&last| last != 0)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.load(Ordering::Relaxed))
    }

    /// A barrier of the title's just read for this list leaves the
    /// subresources `sub` of host texture `copy` in host layout `layout`
    /// (`crate::barriers` `title_groups`); `written`: the title writes
    /// the texture in the layout the entry goes to. Kept for the list's
    /// submission ([`HostList::layouts_submitted`]); the list names the
    /// texture for the order between the host queues ([`Touch`]), as
    /// written where the entry says so.
    pub(crate) fn stated(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, sub: [u32; 6], layout: u32, written: bool) {
        self.mark_dirty(DIRTY_NAMED | DIRTY_ENTRIES);
        {
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            named.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| Named::of(copy)).write |= written;
        }
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).push((copy.clone(), sub, layout));
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    pub(super) fn layouts_submitted(&self) {
        if !self.has_dirty(DIRTY_ENTRIES) {
            return;
        }
        for (copy, sub, layout) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            copy.stated(*sub, *layout);
        }
    }

    /// The host layout of flattened subresource `subresource` of `copy` at
    /// this point of the list's recording: the submitted layout with this
    /// list's own barrier entries covering `subresource` applied in order.
    pub(crate) fn layout_of_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        subresource: u32,
    ) -> Option<u32> {
        self.layout_from(copy, subresource, None)
    }

    /// As [`HostList::layout_of_now`], from layout `prefix` in place of the
    /// submitted one where given. Adapted from larp-more-better v0.8.1
    /// (Beer, GPL-3.0-or-later), as are the raw reflection helpers below.
    pub(crate) fn layout_from(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        subresource: u32,
        prefix: Option<u32>,
    ) -> Option<u32> {
        let initial = prefix.or_else(|| copy.layout_of(subresource))?;
        if !self.has_dirty(DIRTY_ENTRIES) {
            return Some(initial);
        }
        let shape = copy.shape();
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let relevant = entries.iter().filter_map(|(held, sub, stated)| {
            std::sync::Arc::ptr_eq(held, copy).then_some((*sub, *stated))
        });
        crate::barriers::resolve_subresource_layout(shape, initial, relevant, subresource)
    }

    /// A concrete subresource-0 layout from this recording or its ordered
    /// submission prefix (`crate::rrraw`). A pooled copy needs a local
    /// transition.
    pub(crate) fn ordered_layout0(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        prefix: Option<u32>,
    ) -> Option<u32> {
        use crate::barriers::LAYOUT_KEEP;
        let initial = if copy.pooled() { LAYOUT_KEEP } else { prefix.unwrap_or(LAYOUT_KEEP) };
        self.layout_from(copy, 0, Some(initial)).filter(|&layout| layout != LAYOUT_KEEP)
    }

    /// Overlays the layouts left by this closed predecessor in the same
    /// submission (`crate::rrraw`).
    #[cfg(test)]
    pub(crate) fn raw_surface_prefix_layouts(&self, views: &mut crate::rrraw::guides::surfaces::PrefixLayouts) {
        if !self.has_dirty(DIRTY_ENTRIES) {
            return;
        }
        for (copy, sub, layout) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if *layout == crate::barriers::LAYOUT_KEEP || !crate::barriers::subresource_in_range(copy.shape(), *sub, 0) {
                continue;
            }
            for (view, prior) in &mut *views {
                if std::sync::Arc::ptr_eq(view, copy) {
                    *prior = Some(*layout);
                }
            }
        }
    }

    /// Like [`HostList::layout_of_now`], but for unpooled DLSS-RR guide
    /// targets (`crate::rrraw`): if this list has no barrier entry for
    /// `copy` yet and its submitted layout is still `LAYOUT_UNDEFINED`
    /// (an earlier list recorded barriers without submitting yet), the
    /// latest subresource-0 layout recorded across open lists.
    pub(crate) fn guide_layout_of_now(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        subresource: u32,
    ) -> Option<u32> {
        let initial = copy.layout_of(subresource)?;
        let shape = copy.shape();
        let mut has_own = false;
        let resolved = if self.has_dirty(DIRTY_ENTRIES) {
            let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
            let relevant = entries.iter().filter_map(|(held, sub, stated)| {
                std::sync::Arc::ptr_eq(held, copy).then(|| {
                    has_own = true;
                    (*sub, *stated)
                })
            });
            crate::barriers::resolve_subresource_layout(shape, initial, relevant, subresource)?
        } else {
            crate::barriers::resolve_subresource_layout(shape, initial, [], subresource)?
        };
        if subresource == 0 && !has_own && !copy.pooled() && resolved == crate::barriers::LAYOUT_UNDEFINED {
            let recorded = copy.recorded_layout0();
            if recorded != crate::barriers::LAYOUT_UNDEFINED {
                return Some(recorded);
            }
        }
        Some(resolved)
    }

    /// Notes barrier entries `textures` of `copies` as the title's reader
    /// would ([`HostList::stated`]); `refine` is kept for the tests' shape.
    /// The number of entries before them.
    #[cfg(test)]
    pub(crate) fn stated_all(
        &self,
        copies: &[std::sync::Arc<crate::resource::HostTexture>],
        textures: &[crate::barriers::Texture],
        says: &[(usize, bool)],
        refine: bool,
    ) -> usize {
        let _ = refine;
        let base = self.entries.lock().unwrap_or_else(|e| e.into_inner()).len();
        for (texture, &(at, written)) in textures.iter().zip(says) {
            let stated = crate::barriers::stated_layout(texture.layout);
            copies[at].note_stated_layout0(texture.sub, stated);
            if stated != crate::barriers::LAYOUT_KEEP {
                self.stated(&copies[at], texture.sub, stated, written);
            }
        }
        base
    }

    /// A GPU work command was recorded on this list (`crate::rrraw`).
    #[inline]
    pub(crate) fn mark_work(&self) {
        self.note_gpu_work();
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    pub(super) fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let Some(barrier) = self.own_transition(copy, wanted) else { return };
        self.note_gpu_barrier_work();
        // SAFETY: an open list and a live texture.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// [`HostList::own_use`] without the recording: the list's note of the
    /// texture's state moves as there, and the transition that move needs
    /// (none where the state holds) is handed back for the caller to record
    /// before the use, alone or in one `ResourceBarrier` call with others
    /// ([`HostList::record_carried`], `LARP_TWIN_BATCH_BARRIERS`).
    pub(super) fn own_transition(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> Option<D3D12_RESOURCE_BARRIER> {
        let rest = copy.rest()?;
        let wanted = legal_for(copy.flags(), wanted);
        let to = if wanted & !rest == 0 { rest } else { wanted };
        let from = {
            self.mark_dirty(DIRTY_AWAY);
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            let at = away.iter().position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest, |at| away[at].1);
            match at {
                _ if from == to => return None,
                Some(at) if to == rest => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => away.push((copy.clone(), to)),
            }
            from
        };
        let (from, to) = if self.compute {
            // Issue #206: never emit graphics-only states (e.g. PIXEL_SHADER_RESOURCE,
            // RENDER_TARGET, DEPTH_*) on a D3D12_COMMAND_LIST_TYPE_COMPUTE list.
            const COMPUTE_STATES: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
            (from & COMPUTE_STATES, to & COMPUTE_STATES)
        } else {
            (from, to)
        };
        if from == to {
            return None;
        }
        Some(transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32)))
    }

    /// The move of texture of the layer's own `copy` for a use that needs
    /// `wanted` ([`HostList::own_use`]): with `LARP_TWIN_BATCH_BARRIERS`
    /// added to `carry`, the transitions a twin's copy and its plane's pass
    /// record in one call later ([`HostList::record_carried`]); else
    /// recorded at once, as before.
    pub(super) fn own_use_carried(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
        batch: bool,
        carry: &mut Vec<D3D12_RESOURCE_BARRIER>,
    ) {
        if batch {
            carry.extend(self.own_transition(copy, wanted));
        } else {
            self.own_use(copy, wanted);
        }
    }

    /// Records the transitions `carry` holds ([`HostList::own_use_carried`],
    /// [`record_twin_copy`]'s last) in one `ResourceBarrier` call, and
    /// empties it. Each names another resource and each is due before the
    /// next command of the list: in one call they order the same work
    /// before and after them as one call each did.
    pub(super) fn record_carried(&self, carry: &mut Vec<D3D12_RESOURCE_BARRIER>) {
        if carry.is_empty() {
            return;
        }
        self.note_gpu_barrier_work();
        // SAFETY: an open list; transitions of live textures and buffers
        // (the twin's, held by the list, `HostList::holds_twin`).
        let saved = drain_carried(carry, |b| unsafe { self.list.ResourceBarrier(b) });
        TWIN_BATCHED.fetch_add(saved as u64, Ordering::Relaxed);
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    pub(super) fn own_back(&self) {
        if !self.has_dirty(DIRTY_AWAY) {
            return;
        }
        const COMPUTE_STATES: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
        let away = std::mem::take(&mut *self.away.lock().unwrap_or_else(|e| e.into_inner()));
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| {
                let rest = copy.rest()?;
                let (from, to) = if self.compute {
                    (*state & COMPUTE_STATES, rest & COMPUTE_STATES)
                } else {
                    (*state, rest)
                };
                (from != to).then(|| {
                    transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32))
                })
            })
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        self.mark_dirty(DIRTY_TWINS);
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).entry(std::sync::Arc::as_ptr(twin) as usize).or_insert_with(|| twin.clone());
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False if the pair already matches, or for ranges of a texture with
    /// a stencil plane (whose planes are copied whole).
    ///
    /// With `LARP_TWIN_BATCH_BARRIERS` the transitions due behind the copy
    /// (the twin back to its resting state, the buffer a stencil plane is
    /// copied through back to the common state) are left in `carry`, which
    /// the caller records before its next command ([`HostList::record_carried`]),
    /// in one call with any of its own; the twin's move ahead of the copy
    /// goes in one call with the buffer's.
    pub(super) fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
        carry: &mut Vec<D3D12_RESOURCE_BARRIER>,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() {
            if sub != crate::barriers::WHOLE && !plane_ranges() {
                return false;
            }
            let Some(range) = plane_range(sub, depth.shape()) else { return false };
            if range[4] + range[5] == 1 {
                if colour || twin.plane_if_made().is_none() { return false; }
                self.note_twin_write(depth.texture.as_raw() as usize);
                self.holds_twin(twin);
                self.mark_dirty(DIRTY_NAMED);
                self.named.lock().unwrap_or_else(|e| e.into_inner())
                    .entry(std::sync::Arc::as_ptr(depth) as usize)
                    .or_insert_with(|| Named::of(depth)).write = true;
                return true;
            }
        }
        let sync = TwinSync::for_twin(depth, twin, sub);
        let mut known = sync;
        let mut requested = sub;
        if let Some(next) = sync
            && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED
        {
            static TRIM: OnceLock<bool> = OnceLock::new();
            let allow_strip = twin.through.is_none()
                && depth.shape()[2] == 1
                && *TRIM.get_or_init(|| opt_flag("LARP_TWIN_STRIPS"));
            let tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
            if tracker.covers(next) {
                if twin.has_plane() {
                    TWIN_OPT_PROVED[1].fetch_add(1, Ordering::Relaxed);
                }
                return false;
            }
            if allow_strip
                && let Some((union, strip)) = tracker.extend(next)
            {
                known = Some(union);
                requested = strip;
            }
        }
        // Invalidate only proofs that mention the destination. This also
        // handles an untrackable copy or a pair sharing one resource.
        let dest = if colour { &twin.colour.texture } else { &depth.texture };
        self.note_twin_write(dest.as_raw() as usize);
        self.holds_twin(twin);
        if !colour {
            self.mark_dirty(DIRTY_NAMED);
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            named.entry(std::sync::Arc::as_ptr(depth) as usize).or_insert_with(|| Named::of(depth)).write = true;
        }
        crate::cardzones::own(self, "layer: depth textures and their twins");
        let batch = twin_batch_barriers();
        self.own_use_carried(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE }, batch, carry);
        let sub = if requested == sub && sync.is_some_and(|range| range.is_whole(depth.shape())) {
            crate::barriers::WHOLE
        } else {
            requested
        };
        let copied = record_twin_copy(&self.list, depth, twin, sub, colour, batch, carry);
        self.own_use_carried(&twin.colour, UNORDERED_ACCESS, batch, carry);
        // Stencil alone cannot prove a pair with a separate depth plane,
        // except behind the copy into the twins (`LARP_TWIN_SKIP_CLEAN`).
        if copied && twin_proves_after_copy(twin.has_plane(), colour, twin_skip_clean())
            && let Some(entry) = known
        {
            self.mark_dirty(DIRTY_SYNCED_TWIN);
            let mut tracker = self.synced_twin.lock().unwrap_or_else(|e| e.into_inner());
            tracker.record(entry);
            self.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);
            if twin.has_plane() {
                TWIN_SKIP_CLEAN_PROVED.fetch_add(1, Ordering::Relaxed);
            }
        }
        copied
    }

    /// Whether this list's inline `TwinLedger` was touched since its last reset.
    #[inline(always)]
    pub(crate) fn has_twin_ledger(&self) -> bool {
        self.has_dirty(DIRTY_TWIN_LEDGER)
    }

    /// Runs `f` on this list's inline `TwinLedger` (no global mutex).
    pub(crate) fn with_twin_ledger<R>(&self, f: impl FnOnce(&mut crate::barriers::ListLedger) -> R) -> R {
        self.mark_dirty(DIRTY_TWIN_LEDGER);
        let mut ledger = self.twin_ledger.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut ledger)
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    /// Returns `true` only when `self.twin_copy` actually executed and
    /// returned `true` (`false` when gated out by `LARP_TWIN_ASKED_GATE`,
    /// when left due by `LARP_TWIN_GIVE_LATE` or when `twin_copy` returned
    /// `false`).
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) -> bool {
        let outcome = twin_in_result(crate::perf_flags::twin_asked_gate(), twin_asked(twin).0, || {
            !self.twin_in_later(depth, twin, sub) && self.give_twin(depth, twin, sub)
        });
        let Some(copied) = outcome else {
            // `LARP_TWIN_ASKED_GATE`: no unordered view of the twin was ever
            // made, so no shader reads what the copy would give it.
            TWIN_GATED[0].fetch_add(1, Ordering::Relaxed);
            return false;
        };
        copied
    }

    /// Records the copy [`HostList::twin_in`] is for.
    pub(super) fn give_twin(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) -> bool {
        let mut carry = Vec::new();
        let copied = self.twin_copy(depth, twin, sub, true, &mut carry);
        if copied {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
        self.record_carried(&mut carry);
        copied
    }

    /// `LARP_TWIN_GIVE_LATE`: notes the copy [`HostList::twin_in`] is asked
    /// for as due, to be recorded ahead of the first command that may need
    /// it. False where it is to be recorded at once.
    ///
    /// Until that command nothing reads the twin and nothing writes the
    /// depth texture, which the title's barrier has in the layout the copy
    /// reads it in, ordered behind all that wrote it: later the copy gives
    /// the twin the same. And there may be no such command:
    /// - a program that writes the depth plane only of a texture with a
    ///   stencil plane leaves the stencil plane's twin as it is; the copy
    ///   back into the plane is left out with the copy due
    ///   ([`HostList::take_due`]);
    /// - a dispatch that writes every texel of the twin needs none of them
    ///   ([`TwinReach::Covers`]).
    ///
    /// The wait ends at a command that may reach a twin
    /// ([`HostList::note_gpu_commands`], [`HostList::note_dispatch`]), at
    /// any write of the title's to a texture other than a shader's
    /// ([`HostList::uses`]), at a title barrier that does more to the
    /// texture than take it whole out of UNORDERED_ACCESS
    /// (`crate::barriers` `twin_can_wait`) and at the close. Only textures
    /// of one mip and slice wait: of others, barriers and views may name a
    /// part.
    pub(super) fn twin_in_later(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) -> bool {
        if !crate::perf_flags::twin_give_late() {
            return false;
        }
        // The pass recorder reads the twins ahead of the commands it takes.
        #[cfg(feature = "diagnostics")]
        if crate::passrec::on() {
            return false;
        }
        let stencil = twin.through.is_some();
        if !holds_colour_twin(sub, depth.shape(), stencil)
            || stencil && sub != crate::barriers::WHOLE && !plane_ranges()
        {
            return false;
        }
        // A pair proved the same: `twin_copy` finds nothing to record.
        if self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED
            && let Some(next) = TwinSync::for_twin(depth, twin, sub)
            && self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).covers(next)
        {
            return false;
        }
        let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
        if due.twins.iter().any(|t| std::sync::Arc::ptr_eq(&t.twin, twin)) {
            // Taken into the layout twice with no way out between.
            drop(due);
            self.give_twins();
            return false;
        }
        due.twins.push(TwinDue {
            depth: depth.clone(),
            twin: twin.clone(),
            sub,
            viewed: [false; 2],
            plane: false,
        });
        self.any_due.store(true, Ordering::Relaxed);
        TWINS_LATE[0].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Whether the list owes copies into twins ([`HostList::twin_in_later`]).
    #[inline(always)]
    pub(crate) fn twins_due(&self) -> bool {
        self.any_due.load(Ordering::Relaxed)
    }

    /// Records every copy into a twin that is due.
    pub(crate) fn give_twins(&self) {
        if !self.twins_due() {
            return;
        }
        self.any_due.store(false, Ordering::Relaxed);
        let due = std::mem::take(&mut *self.due.lock().unwrap_or_else(|e| e.into_inner()));
        for t in &due.twins {
            self.give_twin(&t.depth, &t.twin, t.sub);
        }
    }

    /// Whether every copy due can wait on, by `can_wait` of its depth
    /// texture and whether the twin stands for a stencil plane.
    pub(crate) fn twins_can_wait(
        &self,
        can_wait: impl Fn(&std::sync::Arc<crate::resource::HostTexture>, bool) -> bool,
    ) -> bool {
        let due = self.due.lock().unwrap_or_else(|e| e.into_inner());
        due.twins.iter().all(|t| can_wait(&t.depth, t.twin.through.is_some()))
    }

    /// Before the views of a dispatch are bound: those of twins
    /// ([`HostList::twin_viewed`]) are its own from here on.
    #[inline]
    pub(crate) fn begin_twin_views(&self) {
        if self.twins_due() {
            let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
            due.viewed = false;
            for t in &mut due.twins {
                t.viewed = [false; 2];
            }
        }
    }

    /// The command being bound has an unordered access view of `twin`:
    /// `plane`, of the depth plane's twin, else of the colour twin.
    pub(crate) fn twin_viewed(&self, twin: &std::sync::Arc<crate::resource::Twin>, plane: bool) {
        let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
        due.viewed = true;
        for t in &mut due.twins {
            if std::sync::Arc::ptr_eq(&t.twin, twin) {
                t.viewed[usize::from(plane)] = true;
            }
        }
    }

    /// Ahead of a dispatch that reaches `reach` of the twins (`writes`: it
    /// may write them): the copies due that it may need are recorded, one
    /// it writes over whole is forgotten, the others stay due
    /// ([`due_step`]). Whether any was recorded.
    #[cold]
    pub(super) fn settle_twins(&self, reach: TwinReach, writes: bool) -> bool {
        let mut give = Vec::new();
        {
            let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
            let TwinsDue { twins, viewed } = &mut *due;
            let only = twins.iter().filter(|t| t.viewed[0]).count() == 1;
            let mut at = 0;
            while let Some(t) = twins.get_mut(at) {
                match due_step(reach, *viewed, t.viewed[0], only, t.size()) {
                    DueStep::Keep => {
                        t.plane |= writes && t.viewed[1];
                        at += 1;
                    }
                    DueStep::Give => give.push(twins.swap_remove(at)),
                    DueStep::Drop => {
                        drop(twins.swap_remove(at));
                        TWINS_LATE[1].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            self.any_due.store(!twins.is_empty(), Ordering::Relaxed);
        }
        for t in &give {
            self.give_twin(&t.depth, &t.twin, t.sub);
        }
        !give.is_empty()
    }

    /// Where the title takes the subresources `sub` of `depth` out of
    /// UNORDERED_ACCESS with the copy into its colour twin still due: no
    /// command reached that twin, so neither that copy nor the one back
    /// gives anything. Returns whether a dispatch may have written the depth
    /// plane's twin meanwhile; none where no copy was due.
    pub(super) fn take_due(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) -> Option<bool> {
        if !self.twins_due() {
            return None;
        }
        let mut due = self.due.lock().unwrap_or_else(|e| e.into_inner());
        let at = due.twins.iter().position(|t| std::sync::Arc::ptr_eq(&t.twin, twin))?;
        if !holds_colour_twin(sub, depth.shape(), twin.through.is_some()) {
            // (`crate::barriers` `twin_can_wait` leaves none such due.)
            drop(due);
            self.give_twins();
            return None;
        }
        let plane = due.twins.swap_remove(at).plane;
        self.any_due.store(!due.twins.is_empty(), Ordering::Relaxed);
        TWINS_LATE[2].fetch_add(1, Ordering::Relaxed);
        Some(plane)
    }

    /// For [`HostList::twin_out`] when only the depth plane's twin was ever
    /// asked for (`LARP_TWIN_ASKED_GATE`): what [`HostList::twin_copy`]
    /// notes for the depth texture written, without the stencil plane's
    /// copy. False where `twin_copy` would refuse the range or finds the
    /// pair already proved equal (its plane pass is left out with it).
    pub(super) fn twin_plane_only(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) -> bool {
        if twin.through.is_some() && sub != crate::barriers::WHOLE && !plane_ranges() {
            return false;
        }
        if let Some(next) = TwinSync::for_twin(depth, twin, sub)
            && self.gpu_work.load(Ordering::Relaxed) == GPU_TWIN_SYNCED
            && self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).covers(next)
        {
            TWIN_OPT_PROVED[1].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.note_twin_write(depth.texture.as_raw() as usize);
        self.holds_twin(twin);
        self.mark_dirty(DIRTY_NAMED);
        self.named.lock().unwrap_or_else(|e| e.into_inner())
            .entry(std::sync::Arc::as_ptr(depth) as usize)
            .or_insert_with(|| Named::of(depth)).write = true;
        crate::cardzones::own(self, "layer: depth textures and their twins");
        true
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the affected range taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    /// Returns [`TwinOut`]: `left_written` when the caller must start its
    /// next whole barrier from DEPTH_STENCIL_WRITE, and `colour_copied` only
    /// when the colour twin's copy actually executed and returned `true`.
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        keep_written: bool,
    ) -> TwinOut {
        // What the copy left due (`LARP_TWIN_BATCH_BARRIERS`) and the pass
        // did not take: recorded before anything else of the list's.
        let mut carry = Vec::new();
        let out = self.twin_out_carried(depth, twin, sub, keep_written, &mut carry);
        self.record_carried(&mut carry);
        out
    }

    /// [`HostList::twin_out`], the transitions due behind the stencil
    /// plane's copy in `carry` ([`HostList::twin_copy`]): with
    /// `LARP_TWIN_BATCH_BARRIERS`, the depth plane's twin's move to be read
    /// by the plane's pass joins them, one `ResourceBarrier` call ahead of
    /// the pass where there were two (and one more ahead of the copy).
    pub(super) fn twin_out_carried(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        keep_written: bool,
        carry: &mut Vec<D3D12_RESOURCE_BARRIER>,
    ) -> TwinOut {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        // `LARP_TWIN_ASKED_GATE`: a twin no unordered view was ever made of
        // holds nothing a shader wrote; neither its copy nor its plane's
        // pass gives the depth texture anything.
        let (run_colour, run_plane) =
            twin_out_targets(crate::perf_flags::twin_asked_gate(), twin_asked(twin));
        let run_plane = run_plane && twin.plane_if_made().is_some();
        // `LARP_TWIN_GIVE_LATE`: a twin that was never given the texture's
        // contents, as nothing reached it, has none to give back.
        let late = self.take_due(depth, twin, sub);
        let (run_colour, run_plane) = match late {
            Some(plane) => (false, run_plane && plane),
            None => (run_colour, run_plane),
        };
        let gated = u64::from(late.is_none());
        if !run_colour && !run_plane {
            TWIN_GATED[1].fetch_add(gated, Ordering::Relaxed);
            return TwinOut { left_written: false, colour_copied: false };
        }
        let copied = run_colour;
        if copied {
            if !self.twin_copy(depth, twin, sub, false, carry) {
                return TwinOut { left_written: false, colour_copied: false };
            }
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        } else {
            TWIN_GATED[1].fetch_add(gated, Ordering::Relaxed);
            if !self.twin_plane_only(depth, twin, sub) {
                return TwinOut { left_written: false, colour_copied: false };
            }
        }
        let colour_copied = copied;
        if !run_plane {
            return TwinOut { left_written: false, colour_copied };
        }
        let Some(plane) = twin.plane_if_made() else { return TwinOut { left_written: false, colour_copied } };
        let Some(range) = plane_range(sub, depth.shape()) else { return TwinOut { left_written: false, colour_copied } };
        if range[4] != 0 { return TwinOut { left_written: false, colour_copied }; }
        if self.compute {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("depth twin plane pass skipped on a compute command list (said once)");
            });
            return TwinOut { left_written: false, colour_copied };
        }
        let heaps = if crate::perf_flags::plane_main_heap() { main_plane_heaps() } else { None };
        if let Some((ring, samplers)) = &heaps {
            // Named by the pass's commands: held until the list is reset.
            self.keep(&ring.heap);
            if let Some(samplers) = samplers {
                self.keep(&samplers.0);
            }
        }
        // The plane's twin is no command's between here and the pass: its
        // move may stand ahead of the query's end and the depth texture's
        // barrier, in one call with what the copy left due.
        let batch = twin_batch_barriers();
        if batch {
            carry.extend(self.own_transition(plane, PIXEL_SHADER_RESOURCE));
            self.record_carried(carry);
        }
        let mut drawn = false;
        crate::query::outside(self, || {
            let [mut write, mut back] = crate::barriers::depth_written(depth);
            if sub != crate::barriers::WHOLE {
                write.sub = range;
                back.sub = range;
            }
            crate::barriers::record_textures(&self.list, &[write]);
            if !batch {
                self.own_use(plane, PIXEL_SHADER_RESOURCE);
            }
            drawn = record_plane_pass(range, &self.list, &depth.texture, &plane.texture, heaps.as_ref());
            self.own_use(plane, UNORDERED_ACCESS);
            if !plane_pass_stays_written(keep_written, drawn, sub) {
                crate::barriers::record_textures(&self.list, &[back]);
            }
        });
        self.pass_state.store(true, Ordering::Relaxed);
        // A whole pass follows a whole stencil copy. A partial pass, a
        // skipped draw, a stencil-only copy or a pass with the stencil
        // plane's copy gated out (`LARP_TWIN_ASKED_GATE`: its twin may be
        // stale) cannot establish this proof.
        if copied && drawn && sub == crate::barriers::WHOLE
            && let Some(entry) = TwinSync::for_twin(depth, twin, sub)
        {
            self.mark_dirty(DIRTY_SYNCED_TWIN);
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).record(entry);
            self.gpu_work.store(GPU_TWIN_SYNCED, Ordering::Relaxed);
            TWIN_OPT_PROVED[0].fetch_add(1, Ordering::Relaxed);
        }
        let left_written = plane_pass_stays_written(keep_written, drawn, sub);
        if left_written {
            TWIN_FAST_FOLDED.fetch_add(1, Ordering::Relaxed);
        }
        TwinOut { left_written, colour_copied }
    }

    /// Before a draw or dispatch sets anything on the list: whether the
    /// list holds the state of the pass that draws a depth plane's twin
    /// into the plane ([`HostList::twin_out`]), which the caller replaces
    /// with the title's.
    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }
}
