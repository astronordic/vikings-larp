//! Groups of one call joined into batches.

use super::*;

pub(super) fn ordering_boundary(globals: &[Global], textures: &[Texture]) -> bool {
    globals.iter().any(|&g| g == FULL || has_split(g) || g.access.contains(&ACCESS_NO_ACCESS))
        || textures.iter().any(Texture::ordering_boundary)
}

impl Batch {
    pub(crate) fn new(globals: &[Global], textures: &[Texture]) -> Self {
        Self { globals: globals.into(), textures: textures.into(), prefix: 0, textures_checked: false }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.textures.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.textures.clear();
        self.prefix = 0;
        self.textures_checked = false;
        // Do not retain an exceptional run spanning many groups on
        // every pooled command list. Keep up to one full group per kind.
        if self.globals.capacity() > MOST_RECORDS as usize {
            self.globals = Default::default();
        }
        if self.textures.capacity() > MOST_RECORDS as usize {
            self.textures = Default::default();
        }
    }

    /// A failed merge leaves both sides intact. The caller must record and
    /// clear this batch before accepting the new one. Never move a global
    /// wait ahead of a texture transition: a global joining a batch with
    /// textures is recorded behind them ([`Batch::prefix`]).
    pub(crate) fn try_merge(&mut self, globals: &[Global], textures: &[Texture]) -> bool {
        if self.is_empty() {
            if !globals.is_empty() {
                self.globals.extend_from_slice(globals);
            }
            if let [texture] = textures {
                self.textures.push(*texture);
            } else if !textures.is_empty() {
                self.textures.extend_from_slice(textures);
            }
            return true;
        }
        let mixed = !globals.is_empty() && !self.textures.is_empty();
        self.merge(
            globals, textures, mixed && list_start_dedup_enabled(), mixed && mixed_barriers_enabled(),
            !textures.is_empty() && repeat_barriers_enabled(),
        )
    }

    /// [`Batch::try_merge`] with `LARP_LIST_START_DEDUP` and mixed
    /// coalescing off and `LARP_COALESCE_REPEAT_BARRIERS` given.
    #[cfg(test)]
    pub(super) fn try_merge_repeats(&mut self, globals: &[Global], textures: &[Texture], repeats: bool) -> bool {
        self.merge(globals, textures, false, false, repeats)
    }

    /// [`Batch::try_merge`] with `LARP_LIST_START_DEDUP` given and mixed
    /// coalescing off: `subsume` lets a call whose globals the pending
    /// globals all cover ([`globals_subsumed`]) join a batch that holds
    /// textures, its globals left out (nothing moves ahead of a pending
    /// transition: the pending globals are recorded where they stood).
    #[cfg(test)]
    pub(crate) fn try_merge_with(&mut self, globals: &[Global], textures: &[Texture], subsume: bool) -> bool {
        self.merge(globals, textures, subsume, false, false)
    }

    /// [`Batch::try_merge`] with `LARP_LIST_START_DEDUP` off and
    /// `LARP_COALESCE_MIXED_BARRIERS` given.
    #[cfg(test)]
    pub(super) fn try_merge_mixed(&mut self, globals: &[Global], textures: &[Texture], mixed: bool) -> bool {
        self.merge(globals, textures, false, mixed, false)
    }

    /// `subsume` (`LARP_LIST_START_DEDUP`) is tried first: a covered global
    /// is left out where the pending ones stand. `mixed`
    /// (`LARP_COALESCE_MIXED_BARRIERS`) then lets a remaining global follow
    /// a texture-only prefix as its own later group: T,G and T,G,T but never
    /// G,T,G (two distinct global groups), never across a hazard.
    /// `repeats` (`LARP_COALESCE_REPEAT_BARRIERS`) lets a call without
    /// remaining globals whose entries naming pending ranges all repeat the batch
    /// ([`repeats_pending`]) join it, those entries left out.
    pub(super) fn merge(&mut self, globals: &[Global], textures: &[Texture], subsume: bool, mixed: bool, repeats: bool) -> bool {
        if globals.is_empty() && textures.is_empty() {
            return true;
        }
        let mut globals = globals;
        if !self.is_empty() {
            if self.full() && globals == [FULL] && textures.is_empty() {
                return true;
            }
            let unchecked = if self.textures_checked { &[][..] } else { self.textures.as_slice() };
            if ordering_boundary(&self.globals, unchecked) || ordering_boundary(globals, textures) {
                return false;
            }
            // Prove global coverage before testing overlaps. A repeated
            // UAV call can carry both a global and a same-layout texture
            // dependency. Neither may be dropped unless both tests pass.
            let covered = subsume
                && !self.textures.is_empty()
                && !globals.is_empty()
                && globals_subsumed(&self.globals, globals)
                && !self.textures[self.prefix.min(self.textures.len())..]
                    .iter()
                    .any(|t| globals.iter().any(|g| transition_chains_global(t, g)));
            if covered {
                globals = &[];
            }
            let overlaps = |b: &Texture| {
                self.textures.iter().any(|a| a.resource == b.resource && subresources_overlap(a.sub, b.sub))
            };
            if let Some(first) = textures.iter().position(overlaps) {
                // `LARP_COALESCE_REPEAT_BARRIERS`: joins only where every
                // entry naming a pending range repeats the pending batch
                // ([`repeats_pending`]); those entries are left out below.
                if !repeats
                    || !globals.is_empty()
                    || !textures.iter().enumerate().skip(first).filter(|(i, b)| *i == first || overlaps(b)).all(|(at, b)| {
                        repeats_pending(&self.textures, self.prefix, !self.globals.is_empty(), &textures[..at], b)
                    })
                {
                    return false;
                }
                let pending = self.textures.len();
                self.textures.extend_from_slice(&textures[..first]);
                let mut left_out = 1u64;
                for b in &textures[first + 1..] {
                    if self.textures[..pending].iter().any(|a| a.resource == b.resource && subresources_overlap(a.sub, b.sub)) {
                        left_out += 1;
                    } else {
                        self.textures.push(*b);
                    }
                }
                REPEATS_JOINED.fetch_add(left_out, std::sync::atomic::Ordering::Relaxed);
                if covered {
                    LIST_START_DEDUPED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.textures_checked = true;
                return true;
            }
            if covered {
                LIST_START_DEDUPED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if !self.textures.is_empty() && !globals.is_empty() {
                // G,T,G needs two distinct global groups. Never deduplicate
                // globals across intervening transitions.
                if !mixed
                    || (!self.globals.is_empty() && self.prefix != self.textures.len())
                    || mixed_hazard(&self.textures, globals)
                {
                    return false;
                }
                if self.globals.is_empty() {
                    MIXED_COALESCED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                self.prefix = self.textures.len();
            }
            self.textures_checked = true;
        }
        if !globals.is_empty() {
            let had_globals = !self.globals.is_empty();
            self.globals.extend_from_slice(globals);
            if had_globals {
                let n = compact_globals(&mut self.globals, barrier_merge_enabled());
                self.globals.truncate(n);
            }
        }
        self.textures.extend_from_slice(textures);
        true
    }

    pub(crate) fn full(&self) -> bool {
        self.textures.is_empty() && self.globals.as_slice() == [FULL]
    }

    /// Before recording: drops globals another global of the batch covers
    /// on both sync and both access slots ([`subsume_globals`]; one
    /// `Barrier` group, so order within it never mattered) and says whether
    /// anything is left to record. The texture order and the T,G prefix
    /// stay as merged. Adapted from larp-more-better v0.7.0
    /// (`PendingBarriers::prepare_flush`) via tequila-smooth,
    /// GPL-3.0-or-later.
    pub(crate) fn prepare_flush(&mut self) -> bool {
        if self.globals.len() > 1 && barrier_merge_enabled() {
            let n = subsume_globals(&mut self.globals);
            self.globals.truncate(n);
        }
        !self.is_empty()
    }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList7) {
        if !self.is_empty() {
            record_ordered(&self.globals, &self.textures, self.prefix, |groups| {
                // SAFETY: an open list, the textures held by the originating
                // host list; native layouts as in record().
                unsafe { list.Barrier(groups) };
            });
        }
    }
}

/// Folded preludes share exactly the same conflict rules as live lists.
/// Reuse a single scratch batch and never buffer across a prelude command.
pub(super) fn coalesce_batches(batches: &[Batch], enabled: bool, mut emit: impl FnMut(&Batch)) {
    if !enabled || batches.len() < 2 {
        for batch in batches.iter().filter(|b| !b.is_empty()) {
            emit(batch);
        }
        return;
    }
    let mut pending = Batch::default();
    for batch in batches.iter().filter(|b| !b.is_empty()) {
        // An already coalesced input cannot be flattened back into G,T.
        if batch.prefix != 0 {
            if !pending.is_empty() {
                emit(&pending);
                pending.clear();
            }
            emit(batch);
        } else if !pending.try_merge(&batch.globals, &batch.textures) {
            emit(&pending);
            pending.clear();
            pending.try_merge(&batch.globals, &batch.textures);
        }
    }
    if !pending.is_empty() {
        emit(&pending);
    }
}

pub(crate) fn record_batches(list: &ID3D12GraphicsCommandList7, batches: &[Batch]) {
    coalesce_batches(batches, coalesce_list_barriers(), |batch| batch.record(list));
}

/// Whether a copy of `depth` into its colour twin that a list still owes
/// (`LARP_TWIN_GIVE_LATE`, `HostList::twin_in`) can wait behind the call
/// `read`; `stencil`: the twin stands for the texture's stencil plane.
/// - A call that does not name the texture leaves it as it is, unless the
///   texture lies in the alias pool and the call gives memory of the pool
///   to a texture whose contents it drops.
/// - A call that names it has to take it out of UNORDERED_ACCESS, all the
///   twin stands for, by one entry that keeps its contents: what
///   `HostList::twin_out` settles with no copy.
/// - Of a call with a texture the host refused, too little is known.
pub(super) fn twin_can_wait(read: &Read, depth: &std::sync::Arc<crate::resource::HostTexture>, stencil: bool) -> bool {
    if read.refused != 0 {
        return false;
    }
    let raw = depth.texture.as_raw();
    let mut named = read.textures.iter().filter(|t| t.resource == raw);
    match (named.next(), named.next()) {
        (None, _) => {
            !depth.pooled()
                || !read
                    .textures
                    .iter()
                    .zip(&read.says)
                    .any(|(t, &(at, _))| t.discards_contents() && read.copies[at].pooled())
        }
        (Some(entry), None) => {
            !entry.discards_contents()
                && read.twins.iter().any(|(into, at, _, sub)| {
                    !into
                        && read.copies[*at].texture.as_raw() == raw
                        && crate::host::holds_colour_twin(*sub, depth.shape(), stencil)
                })
        }
        _ => false,
    }
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). `ran`: the title's list may
/// have run shaders before `list`, which goes on with it (`crate::list`'s
/// cuts). Whether an entry orders execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, ran: bool, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        read.ran = ran || list.ran_shaders();
        self::read(count, groups, read);
        read.prepare_for_list(list.compute);
        // `LARP_DISCARD_ZERO`: S3 ROP fast-clear / zero-copy plan (zero COM calls).
        discard_zero_plan(read, list.compute);
        let has_zero = !read.zeroed.is_empty() || !read.copied.is_empty();
        // `LARP_TWIN_GIVE_LATE`: ahead of all the call records, the copies
        // into twins that cannot wait behind it.
        if list.twins_due() && !list.twins_can_wait(|depth, stencil| twin_can_wait(read, depth, stencil)) {
            list.give_twins();
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        let versioned = crate::host::twin_versioning();
        // (`Read::statements`, its fields borrowed apart.)
        for (i, (texture, &(at, says))) in read.textures.iter().zip(&read.says).enumerate() {
            // A texture given zeros is written in this list.
            let says = says || read.zeroed.contains(&i) || read.copied.contains(&i);
            list.stated(&read.copies[at], texture.sub, texture.layout[1], says);
            if crate::rrraw::state::armed() {
                read.copies[at].note_stated_layout0(texture.sub, crate::barriers::stated_layout(texture.layout));
            }
            if texture.discards_contents() {
                let raw = read.copies[at].texture.as_raw() as usize;
                if !read.discarded.contains(&raw) {
                    read.discarded.push(raw);
                    read.discarded_pooled = read.discarded_pooled || (versioned && read.copies[at].pooled());
                }
            }
        }
        let discard_scope = twin_discard_scope(read.discarded.len(), versioned, read.discarded_pooled);
        invalidate_discarded_twins(list, &read.discarded, discard_scope);
        // The list's own barrier below advances the indirect epoch. Compare
        // the incoming epoch and publish the outgoing one only after copies
        // out, zeroing and discard invalidations have run. Lists that never
        // touched their twin ledger skip locking it on discards/refusals.
        let ledger = (!read.twin_steps.is_empty()
            || ((discard_scope != TwinDiscard::Untouched || read.refused != 0) && list.has_twin_ledger()))
            && ledger_enabled();
        let before = ledger.then(|| list.indirect_epoch());
        let (batch, stencil) = batch_twins(read.twins.len(), ledger, &read.textures);
        // `LARP_TWIN_COALESCE`: the call joins the list's pending barriers
        // as a call without twins does ([`twin_call_queues`]).
        let queues = twin_call_queues(
            !read.twins.is_empty(),
            !has_zero,
            twin_coalesce(),
            coalesce_list_barriers(),
        );
        if !read.twins.is_empty() && !twin_call_skips_flush(queues, read.twins.iter().any(|t| !t.0)) {
            list.flush_pending_barriers();
        }
        let track_copied = ledger && !read.twin_steps.is_empty();
        if track_copied {
            read.twin_copied.clear();
            read.twin_copied.resize(read.twins.len(), false);
        }
        let outs = read.twin_runs(false, batch, stencil);
        let single_pass = outs.len() == 1 && read.twin_waits.is_empty() && !has_zero;
        for (indices, sub) in outs {
            let (_, at, twin, _) = &read.twins[indices.start];
            let depth = &read.copies[*at];
            let exit = (!list.compute && sub == WHOLE && twin.plane_if_made().is_some())
                .then(|| plane_pass_exit_entry(&read.textures, depth.texture.as_raw()))
                .flatten()
                .filter(|&i| twin_fast().unwrap_or_else(|| automatic_plane_exit(&read.textures[i])));
            let out = list.twin_out(depth, twin, sub, exit.is_some());
            #[cfg(feature = "diagnostics")]
            if out.colour_copied {
                stats::copied(false, twin.through.is_some(), sub == WHOLE, indices.len());
            }
            if out.left_written
                && let Some(entry) = exit
            {
                fold_plane_pass_exit(&mut read.textures[entry], single_pass || twin_fast() == Some(true));
            }
            if track_copied {
                read.twin_copied[indices].fill(out.colour_copied);
            }
        }
        if !read.twin_waits.is_empty() {
            // The legacy wait is native work. Flush earlier title batches
            // first and prevent folding this list into a texture-only prelude.
            list.note_gpu_barrier_work();
            for twin in &read.twin_waits {
                list.holds_twin(twin);
            }
            crate::host::order_scoped_uavs(&list.list, read.twin_waits.iter().flat_map(|twin| {
                std::iter::once(&twin.colour.texture).chain(twin.plane_if_made().map(|plane| &plane.texture))
            }));
        }
        // `LARP_DEEP_BARRIERS` / `LARP_COPY_BATCH_BARRIERS`: entries that
        // order nothing are left out ([`refine_call`]). Not where zeros are
        // given: those keep the places of the call's entries.
        if !has_zero {
            refine_call(&mut read.kept, &mut read.textures, crate::perf_flags::deep_barriers(), crate::perf_flags::copy_batch_barriers());
        }
        if !(read.kept.is_empty() && read.textures.is_empty()) {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if read.twins.is_empty() && !has_zero {
                list.note_barriers(&read.kept, &read.textures);
            } else if queues {
                // Kept from folding into a barrier prelude; the pending
                // batch stays open for this call to join.
                list.note_queued_barrier_work();
                TWIN_CALLS_QUEUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                // Fast-clears / zero-copies are native work: flush earlier
                // batches and keep this list from folding into a prelude.
                list.note_gpu_barrier_work();
            }
            if before.is_some() {
                // The ledger takes this call's epoch below.
                list.bump_indirect_epoch();
            } else {
                // Names no depth texture with a twin, discards nothing,
                // refuses nothing: no pair's contents move.
                bump_barrier_epoch(list);
            }
            if has_zero {
                zero_textures(list, read);
            } else if (read.twins.is_empty() || queues) && coalesce_list_barriers() {
                list.queue_barriers(&read.kept, &read.textures);
            } else {
                record(&list.list7, &read.kept, &read.textures);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        invalidate_discarded_twins(list, &read.discarded, discard_scope);
        if let Some(before) = before {
            read.twin_skip.resize(read.twins.len(), false);
            with_ledger(list, |l| {
                l.begin(list.id(), before, list.uses_key().1);
                l.epoch = list.indirect_epoch();
                l.twins.discards(&read.discarded, discard_scope);
                if read.refused != 0 || discard_scope == TwinDiscard::Every {
                    l.twins.clean.clear();
                } else {
                    l.twins.step(&read.twin_steps, &read.twin_copied, |i, needed| {
                        if let Some(sub) = needed {
                            if sub[4] == 1 && read.twins[i].3 == WHOLE && !partial_planes_enabled() {
                                return;
                            }
                            read.twins[i].3 = sub;
                            #[cfg(feature = "diagnostics")]
                            stats::add(stats::TWIN_TRIMMED, 1);
                        } else {
                            read.twin_skip[i] = true;
                        }
                    });
                }
            });
        }
        for _ in read.twin_skip.iter().filter(|&&skip| skip) {
            twin_copy_left_out();
        }
        for (indices, sub) in read.twin_runs(true, batch, stencil) {
            let (_, at, twin, _) = &read.twins[indices.start];
            // Entering UNORDERED_ACCESS lets shaders write the twin afterward,
            // and a false return means the copy was gated out or skipped; in
            // neither case may the pair be marked clean in `TwinLedger`.
            let _copied = list.twin_in(&read.copies[*at], twin, sub);
            #[cfg(feature = "diagnostics")]
            if _copied {
                stats::copied(true, twin.through.is_some(), sub == WHOLE, indices.len());
            }
        }
        // (The list holds the textures from here: `HostList::stated`.)
        read.textures.clear();
        read.copies.clear();
        read.twins.clear();
        read.twin_waits.clear();
        read.twin_steps.clear();
        read.twin_skip.clear();
        read.twin_copied.clear();
        read.discarded.clear();
        read.zeroed.clear();
        read.copied.clear();
        read.promoted_clears.clear();
        read.orders_indirect
    })
}
