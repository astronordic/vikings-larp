//! `State`: the slots of the view heap a draw may read.

use super::*;

impl State {
    /// Settles the heap pass this list part owes before it closes, is cut
    /// or ends at a write: a previous owner may have unwound, or finished
    /// only an earlier frame's pass (larp #5504). Ported from VODKA v0.7.7
    /// 976bcc1 (GPL-3.0-or-later).
    pub(super) fn settle_heap_pass(&mut self, list: &HostList) {
        let owed = std::mem::take(&mut self.heap_pass_owed);
        let owed_heap = std::mem::take(&mut self.heap_pass_heap);
        if owed == 0 || HEAP_PASS.completed.load(Ordering::Acquire) >= owed {
            return;
        }
        let started = std::time::Instant::now();
        // While another list part runs a pass, this one can only wait for
        // it: it does a share of the pass meanwhile. With none running it
        // runs the pass itself, at once.
        let idle = || {
            HEAP_PASS.completed.load(Ordering::SeqCst) >= owed || HEAP_PASS.current.load(Ordering::SeqCst) == 0
        };
        if heap_pass_help() && parallel_heap_pass() && !idle() && heap_pass_pool().help(idle) {
            HEAP_PASS_HELPED.fetch_add(1, Ordering::Relaxed);
        }
        let turn = HEAP_PASS.turn(owed, true);
        HEAP_PASS_SETTLE_WAITS.fetch_add(1, Ordering::Relaxed);
        HEAP_PASS_SETTLE_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        if let PassTurn::Run(pass) = turn {
            // The view heap bound now, else the one bound when the pass was
            // owed (a heap a list recorded with lives until the list ran).
            let heap = match self.view_heap() {
                Some((_, heap)) => Some(heap),
                None if owed_heap != 0 => Some(crate::descriptor::heap(owed_heap as This)),
                None => None,
            };
            if let Some(heap) = heap
                && let Some(host) = heap.host()
            {
                Self::run_heap_pass(list, heap, host, pass);
            }
        }
    }

    /// The view heap among the bound heaps (not the sampler heap): its
    /// title handle and the heap.
    pub(super) fn view_heap(&self) -> Option<(usize, &'static crate::descriptor::Heap)> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| (h, crate::descriptor::heap(h as This)))
            .find(|(_, h)| !h.samplers())
    }

    /// The heap pass itself ([`State::heap_buffers`]), run once per frame
    /// by whichever list part takes its turn ([`HeapPassGate`]).
    pub(super) fn run_heap_pass(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        pass: PassRun<'_>,
    ) {
        Self::heap_buffers_pass(list, heap, host, HeapPassScope::Full);
        pass.finish();
    }

    /// `scope`: [`HeapPassScope::Full`] makes every copy the heap's views
    /// read ready; [`HeapPassScope::Delta`] only those of the slots named
    /// since the last pass (a list whose full pass was recorded ahead,
    /// `LARP_HEAP_AHEAD=hybrid`).
    #[inline(never)]
    pub(crate) fn heap_buffers_pass(
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        scope: HeapPassScope,
    ) {
        /// Views of the pass between two looks at whether the device is gone.
        const HEAP_DEVICE_CHECK: usize = 512;
        let started = std::time::Instant::now();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let fast = fast_heap_pass();
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let part = larp_tracy::zone!("heap pass: slots to look at");
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = std::mem::take(&mut picks.scratch);
        slots.clear();
        slots.append(&mut host.buffer_changes());
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                slots.reserve(entries.len());
                for entry in entries {
                    slots.extend(picks.entries.of(entry));
                }
                let released = slots.len();
                if !changes.is_empty() {
                    let changes = joined(changes);
                    if fast {
                        picks.watches.meeting(&changes, &mut slots);
                    } else {
                        picks.watches.meeting_linear(&changes, &mut slots);
                    }
                }
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                let all_buf = host.buffer_slots();
                slots.extend(all_buf);
                slots.extend(picks.watches.slots());
                true
            }
        };
        if slots.len() > 1 {
            slots.sort_unstable();
            slots.dedup();
        }
        if all {
            why[3] = slots.len() as u64;
        }
        drop(part);
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // A delta whose logs were lost looked at every slot: it makes every
        // copy ready, as a full pass does.
        let delta = scope == HeapPassScope::Delta && !all;
        if delta && slots.is_empty() {
            // Nothing named since the last pass: no slot to look at, no
            // copy to refresh, and no device query.
            picks.scratch = slots;
            drop(kept);
            crate::heapahead::caught_up(0, 0, started);
            return;
        }
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        #[cfg(feature = "diagnostics")]
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all && !delta {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let list_id = list.id() as usize;
        #[cfg(feature = "diagnostics")]
        let parallel_len = named;
        #[cfg(not(feature = "diagnostics"))]
        let parallel_len = slots.len();
        let mut alive =
            !slots.is_empty() && !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        let heap_geom = heap.handle(0).and_then(|start| {
            let end = heap.end();
            let step = heap.handle(1).map(|h1| h1 - start).unwrap_or_else(|| end.saturating_sub(start));
            (step > 0 && end > start).then_some((start, step, end))
        });
        let use_parallel = parallel_heap_pass()
            && parallel_len >= HEAP_PASS_MIN_PARALLEL
            && (heap_geom.is_some() || heap.handle(0).is_none());
        let mut used_parallel = false;
        if use_parallel {
            let mut out = std::mem::take(&mut picks.out);
            out.clear();
            out.resize_with(parallel_len, Default::default);
            let parallel_slots = &slots[..parallel_len];
            let part = larp_tracy::zone!("heap pass: slots made");
            used_parallel = heap_pass_pool().map_chunks(
                parallel_len,
                HEAP_PASS_CHUNK,
                &mut out,
                || crate::descriptor::host::memo_scope(list_id),
                |pos, _memo| {
                    let index = parallel_slots[pos];
                    let handle = heap_geom.and_then(|(start, step, end)| {
                        start.checked_add(u64::from(index).checked_mul(step)?).filter(|&h| h < end)
                    });
                    let (view, watched) = handle.map_or((None, None), |h| {
                        host.mirror_for_heap_pass_watched(index, h)
                    });
                    resolve_heap_slot(host, index, handle, view, watched)
                },
            );
            drop(part);
            let _part = larp_tracy::zone!("heap pass: slots kept");
            if alive && let Some(why_gone) = crate::descriptor::host::device_removed() {
                alive = false;
                GONE.store(true, Ordering::Relaxed);
                tracing::error!(
                    why = why_gone,
                    slots = parallel_len,
                    "host device: removed while buffer views of the heap were made"
                );
                crate::host::log_removal_context();
            }
            if fast && parallel_len >= HEAP_PASS_KEEP_APART {
                let parts = picks.parts().map(std::sync::Mutex::new);
                heap_pass_pool().map_chunks(parts.len(), 1, &mut [(); 3], || (), |part, ()| {
                    parts[part].lock().unwrap_or_else(|e| e.into_inner()).keep(parallel_slots, &out);
                });
            } else {
                for (&index, slot) in parallel_slots.iter().zip(out.iter_mut()) {
                    let now = std::mem::take(slot);
                    if fast {
                        picks.update(index, now);
                    } else {
                        picks.replace_always(index, now);
                    }
                }
            }
            out.clear();
            picks.out = out;
        }
        let serial_start = if use_parallel { parallel_len } else { 0 };
        if serial_start < slots.len() {
            let _memo = crate::descriptor::host::memo_scope(list_id);
            for (offset, &index) in slots[serial_start..].iter().enumerate() {
                let n = serial_start + offset;
                // For a slot of the sweep's share: whether the title wrote it
                // since the pass began, and the counts now. Taken before the
                // look, which may make a copy itself.
                #[cfg(feature = "diagnostics")]
                let swept = (n >= named)
                    .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
                let handle = heap.handle(index);
                let (view, watched) = handle.map_or((None, None), |handle| {
                    host.mirror_for_heap_pass_watched(index, handle)
                });
                let now = match (&view, handle) {
                    (Some(view), Some(handle)) => {
                        // Every `HEAP_DEVICE_CHECK` views while the device
                        // lives (a cheap query, but not free at 80,000 views).
                        if alive
                            && n % HEAP_DEVICE_CHECK == HEAP_DEVICE_CHECK - 1
                            && let Some(why) = crate::descriptor::host::device_removed()
                        {
                            alive = false;
                            GONE.store(true, Ordering::Relaxed);
                            let last: Vec<String> = slots[n + 1 - HEAP_DEVICE_CHECK..=n]
                                .iter()
                                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                                .map(|s| s.chars().take(200).collect())
                                .collect();
                            tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                            crate::host::log_removal_context();
                        }
                        // The copy the slot shows (`buffer_copy`), not the one
                        // the view's range alone would find.
                        watched
                            .or_else(|| crate::descriptor::host::buffer_copy_watched(view).ok().flatten())
                            .map(|(found, watch)| {
                            let copy = found.map(|(shadow, address, len)| {
                                #[cfg(feature = "diagnostics")]
                                if host.shows(index, &shadow.buffer) == Some(false) {
                                    HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                                }
                                (shadow.shared(), address, address + len)
                            });
                            Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                        })
                    }
                    _ => None,
                };
                #[cfg(feature = "diagnostics")]
                if let Some((written, seq_then, ended_then)) = swept
                    && let before = picks.get(index)
                    && let before = before.as_ref()
                    && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                    && !written
                {
                    // Named since the pass began, for the next pass: by a
                    // change of the copies of its memory, or by a release that
                    // ended its view. (A log that lost some counts as naming.)
                    let watches = [before.map(|p| p.watch), now.as_ref().map(|p| p.watch)];
                    let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                        let told = joined(told);
                        watches.iter().flatten().any(|watch| meets(&told, *watch))
                    });
                    let released = crate::descriptor::ended_in(ended, ended_then)
                        .is_none_or(|gone| before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry)));
                    if !changed && !released {
                        HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                        static SAID: AtomicU64 = AtomicU64::new(0);
                        if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                            const WHAT: [&str; 5] = [
                                "its view had ended",
                                "its memory has no copy any more",
                                "its memory has a copy where it had none",
                                "its memory has another copy",
                                "its view reads another range of the same copy",
                            ];
                            let text: String =
                                view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                            tracing::warn!(
                                slot = index,
                                found = WHAT[what],
                                watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                                entry = ?before.and_then(|p| p.entry),
                                view = %text,
                                "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                                 first 32 are said)"
                            );
                        }
                    }
                }
                if fast {
                    picks.update(index, now);
                } else {
                    picks.replace_always(index, now);
                }
            }
        }
        // Per host copy, the span its picked views cover.
        let views = picks.spans.views();
        let looked = slots.len();
        if delta {
            // Only the copies the named slots read now: the rest were made
            // ready by the full pass this list depends on.
            let spans = picks.spans.touched(&slots);
            picks.scratch = slots;
            drop(kept);
            Self::ready_spans(list, &spans);
            let elapsed_us = started.elapsed().as_micros() as u64;
            log_slow_heap_pass(elapsed_us, looked, why, all, used_parallel);
            crate::heapahead::caught_up(looked, spans.len(), started);
            return;
        }
        picks.scratch = slots;
        // The pass itself is gated to once per frame above, so every copy's
        // span is already refreshed at most once a frame (including unwatched
        // memory, which must be refreshed every frame so streamed geometry is
        // never drawn from stale buffers).
        let _part = larp_tracy::zone!("heap pass: copies made ready");
        if heap_held_snap_enabled() {
            // The copies sorted once per change of the span set
            // (`LARP_HEAP_HELD_SNAP`): the same holds, refreshes and notes as
            // below, in the same batch.
            let split = picks.spans.held_split(|shadow| {
                if shadow.only_held() {
                    HoldKind::Held { note: heap_pass_needs_owned_use(shadow) }
                } else {
                    HoldKind::Refreshed
                }
            });
            drop(kept);
            list.defer_refresh_batch(|batch| {
                for (shadow, ..) in &split.held {
                    batch.hold_plain(shadow);
                }
                for (shadow, from, to) in &split.refreshed {
                    let len = to - from;
                    batch.refresh(shadow, *from, len, Ask::sized(Who::HeapViews, len));
                }
            });
            for (shadow, from, to, _) in split.held.iter().filter(|h| h.3) {
                shadow.note_owned_use(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
            }
            let copies = split.held.len() + split.refreshed.len();
            let elapsed_us = started.elapsed().as_micros() as u64;
            HEAP_PASS_VIEWS[0].fetch_add(looked as u64, Ordering::Relaxed);
            HEAP_PASS_VIEWS[1].fetch_add(copies as u64, Ordering::Relaxed);
            HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
            HEAP_BUFFER_MICROS.fetch_add(elapsed_us, Ordering::Relaxed);
            log_slow_heap_pass(elapsed_us, looked, why, all, used_parallel);
            static LOGGED_SPLIT: AtomicU64 = AtomicU64::new(0);
            let seen = LOGGED_SPLIT.load(Ordering::Relaxed);
            if u64::from(views) > seen + seen / 2 {
                LOGGED_SPLIT.store(u64::from(views), Ordering::Relaxed);
                tracing::debug!(
                    slots = looked,
                    views,
                    copies,
                    held = split.held.len(),
                    ms = elapsed_us / 1000,
                    parallel = used_parallel,
                    "buffer views picked by index: those of the heap made ready (LARP_HEAP_HELD_SNAP)"
                );
            }
            return;
        }
        let spans = picks.spans.published();
        drop(kept);
        Self::ready_spans(list, &spans);
        let elapsed_us = started.elapsed().as_micros() as u64;
        HEAP_PASS_VIEWS[0].fetch_add(looked as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(elapsed_us, Ordering::Relaxed);
        log_slow_heap_pass(elapsed_us, looked, why, all, used_parallel);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            let bytes: u64 = spans.iter().map(|s| s.2 - s.1).sum();
            tracing::debug!(
                slots = looked,
                views,
                copies = spans.len(),
                mb = bytes >> 20,
                ms = elapsed_us / 1000,
                parallel = used_parallel,
                "buffer views picked by index: those of the heap made ready"
            );
        }
    }

    /// Makes `spans` ready for `list` (a heap pass's copies): a copy the list
    /// only holds is held in the batch (one list lock), and the reads of
    /// those that need noting are noted after it, outside its lock
    /// (open-lock and fed reads may take the list lock themselves; VODKA
    /// v0.7.7 976bcc1, GPL-3.0-or-later); the rest are brought up to date.
    pub(super) fn ready_spans(list: &HostList, spans: &[(std::sync::Arc<crate::shadow::Shadow>, u64, u64)]) {
        let mut notes: smallvec::SmallVec<[usize; 16]> = smallvec::SmallVec::new();
        list.defer_refresh_batch(|batch| {
            for (i, (shadow, from, to)) in spans.iter().enumerate() {
                if shadow.only_held() {
                    batch.hold_plain(shadow);
                    if heap_pass_needs_owned_use(shadow) {
                        notes.push(i);
                    }
                } else {
                    let len = to - from;
                    batch.refresh(shadow, *from, len, Ask::sized(Who::HeapViews, len));
                }
            }
        });
        for &i in &notes {
            let (shadow, from, to) = &spans[i];
            shadow.note_owned_use(list, *from, to - from, Ask::sized(Who::HeapViews, to - from));
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written.
    #[cfg(feature = "diagnostics")]
    pub(super) fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a, size) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        if *size != 0 {
                            let _ = write!(text, " of {size} bytes");
                        }
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    pub(super) fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    pub(super) fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }
}
