//! `Host`: a title submission from its lists to the card.

use super::*;

impl Host {
    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    pub(super) fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
        unique: bool,
        submitted: Option<SubmissionGuard<'a>>,
        mut prepared: Option<Prepared>,
    ) -> Option<(SubmissionGuard<'a>, Sent, SubmitLists)> {
        use slow_submit::Stage;
        let mut stages = slow_submit::Stages::begin(late, runs.len());
        sendprep::begin();
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // Diagnostics, with the fed heap's check: the lists' host queue,
        // for its lines (`crate::heapfeed::Reads::check`).
        #[cfg(feature = "diagnostics")]
        let _fed = crate::heapfeed::Submitting::to(queue);
        // The profiler's zones of the stages from here to the return.
        let _zones = crate::submitzones::submission();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        thread_local! {
            static SUBMIT_COPIES: std::cell::RefCell<SubmitCopies> = std::cell::RefCell::new(SubmitCopies::default());
        }
        let gathered = prepared.is_some();
        let mut copies = if let Some(prep) = &mut prepared {
            std::mem::take(&mut prep.0)
        } else {
            SUBMIT_COPIES.take()
        };
        // Grow the reusable execution arrays before contending for the
        // submission lock. A split caller already holds the lock for order.
        thread_local! {
            static SUBMIT_ENDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut lists = SUBMIT_LISTS.take();
        debug_assert!(lists.is_empty());
        lists.reserve(2 * runs.len());
        let mut ends = SUBMIT_ENDS.take();
        ends.clear();
        // Only try_park can produce Parked, and only a parked list can
        // enter Closing. With worker-side Close the entire submit-time
        // state scan (including the reverse join) is unnecessary.
        let parked = PENDING_CLOSES.load(Ordering::Relaxed) != 0;
        // `LARP_HOST_OFFLOCK_PREP`: what only the closed lists decide is
        // planned before the submission lock, and a full line of flights is
        // waited out without it ([`late_admission`]).
        let offlock = crate::perf_flags::host_offlock_prep();
        if offlock && !gathered {
            gather_spans_offlock(runs, &mut copies);
        }
        if submitted.is_none() {
            // A backlog of what finished submissions held slows this one
            // before it takes the lock (`LARP_HOST_BOUNDED_REAP`).
            if let Some(reaper) = completion_reaper() {
                reaper.wait_for_room(|| crate::submitzones::to(crate::submitzones::Place::Blocked));
            }
            if late && offlock {
                late_admission();
            }
        }
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = submitted.unwrap_or_else(|| SubmissionGuard::lock(&self.submitted));
        let locked = std::time::Instant::now();
        crate::cardmem::placeline::mover();
        stages.to(crate::submitzones::Place::Plan);
        let was_working = working(true);
        submitting(1, runs.len());
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        prepare_copies(runs, late, &mut copies, offlock, gathered);
        stages.to(crate::submitzones::Place::Blocked);
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if let Some(why) = late_blocked(&copies) {
            sendprep::blocked();
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| blocked_by(&line.written, &line.by_copy, &copies.items, false).is_none());
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(&mut submitted, why);
            }
        }
        stages.to(crate::submitzones::Place::Sweep);
        tick();
        if crate::poolheap::reset_due() {
            // Later submissions do not name superseded slots. Only drain
            // if the original boundary still hasn't landed after eight frames.
            let keys = crate::poolheap::reset_views().or_else(|| {
                if !crate::poolheap::reset_overdue() {
                    return None;
                }
                self.settle(&mut submitted, WHY_SYNC);
                crate::poolheap::reset_views()
            });
            if let Some(keys) = keys {
                let slots = crate::descriptor::unmake_reset_views(&keys);
                tracing::debug!(slots, "alias pool: cleared stale object views after a frame reset");
            }
        }
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if sweepfree::enabled() {
            sweepfree::sweep();
        } else if !behind {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if now_ms() > SWEPT.load(Ordering::Relaxed) + SWEEP_SETTLE_MS {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            #[cfg(feature = "diagnostics")]
            let waiting = std::time::Instant::now();
            self.settle(&mut submitted, WHY_SYNC);
            #[cfg(feature = "diagnostics")]
            {
                READ_SETTLES[6].fetch_add(1, Ordering::Relaxed);
                READ_SETTLES[7].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        stages.to(crate::submitzones::Place::Begin);
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        // A setup list's wait below (for all the compute queue was sent) is
        // on the same fence and before any send: it covers this one.
        let setup = runs.iter().any(|r| r.repeat().syncs);
        if queue == crate::queues::GRAPHICS
            && !(setup && fence_paths() && submitted[crate::queues::COMPUTE] >= after[crate::queues::COMPUTE])
        {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE], crate::queues::WHY_TITLE);
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        if queue == crate::queues::COMPUTE {
            LAST_COMPUTE_FRAME.store(crate::frame::current(), Ordering::Relaxed);
            // The launcher's sign that work reached the async compute queue.
            static SEEN: std::sync::Once = std::sync::Once::new();
            if crate::queues::async_compute() {
                SEEN.call_once(|| tracing::info!("Tequila runtime async_work=observed"));
            }
        }
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE], crate::queues::WHY_SETUP);
        }
        // Coalesce pre-submission `GRAPHICS` helper lists into the submission's
        // `ExecuteCommandLists` batch when submitting title work asynchronously
        // on `GRAPHICS` (never mix helper sends into `execute_own` present copies).
        // Present copies' own submissions and compute queue submissions
        // cannot take them into their lists: with `LARP_SUBMIT_PRELUDE_MERGE`
        // theirs are gathered too and sent in one call ahead of the lists
        // (`submit_batch`).
        let coalesce = coalesce_sends();
        let batching = wddm_batching(
            submit_batch::batching(
                late,
                own,
                queue == crate::queues::GRAPHICS,
                coalesce,
                submit_batch::merge_enabled(),
            ),
            late,
            coalesce,
            crate::perf_flags::wddm_batch(),
        );
        let mut prelude_sends = batching.gathers().then(|| PreludeSends {
            number: this_submission,
            // (The compute queue's own would put it behind the graphics
            // queue's work so far; the copy queue does not.)
            leads: queue == crate::queues::GRAPHICS && self.uploads_lead(),
            ..Default::default()
        });
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        self.object_send(this_submission, prelude_sends.as_mut());
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        note_hitch_us(HITCH_PRE_PREP, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        let (lock, before) = ((locked - called).as_micros() as u64, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        thread_local! {
            static SUBMIT_BATCH: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
            static SUBMIT_PRELUDE: std::cell::RefCell<Vec<PreludeWork<CardFill>>> = const { std::cell::RefCell::new(Vec::new()) };
            static SUBMIT_RANGES: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // Where each run's lists start in `lists`.
        #[cfg(feature = "diagnostics")]
        let mut firsts = (!late && timing()).then(|| Vec::with_capacity(runs.len()));
        let mut batch = SUBMIT_BATCH.take();
        let mut prelude = SUBMIT_PRELUDE.take();
        prelude.clear();
        let mut title_tail: Option<&HostList> = None;
        // `LARP_COPYBACK_INLINE`: a sent title list that cannot take the
        // maintenance behind it (it ends at a value write) but is still open,
        // kept open with its place in `lists` for the copies back
        // (`crate::copyback::may_take_inline`); closed as soon as anything
        // goes behind it.
        let copyback_inline = parked && !own && crate::copyback::inline();
        let mut inline_tail: Option<(&HostList, usize)> = None;
        // Lists whose card budget this submission's run leaves as their
        // close left it ([`HostList::card_budget_submitted`]). Inline: a
        // submission's runs rarely hold more, and this is on every one.
        let mut budget_primes: smallvec::SmallVec<[&HostList; 16]> = smallvec::SmallVec::new();
        let mut signalled_work: Vec<AfterSignal> = Vec::new();
        let fold_barriers = !own && !dred_on();
        #[cfg(feature = "diagnostics")]
        let fold_barriers =
            fold_barriers && firsts.is_none() && crate::capture::folder().is_none() && !crate::passrec::on();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        let mut copy_batch = CopyBatch::new();
        if !own {
            // Overlap the first drain with title preparation. Own submissions
            // have no title work to overlap and use only the final drain.
            // Uploads in the submission's own call cannot start before it,
            // and one drain makes one list: they wait for the final one.
            if crate::heapfeed::queued() && prelude_sends.as_ref().is_none_or(|sends| !sends.leads) {
                stages.to(crate::submitzones::Place::SmallSend);
                stages.clock_to(Stage::HeapSend);
                self.heap_send(&mut submitted, this_submission, prelude_sends.as_mut(), &mut copy_batch);
            }
            stages.clock_to(Stage::PiecesSend);
            self.pieces_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
            stages.clock_to(Stage::SmallSend);
            if crate::shadow::owned_sends_waiting() {
                self.small_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
            }
            // Only large DMA is worth starting during CPU preparation.
            stages.clock_to(Stage::CopyFlush);
            if copy_batch.flush_early() {
                copy_batch.publish(self, this_submission);
            }
        }
        stages.to(crate::submitzones::Place::AskOnce);
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        let mut fill_waits = FillWaits::default();
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a, b| {
                let span = copies.span(shadow);
                span.ask = (span.ask.0.min(a), span.ask.1.max(b));
            };
            // The sources of steps done on the card ([`copy_late`],
            // [`refresh_late`]): whether the title wrote them under the
            // flights' writes is told by this asking.
            PLANNED.with(|p| {
                for planned in p.borrow().values() {
                    match planned {
                        Planned::Copy(source, _, src, len, _) => add(source, *src, *src + *len),
                        Planned::Refresh(pieces) => {
                            for (shadow, a, b) in pieces {
                                add(shadow, *a, *b);
                            }
                        }
                        Planned::Fill(shadow, _, _, _, _, from, to) => add(shadow, *from, *to),
                        Planned::Wait(..) => {}
                    }
                }
            });
            let mut ranges = SUBMIT_RANGES.take();
            ranges.clear();
            ranges.extend(copies.spans.iter().filter_map(|span| {
                (span.ask.0 <= span.ask.1 && !span.shadow.unwatched()).then_some(span.ask)
            }));
            crate::watch::ask_once(&ranges);
            // Steps planned for the card whose source the title wrote under
            // the flights' writes: off the plan, and if that blocks the
            // submission now, the wait it would have had before its steps
            // (only for the flights that write what it reads), and the
            // asking again (the landing wrote title memory).
            let recheck = late && recheck_plan(&mut fill_waits);
            if recheck {
                copies.snapshot(&line());
            }
            if recheck && late_blocked(&copies) == Some(WHY_READ) {
                copy_batch.publish(self, this_submission);
                if let Some(prelude) = &mut prelude_sends {
                    self.flush_prelude_sends(&mut submitted, prelude);
                }
                sendprep::blocked();
                let settling = std::time::Instant::now();
                {
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                    relay_wait(WHY_READ, |line| blocked_by(&line.written, &line.by_copy, &copies.items, false).is_none());
                }
                let waited = settling.elapsed();
                CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                settled += waited;
                crate::watch::ask_once(&ranges);
            }
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if behind && stale_under_flights(&copies.spans) {
                copy_batch.publish(self, this_submission);
                if let Some(prelude) = &mut prelude_sends {
                    self.flush_prelude_sends(&mut submitted, prelude);
                }
                sendprep::blocked();
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                settled += settling.elapsed();
                crate::watch::ask_once(&ranges);
            }
            SUBMIT_RANGES.set(ranges);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        // Card copies suppress a title-write flush and add declarations.
        // Card fills inject an extra refresh. Neither can be predicted
        // before the live flight snapshot and write-watch recheck. A
        // planned Refresh still adds exactly the original refresh, after
        // closing its ranges in run_deferred.
        let mut ready = prepared.as_mut().filter(|_| {
            PLANNED.with_borrow(|p| !p.values().any(|v| matches!(v, Planned::Copy(..) | Planned::Fill(..))))
        }).map(|prep| &mut *prep.1);
        let mut noted = PreludeNotes::default();
        let learn = late && unique && fold_barriers && defer_close().is_none()
            && crate::perf_flags::wddm_batch() && crate::submitahead::on();
        let mut candidate = None;
        // A parked native list is the only one that can queue a Close.
        // Join just those recordings on the reverse pass.
        let mut joins = smallvec::SmallVec::<[&HostList; AUTO_PENDING_CLOSES]>::new();
        for (i, list) in runs.iter().enumerate() {
            stages.to(crate::submitzones::Place::Steps);
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if let Some(waits) = fill_waits.get(&i) {
                let met = |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                if met(&line()) {
                    copy_batch.publish(self, this_submission);
                    if let Some(prelude) = &mut prelude_sends {
                        self.flush_prelude_sends(&mut submitted, prelude);
                    }
                    sendprep::blocked();
                    let waiting = std::time::Instant::now();
                    {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                        relay_wait(WHY_READ, |line| !met(line));
                    }
                    let waited = waiting.elapsed();
                    FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                    FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                    settled += waited;
                }
            }
            // A repeated slot can name a list whose close was queued
            // earlier in this loop (`LARP_ASYNC_CLOSE`): joined first.
            if parked && !unique && matches!(*list.close_state(), closing::State::Closing(_)) {
                list.finish_pending_close();
            }
            let ends_at_write = list.run_deferred(&mut batch, ready.as_deref_mut(), i, &mut submitted.shadows);
            sendprep::prepared();
            stages.to(crate::submitzones::Place::Preludes);
            #[cfg(feature = "diagnostics")]
            if let Some(firsts) = &mut firsts {
                firsts.push(lists.len());
            }
            let repeat = list.repeat();
            let repeat_sync = repeat.again && repeat.syncs;
            queue_prelude(&mut prelude, repeat_sync, list.prelude_fills(&mut noted));
            let released = ready.as_ref().map_or_else(|| list.released(), |steps| steps.runs[i].released);
            let write_mark = late && ends_at_write;
            if learn {
                let work = if released { GPU_EMPTY } else { list.gpu_work.load(Ordering::Relaxed) };
                if let Some(previous) = append_candidate(&mut candidate, *list, work, !prelude.is_empty(), write_mark) {
                    let hint = append_hint(previous.compute, previous.indirect_epoch(), previous.deferred().copies.len());
                    hint.store(crate::frame::current(), Ordering::Relaxed);
                }
            }
            let folded = list.fold_barriers(fold_barriers && !released, unique, || {
                can_fold_here(title_tail.is_some(), !prelude.is_empty(), write_mark, || {
                    next_in_group(runs[i + 1..].iter().enumerate().map(|(offset, next)| {
                        let released = ready.as_ref().map_or_else(|| next.released(), |steps| steps.runs[i + 1 + offset].released);
                        let work = if released { GPU_EMPTY } else { next.gpu_work.load(Ordering::Relaxed) };
                        let boundary = work == GPU_EMPTY && late && next.ends_at_write();
                        (work, next.repeat(), next.has_dirty(DIRTY_CARD_FILLS), boundary)
                    }))
                })
            });
            let send_title_list = !released && folded.is_none() && (own || list.has_gpu_work());
            if let Some(batches) = folded {
                list.layouts_submitted();
                queue_barriers(&mut prelude, batches);
            }
            #[cfg(feature = "diagnostics")]
            let separate = firsts.is_some();
            #[cfg(not(feature = "diagnostics"))]
            let separate = false;
            let standalone = if send_title_list || write_mark || separate {
                let tail = title_tail.take();
                let standalone = self.flush_prelude(queue, this_submission, &mut prelude, tail, &mut lists);
                if let Some(title) = tail {
                    stages.clock_to(Stage::Close);
                    title.close_parked_async();
                    stages.clock_to(Stage::Preludes);
                }
                standalone
            } else {
                false
            };
            if i == 0 || standalone {
                crate::cardzones::layers_before(i, queue);
            }
            // A released, empty, or folded native list is skipped here.
            // Its deferred work and the value-write group still count.
            if !send_title_list {
                crate::allocators::skipped();
            } else {
                #[cfg(feature = "diagnostics")]
                if list.untouched() {
                    crate::allocators::sent_untouched();
                }
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                list.layouts_submitted();
                lists.push(Some((*list.list).clone()));
                list.take_after_signal(&mut signalled_work);
                // Its close leaves the card budget zeroed for the next
                // recording or not (`crate::bubbles`); a zeroing close that
                // ran on the other queue goes ahead of this run of it.
                if (crate::bubbles::budget_zero_at_close() || list.card_budget_primed.load(Ordering::Relaxed))
                    && list.card_budget_used()
                {
                    let prior = *list.card_budget_submission.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((prior_queue, fence)) = prior
                        && prior_queue != queue
                    {
                        self.order(queue, fence, crate::queues::WHY_SHARED);
                    }
                    budget_primes.push(*list);
                }
            }
            if parked && (!unique || ready.as_ref().map_or_else(|| list.pending_close(), |steps| steps.runs[i].parked)) {
                if unique {
                    joins.push(*list);
                }
                let pending = send_title_list && (unique || list.pending_close());
                if pending && can_append_prelude(unique && fold_barriers, write_mark, separate) {
                    title_tail = Some(*list);
                } else if crate::copyback::may_take_inline(copyback_inline, send_title_list, unique && fold_barriers, separate, pending) {
                    if let Some((before, _)) = inline_tail.replace((*list, lists.len())) {
                        before.close_parked_async();
                    }
                } else {
                    stages.clock_to(Stage::Close);
                    list.close_parked_async();
                }
            }
            // A list that ends at a bottom-of-pipe value write a queue may
            // wait for ends a group: the fence is signalled behind it, and
            // the write counts from there, not from the end of the flight.
            if write_mark {
                ends.push(lists.len());
            }
            // Something went behind the list kept for the copies back: it is
            // no longer the submission's end.
            if let Some((kept, at)) = inline_tail
                && at != lists.len()
            {
                kept.close_parked_async();
                inline_tail = None;
            }
        }
        stages.clock_to(Stage::Preludes);
        // `LARP_COPYBACK_INLINE`: maintenance of later runs that sent no
        // list goes at the tail of the list kept open for the copies back,
        // as a title tail takes it (`can_append_prelude`), instead of in a
        // trailing list of its own that would keep the copies back out of
        // the kept list (`crate::copyback::absorbs_trailing`). One list and
        // one gap between lists fewer at the submission's end.
        if let Some((kept, at)) = inline_tail
            && crate::copyback::absorbs_trailing(title_tail.is_some(), !prelude.is_empty(), at, lists.len())
        {
            self.flush_prelude(queue, this_submission, &mut prelude, Some(kept), &mut lists);
            crate::copyback::absorbed();
        }
        let mut tail = if share_trailing_prelude(title_tail.is_some(), !prelude.is_empty(), late && fold_barriers) {
            // This maintenance follows the last fence mark. Copy-backs and
            // compares can use its open recording in the same fence group.
            Some(self.open_prelude(queue, &mut prelude))
        } else {
            self.flush_prelude(queue, this_submission, &mut prelude, title_tail, &mut lists);
            title_tail.map(SubmissionTail::Title)
        };
        // `LARP_COPYBACK_INLINE`: the list kept open is still the last thing
        // in the submission, so the copies back and the compare go at its
        // tail, ahead of its (now the submission's last) fence mark, instead
        // of in a list and a group of their own behind it.
        if let Some((kept, at)) = inline_tail.take() {
            if crate::copyback::inline_still_last(at, lists.len(), !prelude.is_empty(), tail.is_some()) {
                crate::copyback::inlined();
                tail = Some(SubmissionTail::Title(kept));
            } else {
                kept.close_parked_async();
            }
        }
        crate::cardzones::layers_before(runs.len(), queue);
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        let mut staged = None;
        if !own {
            stages.clock_to(Stage::Copyback);
            noted.unreached = crate::barriers::copyback_scope(queue == crate::queues::COMPUTE, || {
                staged = crate::copyback::behind(self, runs, this_submission, &mut noted.moves, &mut tail, late.then_some(queue));
            });
        }
        stages.to(crate::submitzones::Place::Flush);
        if let Some(steps) = &mut ready {
            debug_assert!(steps.refreshes.writes.is_empty());
            batch.refreshes = steps.refreshes.next_flush();
            debug_assert!(steps.refreshes.flushes.is_empty());
        }
        batch.flush();
        let card_copies = std::mem::take(&mut batch.card_copies);
        SUBMIT_BATCH.set(batch);
        stages.to(crate::submitzones::Place::Snapshots);
        crate::watch::ask_once_end();
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        // All list steps have run. Only card-backed declared writes
        // reserve compare flags. Uploads and reads can proceed even if
        // earlier flights have filled the result area.
        let (back, compares) = match prepared.as_mut() {
            Some(prep) if !runs.iter().any(|list| list.has_dirty(DIRTY_CARD_DECLARED)) => {
                (std::mem::take(&mut prep.1.declared), Some(std::mem::take(&mut prep.1.compares)))
            }
            _ => (declared_writes(runs, &copies.writes), None),
        };
        if flown && needs_compare_space(&back, || self.card_results_low(), |(s, _)| s.carded()) {
            copy_batch.publish(self, this_submission);
            if let Some(prelude) = &mut prelude_sends {
                self.flush_prelude_sends(&mut submitted, prelude);
            }
            sendprep::blocked();
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        // Flush alias-pool tile mappings first in case any texture target is
        // a newly created tiled alias-pool member.
        // Preserve the vendor's mapping-after-copy policy for tiled
        // destinations. Other uploads can wait behind new mappings.
        if copy_batch.needs_tiles_wait && self.tiles_after_copies() {
            copy_batch.publish(self, this_submission);
        }
        crate::poolheap::send(self);
        stages.to(crate::submitzones::Place::TextureSend);
        self.texture_send(this_submission, prelude_sends.as_mut());
        stages.clock_to(Stage::Objects);
        // Buffer objects (`crate::bufobj`, diagnostics): the lists that used
        // one while a write lock on it was open, against the lock now; and
        // the check's sweep, once a frame.
        // An object a list used under an open write lock: the title wrote
        // the bytes the list reads before it recorded the use, and the
        // close that would send them up has not come or comes later. Its
        // bytes as they are now go up ahead of this submission, as the
        // console's GPU reads them when the list runs.
        // Each object goes up once a submission however many of its lists used it: every
        // upload lands ahead of all of them and reads the same title memory. Nor again
        // if an earlier submission's read covers this one.
        thread_local! {
            static SENT_OBJECTS: std::cell::RefCell<FastSet<usize>> =
                std::cell::RefCell::new(FastSet::default());
        }
        let call = crate::submitahead::sending();
        SENT_OBJECTS.with(|cell| {
            let mut sent_objects = cell.borrow_mut();
            sent_objects.reuse();
            for (i, l) in runs.iter().enumerate() {
                // Diagnostics: the list's uses of textures against the title's
                // barriers, in the order of submission.
                #[cfg(feature = "diagnostics")]
                crate::barriers::submitted(l);
                if prepared.as_ref().is_some_and(|p| !p.1.runs[i].open_uses) {
                    continue;
                }
                let used = l.take_open_uses();
                for object in used.iter().filter(|o| o.in_class()) {
                    if !sent_objects.insert(std::sync::Arc::as_ptr(object) as usize) {
                        continue;
                    }
                    crate::bufobj::send_at_submission(object, call);
                }
                #[cfg(feature = "diagnostics")]
                if !used.is_empty() {
                    crate::bufobj::submitting(used);
                }
            }
        });
        #[cfg(feature = "diagnostics")]
        crate::bufobj::check::sweep();
        #[cfg(feature = "diagnostics")]
        crate::shadow::object_check_sweep();
        // No list steps change past here. Scan their resource use before
        // the final drains, while direct writes can still land in place.
        // Only the compare ranges and the exact preceding signal depend
        // on card_before. No flight can be added under the submission lock.
        if let Some(mut prep) = prepared.take() {
            prep.0 = copies;
        } else {
            copies.reset();
            SUBMIT_COPIES.set(copies);
        }
        let above = late.then(|| self.flight_floor(crate::queues::other(queue), floor)).flatten();
        let mut eager = (late && (own || above.is_some())).then(|| Box::new(Touch::of(runs, None, &noted, 0)));
        // Take the pieces and their mappings alongside the other late uploads.
        stages.to(crate::submitzones::Place::PiecesSend);
        crate::ownedslab::flush_zeros();
        self.pieces_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
        // Taken buffers' and buffer objects' bytes
        // (`crate::shadow::owned_sends`): up ahead of everything.
        stages.to(crate::submitzones::Place::SmallSend);
        if crate::shadow::owned_sends_waiting() {
            self.small_send(this_submission, prelude_sends.as_mut(), &mut copy_batch);
        }
        // Drain the fed-heap writes announced during preparation. The
        // submission's lists run behind both the scatter and copy queues.
        if crate::heapfeed::queued() {
            stages.clock_to(Stage::HeapSend);
            self.heap_send(&mut submitted, this_submission, prelude_sends.as_mut(), &mut copy_batch);
        }
        stages.clock_to(Stage::CopyFlush);
        // Publish the final DMA before closing the graphics upload list
        // and entering the direct-write cut. Its fence can advance during
        // both operations, and covers all unsignalled drains.
        copy_batch.publish(self, this_submission);
        if let Some(batch) = &mut prelude_sends {
            batch.seal();
        }
        // `LARP_HEAP_DIRECT` / `LARP_OBJECT_DIRECT`: past the last take of
        // queued heap copies and object uploads, cut this submission so writes
        // in place decided before it land before the GPU sees it.
        stages.clock_to(Stage::Cut);
        crate::heapfeed::cut(this_submission);
        // P0: keep the cut closed through every native group. send_lists
        // fires the guard immediately after the last execute.
        let mut cut_executed = CutExecuted::executed(this_submission);
        stages.clock_to(Stage::Tiles);
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue ahead of them.
        crate::sparse::send(self);
        // Tile mappings of the alias pool's reserved copies (`crate::poolheap`),
        // likewise ahead of the lists (larpcity/larp#5693).
        crate::poolheap::send(self);
        stages.to(crate::submitzones::Place::CardBefore);
        let compares = compares.unwrap_or_else(|| compare_ranges(&back));
        let mut card = self.card_before(&mut submitted, queue, compares, card_copies, flown, tail.as_ref(), prelude_sends.as_mut());
        // A final compare or texture copyback also benefits from an open
        // recording. Keep the hint warm when the work was already inlined.
        // append_candidate clears the candidate at every value write.
        if let Some(last) = candidate
            && (!noted.moves.is_empty() || matches!(tail, Some(SubmissionTail::CopyBack(..)))
                || card.as_ref().is_some_and(|plan| plan.ranges.iter().any(|r| r.compared)))
        {
            append_hint(last.compute, last.indirect_epoch(), last.deferred().copies.len())
                .store(crate::frame::current(), Ordering::Relaxed);
        }
        if let Some(tail) = tail {
            stages.clock_to(Stage::Close);
            tail.close(this_submission, &mut lists);
        }
        stages.clock_to(Stage::Dependencies);
        if let Some(check) = card.as_mut().and_then(|c| c.check.take()) {
            lists.push(Some(check));
        }
        // Helpers this submission's lists cannot take: one call, ahead of
        // them and of the signal the compute queue goes behind.
        if batching == submit_batch::Batching::Flush
            && let Some(prelude) = &mut prelude_sends
            && !prelude.is_empty()
        {
            submit_batch::merged(prelude.lists.len());
            self.flush_prelude_sends(&mut submitted, prelude);
        }
        // Keep the batch's copy wait ahead of the uploads when signalling them separately.
        if let Some(prelude) = &mut prelude_sends
            && split_sends(
                early_sends_signal(),
                prelude.lists.len(),
                lists.len(),
                &ends,
            )
        {
            self.behind_copies(queue);
            self.flush_prelude_sends(&mut submitted, prelude);
        }
        // The first graphics group signals after any remaining prepended helper lists.
        let defer_sends_signal = if prelude_sends.as_ref().is_some_and(|prelude| !prelude.is_empty()) {
            self.sends_made.swap(false, Ordering::Relaxed)
        } else {
            self.sends_signal(&mut submitted, late);
            false
        };
        // Every close queued above is joined before a list goes to a queue;
        // from the back while the close worker drains the front.
        if parked {
            let pending = if unique { joins.as_slice() } else { runs };
            for list in pending.iter().rev() {
                list.finish_pending_close();
            }
        }
        let prepared = std::time::Instant::now();
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let touch = if late {
            let from = submitted[queue];
            if let Some(t) = &mut eager {
                t.from = from;
                t.add_card(card.as_ref());
            }
            if let Some(above) = above {
                let t = eager.take().expect("cross-queue flight scan");
                if queue == crate::queues::GRAPHICS {
                    self.graphics_lists(&t, floor, above);
                } else {
                    self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup, above);
                }
                Some(FlightTouch::Ready(t))
            } else {
                if queue == crate::queues::COMPUTE {
                    self.compute_lists_no_flights(after[crate::queues::GRAPHICS], setup);
                }
                // The presenter retains its own lists, so their Touch
                // cannot be reconstructed lazily from the flight.
                Some(if let Some(t) = eager {
                    FlightTouch::Ready(t)
                } else {
                    FlightTouch::Pending { noted, from, built: std::sync::OnceLock::new() }
                })
            }
        } else {
            None
        };
        if late {
            stages.to(crate::submitzones::Place::Execute);
            let mut split_prelude = false;
            let signalled = crate::submitzones::host(|| {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.behind_fetch();
                    order
                });
                // Prepend coalesced `GRAPHICS` helper lists into this batch and
                // shift group end indices accordingly.
                // (A flushed batch was sent above and takes no more lists.)
                debug_assert!(
                    batching != submit_batch::Batching::Flush || prelude_sends.as_ref().is_none_or(PreludeSends::is_empty)
                );
                if batching == submit_batch::Batching::Prepend
                    && let Some(ref mut prelude) = prelude_sends
                {
                    split_prelude = prepend_batch(
                        &mut prelude.lists, &mut lists, &mut ends,
                        defer_sends_signal && split_async_prelude(),
                    );
                }
                // A group that would end with the submission's last list
                // is the submission itself.
                ends.retain(|&end| end < lists.len());
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them copies,
                // AND `pieces_send`/`small_send`/`heap_send` (which run even on
                // `execute_own` submissions) tie copy-queue command allocators
                // (`keep_copy`), retired upload/dst buffers (`retire`), and
                // staging arenas to `this_submission`'s completion on `queue`.
                // Skipping this wait on `own` lets a 0.05 ms Present finish and
                // reset/free copy-queue allocators & buffers mid-DMA (0x887A0006).
                self.behind_copies(queue);
                self.send_groups(&mut submitted, queue, &lists, &ends, &mut cut_executed)
            });
            prelude.clear();
            SUBMIT_PRELUDE.set(prelude);
            ends.clear();
            SUBMIT_ENDS.set(ends);
            stages.to(crate::submitzones::Place::After);
            let (marks, fence) = match signalled {
                Ok(sent) => sent,
                Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
            };
            self.card_sent_at(queue, fence);
            let copied = staged.map_or(0, |batch| self.send_staged(batch, queue, fence, this_submission));
            for list in budget_primes.drain(..) {
                list.card_budget_submitted(queue, fence);
            }
            for work in signalled_work.drain(..) {
                work(QueueFence { queue, value: fence });
            }
            let (mark, marks) = submission_marks(&marks, fence, split_prelude);
            if let Some(ref mut prelude) = prelude_sends {
                prelude.finish(mark);
            }
            if defer_sends_signal {
                self.sends_at.store(mark, Ordering::Release);
            }
            let mut closed: Vec<Closed> = Vec::new();
            let mut closing = ClosedJoin::default();
            let mut backs = Vec::new();
            let mut writes = Vec::new();
            let mut group = 0;
            for list in runs {
                if list.has_dirty(DIRTY_CARD_CLOSED) {
                    for (copy, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                        closing.add(&mut closed, copy, (*address, *address + *len), from);
                    }
                }
                let deferred = list.deferred();
                backs.extend(deferred.backs.iter().map(|&(_, at, rows)| (at, at.saturating_add(rows.span()))));
                // Each write counts from the signal behind its list's group.
                let mark = marks.get(group).copied().unwrap_or(fence);
                writes.extend(deferred.writes.iter().map(|&(at, what, bytes)| (at, what, bytes, mark)));
                group += usize::from(deferred.ends_at_write);
            }
            let prep_us = (prepared - started).saturating_sub(settled).as_micros() as u64;
            SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
            note_hitch_us(HITCH_PREP, prep_us);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock, before);
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                copied,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
                layers: crate::cardzones::layers_sent(runs.len(), queue),
                sent_at: crate::cardzones::sent_at(),
            };
            sendprep::sent(&sent, runs.len());
            working(was_working);
            return Some((submitted, sent, lists));
        }
        // Diagnostics: each list on its own, timed (`LARP_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if let Some(firsts) = &firsts {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        stages.to(crate::submitzones::Place::Sync);
        submitting(2, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Card);
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for (i, group) in groups.iter().enumerate() {
            let _zone = larp_tracy::zone!("synchronous submission: run and wait");
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                stages.clock_to(Stage::Exec);
                let last_cut = (i + 1 == groups.len()).then_some(&mut cut_executed);
                let waited = self.send_lists(&mut submitted, crate::queues::GRAPHICS, group, last_cut).and_then(|value| {
                    self.card_sent_at(crate::queues::GRAPHICS, value);
                    arm_if_pending(&self.fences[crate::queues::GRAPHICS], value, self.event)
                });
                stages.clock_to(Stage::Sync);
                match waited {
                    Ok(false) => {}
                    Ok(true) => {
                        working(false);
                        let _waiting = crate::submitzones::within(crate::submitzones::Kind::Landings);
                        let _noted = crate::stall::doing(crate::stall::Doing::CardWait, this_submission);
                        let on_slow = || {
                            #[cfg(feature = "diagnostics")]
                            {
                                let held = if timing() { &runs[i..=i] } else { &runs[..] };
                                tracing::warn!(lists = held.len(), submission = this_submission, "host submission: not finished after 5 s; its lists follow");
                                for (n, run) in held.iter().enumerate() {
                                    let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                                    let notes = run.notes.lock().unwrap_or_else(|e| e.into_inner());
                                    tracing::warn!("  unfinished list {n}: {} commands, pipelines {pipelines:?}", notes.len());
                                    // (all of them: the one the card stopped in may be the
                                    // list's first)
                                    for note in notes.iter().take(400) {
                                        tracing::warn!("  unfinished list {n} command: {}", note.0.chars().take(6000).collect::<String>());
                                    }
                                }
                            }
                        };
                        if cardwait::mode() != cardwait::Mode::Off {
                            cardwait::wait(self.event, "a synchronous submission", on_slow);
                        } else {
                            #[cfg(feature = "diagnostics")]
                            if WaitForSingleObject(self.event, 5000) == windows::Win32::Foundation::WAIT_TIMEOUT {
                                on_slow();
                                wait_long(self.event, "a host submission");
                                tracing::warn!(ms = started.elapsed().as_millis(), submission = this_submission, "host submission: finished after all");
                            }
                            #[cfg(not(feature = "diagnostics"))]
                            WaitForSingleObject(self.event, INFINITE);
                        }
                        stood(started);
                        working(true);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!("a synchronous submission could not be sent and waited for ({e})")),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let mut timed = 0.0;
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    timed += ms;
                    crate::copystat::command_took(&op, ms);
                }
                // What the wait took past the timed commands.
                use crate::copystat::C;
                let outside = (started.elapsed().as_secs_f64() * 1e3 - timed).max(0.0);
                crate::copystat::add(C::TimedGroups, 1);
                crate::copystat::add(if i == 0 { C::TimedOutsideFirstUs } else { C::TimedOutsideUs }, (outside * 1e3) as u64);
                let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                crate::copystat::add(C::UntimedCommands, notes.saturating_sub(STAMPS as usize - 1) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::debug!(ms = started.elapsed().as_millis(), commands, "host lists: a slow one (timing run)");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::debug!("  slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        for list in budget_primes.drain(..) {
            list.card_budget_submitted(crate::queues::GRAPHICS, submitted[crate::queues::GRAPHICS]);
        }
        for work in signalled_work.drain(..) {
            work(QueueFence { queue: crate::queues::GRAPHICS, value: submitted[crate::queues::GRAPHICS] });
        }
        crate::cardzones::layers_unread();
        FINISHED.store(this_submission, Ordering::Release);
        let gpu = prepared.elapsed();
        let prep_us = (prepared - started).as_micros() as u64;
        let gpu_us = gpu.as_micros() as u64;
        SUBMISSION_US[0].fetch_add(prep_us, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu_us, Ordering::Relaxed);
        note_hitch_us(HITCH_PREP, prep_us);
        note_hitch_us(HITCH_GPU_WAIT, gpu_us);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|s| s.to_string()).collect::<Vec<_>>())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "host submission: slow, over 250 ms");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            // Flights sent ahead were settled before this submission was
            // sent: the card stood in one of these lists.
            for (n, run) in runs.iter().enumerate() {
                let pipelines = run.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone();
                tracing::error!("the submission at the removal, list {n} of {}: pipelines {pipelines:?}", runs.len());
            }
            fail_runs(format_args!("host GPU device removed after a submission of {} lists", runs.len()), runs);
        }
        stages.clock_to(Stage::After);
        submitting(3, runs.len());
        crate::vmcalls::set(crate::vmcalls::Phase::Back);
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        prelude.clear();
        SUBMIT_PRELUDE.set(prelude);
        ends.clear();
        SUBMIT_ENDS.set(ends);
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if crate::host::late() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        recycle_submit_lists(lists);
        bury(this_submission);
        working(was_working);
        None
    }

    /// With `LARP_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind). Without it, a
    /// line saying it was off and how to turn it on: the runtime's
    /// "unsupported" (0x887A0004) for the breadcrumbs then means only that
    /// none were recorded.
    pub(super) fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return if dred_hw_on() { "; no device-removed data from this D3D12".to_owned() } else { DRED_OFF.to_owned() };
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            match dred.GetPageFaultAllocationOutput1() {
                Ok(fault) if fault.PageFaultVA != 0 => {
                    // Matched against the addresses the GPU used: some
                    // runtimes give the fault back cut to 48 bits.
                    let raw = fault.PageFaultVA;
                    let va = sign_extended_fault(raw).unwrap_or(raw);
                    fault_va = Some(va);
                    text.push_str(&format!("; page fault at GPU address {raw:#x}"));
                    if va != raw {
                        text.push_str(&format!(" (read as {va:#x}: given without its sign-extended top 16 bits)"));
                    }
                    for (what, head) in [
                        ("allocations it lies in", fault.pHeadExistingAllocationNode),
                        ("recently freed allocations it lay in", fault.pHeadRecentFreedAllocationNode),
                    ] {
                        let mut names = Vec::new();
                        let mut node = head;
                        while let Some(n) = node.as_ref()
                            && names.len() < 8
                        {
                            let name = if n.ObjectNameW.is_null() {
                                "unnamed".to_owned()
                            } else {
                                n.ObjectNameW.to_string().unwrap_or_default()
                            };
                            names.push(format!("{name} ({})", allocation_kind(n.AllocationType)));
                            node = n.pNext;
                        }
                        if names.is_empty() {
                            text.push_str(&format!("; {what}: none"));
                        } else {
                            text.push_str(&format!("; {what}: {}", names.join(", ")));
                        }
                    }
                    text.push_str(&crate::shadow::near(va));
                    text.push_str(&crate::descriptor::host::near_heaps(va));
                }
                Ok(_) if dred_hw_on() => text.push_str("; no page fault recorded"),
                Err(e) if dred_hw_on() => text.push_str(&format!("; no page-fault data ({e})")),
                _ => {}
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(_) if !dred_hw_on() => {
                    text.push_str(DRED_OFF);
                    return text;
                }
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (commands done of those recorded), in
            // the runtime's order, by its place in `runs`.
            let mut progress = Vec::new();
            let mut stopped = 0;
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                let list = index.map_or_else(|| "another list".to_owned(), |i| format!("list {i}"));
                progress.push(format!("{list} {done}/{}", p.BreadcrumbCount));
                stopped += usize::from(done < p.BreadcrumbCount);
                node = p.pNext;
            }
            if progress.is_empty() {
                text.push_str(
                    "; DRED returned no command lists. The failing operation is unknown.",
                );
            } else {
                text.push_str(&format!("; breadcrumbs (commands done/recorded): {}", progress.join(", ")));
                if stopped == 0 {
                    text.push_str(
                        "; every reported command list had finished. The failing operation is unknown.",
                    );
                }
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} ({})",
                        p.BreadcrumbCount,
                        op_text(history[done as usize])
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    // The k-th marker command is the k-th note.
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12 debug layer: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// Runs `f` with this thread's lazily created [`TargetViews`], clearing the
    /// descriptor caches if [`TARGET_VIEW_EPOCH`] has advanced since last use.
    #[inline]
    pub(super) fn with_target_views<R>(&self, f: impl FnOnce(&mut TargetViews) -> R) -> R {
        TARGET_VIEWS.with(|cell| {
            let mut slot = cell.borrow_mut();
            let views = slot.get_or_insert_with(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                let rtvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, RTV_CACHE_SLOTS as u32 + TARGET_SLOTS);
                let dsvs = heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, DSV_CACHE_SLOTS as u32 + 1);
                // SAFETY: plain queries of live heaps; start handles never change.
                let (rtv_start, dsv_start) = unsafe {
                    (
                        rtvs.GetCPUDescriptorHandleForHeapStart().ptr,
                        dsvs.GetCPUDescriptorHandleForHeapStart().ptr,
                    )
                };
                TargetViews {
                    _rtvs: rtvs,
                    _dsvs: dsvs,
                    rtv_start,
                    dsv_start,
                    epoch: TARGET_VIEW_EPOCH.load(Ordering::Acquire),
                    rtv_cache: ViewSlotCache::new(),
                    dsv_cache: ViewSlotCache::new(),
                }
            });
            let current = TARGET_VIEW_EPOCH.load(Ordering::Acquire);
            if views.epoch != current {
                views.rtv_cache.clear();
                views.dsv_cache.clear();
                views.epoch = current;
            }
            f(views)
        })
    }

    /// A host render target view of `resource` in this thread's cached render
    /// target heap ([`TargetViews`]), valid across draws until invalidated or
    /// evicted (and pinned for at least [`RTV_PIN_WINDOW`] calls so simultaneous
    /// targets of a draw never collide).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let _zone = larp_tracy::zone!("views: a render target view");
        debug_assert!(slot < TARGET_SLOTS, "render target slot {slot}");
        let raw = resource.map_or(0usize, |r| r.as_raw() as usize);
        let desc_key = match desc {
            None => Some(None),
            Some(d) => rtv_desc_key(d).map(Some),
        };
        self.with_target_views(|views| {
            let (index, hit) = match desc_key {
                Some(dk) => views.rtv_cache.lookup_or_alloc((raw, dk)),
                None => (RTV_CACHE_SLOTS + (slot % TARGET_SLOTS) as usize, false),
            };
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: views.rtv_start + index * self.rtv_size as usize,
            };
            if hit {
                return handle;
            }
            // A view of a mip or slice the host texture does not have is a
            // typed null view instead (`descriptor::host::in_texture`: a render
            // target view's description is laid out as an unordered access
            // view's): the host would draw into memory that is not the
            // texture's.
            let resource = match (resource, desc) {
                (Some(texture), Some(d))
                    if !crate::descriptor::host::in_texture(
                        texture,
                        &crate::descriptor::host::view_words(d),
                        2,
                        true,
                    ) =>
                {
                    None
                }
                _ => resource,
            };
            // SAFETY: a slot of this thread's heap and a live resource, or none
            // with a description (a typed null view).
            unsafe {
                self.device
                    .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            }
            handle
        })
    }

    /// A host depth view of `resource` in this thread's cached depth heap
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let _zone = larp_tracy::zone!("views: a depth view");
        let raw = resource.as_raw() as usize;
        let desc_key = match desc {
            None => Some(None),
            Some(d) => dsv_desc_key(d).map(Some),
        };
        self.with_target_views(|views| {
            let (index, hit) = match desc_key {
                Some(dk) => views.dsv_cache.lookup_or_alloc((raw, dk)),
                None => (DSV_CACHE_SLOTS, false),
            };
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: views.dsv_start + index * self.dsv_size as usize,
            };
            if hit {
                return handle;
            }
            // SAFETY: a slot of this thread's depth heap and a live resource.
            unsafe {
                self.device
                    .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            }
            handle
        })
    }
}

impl Drop for HostList {
    fn drop(&mut self) {
        self.finish_pending_close();
        return_card_constants(&self.card_constants);
        let deferred = self.deferred.get_mut().unwrap_or_else(|e| e.into_inner());
        deferred.hand_over_copies();
        deferred.hand_over_resources();
    }
}
