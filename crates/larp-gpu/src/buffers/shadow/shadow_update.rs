//! `Shadow`: bringing a copy up to date.

use super::*;

impl Shadow {
    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let _zone = larp_tracy::zone_fine!("mirror: bring a range up to date");
        // Memory the GPU owns: the copy holds its bytes.
        if self.owned {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut gaps = self.busy(from, to);
        let busy = !gaps.is_empty();
        if busy {
            gaps_in_place(from, to, &mut gaps);
        }
        let whole = [(from, to)];
        let free = if busy { gaps.as_slice() } else { &whole };
        // Diagnostics: the bytes left alone under shader writes
        // (`crate::askwhy`).
        #[cfg(feature = "diagnostics")]
        if busy && crate::askwhy::on() {
            let left: usize = free.iter().map(|r| r.1 - r.0).sum();
            crate::askwhy::busy(to - from - left);
        }
        // Diagnostics: the write-combined heap's bytes asked about, by
        // class (`crate::wcheap`).
        #[cfg(feature = "diagnostics")]
        if crate::regions::meets_wc_heap(from, to - from) {
            crate::wcheap::refresh(&self.held, free);
        }
        // Final ranges there (`crate::finals`): taken once per generation,
        // never asked about; the rest as below.
        if crate::finals::touches(from, to) {
            if let Some(bytes) = self.update_final(free) {
                return bytes;
            }
        }
        if busy {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            #[cfg(feature = "diagnostics")]
            {
                GAPS[0].fetch_add(1, Ordering::Relaxed);
                GAPS[1].fetch_add(gaps.len() as u64, Ordering::Relaxed);
            }
            return gaps.into_iter().map(|(a, e)| self.update_free(a, e)).sum();
        }
        self.update_free(from, to)
    }

    /// [`Shadow::update`] of `gaps` (in order, apart; where no shader
    /// writes) when final ranges lie there (`crate::finals::refresh`):
    /// their parts the copy does not hold at their generation are copied,
    /// the others left alone with nothing asked, and the rest of each gap
    /// is brought up to date as
    /// [`Shadow::update_free`] does ([`Shadow::update_pieces`]). `None`
    /// (nothing done) if no final range meets a gap.
    pub(super) fn update_final(&self, gaps: &[(usize, usize)]) -> Option<usize> {
        let mut any = false;
        let mut bytes = 0;
        // The parts outside final ranges, each with its gap.
        let mut pieces: Vec<(usize, usize, (usize, usize))> = Vec::new();
        for &(from, to) in gaps {
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, from, to, crate::finals::Path::Refresh, once) {
                Some((plain, copied)) => {
                    any = true;
                    bytes += copied;
                    pieces.extend(plain.into_iter().map(|(a, b)| (a, b, (from, to))));
                }
                None => pieces.push((from, to, (from, to))),
            }
        }
        if !any {
            return None;
        }
        #[cfg(feature = "diagnostics")]
        if crate::askwhy::on() {
            let all: usize = gaps.iter().map(|g| g.1 - g.0).sum();
            let plain: usize = pieces.iter().map(|p| p.1 - p.0).sum();
            crate::askwhy::finals(all - plain);
        }
        Some(bytes + self.update_pieces(&pieces))
    }

    /// Brings `pieces` (in order, apart; each with the gap of
    /// [`Shadow::update`] it lies in) up to date as [`Shadow::update_free`]
    /// does, where the rest of their gaps is final ranges just brought up
    /// to date. The pieces of a gap whose pages meet are one asking of the
    /// write watch or the guards; a final range that covers a whole page
    /// between two pieces splits them, and its pages are not asked about. A
    /// page is noted copied if its gap holds all of it that is in the copy:
    /// the bytes of it outside the pieces are final and in the copy.
    pub(super) fn update_pieces(&self, pieces: &[(usize, usize, (usize, usize))]) -> usize {
        let mut bytes = 0;
        let mut i = 0;
        while i < pieces.len() {
            let span = pieces[i].2;
            let mut k = i + 1;
            while k < pieces.len() && pieces[k].2 == span && pieces[k].0 / PAGE <= (pieces[k - 1].1 - 1) / PAGE + 1 {
                k += 1;
            }
            let group: Runs = pieces[i..k].iter().map(|&(a, b, _)| (a, b)).collect();
            i = k;
            let (first, last) = (group[0].0, group[group.len() - 1].1);
            if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
                #[cfg(feature = "diagnostics")]
                let asking = std::time::Instant::now();
                if let Some(copied) = with_refresh_scratch(|scratch| {
                    let mut snapshot = scratch.snapshot(false, false, true);
                    let (now, _) = crate::watch::writes_marked_into(first, last, true, &mut snapshot)?;
                    if self.watched.load(Ordering::Relaxed) == 0 {
                        let _ = self.watched.compare_exchange(
                            0,
                            1,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        );
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        crate::watch::observe(first, last);
                        let us = asking.elapsed().as_micros() as u64;
                        crate::regions::asked(first, us);
                        crate::askwhy::asked(first, last, us);
                    }
                    Some(self.copy_stale_pieces(&group, span, now, &scratch.written, &scratch.subs))
                }) {
                    #[cfg(feature = "diagnostics")]
                    {
                        use crate::copystat::{C, add};
                        let asked: usize = group.iter().map(|r| r.1 - r.0).sum();
                        add(C::Checked, asked as u64);
                        add(C::Unchanged, asked.saturating_sub(copied) as u64);
                    }
                    bytes += copied;
                    continue;
                }
                self.watched.store(NOT_WATCHED, Ordering::Relaxed);
            }
            // Not watched (or nothing asked): copied whole.
            bytes += group.iter().map(|&(a, b)| self.update_free(a, b)).sum::<usize>();
        }
        bytes
    }

    /// [`Shadow::copy_stale`] of the pieces of one asking (in order, apart,
    /// in the gap `span`): which pages are stale is decided for all of
    /// them before any page is noted, so a page two pieces share is copied
    /// in both; a page is noted copied at `now` if `span` holds all of it
    /// that is in the copy, or only contiguous dirty 4 KiB sub-pages when
    /// `subs` applies.
    pub(super) fn copy_stale_pieces(
        &self,
        pieces: &[(usize, usize)],
        span: (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
    ) -> usize {
        let (runs, why) = {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            plan_stale_piece_spans(
                self.start as usize,
                self.len as usize,
                &mut copied,
                pieces,
                span,
                now,
                written,
                subs,
            )
        };
        #[cfg(feature = "diagnostics")]
        for (x, y, never) in why {
            crate::regions::why(
                x,
                y,
                if never { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = why;
        let mut bytes = 0;
        for (a, b) in runs {
            bytes += self.copy(a, b);
        }
        bytes
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    pub(super) fn update_free(&self, from: usize, to: usize) -> usize {
        let mode = self.watched.load(Ordering::Relaxed);
        if mode != NOT_WATCHED {
            if clean_hit(&self.clean_spans, (from, to), |guarded, asked, epoch| {
                if guarded && mode == WATCHED_GUARDED {
                    crate::watch::clean_guarded_or_journal(from, to, asked, Some(epoch))
                } else if !guarded && mode == 1 {
                    crate::watch::clean_ahead_or_journal(from, to, asked, Some(epoch))
                } else {
                    None
                }
            }) {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    let n = (to - from) as u64;
                    add(C::Checked, n);
                    add(C::Unchanged, n);
                }
                return 0;
            }

            let skip = cold_skip();
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            if let Some(copied) = with_refresh_scratch(|scratch| {
                // Try a known view first. If it changed mapping, retry via
                // write watch and finally guards, clearing outputs each time.
                let mut query = |guarded: bool| {
                    let mut snapshot = scratch.snapshot(skip, true, !guarded);
                    let (now, epoch) = if guarded {
                        crate::watch::writes_guarded_into(from, to, &mut snapshot)?
                    } else {
                        crate::watch::writes_marked_into(from, to, false, &mut snapshot)?
                    };
                    Some((guarded, now, epoch))
                };
                let known_view = mode == WATCHED_GUARDED;
                let (guarded, now, epoch) = known_view.then(|| query(true)).flatten()
                    .or_else(|| query(false))
                    .or_else(|| query(true))?;
                self.watched.store(if guarded { WATCHED_GUARDED } else { 1 }, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    if !guarded {
                        crate::watch::observe(from, to);
                    }
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied = self.copy_stale(
                    from,
                    to,
                    now,
                    &scratch.written,
                    if guarded { &[] } else { &scratch.subs },
                    skip.then_some(scratch.marks.as_slice()),
                );
                if let Some(ep) = epoch {
                    let mut spans = self.clean_spans.lock().unwrap_or_else(|e| e.into_inner());
                    remember_clean(&mut spans, (from, to), (guarded, now, ep));
                }
                Some(copied)
            }) {
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer, or only contiguous dirty 4 KiB
    /// runs from `subs` (`LARP_DIRTY_4K`) while skipping unchanged 2 MiB chunks
    /// via `marks` (`LARP_COLD_SKIP`).
    pub(super) fn copy_stale(
        &self,
        from: usize,
        to: usize,
        now: u64,
        written: &[(usize, u64)],
        subs: &[(usize, u64, u64, u16)],
        marks: Option<&[(usize, u64)]>,
    ) -> usize {
        let plan = {
            let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
            let mut verified = marks
                .is_some()
                .then(|| self.verified.lock().unwrap_or_else(|e| e.into_inner()));
            plan_stale_spans(
                self.start as usize,
                self.len as usize,
                &mut copied,
                verified.as_deref_mut(),
                from,
                to,
                now,
                written,
                subs,
                marks,
            )
        };
        #[cfg(feature = "diagnostics")]
        for (x, y, first_copy) in plan.why {
            crate::regions::why(
                x,
                y,
                if first_copy { crate::regions::Why::First } else { crate::regions::Why::Written },
            );
            crate::askwhy::said(y - x);
        }
        let mut bytes = 0;
        for (a, b) in plan.runs {
            bytes += self.copy(a, b);
        }
        if marks.is_some() {
            COLD_SKIP[0].fetch_add(plan.walked as u64, Ordering::Relaxed);
            COLD_SKIP[1].fetch_add(plan.passed as u64, Ordering::Relaxed);
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy —
    /// never the sub-ranges a taken buffer holds (issue #266): the title no
    /// longer keeps the GPU's bytes there, so copying them would put stale
    /// bytes over the copy (and `card_changed` would then send them up).
    pub(super) fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // Fast path: no taken buffer in the way (lock-free in the common case).
        if !crate::regions::touches_taken(from, to - from) {
            return self.copy_range(from, to);
        }
        let mut bytes = 0;
        let mut piece = from;
        for (taken_from, taken_to) in crate::regions::taken_ranges(from, to - from) {
            if piece < taken_from {
                bytes += self.copy_range(piece, taken_from.min(to));
            }
            piece = piece.max(taken_to);
            if piece >= to {
                break;
            }
        }
        if piece < to {
            bytes += self.copy_range(piece, to);
        }
        bytes
    }

    /// Copies title memory `[from, to)` into the copy: the caller cut it to
    /// the buffer and away from taken buffers.
    pub(super) fn copy_range(&self, from: usize, to: usize) -> usize {
        let start = self.start as usize;
        #[cfg(feature = "diagnostics")]
        crate::regions::read(from, to);
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// At submission, the ranges of title memory a submission's lists read
    /// through views of the engine's size (`crate::rootsize`), in any
    /// order: each is copied whole ([`Shadow::take_exact`]) but where
    /// shaders of a submission not yet copied back may be writing (those
    /// parts are left as [`Shadow::update`] leaves them), and where final
    /// ranges the copy holds lie (`crate::finals`).
    /// Returns the ranges after joining, the bytes copied and the bytes
    /// left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: &[(usize, usize)]) -> (usize, usize, usize) {
        if self.owned {
            return (0, 0, 0);
        }
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return (0, 0, 0);
        };
        let count = ranges.len();
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        let busy = self.busy(from, to);
        let free = if busy.is_empty() { ranges } else { outside_ranges(&ranges, busy) };
        let mut copied = 0;
        for &(lo, hi) in &free {
            // Final ranges there (`crate::finals`): taken once per
            // generation, then left alone.
            let once = |a: usize, b: usize| {
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            let plain_copy = |a, b| {
                crate::regions::why(a, b, crate::regions::Why::BySize);
                self.copy(a, b)
            };
            match crate::finals::refresh(&self.held, lo, hi, crate::finals::Path::BySize, once) {
                Some((plain, bytes)) => {
                    copied += bytes;
                    for (a, b) in plain {
                        copied += plain_copy(a, b);
                    }
                }
                None => copied += plain_copy(lo, hi),
            }
        }
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        (count, copied, asked - free_bytes)
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one.
    pub(super) fn cut(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        joined(ranges.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|r| r.0 < r.1).collect())
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    pub(super) fn busy(&self, from: usize, to: usize) -> Runs {
        if !self.may_overlap(from, to) {
            return Runs::new();
        }
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .list.iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect()
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    pub(super) fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        mark_card_dirty(&card.dirty, &card.has_dirty, &CARD_ANY_DIRTY, from, to);
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        // The first hash dispatch overwrites every entry before comparison.
        *before = host().and_then(|h| crate::card_pool::buffer(&h.device, card_hash_bytes(card.size)))
            .or_else(|| make(card.size));
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            let mut runs = Scratch::take(&MERGE_RUNS);
            merge_piece(gpu, old, title, 0, &mut runs);
            old.copy_from_slice(title);
            // The last landing: a run not stored stays in the copy alone.
            written = store_runs(start + at, title, &runs, &mut Vec::new());
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let mut parts: Runs = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let mut runs = Scratch::take(&MERGE_RUNS);
        gaps_in_place(at, at + n, &mut parts);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
        }
        if !mapped {
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            for &(a, b) in &parts {
                held[a - at..b - at].copy_from_slice(&gpu[a - at..b - at]);
            }
            if !runs.is_empty() {
                let id = self.id;
                race(5, || format!("copy {id} (card): merge of {:#x}+{n:#x} into its CPU side only, title memory not there", start + at));
            }
            return 0;
        }
        // The CPU's side takes the card's bytes only where they reached
        // title memory ([`take_stored`]).
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        for &(a, b) in &parts {
            let (a, b) = (a - at, b - at);
            take_stored(&mut held[a..b], &gpu[a..b], a, &failed);
        }
        stored
    }
}
