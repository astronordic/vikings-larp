//! `HostList`: opening, closing, barriers and work notes.

use super::*;

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    // One 8-byte stamp a query, in no pool.
                    crate::hostmem::tag_nopool(
                        heap.as_ref()?,
                        crate::hostmem::NoPoolKind::QueryHeaps,
                        u64::from(STAMPS) * 8,
                    );
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                crate::hostmem::committed(Pool::Diagnostics, &readback, back.as_ref()?);
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    pub(super) fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                // The head, and the placements the note ends with (`{mem
                // ...}`, which the sums by placement read): a dispatch's
                // note runs to thousands of characters, and cut at 300
                // those sums saw only the shortest notes.
                let full = &notes[i].0;
                let mut text: String = full.chars().take(300).collect();
                if text.len() < full.len()
                    && let Some(at) = full.rfind(" {mem ")
                {
                    text.push_str(&full[at..]);
                }
                (ticks as f64 * 1e3 / frequency.max(1) as f64, text)
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        self.prepare_close();
        self.close_native();
    }

    /// Finish the title's recording work on its worker, closing the native
    /// list there unless selected for a bounded set kept open for
    /// maintenance the submitter appends after the title's final
    /// command. Adapted from VODKA v0.8.0 #3579, GPL-3.0-or-later.
    pub(crate) fn close_title(&self) {
        let state = closing::State::recorded(|| self.prepare_close(), || self.try_park(), || self.close_native());
        *self.close_state() = state;
    }

    /// Whether this list may stay natively open for the submitter
    /// ([`defer_close`]), counted against [`MOST_PENDING_CLOSES`].
    pub(super) fn try_park(&self) -> bool {
        if self.gpu_work.load(Ordering::Relaxed) < GPU_COMMANDS || !late() || dred_on() {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if crate::capture::folder().is_some() || crate::passrec::on() {
            return false;
        }
        let limit = match defer_close() {
            Some(false) => return false,
            Some(true) => MOST_PENDING_CLOSES,
            None => {
                let deferred = self.deferred();
                let hint = append_hint(self.compute, self.indirect_epoch(), deferred.copies.len());
                if deferred.ends_at_write || !recent_append(crate::frame::current(), hint.load(Ordering::Relaxed)) {
                    return false;
                }
                AUTO_PENDING_CLOSES
            }
        };
        let parked = PENDING_CLOSES
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < limit).then_some(n + 1))
            .is_ok();
        if parked && limit == AUTO_PENDING_CLOSES {
            AUTO_PARKED.fetch_add(1, Ordering::Relaxed);
        }
        parked
    }

    pub(super) fn close_state(&self) -> std::sync::MutexGuard<'_, closing::State> {
        self.close_state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn pending_close(&self) -> bool {
        matches!(*self.close_state(), closing::State::Parked)
    }

    /// The submitter is done appending to a parked list: its native close
    /// goes to the close worker (`LARP_ASYNC_CLOSE`, default on), or is done here.
    /// Joined by [`HostList::finish_pending_close`] before the list is sent.
    pub(super) fn close_parked_async(&self) {
        let mut state = self.close_state();
        if !matches!(*state, closing::State::Parked) {
            if matches!(*state, closing::State::Closing(_)) {
                drop(state);
                self.finish_pending_close();
            }
            return;
        }
        self.record_close();
        if let Some(ticket) = closing::enqueue(&self.list) {
            *state = closing::State::Closing(ticket);
        } else {
            self.close_inline();
            PENDING_CLOSES.fetch_sub(1, Ordering::Relaxed);
            *state = closing::State::Closed;
        }
    }

    /// A parked list closed here, or a queued close joined.
    pub(super) fn finish_pending_close(&self) {
        self.close_state().finish(
            || {
                self.record_close();
                self.close_inline();
            },
            |ticket| {
                closing::join(ticket);
                self.closed_side(LEASE_LIST);
            },
            || {
                PENDING_CLOSES.fetch_sub(1, Ordering::Relaxed);
            },
        );
    }

    pub(super) fn prepare_close(&self) {
        // The copies into twins still due: behind the close the list's
        // commands are the next list's to know.
        self.give_twins();
        self.flush_pending_barriers();
        crate::query::close(self);
        self.card_budget_out();
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list.
        self.deferred().at_close.run(true);
        // After everything else the list records.
        self.own_back();
        // The submission's spans summed up here, on the closing thread
        // (`LARP_HOST_OFFLOCK_PREP`).
        if crate::perf_flags::host_offlock_prep() {
            let mut deferred = self.deferred();
            let Deferred { copies, span_prep, .. } = &mut *deferred;
            if copies.len() >= CLOSE_PREP_MIN_STEPS {
                span_prep.get_or_insert_with(Default::default).close(copies);
            } else if let Some(prep) = span_prep {
                prep.clear();
            }
        }
    }

    pub(super) fn close_native(&self) {
        self.record_close();
        self.close_inline();
        *self.close_state() = closing::State::Closed;
    }

    /// What the list records last, ahead of its native close.
    pub(super) fn record_close(&self) {
        self.flush_pending_barriers();
        if self.has_gpu_work() {
            crate::cardzones::close(self);
        } else {
            self.zones.reset();
        }
        #[cfg(feature = "diagnostics")]
        if self.has_gpu_work() && let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
    }

    /// The native close, on this thread.
    pub(super) fn close_inline(&self) {
        // SAFETY: this recording was never handed to the close worker.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.closed_side(LEASE_LIST);
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        self.reset_for_recording(false);
    }

    /// [`HostList::reset`], skipping the close join and the clear for a
    /// `spare` list: valid only straight from the idle pool (its release
    /// joined the close and cleared the recording) or a fresh closed
    /// construction, whose `dirty` bits are all clear. A closed list
    /// without an allocator alone is not enough: repeats can be marked.
    /// Adapted from VODKA v0.8.0 #4111, GPL-3.0-or-later.
    pub(crate) fn reset_for_recording(&self, spare: bool) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if spare {
            debug_assert!(self.released());
            debug_assert_eq!(self.repeat.load(Ordering::Relaxed), 0);
            debug_assert_eq!(self.dirty.load(Ordering::Relaxed), 0);
            self._alive.used();
        } else {
            self.finish_pending_close();
            self.clear();
        }
        self.open();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        if let Err(e) = self.open_side(LEASE_LIST, &self.list) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording and its list behind's give their
    /// allocators back. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release(&self) {
        self.finish_pending_close();
        self.clear();
        *self.leases.lock().unwrap_or_else(|e| e.into_inner()) = [None, None];
    }

    /// Whether the list was given back ([`HostList::release`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        self.leases.lock().unwrap_or_else(|e| e.into_inner())[LEASE_LIST].is_none()
    }

    /// Opens `list` (this list or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    pub(super) fn open_side(&self, side: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        if side == LEASE_LIST {
            self.finish_pending_close();
        }
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        leases[side] = None;
        let kind = if self.compute { crate::allocators::COMPUTE } else { crate::allocators::DIRECT };
        let lease = crate::submitzones::host(|| crate::allocators::open(kind, list))?;
        leases[side] = Some(lease);
        drop(leases);
        if side == LEASE_LIST {
            *self.close_state() = closing::State::Open;
        }
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    pub(super) fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.lock().unwrap_or_else(|e| e.into_inner())[side] {
            lease.closed();
        }
    }

    #[inline(always)]
    pub(super) fn mark_dirty(&self, bits: u16) {
        mark_fields(&self.dirty, bits);
    }

    #[inline(always)]
    pub(super) fn has_dirty(&self, bit: u16) -> bool {
        self.dirty.load(Ordering::Relaxed) & bit != 0
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    pub(super) fn clear(&self) {
        self._alive.used();
        self.id.store(fresh_id(), Ordering::Relaxed);
        self.gpu_work.store(GPU_EMPTY, Ordering::Relaxed);
        let dirty = self.dirty.swap(0, Ordering::Relaxed);
        if dirty & DIRTY_SYNCED_TWIN != 0 {
            self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_BARRIER_BATCHES != 0 {
            self.barrier_batches.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.has_pending_barriers.swap(false, Ordering::Relaxed) {
            self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if self.any_due.swap(false, Ordering::Relaxed) {
            *self.due.lock().unwrap_or_else(|e| e.into_inner()) = TwinsDue::default();
        }
        self.indirect_epoch.store(0, Ordering::Relaxed);
        self.split_record.store(0, Ordering::Relaxed);
        clear_deferred(&self.deferred, &self.held_lately);
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.zones.reset();
        if dirty & DIRTY_NAMED != 0 {
            clear_mutex_map(&self.named);
            for set in &self.used_lately {
                set.clear();
            }
        }
        if dirty & DIRTY_ENTRIES != 0 {
            clear_mutex_vec(&self.entries);
        }
        if dirty & DIRTY_AWAY != 0 {
            clear_mutex_vec(&self.away);
        }
        if dirty & DIRTY_TWINS != 0 {
            clear_mutex_map(&self.twins);
        }
        if dirty & DIRTY_TWIN_LEDGER != 0 {
            self.twin_ledger.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.pass_state.store(false, Ordering::Relaxed);
        if dirty & DIRTY_PIPELINES != 0 {
            clear_mutex_vec(&self.pipelines);
        }
        if dirty & DIRTY_CARD_READS != 0 {
            clear_mutex_vec(&self.card_reads);
        }
        self.rt_read.store(false, Ordering::Relaxed);
        self.rt_write.store(false, Ordering::Relaxed);
        self.repeat.store(0, Ordering::Relaxed);
        if dirty & DIRTY_CARD_CONSTANTS != 0 {
            // Every submission of the list has run: return slabs to the global
            // spare pool so idle command lists pin zero `Pool::Bind` VRAM.
            return_card_constants(&self.card_constants);
        }
        if dirty & DIRTY_NOTES != 0 {
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if dirty & DIRTY_SCRATCH != 0 {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            give_chunks(&mut scratch.chunks);
        }
    }

    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`; diagnostics count a
    /// use they do not, `crate::barriers::used`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    /// Records that at least one GPU-observable command was recorded into
    /// this host list since it opened.
    #[inline(always)]
    pub(crate) fn note_gpu_work(&self) {
        self.note_gpu_commands(|| false);
    }

    /// Queues an enhanced barrier batch on this open list so back-to-back
    /// barriers with no intervening GPU work coalesce into one `Barrier` call.
    pub(crate) fn queue_barriers(
        &self,
        globals: &[crate::barriers::Global],
        textures: &[crate::barriers::Texture],
    ) {
        let mut pending = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        if !pending.try_merge(globals, textures) {
            if pending.prepare_flush() {
                pending.record(&self.list7);
            }
            pending.clear();
            let _ = pending.try_merge(globals, textures);
        }
        self.has_pending_barriers.store(true, Ordering::Relaxed);
    }

    /// Flushes any coalesced enhanced barriers onto `self.list7` before a GPU
    /// action, legacy barrier, timestamp query, or list close.
    #[inline(always)]
    pub(crate) fn flush_pending_barriers(&self) {
        if !self.has_pending_barriers.load(Ordering::Relaxed) {
            return;
        }
        self.flush_pending_barriers_slow();
    }

    #[cold]
    pub(super) fn flush_pending_barriers_slow(&self) {
        if !self.has_pending_barriers.swap(false, Ordering::Relaxed) {
            return;
        }
        // As on a merge conflict, record synchronously while this list
        // owns the batch. Keep both Vec allocations for its next barrier.
        let mut pending = self.pending_barriers.lock().unwrap_or_else(|e| e.into_inner());
        // Covered globals dropped before the one `Barrier` call
        // (`Batch::prepare_flush`, larp-more-better v0.7.0, GPL-3.0-or-later).
        if pending.prepare_flush() {
            pending.record(&self.list7);
        }
        pending.clear();
    }

    /// Commands that cannot modify either twin can retain a synchronized depth region.
    /// Nor does one of them read a twin: a dispatch, which might, is noted
    /// by [`HostList::note_dispatch`].
    #[inline(always)]
    pub(crate) fn note_gpu_commands(&self, preserves_twin: impl FnOnce() -> bool) {
        if self.twins_due() {
            return self.note_commands_due(preserves_twin);
        }
        self.note_commands(preserves_twin);
    }

    /// [`HostList::note_gpu_commands`], whatever copies into twins are due.
    #[inline(always)]
    pub(super) fn note_commands(&self, preserves_twin: impl FnOnce() -> bool) {
        self.flush_pending_barriers();
        self.advance_gpu_work(preserves_twin);
    }

    /// [`HostList::note_gpu_commands`] with copies into twins due
    /// (`LARP_TWIN_GIVE_LATE`): they go ahead of a command that may modify
    /// (so may read) a twin or its depth texture.
    #[cold]
    pub(super) fn note_commands_due(&self, preserves_twin: impl FnOnce() -> bool) {
        let preserves = preserves_twin();
        if !preserves {
            self.give_twins();
        }
        self.note_commands(|| preserves);
    }

    /// [`HostList::note_gpu_commands`] for a dispatch, its views bound
    /// ([`HostList::begin_twin_views`]), that reaches `reach` of the twins.
    /// True if copies due were recorded ahead of it: the list's zone
    /// (`crate::cardzones`) is theirs then.
    #[inline(always)]
    pub(crate) fn note_dispatch(
        &self,
        preserves_twin: impl Fn() -> bool,
        reach: impl FnOnce() -> TwinReach,
    ) -> bool {
        let gave = self.twins_due() && self.settle_twins(reach(), !preserves_twin());
        self.note_commands(preserves_twin);
        gave
    }

    /// A title barrier call this list's barrier batches do not hold (one
    /// that names a depth texture with a twin, `crate::barriers`
    /// `title_groups`) was queued with the list's pending barriers
    /// (`LARP_TWIN_COALESCE`): as [`HostList::note_gpu_barrier_work`], the
    /// list is kept from being folded into a barrier prelude (which would
    /// leave the call out), without recording the pending batch now. It is
    /// recorded, as every pending batch, before the list's next command.
    pub(crate) fn note_queued_barrier_work(&self) {
        self.advance_gpu_work(|| true);
    }

    #[inline(always)]
    pub(super) fn advance_gpu_work(&self, preserves_twin: impl FnOnce() -> bool) {
        let work = self.gpu_work.load(Ordering::Relaxed);
        let next = work_after_command(work, preserves_twin);
        if next != work {
            self.gpu_work.store(next, Ordering::Relaxed);
            if work == GPU_TWIN_SYNCED && self.has_dirty(DIRTY_SYNCED_TWIN) {
                self.synced_twin.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
        }
    }

    /// A synchronization-only command recorded natively.
    pub(crate) fn note_gpu_barrier_work(&self) {
        self.note_gpu_commands(|| true);
    }
}
