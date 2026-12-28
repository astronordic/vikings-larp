//! `HostList`: constants, refreshes, scratch memory and what a list holds.

use super::*;

impl HostList {
    /// At submission, take this list's card fills and note what they read.
    pub(super) fn prelude_fills(&self, noted: &mut PreludeNotes) -> Vec<CardFill> {
        if !self.has_dirty(DIRTY_CARD_FILLS) {
            return Vec::new();
        }
        let fills = std::mem::take(&mut *self.card_fills.lock().unwrap_or_else(|e| e.into_inner()));
        noted.read.extend(fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
        if !fills.is_empty() {
            FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
        }
        fills
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                self.flush_pending_barriers();
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            self.marker(what, range);
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// In a build without diagnostics, with device-removed data on: notes
    /// the program the title's draw or dispatch about to be recorded runs
    /// (`what`: its kind and the pipeline's name), as [`HostList::note_op`]
    /// notes the whole command in a diagnostics build. Called where that
    /// is, so the report reads the two alike; with nothing else noted, a
    /// command of the layer's own has no marker before it.
    #[cfg(not(feature = "diagnostics"))]
    pub(crate) fn note_program(&self, what: impl FnOnce() -> String) {
        if dred_on() {
            self.marker(what(), None);
        }
    }

    /// A marker command with `what` as its text, and the text kept in the
    /// order recorded: the runtime's history of a list has the marker
    /// commands and not their texts, so the k-th marker is the k-th note.
    pub(super) fn marker(&self, what: String, range: Option<(u64, u64)>) {
        let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the marker is copied when recorded.
        unsafe {
            self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
        };
        self.mark_dirty(DIRTY_NOTES);
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((what, range));
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    /// What [`HostList::mark`] was told.
    pub(super) fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        if self.has_gpu_work() {
            return false;
        }
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.pool_uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.kept_resources.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        !self.has_dirty(DIRTY_NAMED) || self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes a pipeline the list binds (zero-alloc `Arc<str>` push; callers
    /// deduplicate per list via `State::noted_pipelines`).
    pub(crate) fn used_pipeline(&self, name: &std::sync::Arc<str>) {
        self.mark_dirty(DIRTY_PIPELINES);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).push(std::sync::Arc::clone(name));
    }

    /// Whether the list used a pipeline since it was opened: before that
    /// nothing it holds ran a shader.
    pub(crate) fn ran_shaders(&self) -> bool {
        self.has_dirty(DIRTY_PIPELINES)
    }

    /// Notes a static layer pipeline label on the list.
    pub(crate) fn used_pipeline_static(&self, name: &'static str) {
        self.mark_dirty(DIRTY_PIPELINES);
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.iter().any(|s| s.as_ref() == name) {
            pipelines.push(std::sync::Arc::from(name));
        }
    }

    pub(super) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, 14,042 times a frame
    /// in one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len, from));
        deferred.refreshed.clear();
        deferred.table_constants.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// `len` bytes of table constants at title address `src` in this list's
    /// scratch memory, filled from title memory at its submission
    /// (`StepFrom::FillTable`): the buffer and offset to view them at, and
    /// whether they were filled for an earlier ask. `LARP_CONSTANTS_ONCE`
    /// (default on; adapted from larp-more-better v0.6.3, GPL-3.0-or-later):
    /// the same `(src, len)` asked again before the list records a step that
    /// writes title memory ([`HostList::defer_copy`], [`HostList::defer`])
    /// takes the place filled for the first ask: one scratch allocation and
    /// one fill at submission instead of one per bind. Its caller is the
    /// draw's fill of a table's constants (`crate::draw`'s
    /// `table_constants`: `scratch_view` and `defer_fill` there).
    #[allow(clippy::type_complexity, dead_code)]
    pub(crate) fn table_constants_once(
        &self,
        src: *const u8,
        len: usize,
    ) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, bool)> {
        let once = crate::perf_flags::constants_once();
        let key = (src as usize, len);
        if once
            && let Some(&(raw, offset)) = self.deferred().table_constants.get(&key)
            && let Some(raw) = std::ptr::NonNull::new(raw as *mut std::ffi::c_void)
        {
            // SAFETY: a scratch chunk of this list, held until its reset
            // (`HostList::clear`), as `scratch_view` lends it.
            let buffer = unsafe { windows::core::InterfaceRef::from_raw(raw) };
            return Some((buffer, offset, true));
        }
        let (buffer, offset, _, to) = self.scratch_view(len as u64)?;
        self.defer_fill(to, src, len, StepFrom::FillTable);
        if once {
            self.deferred().table_constants.insert(key, (buffer.as_raw() as usize, offset));
        }
        Some((buffer, offset, false))
    }

    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(&self, shadow: &crate::shadow::Shadow, address: u64, len: u64) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`).
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        self.mark_dirty(DIRTY_CARD_CONSTANTS | DIRTY_CARD_READS);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, at, was_readable) = c.alloc(host, room)?;
        let buffer = buffer.clone();
        // Only the private Pool::Bind slab is written, never a depth twin.
        self.note_gpu_commands(|| true);
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above).
        unsafe {
            crate::barriers::card_copy_before(self, Some(&shadow.buffer), &buffer, was_readable);
            self.list.CopyBufferRegion(&buffer, at, &shadow.buffer, offset, len);
            crate::barriers::card_copy_after(self, Some(&shadow.buffer), &buffer);
            c.readable = true;
            self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            Some((buffer, at))
        }
    }

    /// Copies `copy_len` bytes from `shadow` at `address` into the list's
    /// globally pooled 256-byte-aligned `card_constants` slab and zero-pads the
    /// tail up to `need` bytes (`need <= 65536`), returning the GPU VA (`bias = 0`).
    pub(crate) fn card_srv_padded(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        copy_len: u64,
        need: u64,
    ) -> Option<u64> {
        let host = host()?;
        if need == 0 || need > 0x1_0000 || copy_len > need {
            return None;
        }
        let offset = if copy_len > 0 {
            let off = shadow.offset_in(address)?;
            if shadow.left(address) < copy_len {
                return None;
            }
            off
        } else {
            0
        };
        // The draw cache already keys padded reads on refresh and GPU write
        // epochs. Each miss must take a fresh snapshot, even at the same VA.
        let pad_len = need - copy_len;
        let zeros_src = if pad_len > 0 {
            Some(zeros_copy_source(host)?)
        } else {
            None
        };
        let room = need.next_multiple_of(256);
        self.mark_dirty(DIRTY_CARD_CONSTANTS | DIRTY_CARD_READS);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, at, was_readable) = c.alloc(host, room)?;
        let buffer = buffer.clone();
        let src = (copy_len > 0).then_some(&shadow.buffer);
        // Both the copy and its zero fill write only the private Pool::Bind slab.
        self.note_gpu_commands(|| true);
        // SAFETY: an open list; all buffer ranges verified above.
        unsafe {
            crate::barriers::card_copy_before(self, src, &buffer, was_readable);
            if copy_len > 0 {
                self.list.CopyBufferRegion(&buffer, at, &shadow.buffer, offset, copy_len);
            }
            if let Some(zsrc) = zeros_src {
                self.list.CopyBufferRegion(&buffer, at + copy_len, zsrc, 0, pad_len);
            }
            crate::barriers::card_copy_after(self, src, &buffer);
            c.readable = true;
            if copy_len > 0 {
                self.card_reads.lock().unwrap_or_else(|e| e.into_inner()).push((
                    std::ptr::from_ref(shadow) as usize,
                    address as usize,
                    (address + copy_len) as usize,
                ));
            }
            Some(buffer.GetGPUVirtualAddress() + at)
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    pub(super) fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64)) else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len, Ask::sized(Who::Fill, len as u64));
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len, Ask::sized(Who::Fill, len as u64));
        batch.flush_one(dest);
        {
            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
            dest.writing(dst, len);
        }
        self.mark_dirty(DIRTY_CARD_DECLARED);
        self.card_declared.lock().unwrap_or_else(|e| e.into_inner()).push((dest.clone(), dst, len));
        batch.card_copies.push(CardCopy {
            src: source.clone(),
            from,
            dst: dest.clone(),
            to,
            len: len as u64,
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    pub(super) fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        if !self.has_dirty(DIRTY_SCRATCH) {
            return None;
        }
        let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill) as *const u8;
        let mut deferred = self.deferred();
        if deferred.at_close.hold(dst as usize, src as usize, len, from) {
            return;
        }
        deferred.copies.push(Step::Fill(dst as usize, src as usize, len, from));
    }

    /// Diagnostics: a bind of `pipeline` names `size` bytes of constants at
    /// title address `address` that the card reads in the heap view
    /// (`crate::constcheck`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn heap_constants(&self, address: u64, size: u32, pipeline: usize) {
        self.deferred().heap_constants.note(address, size, pipeline);
    }

    /// Diagnostics, with the fed heap's check: a bind reads `len` bytes at
    /// title address `address` of the fed heap (`crate::heapfeed::Reads`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn fed_read(&self, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.deferred().fed_reads.note(address, len, ask);
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len, ask));
        }
    }

    /// Runs `f` with a [`DeferredRefreshBatch`] holding `self`'s deferred lock once.
    /// Pre-reserves `copies`, `refreshed`, and `copies_held` from the adaptive batch
    /// hints so `heap_buffers_pass` (~6,000 copies/frame) avoids growth reallocations.
    pub(crate) fn defer_refresh_batch(&self, f: impl FnOnce(&mut DeferredRefreshBatch<'_>)) {
        let mut deferred = self.deferred();
        let copies_before = deferred.copies.len();
        let held_before = deferred.copies_held.len();
        reserve_deferred_batch(
            &mut deferred,
            DEFERRED_BATCH_COPIES_HINT.load(Ordering::Relaxed),
            DEFERRED_BATCH_HELD_HINT.load(Ordering::Relaxed),
        );
        let mut batch = DeferredRefreshBatch { deferred: &mut deferred, held_lately: &self.held_lately };
        f(&mut batch);
        note_deferred_batch_hints(
            deferred.copies.len().saturating_sub(copies_before),
            deferred.copies_held.len().saturating_sub(held_before),
        );
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        ask: Ask,
    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len | 1 << 63);
        if deferred.refreshed.insert(key) {
            deferred.copies.push(Step::Exact(shadow.clone(), address, len, ask));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        deferred.note_gpu_write(address, len);
        self.mark_dirty(DIRTY_GPU_WRITES);
    }

    /// A submission-time fill precedes these GPU writes. Ordinary Step::Copy
    /// destinations are already ordered with fills at submission.
    pub(crate) fn defers_gpu_write(&self, address: usize, len: usize) -> bool {
        self.has_dirty(DIRTY_GPU_WRITES)
            && touches(&self.deferred().gpu_writes, address, address.saturating_add(len))
    }

    /// Land only the copied rows after execution. Keep the buffer until reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, rows: crate::resource::ReadbackRows) {
        self.deferred().backs.push((buffer, dst as usize, rows));
    }

    /// For `crate::copyback`: the textures the list moved into a write
    /// state since its reset, by resource, with their host copies.
    pub(crate) fn wrote(&self) -> Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> {
        self.deferred().wrote.iter().map(|(&k, c)| (k, c.clone())).collect()
    }

    /// Opens the fallback when the final fence group has no open title list.
    pub(crate) fn open_behind(&self) -> Option<SubmissionTail<'_>> {
        let list = self.behind.get_or_init(|| host().and_then(|h| h.copy_back_list(self.compute))).as_ref()?;
        if let Err(e) = self.open_side(LEASE_BEHIND, list) {
            fail(format_args!("a host list of texture copies back did not open ({e})"));
        }
        Some(SubmissionTail::CopyBack(self, list))
    }

    pub(super) fn close_behind(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: this submission opened the list and owns the recording.
        if let Err(e) = unsafe { list.Close() } {
            fail(format_args!("the submission's trailing maintenance list did not close ({e})"));
        }
        self.closed_side(LEASE_BEHIND);
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, counted once it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(backs);
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d.readbacks.iter_mut().find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: the readback objects' ranges the list
    /// declared written since its reset ([`HostList::note_readback`]).
    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred().readbacks.clone()
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(backs);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        read_backs(self);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.deferred().ends_at_write = true;
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    pub(crate) fn ends_at_write(&self) -> bool {
        self.deferred().ends_at_write
    }

    /// A mapped upload buffer of at least `size` bytes, alive until the
    /// list is reset. With `LARP_UPLOAD_POOL` (default on) one of a bucket's
    /// size, taken from [`UPLOAD_POOL`] if one is there, and given to it at
    /// the reset.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if crate::perf_flags::upload_pool()
            && let Some((index, cap)) = upload_bucket(size)
        {
            let (buffer, data) = match UPLOAD_POOL.take(index, std::time::Instant::now()) {
                Some(entry) => (entry.buffer.0, entry.mapped as *mut u8),
                None => {
                    UPLOAD_POOL.stats[1].fetch_add(1, Ordering::Relaxed);
                    let (buffer, data) = host.upload_buffer(Pool::Upload, cap)?;
                    name(&buffer, || format!("list upload (pooled) {cap:#x}"));
                    (buffer, data)
                }
            };
            if !data.is_null() {
                self.deferred().hold_pooled_upload(buffer.clone(), data as usize, cap);
                return Some((buffer, data));
            }
            self.deferred().hold_upload(buffer.clone(), cap);
            return Some((buffer, data));
        }
        let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at(len, false, 256).map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds would
    /// change). The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(&self, len: u64) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, true, 256)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// Compact 16-byte aligned scratch allocation for raw `u32` table lists
    /// read through a whole-chunk `ByteAddressBuffer` SRV (`State::place`).
    /// Cuts scratch consumption for small 1–16 word table lists by up to 16×,
    /// keeping a command list's tables in one chunk and avoiding cross-chunk copies.
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_words(&self, words: usize) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(words as u64 * 4, true, 16)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// [`Self::scratch`]; with `place`, also the buffer, lent as
    /// [`Self::scratch_view`] says, and the offset in it.
    #[allow(clippy::type_complexity)]
    pub(super) fn scratch_at(&self, len: u64, place: bool, align: u64) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        // SAFETY: a buffer the list holds until its reset or release, which
        // a recording call that borrows the list does not see happen
        // ([`Self::scratch_view`]).
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        self.mark_dirty(DIRTY_SCRATCH);
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(align);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = scratch_buffer(host, len.next_multiple_of(256))?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer, len);
            return Some((place, gpu, data));
        }
        // Align `s.used` up to `align` when a 256-byte allocation follows a 16-byte one.
        let mut at = s.used.next_multiple_of(align);
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && at + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
            at = 0;
        }
        if s.current == s.chunks.len() {
            let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
            at = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        s.used = at + len;
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
        Some((place, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        self.budget_with_notes(
            cfg!(feature = "diagnostics") || tracing::enabled!(tracing::Level::DEBUG) || crate::culltrace::on(),
        )
    }

    pub(super) fn budget_with_notes(&self, notes: bool) -> Option<u64> {
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        // The clamp reads and updates this budget entirely on the GPU.
        // Only the per-frame debug reports consume the copy in mapped RAM.
        // Keep a list on its mapped path once it has started collecting notes.
        if let Some(card) = card
            && !notes
            && self.budget.get().is_none()
        {
            let mut deferred = self.deferred();
            if !deferred.budget_zeroed {
                deferred.budget_zeroed = true;
                drop(deferred);
                self.begin_card_budget(card);
            }
            // SAFETY: the card buffer lives for the lifetime of this list.
            return Some(unsafe { card.GetGPUVirtualAddress() });
        }
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(Pool::Bind, 256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                // Word 0: the budget the last run spent (with the card's
                // copy, as the list's end copied it here).
                let spent = u64::from(words.read_volatile());
                BUDGET_SPENT[0].fetch_max(spent, Ordering::Relaxed);
                if spent >= u64::from(crate::indirect::budget()) {
                    BUDGET_SPENT[1].fetch_add(1, Ordering::Relaxed);
                }
                for (k, note) in CLAMP_NOTES.iter().enumerate() {
                    note.fetch_add(u64::from(words.add(5 + k).read_volatile()), Ordering::Relaxed);
                }
                #[cfg(feature = "diagnostics")]
                {
                    GATHER_ASKED[0].fetch_max(u64::from(words.add(3).read_volatile()), Ordering::Relaxed);
                    GATHER_ASKED[1].fetch_add(u64::from(words.add(4).read_volatile()), Ordering::Relaxed);
                    // Words 7 through 9 check records executed as made (indirect::record_check).
                    let asked = &crate::indirect::EXEMPT_ASKED;
                    asked[0].fetch_add(u64::from(words.add(7).read_volatile()), Ordering::Relaxed);
                    asked[1].fetch_max(u64::from(words.add(8).read_volatile()), Ordering::Relaxed);
                    asked[2].fetch_max(u64::from(words.add(9).read_volatile()), Ordering::Relaxed);
                }
                for k in 0..crate::bubbles::BUDGET_WORDS {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.begin_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory, if the list can zero
    /// them itself (`WriteBufferImmediate`). The clamp charges them with
    /// atomics, at least two in a row for every clamp; in mapped memory on
    /// a card of its own each of them crosses the bus.
    ///
    /// Each list's is made at its first clamp, on the thread that records it,
    /// and stays with it: a piece of the heaps of chunks that stay
    /// (`crate::heaps`). A buffer of its own takes as much of the card's memory
    /// (64 KiB) and is an allocation of the graphics kernel's, which held the
    /// thread for up to 36 ms while playing. What the piece held before does
    /// not matter: the words are zeroed ahead of the first clamp
    /// ([`HostList::begin_card_budget`]), and only they are read.
    pub(super) fn make_card_budget(&self) -> Option<ID3D12Resource> {
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::CardTilesFixed,
            Pool::Bind,
            256,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(Pool::Bind, 256))?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// At the recording's first use of the card's copy of the budget: zeroed
    /// here ([`HostList::zero_card_budget`]), or, when the list's last
    /// submitted recording zeroed it at its close (`crate::bubbles`), left
    /// `COMMON` with nothing recorded: the first clamp's dispatch promotes
    /// it ([`HostList::budget_charged`]), and no barrier stands ahead of the
    /// list's first draw or dispatch.
    pub(super) fn begin_card_budget(&self, card: &ID3D12Resource) {
        let primed = self.card_budget_primed.load(Ordering::Relaxed);
        if crate::bubbles::zero_at_begin(crate::bubbles::budget_zero_at_close(), primed) {
            self.zero_card_budget(card);
            self.deferred().budget_state = crate::bubbles::STATE_UAV;
        } else {
            BUDGET_BEGINS_SKIPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// A clamp (or the diagnostics' record check) recorded a dispatch that
    /// writes the budget ([`HostList::budget`]): a primed card budget was
    /// promoted from `COMMON` to unordered access by it.
    pub(crate) fn budget_charged(&self) {
        let mut deferred = self.deferred();
        if deferred.budget_state != crate::bubbles::STATE_UAV {
            deferred.budget_state = crate::bubbles::STATE_UAV;
        }
    }

    /// The list's recording was submitted to `queue`, signalled at `fence`:
    /// whether its close left the card budget zeroed is what the next
    /// recording goes by ([`HostList::begin_card_budget`]).
    pub(super) fn card_budget_submitted(&self, queue: usize, fence: u64) {
        self.card_budget_primed.store(self.card_budget_zero_at_close.load(Ordering::Relaxed), Ordering::Relaxed);
        *self.card_budget_submission.lock().unwrap_or_else(|e| e.into_inner()) = Some((queue, fence));
    }

    /// Whether this recording used the card budget, so its submission
    /// decides what the next recording finds there.
    pub(super) fn card_budget_used(&self) -> bool {
        matches!(self.card_budget.get(), Some(Some(_))) && self.deferred().budget_zeroed
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    pub(super) fn zero_card_budget(&self, card: &ID3D12Resource) {
        self.flush_pending_barriers();
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = budget_immediate_zeros(at);
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget, return it to common for reuse. Only a list collecting
    /// diagnostics needs to stage the counters for the next submission.
    /// With `LARP_BUDGET_ZERO_AT_CLOSE` the words are zeroed here, behind the
    /// list's last clamp, so the next recording needs no zeroing at its start
    /// (`crate::bubbles`); a primed recording no clamp charged records
    /// nothing at all.
    pub(super) fn card_budget_out(&self) {
        let (zeroed, state) = {
            let deferred = self.deferred();
            (deferred.budget_zeroed, deferred.budget_state)
        };
        let Some(Some(card)) = self.card_budget.get() else {
            return;
        };
        let zero_at_close = crate::bubbles::budget_zero_at_close();
        let close = crate::bubbles::at_close(zeroed, state, zero_at_close);
        let primed = self.card_budget_primed.load(Ordering::Relaxed);
        self.card_budget_zero_at_close
            .store(crate::bubbles::leaves_zeroed(close, zero_at_close, primed), Ordering::Relaxed);
        let crate::bubbles::Close::Out { zero } = close else {
            return;
        };
        self.note_gpu_work();
        let mapped = match self.budget.get() {
            Some(Some((mapped, _))) => Some(mapped),
            _ => None,
        };
        let mut state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            if let Some(mapped) = mapped {
                self.list.ResourceBarrier(&[transition(card, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                state = D3D12_RESOURCE_STATE_COPY_SOURCE;
                // The budget spent too, for the frame line (`BUDGET_SPENT`).
                let size = (crate::bubbles::BUDGET_WORDS * size_of::<u32>()) as u64;
                self.list.CopyBufferRegion(mapped, 0, card, 0, size);
            }
            if zero && let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() {
                self.list.ResourceBarrier(&[transition(card, state, D3D12_RESOURCE_STATE_COPY_DEST)]);
                state = D3D12_RESOURCE_STATE_COPY_DEST;
                let zeros = budget_immediate_zeros(card.GetGPUVirtualAddress());
                list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
                BUDGET_CLOSE_ZEROS.fetch_add(1, Ordering::Relaxed);
            } else if zero {
                // No `WriteBufferImmediate`: the next recording zeroes at its start.
                self.card_budget_zero_at_close.store(false, Ordering::Relaxed);
            }
            self.list.ResourceBarrier(&[transition(card, state, D3D12_RESOURCE_STATE_COMMON)]);
        }
    }

    /// The bytes of the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]), none if it has none.
    pub(crate) fn indirect_bytes(&self) -> u64 {
        self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |(_, cap)| *cap)
    }

    /// For an idle list (its last submission finished): its indirect
    /// scratch buffer, taken out if it is larger than `keep_max` bytes, with
    /// its size. The caller drops it outside every pool lock; the next
    /// clamp makes one as large as it needs.
    pub(crate) fn take_oversized_indirect(&self, keep_max: u64) -> Option<(ID3D12Resource, u64)> {
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref()?.1 > keep_max { slot.take() } else { None }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
        // of it before the execution it is for fetches there.
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::Card,
            Pool::Bind,
            alloc,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(Pool::Bind, alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }

    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object, and counted.
    /// Whether this was the list's first such use of it.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        let mut d = self.deferred();
        if d.open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object)) {
            return false;
        }
        d.open_uses.push(object.clone());
        drop(d);
        #[cfg(feature = "diagnostics")]
        crate::bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether the list noted a use of
    /// `object` under an open write lock ([`HostList::note_open_use`]) not
    /// yet taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        self.deferred().open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object))
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        std::mem::take(&mut self.deferred().open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.load(Ordering::Relaxed))
    }

    /// Diagnostics (the repeat check): whether the list asked a refresh of
    /// `len` bytes at `address` of `shadow` since `refreshed` was last
    /// emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        self.deferred().refreshed.contains(&(std::sync::Arc::as_ptr(shadow) as usize, address, len))
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let lately = &self.held_lately[held_lately_set(copy)];
        let first = if lately.contains(copy) {
            false
        } else {
            let mut deferred = self.deferred();
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            lately.remember(copy);
            first
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        first
    }

    /// Diagnostics (the repeat check): whether the list holds `shadow`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.deferred().copies_held.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let mut deferred = self.deferred();
        // Once per list: a pipeline and its root signature are named at
        // every change of pipeline, and one hold keeps them.
        if !deferred.kept_ids.insert(object.as_raw() as usize) {
            return;
        }
        if is_resource(object) {
            deferred.kept_resources.extend(object.cast::<ID3D12Resource>());
        } else {
            deferred.kept.extend(object.cast::<windows::core::IUnknown>());
        }
    }

    /// Flushes a recording state's deduplicated COM holds into `deferred` under a
    /// single mutex acquisition, draining `kept` in place to keep its capacity.
    pub(crate) fn keep_batch(&self, kept: &mut Vec<crate::draw::KeptUnk>) {
        if kept.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        deferred.kept.reserve(kept.len());
        for crate::draw::KeptUnk(id, obj) in kept.drain(..) {
            if deferred.kept_ids.insert(id) {
                deferred.kept.push(obj);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, object: &impl Interface) -> bool {
        self.deferred().kept_ids.contains(&(object.as_raw() as usize))
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    pub(crate) fn first(&self, id: usize) -> bool {
        self.deferred().kept_ids.insert(id)
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> std::sync::MutexGuard<'_, crate::barriers::Marks> {
        self.barrier_marks.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        deferred.table_constants.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Runs `work` once this list's submission has signalled its queue's
    /// fence, with that fence value (the work it recorded completes there).
    pub(crate) fn after_signal(&self, work: impl FnOnce(QueueFence) + Send + 'static) {
        self.deferred().after_signal.push(Box::new(work));
    }

    /// Moves the list's after-signal work into `work`.
    pub(super) fn take_after_signal(&self, work: &mut Vec<AfterSignal>) {
        work.append(&mut self.deferred().after_signal);
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(&self, src: *const u8, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    /// Return the write boundary under the existing steps lock.
    pub(super) fn run_deferred(
        &self,
        batch: &mut Batch,
        mut ready: Option<&mut PreparedSteps>,
        list: usize,
        retired: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        let _zone = larp_tracy::zone!("steps of a list");
        #[cfg(feature = "diagnostics")]
        crate::texlevels::submitted(std::ptr::from_ref(self) as usize, started());
        let has_planned = PLANNED.with(|p| !p.borrow().is_empty());
        // The translator already batched every step in these runs. With
        // neither a close fill nor stale card state, skip both list locks.
        if !cfg!(feature = "diagnostics") && !has_planned && !larp_tracy::fine()
            && let Some(end) = ready.as_ref().and_then(|steps| steps.runs[list].refresh_only_end)
            && !self.has_dirty(DIRTY_CARD_DECLARED | DIRTY_CARD_CLOSED)
        {
            return end;
        }
        {
            let mut deferred = self.deferred();
            // Fills held for a close that did not come; with the check,
            // those done at the close against their sources now.
            deferred.at_close.run(false);
            #[cfg(feature = "diagnostics")]
            deferred.at_close.check();
            // Diagnostics: the constants read in the heap view, as a fill
            // done now would copy them.
            #[cfg(feature = "diagnostics")]
            deferred.heap_constants.take();
            // Diagnostics, with the fed heap's check: what the list reads in
            // the fed heap against what went up, before this submission's
            // copies are sent.
            #[cfg(feature = "diagnostics")]
            deferred.fed_reads.check();
        }
        // Diagnostics: the pass recorder's executions on the list get their
        // submission (`crate::passrec`).
        #[cfg(feature = "diagnostics")]
        crate::passrec::submitted(self);
        if self.has_dirty(DIRTY_CARD_DECLARED) {
            let mut declared = self.card_declared.lock().unwrap_or_else(|e| e.into_inner());
            retired.extend(declared.drain(..).map(|(shadow, _, _)| shadow));
        }
        if self.has_dirty(DIRTY_CARD_CLOSED) {
            let mut closed = self.card_closed.lock().unwrap_or_else(|e| e.into_inner());
            retired.extend(closed.drain(..).flat_map(|(shadow, _, _, from)| [shadow, from]));
        }
        let deferred = self.deferred();
        const STEP_PREFETCH_AHEAD: usize = 6;
        let steps = deferred.copies.as_slice();
        let mut pf_idx = 0usize;
        let mut pf_armed = 0usize;
        let prefetch_steps = |pf_idx: &mut usize, pf_armed: &mut usize, min_idx: usize| {
            *pf_idx = (*pf_idx).max(min_idx);
            while *pf_armed < STEP_PREFETCH_AHEAD && *pf_idx < steps.len() {
                match steps[*pf_idx] {
                    Step::Fill(_, src, len, _) | Step::HostRead(src, len, _) => {
                        crate::safecopy::prefetch_range(src as *const u8, len);
                        *pf_armed += 1;
                    }
                    _ => {}
                }
                *pf_idx += 1;
            }
        };
        prefetch_steps(&mut pf_idx, &mut pf_armed, 0);
        let mut fills = fill_runs().then(FillRun::default);
        let on_card =
            |step: &Step| PLANNED.with(|p| matches!(p.borrow().get(&(step as *const Step as usize)), Some(Planned::Fill(..))));
        for (step_idx, step) in steps.iter().enumerate() {
            if matches!(step, Step::Fill(..) | Step::HostRead(..)) {
                pf_armed = pf_armed.saturating_sub(1);
                prefetch_steps(&mut pf_idx, &mut pf_armed, step_idx + 1);
            }
            // The profiler's zone of the step, by kind (fine zones).
            let _zone = if larp_tracy::fine() {
                use larp_tracy::location as at;
                larp_tracy::Zone::at(match step {
                    Step::Copy(..) => at!("step: title buffer copy"),
                    Step::Fill(..) => at!("step: fill of upload memory"),
                    Step::Refresh(..) => at!("step: refresh"),
                    Step::Exact(..) => at!("step: exact refresh"),
                    Step::Run(_) => at!("step: work that may write title memory"),
                    Step::Host(_) | Step::HostRead(..) => at!("step: host work"),
                    Step::GpuWrite(..) => at!("step: shader writes declared"),
                })
            } else {
                larp_tracy::Zone::off()
            };
            if let Some(run) = &mut fills {
                match step {
                    &Step::Fill(dst, src, len, made) if !(has_planned && on_card(step)) => {
                        if run.copy(dst as *mut u8, src as *const u8, len, made) {
                            continue;
                        }
                    }
                    // Only noted below: the run goes on behind them.
                    Step::Refresh(..) | Step::Exact(..) if !has_planned => {}
                    _ => run.end(),
                }
            }
            // Timed only where it is counted (the CPU's copies, fills and
            // steps of ours): most steps are refreshes and shader-write
            // declarations, 14,000 a frame, and a clock read each was part
            // of a run's 2.3% of the submitting thread in the clock.
            let started = matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Run(_) | Step::Host(_) | Step::HostRead(..))
                .then(std::time::Instant::now);
            let since = || started.map_or(0, |s| s.elapsed().as_micros() as u64);
            let copied = match step {
                &Step::Copy(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, behind the flights ([`copy_late`]).
                    if has_planned
                        && let Some((source, dest, extra)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                            Some(Planned::Copy(a, b, _, _, extra)) => Some((a.clone(), b.clone(), extra.clone())),
                            _ => None,
                        })
                    {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        CARD_ORDER[0].fetch_add(1, Ordering::Relaxed);
                        CARD_ORDER[1].fetch_add(len as u64, Ordering::Relaxed);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                            CARD_ORDER[8].fetch_add(1, Ordering::Relaxed);
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    batch.title_written(ready.as_deref_mut());
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    len
                }
                &Step::Fill(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, in the list's prelude ([`fill_late`]).
                    if has_planned
                        && let Some((shadow, chunk, at, from)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                            Some(Planned::Fill(shadow, chunk, at, from, ..)) => Some((shadow.clone(), chunk.clone(), *at, *from)),
                            _ => None,
                        })
                    {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len, Ask::sized(Who::Fill, len as u64));
                        self.mark_dirty(DIRTY_CARD_FILLS);
                        self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).push((chunk, at, shadow, from, len as u64));
                        FILL_LATE[0].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[4].fetch_add(len as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    len
                }
                Step::Refresh(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    if has_planned {
                        PLANNED.with(|p| {
                            if let Some(Planned::Refresh(pieces)) = p.borrow().get(&(step as *const Step as usize)) {
                                for (source, a, b) in pieces {
                                    if let (Some(from), Some(to)) = (source.offset_in(*a as u64), shadow.offset_in(*a as u64)) {
                                        {
                                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                                            shadow.closing(*a, b - a);
                                        }
                                        self.mark_dirty(DIRTY_CARD_CLOSED);
                                        self.card_closed.lock().unwrap_or_else(|e| e.into_inner()).push((
                                            shadow.clone(),
                                            *a,
                                            b - a,
                                            source.clone(),
                                        ));
                                        batch.card_copies.push(CardCopy {
                                            src: source.clone(),
                                            from,
                                            dst: shadow.clone(),
                                            to,
                                            len: (b - a) as u64,
                                        });
                                        CARD_ORDER[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                                    }
                                }
                                CARD_ORDER[3].fetch_add(1, Ordering::Relaxed);
                                if !shadow.carded() {
                                    CARD_ORDER[9].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        });
                    }
                    if ready.is_none() {
                        batch.add(shadow, *address, *len, *ask);
                    }
                    continue;
                }
                Step::Exact(shadow, address, len, ask) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    if ready.is_none() {
                        batch.add_exact(shadow, *address, *len, *ask);
                    }
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written(ready.as_deref_mut());
                    }
                    let phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    work();
                    drop(phase);
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, since());
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    let pending = match &mut ready {
                        Some(steps) => steps.refreshes.before_write(),
                        None => batch.remove(shadow),
                    };
                    if let Some(pending) = pending {
                        debug_assert!(std::sync::Arc::ptr_eq(&pending.shadow, shadow));
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RefreshOne);
                        Batch::update::<false>(pending, &PREPARING[1]);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                    shadow.writing(*address, *len);
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(since(), Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        deferred.ends_at_write
    }
}
