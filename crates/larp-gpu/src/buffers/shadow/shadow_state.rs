//! `Shadow`: what a copy covers and who writes it.

use super::*;

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len).map(|at| self.base_offset() + at)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Bytes available from a title address, including owned padding for
    /// 256-byte views. Packed copies stop at their own slice boundary.
    pub(crate) fn room(&self, address: u64) -> u64 {
        let width = if self.owned { self.copy_capacity() } else { self.len };
        (self.start + width).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Stamps `used` at most once per frame to avoid bouncing the copy's cache
    /// line across parallel recording threads (e.g. 6-thread `heap_buffers_pass`).
    #[inline]
    pub(super) fn touch_used(&self, frame: u64) {
        touch_used_at(&self.used, frame, crate::host::moment);
    }

    /// An answer of [`find`] the bind path kept (`crate::draw`) is used again: a window's use is noted
    /// as [`loose`] notes each ask, so that [`let_go_idle`] lets it go only
    /// after the idle time from its last use.
    #[inline]
    pub(crate) fn used_again(&self) {
        if self.window || self.card.is_some() {
            self.touch_used(crate::frame::current());
        }
    }

    /// A use by `list` of `len` bytes at `address` of a copy it asked for
    /// already ([`Shadow::refresh`]) with nothing emptied since
    /// (`HostList::refresh_key`): the list holds the copy and brings it up
    /// to date, so what is left of the ask is the window's use noted
    /// ([`Shadow::used_again`]) and, for a buffer object's copy, the list's
    /// use of it while a write lock on it is open (a lock may open between
    /// two uses).
    pub(crate) fn used_by(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        self.place.asked(ask.who());
        self.used_again();
        if let Some(object) = &self.uploaded
            && object.lock_open()
            && list.note_open_use(object)
        {
            #[cfg(feature = "diagnostics")]
            crate::bufobj::rings::used(object, address, len, len.min(self.start + self.len - address), ask.who_words());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, len, ask);
    }

    /// Whether the copy is a window of memory in no known buffer.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn window(&self) -> bool {
        self.window
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        self.base_offset() + (address - self.start)
    }

    pub(crate) fn is_prefetched(&self) -> bool {
        self.prefetched.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn take_prefetch(&self) -> bool {
        claim_prefetch(&self.prefetched)
    }

    #[inline]
    pub(super) fn consume_prefetch(&self) {
        if self.take_prefetch() {
            crate::bufahead::used(self.len);
        }
    }

    pub(super) fn base_offset(&self) -> u64 {
        self.direct_slab.as_ref().map_or(0, |lease| lease.offset)
    }

    /// About how much host memory goes with the copy.
    pub(crate) fn held_bytes(&self) -> u64 {
        self.copy_capacity()
    }

    pub(super) fn copy_capacity(&self) -> u64 {
        self.direct_slab.as_ref().map_or_else(|| self.len.next_multiple_of(1 << 16), |lease| lease.alloc_len)
    }

    pub(super) fn direct_copy(start: u64, len: u64, slice: crate::directslab::DirectAlloc) -> Self {
        let mut copy = Self::new_with_tracking(slice.buffer, std::ptr::null_mut(), slice.gpu, start, len, false);
        copy.direct_slab = Some(slice.lease);
        copy
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset. `ask`: who asks,
    /// and what the title declared (diagnostics, `crate::askwhy`).
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: refresh asked");
        self.place.asked(ask.who());
        // The layer's card buffer: only held.
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize, ask);
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): whether
    /// [`Shadow::refresh`] of `len` bytes at `address` in `list` would push
    /// nothing now: the list asked it since its refreshes were last emptied,
    /// or holds this copy whose card buffer is the layer's.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        if self.owned {
            return list.holds_copy(self);
        }
        let len = len.min(self.start + self.len - address);
        list.refresh_asked(self, address as usize, len as usize)
    }

    /// Whether the copy's card buffer is the layer's own (memory the GPU
    /// owns, a buffer of pieces, and unlike [`Shadow::owned`] also a buffer
    /// object's copy and the fed heap): what a list needs of it is only
    /// that the list holds it ([`Shadow::owned_use`]).
    #[inline]
    pub(crate) fn only_held(&self) -> bool {
        self.owned
    }

    #[inline]
    pub(crate) fn has_uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// An ask of `list` for `asked` bytes at `address` (by `ask`) of a copy
    /// whose card buffer is the layer's ([`Shadow::only_held`]): nothing to
    /// bring up to date; the copy, and with it its buffer, lives until the
    /// list is reset, and the submission's plan counts it as read by the
    /// list (`HostList::hold_copy`, once per list). Whether this was the
    /// list's first hold of it. A buffer object's copy also notes the use
    /// if a write lock on the object is open now: a list's read of it under
    /// an open lock is asked here, or follows an ask in the same list made
    /// while that lock was open (`crate::bufobj::opened`).
    pub(crate) fn owned_use(self: &Arc<Self>, list: &HostList, address: u64, asked: u64, ask: crate::askwhy::Ask) -> bool {
        let first = list.hold_copy(self);
        self.note_owned_use(list, address, asked, ask);
        first
    }

    /// [`Shadow::owned_use`] for a list that already holds this copy (the
    /// heap pass holds it in its deferred batch, `crate::draw`): records
    /// the read outside the list's deferred lock (VODKA v0.7.7 976bcc1,
    /// GPL-3.0-or-later).
    #[inline]
    pub(crate) fn note_owned_use(&self, list: &HostList, address: u64, asked: u64, ask: crate::askwhy::Ask) {
        // A buffer object's copy: its truth is title memory, which is not
        // the GPU's. A list that uses it while a write lock on it is open is
        // noted (the open-lock count), and the first use of each list said
        // to the open-lock diagnostic of the two watched rings.
        if let Some(object) = &self.uploaded {
            if object.lock_open() && list.note_open_use(object) {
                #[cfg(feature = "diagnostics")]
                {
                    let len = asked.min(self.start + self.len - address);
                    crate::bufobj::rings::used(object, address, asked, len, ask.who_words());
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (address, asked, ask);
            return;
        }
        // The fed heap: its truth is title memory, not the GPU's. With the
        // feed's check the list notes the read, for its submission.
        if self.fed {
            #[cfg(feature = "diagnostics")]
            if crate::heapfeed::check_on() {
                let len = asked.min(self.start + self.len - address);
                list.fed_read(address, len, ask);
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            let len = asked.min(self.start + self.len - address);
            crate::regions::kept(address as usize, len as usize);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (address, asked);
    }

    /// Brings exactly `len` bytes at `address` up to date when `list` is
    /// submitted, copied whole from title memory with nothing asked of the
    /// guards or the write watch ([`Shadow::take_exact`]): a root view read
    /// by the engine's size (`crate::rootsize`). Keeps the copy alive until
    /// the list is reset.
    pub(crate) fn refresh_exact(self: &Arc<Self>, list: &HostList, address: u64, len: u64, ask: crate::askwhy::Ask) {
        let _zone = larp_tracy::zone_fine!("mirror: exact refresh asked");
        self.place.asked(ask.who());
        if self.owned {
            self.owned_use(list, address, len, ask);
            return;
        }
        let len = len.min(self.start + self.len - address);
        list.defer_exact(self, address as usize, len as usize, ask);
    }

    /// The host buffer's bytes and its creation flags: what every buffer
    /// view made on it is bounded and typed by. Asked of the host once, a
    /// call into it otherwise at every view.
    pub(crate) fn host_shape(&self) -> (u64, windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS) {
        *self.host_shape.get_or_init(|| {
            // SAFETY: a live buffer.
            let d = unsafe { self.buffer.GetDesc() };
            // Clamp descriptor slack to this allocation, never the next slice.
            let width = self.direct_slab.as_ref().map_or(d.Width, |lease| lease.offset + lease.alloc_len);
            (width, d.Flags)
        })
    }

    pub(super) fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        Shadow::new_with_tracking(buffer, data, gpu, start, len, true)
    }

    pub(super) fn new_with_tracking(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        track_pages: bool,
    ) -> Shadow {
        let (copied, verified) = if track_pages && len > 0 {
            let pages = ((start + len).div_ceil(PAGE as u64) - start / PAGE as u64) as usize;
            let chunks = pages.div_ceil(cold_skip::CHUNK_PAGES);
            (vec![0; pages], vec![0; chunks])
        } else {
            (Vec::new(), Vec::new())
        };
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        crate::again::made(crate::again::What::Copy(start, len), || format!("{len} bytes at {start:#x}"));
        Shadow {
            buffer,
            host_shape: std::sync::OnceLock::new(),
            data,
            gpu,
            start,
            len,
            _journal_pins: cold_skip::JournalPins::new(start as usize / PAGE, copied.len()),
            copied: Mutex::new(copied),
            verified: Mutex::new(verified),
            clean_spans: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            pending_pages: AtomicU64::new(0),
            before: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            seen: AtomicU64::new(u64::MAX),
            window: false,
            mapped: false,
            owned: false,
            taken: false,
            pieces: false,
            fed: false,
            lines: None,
            uploaded: None,
            object_direct: None,
            closing: Mutex::new(()),
            readback: None,
            held: Default::default(),
            slab: None,
            direct_slab: None,
            copy_slab: None,
            prefetched: AtomicBool::new(false),
            place: crate::cardmem::placeline::Mark::new(),
        }
    }

    /// The host copy object of a buffer of pieces (`crate::pieces`):
    /// `buffer` holds the pieces at addresses `[start, start + len)` (`start`
    /// on 64 KiB), and the copy is memory the GPU owns, as
    /// [`Shadow::owned_copy`]'s, with no page of it noted and not counted
    /// with the copies.
    pub(crate) fn pieces(buffer: ID3D12Resource, start: u64, len: u64) -> Shadow {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, std::ptr::null_mut(), gpu, start, 0);
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        shadow.len = len;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.pieces = true;
        shadow
    }

    /// Whether this is a buffer of pieces (`crate::pieces`).
    pub(crate) fn pieces_buffer(&self) -> bool {
        self.pieces
    }

    /// The host copy of `[start, start + len)`, memory the GPU owns
    /// (`crate::regions::owned`). Small taken buffers can use a zeroed
    /// slice of a mapped slab. Other standalone allocations round the
    /// copy up to 64 KiB and leave it unmapped. Shaped as a
    /// copy so that everything that binds, views or keeps one works on it
    /// unchanged; what copies does nothing ([`Shadow::refresh`],
    /// [`Shadow::gpu_writes`], [`Shadow::update`]).
    ///
    /// A buffer of the title's alias pool is placed in the pool's heap
    /// where its host copies share memory (`crate::poolheap`): its bytes
    /// are then another resource's outside its own passes, as on the
    /// console, and it is not zeroed. Another copy of 1 MiB or less is
    /// placed in a heap shared with other such copies, in a range never
    /// placed before or zeroed since its last buffer was destroyed
    /// (`crate::ownedslab`), so it is still zeroed.
    pub(super) fn owned_copy(start: u64, len: u64, window: bool) -> Option<Shadow> {
        let size = len.next_multiple_of(1 << 16);
        let taken = !window && crate::regions::in_taken(start as usize, len as usize);
        let readback = taken.then(|| crate::copyback::readbacks::of(start as usize, len as usize)).flatten();
        let place = if window { None } else { crate::poolheap::buffer_where(start as usize, size) };
        if taken && place.is_none()
            && let Some(slice) = crate::directslab::alloc(crate::directslab::PoolKind::Taken, len, readback.is_some())
        {
            let mut shadow = Self::direct_copy(start, len, slice);
            *shadow.watched.get_mut() = NOT_WATCHED;
            shadow.owned = true;
            shadow.taken = true;
            for counts in [&OWNED_LIVE[..], &TAKEN_LIVE[..]] {
                counts[0].fetch_add(1, Ordering::Relaxed);
                counts[1].fetch_add(shadow.copy_capacity(), Ordering::Relaxed);
            }
            return Some(shadow);
        }
        let pooled = place.and_then(|place| {
            let buffer = match &place {
                crate::poolheap::Where::Placed(heap, offset) => host()?
                    .owned_title_buffer(size, Some((heap, *offset)))
                    .filter(|buffer| crate::poolheap::hold(buffer, heap)),
                crate::poolheap::Where::Tiled(heap, tiles) => host()?
                    .owned_title_buffer_reserved(size)
                    .filter(|buffer| crate::poolheap::map(buffer, heap, tiles)),
            };
            if buffer.is_none() {
                crate::poolheap::refused();
            }
            buffer
        });
        // Else placed with other copies (`crate::ownedslab`), zeroed as a
        // committed buffer is.
        let mut slab = None;
        let pooled = pooled.or_else(|| {
            let (heap, offset, mut placed) = crate::ownedslab::place(size)?;
            let buffer = host()?
                .owned_title_buffer(size, Some((&heap, offset)))
                .filter(|buffer| crate::poolheap::hold(buffer, &heap))?;
            // The range goes back to the heap when the host destroys the
            // buffer, after every slot and list let go of it.
            placed.attach(&buffer);
            slab = Some(placed);
            Some(buffer)
        });
        let buffer = match pooled {
            Some(buffer) => buffer,
            None => host()?.owned_title_buffer(size, None)?,
        };
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}, the GPU's"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.owned = true;
        shadow.slab = slab;
        shadow.taken = taken;
        OWNED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        OWNED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        if window {
            OWNED_LIVE[2].fetch_add(1, Ordering::Relaxed);
        }
        if shadow.taken {
            TAKEN_LIVE[0].fetch_add(1, Ordering::Relaxed);
            TAKEN_LIVE[1].fetch_add(size, Ordering::Relaxed);
            shadow.readback = readback;
        }
        tracing::trace!(
            start = format_args!("{start:#x}"),
            len,
            window,
            "host copy: of memory the GPU owns, made in the card's memory"
        );
        Some(shadow)
    }

    /// Whether the memory is the GPU's (`crate::regions::owned`): the
    /// copy is the only holder of its bytes, in the card's memory. Not a
    /// buffer object's copy ([`Shadow::uploaded_copy`]) nor the fed heap
    /// ([`Shadow::fed_copy`]): they have that shape, but title memory holds
    /// their bytes too, and the layer's readers read them there.
    pub(crate) fn owned(&self) -> bool {
        self.owned && self.uploaded.is_none() && !self.fed
    }

    /// The title's graphics heap fed (`crate::heapfeed`): a buffer in the
    /// card's memory of the heap's title buffer's size on 64 KiB, made
    /// zeroed, that no CPU maps, placed over a host heap of its own
    /// ([`Shadow::on_element`] places more in it). Shaped as [`Shadow::owned_copy`]'s, so that
    /// everything that binds, views or keeps a copy works on it unchanged:
    /// nothing refreshes it, guards it, compares it or copies it back
    /// ([`Shadow::refresh`], [`Shadow::gpu_writes`], [`Shadow::update`]);
    /// its bytes go up from title memory through the feed. Not counted with
    /// the copies of memory the GPU owns.
    pub(super) fn fed_copy(start: u64, len: u64) -> Option<Shadow> {
        let size = len.next_multiple_of(LINE_BYTES);
        let lead = FED_LEAD_LINES * LINE_BYTES;
        let heap_bytes = lead.checked_add(size)?;
        let host = host()?;
        // `LARP_HEAP_DIRECT=1` (opt-in, default off): in card memory the CPU
        // maps, announcements written in place (`crate::heapfeed`); else, or
        // where that cannot be had, the card's own memory fed through the
        // copy queue.
        let mapped = crate::heapfeed::direct_wanted()
            .then(|| host.uav_buffer_in_mapped_heap(crate::hostmem::Pool::FedHeap, lead, size))
            .flatten();
        let (buffer, heap, mapped) = match mapped {
            Some((buffer, heap, data)) => (buffer, heap, data as usize),
            None => {
                let (buffer, heap) = host.uav_buffer_in_heap(crate::hostmem::Pool::FedHeap, lead, size)?;
                (buffer, heap, 0)
            }
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.fed = true;
        shadow.lines = Some(Lines { heap, lead, bytes: heap_bytes, made: Mutex::new(Vec::new()), mapped });
        Some(shadow)
    }

    /// The fed heap's bytes as the CPU maps them, when they are in card
    /// memory the CPU maps ([`Shadow::fed_copy`], `LARP_HEAP_DIRECT`).
    pub(crate) fn fed_mapping(&self) -> Option<*mut u8> {
        self.lines.as_ref().map(|l| l.mapped).filter(|&m| m != 0).map(|m| m as *mut u8)
    }

    /// Whether the copy's bytes can be had in a buffer on another element
    /// grid ([`Shadow::on_element`]): the fed heap.
    pub(crate) fn has_grids(&self) -> bool {
        self.lines.is_some()
    }

    /// Whether a descriptor slot shows this copy that keeps the buffer
    /// `buffer` (its COM pointer) and of it the slab slice `slice`
    /// (`crate::directslab::DirectLease::key`): the copy's own buffer, or
    /// one with its bytes on another element grid ([`Shadow::on_element`]).
    pub(crate) fn shown_by(&self, buffer: usize, slice: Option<usize>) -> bool {
        use windows::core::Interface;
        if self.buffer.as_raw() as usize == buffer {
            return self.direct_slab.as_ref().map(crate::directslab::DirectLease::key) == slice;
        }
        self.lines.as_ref().is_some_and(|lines| {
            let made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
            made.iter().any(|(_, alias)| alias.as_raw() as usize == buffer)
        })
    }

    /// A host buffer showing the copy's bytes in which title address
    /// `address` lies a whole number of `element`s from the buffer's first
    /// byte: the buffer, the offset of `address` in it, and its bytes.
    /// `None` if the copy has no such buffer.
    ///
    /// A host typed buffer view begins a whole number of elements into its
    /// buffer (`FirstElement`); the console's begins at any address on 4
    /// bytes. The title's views of 12-byte elements (R32G32B32: the entity
    /// boxes `CS_ShadowTileClassify` reads, which the title puts on a
    /// transient page on 16 bytes each frame) are so on an element of the
    /// copy's buffer one time in three, and the other two the view read
    /// nothing. A buffer placed in the same host heap 64 KiB further moves
    /// the grid by 65,536 mod 12 = 4 bytes, so a buffer from the heap's 0th,
    /// 1st or 2nd line has such a view on an element.
    ///
    /// The fed heap's copy is placed over a heap of the layer's for this
    /// ([`Shadow::fed_copy`]), and a loose window over a heap of its own
    /// ([`window_mirror`]): the buffers from its later lines take no
    /// memory and show the copy's bytes, which
    /// reach the card through the copy's own buffer alone (the feed's
    /// copies, in submissions of their own ahead of the lists'; shaders'
    /// writes). No aliasing barrier is recorded between a list's write
    /// through the copy's buffer and its read of the same bytes through
    /// one of these, which D3D12 asks for of overlapping placed resources
    /// within one submission: the host is taken to read a buffer's bytes
    /// where they lie.
    ///
    /// The copy's buffer stands two lines into its heap (PR #302), so a
    /// view in its first 128 KiB starts from a lead line below it, which no
    /// write reaches (zeroes, never read: the view starts past them). Loose
    /// windows carry a heap of their own with the same lead lines
    /// ([`window_mirror`], issue #266). Any other copy without
    /// one is a buffer of its own with no heap to place in: its views off
    /// its elements are left null. Unordered views off an element are not
    /// made here at all (`crate::descriptor::host` `buffer_uav`).
    pub(crate) fn on_element(&self, address: u64, element: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let lines = self.lines.as_ref()?;
        let offset = address.checked_sub(self.start)?;
        let (from, at, bytes) = element_grid_line(lines.lead, lines.bytes, offset, element)?;
        let mut made = lines.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buffer) = made.iter().find(|m| m.0 == from) {
            return Some((buffer.1.clone(), at, bytes));
        }
        let buffer = host()?.uav_buffer_from(&lines.heap, from, bytes)?;
        crate::host::name(&buffer, || {
            format!("the title's graphics heap fed in the card's memory from {from:#x}, for typed views on an element")
        });
        tracing::debug!(
            "fed graphics heap: a buffer of {} MB placed at {from:#x} of its host heap of {} MB for typed buffer views of \
             {element}-byte elements on its element grid",
            bytes >> 20,
            lines.bytes >> 20
        );
        made.push((from, buffer.clone()));
        Some((buffer, at, bytes))
    }

    /// Whether this is the fed heap ([`Shadow::fed_copy`]).
    pub(crate) fn fed(&self) -> bool {
        self.fed
    }

    /// Whether what shaders write stays in the host buffer with nothing to
    /// declare, compare or copy back: the fed heap (its card buffer holds
    /// the card's writes alone).
    pub(crate) fn writes_stay(&self) -> bool {
        self.fed
    }

    /// The readback object this is the copy of (`crate::copyback`).
    pub(crate) fn readback(&self) -> Option<&Arc<crate::copyback::readbacks::Readback>> {
        self.readback.as_ref()
    }

    /// Whether this is the copy of a buffer object of `crate::bufobj`'s
    /// class ([`Shadow::uploaded_copy`]).
    pub(crate) fn uploaded(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Diagnostics (the bind path's repeat check, `crate::draw`): the buffer
    /// object this is the copy of.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn object(&self) -> Option<&Arc<crate::bufobj::Object>> {
        self.uploaded.as_ref()
    }

    /// The copy of the buffer object `object` (`crate::bufobj`): as
    /// [`Shadow::owned_copy`]'s, a zeroed allocation in card memory,
    /// optionally CPU-mapped and shared with other objects. Counted
    /// apart from the copies of memory the GPU owns.
    pub(super) fn uploaded_copy(object: Arc<crate::bufobj::Object>) -> Option<Shadow> {
        let (start, len) = (object.start as u64, object.len as u64);
        let size = len.next_multiple_of(1 << 16);
        // `LARP_OBJECT_DIRECT` (default on): in card memory the CPU
        // maps, written in place at first use and closes ([`objdirect`]); else, or where it
        // cannot be made, as before.
        let mapped = crate::bufobj::direct_wanted();
        // A small one is a slice of a slab the CPU maps whole, written in
        // place all the same. Its own buffer is 64 KiB of the card's memory
        // for a few KiB, and two calls into the kernel, one at a time across
        // the threads of a heap pass (75 ms for 26,000 slots after a load).
        if (!mapped || crate::bufobj::slab_wanted()) && len <= crate::directslab::MAX_SLICE
            && let Some(slice) = crate::directslab::alloc(
                crate::directslab::PoolKind::Uploaded, len,
                crate::copyback::readbacks::of(start as usize, len as usize).is_some(),
            )
        {
            let map = slice.data;
            let mut shadow = Self::direct_copy(start, len, slice);
            *shadow.watched.get_mut() = NOT_WATCHED;
            shadow.owned = true;
            shadow.uploaded = Some(object);
            shadow.object_direct = mapped.then(|| Box::new(objdirect::Direct::new(map)));
            OBJECT_COPIES[0].fetch_add(1, Ordering::Relaxed);
            UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
            UPLOADED_LIVE[1].fetch_add(shadow.copy_capacity(), Ordering::Relaxed);
            return Some(shadow);
        }
        OBJECT_COPIES[1].fetch_add(1, Ordering::Relaxed);
        OBJECT_COPIES[2].fetch_add(len, Ordering::Relaxed);
        OBJECT_COPIES[3].fetch_add(u64::from(len <= crate::directslab::MAX_SLICE), Ordering::Relaxed);
        let direct = if mapped { uploaded_buffer(host()?, size) } else { None };
        let (buffer, object_direct, slab) = match direct {
            Some((buffer, map)) => (buffer, Some(Box::new(objdirect::Direct::new(map))), None),
            None => match crate::ownedslab::shadow_buffer(size, false) {
                Some((buffer, placed)) => (buffer, None, Some(placed)),
                None => (host()?.uav_buffer(crate::hostmem::Pool::Copies, size)?, None, None),
            },
        };
        crate::host::name(&buffer, || format!("buffer object {start:#x}+{len:#x}, uploaded"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new_with_tracking(buffer, std::ptr::null_mut(), gpu, start, len, false);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.owned = true;
        shadow.uploaded = Some(object);
        shadow.object_direct = object_direct;
        shadow.slab = slab;
        UPLOADED_LIVE[0].fetch_add(1, Ordering::Relaxed);
        UPLOADED_LIVE[1].fetch_add(size, Ordering::Relaxed);
        Some(shadow)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    pub(super) fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, address.saturating_add(len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (once per byte across pending ranges);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = larp_tracy::zone_fine!("mirror: shader writes declared");
        self.place.wrote();
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it, as any copy it uses.
        if self.fed {
            list.hold_copy(self);
            return;
        }
        let len = len.min(self.left(address));
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            disown(self);
            list.hold_copy(self);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.owned {
            disown(self);
            if self.pieces {
                crate::pieces::gpu_written(address, len);
            }
            list.hold_copy(self);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission: a card copy of a flight writes `[address, address +
    /// len)` of this copy from another copy's bytes (`crate::host`'s
    /// refreshes done on the card, its `Closed` ranges). As [`Shadow::writing`]
    /// for refreshes (they leave the range alone until the flight lands)
    /// and for the flights' counts, but with no snapshot: nothing of such a
    /// range is put back into title memory, and the title's bytes are not
    /// put in beside it either ([`Shadow::merge_under_writes`]: the card
    /// copy would write over them).
    ///
    /// Five runs: these ranges were declared with `writing`, and in
    /// windows mapped in the card's memory ([`WINDOW_MAPPED_MOST`]) its
    /// snapshot read them over the bus, write-combined:
    /// under 1 MB a frame took the snapshots from 2.3 ms (a run that had no
    /// such ranges) to 26-120 ms, 62% of the submitting thread (a run's
    /// profile: `copy_jobs` in `take_snapshots`, the loads of the copy).
    pub(crate) fn closing(&self, address: usize, len: usize) {
        if self.owned || len == 0 {
            return;
        }
        let range = (address, address.saturating_add(len));
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.declare(range, PREPARED.load(Ordering::Relaxed), true, self.card.is_some()) {
            self.publish_pages(range);
        }
    }

    /// Only changed under pending's lock, so this needs no atomic RMW.
    pub(super) fn publish_pages(&self, range: Span) {
        let pages = self.pending_pages.load(Ordering::Relaxed);
        let updated = pages | page_mask(range);
        if pages != updated {
            self.pending_pages.store(updated, Ordering::Release);
        }
    }

    pub(super) fn may_overlap(&self, from: usize, to: usize) -> bool {
        let pages = self.pending_pages.load(Ordering::Acquire);
        pages != 0 && pages & page_mask((from, to)) != 0
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.owned || len == 0 {
            return;
        }
        if self.mapped {
            MAPPED[3].fetch_add(1, Ordering::Relaxed);
        }
        let range = (address, address.saturating_add(len));
        let number = PREPARED.load(Ordering::Relaxed);
        let mut pending = locked(&self.pending, 2);
        #[cfg(feature = "diagnostics")]
        {
            SNAP_STATS[0].fetch_add(1, Ordering::Relaxed);
            SNAP_STATS[1].fetch_add(pending.list.len() as u64, Ordering::Relaxed);
            SNAP_STATS[11].fetch_add(pending.flights.len() as u64, Ordering::Relaxed);
        }
        if !pending.declare(range, number, false, self.card.is_some()) {
            return;
        }
        self.publish_pages(range);
        // Card-side ranges are compared on the card. For a host copy
        // queue only bytes no earlier declaration has already captured.
        if self.card.is_some() {
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        let start = self.start as usize;
        let mut at = pending.snapshot;
        let mut taken = 0;
        SNAPS.with_borrow_mut(|snaps| {
            pending.cover((start + from, start + to), |(a, b)| {
                if at == 0 {
                    at = self.snapshot_address();
                }
                let offset = a - start;
                snaps.push((self.data as usize + offset, at + offset, b - a));
                taken += b - a;
            });
        });
        if taken == 0 {
            return;
        }
        #[cfg(feature = "diagnostics")]
        {
            SNAP_STATS[10].fetch_add(taken as u64, Ordering::Relaxed);
            if pending.snapshot != 0 {
                SNAP_STATS[12].fetch_add(1, Ordering::Relaxed);
            }
        }
        pending.snapshot = at;
        pending.last_noted = number;
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        if self.mapped {
            mapped_read(0, taken);
        }
    }

    /// Called under pending's lock once per allocation. The relay can
    /// update bytes under before's lock but cannot move the allocation.
    /// Only copy_back_done can detach it, under both locks in this order.
    pub(super) fn snapshot_address(&self) -> usize {
        let mut before = locked(&self.before, 4);
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), 7);
        before.get_or_insert_with(|| {
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[6].fetch_add(1, Ordering::Relaxed);
            pooled(self.len as usize)
        }).as_mut_ptr() as usize
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). So not the
    /// title's bytes either, as they were read a moment before: only the
    /// runs of bytes the GPU changed are stored ([`merge_piece`],
    /// [`store_runs`]). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`]. `found` is the pieces of the range that
    /// differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Vec<(usize, usize)>) -> usize {
        let _zone = larp_tracy::zone!("what shaders wrote: copy back");
        // (Memory the GPU owns has no declared ranges to put back.)
        if self.owned {
            return 0;
        }
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
        // The parallel comparison already proved there is nothing to merge.
        if found.is_empty() || from >= to {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let start = self.start as usize;
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: title memory read only where the GPU wrote.
            let differing = found;
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // The pieces' guards opened together.
            self.opening(differing.iter().copied());
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let mut title = Scratch::take(&MERGE_BYTES);
            let mut runs = Scratch::take(&MERGE_RUNS);
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some(first) = back_piece(host, old, &mut title, &mut runs, read) else {
                    continue;
                };
                // Only the runs the GPU changed ([`merge_piece`]). The last
                // landing of the range: a run not stored stays in the copy
                // alone, as where title memory is not there to read.
                written += store_runs(start + at + first, &title, &runs, &mut Vec::new());
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    pub(super) fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// The relay: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// The relay, for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, those
    /// bytes only ([`merge_piece`]), and the stretch from the first to the
    /// last of them into the snapshot, so that the next flight's merge
    /// finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.owned || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            let (id, start) = (self.id, self.start as usize);
            race(4, || format!("copy {id}: merge of {:#x}+{n:#x} found no snapshot", start + at));
            return 0;
        };
        if self.mapped {
            mapped_read(3, n);
        }
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            let id = self.id;
            race(5, || format!("copy {id}: merge of {:#x}+{n:#x} left, title memory not there", start + at));
            return 0;
        }
        let mut runs = Scratch::take(&MERGE_RUNS);
        merge_piece(now, held, title, 0, &mut runs);
        // The snapshot takes the card's bytes only where they reached title
        // memory ([`take_stored`]), as it does not where it could not be read.
        let mut failed = Vec::new();
        let stored = store_runs(start + at, title, &runs, &mut failed);
        take_stored(held, now, 0, &failed);
        stored
    }

    /// After [`Shadow::copy_back_with`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// Several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Pending`]).
    pub(crate) fn copy_back_done(&self, ranges: &[Span]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pages) = pending.done(ranges) else { return };
        self.pending_pages.store(pages, Ordering::Release);
        if !pending.list.is_empty() || pending.snapshot == 0 {
            return;
        }
        // A snapshot with jobs still outstanding must never enter the pool.
        // Check the submitting thread's completion, not its TLS job list.
        if pending.last_noted > SNAP_TAKEN.load(Ordering::Acquire) {
            let (id, start) = (self.id, self.start);
            race(2, || format!("copy {id} at {start:#x}: released before snapshots finished"));
            return;
        }
        pending.snapshot = 0;
        let bytes = self.before.lock().unwrap_or_else(|e| e.into_inner()).take();
        drop(pending);
        if let Some(bytes) = bytes {
            give_back(bytes);
        }
    }

    /// Whether `range` (address, end) is among the ranges shaders may be
    /// writing ([`Shadow::writing`], [`Shadow::closing`]) not yet done.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, range: (usize, usize)) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).flights.contains_key(&range)
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.pending_pages.load(Ordering::Acquire) != 0
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind, and why: a range shaders may be writing holds a
    /// page the title wrote since the copy last took it. The answer comes
    /// from the write-watch journal alone, as the submission's one asking
    /// left it (`crate::watch::asked_any`); where the journal cannot say it is
    /// yes. A page the copy never took whole counts as written if the title
    /// ever wrote it. Why: 0 the memory
    /// is not write-watched, 1 the submission's asking did not cover the
    /// range (view memory that is guarded and not write-watched), 2 the
    /// journal has a page there that the title wrote since the copy took
    /// it (whole 64 KiB pages: the title may have written other bytes of
    /// the page than the declared ones).
    pub(crate) fn stale_why(&self, address: usize, len: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        let busy = self.busy(from, to);
        if busy.is_empty() {
            return None;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return Some(0);
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().find_map(|(a, e)| match crate::watch::asked_any(a, e, |page, write| {
            page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at)
        }) {
            Some(true) => Some(2),
            Some(false) => None,
            None => Some(1),
        })
    }

    /// Where [`Shadow::stale_why`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        // Memory the GPU owns: the title's bytes are never put in.
        if from >= to || self.owned || !self.may_overlap(from, to) {
            return false;
        }
        // Not the closed ranges ([`Shadow::closing`]): a card copy of a
        // flight writes them over whatever is put in now, and the step
        // that reads them is itself done on the card behind it.
        let busy: Runs = {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            pending.list
                .iter()
                .filter(|&&(a, e)| a < to && e > from && !pending.flights[&(a, e)].closed)
                .map(|&(a, e)| (a.max(from), e.min(to)))
                .collect()
        };
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            MERGE_SETTLES[0].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let base = start / PAGE;
        let mut title = Scratch::take(&MERGE_BYTES);
        let mut runs = Scratch::take(&MERGE_RUNS);
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of one run's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let mut written = Scratch::take(&WATCH_SCRATCH);
            let Some(now) = crate::watch::writes_into(a, e, &mut written) else {
                MERGE_SETTLES[1].fetch_add(1, Ordering::Relaxed);
                return true;
            };
            {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                written.retain(|&(page, write)| {
                    page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at)
                });
            }
            for &(page, _) in written.iter() {
                let (lo, hi) = ((page * PAGE).max(a), ((page + 1) * PAGE).min(e));
                if lo >= hi {
                    continue;
                }
                let n = hi - lo;
                // Grow on the first stale page, outside the reference lock.
                if title.len() < n {
                    title.resize(n, 0);
                }
                let title = &mut title[..n];
                runs.clear();
                // The lock of the copy's reference (the snapshot, or the
                // CPU's side of a copy in the card's memory), from before
                // title memory is read until the title's bytes are in: with
                // the copy-back on its own thread (the module's notes) that thread
                // puts what the card wrote into title memory and into the
                // reference under the same lock, and a page read before
                // such a merge and compared after it would take the card's
                // bytes for the title's.
                let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
                // A page that is not there is left as it is, and looked at
                // again next time.
                if !crate::host::read_into(lo as *const u8, title) {
                    continue;
                }
                MERGED[0].fetch_add(1, Ordering::Relaxed);
                let at = lo - start;
                if let Some(card) = &self.card {
                    // SAFETY: inside the mapping of the copy's CPU side,
                    // which only the submitting thread writes.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                    runs.extend(changed_runs(title, held).take(runs_left.saturating_add(1)));
                    if runs.len() > *runs_left {
                        MERGE_SETTLES[3].fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    *runs_left -= runs.len();
                    // Publish this page under one dirty lock. The relay
                    // takes before, dirty and sent in the same order.
                    if !runs.is_empty() {
                        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                        let mut bytes = 0;
                        for &(r, m) in runs.iter() {
                            held[r..r + m].copy_from_slice(&title[r..r + m]);
                            append_dirty(&mut dirty, at + r, at + r + m);
                            bytes += m;
                        }
                        card.has_dirty.store(true, Ordering::Release);
                        CARD_ANY_DIRTY.store(true, Ordering::Release);
                        drop(dirty);
                        MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        MERGED[2].fetch_add(bytes as u64, Ordering::Relaxed);
                    }
                } else {
                    let Some(snapshot) = before.as_mut() else {
                        MERGE_SETTLES[2].fetch_add(1, Ordering::Relaxed);
                        return true;
                    };
                    // SAFETY: the snapshot's allocation holds the copy's
                    // bytes at the copy's offsets (`writing`), and these
                    // are in a declared range.
                    let held = unsafe { std::slice::from_raw_parts_mut(snapshot.as_mut_ptr().add(at), n) };
                    runs.extend(changed_runs(title, held));
                    for &(r, m) in runs.iter() {
                        // SAFETY: inside the copy's mapping. The card may be
                        // writing the copy beside these bytes; they are
                        // written here and nothing around them.
                        unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                        MERGED[1].fetch_add(1, Ordering::Relaxed);
                        MERGED[2].fetch_add(m as u64, Ordering::Relaxed);
                    }
                }
                drop(before);
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if (page * PAGE).max(start) >= a && ((page + 1) * PAGE).min(end) <= e {
                    let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
        }
        false
    }
}
