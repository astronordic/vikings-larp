//! `Host`: lists made and copies sent.

use super::*;

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mesh = mesh_shader_support(&self.device).unwrap_or(false);
            tracing::info!(supported = mesh, "host device: mesh shaders");
            mesh
        })
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// A new list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.counted_list(true, false)
    }

    /// A new list for either graphics (`compute = false`) or compute (`compute = true`).
    #[track_caller]
    pub(crate) fn new_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(true, compute)
    }

    /// A new list, closed and on no allocator, as one given back is
    /// ([`HostList::release`]): [`HostList::reset`] opens it. For either
    /// graphics (`compute = false`) or compute (`compute = true`).
    #[track_caller]
    pub(crate) fn new_closed_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        self.counted_list(false, compute)
    }

    #[track_caller]
    pub(super) fn counted_list(&self, open: bool, compute: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(open, compute);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    pub(super) fn own_pair(&self) -> Option<Prelude> {
        Self::own_pair_for(&self.device, D3D12_COMMAND_LIST_TYPE_DIRECT)
    }

    #[track_caller]
    pub(super) fn own_pair_for(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    pub(super) fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        crate::made::at(if kind == crate::allocators::COPY { "copy list" } else { "list" }, 0);
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's copy-back,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    pub(super) fn copy_back_list(&self, compute: bool) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(crate::queues::allocator_kind(compute))
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    pub(super) fn make_list(&self, open: bool, compute: bool) -> windows::core::Result<HostList> {
        let _zone = larp_tracy::zone!("host list made");
        let kind = crate::queues::allocator_kind(compute);
        let is_compute = kind == crate::allocators::COMPUTE;
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(kind, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(kind, &self.device)?)
        };
        {
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            Ok(HostList {
                list,
                list7,
                compute: is_compute,
                deferred: Mutex::default(),
                held_lately: std::array::from_fn(|_| HeldSet::default()),
                used_lately: std::array::from_fn(|_| UsedSet::default()),
                scratch: Mutex::default(),
                named: Mutex::default(),
                entries: Mutex::default(),
                away: Mutex::default(),
                twins: Mutex::default(),
                pass_state: std::sync::atomic::AtomicBool::new(false),
                uses_changed: std::sync::atomic::AtomicU64::new(0),
                texture_writes: std::sync::atomic::AtomicU64::new(0),
                behind: OnceLock::new(),
                leases: Mutex::new([lease, None]),
                pipelines: Mutex::default(),
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                card_budget_zero_at_close: std::sync::atomic::AtomicBool::new(false),
                card_budget_primed: std::sync::atomic::AtomicBool::new(false),
                card_budget_submission: Mutex::new(None),
                indirect_args: Mutex::default(),
                card_constants: Mutex::default(),
                card_reads: Mutex::default(),
                rt_read: std::sync::atomic::AtomicBool::new(false),
                rt_write: std::sync::atomic::AtomicBool::new(false),
                repeat: std::sync::atomic::AtomicU8::new(0),
                card_fills: Mutex::default(),
                card_declared: Mutex::default(),
                card_closed: Mutex::default(),
                id: std::sync::atomic::AtomicU64::new(fresh_id()),
                refresh_epoch: std::sync::atomic::AtomicU64::new(0),
                indirect_epoch: std::sync::atomic::AtomicU64::new(0),
                split_record: std::sync::atomic::AtomicU64::new(0),
                gpu_work: std::sync::atomic::AtomicU8::new(GPU_EMPTY),
                synced_twin: Mutex::new(TwinSyncTracker::default()),
                due: Mutex::default(),
                any_due: std::sync::atomic::AtomicBool::new(false),
                twin_ledger: Mutex::default(),
                barrier_batches: Mutex::default(),
                has_pending_barriers: std::sync::atomic::AtomicBool::new(false),
                pending_barriers: Mutex::default(),
                close_state: Mutex::new(if open { closing::State::Open } else { closing::State::Closed }),
                dirty: std::sync::atomic::AtomicU16::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                zones: crate::cardzones::OnList::default(),
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                barrier_marks: Mutex::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<CardClock> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        if !card_clock_enabled() {
            return None;
        }
        let clock = CLOCK.get_or_init(|| CardClock {
            host: self.fences.clone(),
            state: Mutex::new(ClockState::new()),
            sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
            waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
        });
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("larp-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_watch(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                let name = format!("larp-card-clock-{}-held", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_held(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    pub(super) fn small_list(&self) -> Option<Small> {
        self.small_list_for(false)
    }

    pub(super) fn small_list_for(&self, compute: bool) -> Option<Small> {
        let kind = crate::queues::allocator_kind(compute);
        let is_compute = kind == crate::allocators::COMPUTE;
        let finished = FINISHED.load(Ordering::Acquire);
        let (leases, kept) = {
            let pool_lock = if is_compute { &SMALL_COMPUTE_LISTS } else { &SMALL_LISTS };
            let mut pool = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            let leases = completed_leases(pool.iter_mut().map(|(n, lease, ..)| (*n, lease)), finished);
            let kept = pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i));
            (leases, kept)
        };
        release_submit_leases(leases);
        let list = match kept {
            Some((_, _, list, held)) => {
                drop(held);
                list
            },
            None => self.closed_list(kind)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(kind, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// Records contiguous maintenance before the next title list or fence,
    /// on the preceding title recording if it still belongs to this group.
    pub(super) fn flush_prelude(
        &self,
        queue: usize,
        number: u64,
        prelude: &mut Vec<PreludeWork<CardFill>>,
        tail: Option<&HostList>,
        lists: &mut Vec<Option<ID3D12CommandList>>,
    ) -> bool {
        if prelude.is_empty() {
            return false;
        }
        if let Some(title) = tail {
            let name = if matches!(prelude.as_slice(), [PreludeWork::TitleBarriers(_)]) {
                "layer: title's barriers"
            } else {
                "layer: submission maintenance"
            };
            // One mark for the entire appended sequence.
            crate::cardzones::own(title, name);
            Self::record_prelude(&title.list, prelude, Some(&title.list7));
            APPENDED.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.open_prelude(queue, prelude).close(number, lists);
        true
    }

    pub(super) fn open_prelude(&self, queue: usize, prelude: &mut Vec<PreludeWork<CardFill>>) -> SubmissionTail<'static> {
        let compute = queue == crate::queues::COMPUTE && crate::queues::async_compute();
        let Some(small) = self.small_list_for(compute) else {
            fail(format_args!("no host list for the submission prelude"));
        };
        Self::record_prelude(&small.1, prelude, None);
        SubmissionTail::Prelude(compute, small)
    }

    pub(super) fn record_prelude(
        list: &ID3D12GraphicsCommandList,
        prelude: &mut Vec<PreludeWork<CardFill>>,
        title: Option<&ID3D12GraphicsCommandList7>,
    ) {
        let standalone = (title.is_none() && prelude.iter().any(|work| !matches!(work, PreludeWork::Fills(_))))
            .then(|| list.cast().unwrap_or_else(|e| fail(format_args!("no host barrier interface ({e})"))));
        let list7 = title.or(standalone.as_ref());
        for work in prelude.drain(..) {
            if title.is_none() {
                let name = match &work {
                    PreludeWork::Sync => "layer: title's waits for earlier work, recorded again",
                    PreludeWork::TitleBarriers(_) => "layer: title's barriers",
                    PreludeWork::Fills(_) => "layer: preludes",
                };
                crate::cardzones::layer(list, false, name);
            }
            match work {
                PreludeWork::Sync => crate::barriers::sync_on(list7.expect("barrier interface for a repeated wait")),
                PreludeWork::TitleBarriers(batches) => {
                    let list7 = list7.expect("barrier interface for title barriers");
                    crate::barriers::record_batches(list7, &batches);
                }
                PreludeWork::Fills(fills) => {
                    // Adjacent fills use separate scratch allocations. Order
                    // their sources once and transition each scratch buffer
                    // once, after all its copies.
                    let mut chunks: FastSet<usize> = FastSet::default();
                    let mut read = Vec::new();
                    // SAFETY: the title lists keep the source and scratch
                    // buffers alive through the submission.
                    unsafe {
                        // Issue #206: `D3D12_RESOURCE_STATE_GENERIC_READ` includes
                        // `INDEX_BUFFER` and `PIXEL_SHADER_RESOURCE`, which are illegal on
                        // `D3D12_COMMAND_LIST_TYPE_COMPUTE` lists (`DXGI_ERROR_INVALID_CALL`).
                        let read_state = if list.GetType()
                            == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
                        {
                            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                                | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                                | D3D12_RESOURCE_STATE_COPY_SOURCE
                        } else {
                            D3D12_RESOURCE_STATE_GENERIC_READ
                        };
                        order_uav_inputs(list, fills.iter().map(|(_, _, shadow, _, _)| &shadow.buffer));
                        for (chunk, at, shadow, from, len) in fills {
                            list.CopyBufferRegion(&chunk, at, &shadow.buffer, from, len);
                            if chunks.insert(chunk.as_raw() as usize) {
                                read.push(transition(&chunk, D3D12_RESOURCE_STATE_COPY_DEST, read_state));
                            }
                        }
                        list.ResourceBarrier(&read);
                    }
                }
            }
            if title.is_none() {
                crate::cardzones::layer_close(list);
            }
        }
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// With `LARP_PRELUDE_UPLOADS` they go ahead of the submission's lists
    /// in its own call instead ([`Host::uploads_ahead`]).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    pub(super) fn small_send(&self, number: u64, mut coalesce: Option<&mut PreludeSends>, batch: &mut CopyBatch) {
        let _zone = larp_tracy::zone!("small_send");
        let owned = if crate::shadow::owned_sends_waiting() { crate::shadow::owned_sends(number) } else { Vec::new() };
        if owned.is_empty() {
            return;
        }
        // The common drain has no readbacks. Retain the original upload
        // vector and preserve both classes' insertion order.
        let mut up = owned;
        let owned = up.extract_if(.., |send| send.copy.readback().is_some()).collect();
        // Flush any pending alias-pool tile mappings on the graphics queue
        // ahead of uploads into newly created tiled alias-pool buffers
        // (`shadow::owned_copy`), and order the copy queue behind `tiles_fence`
        // so it never writes into unmapped or still-in-flight aliased tiles.
        // The copy batch now stays open across phases (VODKA v0.7.7 G2).
        // Separate owned drains can overwrite the same bytes, and a vendor
        // mapping-after-copy policy must see earlier tiled writes on the
        // copy queue before new alias-pool mappings go out.
        if batch.needs_tiles_wait && self.tiles_after_copies() {
            // The mappings below must find these copies sent.
            batch.flush(self, number);
        }
        crate::poolheap::send(self);
        if !up.is_empty() {
            let mut copies: smallvec::SmallVec<[_; 16]> = up
                .iter()
                .map(|send| CopyUp {
                    class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
                    to: &send.copy.buffer,
                    from: &send.upload,
                    offset: send.offset,
                    at: send.at(),
                    len: send.len,
                })
                .collect();
            if coalesce.as_deref().is_some_and(|prelude| prelude.leads) {
                // A destination is taken or not for good, so the uploads
                // into each keep their order whichever way the others go.
                let ahead: smallvec::SmallVec<[_; 16]>;
                (ahead, copies) = copies.into_iter().partition(|copy| self.upload_list_takes(copy.to));
                if !self.uploads_ahead(upload_prelude::PreludeList::Uploads, &ahead, coalesce.as_deref_mut()) {
                    copies.extend(ahead);
                }
            }
            if !copies.is_empty() {
                if batch.contains(CopyClass::Object) || batch.contains(CopyClass::Taken) {
                    batch.phase(self, number);
                }
                batch.record(self, &copies, true);
            }
            drop(copies);
            // Until this submission has finished (it is counted started),
            // whose queue runs behind the copies: the copies they go into,
            // and the upload buffers of their own (an arena's piece is kept
            // by its arena until then).
            for send in up {
                if send.own_buffer() {
                    retire(send.upload);
                }
                retire(send.copy);
            }
        }
        self.readback_up_send(number, owned, coalesce);
    }

    /// For immediate sends layer_close snapshots the waits. Coalesced
    /// layers instead join the residency gate when the batch is submitted.
    pub(super) fn close_graphics_layer(&self, list: &ID3D12GraphicsCommandList, ahead: bool) {
        if ahead {
            crate::residency::gate(&self.queues[crate::queues::GRAPHICS], Some(crate::queues::GRAPHICS));
        }
        crate::cardzones::layer_close(list);
    }

    pub(super) fn upload_list(&self, batch: Option<&mut PreludeSends>) -> Option<Small> {
        batch.and_then(|b| b.open.take()).or_else(|| self.small_list())
    }

    /// Close each profiling interval even when the native list stays open.
    /// The next helper begins only after this one's final transitions.
    pub(super) fn finish_upload(&self, number: u64, small: Small, batch: Option<&mut PreludeSends>) {
        let list = &small.1;
        self.close_graphics_layer(list, batch.is_none());
        if let Some(batch) = batch {
            crate::cardzones::layer_prepend(list, crate::queues::GRAPHICS);
            debug_assert!(batch.open.is_none() && batch.lists.is_empty());
            batch.open = Some(small);
        } else {
            // SAFETY: our DIRECT recording and lease, kept until number lands.
            unsafe {
                crate::submitzones::host(|| {
                    if let Err(e) = list.Close() {
                        fail(format_args!("the immediate graphics upload list did not close ({e})"));
                    }
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some((**list).clone())]);
                });
            }
            keep_small(number, small, Vec::new());
        }
    }

    pub(super) fn readback_up_send(&self, number: u64, owned: Vec<crate::shadow::OwnedSend>, mut coalesce: Option<&mut PreludeSends>) {
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| {
            owned
                .iter()
                .any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize))
        });
        let Some((lease, list)) = self.upload_list(coalesce.as_deref_mut()) else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        let ahead = coalesce.is_none();
        crate::cardzones::layer(&list, ahead, "layer: readback objects' bytes up");
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        unsafe {
            // What shaders of submissions before wrote, first.
            order_uav_inputs(&list, owned.iter().map(|send| &send.copy.buffer));
            // In the order they were made: a later one holds later bytes.
            for send in &owned {
                list.CopyBufferRegion(&send.copy.buffer, send.at(), &send.upload, send.offset, send.len);
            }
            if !ahead {
                // Coalesced into the submission's `ExecuteCommandLists` batch:
                // transition back to `COMMON` explicitly so subsequent lists
                // in the same batch observe the copied bytes (no submit-end decay).
                let mut seen = std::collections::HashSet::with_capacity(owned.len());
                let to_common: Vec<D3D12_RESOURCE_BARRIER> = owned
                    .iter()
                    .filter(|send| seen.insert(send.copy.buffer.as_raw() as usize))
                    .map(|send| {
                        transition(&send.copy.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)
                    })
                    .collect();
                if !to_common.is_empty() {
                    list.ResourceBarrier(&to_common);
                }
            }
        }
        self.finish_upload(number, (lease, list), coalesce.as_deref_mut());
        for send in owned {
            // Until this submission has finished (it is counted started);
            // an arena's piece is kept by its arena until then.
            if send.own_buffer() {
                retire(send.upload);
            }
            if let Some(batch) = &mut coalesce {
                batch.held.push(send.copy);
            } else {
                retire(send.copy);
            }
        }
    }

    /// Drains the fed heap during preparation and again before recording the
    /// queue dependencies. Keep the ordering of the two drains even when one
    /// scatters on graphics and the other uploads on the copy queue.
    pub(super) fn heap_send(
        &self,
        submitted: &mut SubmissionGuard<'_>,
        number: u64,
        mut prelude: Option<&mut PreludeSends>,
        batch: &mut CopyBatch,
    ) {
        // The relay can still be handling readbacks after the GPU is
        // finished. Under the submission lock the latest signals cover
        // every prior submission. Never wait, and fail closed on removal.
        // Only queried when opt-in `LARP_HEAP_RECOVER` is active.
        let idle = || {
            if !crate::heapfeed::heap_recover_enabled() {
                return false;
            }
            let unsignalled = COPIES_UNSIGNALLED.load(Ordering::Relaxed) || self.sends_made.load(Ordering::Relaxed);
            let queues = self.fences.iter().zip(&self.signalled)
                .chain(std::iter::once((&self.copy_fence, &self.copy_sent)));
            crate::heapfeed::heap_idle(unsignalled, queues.map(|(fence, signal)| {
                let target = signal.load(Ordering::Acquire);
                // SAFETY: these are this host's live queue fences.
                (target, unsafe { fence.GetCompletedValue() })
            }))
        };
        crate::heapfeed::send(number, idle, |copies| {
            if self.heap_scatter_send(submitted, number, copies, prelude.as_deref_mut(), batch) {
                return;
            }
            // Behind the scatter of an earlier drain: the uploads' lists go
            // ahead of the helpers', and the copy queue beside them.
            if let Some(sends) = prelude.as_deref_mut()
                && sends.heap_scatter.is_some()
            {
                batch.flush(self, number);
                self.flush_prelude_sends(submitted, sends);
            }
            if prelude.as_deref().is_some_and(|sends| sends.leads)
                && copies.first().is_some_and(|copy| self.upload_list_takes(copy.to))
                && self.uploads_ahead(upload_prelude::PreludeList::Uploads, copies, prelude)
            {
                return;
            }
            if let Some(scatter) = HEAP_SCATTER.get().and_then(Option::as_ref) {
                scatter.before_heap_copy(self);
            }
            // Separate drains can overwrite the same bytes. Preserve their
            // execution boundary and share the final signal.
            if batch.contains(CopyClass::Heap) {
                batch.phase(self, number);
            }
            batch.record(self, copies, false);
        });
    }

    /// Keeps the surviving, disjoint bytes from the normal copy plan and
    /// groups them by upload buffer for the compute shader. Unsupported
    /// ranges and unavailable GPU resources use the regular copy queue.
    pub(super) fn heap_scatter_send(
        &self,
        submitted: &mut SubmissionGuard<'_>,
        number: u64,
        copies: &[CopyUp<&ID3D12Resource>],
        mut prelude: Option<&mut PreludeSends>,
        batch: &mut CopyBatch,
    ) -> bool {
        if copies.len() < 64 || !heap_scatter_on() {
            return false;
        }
        let dst = copies[0].to;
        if copies.iter().any(|copy| {
            !matches!(copy.class, CopyClass::Heap)
                || copy.to != dst
                || copy.len == 0
                || (copy.at | copy.offset | copy.len) & 3 != 0
                || copy.at.saturating_add(copy.len) > u64::from(u32::MAX)
                || copy.offset.saturating_add(copy.len) > u64::from(u32::MAX)
        }) {
            return false;
        }
        let Some(scatter) = HEAP_SCATTER.get_or_init(|| HeapScatter::init(self)).as_ref() else {
            return false;
        };
        let _zone = larp_tracy::zone!("heap scatter upload");
        const CHUNK_BYTES: u64 = 16 * 1024;
        let upload = |index: usize| copies[index].upload();
        let plan = copy_stream::prepare(copies.len(), upload);
        let mut sources = FastMap::default();
        let mut groups: Vec<(&ID3D12Resource, Vec<ScatterEntry>)> = Vec::new();
        let mut sent_copies = 0;
        let mut sent_bytes = 0;
        plan.emit(upload, |index, at, offset, len| {
            let source = copies[index].from;
            let group = *sources.entry(source.as_raw() as usize).or_insert_with(|| {
                let group = groups.len();
                groups.push((source, Vec::new()));
                group
            });
            let entries = &mut groups[group].1;
            let mut done = 0;
            while done < len {
                let chunk = (len - done).min(CHUNK_BYTES);
                entries.push(ScatterEntry {
                    src_off: (offset + done) as u32,
                    dst_off: (at + done) as u32,
                    len_dw: (chunk / 4) as u32,
                    _pad: 0,
                });
                done += chunk;
            }
            sent_copies += 1;
            sent_bytes += len;
        });
        let entries_len: usize = groups.iter().map(|(_, entries)| entries.len()).sum();
        if entries_len == 0 || entries_len > MAX_SCATTER_ENTRIES {
            return false;
        }
        let need_bytes = (entries_len * std::mem::size_of::<ScatterEntry>()) as u64;
        let Some((entries_va, data)) = scatter.acquire(self, number, need_bytes, &mut submitted.scatter) else {
            return false;
        };
        let Some((lease, list)) = self.upload_list(prelude.as_deref_mut()) else {
            return false;
        };
        let ahead = prelude.is_none();
        self.graphics_send(crate::queues::SEND_COPIES, |_| true);
        if ahead {
            batch.flush(self, number);
            self.behind_copies(crate::queues::GRAPHICS);
        }
        crate::cardzones::layer(&list, ahead, "layer: heap scatter upload");
        // SAFETY: both the staging sources and the mapped entry area live
        // until this submission finishes. The plan provides disjoint writes.
        unsafe {
            crate::submitzones::host(|| {
                list.ResourceBarrier(&[transition(
                    dst, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )]);
                list.SetComputeRootSignature(&scatter.root);
                list.SetPipelineState(&scatter.pso);
                list.SetComputeRootShaderResourceView(1, entries_va);
                list.SetComputeRootUnorderedAccessView(3, dst.GetGPUVirtualAddress());
                let mut entry = 0;
                for (source, entries) in &groups {
                    let end = entry + entries.len();
                    let (base, count) = checked_scatter_range(entry, end).expect("validated scatter entry count");
                    std::ptr::copy_nonoverlapping(entries.as_ptr(), data.cast::<ScatterEntry>().add(entry), entries.len());
                    list.SetComputeRootShaderResourceView(2, source.GetGPUVirtualAddress());
                    let mut dispatched = 0;
                    while dispatched < count {
                        let chunk = (count - dispatched).min(65_535);
                        let constants = [base + dispatched, base + count];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(chunk, 1, 1);
                        dispatched += chunk;
                    }
                    entry = end;
                }
                list.ResourceBarrier(&[transition(
                    dst, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
                )]);
                if !ahead {
                    // Later lists in this batch may read through a typed
                    // alias placed over the fed heap at another alignment:
                    // an aliasing barrier scoped to the heap's buffer.
                    list.ResourceBarrier(&[scatter_alias_barrier(dst)]);
                }
            });
        }
        self.finish_upload(number, (lease, list), prelude.as_deref_mut());
        if let Some(batch) = prelude {
            batch.heap_scatter = Some(scatter);
        } else {
            // A real graphics host-fence mark for copy-queue fallback.
            let mark = self.signal(submitted, crate::queues::GRAPHICS)
                .unwrap_or_else(|e| fail(format_args!("heap scatter signal failed ({e})")));
            scatter.sent_graphics_fence.fetch_max(mark, Ordering::Release);
            self.card_sent_at(crate::queues::GRAPHICS, mark);
        }
        COPY_COUNTS[2 * CopyClass::Heap as usize].fetch_add(sent_copies, Ordering::Relaxed);
        COPY_COUNTS[2 * CopyClass::Heap as usize + 1].fetch_add(sent_bytes, Ordering::Relaxed);
        true
    }

    /// A list of the copy queue's for [`Host::copy_send`], open on one of
    /// this thread's copy allocators: one whose submission has finished, or
    /// a new one. [`keep_copy`] keeps it once it is closed and sent.
    pub(crate) fn copy_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let (leases, kept) = {
            let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            let leases = completed_leases(pool.iter_mut().map(|(n, lease, _)| (*n, lease)), finished);
            let kept = pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i).2);
            (leases, kept)
        };
        release_submit_leases(leases);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::COPY)?,
        };
        match crate::submitzones::host(|| crate::allocators::open(crate::allocators::COPY, &list)) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "copy queue: no list");
                None
            }
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copies back on their way from the card's memory have reached `value`
    /// of their `fence`, signalled already (`crate::copyback::staged`).
    pub(crate) fn behind_staged(&self, queue: usize, fence: &ID3D12Fence, value: u64) {
        // SAFETY: our queue and fence.
        if let Err(e) = unsafe { self.queues[queue].Wait(fence, value) } {
            fail(format_args!("a host queue could not be told to wait for the copies back ({e})"));
        }
        crate::cardzones::behind(queue, crate::cardzones::WAIT_OTHER);
    }

    /// Submission `number`'s lists were sent to host queue `queue`, `fence`
    /// signalled behind them: its copies back in the card's memory are sent
    /// on. The value of their own fence the submission has run at.
    pub(super) fn send_staged(&self, batch: crate::copyback::staged::Batch, queue: usize, fence: u64, number: u64) -> u64 {
        match crate::submitzones::host(|| batch.send(&self.fences[queue], fence)) {
            Ok((value, list)) => {
                keep_copy(number, list);
                value
            }
            Err(e) => fail(format_args!("copies back could not be sent on from the card's memory ({e})")),
        }
    }

    /// Ahead of submission `number`'s lists, under the submission lock:
    /// `copies` go to the copy queue in one list. For each destination byte
    /// only the last upload wins ([`copy_spans`]), so the list has disjoint
    /// writes. Separate sends keep their execution boundaries and order.
    /// Submission preparation signals the copy queue's fence once behind
    /// uploads of all classes ([`Host::signal_copies`]). The lists
    /// are used again once submission `number` has finished; what they read
    /// and write (the upload buffers and the destinations) is the caller's
    /// to keep until then.
    #[cfg(test)]
    pub(crate) fn copy_send<R: std::borrow::Borrow<ID3D12Resource>>(&self, number: u64, copies: &[CopyUp<R>]) {
        let mut batch = CopyBatch::new();
        batch.record(self, copies, false);
        batch.flush(self, number);
    }

    /// Signals [`Host::copy_fence`] once behind any unsignalled copy-queue
    /// work so [`Host::copy_queue`] can advance and signal concurrently with
    /// CPU submission preparation. Called under the submission lock, as
    /// [`Host::copy_send`] is.
    pub(super) fn signal_copies(&self) {
        // Both writers and readers hold the submission lock. Most calls
        // (including behind_copies after a publish) have nothing to signal.
        if COPIES_UNSIGNALLED.load(Ordering::Relaxed) {
            COPIES_UNSIGNALLED.store(false, Ordering::Relaxed);
            let value = self.copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our queue and its fence.
            if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, value) } {
                fail(format_args!("the copy queue's fence could not be signalled ({e})"));
            }
            self.copy_sent.store(value, Ordering::Release);
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far ([`Host::copy_send`]):
    /// the copy queue's fence signalled behind what it was sent since its
    /// last signal, and a wait on the queue for that value, unless the
    /// queue was told to wait for that much before or the fence has reached
    /// it. Counted ([`COPY_WAITS`]) where the queue was not behind it yet.
    /// Called under the submission lock, as [`Host::copy_send`] is; taken
    /// under the lock of [`Host::copy_waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the copies.
    pub(super) fn behind_copies(&self, queue: usize) {
        self.signal_copies();
        let value = self.copy_sent.load(Ordering::Acquire);
        let mut waited = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if value <= waited.covered[queue] {
            return;
        }
        waited.covered[queue] = value;
        COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.copy_fence.GetCompletedValue() } >= value || self.copies_land_first(queue, value) {
            return;
        }
        // SAFETY: our queue and the copy queue's fence, at a value whose
        // signal is on the copy queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, value) } {
            fail(format_args!("a host queue could not be told to wait for the copy queue ({e})"));
        }
        COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
        crate::cardzones::behind(queue, crate::cardzones::WAIT_COPY);
    }

    /// `LARP_COPY_WAIT_SPIN_US` (0: never): whether the copy queue reached
    /// `value` within that many microseconds, watched while `queue` still has
    /// work sent before to run. A wait on a queue ends the batch of lists the
    /// card reads ahead in, so the card stands for some tens of microseconds
    /// at each even where the copies landed long before it came to it, and
    /// the copies of one submission take about as long to land as the
    /// submission takes to prepare. While the queue is busy the card loses
    /// nothing to the watching; once it runs out of work this gives up, and
    /// the wait goes on the queue as before.
    pub(super) fn copies_land_first(&self, queue: usize, value: u64) -> bool {
        static MOST: OnceLock<std::time::Duration> = OnceLock::new();
        let most = *MOST.get_or_init(|| {
            let us = std::env::var("LARP_COPY_WAIT_SPIN_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(2000);
            std::time::Duration::from_micros(us)
        });
        if most.is_zero()
            || queue != crate::queues::GRAPHICS
            || !crate::abtest::pick("LARP_COPY_WAIT_SPIN_US", true)
        {
            return false;
        }
        let sent = self.signalled[queue].load(Ordering::Acquire);
        let started = std::time::Instant::now();
        let landed = loop {
            // SAFETY: plain queries of our fences.
            let (copies, card) = unsafe { (self.copy_fence.GetCompletedValue(), self.fences[queue].GetCompletedValue()) };
            if copies >= value {
                break true;
            }
            if card >= sent || started.elapsed() >= most {
                break false;
            }
            for _ in 0..16 {
                std::hint::spin_loop();
            }
        };
        COPY_WAITS[2].fetch_add(u64::from(landed), Ordering::Relaxed);
        COPY_WAITS[3].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        landed
    }

    /// Ahead of submission `number`'s lists and of everything else of it:
    /// the pieces' bytes waiting to go up (`crate::pieces`), on the copy
    /// queue, as the title's pager puts its page mappings on a copy queue of
    /// its own that nothing orders against its other queues. Every host
    /// submission from this one on goes behind them
    /// ([`Host::behind_copies`]).
    ///
    /// A piece's memory is a chunk of a reserved buffer, mapped on the
    /// graphics queue (`crate::sparse`): the mappings of every chunk taken
    /// so far go out first here, which holds those of every copy taken (a
    /// piece takes its chunks before its bytes are queued), and the copy
    /// queue goes behind them ([`Host::copies_behind_tiles`]).
    ///
    /// With `LARP_PRELUDE_UPLOADS` they go ahead of the lists in the
    /// submission's own call instead ([`Host::uploads_ahead`]): the mappings
    /// are on the graphics queue by then, the list runs there behind them
    /// and the lists that read the pieces behind it. A mapping taken out
    /// between the recording and the call is none of these copies', whose
    /// chunks are held until the submission has finished
    /// (`crate::pieces::take`).
    pub(super) fn pieces_send(&self, number: u64, prelude: Option<&mut PreludeSends>, batch: &mut CopyBatch) {
        let _zone = larp_tracy::zone!("pieces_send");
        let copies = crate::pieces::take();
        if copies.is_empty() {
            return;
        }
        // Sparse updates may unmap tiles. Publish any earlier tiled writes
        // before such a mapping can ask to wait for them (VODKA v0.7.7 G2).
        if batch.needs_tiles_wait {
            batch.publish(self, number);
        }
        crate::sparse::send(self);
        // (Reserved or whole, a list can take a piece's buffer where its
        // mappings need not follow the copies.)
        if self.tiles_after_copies() || !self.uploads_ahead(upload_prelude::PreludeList::Pieces, &copies, prelude) {
            batch.record(self, &copies, true);
        }
        crate::pieces::sent(&copies);
        // Until this submission has finished (it is counted started), whose
        // queue runs behind the copies: the upload memory, and the buffer
        // written (a piece's own buffer is let go when its piece's release
        // has settled, which can be before the copy has run).
        for c in copies {
            retire(c.from);
            retire(c.to);
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry.
    pub(super) fn texture_send(&self, number: u64, mut coalesce: Option<&mut PreludeSends>) {
        let _zone = larp_tracy::zone!("texture_send");
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        self.mips_send(number, coalesce.as_deref_mut());
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained, coalesce);
        }
        let due = crate::texevents::due();
        if !due.is_empty() {
            let _zone = larp_tracy::zone!("texture events: held slots made");
            let began = std::time::Instant::now();
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        // Title slots left unmade while their texture was still paging in
        // (`crate::residency::settle` timed out): made now that it is
        // resident, instead of staying null until the title rewrites them.
        if crate::descriptor::host::paging_slots_waiting() {
            crate::descriptor::host::retry_paging_slots();
        }
        // The room async paging is admitted under (`crate::residency`),
        // read lock-free by the threads that create textures.
        crate::residency::note_room(crate::cardmem::figures());
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            // (A slot shows only a texture that was made.)
            if let Some(texture) = hosted.made()
                && crate::descriptor::unmake_shown(handle, texture)
            {
                crate::slotfree::nulled(
                    handle,
                    false,
                    || "a released texture of the registry".to_string(),
                    || "by the end of a linger".to_string(),
                );
                crate::texevents::nulled();
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued.
    pub(super) fn texture_drain(&self, number: u64, mut drained: crate::texevents::Drained, mut coalesce: Option<&mut PreludeSends>) {
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger`).
        for (handle, hosted) in std::mem::take(&mut drained.unbind) {
            crate::texevents::linger(handle, hosted, number);
        }
        let finding = larp_tracy::zone!("texture events: the uploads' textures made or waited for");
        // Each texture moves once to the copy state and once out of it.
        // A texture with no host copy has no work to record.
        let mut seen = FastSet::default();
        let textures: Vec<_> = drained.uploads.iter()
            .map(|u| &*u.hosted)
            .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
            .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
            .collect();
        // Those with no copy to record yet, and those a drain before left so.
        let unfilled = drained.unfilled();
        let first: Vec<u64> = drained.uploads.iter().filter(|u| u.hosted.unfilled()).map(|u| u.address).collect();
        drop(finding);
        let recording = larp_tracy::zone!("texture events: the uploads recorded");
        if !textures.is_empty() {
            let read = crate::texevents::shader_read();
            let Some((lease, list)) = self.upload_list(coalesce.as_deref_mut()) else {
                fail(format_args!("no host list for the texture events' uploads"));
            };
            let ahead = coalesce.is_none();
            crate::cardzones::layer(&list, ahead, "layer: texture uploads");
            let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter(|(h, _)| h.ready())
                .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
                .collect();
            // A texture a slot already exposes may be sampled by async
            // compute while its first upload lands: order behind compute
            // as `mips_send` does (`mip_needs_wait`), even when this drain
            // moves no texture into the copy state.
            self.texture_upload(
                crate::queues::SEND_EVENT_TEXTURES,
                upload_conflicts(!to_copy.is_empty(), textures.iter().map(|(h, _)| h.exposed())),
            );
            let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read)).collect();
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held by the drain until then),
            // footprints inside them.
            unsafe {
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for upload in &drained.uploads {
                    let Some((buffer, copies)) = upload.copies() else { continue };
                    let Some(texture) = upload.hosted.made() else { continue };
                    for (subresource, footprint) in copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                if !to_read.is_empty() {
                    list.ResourceBarrier(&to_read);
                }
            }
            self.finish_upload(number, (lease, list), coalesce);
            for (h, _) in &textures {
                if unfilled.iter().any(|(_, u)| std::ptr::eq(&**u, *h)) {
                    h.drained();
                } else {
                    h.set_sent(number);
                }
            }
            crate::texevents::filled(first);
        }
        // Until this submission has finished (it is counted started).
        // Each arena buffer once: uploads share them (larpcity/larp#5399).
        retire_unique_upload_buffers(
            drained.uploads.into_iter().filter_map(|upload| upload.buffer()),
        );
        drop(recording);
        let _zone = larp_tracy::zone!("texture events: written slots made");
        // Before the submission's lists, which would read what they show.
        for handle in crate::texevents::slots_unfilled(&unfilled) {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
        }
        for handle in drained.mirrors {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
        }
        // (`LARP_FILLED_LEVELS`) Slots whose texture's first level with bytes changed.
        for handle in drained.remakes {
            crate::descriptor::remake(handle, crate::descriptor::host::By::Drain);
        }
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it).
    pub(super) fn mips_send(&self, number: u64, mut coalesce: Option<&mut PreludeSends>) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        let _zone = larp_tracy::zone!("mips: the handles' copies");
        let finding = larp_tracy::zone!("mips: the copies' textures made or waited for");
        crate::mips::prepare_burst(&ops);
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
            changed: bool,
        }
        // Keep the Arc pointer identity used by the batch index (larpcity #4404).
        fn find(
            seen: &mut Vec<Seen>,
            seen_idx: &mut FastMap<usize, usize>,
            hosted: &std::sync::Arc<Hosted>,
        ) -> Option<usize> {
            mip_texture_slot(
                seen,
                seen_idx,
                std::sync::Arc::as_ptr(hosted) as usize,
                |s| std::sync::Arc::as_ptr(&s.hosted) as usize,
                || {
                    let texture = hosted.texture(crate::texevents::Maker::Drain)?.clone();
                    let state = if hosted.ready() {
                        hosted.rest()
                    } else {
                        D3D12_RESOURCE_STATE_COPY_DEST
                    };
                    Some(Seen {
                        hosted: hosted.clone(),
                        texture,
                        state,
                        changed: false,
                    })
                },
            )
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            if mip_transition_needed(seen[i].state, state) {
                seen[i].changed = true;
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        let mut seen: Vec<Seen> = Vec::new();
        let mut seen_idx: FastMap<usize, usize> = FastMap::default();
        let mut shows = Vec::new();
        let mut buffers = Vec::new();
        let mut gpu_holds = Vec::new();
        // Pre-resolve every op's texture index once in O(1) so wave-batched
        // barriers can run without re-hashing or re-allocating.
        #[derive(Clone, Copy)]
        enum ResolvedOp<'a> {
            Upload { op_idx: usize, into: usize },
            GpuUpload { prepared: &'a crate::detile_gpu::Prepared, subresource: u32, into: usize },
            Copy { op_idx: usize, from: usize, into: usize },
        }
        let mut resolved: Vec<ResolvedOp> = Vec::with_capacity(ops.len());
        for (op_idx, op) in ops.iter().enumerate() {
            match op {
                Op::Upload { into, buffer, .. } => {
                    buffers.push(buffer.clone());
                    if let Some(i) = find(&mut seen, &mut seen_idx, into) {
                        resolved.push(ResolvedOp::Upload { op_idx, into: i });
                    }
                }
                Op::GpuUpload { into, prepared, subresource } => {
                    buffers.push(prepared.raw.clone());
                    gpu_holds.push((prepared.output.clone(), prepared.scratch_hold()));
                    if let Some(i) = find(&mut seen, &mut seen_idx, into) {
                        resolved.push(ResolvedOp::GpuUpload { prepared, subresource: *subresource, into: i });
                    }
                }
                Op::Copy { from, into, .. } => {
                    if let (Some(f), Some(i)) = (
                        find(&mut seen, &mut seen_idx, from),
                        find(&mut seen, &mut seen_idx, into),
                    ) {
                        resolved.push(ResolvedOp::Copy { op_idx, from: f, into: i });
                    }
                }
                Op::Shows { handle, hosted } => {
                    let _ = find(&mut seen, &mut seen_idx, hosted);
                    shows.push((*handle, hosted.clone()));
                }
            }
        }
        drop(finding);
        // Shows can be the only operations. A newly made texture still
        // needs its transition out of COPY_DEST even without a resolved copy.
        if mip_needs_list(resolved.len(), seen.iter().map(|s| (s.state, s.hosted.rest()))) {
            let _zone = larp_tracy::zone!("mips: the copies recorded");
            let ahead = coalesce.is_none();
            let Some((lease, list)) = self.upload_list(coalesce.as_deref_mut()) else {
                fail(format_args!("no host list for the mip handles' copies"));
            };
            crate::cardzones::layer(&list, ahead, "layer: mip handles' copies");
            // SAFETY: live textures and upload buffers (retired below),
            // footprints and subresources inside them.
            unsafe {
                let mut barriers = Vec::new();
                let mut wave_state: Vec<Option<D3D12_RESOURCE_STATES>> = vec![None; seen.len()];
                let mut wave_touched = Vec::with_capacity(seen.len());
                let mut wave_start = 0;
                let flush_wave = |seen: &mut [Seen],
                                  wave_state: &mut [Option<D3D12_RESOURCE_STATES>],
                                  wave_touched: &mut Vec<usize>,
                                  wave_ops: &[ResolvedOp],
                                  barriers: &mut Vec<D3D12_RESOURCE_BARRIER>| {
                    if wave_ops.is_empty() {
                        return;
                    }
                    for idx in wave_touched.drain(..) {
                        if let Some(want) = wave_state[idx].take() {
                            move_to(seen, idx, want, barriers);
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                        barriers.clear();
                    }
                    // Only private scratch writes can move ahead. Keep the
                    // existing wave boundaries and all texture copies in order.
                    crate::detile_gpu::record_wave(&list, wave_ops, |rop| match *rop {
                        ResolvedOp::GpuUpload { prepared, .. } => Some(prepared),
                        _ => None,
                    }, |&rop| {
                        match rop {
                            ResolvedOp::Upload { op_idx, into } => {
                                if let Op::Upload { buffer, copies, .. } = &ops[op_idx] {
                                    for &(subresource, footprint) in copies {
                                        let to = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[into].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                        };
                                        let from = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(buffer),
                                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                        };
                                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                    }
                                }
                            }
                            ResolvedOp::GpuUpload { prepared, subresource, into } => {
                                let to = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&seen[into].texture),
                                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                };
                                let from = D3D12_TEXTURE_COPY_LOCATION {
                                    pResource: std::mem::transmute_copy(&prepared.output),
                                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: prepared.footprint },
                                };
                                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                            }
                            ResolvedOp::Copy { op_idx, from: f, into: i } => {
                                if let Op::Copy { subresources, .. } = &ops[op_idx] {
                                    for &(source, destination) in subresources {
                                        let to = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[i].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                        };
                                        let from = D3D12_TEXTURE_COPY_LOCATION {
                                            pResource: std::mem::transmute_copy(&seen[f].texture),
                                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                        };
                                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                    }
                                }
                            }
                        }
                    });
                };
                for (at, &rop) in resolved.iter().enumerate() {
                    // A write can conflict even when no transition was needed.
                    let (ResolvedOp::Upload { into, .. } | ResolvedOp::GpuUpload { into, .. }
                        | ResolvedOp::Copy { into, .. }) = rop;
                    seen[into].changed = true;
                    match rop {
                        ResolvedOp::Upload { into, .. } | ResolvedOp::GpuUpload { into, .. } => {
                            if wave_state[into].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_DEST) {
                                let wave = mip_wave(&resolved, &mut wave_start, at);
                                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, wave, &mut barriers);
                            }
                            if wave_state[into].is_none() {
                                wave_state[into] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                                wave_touched.push(into);
                            }
                        }
                        ResolvedOp::Copy { from, into, .. } => {
                            let conflict = from == into
                                || wave_state[from].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_SOURCE)
                                || wave_state[into].is_some_and(|s| s != D3D12_RESOURCE_STATE_COPY_DEST);
                            if conflict {
                                let wave = mip_wave(&resolved, &mut wave_start, at);
                                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, wave, &mut barriers);
                            }
                            if from != into {
                                if wave_state[from].is_none() {
                                    wave_state[from] = Some(D3D12_RESOURCE_STATE_COPY_SOURCE);
                                    wave_touched.push(from);
                                }
                                if wave_state[into].is_none() {
                                    wave_state[into] = Some(D3D12_RESOURCE_STATE_COPY_DEST);
                                    wave_touched.push(into);
                                }
                            }
                        }
                    }
                }
                let wave = &resolved[wave_start..];
                flush_wave(&mut seen, &mut wave_state, &mut wave_touched, wave, &mut barriers);
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                self.texture_upload(crate::queues::SEND_MIP_HANDLES, seen.iter().any(|s| {
                    mip_needs_wait(s.changed, s.hosted.ready(), s.hosted.exposed())
                }));
            }
            self.finish_upload(number, (lease, list), coalesce.as_deref_mut());
        }
        let ending = larp_tracy::zone!("mips: the copies' buffers and textures let go");
        for s in &seen {
            s.hosted.drained();
        }
        for (_, hosted) in &shows {
            hosted.set_sent(number);
        }
        crate::texevents::handles_sent(&shows);
        let handles: Vec<u64> = shows.iter().map(|(handle, _)| *handle).collect();
        // Publish the card reads only after ExecuteCommandLists, including
        // when this prelude is coalesced with a later graphics submission.
        if let Some(batch) = coalesce.filter(|batch| !batch.is_empty()) {
            batch.mips_sent.extend_from_slice(&handles);
        } else {
            crate::mips::sent(&handles);
        }
        // Until this submission has finished (it is counted started).
        // Each arena buffer once: uploads share them (larpcity/larp#5399).
        retire_unique_upload_buffers(buffers);
        // The GPU detiles' scratch outputs, each arena once: the hold beside
        // each buffer keeps its arena alive until this
        // submission has finished, as the upload buffers above.
        let (gpu_holds, _gpu_bytes) = dedup_buffers_by_key(
            gpu_holds,
            |(buffer, _)| buffer.as_raw() as usize,
            |(buffer, _)| {
                // SAFETY: live D3D12 buffer resource.
                usize::try_from(unsafe { buffer.GetDesc() }.Width).unwrap_or(usize::MAX)
            },
        );
        for hold in gpu_holds {
            retire(hold);
        }
        drop(seen);
        drop(ops);
        drop(shows);
        drop(ending);
        let _zone = larp_tracy::zone!("mips: the handles' slots made");
        let slots = crate::texevents::slots_showing_batch(&handles);
        crate::mips::remade(slots.len() as u64);
        for slot in slots {
            crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket`),
    /// copies every upload in event order, and takes it back.
    pub(super) fn object_send(&self, number: u64, coalesce: Option<&mut PreludeSends>) {
        let _zone = larp_tracy::zone!("object_send");
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_OBJECT_TEXTURES, |t| uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize))));
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = FastSet::default();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        for u in &uploads {
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            crate::barriers::append_bracket(&u.host, crate::barriers::ACCESS_COPY_DEST, &mut to_copy, &mut back);
        }
        let mut coalesce = coalesce.filter(|_| {
            crate::barriers::can_prepend_upload(&back, crate::barriers::scoped_barriers())
        });
        let ahead = coalesce.is_none();
        let Some((lease, list)) = self.upload_list(coalesce.as_deref_mut()) else {
            fail(format_args!("no host list for the texture events' uploads into texture objects"));
        };
        crate::cardzones::layer(&list, ahead, "layer: uploads into texture objects");
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints
        // inside them.
        unsafe {
            crate::barriers::record_textures(&list, &to_copy);
            for u in &uploads {
                for &(subresource, footprint) in &u.copies {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.host.texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&u.buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
            }
            crate::barriers::record_textures(&list, &back);
            if !ahead {
                // Subresources already in a COPY_DEST-compatible layout
                // (COMMON / DIRECT_QUEUE_COMMON / COPY_DEST) are skipped by
                // `barriers::bracket`. In a standalone ExecuteCommandLists
                // the submit boundary synced those writes; in a coalesced
                // batch, emit an explicit global enhanced barrier so
                // subsequent lists in the same batch observe the copies.
                if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
                    let global = D3D12_GLOBAL_BARRIER {
                        SyncBefore: D3D12_BARRIER_SYNC_COPY,
                        SyncAfter: D3D12_BARRIER_SYNC_ALL,
                        AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
                        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                    };
                    let group = D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_GLOBAL,
                        NumBarriers: 1,
                        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &global },
                    };
                    list7.Barrier(&[group]);
                }
            }
        }
        self.finish_upload(number, (lease, list), coalesce);
        // Until this submission has finished (it is counted started).
        for u in uploads {
            retire(u.buffer);
            retire(u.host);
        }
    }
}
