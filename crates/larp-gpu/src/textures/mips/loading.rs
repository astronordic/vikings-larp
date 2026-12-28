//! Loaded levels read back, checked and handed out.

use super::*;

/// A loaded handle's own part of its record.
pub(super) struct Loading {
    /// The texture's memory field names the handle ([`field_names`]), and
    /// whether the front end has said so once (before that the handle lives
    /// whatever names it: the title is creating its resource).
    pub(super) field: bool,
    pub(super) told: bool,
    /// The layer's resource objects at the handle that live
    /// (`crate::resource` `at_handle`).
    pub(super) objects: u32,
    /// Original placed bytes (including padding), or a later reconstruction.
    pub(super) row_prefix: Option<Arc<[u8]>>,
    /// Detect an object published and released during a readback.
    pub(super) row_epoch: u64,
    /// The source visible to [`level_image`], advanced only by [`sent`].
    pub(super) readback: Readback<Hosted, Unsent>,
    /// A loaded level reader waits here until the worker publishes its upload.
    pub(super) landing: Option<Arc<Landing>>,
}

/// Compaction changes `Record::shown` when it queues the copy. A CPU reader
/// can submit its own list before that copy reaches ExecuteCommandLists, so
/// it must hold the last submitted texture until the drain publishes the new one.
pub(super) enum Readback<T, U> {
    Unavailable,
    Upload(U, Option<Box<[u32]>>),
    Card(Arc<T>, Option<Box<[u32]>>),
}

impl<T, U> Readback<T, U> {
    /// Detile visits each (level, slice) once. Only successful pieces reach
    /// `copies`, each with a distinct ID from the same grid that `plan` uses.
    /// Keep just those IDs after submission for a short placement or a failed
    /// slice. A complete upload needs no extra allocation or scan.
    pub(super) fn from_upload(upload: U, copies: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)], desc: &D3D12_RESOURCE_DESC) -> Self {
        if copies.is_empty() {
            return Self::Unavailable;
        }
        let (mips, slices) = subresource_grid(desc);
        let partial = (copies.len() != (mips * slices) as usize)
            .then(|| copies.iter().map(|c| c.0).collect());
        Self::Upload(upload, partial)
    }

    /// A CPU image needs every slice of the requested level, whether its
    /// source is upload memory, the original texture or a compacted copy.
    pub(super) fn for_parts(&self, parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)]) -> Result<&Self, u32> {
        if let Self::Upload(_, Some(ids)) | Self::Card(_, Some(ids)) = self
            && let Some(&(sub, _)) = parts.iter().find(|p| !ids.contains(&p.0))
        {
            return Err(sub);
        }
        Ok(self)
    }

    pub(super) fn submitted(&mut self, shown: &Arc<T>) {
        // A failed detile can still queue Shows. It supplied no readable bytes.
        match self {
            Self::Unavailable => {}
            Self::Upload(_, partial) => *self = Self::Card(shown.clone(), partial.take()),
            Self::Card(source, _) => *source = shown.clone(),
        }
    }

    pub(super) fn on_card(&self, shown: &Arc<T>) -> bool {
        matches!(self, Self::Card(source, _) if Arc::ptr_eq(source, shown))
    }
}

impl Loading {
    // Track unlanded views at the handle, where both view writers and
    // resource objects already have the live record under the MIPS lock.
    pub(super) fn needed(&self, handle: u64) {
        if let Some(landing) = &self.landing {
            add(UNLANDED_VIEWS, 1);
            NEEDED.request(handle, landing);
        }
    }

    pub(super) fn invalidate_rows(&mut self) {
        self.row_prefix = None;
        self.row_epoch = self.row_epoch.wrapping_add(1);
    }
}

// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
/// The worker and first-use drain share a single claim on this snapshot.
/// The handle's landing is also its identity across generation wraparound.
#[derive(Default)]
pub(super) struct Landing {
    pub(super) job: Mutex<Option<LoadedDetile>>,
    pub(super) needed: AtomicBool,
    pub(super) done: Mutex<bool>,
    pub(super) woke: Condvar,
}

impl Landing {
    pub(super) fn claim(&self) -> Option<LoadedDetile> {
        self.job.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    pub(super) fn run(&self, handle: u64) {
        if let Some(job) = self.claim() {
            run_loaded_detile(handle, self, job);
        }
    }

    pub(super) fn wait_timeout(&self, timeout: std::time::Duration) -> bool {
        let done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        if *done || timeout.is_zero() {
            return *done;
        }
        let (done, _) = self.woke.wait_timeout_while(done, timeout, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
        *done
    }

    pub(super) fn finish(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.woke.notify_all();
    }

    pub(super) fn wait(&self) {
        let done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        drop(self.woke.wait_while(done, |done| !*done).unwrap_or_else(|e| e.into_inner()));
    }
}

pub(super) struct Needed {
    pub(super) jobs: Mutex<Vec<(u64, Arc<Landing>)>>,
    pub(super) any: AtomicBool,
}

pub(super) static NEEDED: Needed = Needed::new();
pub(super) const LAND_WAIT: std::time::Duration = std::time::Duration::from_millis(50);

impl Needed {
    pub(super) const fn new() -> Self {
        Self { jobs: Mutex::new(Vec::new()), any: AtomicBool::new(false) }
    }

    pub(super) fn request(&self, handle: u64, landing: &Arc<Landing>) {
        let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if !landing.needed.swap(true, Relaxed) {
            jobs.push((handle, landing.clone()));
            self.any.store(true, Release);
        }
    }

    pub(super) fn land_needed(&self) {
        if !self.any.load(Acquire) {
            return;
        }
        let deadline = std::time::Instant::now() + LAND_WAIT;
        let jobs = {
            let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
            // A new view during this drain can request the next one too.
            for (_, landing) in jobs.iter() {
                landing.needed.store(false, Relaxed);
            }
            self.any.store(false, Release);
            std::mem::take(&mut *jobs)
        };
        land_jobs(jobs, deadline);
    }
}

/// Lands `jobs` until `deadline`. A worker may own the first snapshot already:
/// the ones nobody has claimed are landed here before waiting for any worker,
/// and stay on the worker queue once the time is up.
/// Adapted from Vodka Continued 4e882ee0 (Ibn-batutta, GPL-3.0-or-later).
pub(super) fn land_jobs(mut jobs: Vec<(u64, Arc<Landing>)>, deadline: std::time::Instant) {
    jobs.retain(|(handle, landing)| {
        if std::time::Instant::now() < deadline && let Some(job) = landing.claim() {
            run_loaded_detile(*handle, landing, job);
            false
        } else {
            true
        }
    });
    for (_, landing) in jobs {
        if !landing.wait_timeout(deadline.saturating_duration_since(std::time::Instant::now())) {
            add(LAND_TIMEOUTS, 1);
        }
    }
}

/// A loaded handle's upload memory, kept until its upload is on the queue.
pub(super) struct Unsent {
    /// Keeps the memory mapped.
    pub(super) _buffer: ID3D12Resource,
    /// The mapping's start: the footprints' offsets are from there.
    pub(super) base: *const u8,
    pub(super) copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}
// SAFETY: the mapping of a live upload buffer the card only reads; bytes are
// immutable after detile and only read while the handles' lock keeps `_buffer`
// alive (drop requires the write lock in `sent()`).
unsafe impl Send for Unsent {}
unsafe impl Sync for Unsent {}

thread_local! {
    /// The loaded textures handed out on this thread since its last place
    /// ended ([`placed_pages`]): handle, memory, bytes.
    pub(super) static NOTES: std::cell::RefCell<Vec<(u64, usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Gives a loaded texture a handle at its place. Its full level set shows at
/// once; a worker detiles a snapshot and queues the upload for a later drain.
/// At the end of the place the title's source pages may be given up, so the
/// worker owns the snapshot. If it cannot be staged, detiling runs inline.
/// The texture rests in shader-read and copy-source states. Never returns 0.
pub fn hand_out_loaded(l: &Loaded) -> u64 {
    let _zone = larp_tracy::zone!("mips: a loaded texture handed out");
    add(LOADED_HANDED, 1);
    let key = crate::resource::placed_desc_key(&l.desc);
    let shape = crate::texevents::handle_shape(&key, 0);
    let hosted = shape.as_deref().and_then(Hosted::for_loaded);
    if let Some(ref h) = hosted {
        made_ahead(h);
    }
    let texture = l.texture;
    let bytes: &[u8] = if l.memory == 0 || l.size == 0 {
        &[]
    } else {
        // SAFETY: the title's storage read filled this range before placement.
        unsafe { std::slice::from_raw_parts(l.memory as *const u8, l.size as usize) }
    };
    let prefix_len = l.row_prefix_len.min(bytes.len());
    let row_prefix = (prefix_len != 0).then(|| Arc::from(&bytes[..prefix_len]));
    let range = Range {
        kind: Kind::Whole,
        texinfo: l.texture,
        class: 0,
        desc: l.desc,
        first: 0,
        size: l.size,
        cpu_read: false,
        shifted: false,
        content: None,
    };
    let mut record = Record {
        range,
        key,
        shown: None,
        shown_name: None,
        shown_whole: false,
        shown_hashes: None,
        target: 0,
        changes: VecDeque::new(),
        next_change: 0,
        cpu_slices: BTreeMap::new(),
        cpu_image: None,
        loaded: Some(Box::new(Loading {
            field: false,
            told: false,
            objects: 0,
            row_prefix,
            row_epoch: 0,
            readback: Readback::Unavailable,
            landing: None,
        })),
    };
    let mut job = None;
    let mut upload = None;
    let has_bytes = !bytes.is_empty();
    if let (Some(shape), Some(hosted)) = (&shape, &hosted)
        && has_bytes
    {
        let loading = record.loaded.as_mut().expect("new loaded record");
        record.shown = Some((0, shape.clone(), hosted.clone()));
        if let Some(snapshot) = Snapshot::reserve(bytes) {
            let detile = LoadedDetile { texture, shape: shape.clone(), hosted: hosted.clone(), snapshot };
            let landing = Arc::new(Landing { job: Mutex::new(Some(detile)), ..Landing::default() });
            loading.landing = Some(landing.clone());
            job = Some(landing);
        } else {
            add(FALLBACK, 1);
            (upload, loading.readback) = loaded_detile(texture, shape, hosted, bytes);
            if upload.is_none() {
                record.shown = None;
            }
        }
    } else {
        premise(PLACE, || {
            format!(
                "the layout library knows no console layout of loaded texture {texture:#x}'s description, or it has \
                 no bytes: it is not uploaded"
            )
        });
    }
    let handle = with_mips(|m| {
        let handle = insert(m, record);
        if handle != HANDLE
            && has_bytes
            && let (Some(shape), Some(hosted)) = (shape, hosted)
        {
            if job.is_some() {
                crate::texevents::handle_shows(handle, key, 0, shape, hosted);
            } else if let Some(upload) = upload {
                // The entry and the inline detile's ops publish together.
                OPS.publish(|queued| {
                    queued.loaded_show(handle, &hosted);
                    crate::texevents::handle_shows(handle, key, 0, shape, hosted.clone());
                    queued.extend([upload, Op::Shows { handle, hosted }], pace_budget() != 0);
                });
            }
        }
        handle
    });
    if handle != HANDLE {
        if let Some(job) = job {
            match send_loaded_detile(handle, job) {
                Ok(()) => add(DEFERRED, 1),
                Err(job) => {
                    add(FALLBACK, 1);
                    job.run(handle);
                }
            }
        }
        NOTES.with(|n| n.borrow_mut().push((handle, l.memory, l.size as usize)));
    }
    handle
}

/// Staged snapshots may use at most an eighth of the measured free RAM
/// or commit headroom, whichever is lower, up to 256 MiB.
pub(super) const STAGED_MAX: u64 = 256 << 20;
pub(super) static STAGED: AtomicUsize = AtomicUsize::new(0);

pub(super) fn staged_cap() -> usize {
    crate::host::available_physical_ram()
        .into_iter()
        .chain(crate::host::available_commit_headroom())
        .min()
        .map_or(0, |free| (free / 8).min(STAGED_MAX) as usize)
}

pub(super) struct Snapshot(pub(super) Vec<u8>);

impl Snapshot {
    pub(super) fn reserve(bytes: &[u8]) -> Option<Self> {
        let cap = staged_cap();
        STAGED
            .fetch_update(Relaxed, Relaxed, |used| used.checked_add(bytes.len()).filter(|&next| next <= cap))
            .ok()?;
        let mut snapshot = Vec::new();
        if snapshot.try_reserve_exact(bytes.len()).is_err() {
            STAGED.fetch_sub(bytes.len(), Relaxed);
            return None;
        }
        snapshot.extend_from_slice(bytes);
        Some(Self(snapshot))
    }
}

impl Drop for Snapshot {
    fn drop(&mut self) {
        let len = self.0.len();
        drop(std::mem::take(&mut self.0));
        STAGED.fetch_sub(len, Relaxed);
    }
}

pub(super) struct LoadedDetile {
    pub(super) texture: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    pub(super) snapshot: Snapshot,
}

pub(super) fn send_loaded_detile(handle: u64, job: Arc<Landing>) -> Result<(), Arc<Landing>> {
    // Bound small jobs as well as snapshot bytes (STAGED). A full queue
    // returns the same claim for immediate inline work.
    static WORKERS: OnceLock<Option<Workers<(u64, Arc<Landing>)>>> = OnceLock::new();
    let workers = WORKERS.get_or_init(|| {
        Workers::start("larp-detile", EARLY_MOST as usize, |(handle, job): (u64, Arc<Landing>)| job.run(handle))
    });
    match workers {
        Some(workers) => workers.queue.try_push((handle, job)).map_err(|(_, (_, job))| job),
        None => Err(job),
    }
}

// Wake blocked readers even if publication unwinds during panic recovery.
pub(super) struct FinishLoaded<'a>(pub(super) &'a Landing);

impl Drop for FinishLoaded<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

pub(super) fn run_loaded_detile(handle: u64, landing: &Landing, job: LoadedDetile) {
    let _finish = FinishLoaded(landing);
    let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if with_mips_read(|m| m.is_some_and(|m| record_ref(m, handle).is_ok())) {
            let (upload, readback) = loaded_detile(job.texture, &job.shape, &job.hosted, &job.snapshot.0);
            publish_loaded_detile(handle, landing, &job.hosted, upload, readback);
        }
    }));
    if finished.is_err() {
        tracing::warn!(handle, "mips: loaded texture detiling panicked");
        publish_loaded_detile(handle, landing, &job.hosted, None, Readback::Unavailable);
    }
}

pub(super) fn publish_loaded_detile(
    handle: u64, landing: &Landing, hosted: &Arc<Hosted>, upload: Option<Op>, readback: Readback<Hosted, Unsent>,
) {
    with_mips(|m| {
        if let Ok(r) = record(m, handle)
            && let Some(loading) = r.loaded.as_mut()
            // Only the job that owns this landing may publish, even if a
            // released handle's generation has wrapped while it was queued.
            && loading.landing.as_deref().is_some_and(|current| std::ptr::eq(current, landing))
        {
            loading.readback = readback;
            loading.landing = None;
            if let Some(upload) = upload {
                OPS.publish(|queued| {
                    queued.loaded_show(handle, hosted);
                    queued.extend([upload, Op::Shows { handle, hosted: hosted.clone() }], pace_budget() != 0);
                });
            } else {
                // No copy will initialize the heap. Future objects and
                // registry lookups must not expose its previous contents.
                r.shown = None;
                crate::texevents::handle_released(handle);
            }
        }
    });
}

pub(super) fn loaded_detile(texture: usize, shape: &Arc<Shape>, hosted: &Arc<Hosted>, bytes: &[u8]) -> (Option<Op>, Readback<Hosted, Unsent>) {
    let layout = shape.layout();
    let mips = layout.desc.mips;
    let d = detile(shape, hosted, (0, mips), 0, bytes, false, None, LOADED_BYTES, false, false);
    let slices = if layout.desc.dimension == larp_formats::texture::Dimension::Tex3d { 1 } else { layout.slices };
    let missing = ((mips * slices) as usize).saturating_sub(d.done.len());
    if d.misplaced || missing > 0 {
        premise(PLACE, || {
            format!(
                "loaded texture {texture:#x}: {missing} of its (level, slice) pieces are not in its {:#x} bytes \
                 where the layout puts them (size {:#x}): not uploaded",
                bytes.len(), layout.size
            )
        });
    }
    let readback = if let Some(Op::Upload { buffer, copies, .. }) = &d.upload {
        precreate_or_made_ahead(hosted);
        let upload = Unsent { _buffer: buffer.clone(), base: d.base, copies: copies.clone() };
        Readback::from_upload(upload, copies, hosted.desc())
    } else {
        Readback::Unavailable
    };
    (d.upload, readback)
}

/// Whether `handle` is a loaded handle that lives.
pub fn is_loaded(handle: u64) -> bool {
    with_mips_read(|m| m.is_some_and(|m| record_ref(m, handle).is_ok_and(|r| r.loaded.is_some())))
}

/// Whether the texture's memory field names loaded handle `handle`: true
/// when `tex_create_d3d_resource` has returned and kept it there, false
/// when it has not (it kept 0, or took a committed way) and from the
/// replaced `tex_release`. The handle is released when neither the field
/// nor an object of the layer's names it any more; one that nothing names
/// when the front end first says is counted. Idempotent; a handle of the
/// other kind, or one not known, is left alone.
pub fn field_names(handle: u64, names: bool) {
    with_mips(|m| {
        let Ok(r) = record(m, handle) else { return };
        let Some(l) = r.loaded.as_mut() else { return };
        let first = !l.told;
        l.told = true;
        l.field = names;
        if l.field || l.objects > 0 {
            return;
        }
        if first {
            add(UNNAMED, 1);
        }
        add(LOADED_RELEASED, 1);
        free(m, handle);
    });
}
