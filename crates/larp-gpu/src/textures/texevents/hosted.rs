//! The host texture behind a title texture.

use super::*;

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Hosted {}
// SAFETY: as above.
unsafe impl Sync for Hosted {}

/// Host textures of the registry alive, and their bytes; made and retired
/// by event kind (and those of mip handles), since the start.
pub(super) static ALIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The same by what a texture takes of its heap: up to each of
/// [`SIZES`], then more; the count and the bytes.
pub(super) static ALIVE_BY: [[AtomicU64; 2]; SIZES.len() + 1] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; SIZES.len() + 1];
/// The bounds of [`ALIVE_BY`]'s classes, in bytes. A texture placed at the
/// default alignment takes 64 KiB at least (`crate::texheap`).
pub(super) const SIZES: [u64; 7] = [16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10, 1 << 20, 4 << 20];

/// The class of [`ALIVE_BY`] a texture of `bytes` is in.
pub(super) fn size_class(bytes: u64) -> usize {
    SIZES.iter().position(|&most| bytes <= most).unwrap_or(SIZES.len())
}
pub(super) static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(super) static RETIRED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host textures of the registry made, by who needed them first
/// ([`Maker`]), and those the host had no memory for; those made with
/// another description than the one their footprints were worked out from
/// (must be 0).
pub(super) static MADE_BY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
pub(super) static NOT_MADE: AtomicU64 = AtomicU64::new(0);

/// A thing made early, ahead of the one that needs it
/// ([`Hosted::make_early`]): that one takes it ([`Early::close`]), waiting
/// for one being made, and from then on none is made early. A making
/// early that fails is not kept.
pub(crate) struct Early<T>(pub(super) Mutex<EarlyState<T>>);

pub(super) enum EarlyState<T> {
    /// None yet; one may be made.
    Open,
    /// Made, for the one that needs it to take.
    Made(T),
    /// Taken, or none taken: none is made early.
    Closed,
}

impl<T> Early<T> {
    pub(crate) fn new() -> Self {
        Early(Mutex::new(EarlyState::Open))
    }

    /// Makes it with `make`, unless it was made or closed. A `None` from
    /// `make` is not kept: it may be made again.
    pub(crate) fn make(&self, make: impl FnOnce() -> Option<T>) -> MadeEarly {
        // (Held while it is made: a `close` meanwhile waits for it.)
        let mut state = lock(&self.0);
        if !matches!(*state, EarlyState::Open) {
            return MadeEarly::Already;
        }
        match make() {
            Some(made) => {
                *state = EarlyState::Made(made);
                MadeEarly::Made
            }
            None => MadeEarly::NotMade,
        }
    }

    /// The one made early, if any (waiting for one being made); none is
    /// made early from now on.
    pub(crate) fn close(&self) -> Option<T> {
        match std::mem::replace(&mut *lock(&self.0), EarlyState::Closed) {
            EarlyState::Made(made) => Some(made),
            _ => None,
        }
    }
}

/// What [`Hosted::make_early`] did.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MadeEarly {
    /// Made it.
    Made,
    /// The host had no memory for it (not kept: the drain asks again).
    NotMade,
    /// It was made, or a drain is making it, already.
    Already,
}

/// Things made early and not drained yet: now, and the most since the
/// start.
#[derive(Default)]
pub(crate) struct Undrained {
    pub(super) now: AtomicU64,
    pub(super) most: AtomicU64,
}

impl Undrained {
    pub(crate) const fn new() -> Self {
        Undrained { now: AtomicU64::new(0), most: AtomicU64::new(0) }
    }

    /// Now, and the most since the start.
    pub(crate) fn get(&self) -> (u64, u64) {
        (self.now.load(Relaxed), self.most.load(Relaxed))
    }
}

/// Textures made early and not drained yet (`crate::mips` holds making
/// early back past a limit).
pub(super) static UNDRAINED: Undrained = Undrained::new();

/// [`UNDRAINED`]'s now and most.
pub(crate) fn early_undrained() -> (u64, u64) {
    UNDRAINED.get()
}

/// Where making one thing early stands, for an [`Undrained`]: not given
/// (0), given to be made early, made early and not drained yet, and dealt
/// with.
#[derive(Default)]
pub(crate) struct EarlyTrack(pub(super) std::sync::atomic::AtomicU8);

pub(super) const EARLY_GIVEN: u8 = 1;
pub(super) const EARLY_UNDRAINED: u8 = 2;
pub(super) const EARLY_DONE: u8 = 3;

impl EarlyTrack {
    pub(crate) fn give(&self) -> bool {
        self.0.compare_exchange(0, EARLY_GIVEN, Relaxed, Relaxed).is_ok()
    }

    pub(crate) fn not_given(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, 0, Relaxed, Relaxed);
    }

    pub(crate) fn made(&self, undrained: &Undrained) {
        if self.0.compare_exchange(EARLY_GIVEN, EARLY_UNDRAINED, Relaxed, Relaxed).is_ok() {
            let now = undrained.now.fetch_add(1, Relaxed) + 1;
            undrained.most.fetch_max(now, Relaxed);
        }
    }

    pub(crate) fn dealt_with(&self) {
        let _ = self.0.compare_exchange(EARLY_GIVEN, EARLY_DONE, Relaxed, Relaxed);
    }

    pub(crate) fn drained(&self, undrained: &Undrained) {
        if self.0.compare_exchange(EARLY_UNDRAINED, EARLY_DONE, Relaxed, Relaxed).is_ok() {
            undrained.now.fetch_sub(1, Relaxed);
        }
    }
}

pub(crate) fn make_early_counted<T>(
    early: &Early<T>,
    track: &EarlyTrack,
    undrained: &Undrained,
    make: impl FnOnce() -> Option<T>,
) -> MadeEarly {
    early.make(|| {
        let made = make()?;
        track.made(undrained);
        Some(made)
    })
}

pub(super) fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}
pub(super) static MADE_UNLIKE: AtomicU64 = AtomicU64::new(0);

/// Who needed a registry texture first and so made it.
#[derive(Clone, Copy)]
pub(crate) enum Maker {
    /// The texture thread, before it reads the levels' bytes.
    Thread = 0,
    /// A drain: its upload, or the read the texture thread had not
    /// reached.
    Drain = 1,
    /// A bind or a copy that makes a slot showing it.
    Slot = 2,
}

impl Hosted {
    #[cfg(test)]
    pub(crate) fn for_compaction_test(heap: u64) -> Arc<Self> {
        let h = Self::described(Default::default(), [0; 14], MIP_HANDLE);
        h.heap.store(heap, Relaxed);
        Arc::new(h)
    }

    #[cfg(test)]
    pub(crate) fn failed_for_test(&self) {
        assert!(self.made.set(None).is_ok());
    }

    /// For the levels of `shape`: described, not made yet. `None`: the
    /// description is no texture's.
    pub(super) fn make(shape: &Shape, kind: usize) -> Option<Hosted> {
        crate::host::host()?;
        let desc = crate::resource::placed_host_desc(&shape.desc)?;
        Some(Self::described(desc, shape.desc, kind))
    }

    pub(super) fn described(desc: D3D12_RESOURCE_DESC, title: [u32; 14], kind: usize) -> Hosted {
        Hosted {
            desc,
            title,
            made: OnceLock::new(),
            kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            exposed: AtomicBool::new(false),
            early: Early::new(),
            early_state: Default::default(),
            rest: SHADER_READ,
            heap: AtomicU64::new(0),
            present: std::sync::atomic::AtomicU32::new(NEVER_READ),
        }
    }

    /// For the levels of a mip handle's `shape` (`crate::mips`): described,
    /// not made yet. `None`: the description is no texture's.
    pub(crate) fn for_handle(shape: &Shape) -> Option<Arc<Hosted>> {
        Hosted::make(shape, MIP_HANDLE).map(Arc::new)
    }

    /// For a loaded handle's texture of `shape` (`crate::mips`): as
    /// [`Hosted::for_handle`], resting in the shader-read and copy-source
    /// states together, which a view and a copy out of it both read with
    /// no move (`crate::mips::level_image`).
    pub(crate) fn for_loaded(shape: &Shape) -> Option<Arc<Hosted>> {
        let mut hosted = Hosted::make(shape, MIP_HANDLE)?;
        hosted.rest = D3D12_RESOURCE_STATES(SHADER_READ.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
        Some(Arc::new(hosted))
    }

    /// The state each drain leaves it in ([`Hosted::rest`]).
    pub(crate) fn rest(&self) -> D3D12_RESOURCE_STATES {
        self.rest
    }

    /// The host's description of it.
    pub(crate) fn desc(&self) -> &D3D12_RESOURCE_DESC {
        &self.desc
    }

    /// A copy of this one in `texture` (`bytes` on the card, placed in a
    /// fuller heap by `crate::texheap::relocate`, in the copy-destination
    /// state): the same description and resting state, made already, never
    /// drained. `crate::mips` copies every level into it and shows it in
    /// this one's place.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn moved(&self, texture: ID3D12Resource, bytes: u64) -> Arc<Hosted> {
        let heap = crate::texheap::heap_of(&texture).unwrap_or(0);
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        let made = OnceLock::new();
        let _ = made.set(Some((texture, bytes)));
        Arc::new(Hosted {
            desc: self.desc,
            title: self.title,
            made,
            kind: self.kind,
            ready: AtomicBool::new(false),
            sent: AtomicU64::new(0),
            queued: Default::default(),
            left: AtomicBool::new(false),
            entries: Default::default(),
            exposed: AtomicBool::new(false),
            early: Early::new(),
            early_state: Default::default(),
            rest: self.rest,
            heap: AtomicU64::new(heap),
            present: std::sync::atomic::AtomicU32::new(self.present.load(Relaxed)),
        })
    }

    /// The heap of the layer's pools its texture lies in; 0: none.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn heap(&self) -> u64 {
        self.heap.load(Relaxed)
    }

    /// Its first drain's copy is behind every list: what is in it now is
    /// on the card for any copy out of it.
    /// (LarpCity PR #5691: heap compaction.)
    pub(crate) fn settled(&self) -> bool {
        self.copied_before_any_reader() && self.queued.load(Relaxed) == 0
    }

    /// A drain moved it to the shader-read state, ahead of a submission
    /// that is not yet the one readers may rely on ([`Hosted::set_sent`]
    /// is told that one): a mip handle's texture between its first upload
    /// and the completion of its level set, or a placed texture whose first
    /// copy could not be made ([`Hosted::unfilled`]).
    pub(crate) fn drained(&self) {
        self.ready.store(true, Relaxed);
        self.early_drained();
    }

    /// A read of `shape`'s levels at `address` for a copy into it found
    /// `missing` bytes of them not there: the first level from which all
    /// were there is noted ([`complete_from`]). Returns the level noted
    /// before.
    pub(super) fn read_for_copy(&self, address: u64, shape: &Shape, missing: u64) -> u32 {
        let present = if missing == 0 { shape.held } else { complete_from(address, shape) };
        self.present.swap(present, Relaxed)
    }

    /// The texture, made now if none needed it before (`by`: who asks; one
    /// that asks while another makes it waits for that one's). `None`:
    /// the host had no memory for it, and has none at any later ask.
    pub(crate) fn texture(&self, by: Maker) -> Option<&ID3D12Resource> {
        if matches!(by, Maker::Slot) {
            self.expose();
        }
        self.made
            .get_or_init(|| {
                // One made early is taken; one being made early is waited
                // for. From here on none is made early.
                if let Some(made) = self.early.close() {
                    return Some(made);
                }
                let made = self.make_texture(by);
                if made.is_none() {
                    NOT_MADE.fetch_add(1, Relaxed);
                }
                made
            })
            .as_ref()
            .map(|(texture, _)| texture)
    }

    /// Makes the texture ahead of the drain that needs it (`crate::mips`'s
    /// thread for it), unless it was made or is being made. Unlike
    /// [`Hosted::texture`], a making that fails is not kept: the drain
    /// asks again, as it would have with none made early.
    pub(crate) fn make_early(&self) -> MadeEarly {
        if self.made.get().is_some() {
            return MadeEarly::Already;
        }
        let made = make_early_counted(&self.early, &self.early_state, &UNDRAINED, || self.make_texture(Maker::Thread));
        if made == MadeEarly::Made {
            // Into `made`, unless a drain has taken it there already.
            let _ = self.texture(Maker::Thread);
        }
        made
    }

    pub(crate) fn give_early(&self) -> bool {
        self.early_state.give()
    }

    pub(crate) fn not_given_early(&self) {
        self.early_state.not_given();
    }

    pub(crate) fn early_dealt_with(&self) {
        self.early_state.dealt_with();
    }

    pub(super) fn early_drained(&self) {
        self.early_state.drained(&UNDRAINED);
    }

    pub(super) fn make_texture(&self, by: Maker) -> Option<(ID3D12Resource, u64)> {
        let _zone = larp_tracy::zone!("texture events: a host texture for the placement");
        let (texture, bytes) = crate::resource::placed_host_texture(&self.title)?;
        // SAFETY: a live resource. Its allocation size was already returned by the allocator.
        let made = unsafe { texture.GetDesc() };
        // What the footprints go by ([`footprints`]).
        let d = &self.desc;
        let unlike = (made.Dimension, made.Width, made.Height, made.DepthOrArraySize, made.MipLevels)
            != (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels)
            || (made.Format, made.SampleDesc.Count) != (d.Format, d.SampleDesc.Count);
        if unlike && MADE_UNLIKE.fetch_add(1, Relaxed) == 0 {
            tracing::error!(
                ?made,
                described = ?d,
                "texture events: a host texture was made with another description than the one its levels' \
                 footprints were worked out from (said once; counted)"
            );
        }
        ALIVE[0].fetch_add(1, Relaxed);
        ALIVE[1].fetch_add(bytes, Relaxed);
        let sized = &ALIVE_BY[size_class(bytes)];
        sized[0].fetch_add(1, Relaxed);
        sized[1].fetch_add(bytes, Relaxed);
        MADE[self.kind].fetch_add(1, Relaxed);
        MADE_BY[by as usize].fetch_add(1, Relaxed);
        // For the heaps' compaction (`crate::mips` `compact`).
        // (LarpCity PR #5691.)
        self.heap.store(crate::texheap::heap_of(&texture).unwrap_or(0), Relaxed);
        Some((texture, bytes))
    }

    /// The texture if it was made.
    pub(crate) fn made(&self) -> Option<&ID3D12Resource> {
        self.made.get()?.as_ref().map(|(texture, _)| texture)
    }

    /// Its bytes on the card, if it was made.
    pub(crate) fn bytes(&self) -> Option<u64> {
        self.made.get()?.as_ref().map(|(_, bytes)| *bytes)
    }

    /// The host had no memory for it (it never will).
    pub(crate) fn unmade(&self) -> bool {
        matches!(self.made.get(), Some(None))
    }

    /// Whether something may read it already ([`Hosted::exposed`]'s field).
    pub(crate) fn exposed(&self) -> bool {
        self.exposed.load(Relaxed)
    }

    pub(super) fn expose(&self) {
        self.exposed.store(true, Relaxed);
    }

    #[cfg(test)]
    pub(crate) fn expose_for_test(&self) {
        self.expose();
    }

    /// An entry of the registry holds it from now on.
    pub(super) fn enter(&self) {
        self.entries.fetch_add(1, Relaxed);
        self.left.store(false, Relaxed);
    }

    /// An entry that held it left the registry: it has left with the last.
    pub(super) fn leave(&self) {
        if self.entries.fetch_sub(1, Relaxed) <= 1 {
            self.entries.store(0, Relaxed);
            self.left.store(true, Relaxed);
        }
    }

    /// Whether it has had a drain (it is in the shader-read state).
    pub(crate) fn ready(&self) -> bool {
        self.ready.load(Relaxed)
    }

    /// A placed texture whose first copy a drain could not make (the host had
    /// no upload memory, or its bytes could not be detiled): it is in the
    /// shader-read state and holds whatever its memory held before, so no slot
    /// or view is made of it until a drain has sent a copy. (A mip handle's
    /// texture is drained before it is sent as a rule, and waits behind the
    /// handle's entry meanwhile, [`handle_shows`].)
    ///
    /// This, [`Late::short`] and what [`hold_for`] does with them are adapted
    /// from LarpCity 98b6dca0a (gamingwithhomie and vanya890, after an idea and
    /// patch by Jadezor), GPL-3.0-or-later.
    pub(crate) fn unfilled(&self) -> bool {
        // Read against the order [`Hosted::set_sent`] writes in: who sees its
        // `ready` sees its number.
        let ready = self.kind != MIP_HANDLE && self.ready.load(Acquire);
        #[cfg(test)]
        unfilled_tests::meanwhile();
        let unfilled = ready && self.sent.load(Relaxed) == 0;
        #[cfg(test)]
        unfilled_tests::meanwhile();
        unfilled
    }

    /// Its drain is recorded: its copy went ahead of submission `number`'s
    /// lists (the first such number is kept).
    pub(crate) fn set_sent(&self, number: u64) {
        let _ = self.sent.compare_exchange(0, number, Relaxed, Relaxed);
        self.ready.store(true, Release);
    }

    /// Whether every list that runs after a write of a slot now is ordered
    /// after its first copy: the copy is on the queue, and every submission
    /// sent before it has finished (the host's one queue runs them in
    /// order).
    pub(super) fn copied_before_any_reader(&self) -> bool {
        let sent = self.sent.load(Relaxed);
        sent != 0 && crate::host::finished() + 1 >= sent
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.early_drained();
        // (One made early that `made` never took is retired as made.)
        let early = self.early.close();
        // (One that left before any needed it was never made.)
        let Some((texture, bytes)) = self.made.take().flatten().or(early) else { return };
        ALIVE[0].fetch_sub(1, Relaxed);
        ALIVE[1].fetch_sub(bytes, Relaxed);
        let by = &ALIVE_BY[size_class(bytes)];
        by[0].fetch_sub(1, Relaxed);
        by[1].fetch_sub(bytes, Relaxed);
        RETIRED[self.kind].fetch_add(1, Relaxed);
        // A running submission may still read it.
        crate::host::retire(texture);
    }
}

/// Events numbered in their order: an entry carries its last event's
/// number, so a doubt about an entry is settled by a later event at its
/// address (a new number there), whatever texture that event made.
pub(super) static SERIAL: AtomicU64 = AtomicU64::new(1);

/// A texture the title placed, by its start address.
pub(super) struct Entry {
    pub(super) key: [u32; 14],
    /// The first level its last event showed.
    pub(super) first: u32,
    /// Its last event's number ([`SERIAL`]) and kind ([`NEW`] and the others).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) serial: u64,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) kind: usize,
    pub(super) shape: Arc<Shape>,
    pub(super) hosted: Arc<Hosted>,
    /// For the check: the hash of the bytes read for its last upload, and
    /// the frame of its last event.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) hash: Option<blake3::Hash>,
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) frame: u64,
    /// With the check: the title's return chain of its last event.
    #[cfg(feature = "diagnostics")]
    pub(super) chain: [u64; crate::writers::DEPTH],
}
