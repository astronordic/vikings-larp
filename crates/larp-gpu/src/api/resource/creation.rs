//! Host copies of textures: which are made, and how.

use super::*;

impl Hosted {
    /// The host copy, with its colour twin once that is made.
    #[inline]
    pub(super) fn pair(&self) -> Option<&Made> {
        self.twinned.get().or_else(|| self.made.get())
    }
}

/// How a title texture came to be, for the texture events' counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Creation {
    /// The title's object at an address of its own (device 0x428): its
    /// initial data is tiled there before the call.
    Address,
    /// A committed resource (0x3f8): memory of ours, zeros until the title
    /// writes it through a Map.
    Committed,
    /// Placed in a heap (memory of ours).
    Heap,
    /// Made by [`texture_at`] for views placed at an object's memory.
    PlacedView,
}

impl Creation {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Creation::Address => "the title's object at an address",
            Creation::Committed => "committed",
            Creation::Heap => "placed in a heap",
            Creation::PlacedView => "made for placed views at an object's memory",
        }
    }
}

/// How `this` (a texture) came to be.
pub(crate) fn creation(this: This) -> Creation {
    let r = resource(this);
    match r.backing {
        Backing::Committed(_) => Creation::Committed,
        Backing::Placed { .. } => Creation::Heap,
        Backing::Address(_) if r.host.placed.load(std::sync::atomic::Ordering::Relaxed) => Creation::PlacedView,
        // (An object at a loaded handle is the title's object at its
        // texture's place; it has no memory and no events.)
        Backing::Address(_) | Backing::Handle(_) => Creation::Address,
    }
}

/// Whether `this` takes its contents from the title's texture events
/// ([`Hosted::evented`]).
pub(crate) fn evented(this: This) -> bool {
    !this.is_null() && resource(this).host.evented.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `this` is one of the title's own texture objects at an address
/// ([`ADDRESSED`]): the textures [`textures_at`] its memory gives are those
/// its events reach.
pub(crate) fn addressed(this: This) -> bool {
    !this.is_null() && matches!(resource(this).backing, Backing::Address(_)) && creation(this) == Creation::Address
}

/// A texture object the title fills was created (`kind`): its contents come
/// from the title's texture events from now on ([`Hosted::evented`]).
/// The textures [`texture_at`] made for placed views at the memory of the
/// title's own object take theirs from the same events: the creation is the
/// first, so those with a host copy are filled now.
pub(super) fn evented_from_creation(this: This, kind: Creation) {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return;
    }
    crate::texevents::object_created(this, kind);
    if !fills(&r.desc) {
        return;
    }
    r.host.evented.store(true, Relaxed);
    if kind != Creation::Address {
        return;
    }
    let address = r.data() as u64;
    let size = footprint(&r.desc).map_or(0, |f| f.size);
    for entry in placed_at(address) {
        let Some(p) = entry.get() else { continue };
        if !within(p, size) {
            continue;
        }
        resource(p).host.evented.store(true, Relaxed);
        if let Some(host) = host_copy_made(p) {
            crate::texevents::object_made(p, &host);
        }
    }
}

/// Whether placed texture `placed` lies within `size` bytes of its start.
pub(super) fn within(placed: This, size: u64) -> bool {
    footprint(&resource(placed).desc).is_some_and(|f| f.size <= size)
}

/// For the memory line: host copies of title textures made since the
/// start.
pub(crate) static COPIES_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Every title texture alive (not buffers), by address: for the statements
/// that find a texture by address after the fact ([`host_copy_stated`]) and
/// the memory line. A texture leaves the table before it is freed.
pub(super) struct Textures {
    pub(super) objects: std::collections::BTreeSet<usize>,
    // TARGETS_AT only remembers the newest writer. Count all real owners,
    // including overlapping heap placements and read-only address aliases.
    pub(super) anchors: std::collections::BTreeMap<u64, usize>,
}

pub(super) static TEXTURES: Mutex<Textures> = Mutex::new(Textures {
    objects: std::collections::BTreeSet::new(),
    anchors: std::collections::BTreeMap::new(),
});

pub(super) fn drop_evict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_PLACED_DROP_EVICT", "evict views at the last texture release")
}

pub(super) fn textures() -> std::sync::MutexGuard<'static, Textures> {
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title textures the host renders to or writes (targets, depth,
/// unordered access), by the address of their memory: what a view the
/// title places in that memory in another format shows ([`alias_of`]). A
/// texture leaves the table before it is freed.
pub(super) static TARGETS_AT: LazyLock<RwLock<FastMap<u64, usize>>> = LazyLock::new(RwLock::default);

/// For `this`, a texture made for a view the title placed in memory
/// ([`texture_at`]): the title texture the host writes that lies in the
/// same memory, if there is one of the same size, levels and layers with
/// texels of the same width. The console reads such a texture through the
/// view as it is
/// (the title packs light as R9G9B9E5 into R32_UINT textures
/// with compute shaders, which cannot write R9G9B9E5, and samples them
/// through R9G9B9E5 views placed at the textures' addresses: the sky, the
/// sky and light probes, the bounced light the lighting pass adds). On the
/// host the two are two textures and what the shaders wrote exists in one
/// of them only: the other's contents are the title memory's, which
/// nothing writes, so everything read through such a view was black.
/// Textures of several levels or layers count too (the screen probes'
/// light atlas has four levels, the camera's sky light cache six layers,
/// the cloud and sky tables are volumes): only textures of one level and
/// one layer were found at first, and the programs behind the others read
/// the title's unwritten memory - the sky light cache's second stage wrote
/// all zeros from a first stage that held light.
/// With `crate::formatviews` such a view of a pair its table casts is a
/// view of the written texture itself ([`cast_at`]), and has no texture of
/// its own.
pub(crate) fn alias_of(this: This) -> Option<This> {
    use std::sync::atomic::Ordering::Relaxed;
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    if !r.host.placed.load(Relaxed) || !fills(&r.desc) || !one_texture(&r.desc) {
        return None;
    }
    // Under the table's lock: a texture leaves it before it is freed.
    let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
    let other = *targets.get(&(r.data() as u64))? as This;
    same_shape(&resource(other).desc, &r.desc).then_some(other)
}

/// Whether `d` describes a texture of a counted level chain and layers
/// and one sample (a level count of 0 asks for a full chain: not counted
/// here).
pub(super) fn one_texture(d: &ResourceDesc) -> bool {
    d.dimension != BUFFER && d.mip_levels >= 1 && d.depth_or_array_size >= 1 && d.sample_count <= 1
}

/// Whether a texture the host writes, described by `written`, and a view's
/// texture placed in its memory, described by `read`, have the same
/// dimension, size, levels and layers and uncompressed texels of one width
/// ([`alias_of`], [`cast_at`]).
pub(super) fn same_shape(written: &ResourceDesc, read: &ResourceDesc) -> bool {
    const DEPTH: u32 = 0x2;
    one_texture(written)
        && written.dimension == read.dimension
        && written.width == read.width
        && written.height == read.height
        && written.mip_levels == read.mip_levels
        && written.depth_or_array_size == read.depth_or_array_size
        && written.flags & DEPTH == 0
        && target_format(written.format) == written.format
        && element(written.format).is_some_and(|e| e.1 == 1 && Some(e) == element(read.format))
}

/// Why a shader view placed in the memory of a texture the host writes, in
/// a format the pair table casts that texture's format to
/// (`crate::formatviews`), is left to the copy ([`cast_at`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Left {
    /// A shape [`alias_of`] would not take either.
    Shape,
    /// The texture's host copy is not castable to the format (made before
    /// the rule, without the host's answer, or refused).
    NotCastable,
}

/// For a shader view placed at `address` with the resource description
/// `desc` (words), in `format` (the view's): the title texture the host
/// writes there, if the pair table casts its format to `format`
/// (`crate::formatviews`). `Ok`: that texture and its host copy (made now
/// if it is not: whether it is castable is known only once it is made),
/// castable to `format`, of the shape [`alias_of`] takes: the view is a
/// view of it. `Err`: why the view is left to the copy. `None`: no such
/// pair at that address.
pub(crate) fn cast_at(
    address: u64,
    desc: &[u32; 14],
    format: u32,
) -> Option<Result<(This, std::sync::Arc<HostTexture>), Left>> {
    // SAFETY: 56 bytes in the description's layout.
    let read = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let written = {
        // Under the table's lock: a texture leaves it before it is freed.
        let targets = TARGETS_AT.read().unwrap_or_else(|e| e.into_inner());
        let written = *targets.get(&address)? as This;
        let w = &resource(written).desc;
        if !crate::formatviews::pair(w.format, format) {
            return None;
        }
        if !fills(&read) || !one_texture(&read) || !same_shape(w, &read) {
            return Some(Err(Left::Shape));
        }
        written
    };
    // shortcut: as for `alias_of`'s answer, the texture is used after the
    // table's lock is let go: the title releases a texture only after the
    // lists that name it ran, and rewrites the views placed at it.
    match hosted(resource(written)) {
        Some((copy, _)) if copy.casts().contains(&format) => Some(Ok((written, Arc::clone(copy)))),
        _ => Some(Err(Left::NotCastable)),
    }
}

/// Whether `this` is a texture [`texture_at`] made for views placed in
/// memory (not a title object).
pub(crate) fn made_for_views(this: This) -> bool {
    !this.is_null() && resource(this).host.placed.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether a texture described by `desc` takes its contents from title
/// memory: one the host neither renders to nor writes (no target, depth or
/// unordered access flag). Its host copy can be made again from that
/// memory; any other texture's contents exist on the host alone.
pub(super) fn fills(desc: &ResourceDesc) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    desc.dimension != BUFFER && desc.flags & TARGET_DEPTH_UNORDERED == 0
}

/// Whether the title fills texture `this` itself ([`fills`]).
#[inline]
pub(crate) fn title_fills(this: This) -> bool {
    !this.is_null() && fills(&resource(this).desc)
}

/// The title wrote texture `this`, one the host writes or wrote, by a lock:
/// its lock writes are its content events from now on ([`Hosted::locked`]).
/// Whether this is the first.
pub(crate) fn follow_locks(this: This) -> bool {
    !this.is_null() && !resource(this).host.locked.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Why a lock's write of texture `this` cannot go into its host copy, if
/// it cannot: a depth texture (the host copies whole subresources of depth
/// only, and one shaders also write has a colour twin the copy would miss;
/// the title locks none for writing) or one of several samples (no copy
/// from a buffer reaches it).
pub(crate) fn lock_excluded(this: This) -> Option<&'static str> {
    const DEPTH: u32 = 0x2;
    let d = &resource(this).desc;
    if d.flags & DEPTH != 0 {
        Some("depth")
    } else if d.sample_count > 1 {
        Some("multisampled")
    } else {
        None
    }
}

/// Texture `this`'s description as a line names it: dimension, width x
/// height x depth or layers, levels, format, flags, samples.
pub(crate) fn shape(this: This) -> String {
    let d = &resource(this).desc;
    let dimension = match d.dimension {
        2 => "1D",
        3 => "2D",
        TEXTURE_3D => "3D",
        _ => "?",
    };
    format!(
        "{dimension} {}x{}x{} levels {} format {} flags {:#x} samples {}",
        d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format, d.flags, d.sample_count
    )
}

/// Whether `this` is a texture whose host copy is not made yet (and may
/// still be; host copies are made on first use): a descriptor slot written
/// with a view of it waits (`crate::descriptor::make_waiting`).
pub(crate) fn host_waits(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    r.desc.dimension != BUFFER
        && !r.host.refused.load(std::sync::atomic::Ordering::Relaxed)
        && r.host.made.get().is_none()
}

/// As [`host_waits`], for an unordered access view of `this`: one of a depth
/// texture is a view of its colour twin and waits for that ([`twinned`]).
/// Adapted from Jaxe 9327d52 (JaxeMaster, GPL-3.0-or-later).
pub(crate) fn unordered_waits(this: This) -> bool {
    host_waits(this) || !this.is_null() && twin_waits(resource(this))
}

/// Whether depth texture `r`, with unordered access, has a host copy and may
/// still get the colour twin it lacks.
pub(super) fn twin_waits(r: &Resource) -> bool {
    depth_unordered(&r.desc)
        && matches!(r.host.pair(), Some((_, None)))
        && !r.host.twinless.load(std::sync::atomic::Ordering::Relaxed)
}

/// The title takes the whole of texture `this`, a [`depth_unordered`] one,
/// from layout `from` to `to`: whether noting that is enough. It is where the
/// title created the texture in `from` and nothing has used it since: its
/// host copy is then made in `to`. Not a member of the alias pool, whose
/// memory others hold too, nor one another list may have written
/// ([`written_before`]). Adapted from Jaxe fe2f362 (JaxeMaster,
/// GPL-3.0-or-later).
pub(crate) fn moved_unmade(this: This, [from, to]: [u32; 2]) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    if !host_waits(this) {
        return false;
    }
    let r = resource(this);
    if matches!(r.backing, Backing::Address(at) if crate::regions::pool_range_of(at as usize).is_some()) {
        return false;
    }
    let bytes = || footprint(&r.desc).map_or(0, |f| f.size);
    if r.host.layout.load(Relaxed) == from && written_before(r) {
        LAZY_DEPTH[3].note(bytes());
        return false;
    }
    // The lock the copy is made under: it is made before or after this.
    let _guard = r.host.make_lock.lock().unwrap_or_else(|e| e.into_inner());
    let noted = r.host.made.get().is_none() && r.host.layout.compare_exchange(from, to, Relaxed, Relaxed).is_ok();
    if noted {
        LAZY_DEPTH[0].note(bytes());
    }
    noted
}

/// Whether shaders of another list may have written texture `r`, which has no
/// host copy, in the layout the title created it in, with no entry of the
/// title's: the title made an unordered access view of it, and created it in
/// an earlier frame (it takes its shadow maps out of that layout right after
/// it creates them).
pub(super) fn written_before(r: &Resource) -> bool {
    r.host.created != crate::frame::current()
        && crate::descriptor::host::registered_uavs(std::ptr::from_ref(r) as usize)[0]
}

/// Mips, slices and planes of texture `this` as the title describes it (two
/// planes for every format not known to have one).
pub(crate) fn subresources(this: This) -> [u32; 3] {
    let d = &resource(this).desc;
    let one_plane = matches!(d.format, 39..=41 | 53..=57);
    [d.mip_levels.into(), d.depth_or_array_size.into(), if one_plane { 1 } else { 2 }]
}

/// Textures and their bytes, with a log line at each power of two of them.
pub(super) struct Tally {
    pub(super) of: &'static str,
    pub(super) textures: std::sync::atomic::AtomicU64,
    pub(super) bytes: std::sync::atomic::AtomicU64,
}

impl Tally {
    pub(super) const fn new(of: &'static str) -> Self {
        Self { of, textures: std::sync::atomic::AtomicU64::new(0), bytes: std::sync::atomic::AtomicU64::new(0) }
    }

    pub(super) fn note(&self, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = self.bytes.fetch_add(bytes, Relaxed) + bytes;
        let textures = self.textures.fetch_add(1, Relaxed) + 1;
        if textures.is_power_of_two() {
            tracing::info!(textures, mb = bytes >> 20, "depth textures shaders write: {} (LARP_LAZY_DEPTH)", self.of);
        }
    }
}

/// What `LARP_LAZY_DEPTH` left out ([`moved_unmade`]) and made since.
pub(super) static LAZY_DEPTH: [Tally; 4] = [
    Tally::new("left without a host copy so far"),
    Tally::new("host copies made without a colour twin so far"),
    Tally::new("colour twins made at their first need so far"),
    Tally::new("host copies made because another list may have written them first so far"),
];

/// Borrow the published pair until resource release. Only callers keeping
/// a copy beyond that lifetime need to clone its Arc.
#[inline]
pub(super) fn hosted(r: &Resource) -> Option<&Made> {
    if r.desc.dimension == BUFFER {
        return None;
    }
    r.host.pair().or_else(|| make_hosted(r))
}

/// [`hosted`] for a use that needs the colour twin of a depth texture with
/// unordered access: the twin is made now if it is not there yet.
#[inline]
pub(super) fn with_twin(r: &Resource) -> Option<&Made> {
    let pair = hosted(r)?;
    if pair.1.is_none() && twin_waits(r) { make_twin(r) } else { Some(pair) }
}

/// Makes the colour twin of depth texture `r`, whose host copy is made.
#[cold]
pub(super) fn make_twin(r: &Resource) -> Option<&Made> {
    use std::sync::atomic::Ordering::Relaxed;
    let at = std::ptr::from_ref(r) as usize;
    // Shaders write it through these views; those in the view heap are made
    // before the next submission runs, so later than the title's barrier that
    // asks for the twin here asks whether to give it the depth
    // (`LARP_TWIN_ASKED_GATE`).
    let [viewed, plane_viewed] = crate::descriptor::host::registered_uavs(at);
    let _guard = r.host.make_lock.lock().unwrap_or_else(|e| e.into_inner());
    if twin_waits(r) {
        let (host, _) = r.host.made.get()?;
        if let Some(twin) = twin_texture(&r.desc, &host.texture) {
            if viewed {
                crate::host::note_twin_asked(windows::core::Interface::as_raw(&twin.colour.texture) as usize);
            }
            if plane_viewed && let Some(plane) = twin.plane_or_make() {
                crate::host::note_twin_asked(windows::core::Interface::as_raw(&plane.texture) as usize);
            }
            LAZY_DEPTH[2].note(twin.colour.bytes);
            let _ = r.host.twinned.set((std::sync::Arc::clone(host), Some(twin)));
        } else {
            r.host.twinless.store(true, Relaxed);
        }
        // Slots the title wrote with unordered access views of it waited for
        // the twin.
        crate::descriptor::texture_made(at);
    }
    r.host.pair()
}

#[cold]
pub(super) fn make_hosted(r: &Resource) -> Option<&Made> {
    use std::sync::atomic::Ordering::Relaxed;
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let this: This = std::ptr::from_ref(r).cast();
    let _guard = r.host.make_lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = r.host.made.get() {
        return Some(m);
    }
    if r.host.refused.load(Relaxed) {
        return None;
    }
    let clear = r
        .host
        .clear
        .as_ref()
        .map_or(std::ptr::null(), |c| std::ptr::from_ref(c).cast::<c_void>());
    // In the layout the title created it with, as the host has that
    // layout (`crate::barriers`): the title's barriers of it start
    // there.
    let title_layout = r.host.layout.load(Relaxed);
    let layout = crate::barriers::made_in(title_layout, r.desc.flags & 6 == 6);
    // A title's object at an address may be a member of the alias
    // pool, placed in its heap (`crate::poolheap`).
    let at = match r.backing {
        Backing::Address(at) if !r.host.placed.load(Relaxed) => at as usize,
        _ => 0,
    };
    let Some((texture, casts, s3_upgraded_rtv)) = host_texture(&r.desc, layout, clear, Some(&r.host.casts), at, None) else {
        r.host.refused.store(true, Relaxed);
        return None;
    };
    // Over the name `host_texture` gave it: the title's object, and the
    // name the title gave that, for a report of a fault on the card.
    crate::host::name(&texture, || {
        format!(
            "title texture {this:p} {}x{} f{} flags {:#x}{}",
            r.desc.width,
            r.desc.height,
            r.desc.format,
            r.desc.flags,
            crate::object::title_name(this).map(|n| format!(" \"{n}\"")).unwrap_or_default()
        )
    });
    // The twin can wait for its first use ([`with_twin`]), except of a
    // texture still in the unordered access the title created it in.
    let unordered = crate::barriers::unordered_layout(title_layout);
    let waits = crate::perf_flags::lazy_depth() && depth_unordered(&r.desc) && !unordered;
    let twin = if waits { None } else { twin_texture(&r.desc, &texture) };
    r.host.twinless.store(twin.is_none() && !waits, Relaxed);
    // A depth texture made in unordered access may be written by shaders
    // with no barrier taking it there first: its depth plane twin now.
    if unordered
        && let Some(twin) = &twin
    {
        let _ = twin.plane_or_make();
    }
    // One line per depth texture with unordered access: its address is
    // the one target dumps and the captured frame's list of commands
    // name.
    if r.desc.flags & 6 == 6 {
        tracing::debug!(
            resource = ?this,
            desc = ?r.desc,
            twin = twin.is_some(),
            "depth textures: one with unordered access made"
        );
    }
    if waits {
        LAZY_DEPTH[1].note(footprint(&r.desc).map_or(0, |f| f.size));
    }
    let mut host = HostTexture::new(texture, layout);
    host.init_s3_birth_state(s3_upgraded_rtv, r);
    let depth = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if r.desc.flags & depth.0 as u32 == 0 {
        let (clear_fmt, clear_color) = resolve_host_clear(host.format, host.clear_format, r.desc.flags, r.host.clear);
        host.clear_format = clear_fmt;
        host.clear_color = clear_color;
    }
    host.filled = fills(&r.desc);
    if !casts.is_empty() {
        use crate::formatviews::{N, add};
        add(N::Made, 1);
        add(N::Alive, 1);
        add(N::AliveBytes, host.bytes);
        host.casts = casts;
    }
    COPIES_MADE.fetch_add(1, Relaxed);
    let host = std::sync::Arc::new(host);
    if r.desc.flags & depth.0 as u32 != 0 {
        crate::depthmem::made(&host, r.host.clear);
    }
    // A texture of the title's events: filled whole from title memory
    // now (what its last event left there), ahead of the next
    // submission, and fed from then on. Under the lock: a thread that
    // asks for the host copy finds it fed once its upload is queued.
    // So is one the host writes that the title wrote by a lock.
    if r.host.evented.load(Relaxed) || r.host.locked.load(Relaxed) {
        crate::texevents::object_made(this, &host);
    }
    crate::coldtargets::made(at, &host, twin.is_some() || waits || host.filled);
    let _ = r.host.made.set((host, twin));
    // Slots the title wrote with views of it while it had no host copy
    // are made before the next submission runs.
    crate::descriptor::texture_made(this as usize);
    r.host.made.get()
}

/// A statement of the title's said the memory of texture `resource` written
/// while it had no host copy (`crate::texevents` `feed`), or a slot made
/// inside a submission's drain found it so (`crate::descriptor`
/// `stated_late`): if slots wait for its copy, the copy is made now, and its
/// making fills it from the statement. Whether it was. `resource` may be
/// gone by now (whoever found it holds nothing of it): it is looked up
/// under the table's lock, which a texture leaves before it is freed.
pub(crate) fn host_copy_stated(this: This) -> bool {
    let all = textures();
    all.objects.contains(&(this as usize))
        && crate::descriptor::waits(this as usize)
        && host_waits(this)
        && hosted(resource(this)).is_some()
}

/// The host copy of title texture `this` if it is made, without making it
/// (for diagnostics, which must not count as a use).
#[cfg(feature = "diagnostics")]
pub(crate) fn host_made<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    Some(&resource(this).host.made.get()?.0.texture)
}

/// For the memory line ([`Census::by`]): the kinds of title textures by
/// the bind flags the title gave them (depth; else render target; else
/// unordered access; else none of these).
#[cfg(feature = "diagnostics")]
pub(crate) const KINDS: [&str; 4] = ["depth", "render target", "unordered access only", "none of these"];

/// For the memory line ([`Census::by`]): the size classes of host copies,
/// by their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) const SIZES: [&str; 5] = ["under 1 MiB", "1 to 4 MiB", "4 to 16 MiB", "16 to 64 MiB", "64 MiB and over"];

/// What [`census`] finds.
#[cfg(feature = "diagnostics")]
pub(crate) struct Census {
    /// Title textures with a host copy the host renders to or writes and
    /// those copies' bytes (colour twins included); title textures without
    /// a host copy and the bytes of title memory they are; host copies of
    /// textures the title fills and their bytes; of all title textures,
    /// the placed ones with a host copy; the bytes of the colour twins
    /// alone (the layer's own: the console has no second texture for a
    /// depth texture shaders write); and, of the host copies of placed
    /// textures the title fills, the bytes of those whose title memory is
    /// not mapped any more and of those a descriptor slot still shows (the
    /// card holds a texture the title has given up for as long as a slot
    /// shows it). The last two are estimates from every 16th such texture:
    /// asking Windows about the memory of all 16,000 takes too long.
    pub(crate) counts: [u64; 10],
    /// Title textures with a host copy, by where the title's object lies
    /// (0: in the alias pool's reservation, `crate::regions::pool_ranges`;
    /// 1: elsewhere), by [`KINDS`] and by the [`SIZES`] of the host copy:
    /// how many, and the host copies' bytes (twins not included).
    pub(crate) by: [[[[u64; 2]; SIZES.len()]; KINDS.len()]; 2],
    /// Title textures with no host copy yet, by the same place: how many,
    /// and the bytes of title memory they are.
    pub(crate) unmade: [[u64; 2]; 2],
    /// The largest host copies, largest first: their bytes and what they
    /// are.
    pub(crate) largest: Vec<(u64, String)>,
    /// Depth textures' twins ([`Twin`]): colour twins, depth plane twins
    /// and through buffers, how many and their bytes (0 to 5); the colour
    /// twins and the plane twins ever asked for ([`Twin::asked`]), how many
    /// and their bytes (6 to 9); the depth textures none of whose twins was
    /// ever asked for, and the bytes of all their twins and through
    /// buffers (10, 11).
    pub(crate) twins: [u64; 12],
    /// The textures with a host copy whose object lies in the alias pool:
    /// their title memory (start, end) and their host copies' bytes.
    pub(crate) in_pool: Vec<(usize, usize, u64)>,
    /// Every texture whose object lies in the alias pool, with a host copy
    /// or not: its title memory (start, end), its host copy's bytes (0:
    /// none yet) and its kind (an index of [`KINDS`]).
    pub(crate) pool_all: Vec<(usize, usize, u64, usize)>,
}

/// For the memory lines: the title textures alive and their host copies
/// ([`Census`]), in one walk of the table.
#[cfg(feature = "diagnostics")]
pub(crate) fn census() -> Census {
    use std::sync::atomic::Ordering::Relaxed;
    const EVERY: u64 = 16;
    const LARGEST: usize = 10;
    const MIB: u64 = 1 << 20;
    let mut c = Census {
        counts: [0; 10],
        by: [[[[0; 2]; SIZES.len()]; KINDS.len()]; 2],
        unmade: [[0; 2]; 2],
        largest: Vec::new(),
        twins: [0; 12],
        in_pool: Vec::new(),
        pool_all: Vec::new(),
    };
    let count = &mut c.counts;
    let mut placed_filled = 0u64;
    // Asked before the table is locked: no lock of the reservations' is
    // held with it.
    let pool = crate::regions::pool_ranges();
    let mut sizes: Vec<(u64, usize)> = Vec::new();
    let all = textures();
    for &at in all.objects.iter() {
        // SAFETY: a texture leaves the table before it is freed, under the
        // lock held here (`Drop for Resource`).
        let r = unsafe { &*(at as *const Resource) };
        let start = r.data() as usize;
        let place = usize::from(!(matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e)));
        let made = r.host.pair();
        if place == 0 {
            let kind = match r.desc.flags {
                f if f & 2 != 0 => 0,
                f if f & 1 != 0 => 1,
                f if f & 4 != 0 => 2,
                _ => 3,
            };
            let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
            c.pool_all.push((start, start + title, made.map_or(0, |(host, _)| host.bytes), kind));
        }
        match made {
            Some((host, twin)) => {
                let kind = if host.filled { 4 } else { 0 };
                count[kind] += 1;
                count[kind + 1] += host.bytes + twin.as_ref().map_or(0, |t| t.colour.bytes);
                count[7] += twin.as_ref().map_or(0, |t| t.colour.bytes);
                let placed = r.host.placed.load(Relaxed);
                if placed {
                    count[6] += 1;
                }
                if placed && host.filled {
                    placed_filled += 1;
                    // Its first page: a texture's smallest mips lie there,
                    // and are mapped first and unmapped last.
                    if placed_filled.is_multiple_of(EVERY) && !crate::texture::committed(r.data().cast_const(), 1) {
                        count[8] += host.bytes * EVERY;
                        if crate::host::references(&host.texture) > 1 {
                            count[9] += host.bytes * EVERY;
                        }
                    }
                }
                let kind = match r.desc.flags {
                    f if f & 2 != 0 => 0,
                    f if f & 1 != 0 => 1,
                    f if f & 4 != 0 => 2,
                    _ => 3,
                };
                let size = match host.bytes {
                    b if b < MIB => 0,
                    b if b < 4 * MIB => 1,
                    b if b < 16 * MIB => 2,
                    b if b < 64 * MIB => 3,
                    _ => 4,
                };
                let cell = &mut c.by[place][kind][size];
                cell[0] += 1;
                cell[1] += host.bytes;
                sizes.push((host.bytes, at));
                if place == 0 {
                    let title = footprint(&r.desc).map_or(0, |f| f.size) as usize;
                    c.in_pool.push((start, start + title, host.bytes));
                }
                if let Some(t) = twin {
                    let mut all_bytes = t.colour.bytes;
                    c.twins[0] += 1;
                    c.twins[1] += t.colour.bytes;
                    let colour_asked = t.asked[0].load(Relaxed);
                    if colour_asked {
                        c.twins[6] += 1;
                        c.twins[7] += t.colour.bytes;
                    }
                    let mut plane_asked = false;
                    if let Some(p) = t.plane_if_made() {
                        all_bytes += p.bytes;
                        c.twins[2] += 1;
                        c.twins[3] += p.bytes;
                        plane_asked = t.asked[1].load(Relaxed);
                        if plane_asked {
                            c.twins[8] += 1;
                            c.twins[9] += p.bytes;
                        }
                    }
                    if let Some(through) = &t.through {
                        // As `crate::hostmem` counts a buffer.
                        // SAFETY: a plain query of a live resource.
                        let bytes = unsafe { through.GetDesc() }.Width.next_multiple_of(KIB_64);
                        all_bytes += bytes;
                        c.twins[4] += 1;
                        c.twins[5] += bytes;
                    }
                    if !colour_asked && !plane_asked {
                        c.twins[10] += 1;
                        c.twins[11] += all_bytes;
                    }
                }
            }
            None => {
                let bytes = footprint(&r.desc).map_or(0, |f| f.size);
                count[2] += 1;
                count[3] += bytes;
                c.unmade[place][0] += 1;
                c.unmade[place][1] += bytes;
            }
        }
    }
    sizes.sort_unstable_by_key(|&(bytes, _)| std::cmp::Reverse(bytes));
    for &(bytes, at) in sizes.iter().take(LARGEST) {
        // SAFETY: as above, under the same lock.
        let r = unsafe { &*(at as *const Resource) };
        let (width, height, slices, mips, format) = r.desc.brief();
        let start = r.data() as usize;
        let in_pool = matches!(r.backing, Backing::Address(_)) && pool.iter().any(|&(s, e)| s <= start && start < e);
        let twin = r
            .host
            .pair()
            .and_then(|(_, t)| t.as_ref().map(|t| t.colour.bytes + t.plane_if_made().map_or(0, |p| p.bytes)));
        c.largest.push((
            bytes,
            format!(
                "{width}x{height}x{slices} {mips} mips f{format}{} flags {:#x}, {:.1} MiB{} ({:.1} MiB of title memory), {}, \
                 {} at {start:#x}",
                if r.desc.sample_count > 1 { format!(" {} samples", r.desc.sample_count) } else { String::new() },
                r.desc.flags,
                bytes as f64 / MIB as f64,
                twin.map_or(String::new(), |t| format!(" and twins {:.1} MiB", t as f64 / MIB as f64)),
                footprint(&r.desc).map_or(0, |f| f.size) as f64 / MIB as f64,
                creation(at as This).name(),
                if in_pool { "in the alias pool" } else { "outside the alias pool" },
            ),
        ));
    }
    c
}
