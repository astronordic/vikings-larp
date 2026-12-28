//! Textures placed by address, and when they are let go.

use super::*;

/// [`create_at_address`] at a handle (`crate::mips`).
///
/// A mip handle: the title's `tex_create_d3d_resource` asks for an object
/// at the texture's memory for a class that is always in place. Such a
/// texture has no resource object, like every other mip texture: the
/// title's paths to one test for it. Success, with none.
///
/// A loaded handle: a resource object whose host copy is the handle's own
/// texture, so the title's lists use it (copies, barriers, the states its
/// uses need) as any object's. It has no memory: nothing reads or uploads
/// one for it ([`texture_memory`] has none; it counts as written by the
/// host, so no sweep takes it), and its GPU address is the
/// handle. The handle's texture is the layer's own
/// ([`HostTexture::rest`]): the title's barriers of the object are not
/// passed to it, and it is in its resting state when any list that names
/// it runs (its upload's drain goes ahead of every list of the submission
/// that first could; `crate::mips` counts a layout that writes).
pub(super) fn at_handle(handle: u64, desc: ResourceDesc, layout: u32, clear: *const c_void, iid: *const Iid, out: *mut This) -> HRESULT {
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let (texture, rest) = match crate::mips::object_asked(handle, &words, layout) {
        crate::mips::AtHandle::Mip => {
            if !out.is_null() {
                // SAFETY: the title's out pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return S_OK;
        }
        crate::mips::AtHandle::Refused => return E_OUTOFMEMORY,
        crate::mips::AtHandle::Loaded(texture, rest) => (texture, rest),
    };
    const COMMON: u32 = 0;
    const DEFAULT: HeapProperties = HeapProperties {
        kind: 1,
        cpu_pages: 0,
        pool: 0,
        creation_nodes: 1,
        visible_nodes: 1,
    };
    let resource = new_resource(desc, DEFAULT, 0, Backing::Handle(handle), COMMON, clear, &[]);
    let host = std::sync::Arc::new(HostTexture::at_handle(texture, rest));
    let _ = resource.host.made.set((host, None));
    resource.host.host_written.store(true, std::sync::atomic::Ordering::Relaxed);
    // (Refused, the object is dropped here, and names the handle no more.)
    object::hand_out(RESOURCE, resource, iid, &RESOURCE_IIDS, out)
}

/// Texture objects the title created at an address of its own
/// ([`create_at_address`]), by address while they live. A texture leaves
/// the table before it is freed.
pub(super) static ADDRESSED: LazyLock<RwLock<FastMap<u64, Vec<usize>>>> = LazyLock::new(RwLock::default);

/// A title texture whose memory starts at an address ([`textures_at`]).
pub(crate) struct AtAddress {
    /// The resource (an object the title created there, or one
    /// [`texture_at`] made for placed views there); a key only once the
    /// lock that found it is let go.
    pub(crate) resource: This,
    /// Made by [`texture_at`] for placed views (else the title's object).
    pub(crate) placed: bool,
    pub(crate) desc: ResourceDesc,
    /// Its host copy if one is made (asking is not a use).
    pub(crate) host: Option<std::sync::Arc<HostTexture>>,
}

/// The textures the title fills ([`fills`]) whose memory starts at
/// `address`: those it created there itself and those placed views there
/// are shown through ([`texture_at`], one per description). For the video
/// planes' write-back (`crate::texevents`): draws sample a plane through a
/// view the title placed at its address, so through the second kind.
pub(crate) fn textures_at(address: u64) -> Vec<AtAddress> {
    let at = |this: This, placed: bool| {
        let r = resource(this);
        let host = r.host.made.get().map(|(h, _)| h.clone());
        AtAddress { resource: this, placed, desc: r.desc, host }
    };
    let mut found: Vec<_> = placed_at(address).into_iter().filter_map(|p| Some(at(p.get()?, true))).collect();
    // Under the table's lock: a texture leaves it before it is freed.
    let addressed = ADDRESSED.read().unwrap_or_else(|e| e.into_inner());
    found.extend(addressed.get(&address).into_iter().flatten().map(|&r| at(r as This, false)));
    drop(addressed);
    found.retain(|t| fills(&t.desc));
    found
}

/// What title texture object has its memory at `address`, if any: one the
/// title created there ([`create_at_address`]), or one the host writes
/// (target, depth, unordered access) wherever its memory is. A placed view
/// of such memory shows that object's contents, whose events are the
/// object's (`crate::texevents`).
pub(crate) fn object_at(address: u64) -> Option<ObjectAt> {
    if TARGETS_AT.read().unwrap_or_else(|e| e.into_inner()).contains_key(&address) {
        return Some(ObjectAt::HostWritten);
    }
    ADDRESSED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&address)
        .then_some(ObjectAt::Created)
}

/// Diagnostics: what is known of the textures whose memory starts at
/// `address` (and of `viewed`, the resource a slot's view names): the
/// title's objects there, a texture the host writes there, the textures
/// made for placed views there; each with its description, how it came to
/// be, whether its contents come from the title's events and its host copy
/// is fed, whether the host wrote it, and its maps and unmaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe_at(address: u64, viewed: Option<This>) -> String {
    use std::fmt::Write;
    let one = |this: This| {
        let r = resource(this);
        let d = &r.desc;
        // (Not asked through `hosted`: looking is no use.)
        let fed = r.host.made.get().map(|(h, _)| h.fed());
        let host = match fed {
            None => "none",
            Some(true) => "fed",
            Some(false) => "not fed",
        };
        format!(
            "{this:?} {}x{}x{} format {} levels {} flags {:#x} ({}; {}), contents {}, host copy {host}, the host wrote \
             it {}, {}",
            d.width,
            d.height,
            d.depth_or_array_size,
            d.format,
            d.mip_levels,
            d.flags,
            creation(this).name(),
            if fills(d) { "the title fills it" } else { "the host writes it" },
            if evented(this) { "from the title's events" } else { "not from the title's events" },
            crate::texture::host_wrote(this as usize),
            crate::texevents::seen(this),
        )
    };
    let mut out = String::new();
    let _ = write!(
        out,
        "{}",
        match object_at(address) {
            Some(ObjectAt::Created) => "the title's object lies there",
            Some(ObjectAt::HostWritten) => "a texture the host writes lies there",
            None => "no texture object lies there",
        }
    );
    // The viewed texture and the title's objects under their tables' locks
    // (a texture leaves them before it is freed).
    if let Some(v) = viewed {
        let all = textures();
        if all.objects.contains(&(v as usize)) {
            let _ = write!(out, "; the slot's view names {}", one(v));
        }
    }
    {
        let addressed = ADDRESSED.read().unwrap_or_else(|e| e.into_inner());
        for &o in addressed.get(&address).into_iter().flatten().filter(|&&o| Some(o as This) != viewed) {
            let _ = write!(out, "; object {}", one(o as This));
        }
    }
    for entry in placed_at(address) {
        if let Some(p) = entry.get().filter(|&p| Some(p) != viewed) {
            let _ = write!(out, "; for placed views {}", one(p));
        }
    }
    out
}

/// What [`object_at`] says for `address` may be another answer from now
/// on (with the title's texture events, and with `crate::formatviews`: a
/// view there in another format may be a view of another texture, or of
/// none): a staged view of a placed texture there
/// (`crate::descriptor::stage`) is made again at its next use.
pub(super) fn object_changed(address: u64) {
    crate::descriptor::stage::changed(address, address + 1);
}

/// The kind of texture object [`object_at`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObjectAt {
    /// One the host writes.
    HostWritten,
    /// One the title created at that address.
    Created,
}

/// `desc` (resource description words, of a texture of `mips` levels)
/// with its levels from `first` on as the whole texture. Each spatial
/// extent halves down to 1. Array layers (including cube faces) stay fixed.
pub(crate) fn placed_desc_from(desc: &[u32; 14], first: u32, mips: u32) -> [u32; 14] {
    // Keep the other words intact, including ResourceDesc's padding. Word 7
    // packs DepthOrArraySize below MipLevels.
    let mut out = *desc;
    let width = u64::from(desc[4]) | (u64::from(desc[5]) << 32);
    let width = (width >> first.min(63)).max(1);
    out[4] = width as u32;
    out[5] = (width >> 32) as u32;
    out[6] = (desc[6] >> first.min(31)).max(1);
    let mut depth_or_array = desc[7] & 0xffff;
    if desc[0] == TEXTURE_3D {
        depth_or_array = (depth_or_array >> first.min(31)).max(1);
    }
    let levels = mips.saturating_sub(first).clamp(1, u32::from(u16::MAX));
    out[7] = depth_or_array | (levels << 16);
    out
}

/// The console layout of plane 0 of a texture with the resource
/// description `desc` (words); `None` for a buffer or a description the
/// layout library does not know.
pub(crate) fn placed_layout(desc: &[u32; 14]) -> Option<texture::Layout> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    with_texture_layout(&d, |t| Some(t?.planes.first()?.layout.clone()))
}

/// The description [`placed_host_texture`] makes the host texture of
/// `desc` (words) with; `None` for a buffer's. The host texture's
/// subresources and their footprints follow from it alone.
pub(crate) fn placed_host_desc(desc: &[u32; 14]) -> Option<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let d = host_desc(&d);
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    Some(unsafe { std::ptr::from_ref(&d).cast::<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC>().read() })
}

/// A host texture for a texture the title placed in memory, with the
/// resource description `desc` (words), made in the copy destination state.
pub(crate) fn placed_host_texture(desc: &[u32; 14]) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    const COPY_DEST: u32 = 0x400;
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let mut bytes = 0;
    host_texture(&d, COPY_DEST, std::ptr::null(), None, 0, Some(&mut bytes)).map(|(t, _, _)| (t, bytes))
}

/// Textures the title placed in its own memory and views without a
/// resource object (device 0x230, the title's streamed and
/// interface textures), by address and description: a resource at that
/// address, made the first time a draw reads one.
/// Reserve the key before creation so concurrent misses cannot register
/// duplicate objects in TARGETS_AT. The table never holds a lock through
/// creation, driver calls, or the final Release.
#[derive(Default)]
pub(super) struct Placed {
    pub(super) object: OnceLock<usize>,
}

impl Placed {
    pub(super) fn get(&self) -> Option<This> {
        self.object.get().copied().filter(|&p| p != 0).map(|p| p as This)
    }
}

impl Drop for Placed {
    fn drop(&mut self) {
        if let Some(p) = self.get() {
            resource_release(p);
        }
    }
}

pub(super) type Descriptions = FastMap<[u32; 14], Arc<Placed>>;

/// [`PLACED_TEXTURES`]: the descriptions by address (looked up by hash),
/// and the same addresses in order, for the textures in a range of memory
/// that is unmapped ([`placed_unmapped`]).
#[derive(Default)]
pub(super) struct PlacedTable {
    pub(super) by_address: FastMap<u64, Descriptions>,
    pub(super) ordered: std::collections::BTreeSet<u64>,
}

impl PlacedTable {
    pub(super) fn get(&self, address: &u64) -> Option<&Descriptions> {
        self.by_address.get(address)
    }

    pub(super) fn get_mut(&mut self, address: &u64) -> Option<&mut Descriptions> {
        self.by_address.get_mut(address)
    }

    pub(super) fn descriptions(&mut self, address: u64) -> (&mut Descriptions, bool) {
        let mut first = false;
        let entries = self.by_address.entry(address).or_insert_with(|| {
            first = true;
            self.ordered.insert(address);
            Descriptions::default()
        });
        (entries, first)
    }

    pub(super) fn remove(&mut self, address: &u64) -> Option<Descriptions> {
        let removed = self.by_address.remove(address)?;
        self.ordered.remove(address);
        Some(removed)
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) fn values(&self) -> impl Iterator<Item = &Descriptions> {
        self.by_address.values()
    }

    /// The addresses in `[at, end)`, in order: O(log n) plus their count.
    pub(super) fn within(&self, at: u64, end: u64) -> Vec<u64> {
        if end <= at {
            return Vec::new();
        }
        self.ordered.range(at..end).copied().collect()
    }
}

pub(super) static PLACED_TEXTURES: LazyLock<RwLock<PlacedTable>> = LazyLock::new(RwLock::default);

pub(super) fn placed_at(address: u64) -> Vec<Arc<Placed>> {
    let map = PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner());
    map.get(&address).map_or_else(Vec::new, |v| v.values().cloned().collect())
}

// The streaming allocator ends Class::Streamed on release. Other virtual
// ranges lose their first page last (the smallest mips start there). Check
// a bounded batch outside the pager lock and skip any mapping in flux.
pub(super) static PLACED_SCAN: Mutex<std::collections::VecDeque<(u64, bool)>> = Mutex::new(std::collections::VecDeque::new());

pub(super) fn streamed(address: u64) -> bool {
    crate::finals::in_class(crate::finals::Class::Streamed, address as usize)
}

pub(super) fn remove_unused<T>(entries: &mut FastMap<[u32; 14], Arc<T>>, unused: impl Fn(&T) -> bool) -> Vec<T> {
    remove_unused_of(entries, |_| true, unused)
}

/// [`remove_unused`] of the entries whose key is `of`'s.
pub(super) fn remove_unused_of<T>(
    entries: &mut FastMap<[u32; 14], Arc<T>>,
    of: impl Fn(&[u32; 14]) -> bool,
    unused: impl Fn(&T) -> bool,
) -> Vec<T> {
    let mut removed = Vec::new();
    let keys: Vec<_> = entries.iter().filter_map(|(key, entry)| {
        (of(key) && Arc::strong_count(entry) == 1 && unused(entry)).then_some(*key)
    }).collect();
    for key in keys {
        // Atomically exclude weak TLS upgrades. A successful lookup can
        // also have handed off a host Arc since the first check.
        match Arc::try_unwrap(entries.remove(&key).unwrap()) {
            Ok(value) if unused(&value) => removed.push(value),
            Ok(value) => { entries.insert(key, Arc::new(value)); }
            Err(pin) => { entries.insert(key, pin); }
        }
    }
    removed
}

#[test]
pub(super) fn placed_eviction_excludes_pins_and_invalidates_weak_hits() {
    let key = [0; 14];
    let mut map = FastMap::default();
    let pin = Arc::new(42);
    let weak = Arc::downgrade(&pin);
    map.insert(key, pin.clone());
    assert!(remove_unused(&mut map, |_| true).is_empty());
    drop(pin);
    assert!(remove_unused(&mut map, |_| false).is_empty());
    assert_eq!(remove_unused(&mut map, |_| true), [42]);
    assert!(weak.upgrade().is_none());
    assert!(map.is_empty());
}

#[test]
pub(super) fn placed_eviction_rechecks_a_concurrent_handoff() {
    let mut map = FastMap::default();
    map.insert([1; 14], Arc::new(7));
    let calls = std::cell::Cell::new(0);
    let removed = remove_unused(&mut map, |_| calls.replace(calls.get() + 1) == 0);
    assert_eq!(calls.get(), 2);
    assert!(removed.is_empty());
    assert_eq!(*map[&[1; 14]], 7);
}

/// Placed textures of memory unmapped (`crate::pager`) taken out of
/// [`PLACED_TEXTURES`] by [`placed_unmapped_take`]: when dropped, the staged
/// views of their addresses are made again at their next use and the
/// textures retired (kept until the submissions running now have run).
/// Dropped with no lock of the allocator's or the title's held.
#[must_use]
#[derive(Default)]
pub(crate) struct PlacedEvicted {
    pub(super) changed: Vec<u64>,
    pub(super) removed: Vec<Placed>,
}

impl PlacedEvicted {
    pub(crate) fn is_empty(&self) -> bool {
        self.changed.is_empty() && self.removed.is_empty()
    }

    /// Caller holds TEXTURES. Removes all placed views at `at` from
    /// `PLACED_TEXTURES`, publishes held weak entries to `EVICTED_HELD`
    /// (leaf lock), and leaves notification/retirement to `Drop` after unlock.
    pub(super) fn take_address(at: u64) -> Option<Self> {
        let (removed, still_held) = {
            let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
            let entries = map.remove(&at)?;
            if entries.is_empty() {
                return None;
            }
            take_all(entries)
        };
        note_evicted_held(still_held);
        Some(Self { changed: vec![at], removed })
    }
}

impl Drop for PlacedEvicted {
    fn drop(&mut self) {
        for &address in &self.changed {
            object_changed(address);
        }
        if !self.removed.is_empty() {
            crate::host::retire(std::mem::take(&mut self.removed));
        }
    }
}

/// Textures placed in memory unmapped, taken out of [`PLACED_TEXTURES`] at
/// the unmap (`LARP_PLACED_UNMAP_EVICT`, default on).
pub(super) fn unmap_evict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_PLACED_UNMAP_EVICT", "placed textures of unmapped memory let go at the unmap")
}

/// Whether the placed texture `entry`, of memory unmapped, may go: none was
/// made for it (or the making was refused), or no staged view and no list
/// holds its host copy (only the resource does), or it has none yet. Its
/// contents need not be kept: the memory they were of is gone. Whether a
/// thread holds the entry itself is [`remove_unused`]'s check.
pub(super) fn unmapped_unused(entry: &Placed) -> bool {
    let Some(p) = entry.get() else { return true };
    resource(p).host.made.get().is_none_or(|(h, _)| Arc::strong_count(h) == 1)
}

/// Placed textures of memory unmapped that were in use at the unmap (a
/// thread held the entry, or a staged view or list its host copy): their
/// address, description, entry, and the frame of the unmap. Looked at
/// again by [`sweep_placed`] while the memory stays unmapped.
pub(super) static PLACED_UNMAPPED_LATER: Mutex<Vec<(u64, [u32; 14], std::sync::Weak<Placed>, u64)>> = Mutex::new(Vec::new());

/// How long (frames) [`PLACED_UNMAPPED_LATER`] keeps looking at an entry,
/// and how many it keeps; past either it is left to the scan.
pub(super) const UNMAPPED_LATER_FRAMES: u64 = 600;
pub(super) const UNMAPPED_LATER_MOST: usize = 4096;

/// The title's memory `[at, at + len)` was unmapped (`crate::pager`, a
/// release of GPU chunks; [`placed_unmapped_take`] with the allocator's
/// lock held, this where no lock is held).
#[cfg(test)]
pub(crate) fn placed_unmapped(at: u64, len: u64) {
    drop(placed_unmapped_take(at, len));
}

/// The placed textures in `[at, at + len)`, memory unmapped: taken out of
/// [`PLACED_TEXTURES`] now, before the allocator can hand the addresses
/// out again (its warm pool gives the block freed last first), and told
/// and retired when the result is dropped ([`PlacedEvicted`]). The scan
/// ([`sweep_placed`]) looks at 64 addresses a frame and keeps any whose
/// memory is mapped again, so a texture whose address was handed out again
/// before the scan came to it was never let go: its host copy stayed for
/// the run (300 MB to 2.5 GB over a 15 to 60 minute drive).
///
/// Every entry goes, in use or not. Entries in use at the unmap used
/// to stay in the table until a sweep found them idle, and the warm pool
/// handing the block out again at once meant a new texture of the same
/// description there found the old one (its host copy, its old bytes) for
/// a frame or more: the texture flashed what the block held before. Those
/// in use hold what they need themselves: a staged view or a recorded list
/// holds the host copy, a thread the entry. One only the table holds is
/// retired as before; one a thread still holds drops with its last holder,
/// and is kept from lookups meanwhile ([`evicted_held`]). An address with
/// no entries left stays in the table, empty, until the scan comes to it
/// (its scan entry is queued once per address in the table).
pub(crate) fn placed_unmapped_take(at: u64, len: u64) -> PlacedEvicted {
    let mut out = PlacedEvicted::default();
    if len == 0 || !unmap_evict() {
        return out;
    }
    let end = at.saturating_add(len);
    let mut held = Vec::new();
    {
        let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        for address in map.within(at, end) {
            let Some(entries) = map.get_mut(&address) else { continue };
            if entries.is_empty() {
                continue;
            }
            // Give the hash table's room back.
            let (removed, still_held) = take_all(std::mem::take(entries));
            out.changed.push(address);
            out.removed.extend(removed);
            held.extend(still_held);
        }
    }
    note_evicted_held(held);
    out
}

/// Every entry of `entries`: (those only the table held, to retire; those
/// a thread still holds, as weak references).
pub(super) fn take_all<T>(entries: FastMap<[u32; 14], Arc<T>>) -> (Vec<T>, Vec<std::sync::Weak<T>>) {
    let mut removed = Vec::new();
    let mut held = Vec::new();
    for (_, entry) in entries {
        // Atomically excludes weak upgrades (`texture_at_cache`): one that
        // fails here is held, and a lookup that finds it later is refused.
        match Arc::try_unwrap(entry) {
            Ok(value) => removed.push(value),
            Err(entry) => held.push(Arc::downgrade(&entry)),
        }
    }
    (removed, held)
}

/// Placed textures [`placed_unmapped_take`] took out of the table while a
/// thread still held them (a pin of `texture_at_cache`, a making under
/// way). A thread's lookup cache keeps a weak answer of each, which
/// upgrades while it lives: a block handed out again with the same
/// description would find the old texture there. [`texture_at`] refuses an
/// answer of theirs and goes to the table. Pruned as they drop.
pub(super) static EVICTED_HELD: Mutex<Vec<std::sync::Weak<Placed>>> = Mutex::new(Vec::new());
/// Whether [`EVICTED_HELD`] has any, read without its lock at each lookup.
pub(super) static EVICTED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn note_evicted_held(held: Vec<std::sync::Weak<Placed>>) {
    if held.is_empty() {
        return;
    }
    let mut all = EVICTED_HELD.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|w| w.strong_count() > 0);
    all.extend(held);
    EVICTED_ANY.store(true, Ordering::Release);
}

/// Per-frame reap of dropped weak entries in [`EVICTED_HELD`] so lookup fast
/// paths return to the lock-free `EVICTED_ANY == false` branch even when
/// streaming stops.
pub(crate) fn reap_evicted_held_tick() {
    if !EVICTED_ANY.load(Ordering::Acquire) {
        return;
    }
    let mut all = EVICTED_HELD.lock().unwrap_or_else(|e| e.into_inner());
    all.retain(|w| w.strong_count() > 0);
    if all.is_empty() {
        EVICTED_ANY.store(false, Ordering::Release);
    }
}

/// Whether `this` is the texture of an entry [`placed_unmapped_take`] took
/// out while it was held, and which still lives.
pub(super) fn evicted_held(this: This) -> bool {
    if !EVICTED_ANY.load(Ordering::Acquire) {
        return false;
    }
    // An upgrade may be the last reference by the time it drops: dropped
    // after the lock (a drop releases the resource object).
    let mut alive = Vec::new();
    let found = {
        let mut all = EVICTED_HELD.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|w| w.strong_count() > 0);
        if all.is_empty() {
            EVICTED_ANY.store(false, Ordering::Release);
        }
        alive.extend(all.iter().filter_map(std::sync::Weak::upgrade));
        alive.iter().any(|p| p.get() == Some(this))
    };
    drop(alive);
    found
}

thread_local! {
    /// [`texture_at`]'s answer from the table when the lookup cache gave an
    /// evicted one ([`evicted_held`]): held across the raw-pointer handoff,
    /// as `texture_at_cache` pins its own answers.
    pub(super) static FRESH_PIN: std::cell::RefCell<Option<Arc<Placed>>> = const { std::cell::RefCell::new(None) };
}

/// The caller holds `this`'s host copy: neither pin need keep it.
pub(super) fn handed_off(this: This) {
    texture_at_cache::handed_off(this);
    let _ = FRESH_PIN.try_with(|pin| {
        let mut pin = pin.borrow_mut();
        if pin.as_ref().and_then(|entry| entry.get()) == Some(this) {
            *pin = None;
        }
    });
}

/// [`PLACED_UNMAPPED_LATER`]'s entries whose memory is still unmapped and
/// that are no longer in use: let go. One whose address is mapped again
/// (it may be the same texture again) or that waited too long is left to
/// the scan.
pub(super) fn sweep_placed_unmapped(frame: u64) {
    let queue = std::mem::take(&mut *PLACED_UNMAPPED_LATER.lock().unwrap_or_else(|e| e.into_inner()));
    if queue.is_empty() {
        return;
    }
    let mut again = Vec::new();
    let mut evicted = PlacedEvicted::default();
    for (address, key, weak, at) in queue {
        if weak.strong_count() == 0 || frame.saturating_sub(at) > UNMAPPED_LATER_FRAMES || streamed(address) {
            continue;
        }
        let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let Some(entries) = map.get_mut(&address) else { continue };
        if !entries.get(&key).is_some_and(|e| std::ptr::eq(Arc::as_ptr(e), weak.as_ptr())) {
            continue;
        }
        let removed = remove_unused_of(entries, |k| *k == key, unmapped_unused);
        drop(map);
        if removed.is_empty() {
            again.push((address, key, weak, at));
        } else {
            evicted.changed.push(address);
            evicted.removed.extend(removed);
        }
    }
    if !again.is_empty() {
        let mut queue = PLACED_UNMAPPED_LATER.lock().unwrap_or_else(|e| e.into_inner());
        let room = UNMAPPED_LATER_MOST.saturating_sub(queue.len());
        queue.extend(again.into_iter().take(room));
    }
    drop(evicted);
}

pub(crate) fn sweep_placed() {
    static FRAME: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let frame = crate::frame::current();
    // The host submission lock serializes sweeps.
    if FRAME.load(Ordering::Relaxed) == frame {
        return;
    }
    FRAME.store(frame, Ordering::Relaxed);
    reap_evicted_held_tick();
    sweep_placed_unmapped(frame);
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| crate::optimization("LARP_PLACED_RECLAIM")) {
        return;
    }
    let mut scan = PLACED_SCAN.lock().unwrap_or_else(|e| e.into_inner());
    let n = scan.len().min(64);
    let batch: Vec<_> = scan.drain(..n).collect();
    drop(scan);
    let mut again = Vec::with_capacity(n);
    for (address, was_streamed) in batch {
        let at = address as usize;
        // False positives here only postpone a check. A negative result
        // is confirmed while remaps are excluded.
        if !was_streamed && crate::titleviews::shown(at, 1) {
            again.push((address, streamed(address)));
            continue;
        }
        let Some(reading) = crate::watch::title_memory_reading_now(at, 1) else {
            again.push((address, was_streamed));
            continue;
        };
        let live = streamed(address);
        if live || (!was_streamed && (crate::titleviews::shown(at, 1) || crate::texture::committed(at as *const u8, 1))) {
            again.push((address, live));
            continue;
        }
        let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let Some(entries) = map.get_mut(&address) else { continue };
        let removed = remove_unused(entries, |entry| {
            let Some(p) = entry.get() else { return false };
            let r = resource(p);
            // Staged views and recorded lists retain the host Arc. Only
            // reclaim read-only copies; GPU-written contents are unique.
            fills(&r.desc) && !host_wrote(p)
                && r.host.made.get().is_some_and(|(h, _)| Arc::strong_count(h) == 1)
        });
        if entries.is_empty() {
            map.remove(&address);
        } else {
            again.push((address, was_streamed));
        }
        drop(map);
        drop(reading);
        if !removed.is_empty() {
            object_changed(address);
            crate::host::retire(removed);
        }
    }
    PLACED_SCAN.lock().unwrap_or_else(|e| e.into_inner()).extend(again);
}

/// The placed textures asked for with filler words set, as asked
/// (address and description), counted only in diagnostics builds.
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_RAW: std::sync::Mutex<std::collections::BTreeSet<(u64, [u32; 14])>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());

/// Placed textures asked for a second time with other filler words in
/// their description: each was a second resource and host copy before the
/// filler was left out of the key ([`texture_at`]).
#[cfg(feature = "diagnostics")]
pub(super) static PLACED_TWINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// See [`PLACED_TWINS`]. Read by the memory line (`crate::copystat`).
#[cfg(feature = "diagnostics")]
pub(crate) fn placed_filler_twins() -> u64 {
    PLACED_TWINS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of title memory a texture with the resource description
/// `desc` (as words) takes where the title placed it; `None` for a buffer
/// and for a description without a size.
pub(crate) fn placed_bytes(desc: &[u32; 14]) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    footprint(&d).map(|f| f.size)
}

/// Normalizes a placed resource description for keying: words 1 and 13 are
/// struct padding (after `dimension`, and at the end) where the title leaves
/// uninitialized stack values, so two views of the same texture can differ
/// only there.
#[inline]
pub(crate) fn placed_desc_key(desc: &[u32; 14]) -> [u32; 14] {
    let mut key = *desc;
    key[1] = 0;
    key[13] = 0;
    key
}

/// The bytes of title memory the mips from `first` on of a texture with the
/// resource description `desc` take where the title placed it. A title that
/// streams textures describes every mip of them and has memory for the ones
/// it streamed in, which a view of it shows: the title puts the
/// next texture right behind a 1024x1024 one of which 128x128 is there.
/// (Taken for as long as its description, such a texture lay over its
/// neighbours: 109,638 views were taken for stale in 8 minutes and showed
/// nothing from then on, and 700 KB were read for the 12 KB there.)
pub(crate) fn placed_bytes_from(desc: &[u32; 14], first: u32) -> Option<u64> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    with_texture_layout(&d, |layout| {
        let whole = footprint_for_layout(&d, layout)?.size;
        let Some(t) = layout.filter(|t| first != 0 && t.planes.len() == 1) else {
            return Some(whole);
        };
        let bytes = t.planes[0].layout.bytes_from(first);
        Some(bytes.next_multiple_of(t.alignment.max(1)).min(whole))
    })
}

/// The first mip a placed texture's view shows. Every view kind with
/// levels has it in the same word (2D, 2D array, 3D, cube, cube array), and
/// the title's rewrite after a mip swap (`desc_rewrite_texture_srv_mip_range`
/// 0x144ECC510) writes it into each: a 2D array view also for a texture of
/// one slice (its flag at +69 bit 7).
pub(crate) fn first_mip(view: &[u32]) -> u32 {
    const TEXTURE_2D: u32 = 4;
    const TEXTURE_2D_ARRAY: u32 = 5;
    const TEXTURE_3D: u32 = 8;
    const TEXTURE_CUBE: u32 = 9;
    const TEXTURE_CUBE_ARRAY: u32 = 10;
    match *view {
        [_, TEXTURE_2D | TEXTURE_2D_ARRAY | TEXTURE_3D | TEXTURE_CUBE | TEXTURE_CUBE_ARRAY, _, _, first, ..] => {
            first.min(15)
        }
        _ => 0,
    }
}

/// The resource for a texture placed at `address` with the resource
/// description `desc` (as words), made on first use.
pub(crate) fn texture_at(address: u64, desc: &[u32; 14]) -> Option<This> {
    #[cfg(feature = "diagnostics")]
    let raw = *desc;
    let key = placed_desc_key(desc);
    // How many resources the filler alone would have added (a count for
    // the log: `placed_filler_twins`). Count even on a thread-local hit.
    #[cfg(feature = "diagnostics")]
    if raw != key {
        let mut seen = PLACED_RAW.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert((address, raw)) {
            let others = seen.range((address, [0; 14])..=(address, [u32::MAX; 14])).filter(|(_, r)| {
                let mut blank = *r;
                blank[1] = 0;
                blank[13] = 0;
                blank == key
            });
            if others.count() > 1 {
                PLACED_TWINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    let this = texture_at_cache::lookup(address, &key, texture_at_table)?;
    if !evicted_held(this) {
        return Some(this);
    }
    // A cached answer of a texture taken out at an unmap: the table's.
    texture_at_cache::handed_off(this);
    let fresh = texture_at_table(address, &key)?;
    let this = fresh.get()?;
    FRESH_PIN.try_with(|pin| pin.replace(Some(fresh))).ok()?;
    Some(this)
}

pub(super) fn texture_at_table(address: u64, desc: &[u32; 14]) -> Option<Arc<Placed>> {
    let found = PLACED_TEXTURES.read().unwrap_or_else(|e| e.into_inner())
        .get(&address).and_then(|v| v.get(desc)).cloned();
    let entry = found.unwrap_or_else(|| {
        let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        let (by_desc, first) = map.descriptions(address);
        let entry = by_desc.entry(*desc).or_default().clone();
        drop(map);
        if first {
            let was_streamed = streamed(address);
            PLACED_SCAN.lock().unwrap_or_else(|e| e.into_inner()).push_back((address, was_streamed));
        }
        entry
    });
    let object = entry.object.get_or_init(|| make_placed(address, desc).map_or(0, |p| p as usize));
    if *object == 0 {
        // A refusal is retryable. A concurrent retry may already have won.
        let mut map = PLACED_TEXTURES.write().unwrap_or_else(|e| e.into_inner());
        if let Some(by_desc) = map.get_mut(&address)
            && by_desc.get(desc).is_some_and(|p| Arc::ptr_eq(p, &entry))
        {
            by_desc.remove(desc);
        }
        return None;
    }
    Some(entry)
}

#[test]
pub(super) fn concurrent_placed_misses_share_one_identity() {
    let memory = Box::new([0u8; 256]);
    let address = memory.as_ptr() as u64;
    let desc = [3, 0, 0, 0, 4, 0, 4, 0x10001, 28, 1, 0, 0, 0, 0];
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8).map(|_| scope.spawn(|| {
            start.wait();
            texture_at(address, &desc).unwrap() as usize
        })).collect();
        let results: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
        assert!(results.iter().all(|&p| p == results[0]));
    });
    let entries = PLACED_TEXTURES.write().unwrap().remove(&address).unwrap();
    PLACED_SCAN.lock().unwrap().retain(|&(a, _)| a != address);
    assert_eq!(entries.len(), 1);
    let object = entries[&desc].get().unwrap() as usize;
    drop(entries);
    assert!(!textures().objects.contains(&object));
}

#[cfg(test)]
pub(crate) fn texture_at_address_for_test(address: u64, format: u32, flags: u32, size: [u32; 2]) -> This {
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: u64::from(size[0]), height: size[1], depth_or_array_size: 1,
        mip_levels: 1, format, sample_count: 1, sample_quality: 0, layout: 0, flags,
    };
    let mut this = std::ptr::null();
    let hr = create_at_address(std::ptr::null(), address, &desc, 0, std::ptr::null(), &RESOURCE_IIDS[0], &mut this);
    assert_eq!(hr, S_OK);
    this
}

/// A square depth texture that shaders also write, created in the unordered
/// access layout as the title creates its shadow maps.
#[cfg(test)]
pub(crate) fn shadow_map_for_test(address: u64, side: u32) -> This {
    const D32_FLOAT: u32 = 40;
    const DEPTH_AND_UNORDERED: u32 = 6;
    let desc = ResourceDesc {
        dimension: 3, alignment: 0, width: u64::from(side), height: side, depth_or_array_size: 1,
        mip_levels: 1, format: D32_FLOAT, sample_count: 1, sample_quality: 0, layout: 0, flags: DEPTH_AND_UNORDERED,
    };
    let mut this = std::ptr::null();
    let layout = crate::barriers::LAYOUT_UNORDERED_ACCESS;
    let hr = create_at_address(std::ptr::null(), address, &desc, layout, std::ptr::null(), &RESOURCE_IIDS[0], &mut this);
    assert_eq!(hr, S_OK);
    this
}

#[cfg(test)]
pub(crate) fn placed_view_for_test(address: u64, format: u32, size: [u32; 2]) -> This {
    texture_at(address, &[3, 0, 0, 0, size[0], 0, size[1], 0x10001, format, 1, 0, 0, 0, 0]).expect("a placed view")
}

#[cfg(test)]
#[inline(never)]
pub(crate) fn release_paging_test_texture(this: This) {
    assert_eq!(resource_release(this), 0);
}

#[cfg(test)]
pub(crate) fn placed_keys_at(address: u64) -> Option<Vec<[u32; 14]>> {
    let map = PLACED_TEXTURES.read().unwrap();
    map.get(&address).map(|d| d.keys().copied().collect())
}

#[cfg(test)]
pub(crate) fn forget_placed(address: u64) {
    PLACED_TEXTURES.write().unwrap().remove(&address);
    PLACED_SCAN.lock().unwrap().retain(|&(a, _)| a != address);
}

/// A table entry at `address` for which no texture is made (none is read).
#[cfg(test)]
pub(crate) fn place_unmade(address: u64, desc: [u32; 14]) {
    PLACED_TEXTURES.write().unwrap().descriptions(address).0.insert(desc, Arc::new(Placed::default()));
}

/// The warm pool hands a freed block's address out again first, and the
/// scan keeps an address mapped again: the texture placed there before
/// stayed for the run. Let go at the unmap, a new texture at the same
/// address is the only one there.
#[test]
pub(super) fn unmapped_placed_textures_go_before_their_address_is_handed_out_again() {
    let memory = Box::new([0u8; 4096]);
    let address = memory.as_ptr() as u64;
    let old = [3, 0, 0, 0, 4, 0, 4, 0x10001, 28, 1, 0, 0, 0, 0];
    let object = texture_at(address, &old).unwrap();
    texture_at_cache::handed_off(object);
    // The scan was never going to see it (the memory is "mapped" again).
    assert!(textures().objects.contains(&(object as usize)));
    let evicted = placed_unmapped_take(address, 4096);
    assert!(!evicted.is_empty());
    // Out of the table at once; the address stays, empty, for the scan.
    assert_eq!(placed_keys_at(address), Some(Vec::new()));
    assert!(PLACED_TEXTURES.read().unwrap().within(address, address + 1) == [address]);
    drop(evicted);
    assert!(!textures().objects.contains(&(object as usize)));
    // The block is handed out again, for a texture of another shape.
    let new = [3, 0, 0, 0, 8, 0, 8, 0x10001, 28, 1, 0, 0, 0, 0];
    let again = texture_at(address, &new).unwrap();
    texture_at_cache::handed_off(again);
    assert_eq!(placed_keys_at(address), Some(vec![new]));
    // Its address was not queued for the scan a second time.
    assert_eq!(PLACED_SCAN.lock().unwrap().iter().filter(|&&(a, _)| a == address).count(), 1);
    // The same description again is a new texture, not the old one.
    drop(placed_unmapped_take(address, 1));
    let third = texture_at(address, &old).unwrap();
    texture_at_cache::handed_off(third);
    assert_eq!(placed_keys_at(address), Some(vec![old]));
    forget_placed(address);
    assert!(!textures().objects.contains(&(third as usize)));
}

/// Entries never made (or whose making is not done) went round the scan
/// for good; at the unmap they go. Only the range is looked at, and an
/// entry a thread holds goes from the table too, living on with its
/// holder.
#[test]
pub(super) fn unmapped_range_takes_unmade_entries_and_held_ones() {
    // Addresses nothing maps: no texture is made for them.
    let base = 0x7ff0_dead_0000_u64;
    let desc = |n: u32| [3, 0, 0, 0, n, 0, n, 0x10001, 28, 1, 0, 0, 0, 0];
    let held = Arc::new(Placed::default());
    {
        let mut map = PLACED_TEXTURES.write().unwrap();
        for (i, at) in [base, base + 0x1000, base + 0x2000].into_iter().enumerate() {
            map.descriptions(at).0.insert(desc(4 + i as u32), Arc::new(Placed::default()));
        }
        map.descriptions(base + 0x1000).0.insert(desc(64), held.clone());
    }
    let evicted = placed_unmapped_take(base + 0x1000, 0x1000);
    // The unused one to retire; the held one only out of the table.
    assert_eq!((evicted.changed.clone(), evicted.removed.len()), (vec![base + 0x1000], 1));
    assert_eq!(Arc::strong_count(&held), 1);
    drop(evicted);
    assert_eq!(placed_keys_at(base), Some(vec![desc(4)]));
    assert_eq!(placed_keys_at(base + 0x1000), Some(Vec::new()));
    assert_eq!(placed_keys_at(base + 0x2000), Some(vec![desc(6)]));
    // Nothing waits for a sweep.
    assert!(!PLACED_UNMAPPED_LATER.lock().unwrap().iter().any(|e| e.0 == base + 0x1000));
    sweep_placed_unmapped(crate::frame::current());
    let weak = Arc::downgrade(&held);
    drop(held);
    assert!(weak.upgrade().is_none());
    // Nothing for an empty range; the rest go with theirs.
    assert!(placed_unmapped_take(base, 0).is_empty());
    placed_unmapped(base, 0x3000);
    for at in [base, base + 0x1000, base + 0x2000] {
        assert_eq!(placed_keys_at(at), Some(Vec::new()));
        forget_placed(at);
    }
    assert!(PLACED_TEXTURES.read().unwrap().within(base, base + 0x3000).is_empty());
}

/// Every entry goes at the unmap; one a thread holds is not retired
/// but refused to lookups while it lives, and forgotten once it drops.
#[test]
pub(super) fn unmap_takes_held_entries_and_refuses_their_cached_answers() {
    let mut map: FastMap<[u32; 14], Arc<u32>> = FastMap::default();
    let pinned = Arc::new(7);
    map.insert([1; 14], Arc::new(5));
    map.insert([2; 14], pinned.clone());
    let (removed, held) = take_all(map);
    assert_eq!(removed, [5]);
    assert_eq!(held.len(), 1);
    assert_eq!(held[0].upgrade().as_deref(), Some(&7));
    drop(pinned);
    assert!(held[0].upgrade().is_none());

    // A held entry with a made object (a stand-in pointer: never released,
    // the object is only compared).
    let fake = 0x7ff0_beef_0000_usize as This;
    assert!(!evicted_held(fake));
    let entry = Arc::new(Placed::default());
    entry.object.set(fake as usize).unwrap();
    note_evicted_held(vec![Arc::downgrade(&entry)]);
    assert!(evicted_held(fake));
    assert!(!evicted_held(0x7ff0_beef_1000_usize as This));
    // Forgotten as it drops (with nothing to release).
    let mut entry = Arc::into_inner(entry).unwrap();
    entry.object.take();
    assert!(entry.get().is_none());
    drop(entry);
    assert!(!evicted_held(fake));
    assert!(EVICTED_HELD.lock().unwrap().iter().all(|w| w.strong_count() > 0));
}

#[test]
pub(super) fn last_anchor_detaches_placed_views_and_tick_reaps_weak_pins() {
    let memory = Box::new([0u8; 256]);
    let at = memory.as_ptr() as u64;
    let view_desc = [3, 0, 0, 0, 4, 0, 4, 0x10001, 28, 1, 0, 0, 0, 0];
    // SAFETY: view_desc is a complete texture description.
    let desc = unsafe { view_desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let make_anchor = || {
        let mut out = std::ptr::null();
        let heap = HeapProperties { kind: 0, cpu_pages: 0, pool: 0, creation_nodes: 0, visible_nodes: 0 };
        assert_eq!(
            hand_out_resource(
                desc,
                heap,
                0,
                Backing::Address(at as *mut u8),
                0,
                std::ptr::null(),
                &[],
                &RESOURCE_IIDS[0],
                &mut out,
            ),
            S_OK
        );
        Held(out)
    };
    let first = make_anchor();
    let last = make_anchor();
    let pinned = texture_at_table(at, &view_desc).unwrap();
    let this = pinned.get().unwrap();
    drop(first);
    assert!(placed_keys_at(at).is_some(), "view stays while another anchor lives");
    if drop_evict() {
        drop(last);
        assert!(placed_keys_at(at).is_none(), "last anchor detaches placed view");
        assert!(EVICTED_ANY.load(Ordering::Acquire));
        reap_evicted_held_tick();
        assert!(EVICTED_HELD.lock().unwrap().iter().any(|w| w.upgrade().and_then(|p| p.get()) == Some(this)));
        drop(pinned);
        reap_evicted_held_tick();
        assert!(!EVICTED_HELD.lock().unwrap().iter().any(|w| w.upgrade().and_then(|p| p.get()) == Some(this)));
    } else {
        drop(last);
        assert!(placed_keys_at(at).is_some(), "disabled drop eviction keeps view");
        drop(pinned);
        forget_placed(at);
    }
    PLACED_SCAN.lock().unwrap().retain(|&(a, _)| a != at);
}

#[test]
pub(super) fn placed_table_keeps_its_addresses_in_order() {
    let mut t = PlacedTable::default();
    for at in [30, 10, 20] {
        assert!(t.descriptions(at).1);
    }
    let (entries, first) = t.descriptions(10);
    assert!(!first);
    entries.insert([1; 14], Arc::new(Placed::default()));
    assert_eq!(t.within(10, 30), [10, 20]);
    assert_eq!(t.within(0, u64::MAX), [10, 20, 30]);
    assert!(t.within(20, 20).is_empty() && t.within(30, 10).is_empty());
    assert_eq!(t.remove(&20).map(|d| d.len()), Some(0));
    assert!(t.remove(&20).is_none());
    assert_eq!(t.within(0, 40), [10, 30]);
    assert_eq!(t.values().map(|d| d.len()).sum::<usize>(), 1);
    assert!(t.get(&10).is_some() && t.get(&20).is_none());
}

pub(super) fn make_placed(address: u64, desc: &[u32; 14]) -> Option<This> {
    // SAFETY: 56 bytes in the description's layout.
    let d = unsafe { desc.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    if d.dimension == BUFFER {
        return None;
    }
    let mut out = std::ptr::null();
    let made = create_at_address_inner(
        std::ptr::null(),
        address,
        &d,
        0,
        std::ptr::null(),
        &RESOURCE_IIDS[0],
        &mut out,
        true,
    );
    if made != S_OK || out.is_null() {
        return None;
    }
    crate::texture::placed_in_host_written(address, desc);
    // Views placed at the memory of the title's own object there show what
    // that object's events put there: so does this texture's host copy.
    if fills(&d) {
        let covered = ADDRESSED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&address)
            .into_iter()
            .flatten()
            .any(|&o| evented(o as This) && footprint(&resource(o as This).desc).is_some_and(|f| within(out, f.size)));
        if covered {
            resource(out).host.evented.store(true, std::sync::atomic::Ordering::Relaxed);
            crate::texevents::object_created(out, Creation::PlacedView);
        }
    }
    Some(out)
}
