//! Textures driven by the title's events: placed views, and texture
//! objects the title fills. Textures the host writes hold what the host
//! wrote (`crate::texture`), but for a lock of the title's that writes one
//! ([`lock_written`]).
//!
//! A texture the title places in memory and views with device method 0x230
//! changes only at an event of the title's: the view's creation
//! (`tex_init_loaded_q`, `tex_create`), its rewrite with another first
//! level, and the release of its memory (a placed chunk's release, the
//! pager's unmap). Here:
//!
//! - At a 0x230 call with a texture view ([`placed`]) the host texture
//!   holding exactly the levels the view shows is described (a registry
//!   entry by start address), or the entry's own is to be filled again for
//!   the same description and first level, and its upload is queued in
//!   event order. After the call the texture is made by the first that
//!   needs it ([`Hosted`]), and the levels' bytes are read from the address
//!   the view names and detiled into upload memory, by the layer's texture
//!   thread or by the drain that reaches the upload first ([`Late`]): the
//!   title keeps the memory a view names as it is until it releases it.
//! - A submission puts the queued copies on the host queue ahead of its
//!   lists (`Host::texture_send`, [`take`]), then makes the slots the events
//!   wrote. A slot that shows the same texture at other levels keeps
//!   showing it until every list that can read the slot is ordered after
//!   the new texture's copy ([`hold`], on every path that makes a slot).
//! - Every host view of such a record ([`lookup`]) is the entry's texture,
//!   found by address and description; no title memory is read for it.
//! - A release takes the entries starting in the range out, and the slots
//!   showing their textures are made null at the next drain. Releases: a
//!   placed chunk's, the pager's unmap, and a mip handle's release.
//!
//! A view of memory where a texture object lies (one the title created at
//! that address, or one the host writes) is not the registry's ([`takes`]):
//! its texture is the one `crate::resource::texture_at` makes for it, filled
//! at that object's events (below), or brought from the texture the host
//! writes there (`crate::texture::alias`).
//!
//! Streamed mip levels are held under handles (`crate::mips`), not in title
//! memory. A handle's shown texture is an entry of the registry keyed by
//! the handle (no address is a handle): [`lookup`], [`hold`] and [`linger`]
//! serve its views as any entry's; a texture given to a handle
//! before any drain sent its copies waits behind the entry until one does
//! ([`handle_shows`]). Its uploads and card copies
//! are `crate::mips`' own; no title memory is read for it. One host texture
//! may be the entry of several handles at once, or leave the registry and
//! come back under another handle (`crate::mips`, the kept textures): its
//! drain state (`ready`, `sent`) is the texture's and stays true, as nothing
//! writes it once a handle has shown it; `left` is the registry's, true
//! when the last entry holding it has left.
//!
//! Texture objects the title fills (resource objects: created at an
//! address, committed or in a heap, with no target, depth or unordered
//! flag) take their contents from the title's events too
//! (`crate::resource` `evented`), and so do the textures made for views
//! the title places at the memory of its own object there. A host copy of
//! such a texture is filled whole from its memory when it is made
//! ([`object_made`]: at its first use; when it has both a statement and a
//! slot of the view heap waiting for it, whichever comes second, [`feed`]
//! and `crate::descriptor` `WAITING`; the memory holds what the texture's
//! last event left, the initial data its creation tiled in for the first),
//! and again at each event:
//! the last Unmap of the Maps open on it after a lock that may have
//! written ([`object_unmapped`], the lock's mode left by the detour on
//! `tex_unlock`), and the video write-back. Video planes are texture
//! objects the decoder writes through pointers it keeps, with no lock: at
//! the player's write-back of a decoded set ([`video_written`], a detour on
//! `tex_bink_writeback_frame_planes`) each present plane is read whole at
//! its window-B address. Every such upload goes into the host copies of
//! the textures the title fills at the address (the title's own object and
//! the textures placed views of its memory show), ahead of the next
//! submission's lists (`Host::object_send`,
//! [`take_objects`]); from it a host copy is fed ([`serves`]). Until its
//! first event a host copy holds zeros.
//!
//! A texture whose contents are the host's (a target or unordered access
//! flag, or written by a host copy or resolve) is not filled from title
//! memory, with one exception: the title's lock that writes it. The last
//! Unmap of a lock whose mode may write (as `tex_unlock` states it) says the
//! texture's memory holds its contents then, whoever wrote it before; the
//! memory goes up whole into the texture's own host copy as for a texture
//! the title fills, and a host copy made after it is filled from it
//! ([`lock_written`]). The texture stays the host's otherwise.
//!
//! The registry's host textures are made in the copy state and leave each
//! drain in their resting state ([`Hosted::rest`]: shader read; for a
//! loaded handle's, shader read and copy source). No barrier of the title's
//! is passed to them and no list moves them, but for a loaded handle's
//! texture under a resource object of the title's (`crate::resource`
//! `at_handle`): a list moves that one for a use its resting state does
//! not hold, and back before it closes (`HostList::own_use`).
//!
//! The queue's lock protects the queue: upload memory is made with no lock
//! held and installed under the lock afterwards, what was decided before
//! decided again there ([`upload_then`]).

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;

mod shapes;
mod hosted;
mod pending_reads;
mod arena;
mod statements;
mod find;
mod holds;
mod video;
mod objects;
mod drain;
mod check;

pub(crate) use shapes::*;
pub(crate) use hosted::*;
pub(crate) use pending_reads::*;
use arena::*;
pub(crate) use statements::*;
pub(crate) use find::*;
pub use holds::*;
pub use video::*;
pub use objects::*;
pub(crate) use drain::*;
pub(crate) use check::*;

const BUFFER: u32 = 1;

// The most upload bytes that wait for a submission ([`upload_bound`]); past
// it an event's bytes are read and detiled at the drain instead.
// `LARP_TEX_UPLOAD_BOUND_MB` (64 to 1024 MiB) sets it; by default 256 MiB,
// 128 MiB on a card under 10 GiB or a PC with 16 GiB of memory or less,
// where a backlog of a fast drive's uploads competes with the streamed
// textures themselves (after larp-more-better v0.6.3, GPL-3.0-or-later).
const DEFAULT_BOUND_MB: u64 = 256;
const SMALL_BOUND_MB: u64 = 128;
const SMALL_CARD: u64 = 10 << 30;
const SMALL_RAM: u64 = 16 << 30;

fn default_bound_mb(dedicated: Option<u64>, ram: Option<u64>) -> u64 {
    let small = dedicated.is_some_and(|d| d != 0 && d < SMALL_CARD) || ram.is_some_and(|r| r != 0 && r <= SMALL_RAM);
    if small { SMALL_BOUND_MB } else { DEFAULT_BOUND_MB }
}

fn parse_upload_bound_mb(raw: Option<&str>, default_mb: u64) -> u64 {
    raw.and_then(|v| v.trim().parse::<u64>().ok()).map_or(default_mb, |mb| mb.clamp(64, 1024))
}

fn total_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: a struct of the size it says.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    (ok && m.ullTotalPhys > 0).then_some(m.ullTotalPhys)
}

/// The upload bound in bytes, decided once the card is known.
fn upload_bound() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    if let Some(&bytes) = BYTES.get() {
        return bytes;
    }
    let dedicated = crate::host::host().map(|h| h.adapter_memory());
    let Some(dedicated) = dedicated else {
        // Before the device: the old fixed bound, not remembered.
        return DEFAULT_BOUND_MB << 20;
    };
    *BYTES.get_or_init(|| {
        let default_mb = default_bound_mb(Some(dedicated), total_ram());
        let mb = parse_upload_bound_mb(std::env::var("LARP_TEX_UPLOAD_BOUND_MB").ok().as_deref(), default_mb);
        if mb != DEFAULT_BOUND_MB {
            tracing::info!(bound_mb = mb, default_mb, "texture events: queued upload bound (LARP_TEX_UPLOAD_BOUND_MB)");
        }
        mb << 20
    })
}
/// Upload memory is cut from buffers of this size; a request over
/// [`OWN_UPLOAD`] gets a buffer of its own.
const ARENA: u64 = 32 << 20;
const OWN_UPLOAD: u64 = 8 << 20;
/// `D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT`.
const PLACEMENT: u64 = 512;
/// The host's shader-read state for textures.
const SHADER_READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Whether `view` is the registry's: a shader view of a texture placed in
/// memory where no texture object lies, or of a mip handle
/// (`crate::mips`).
pub(crate) fn takes(view: &View) -> bool {
    matches!(view, View::Placed(false, r, d) if r[0] != BUFFER
        && (crate::mips::is_handle(address(d)) || crate::resource::object_at(address(d)).is_none()))
}

/// How the levels of a texture of one description, from one first level,
/// go from title memory to the host.
pub(crate) struct Shape {
    /// The console layout of the full description, plane 0.
    layout: larp_formats::texture::Layout,
    /// The title level that is the host texture's level 0.
    base: u32,
    /// The first title level uploaded: the view's first level, or 0 where
    /// the layout does not put the levels from it at the start.
    held: u32,
    /// The host texture's levels.
    levels: u32,
    /// The bytes from the address that hold the uploaded levels: what the
    /// detiling is handed (the whole layout where the levels are one run
    /// per slice).
    size: usize,
    /// The pieces of those bytes read from title memory, (offset, length):
    /// one run from 0. The rest of the `size` bytes is not read.
    runs: Vec<(u64, u64)>,
    /// The bytes of the levels shown: the entry's range.
    len: u64,
    /// The host texture's description (the title's from `base` on).
    desc: [u32; 14],
    footprints: OnceLock<Option<Footprints>>,
    /// Single-subresource queries with zero base offset, shared by all
    /// mip handles of this exact description and first level.
    mip_footprints: OnceLock<Box<[OnceLock<MipFootprint>]>>,
}

pub(crate) type MipFootprint = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64, u64);

/// The uploaded subresources as the host lays them out for a copy (offsets
/// from the upload memory's start), and their bytes.
struct Footprints {
    parts: Vec<crate::texture::Part>,
    subresources: Vec<u32>,
    total: u64,
}

impl Shape {
    /// The console layout of the full description.
    pub(crate) fn layout(&self) -> &larp_formats::texture::Layout {
        &self.layout
    }

    /// The title level that is the host texture's level 0, and the first
    /// title level it holds.
    pub(crate) fn levels(&self) -> (u32, u32) {
        (self.base, self.held)
    }

    /// The footprints, worked out from the description of its host
    /// textures (`host`, [`Hosted`]'s).
    fn footprints(&self, host: &D3D12_RESOURCE_DESC) -> Option<&Footprints> {
        self.footprints.get_or_init(|| footprints(host, self.held - self.base, self.base)).as_ref()
    }

    /// Unlike the packed event layout, each mip needs its exact individual
    /// byte count, including the unpadded last row. Never wait for a driver
    /// call by a detile thread while holding the mip registry's write lock.
    pub(crate) fn mip_footprint(&self, sub: u32, query: impl FnOnce() -> Option<MipFootprint>) -> Option<MipFootprint> {
        // Bound each cached table even for large arrays.
        let cells = self.mip_footprints.get_or_init(|| {
            let count = self.levels.saturating_mul(self.layout.slices.max(1)).min(64);
            (0..count).map(|_| OnceLock::new()).collect()
        });
        let Some(cell) = cells.get(sub as usize) else { return query() };
        if let Some(part) = cell.get() {
            return Some(*part);
        }
        let part = query()?;
        let _ = cell.set(part);
        Some(part)
    }

    /// Whether the levels it shows, at `start`, meet `[from, to)`.
    fn meets(&self, start: u64, from: u64, to: u64) -> bool {
        if self.runs.len() > 1 {
            self.runs.iter().any(|&(at, len)| start + at < to && start + at + len > from)
        } else {
            start < to && start + self.len.max(1) > from
        }
    }
}

/// Exact membership for the descriptor paths that mostly ask about buffer
/// slots. Only the registry writes it. A slot keeps the same cell as long
/// as any flag is set, even across a rebind, release or transfer to a freed
/// hold. Readers never follow a pointer into a map or touch a texture.
mod slots {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) const SHOWN: u64 = 1;
    pub(super) const HELD: u64 = 2;
    pub(super) const FREED: u64 = 4;
    pub(super) const WRITTEN: u64 = 8;
    pub(super) const CHANGING: u64 = 16;
    /// With [`SHOWN`]: the texture's memory was released.
    pub(super) const LINGERS: u64 = 32;
    const FLAGS: u64 = SHOWN | HELD | FREED | WRITTEN | CHANGING | LINGERS;
    const BITS: u32 = 15;

    // Multiplication by an odd number permutes u64. The bucket takes the
    // high bits and the tag keeps all remaining bits, leaving room for the
    // flags even for unaligned handles. Zero flags alone mean vacant.
    fn locate(handle: u64) -> (&'static Cell, u64) {
        static TABLE: [Cell; 1 << BITS] = [const { Cell::new() }; 1 << BITS];
        let hash = handle.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (&TABLE[(hash >> (64 - BITS)) as usize], hash << BITS)
    }

    // Overflow cells stay linked and are reused up to the bucket's peak
    // occupancy. OnceLock::get never waits, even during first publication.
    struct Cell {
        word: AtomicU64,
        next: OnceLock<Box<Cell>>,
    }

    impl Cell {
        const fn new() -> Self {
            Self { word: AtomicU64::new(0), next: OnceLock::new() }
        }

        fn read(&self, tag: u64) -> u64 {
            let mut cell = self;
            loop {
                let word = cell.word.load(Ordering::Acquire);
                if word != 0 && word & !FLAGS == tag {
                    return word & FLAGS;
                }
                let Some(next) = cell.next.get() else { return 0 };
                cell = next;
            }
        }

        fn publish(&self, tag: u64, flags: u64) {
            let mut cell = self;
            let mut vacant = None;
            loop {
                let word = cell.word.load(Ordering::Relaxed);
                if word == 0 {
                    vacant.get_or_insert(cell);
                } else if word & !FLAGS == tag {
                    if word & FLAGS != flags {
                        cell.word.store(if flags == 0 { 0 } else { tag | flags }, Ordering::Release);
                    }
                    return;
                }
                let Some(next) = cell.next.get() else { break };
                cell = next;
            }
            // Search past holes before reusing one. Moving a live tag
            // behind a reader's back could give it a false negative.
            if flags != 0 {
                let at = vacant.unwrap_or_else(|| cell.next.get_or_init(|| Box::new(Cell::new())));
                at.word.store(tag | flags, Ordering::Release);
            }
        }
    }

    #[inline]
    pub(super) fn get(handle: u64) -> u64 {
        let (cell, tag) = locate(handle);
        cell.read(tag)
    }

    // A claim for this exact handle requires a locked recheck. Keep the
    // lookup itself lock-free even while the drain holds LINGER.
    #[inline]
    pub(super) fn may_have(handle: u64, flags: u64) -> bool {
        get(handle) & (flags | CHANGING) != 0
    }

    pub(super) fn publish(handle: u64, flags: u64) {
        let (cell, tag) = locate(handle);
        cell.publish(tag, flags);
    }

    #[cfg(test)]
    pub(super) fn collisions<const N: usize>(base: u64) -> [u64; N] {
        let mut handles = (base..).step_by(32).filter(|&h| std::ptr::eq(locate(h).0, locate(base).0));
        std::array::from_fn(|_| handles.next().unwrap())
    }

    #[test]
    fn collisions_reuse_holes_without_moving_live_slots() {
        let cell = Cell::new();
        let (a, b, c) = (0, 1 << BITS, 2 << BITS);
        cell.publish(a, SHOWN);
        cell.publish(b, HELD);
        cell.publish(a, 0);
        cell.publish(b, FREED);
        assert_eq!(cell.read(a), 0);
        assert_eq!(cell.read(b), FREED);
        cell.publish(c, SHOWN | HELD);
        assert_eq!(cell.read(c), SHOWN | HELD);
        assert_eq!(cell.next.get().unwrap().read(b), FREED);
        assert!(cell.next.get().unwrap().next.get().is_none());
        cell.publish(b, 0);
        assert_eq!(cell.read(b), 0);
    }
}

#[derive(Default)]
struct Registry {
    entries: BTreeMap<u64, Entry>,
    /// Title slots whose host slot shows a texture of the registry: by
    /// handle the view it was made from, and by address the handles and
    /// textures.
    // Slot and handle lookups are exact. Only entries and by_address need
    // ordered ranges when the title releases an address interval.
    by_handle: crate::host::FastMap<u64, Shown>,
    /// Kept in handle order for the drain. Changes to the slot and its
    /// holds are one registry transaction, including on overlapping heaps.
    held: BTreeMap<u64, Held>,
    freed: crate::host::FastMap<u64, Freed>,
    /// Title slots whose record a texture event wrote (device 0x230 through
    /// [`placed`]: the title's own view slot of the texture), with that
    /// record's key (`descriptor::record_key`). A record copied into a slot
    /// is not the slot's own ([`hold`]).
    written: crate::host::FastMap<u64, u64>,
    by_address: BTreeMap<u64, Vec<(u64, Arc<Hosted>)>>,
    /// Title slots whose host slot still shows a texture whose memory the
    /// title released ([`release`]): the view it was made from and the
    /// texture, until the slot is made again or made null ([`linger`]). The
    /// console's slot names the released memory until the title writes it.
    lingering: crate::host::FastMap<u64, (Shown, Arc<Hosted>)>,
    /// By mip handle, in the order exchanged: the entries that wait behind
    /// the handle's entry until a drain has sent their texture's copies
    /// ([`handle_shows`], [`handles_sent`]).
    waiting: crate::host::FastMap<u64, Vec<Entry>>,
    /// Where the check goes on.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    cursor: u64,
}

impl Registry {
    fn publish_slot(&self, handle: u64) {
        let mut flags = 0;
        if self.by_handle.contains_key(&handle) {
            flags |= slots::SHOWN;
        } else if self.lingering.contains_key(&handle) {
            flags |= slots::SHOWN | slots::LINGERS;
        }
        if self.held.contains_key(&handle) {
            flags |= slots::HELD;
        }
        if self.freed.contains_key(&handle) {
            flags |= slots::FREED;
        }
        if self.written.contains_key(&handle) {
            flags |= slots::WRITTEN;
        }
        slots::publish(handle, flags);
    }

    /// The slot is made from `view` of the texture `found` has, or (none)
    /// shows no texture of the registry. Reuse its position if the caller
    /// already found it under this same registry lock.
    fn show(&mut self, handle: u64, view: &View, found: &Found, position: Option<usize>) {
        let (Ok((hosted, resolved)), View::Placed(_, resource, desc)) = (&found.texture, view) else {
            self.forget_slot(handle);
            return;
        };
        let at = address(desc);
        let mut words = [0; 10];
        words.copy_from_slice(&desc[..10]);
        let shown =
            Shown { address: at, key: crate::resource::placed_desc_key(resource), view: words, resolved: *resolved };
        // A mip change often rebinds the same slot at the same address.
        // Preserve the reverse index and its allocation in this common case.
        if let Some(old) = self.by_handle.get_mut(&handle)
            && old.address == at
            && let Some(slots) = self.by_address.get_mut(&at)
            && let Some(at) = position
                .filter(|&i| slots.get(i).is_some_and(|(slot, _)| *slot == handle))
                .or_else(|| slots.iter().position(|(slot, _)| *slot == handle))
        {
            *old = shown;
            let texture = &mut slots[at].1;
            if !Arc::ptr_eq(texture, hosted) {
                *texture = hosted.clone();
            }
            // Match forget_slot followed by push, including the order in
            // which the next drain will remake the other copied slots.
            if at + 1 < slots.len() {
                slots[at..].rotate_left(1);
            }
            return;
        }
        self.forget_slot(handle);
        self.by_handle.insert(handle, shown);
        self.by_address.entry(at).or_default().push((handle, hosted.clone()));
    }

    fn forget_slot(&mut self, handle: u64) {
        self.lingering.remove(&handle);
        let Some(Shown { address: at, .. }) = self.by_handle.remove(&handle) else { return };
        if let Some(slots) = self.by_address.get_mut(&at) {
            slots.retain(|(h, _)| *h != handle);
            if slots.is_empty() {
                self.by_address.remove(&at);
            }
        }
    }

    /// No entry at `address` after an event that makes none; the event is
    /// the address's last view write. The staged views' entries of the
    /// views written there before it end (`crate::descriptor::stage::left`).
    fn unplace(&mut self, address: u64) {
        self.remove_entry(address);
        crate::descriptor::stage::left(address, address + 1);
    }

    /// The entry at `address` leaves the registry, and those waiting
    /// behind it (a mip handle's, [`handle_shows`]).
    fn remove_entry(&mut self, address: u64) {
        if let Some(e) = self.entries.remove(&address) {
            e.hosted.leave();
        }
        if !self.waiting.is_empty()
            && let Some(waiting) = self.waiting.remove(&address)
        {
            for e in waiting {
                e.hosted.leave();
            }
        }
    }

    /// The starts of the entries whose range meets `[start, end)`.
    fn meeting(&self, start: u64, end: u64) -> Vec<u64> {
        let mut hit = Vec::new();
        self.each_meeting(start, end, |a, _| hit.push(a));
        hit
    }

    /// [`Registry::meeting`] without a list: `f(start, entry)` for each, in
    /// address order. A placement event (thousands a second while the title
    /// streams) asks it under the registry lock, mostly to find only its own
    /// entry: no allocation and no second lookup per entry met.
    fn each_meeting(&self, start: u64, end: u64, mut f: impl FnMut(u64, &Entry)) {
        if let Some((&a, e)) = self.entries.range(..start).next_back()
            && e.shape.meets(a, start, end)
        {
            f(a, e);
        }
        for (&a, e) in self.entries.range(start..end) {
            f(a, e);
        }
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

fn with_registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Registry::default))
}

/// Publish the result of every single-slot change before unlocking.
/// A decision that can create a hold or show a texture first publishes
/// CHANGING, so a teardown on an overlapping heap (separate descriptor
/// lock) cannot miss an in-progress decision. A miss before that claim
/// orders before the decision. During removal the old flags stay visible
/// until the release store, and mutating hits recheck under the lock.
fn with_slot<R>(handle: u64, f: impl FnOnce(&mut Registry) -> R) -> R {
    with_registry(|r| {
        let result = f(r);
        r.publish_slot(handle);
        result
    })
}

// Per-frame counts (diagnostics builds).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
mod at;
use at::*;

/// Diagnostics: mip streaming followed per mip slot, and the title's
/// stream-memory state, from the detours in `apps/larp` `hooks.rs`
/// (`mip_counts`). A mip slot is named by the title's index (the u16 at
/// texinfo+6, an index into `g_tex_mip_slots`). Read in the title's code.
/// A level here is a
/// level count, as the title keeps them (more is finer; 0 none).
#[cfg(feature = "diagnostics")]
pub mod mips;

#[cfg(test)]
pub(crate) mod registry_tests;

#[cfg(test)]
pub(crate) mod unfilled_tests;

#[cfg(test)]
mod slots_showing_batch_tests {
    use std::collections::BTreeMap;

    use super::{Remakes, collect_slots_showing, distinct_drain_requests, distinct_handles};

    #[test]
    fn drain_requests_are_distinct_in_first_seen_order_only_within_one_drain() {
        // A forced level refresh takes precedence over a mirror of the same
        // slot (VODKA v0.7.7 7b81822).
        let mut mirrors = vec![5, 2, 5, 3];
        let mut remakes = vec![2, 7, 3, 7];
        distinct_drain_requests(&mut mirrors, &mut remakes);
        assert_eq!(mirrors, [5]);
        assert_eq!(remakes, [2, 7, 3]);

        let mut mirrors = vec![5, 2, 5, 3];
        let mut none = Vec::new();
        distinct_drain_requests(&mut mirrors, &mut none);
        assert_eq!(mirrors, [5, 2, 3]);
        assert!(none.is_empty());

        let mut mirrors = vec![5, 2, 5, 3];
        let mut remakes = vec![2, 7, 3, 7];
        distinct_handles(&mut mirrors, Some(&mut remakes));
        assert_eq!(mirrors, [5, 2, 3]);
        assert_eq!(remakes, [7]);

        let mut ordered = vec![0, 0, 4, 6, 6, 8];
        distinct_handles(&mut ordered, None);
        assert_eq!(ordered, [0, 4, 6, 8]);

        let mut next = vec![7, 5, 7];
        distinct_handles(&mut next, None);
        assert_eq!(next, [7, 5]);

        let mut burst = (0..6904).map(|i| i % 2048).collect::<Vec<u64>>();
        let mut more = vec![2047, 3072, 0, 4096, 3072];
        distinct_handles(&mut burst, Some(&mut more));
        assert!(burst.into_iter().eq(0..2048));
        assert_eq!(more, [3072, 4096]);
    }

    #[test]
    fn collects_distinct_slots_across_addresses_and_skips_duplicates() {
        let mut by_address: BTreeMap<u64, Vec<(u64, ())>> = BTreeMap::new();
        by_address.insert(0x1000, vec![(11, ()), (12, ())]);
        by_address.insert(0x2000, vec![(12, ()), (13, ())]);
        by_address.insert(0x3000, vec![(14, ())]);

        // Duplicate address 0x1000 and shared slot 12 are each emitted once,
        // preserving first-seen order; missing address 0x9999 is ignored.
        // (larpcity/larp#5399)
        let slots = collect_slots_showing(&[0x1000, 0x9999, 0x2000, 0x1000], &by_address);
        assert_eq!(slots, vec![11, 12, 13]);
        assert!(collect_slots_showing(&[], &by_address).is_empty());
    }

    #[test]
    fn remakes_iterate_in_order_and_open_a_batch_only_while_iterated() {
        let _guard = crate::w4::TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let was = crate::w4::set_placed_srv_cache(true);
        let remakes = Remakes::new(vec![9, 4, 7], true);
        assert_eq!((remakes.len(), remakes.is_empty(), remakes.as_slice()), (3, false, &[9, 4, 7][..]));
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        let mut iter = remakes.into_iter();
        assert_eq!(crate::descriptor::drain_batch_open(), Some((true, 3)));
        assert_eq!(iter.size_hint(), (3, Some(3)));
        assert_eq!(iter.by_ref().collect::<Vec<_>>(), [9, 4, 7]);
        drop(iter);
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        let empty = Remakes::new(Vec::new(), false);
        assert!(empty.is_empty());
        assert_eq!(empty.into_iter().next(), None);
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        // The lever off: iterated without a batch.
        crate::w4::set_placed_srv_cache(false);
        let iter = Remakes::new(vec![1, 2], false).into_iter();
        assert_eq!(crate::descriptor::drain_batch_open(), None);
        assert_eq!(iter.collect::<Vec<_>>(), [1, 2]);
        crate::w4::set_placed_srv_cache(was);
    }
}

#[cfg(test)]
mod filled_tests {
    use super::shown_from_levels;
    use super::{NEVER_READ, NONE_THERE};

    #[test]
    fn views_start_at_the_first_level_with_bytes() {
        // All there, or not read yet: the levels the view holds.
        assert_eq!(shown_from_levels(0, 0, 12), 0);
        assert_eq!(shown_from_levels(2, NEVER_READ, 12), 2);
        // Not even the smallest level: as before (nothing coarser to show).
        assert_eq!(shown_from_levels(2, NONE_THERE, 12), 2);
        // Finer levels lacking: from the first one with bytes.
        assert_eq!(shown_from_levels(0, 3, 12), 3);
        assert_eq!(shown_from_levels(2, 11, 12), 11);
        // Past the host texture's levels: as before.
        assert_eq!(shown_from_levels(2, 12, 12), 2);
    }
}

#[cfg(test)]
mod retention_tests {
    use super::*;

    #[test]
    fn workers_keep_only_small_scratch_after_a_large_read() {
        let workers: Vec<_> = (0..4).map(|_| std::thread::spawn(|| {
            let data = [0x5au8; 64];
            let runs = [(0, data.len() as u64)];
            for size in [WARM_READ * 8, data.len()] {
                let (bytes, missing) = with_runs(data.as_ptr() as u64, size, &runs, Reader::Thread, |read| {
                    assert_eq!(read.len(), size);
                    read[..data.len()].to_vec()
                });
                assert_eq!(bytes, data);
                assert_eq!(missing, 0);
                READ.with(|read| assert!(read.borrow().capacity() <= WARM_READ));
            }
        })).collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn empty_object_drain_skips_lock_and_preserves_order_after_refill() {
        let batch = UploadBatch::new();
        let held = lock(&batch.items);
        assert!(batch.take().is_empty());
        drop(held);
        batch.push(10);
        batch.push(20);
        assert_eq!(batch.take(), [10, 20]);
        assert!(batch.take().is_empty());
        batch.push(30);
        assert_eq!(batch.take(), [30]);
    }

    #[test]
    fn concurrent_object_drains_lose_no_publications() {
        let batch = UploadBatch::new();
        let mut seen = Vec::new();
        std::thread::scope(|scope| {
            let producer = scope.spawn(|| {
                for i in 0..4096 {
                    batch.push(i);
                }
            });
            while !producer.is_finished() {
                seen.extend(batch.take());
                std::thread::yield_now();
            }
        });
        seen.extend(batch.take());
        assert!(seen.into_iter().eq(0..4096));
    }

    #[test]
    fn descriptor_only_events_require_a_drain() {
        let mut q = Queue::default();
        assert_eq!(q.drain_at(), u64::MAX);
        q.mirrors.push(7);
        assert_eq!(q.drain_at(), 0);
        q.mirrors.clear();
        q.remakes.push(9);
        assert_eq!(q.drain_at(), 0);
        q.remakes.clear();
        arena_tick(std::time::Instant::now());
        let now = std::time::Instant::now();
        q.last_cut = Some(now);
        assert_eq!(q.drain_at(), u64::MAX);
        assert_eq!(trim_at(None, SPARES), u64::MAX);
        assert_eq!(trim_at(Some(now), SPARES - 1), u64::MAX);
        let due = trim_at(Some(now), SPARES);
        assert!(arena_tick(now) < due);
        assert_eq!(arena_tick(now + ARENA_IDLE), due);
    }

    #[test]
    fn idle_arena_trimming_leaves_two_warm_buffers_and_live_cuts() {
        let cut = Arc::new(42);
        let mut arena = Some(cut.clone());
        assert!(trim_idle(&mut arena, SPARES - 1, ARENA_IDLE).is_none());
        assert!(trim_idle(&mut arena, SPARES, ARENA_IDLE - std::time::Duration::from_millis(1)).is_none());
        let retired = trim_idle(&mut arena, SPARES, ARENA_IDLE).unwrap();
        assert!(arena.is_none());
        assert!(Arc::ptr_eq(&retired, &cut));
        drop(retired);
        assert_eq!(Arc::strong_count(&cut), 1);
    }

    #[test]
    fn release_keeps_other_owners_and_clears_only_the_released_plane_range() {
        let mut objects = Objects::default();
        for address in [9, 10, 12, 20] {
            objects.filled.insert(address, Filled { owner: address as usize, told: true, ..Default::default() });
        }
        let video = |player, at| VideoSet { player, set: 2, planes: smallvec::smallvec![at] };
        assert!(!objects.video_set(video(1, 10)));
        assert!(objects.video_set(video(1, 10)));
        objects.video_set(video(2, 12));
        objects.video_set(video(3, 20));
        objects.open.insert(99, Open::default());
        objects.release_object(99, Some(10));
        assert!(objects.open.is_empty());
        assert!(objects.filled[&10].told);
        assert_eq!(objects.last_set.len(), 3);
        objects.release_object(10, Some(10));
        assert!(!objects.filled.contains_key(&10));
        assert_eq!(objects.last_set.len(), 2);
        objects.release_range(10, 20);
        assert_eq!(objects.filled.keys().copied().collect::<Vec<_>>(), [9, 20]);
        assert_eq!(objects.last_set.len(), 1);
        assert_eq!(objects.last_set[0].player, 3);
        for player in 4..1000 {
            objects.video_set(video(player, 0));
        }
        assert_eq!(objects.last_set.len(), 64);
    }
}

#[cfg(test)]
mod arena_tests {
    use super::{ARENA, SPARES, Short, ahead, short};

    #[test]
    fn failed_arena_creation_rechecks_space_and_permission_once() {
        use super::{Made, PLACEMENT, Want, make_upload, upload_then_with, with_queue};

        if super::registry_tests::run_isolated(
            "textures::texevents::arena_tests::failed_arena_creation_rechecks_space_and_permission_once",
        ) {
            return;
        }
        let len = PLACEMENT + 1;
        for (shared, spare, allowed) in [
            (true, true, true),
            (true, false, true),
            (false, false, true),
            (true, true, false),
        ] {
            let mut other = make_upload(Want::Arena);
            let mut calls = 0;
            let result = upload_then_with(
                len,
                shared,
                false,
                |q| allowed || q.spares.is_empty(),
                |_, (_, at, _)| at,
                |want| {
                    assert!(matches!(want, Want::Arena));
                    calls += 1;
                    // Another maker finishes while this one is outside the lock.
                    let Some(Made::Arena(mut arena)) = other.take() else { panic!("missing arena") };
                    with_queue(|q| {
                        if spare {
                            assert!(q.keep_spare(arena).is_none());
                        } else {
                            arena.used = ARENA - 2 * PLACEMENT;
                            q.arena = Some(arena);
                        }
                    });
                    None
                },
            );
            assert_eq!(calls, 1);
            let start = if spare { 0 } else { ARENA - 2 * PLACEMENT };
            assert_eq!(result, allowed.then_some(start));
            let q = with_queue(std::mem::take);
            assert!(!q.making);
            assert_eq!(q.spares.len(), usize::from(!allowed));
            assert_eq!(q.arena.map(|a| a.used), allowed.then_some(start + 2 * PLACEMENT));
        }

        let mut calls = 0;
        let miss = upload_then_with(len, true, false, |_| true, |_, _| (), |want| {
            calls += 1;
            match calls {
                1 => assert!(matches!(want, Want::Arena)),
                2 => assert!(matches!(want, Want::Own(n) if n == len)),
                _ => panic!("do not retry allocation"),
            }
            None
        });
        assert_eq!(miss, None);
        assert_eq!(calls, 2);
        assert!(!with_queue(|q| q.making));
    }

    #[test]
    fn a_small_upload_goes_up_alone_where_no_arena_can_be_made() {
        use super::{PLACEMENT, Want, make_upload, upload_then_with, with_queue};

        if super::registry_tests::run_isolated(
            "textures::texevents::arena_tests::a_small_upload_goes_up_alone_where_no_arena_can_be_made",
        ) {
            return;
        }
        let len = PLACEMENT + 1;
        let sent = upload_then_with(
            len,
            true,
            false,
            |_| true,
            // SAFETY: a live buffer.
            |_, (buffer, at, _)| (unsafe { buffer.GetDesc() }.Width, at),
            |want| match want {
                Want::Arena => None,
                Want::Own(_) => make_upload(want),
            },
        );
        let (width, at) = sent.expect("the bytes go up in a buffer of their own");
        assert!((len..ARENA).contains(&width) && at == 0);
        assert!(with_queue(|q| q.arena.is_none() && q.spares.is_empty() && !q.making));
        // The next one does not ask for the arena that was just refused.
        // (Refused now: the first buffer above took its time.)
        with_queue(|q| q.arena_refused = Some(std::time::Instant::now()));
        let mut asked = 0;
        let own = |want| {
            asked += u32::from(matches!(want, Want::Arena));
            if matches!(want, Want::Own(_)) { make_upload(want) } else { None }
        };
        assert!(upload_then_with(len, true, false, |_| true, |_, _| (), own).is_some());
        assert_eq!(asked, 0);
    }

    #[test]
    fn dedicated_uploads_bypass_an_in_progress_arena() {
        use super::{OWN_UPLOAD, Queue, Want};
        let mut q = Queue { making: true, ..Queue::default() };
        assert!(matches!(q.cut(OWN_UPLOAD, None), Err(Want::Arena)));
        let len = OWN_UPLOAD + 1;
        assert!(matches!(q.cut(len, None), Err(Want::Own(n)) if n == len));
        assert!(q.making);
    }

    #[test]
    fn a_cut_short_of_room_takes_a_spare_then_waits_then_makes() {
        // A spare first, whoever is making.
        assert_eq!(short(1, false, false), Short::Spare);
        assert_eq!(short(2, true, true), Short::Spare);
        // No spare and another making one: wait for it.
        assert_eq!(short(0, true, false), Short::Wait);
        // Nobody making, or waited out: make it.
        assert_eq!(short(0, false, false), Short::Make);
        assert_eq!(short(0, true, true), Short::Make);
    }

    #[test]
    fn early_ahead_asks_at_a_quarter_and_tops_the_spares_up() {
        assert!(!ahead(None, 0, false), "the first arena is the first cut's");
        assert!(!ahead(Some(0), 0, false));
        assert!(!ahead(Some(ARENA / 4), 0, false));
        assert!(ahead(Some(ARENA / 4 + 512), 0, false), "past a quarter");
        // A spare short of the target is made again at once, however little
        // of the current arena is cut (a spare was just installed).
        assert!(ahead(Some(0), SPARES - 1, false));
        assert!(!ahead(Some(ARENA), SPARES, false), "spares full");
        assert!(!ahead(Some(ARENA), 0, true), "one is being made");
        assert!(!ahead(Some(0), SPARES - 1, true), "one is being made");
    }
}

#[cfg(test)]
mod object_dedup_tests {
    use super::*;

    /// A copy into subresource `sub`, a square of `width` texels, from
    /// upload offset `offset`.
    fn copy(sub: u32, width: u32, offset: u64) -> ObjectCopy {
        let mut at = D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, ..Default::default() };
        at.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        (at.Footprint.Width, at.Footprint.Height, at.Footprint.Depth) = (width, width, 1);
        at.Footprint.RowPitch = width * 4;
        (sub, at)
    }

    /// (texture, copies), in recording order.
    fn run(uploads: &mut Vec<(u32, Vec<ObjectCopy>)>) {
        drop_overwritten_copies(uploads, |a, b| a.0 == b.0, |u| &mut u.1);
    }

    fn offsets(uploads: &[(u32, Vec<ObjectCopy>)]) -> Vec<(u32, Vec<(u32, u64)>)> {
        uploads.iter().map(|(t, c)| (*t, c.iter().map(|(s, at)| (*s, at.Offset)).collect())).collect()
    }

    #[test]
    fn a_whole_rewrite_of_the_same_destination_drops_only_the_earlier_copy() {
        let mut uploads = vec![
            (1, vec![copy(0, 64, 0), copy(1, 32, 100)]),
            (1, vec![copy(0, 64, 200)]),
        ];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(1, 100)]), (1, vec![(0, 200)])]);
    }

    #[test]
    fn an_upload_left_with_no_copy_goes() {
        let mut uploads = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        run(&mut uploads);
        assert_eq!(offsets(&uploads), [(1, vec![(0, 20)])]);
    }

    #[test]
    fn other_textures_between_or_other_extents_keep_every_copy() {
        // Texture 2 (which may share texture 1's memory) between them.
        let mut between = vec![(1, vec![copy(0, 64, 0)]), (2, vec![copy(0, 64, 10)]), (1, vec![copy(0, 64, 20)])];
        let expected = offsets(&between);
        run(&mut between);
        assert_eq!(offsets(&between), expected);
        // Another subresource, or a footprint of another extent, is not the
        // same destination.
        let mut other = vec![(1, vec![copy(0, 64, 0)]), (1, vec![copy(1, 64, 10), copy(0, 32, 20)])];
        let expected = offsets(&other);
        run(&mut other);
        assert_eq!(offsets(&other), expected);
    }

    #[test]
    fn within_one_upload_the_last_write_wins() {
        let mut seen = BTreeSet::new();
        let mut copies = vec![copy(0, 64, 0), copy(1, 64, 10), copy(0, 64, 20)];
        retain_object_copies(&mut copies, &mut seen);
        assert_eq!(copies.iter().map(|c| c.1.Offset).collect::<Vec<_>>(), [10, 20]);
    }

    #[test]
    fn object_copies_keep_distinct_subresources() {
        let mut seen = BTreeSet::new();
        let row = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut earlier = vec![(0, row), (1, row)];
        retain_object_copies(&mut vec![(1, row)], &mut seen);
        retain_object_copies(&mut earlier, &mut seen);
        assert_eq!(earlier.len(), 1);
        assert_eq!(earlier[0].0, 0);
    }
}

#[cfg(test)]
mod w5a_tests {
    use super::*;

    fn lingering(number: u64, since: u64) -> Lingering {
        Lingering {
            number,
            since,
            stamp: 0,
            handle: 0x1000,
            hosted: Arc::new(Hosted::described(Default::default(), [0; 14], MIP_HANDLE)),
        }
    }

    #[test]
    fn linger_waits_for_the_swap_chain_buffers() {
        assert_eq!(linger_frames_for(2), 3);
        assert_eq!(linger_frames_for(3), 3, "triple buffering lingers three frames");
        assert_eq!(linger_frames_for(4), 4);
    }

    /// The linger stamps only once its frames are by and nothing is
    /// queued ahead, with the submission after the last started, and is
    /// over only once that one has finished: never in the call that stamps.
    #[test]
    fn linger_is_two_phase_and_waits_for_queued_submissions() {
        let wait = linger_frames_for(3);
        let mut one = lingering(5, 10);
        // Frames not by yet, on a quick card: not stamped, not over.
        for frame in 10..10 + wait {
            assert!(!one.step(frame, 50, 50, wait, true));
            assert_eq!(one.stamp, 0);
        }
        // Submit-ahead busy (submissions queued, not counted): no stamp,
        // however long, however far `number` has finished.
        for frame in 10 + wait..30 {
            assert!(!one.step(frame, 50, 50, wait, false));
            assert_eq!(one.stamp, 0);
        }
        // The stamp is past everything started: not over in its own call.
        assert!(!one.step(30, 50, 50, wait, true));
        assert_eq!(one.stamp, 51);
        // A later stamp never replaces it.
        assert!(!one.step(31, 60, 50, wait, true));
        assert_eq!(one.stamp, 51);
        assert!(one.step(31, 60, 51, wait, false), "over once 51 has finished, stamping allowed or not");
    }

    #[test]
    fn linger_stamp_never_precedes_its_submission() {
        // Heard of at the drain ahead of submission 9, while `started` still
        // reads 7: the stamp is 9 at least.
        let mut one = lingering(9, 0);
        assert!(!one.step(10, 7, 8, 3, true));
        assert_eq!(one.stamp, 9);
        assert!(one.step(10, 9, 9, 3, true));
    }

    /// A1 (larp-more-better v0.6.1): passes begin past where the last one
    /// stopped and wrap, so entries at high addresses are looked at although
    /// more low ones than a pass takes never complete.
    #[test]
    fn lacking_watch_rotates_past_low_addresses_that_never_complete() {
        let mut watch = LackingWatch::new();
        for address in 0..10u64 {
            assert_eq!(watch.insert(address * 0x1000, 1), address as usize + 1);
        }
        // Inserting again keeps the first frame.
        watch.insert(0, 99);
        assert_eq!(watch.entries[&0], 1);
        let first = watch.take_batch(4);
        assert_eq!(first, [(0, false), (0x1000, false), (0x2000, false), (0x3000, false)]);
        assert_eq!(watch.commit_scan(Some(0x3000), &[]), 10);
        let second = watch.take_batch(4);
        assert_eq!(second.iter().map(|b| b.0).collect::<Vec<_>>(), [0x4000, 0x5000, 0x6000, 0x7000]);
        watch.commit_scan(Some(0x7000), &[0x5000]);
        // Wraps to the lowest after the highest.
        let third = watch.take_batch(4);
        assert_eq!(third, [(0x8000, false), (0x9000, false), (0, true), (0x1000, true)]);
        // A pass cut short resumes after the last looked at.
        watch.commit_scan(Some(0x8000), &[]);
        assert_eq!(watch.take_batch(1), [(0x9000, false)]);
        // Every entry is looked at within ceil(n / batch) passes, from anywhere.
        let mut seen = BTreeSet::new();
        for _ in 0..3 {
            let batch = watch.take_batch(4);
            let last = batch.last().map(|b| b.0);
            seen.extend(batch.into_iter().map(|b| b.0));
            watch.commit_scan(last, &[]);
        }
        assert_eq!(seen.len(), 9);
        // Complete: out, with the frames it waited.
        assert_eq!(watch.complete(0x9000, 11), Some((10, 8)));
        assert_eq!(watch.complete(0x9000, 11), None);
        let all: Vec<u64> = watch.entries.keys().copied().collect();
        assert_eq!(watch.commit_scan(None, &all), 0);
        assert!(watch.cursor.is_none());
        assert!(watch.take_batch(4).is_empty());
    }

    #[test]
    fn watch_batch_grows_with_the_backlog_within_bounds() {
        assert_eq!(watch_batch(0), 0);
        assert_eq!(watch_batch(100), 100);
        assert_eq!(watch_batch(512), WATCH_MOST_MIN);
        assert_eq!(watch_batch(1000), 500);
        assert_eq!(watch_batch(100_000), WATCH_MOST_MAX);
    }
}

#[cfg(test)]
mod pool_bound_tests {
    use super::{StagingPool, default_bound_mb, parse_bink_pool, parse_upload_bound_mb, video_pool_bucket};

    const GIB: u64 = 1 << 30;

    #[test]
    fn upload_bound_drops_to_128_mib_on_cards_under_10_gib_or_16_gib_of_ram() {
        assert_eq!(default_bound_mb(Some(16 * GIB), Some(64 * GIB)), 256, "RTX 4080, 64 GB");
        assert_eq!(default_bound_mb(Some(8 * GIB), Some(64 * GIB)), 128);
        assert_eq!(default_bound_mb(Some(16 * GIB), Some(16 * GIB)), 128);
        assert_eq!(default_bound_mb(None, None), 256);
        assert_eq!(default_bound_mb(Some(0), Some(0)), 256, "unknown is not small");
        assert_eq!(parse_upload_bound_mb(None, 256), 256);
        assert_eq!(parse_upload_bound_mb(Some(" 512 "), 256), 512);
        assert_eq!(parse_upload_bound_mb(Some("16"), 256), 64);
        assert_eq!(parse_upload_bound_mb(Some("9999"), 256), 1024);
        assert_eq!(parse_upload_bound_mb(Some("junk"), 128), 128);
    }

    #[test]
    fn bink_pool_switch_and_buckets() {
        assert!(parse_bink_pool(None));
        assert!(parse_bink_pool(Some("1")));
        assert!(!parse_bink_pool(Some("0")));
        assert!(!parse_bink_pool(Some(" off ")));
        assert_eq!(video_pool_bucket(0), None);
        assert_eq!(video_pool_bucket(1), Some(64 << 10));
        assert_eq!(video_pool_bucket(512 * 512), Some(256 << 10));
        assert_eq!(video_pool_bucket((1920 * 1080 * 3) / 2), Some(4 << 20));
        assert_eq!(video_pool_bucket((4 << 20) + 1), None);
    }

    #[test]
    fn a_pooled_staging_buffer_is_reused_only_after_its_submission_finished() {
        let mut pool: StagingPool<u32> = StagingPool::new(3, 3 << 20);
        assert!(pool.insert(1 << 20, 1, 0));
        // Busy while its upload waits for a submission, whatever has finished.
        assert!(pool.try_acquire(1 << 20, u64::MAX).is_none());
        // Handed to the submission being made: busy until number 7 finished.
        pool.sent(|&b| b == 1, 7);
        assert!(pool.try_acquire(1 << 20, 6).is_none());
        assert!(pool.try_acquire(2 << 20, 7).is_none(), "another bucket");
        assert_eq!(pool.try_acquire(1 << 20, 7).copied(), Some(1));
        // Taken again: busy until sent again.
        assert!(pool.try_acquire(1 << 20, 100).is_none());
        // A plane not uploaded after all is idle at once.
        pool.sent(|&b| b == 1, 0);
        assert_eq!(pool.try_acquire(1 << 20, 0).copied(), Some(1));
    }

    #[test]
    fn the_pool_stays_in_its_bounds_and_evicts_only_idle_buffers() {
        let mut pool: StagingPool<u32> = StagingPool::new(2, 4 << 20);
        assert!(pool.insert(2 << 20, 1, 0));
        assert!(pool.insert(2 << 20, 2, 0));
        // Both busy: a third is not pooled (used once), nothing evicted.
        assert!(!pool.insert(1 << 20, 3, 0));
        assert_eq!(pool.entries.len(), 2);
        pool.sent(|&b| b == 1, 5);
        assert!(!pool.insert(1 << 20, 3, 4), "still in flight at 4");
        assert!(pool.insert(1 << 20, 3, 5), "idle at 5: evicted for the new one");
        assert_eq!(pool.entries.len(), 2);
        assert_eq!(pool.total_bytes, 3 << 20);
        assert!(pool.entries.iter().all(|e| e.buf != 1));
    }
}

#[cfg(test)]
mod overlap_scan_tests {
    use super::*;

    // One linear RGBA8 64x64 level, no host resource or device required.
    const KEY: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];

    fn shape_len() -> u64 {
        make_shape(&KEY, 0, true).unwrap().len
    }

    #[test]
    fn mip_footprints_cache_only_successful_queries_per_shape_and_subresource() {
        let mut key = KEY;
        key[7] = 0x20001; // two levels
        let shape = make_shape(&key, 0, true).unwrap();
        let part = |n| Some((Default::default(), 4, 12, n));
        assert!(shape.mip_footprint(0, || None).is_none());
        assert_eq!(shape.mip_footprint(0, || part(780)).unwrap().3, 780);
        assert_eq!(shape.mip_footprint(1, || part(518)).unwrap().3, 518);
        for (sub, bytes) in [(0, 780), (1, 518)] {
            let (f, rows, row_bytes, total) = shape.mip_footprint(sub, || panic!("already queried")).unwrap();
            assert_eq!((f.Offset, rows, row_bytes, total), (0, 4, 12, bytes));
        }
        let other = make_shape(&KEY, 0, true).unwrap();
        assert_eq!(other.mip_footprint(0, || part(1024)).unwrap().3, 1024);
    }

    fn registry_at(addresses: &[u64]) -> Registry {
        let shape = Arc::new(make_shape(&KEY, 0, true).unwrap());
        let mut r = Registry::default();
        for (serial, &at) in addresses.iter().enumerate() {
            let hosted = Arc::new(Hosted::described(Default::default(), KEY, MIP_HANDLE));
            hosted.enter();
            r.entries.insert(at, Entry {
                key: KEY, first: 0, serial: serial as u64 + 1, kind: NEW, shape: shape.clone(), hosted,
                hash: None, frame: 0,
                #[cfg(feature = "diagnostics")]
                chain: Default::default(),
            });
        }
        r
    }

    #[test]
    fn each_meeting_visits_what_meeting_lists_in_order() {
        let (base, len) = (0x10_0000, shape_len());
        let r = registry_at(&[base - len / 2, base + len / 4, base + 3 * len, base + 9 * len]);
        for (start, end) in [(base, base + len), (base, base + 1), (base + 2 * len, base + 4 * len), (0, u64::MAX)] {
            let mut seen = Vec::new();
            r.each_meeting(start, end, |a, e| {
                assert_eq!(e.key, KEY);
                seen.push(a);
            });
            assert_eq!(seen, r.meeting(start, end));
        }
        assert_eq!(r.meeting(base, base + len), [base - len / 2, base + len / 4]);
        assert!(r.meeting(base + 5 * len, base + 6 * len).is_empty());
    }

    #[test]
    fn a_placement_meeting_only_its_own_entry_has_no_overlap() {
        let (base, len) = (0x20_0000, shape_len());
        let r = registry_at(&[base, base + len / 2, base + 4 * len]);
        // Its own entry and one other.
        let both = overlapping(&r, base, len);
        assert!(both.any());
        #[cfg(feature = "diagnostics")]
        assert_eq!(both.list, [(base + len / 2, 2)]);
        // Only its own entry (the common refill): nothing, nothing allocated.
        let own = overlapping(&r, base + 4 * len, len);
        assert!(!own.any());
        #[cfg(feature = "diagnostics")]
        assert_eq!(own.list.capacity(), 0);
        // A new address whose range reaches an entry after it.
        assert!(overlapping(&r, base - len / 2, len).any());
        // Clear of every entry.
        assert!(!overlapping(&r, base + 8 * len, len).any());
        // A zero length still meets what starts at its address.
        assert!(!overlapping(&r, base, 0).any());
    }

    #[test]
    fn shape_churn_bounds_negative_entries_and_releases_only_cache_ownership() {
        let cache = Mutex::new(ShapeCache::default());
        let key = [3, 0, 0, 0, 48, 0, 48, 0x10001, 28, 1, 0, 1, 0, 0];
        let id = (key, 0, true);
        let live = cache_shape(&cache, id, make_shape(&key, 0, true).map(Arc::new)).unwrap();
        assert!(Arc::ptr_eq(&live, &cache_shape(&cache, id, None).unwrap()));
        for first in 1..=MAX_SHAPES as u32 {
            assert!(cache_shape(&cache, (key, first, true), None).is_none());
        }
        let cache = cache.lock().unwrap();
        assert_eq!(cache.entries.len(), MAX_SHAPES);
        assert_eq!(cache.order.len(), MAX_SHAPES);
        assert!(!cache.entries.contains_key(&id));
        assert_eq!(Arc::strong_count(&live), 1);
        assert_eq!(live.base, 0);
    }

    #[test]
    fn concurrent_shape_misses_share_one_cached_arc() {
        // A description no other test caches: 48x48.
        let key = [3, 0, 0, 0, 48, 0, 48, 0x10001, 28, 1, 0, 1, 0, 0];
        let start = Arc::new(std::sync::Barrier::new(8));
        let made: Vec<Arc<Shape>> = (0..8)
            .map(|_| {
                let start = start.clone();
                std::thread::spawn(move || {
                    start.wait();
                    shape(&key, 0, true).unwrap()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect();
        let cached = shape(&key, 0, true).unwrap();
        assert!(made.iter().all(|s| Arc::ptr_eq(s, &cached)));
    }
}
