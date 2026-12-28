//! Streamed mip levels held on the card only, under handles.
//!
//! The title's mip streaming kept the address of a range of its memory in a
//! texture's memory field (+0x18) and in a job entry, read the levels' bytes
//! into that range and made its views at the address. Its functions that did
//! so are replaced whole (`apps/larp` `mips.rs`) and ask this module for a
//! handle where they asked the pager for a range: the levels' bytes pass
//! through a buffer of this module's for the time of their read, are detiled
//! into upload memory and copied into a host texture, and the title's views
//! of the texture are host views of the handle's texture.
//!
//! A mip handle is one range of the title's: a level set the title loads whole
//! into a range of its own ([`Kind::Whole`]: one handle per load), or a
//! texture's in-place memory from its first in-place residency to its
//! release ([`Kind::InPlace`]: the handle stays while the level set changes
//! under it, [`set_levels`]). A piece of a range is named by its offset from
//! the value the title's memory field held for the range; nothing is added
//! to a handle.
//!
//! Every function here may be called on any thread and takes no lock of the
//! title's; none calls into the title. The title's mip functions call them
//! on the stream tick's thread under `g_tex_mip_lock`, the view writers on
//! whatever thread makes or views a texture.
//!
//! **Handles.** Bit 62 ([`HANDLE`]), a generation of 16 bits and an index of
//! 24 bits (bits 24-39 and 0-23); the bits between are 0, as a view's
//! record carries the 40 below them where a placed view has its address
//! (`crate::descriptor` `MIP`). An index goes back to the end of a queue at
//! its handle's release and its generation moves on (never to 0), so a
//! handle used after its release names no record (counted), and generation
//! 0 names none ever: a value of another shape is recorded so.
//!
//! **Changes.** A handle's level set changes only through a change: the
//! hand-out's (the levels from `first`), or one [`set_levels`] opens. Each
//! has a host texture of its own (`crate::texevents::Hosted`, made by the
//! first that needs it) of the levels from its first on, and the new levels
//! (those the handle did not hold before it: all of a hand-out's). A read
//! of the change ([`read_into`]) gets a buffer of the read's size; when all
//! its bytes have landed, the levels of the change whose bytes lie whole in
//! it (by the class layout's offsets, slice after slice) are detiled into
//! upload memory and their uploads into the change's texture queued, on the
//! thread that landed the last bytes. A change is complete when it was
//! [`issued`] and all its buffers are detiled, and the changes of a handle
//! complete in the order they were opened (the first waits for none; a
//! later one for the one before): at completion the levels it keeps are
//! copied on the card from the texture the handle shows (the one before
//! it), its texture becomes the handle's (the registry's entry at the
//! handle, `crate::texevents::handle_shows`), and the slots showing the
//! handle are made again at the next drain, after its copies.
//! An incomplete change never displaces a complete texture. A volume
//! additionally needs complete coverage even for the first publication.
//! A whole read can bridge missing retained levels without changing the reads
//! the title issues or the order in which changes complete.
//!
//! A texture per change, where the console mapped pages into one range: a
//! host texture whose levels come and go in place would be a reserved
//! (tiled) one, which Direct3D 12 guarantees at this layer's floor only for
//! a single 2D texture (an array or cube with a full chain needs tier 4, a
//! volume tier 3). One path serves every
//! kind. The bytes are detiled on the CPU: detiling on the card would save
//! the CPU's second pass over them, not the buffer.
//!
//! **Completion.** A buffer's bytes land in pieces (a read is cut into
//! requests that finish on several workers in any order): each request
//! that names memory in a buffer says so when it ends ([`landed`], with the
//! bytes of its destination), and the buffer is complete when every byte of
//! it has landed. A byte two requests bring (requests that overlap, or one
//! said twice) counts once, and is said: the sizes said adding up to the
//! buffer's is no completion, as bytes no request has written yet would be
//! detiled. The storage queue writes a request's status entry after that
//! call, so a change is complete, and its copies queued, before the title's
//! poll can see its reads done.
//!
//! **Order.** The uploads, card copies and exchanges are one list in the
//! order they were queued (`Host::texture_send`, ahead of the submission's
//! lists): a change's uploads come before its completion, which comes after
//! the completion of the change before it, so a card copy follows its
//! source's uploads. Until the drain that sends a new texture's copies, a
//! making of a slot showing the handle finds the texture before it
//! (`crate::texevents::handle_shows`), whose copies are ahead of every list
//! sent since; a slot made again is held on its old texture until the
//! new one's copies run before every list that can read it
//! (`crate::texevents::hold`).
//!
//! **Locks.** One lock over the handles and their buffers, taken before the
//! registry's and the upload queue's, never under either. The detiling runs
//! with no lock; what it made is queued under the handles' lock, with the
//! completion that may follow.
//!
//! **Release.** The record goes, and the entry with it
//! (`crate::texevents::handle_released`): the slots showing its texture keep
//! it until their lists have finished (`crate::texevents::linger`), and the
//! texture is retired when no list, slot or queued copy holds it
//! (`crate::host::retire`). Buffers of a released handle are kept until
//! their bytes have landed, and dropped then.
//!
//! A buffer's memory is not dropped with the buffer: what holds it is the
//! buffer (until every byte has landed) and each storage request that names
//! memory in it, from the request's enqueue, where its destination is asked
//! ([`destination`], a [`Hold`]), to its end ([`landed`], or the request
//! dropped unrun). It is freed with the last of them, so a request still to
//! start or still writing never writes memory that is gone, whatever the
//! bytes said landed; and while a request holds it no other buffer is made
//! at its address, so a request's end names its own buffer.
//!
//! **Kept textures.** A mip handle's texture is named by its content
//! ([`Name`]): the hash of its mip file's path (the file record's +36), the
//! texinfo's index in that file, and the first title level it holds; what
//! names the bytes of a level set for the whole run.
//! Not the file's index or the texinfo's address (reused
//! after an unregister), not the texture's key alone (two files may hold
//! it). The name has no kind: a level's texels on the card are the same
//! whichever read brought them, whole or in place, shifted or not (the
//! host texture of a description and first level is one shape,
//! `crate::texevents::handle_shape`; the kind and `shifted` change only
//! where the read's bytes lie, which the detiling undoes). That is a
//! premise, checked by `LARP_KEPT_CHECK` ([`kept_check`]).
//!
//! The store ([`Store`], under the handles' lock) indexes every complete
//! such texture on the card by its name, with its users: the handles that
//! show it and the open changes that took it. A texture enters it when a
//! change that made it completes with every piece of its levels in it (its
//! own reads and the card copies of the levels it keeps, from a texture
//! that was whole too); one of a name whose texture a handle shows already
//! is shown, not indexed, and retired as before. A texture whose users are
//! gone is kept (the kept side): where it was retired before, at its
//! handle's release and when a completed change puts another texture in
//! its place. One the host never made is not kept; one the title's CPU
//! reads (`cpu_read`) is never named. Loaded handles have no name.
//!
//! Where a change is opened ([`hand_out`], [`set_levels`]) the store is
//! asked for the name at the change's first level. Found (shown, or kept:
//! the kept one goes back to the shown side), the change takes that
//! texture as a user: no buffer, no read, no detiling, no upload, no card
//! copy, and it is complete when it is [`issued`] (in its turn among the
//! handle's changes, as a drop in place is). The front end asks
//! ([`wants_reads`]) and makes no storage read for such a change; the
//! job's stamp, lists and the pool's count stay the title's. Not found, the
//! change is as before.
//!
//! The order that makes a found texture safe to show: a texture is in the
//! store only once the change that made it completed, and that change
//! queued every op that writes the texture (its uploads, the card copies
//! into it) before its own exchange, under the queue's lock; nothing writes
//! a texture after that. The found change's exchange is queued after them,
//! so the drain sends the texture's copies (if they are still queued: a
//! texture shown, or kept, before its first drain) ahead of the exchange
//! and of the slots it makes again; the texture's `sent` is its first
//! drain's, kept (`crate::texevents::Hosted::set_sent`), so a slot made
//! to show a texture drained long ago is not held, and one drained in the
//! same submission is held until that submission's lists are behind it, as
//! any new texture. A texture shown by two handles is two registry entries
//! of one `Hosted` (`crate::texevents::handle_shows`): the `Arc` is the
//! card resource and its drain state, shared; what is per entry (its
//! slots, their holds and lingers) is the registry's, by handle.
//!
//! **The limit.** The kept textures are a cache of the card's budget
//! (`crate::cardmem`): they may hold what the target leaves. While the
//! card's use is far under the target nothing is dropped, and the host
//! textures' heaps grow as they fill (`crate::texheap`). Near it they stop
//! growing, and the kept side is dropped least recently kept first until
//! the heaps' free space is the budget's reserve and what the use is past
//! the target less the reserve: `free >= use + reserve - target`, so that
//! what is in use and not free space fits under the target with the
//! reserve, which the next textures take. (The target here is
//! `Figures::base_target`: the room for frame generation, asked for on top
//! of the reserve, emptied the store with the card still under its target.)
//! With the use past the target
//! from other pools that asks for more free space than the reserve, down
//! to nothing kept: a heap all of whose textures went is given back to the
//! system by the allocator. The measure is the heaps' free space and not
//! the system's figure alone, because a dropped texture's piece goes back
//! to its heap and the heap stays while a texture is in it: the memory in
//! use does not fall at once, and dropping while it is above a limit
//! emptied the store (in a driven run with a limit of 15 GB, 3.4 GB of kept
//! textures went in six seconds with the use unchanged, and nothing was
//! kept after). Looked
//! at once a frame and again on a release after the shared sample changes
//! ([`submission`]); the bytes dropped count as free until their textures
//! can have gone. Nothing a user holds is dropped. The title's pool count never holds a kept texture: the release
//! counts as before.
//!
//! **Loaded handles.** A third kind beside the two above: a loaded
//! texture's (one whose place constructor is `tex_init_loaded_q`, replaced
//! whole in the front end), from its place to its release. Its bytes come
//! with its resource's physical chunk, read into the arena before the place,
//! so the handle is handed out with them ([`hand_out_loaded`]): they are
//! detiled from a snapshot on a worker or inline on the placing thread,
//! the upload queued with the handle's exchange. A view or object of an
//! unlanded texture asks the next drain to help the worker before taking
//! uploads. The handle never changes its level set (the mip handles'
//! calls refuse it, counted). Its views are the handle's as for the other
//! kinds. Its texture rests in the shader-read and copy-source states
//! (`crate::texevents::Hosted::for_loaded`): a view and a copy out of it
//! both read it there with no move.
//!
//! The handle lives while the texture's memory field or a resource object
//! of the layer's names it: the field by the front end's word
//! ([`field_names`]: once `tex_create_d3d_resource` returned, and at the
//! replaced `tex_release`), an object from its making at the handle
//! ([`object_asked`], `crate::resource` `at_handle`: its texture is the
//! handle's, which a list moves for a use its resting state does not hold
//! and back before it closes, `HostList::own_use`) to its last Release
//! ([`object_gone`]). One that nothing names when the field is first said
//! is released there, counted.
//!
//! A CPU reader's image of a level ([`level_image`]) is made when it
//! asks, since which textures are read is known only then: from the
//! upload memory while the upload has not gone to the queue, else by a copy
//! on the card into a read-back buffer that the asking thread waits for.
//! During compaction the old texture stays readable until the queue has
//! received the copy to its replacement. A texture with an object is
//! refused there (said): its state between lists
//! is the title's lists' to change. The linear CPU row reader instead
//! needs the original placed bytes, including padding. [`memory_start`]
//! uses a bounded prefix saved at placement until a resource object can
//! change it, then falls back to rebuilding from the level images.
//!
//! The arena pages that hold nothing but loaded textures' bytes are given
//! up at the end of the place ([`placed_pages`], `crate::streamed::placed`):
//! the ranges handed out on the placing thread are noted until then.
//!
//! **Premises.** What the design takes from the title and could be wrong is
//! counted and said once per kind in every build, with the counts in the
//! periodic line ([`line`]): a handle not known, or used after its release;
//! a view or object of another description than the handle's; bytes
//! landing past a buffer, at a handle, or twice in a buffer (requests that
//! overlap); a buffer never completed (a view naming levels whose
//! reads have not landed, a release with reads still to land, a read that
//! failed); a level's place in the layout disagreeing with a read's or a
//! loaded texture's bytes or size; a read with no change open; a handle of
//! one kind used as the other; an object at a loaded handle in a layout
//! that writes, or mapped; a texture view or object in a resource's chunk
//! of the streaming arena;
//! a CPU reader's texture with an object; a level not read back; pages the
//! system would not take back; of the kept textures: a mip texture with no
//! name; a name found with another description than the change's (the name
//! does not name one texture); a read made for a change answered from the
//! store; levels detiled again that differ from what filled the found
//! texture (`LARP_KEPT_CHECK`); no budget reported for the card.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock, mpsc};

use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::View;
use crate::texevents::{Hosted, Shape};

mod store_memory;
mod operations;
mod records;
mod burst;
mod detile;
mod advance;
mod kept;
mod compaction;
mod loading;
mod placed;
mod planning;

pub use store_memory::*;
pub(crate) use operations::*;
pub use records::*;
pub use burst::*;
use detile::*;
pub use advance::*;
pub(crate) use kept::*;
pub use compaction::*;
pub use loading::*;
pub use placed::*;
pub(crate) use planning::*;

/// The bit every handle has set and no address has.
pub const HANDLE: u64 = 1 << 62;

/// Whether `value`, read where the title keeps a texture's memory, is a
/// handle (of this module's making or not: [`view`] and the others count one
/// they do not know).
pub const fn is_handle(value: u64) -> bool {
    value & HANDLE != 0
}

/// Bits of a handle's index, and of its generation above it.
const INDEX_BITS: u32 = 24;
const GENERATION_BITS: u32 = 16;
/// The bits of a handle a view's record carries (`crate::descriptor`).
pub(crate) const RECORD_BITS: u32 = INDEX_BITS + GENERATION_BITS;
const RECORD_MASK: u64 = (1 << RECORD_BITS) - 1;

fn handle_of(index: u32, generation: u16) -> u64 {
    HANDLE | u64::from(generation) << INDEX_BITS | u64::from(index)
}

/// The index and generation of `value`, if it has a handle's shape.
fn parts(value: u64) -> Option<(u32, u16)> {
    if !is_handle(value) || value & !(HANDLE | RECORD_MASK) != 0 {
        return None;
    }
    Some(((value & ((1 << INDEX_BITS) - 1)) as u32, (value >> INDEX_BITS) as u16))
}

/// The bits a view's record carries for `value` (a handle where a view's
/// address was): a value of another shape is recorded with generation 0,
/// which no handle has.
pub(crate) fn to_record(value: u64) -> u64 {
    match parts(value) {
        Some(_) => value & RECORD_MASK,
        None => value & ((1 << INDEX_BITS) - 1),
    }
}

/// The handle a view's record names by [`to_record`]'s bits.
pub(crate) fn from_record(bits: u64) -> u64 {
    HANDLE | bits & RECORD_MASK
}

/// What a handle stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A level set read whole into a range of its own (the title's fresh
    /// range): the levels from `first` on, laid out from offset 0.
    Whole,
    /// A texture's in-place memory: every level at its place in the full
    /// layout, per slice, of which the levels from `first` on are resident.
    InPlace,
}

/// A range the title asks for.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    pub kind: Kind,
    /// The title's texinfo (its address: a name for the diagnostics).
    pub texinfo: usize,
    /// The class's key (the class table entry's first qword).
    pub class: u64,
    /// The console description of the class's full texture, as the title's
    /// `tex_desc_to_d3d_desc_thunk(class + 8, bind 8, allow_swizzle 1)`
    /// writes it and as the title's views of the texture carry it.
    pub desc: [u32; 14],
    /// The first title level (of `desc`'s levels) the range will hold when
    /// its reads have landed.
    pub first: u32,
    /// The bytes the title asked its allocator for.
    pub size: u64,
    /// The title's CPU reads this texture's finest level
    /// ([`cpu_image`]): a plain image of level 0 is kept when it is detiled.
    pub cpu_read: bool,
    /// A whole range whose bytes are the image of the description shifted
    /// to start at `first` (width and height halved `first` times, `first`
    /// levels fewer), not a prefix of the full description's image: the
    /// title's cube view of a whole range (`desc_rewrite_texture_srv_mip_range`
    /// 0x144ECC6C6), whose faces lie one such image apart.
    pub shifted: bool,
    /// What names its content but the first level ([`Name`]); none where
    /// the front end found no file record for the texinfo.
    pub content: Option<Content>,
}

/// A mip texture's content but its first level: the hash of its mip file's
/// path (the file record's +36) and the texinfo's index in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Content {
    pub path: u32,
    pub index: u32,
}

/// What names a mip handle's texture: its content and the first title level
/// it holds (module comment, "Kept textures").
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Name {
    path: u32,
    index: u32,
    first: u32,
}

/// With [`kept_check`]: a hash of the detiled bytes of each (level, slice)
/// piece of a texture, with the kind and `shifted` of the handle whose read
/// brought it.
type Hashes = BTreeMap<(u32, u32), (u64, Kind, bool)>;

/// A change of a handle's level set ([`hand_out`], [`set_levels`]).
struct Change {
    /// Its number in the handle's changes.
    id: u64,
    /// The first title level the handle holds once it is complete.
    first: u32,
    /// The title levels it brings, `[from, to)`: those the handle did not
    /// hold before it (none for a drop), or the full requested suffix for
    /// a volume recovering from a missing or uncertain source.
    new: (u32, u32),
    /// The texture of its levels; none where the layout library does not
    /// know the description, or the host makes no such texture.
    shape: Option<Arc<Shape>>,
    hosted: Option<Arc<Hosted>>,
    /// Buffers not yet landed and detiled. After the last one, a pending
    /// allocation can retain one outstanding unit until publication.
    open: u32,
    issued: bool,
    /// Completed title levels per slice, including any widened recovery read.
    done: PieceMasks,
    /// The name of its texture, if the handle's content has one.
    name: Option<Name>,
    /// Its texture was found in the store ([`Store::find`]): the change is
    /// one of its users and reads nothing (but with [`kept_check`]); with
    /// the texture's hashes.
    found: bool,
    found_hashes: Option<Arc<Hashes>>,
    /// With [`kept_check`]: the hashes of the pieces its reads brought.
    hashes: Hashes,
    /// With `LARP_MIP_TRACE`: when a growing change was asked for.
    at: Option<trace::Stamp>,
}

/// A handle's record.
struct Record {
    range: Range,
    /// `range.desc` as the views' descriptions are compared
    /// (`crate::resource::placed_desc_key`).
    key: [u32; 14],
    /// The texture the handle shows (the registry's entry at the handle):
    /// its first title level, shape and texture. None before the first
    /// change is complete.
    shown: Option<(u32, Arc<Shape>, Arc<Hosted>)>,
    /// The name under which the store has the texture shown, if it is the
    /// store's (the handle is one of its users); whether it holds every
    /// piece of its levels; with [`kept_check`], its pieces' hashes.
    shown_name: Option<Name>,
    shown_whole: bool,
    shown_hashes: Option<Arc<Hashes>>,
    /// The first level of the last change opened.
    target: u32,
    /// Changes not complete, oldest first.
    changes: VecDeque<Change>,
    next_change: u64,
    /// With `range.cpu_read`: level 0's slices detiled so far, and the
    /// image once they all are.
    cpu_slices: BTreeMap<u32, Vec<u8>>,
    cpu_image: Option<CpuImage>,
    /// A loaded handle's own ([`hand_out_loaded`]); none for a mip handle.
    /// A loaded handle's `range` is its texture as one load: the texture
    /// object for the texinfo, no class, kind [`Kind::Whole`] from level 0,
    /// its bytes' size; it has no changes, and shows its one texture from
    /// its hand-out on.
    loaded: Option<Box<Loading>>,
}

mod maintenance;
mod trace;

#[cfg(test)]
#[test]
#[ignore = "run alone with LARP_GPU_UNTILE_SW4KB=1 on a D3D12 adapter"]
fn streamed_sw4kb_mixed_upload_roundtrip() {
    assert!(crate::untile_sw4kb::enabled());
    let host = crate::host::host().expect("D3D12 device");
    let key = [3, 0, 0, 0, 512, 0, 512, 0x30001, 28, 1, 0, 0x105, 0, 0];
    let shape = crate::texevents::handle_shape(&key, 0).unwrap();
    // Use a copy-readable rest state for verification through read_now.
    // The production loaded path always passes gpu=false.
    let hosted = Hosted::for_loaded(&shape).unwrap();
    let layout = shape.layout();
    let mut bytes = vec![0u8; layout.size as usize];
    for round in 0..2 {
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = (i ^ (i >> 9) ^ (i >> 17) ^ round) as u8;
        }
        let make = |gpu, hashes| detile(&shape, &hosted, (0, 3), 0, &bytes, false, None, DETILED_BYTES, hashes, gpu);
        let check = make(true, true);
        assert!(check.gpu.is_empty() && check.hashes.len() == 3);
        let d = make(true, false);
        assert_eq!(d.done.len(), 3);
        assert_eq!(d.gpu.len(), 1);
        assert!(is_untile(&d.gpu[0]));
        assert_eq!(upload_bytes(&d.gpu[0]), 512 * 512 * 4 + 256 * 256 * 4);
        assert_eq!(upload_bytes(d.upload.as_ref().unwrap()), 128 * 128 * 4);
        if round == 1 {
            // An older ordinary upload must not overwrite a newer packed
            // dispatch when both land before the same drain.
            let older = vec![0x8d; bytes.len()];
            let prior = detile(&shape, &hosted, (0, 3), 0, &older, false, None, DETILED_BYTES, false, false);
            queue(prior.upload, pace_budget() != 0);
        }
        queue(d.upload.into_iter().chain(d.gpu), pace_budget() != 0);
        let list = host.new_list().unwrap();
        list.note_gpu_work();
        list.close();
        host.execute(&[&list]);
        assert!(hosted.ready());
        for level in 0..3 {
            let plan = plan(&shape, &hosted, level).unwrap();
            let data = host.read_now(hosted.made().unwrap(), &plan.parts, plan.total).unwrap();
            // SAFETY: read_now returned the full copyable footprints.
            let actual = unsafe { tight(data.as_ptr(), &plan.parts, plan.rows, plan.row_bytes) };
            let mut expected = vec![0; actual.len()];
            let len = expected.len();
            layout.detile(&bytes, level, 0, &mut expected, plan.row_bytes as usize, len).unwrap();
            assert!(actual == expected, "round {round}, mip {level}");
        }
    }
}

#[cfg(test)]
mod pace_tests;

// Keep the existing set-based fixtures exercising the same masks as the
// runtime. Only the read and volume fixtures spell out the old constructor.
#[cfg(test)]
impl PieceMasks {
    fn new() -> Self { Self::default() }
    fn clear(&mut self) { self.by_slice.clear(); }
    fn is_empty(&self) -> bool { self.by_slice.is_empty() }
}

#[cfg(test)]
impl FromIterator<(u32, u32)> for PieceMasks {
    fn from_iter<T: IntoIterator<Item = (u32, u32)>>(pieces: T) -> Self {
        let mut done = Self::default();
        done.extend(pieces);
        done
    }
}

#[cfg(test)]
mod allocation_tests {
    include!("mips/allocation_tests.rs");

    // Hold the worker's reference until the test lets it run. Without a
    // device an empty snapshot takes the normal no-upload path.
    fn pending_loaded(fill: Option<u8>) -> (u64, Arc<Landing>, Arc<Hosted>) {
        let mut r = texture_2d();
        let shape = crate::texevents::handle_shape(&r.key, 0).unwrap();
        let (hosted, snapshot) = match fill {
            Some(byte) => (
                Hosted::for_loaded(&shape).unwrap(),
                Snapshot::reserve(&vec![byte; shape.layout().size as usize]).unwrap(),
            ),
            None => (Hosted::for_compaction_test(0), Snapshot(Vec::new())),
        };
        r.shown = Some((0, shape.clone(), hosted.clone()));
        let job = LoadedDetile { texture: 0, shape, hosted: hosted.clone(), snapshot };
        let landing = Arc::new(Landing { job: Mutex::new(Some(job)), ..Landing::default() });
        r.loaded = Some(Box::new(Loading {
            field: true, told: true, objects: 0, row_prefix: None, row_epoch: 0,
            readback: Readback::Unavailable, landing: Some(landing.clone()),
        }));
        let handle = with_mips(|m| insert(m, r));
        (handle, landing, hosted)
    }

    #[test]
    #[ignore = "run alone on a D3D12 hardware adapter with no concurrent mip operations"]
    fn hardware_first_use_lands_once_before_the_gpu_reads_the_texture() {
        let host = crate::host::host().expect("D3D12 adapter");
        let (handle, landing, hosted) = pending_loaded(Some(0x67));
        let key = texture_2d().key;
        assert!(matches!(object_asked(handle, &key, 0), AtHandle::Loaded(..)));
        object_gone(handle);
        assert!(landing.needed.load(Relaxed));
        let list = host.new_list().unwrap();
        list.note_gpu_work();
        list.close();
        host.execute(&[&list]);
        assert!(landing.wait_timeout(std::time::Duration::ZERO));
        assert!(hosted.ready());
        // A worker still holding the queued reference cannot upload twice.
        landing.run(handle);
        assert!(take().is_empty());
        for level in 0..7 {
            let image = read_level(handle, level, true).unwrap();
            assert!(!image.bytes.is_empty());
            assert!(image.bytes.iter().all(|&b| b == 0x67), "level {level}");
        }
        field_names(handle, false);
    }

    #[test]
    fn drain_claims_a_needed_snapshot_once_and_does_not_show_a_failed_upload() {
        let needed = Needed::new();
        let (handle, landing, hosted) = pending_loaded(None);
        needed.land_needed();
        assert!(landing.job.lock().unwrap().is_some());
        // Even a late completion naming the same handle cannot clear this job.
        publish_loaded_detile(handle, &Landing::default(), &hosted, None, Readback::Unavailable);
        with_mips(|m| assert!(record(m, handle).unwrap().shown.is_some()));
        for _ in 0..3 {
            needed.request(handle, &landing);
        }
        assert_eq!(needed.jobs.lock().unwrap().len(), 1);
        needed.land_needed();
        assert!(landing.wait_timeout(std::time::Duration::ZERO));
        assert!(landing.claim().is_none());
        landing.run(handle);
        with_mips(|m| {
            let r = record(m, handle).unwrap();
            assert!(r.shown.is_none() && r.loaded.as_ref().unwrap().landing.is_none());
        });
        assert!(!hosted.ready());
        field_names(handle, false);
    }

    #[test]
    fn unclaimed_work_lands_before_waiting_for_the_workers() {
        let needed = Needed::new();
        let (first, worker, _) = pending_loaded(None);
        let (second, queued, _) = pending_loaded(None);
        let claimed = worker.claim().unwrap();
        needed.request(first, &worker);
        needed.request(second, &queued);
        needed.land_needed();
        // The worker keeps the first past the deadline; the second landed.
        assert!(!worker.wait_timeout(std::time::Duration::ZERO));
        assert!(queued.wait_timeout(std::time::Duration::ZERO));
        // New views can ask again after a timed-out drain.
        needed.request(first, &worker);
        assert_eq!(needed.jobs.lock().unwrap().len(), 1);
        run_loaded_detile(first, &worker, claimed);
        // A queued reference left behind cannot land it twice.
        queued.run(second);
        needed.land_needed();
        for (handle, landing) in [(first, worker), (second, queued)] {
            assert!(landing.wait_timeout(std::time::Duration::ZERO));
            field_names(handle, false);
        }
    }

    #[test]
    fn a_drain_out_of_time_leaves_unclaimed_work_for_the_worker() {
        let (handle, landing, _) = pending_loaded(None);
        land_jobs(vec![(handle, landing.clone())], std::time::Instant::now());
        assert!(!landing.wait_timeout(std::time::Duration::ZERO));
        assert!(landing.job.lock().unwrap().is_some());
        landing.run(handle);
        assert!(landing.wait_timeout(std::time::Duration::ZERO));
        field_names(handle, false);
    }

    #[test]
    fn release_cancels_queued_detiles_and_wakes_waiters_even_after_claim() {
        for claim in [false, true] {
            let (handle, landing, hosted) = pending_loaded(None);
            let job = claim.then(|| landing.claim().unwrap());
            field_names(handle, false);
            assert!(landing.wait_timeout(std::time::Duration::ZERO));
            assert!(landing.claim().is_none());
            if let Some(job) = job {
                run_loaded_detile(handle, &landing, job);
            }
            assert!(!is_loaded(handle) && !hosted.ready());
        }
    }

    #[test]
    fn full_read_repairs_an_incomplete_initial_texture_at_the_expected_base() {
        for mut r in [texture_2d(), texture_array()] {
            let mut store = Store::default();
            let levels = levels_of(&r);
            fresh(&mut r, (BASE.first, levels));
            // The first publication can lack a mip or a whole array slice.
            if r.changes[0].shape.as_ref().unwrap().layout().slices == 1 {
                r.changes[0].done.by_slice[0] &= !(1 << 5);
            }
            advance_with(&mut store, HANDLE, &mut r, |_, _, _, _, _, _| {});
            assert_eq!(r.shown.as_ref().unwrap().0, BASE.first);
            assert!(!r.shown_whole && store.by_name.is_empty());

            let delta = level_delta(&r, 1);
            assert_eq!(delta, (1, BASE.first));
            let recovery = fresh(&mut r, delta);
            let shape = r.changes[0].shape.clone().unwrap();
            let bytes = shape.layout().size as usize;
            assert_eq!(read_levels(&r, &r.changes[0], &shape, 0, bytes - 1), delta);
            let new = read_levels(&r, &r.changes[0], &shape, 0, bytes);
            assert_eq!(new, (1, levels));
            let slices = shape.layout().slices;
            let mut pieces: Vec<_> = (new.0..new.1)
                .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
                .collect();
            let c = &mut r.changes[0];
            c.done.clear();
            // A full-size read alone is insufficient. While the last piece is
            // missing, retained levels must still come from the old texture.
            let last = pieces.pop().unwrap();
            record_pieces(c, new, slices, pieces);
            assert_eq!(c.new, delta);
            assert_eq!(missing_pieces(&shape, new, &c.done), 1);
            record_pieces(c, new, slices, vec![last]);
            assert_eq!(c.new, new);
            advance_with(&mut store, HANDLE, &mut r, |_, _, _, _, _, ops| {
                assert!(ops.is_empty());
            });
            assert!(r.shown_whole && Arc::ptr_eq(&r.shown.as_ref().unwrap().2, &recovery));
            assert_eq!(store.by_name.len(), 1);
        }
    }

    #[test]
    fn completion_masks_count_each_requested_piece_once() {
        let mut done = PieceMasks::new();
        let mut reference = BTreeSet::new();
        // Cross the inline limit with a gap, then fill holes out of order.
        for batch in [
            &[(15, 3), (15, 3), (0, 0), (1, 2)][..],
            &[(0, 5), (15, 5), (1, 5), (7, 0)],
            &[(0, 4), (15, 1), (15, 2), (15, 0), (15, 4)],
        ] {
            done.extend(batch.iter().copied());
            reference.extend(batch.iter().copied());
            for slices in [1, 4, 5, 6, 7] {
                for levels in [(0, 16), (15, 16), (1, 7), (0, 1), (7, 7), (16, 20), (5, 3)] {
                    let missing = (levels.0..levels.1)
                        .flat_map(|level| (0..slices).map(move |slice| (level, slice)))
                        .filter(|piece| !reference.contains(piece))
                        .count();
                    assert_eq!(missing_in_range(&done, levels, slices), missing);
                }
            }
        }
        assert_eq!(missing_in_range(&done, (15, 16), 6), 0);
        assert_eq!(level_mask((15, u32::MAX)), 1 << 15);
        assert_eq!(level_mask((16, u32::MAX)), 0);
    }

    #[test]
    fn recovery_waits_for_every_slice_even_beyond_64() {
        let mut r = texture_array();
        const SLICES: u32 = 2048;
        r.key[7] = (7 << 16) | SLICES;
        fresh(&mut r, (0, 1));
        let c = &mut r.changes[0];
        c.done.clear();
        let new = (0, 2);
        record_pieces(c, new, SLICES, vec![(0, u32::MAX), (16, 0), (u32::MAX, 0)]);
        assert!(c.done.is_empty());
        let pieces = (0..SLICES).rev().flat_map(|s| [(0, s), (1, s), (0, s)]);
        record_pieces(c, new, SLICES, pieces.filter(|&p| p != (1, 64)).collect());
        assert_eq!(c.done.by_slice.len(), SLICES as usize);
        assert_eq!(c.new, (0, 1));
        assert_eq!(missing_pieces(c.shape.as_ref().unwrap(), new, &c.done), 1);
        record_pieces(c, new, SLICES, vec![(1, 64)]);
        assert_eq!(c.new, new);
        assert_eq!(missing_pieces(c.shape.as_ref().unwrap(), new, &c.done), 0);
        assert_eq!(missing_in_range(&c.done, (0, u32::MAX), SLICES), (u32::MAX as usize - 2) * SLICES as usize);
    }
}

#[cfg(test)]
mod read_tests {
    use super::PieceMasks as BTreeSet;
    include!("mips/read_tests.rs");
}

#[cfg(test)]
mod volume_tests {
    use super::PieceMasks as BTreeSet;
    include!("mips/volume_tests.rs");
}

#[cfg(test)]
mod cpu_mip_tests {
    use super::*;
    use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
    use std::mem::MaybeUninit;

    fn layout(block: u32, element_bytes: u32, dimension: Dimension) -> Layout {
        Layout::new(&Desc {
            dimension,
            width: 67,
            height: 19,
            depth: 3,
            mips: 2,
            element_bytes,
            block,
            samples: 1,
            swizzle: Swizzle::SW_64KB_S,
        })
        .unwrap()
    }

    fn part(slice: u32, rows: u32, pitch: u32) -> crate::texture::Part {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        footprint.Footprint.RowPitch = pitch;
        footprint.Footprint.Depth = 1;
        crate::texture::Part { mip: 0, slice, footprint, rows }
    }

    #[test]
    fn tight_and_padded_uploads_match_array_and_relocated_block_rows() {
        for (block, element_bytes) in [(1, 4), (4, 8), (4, 16)] {
            let layout = layout(block, element_bytes, Dimension::Tex2d);
            let m = layout.mips[0];
            let row = (m.width * element_bytes) as usize;
            let len = row * m.height as usize;
            let image: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
            let mut tiled = vec![0; layout.size as usize];
            layout.tile(&mut tiled, 0, 2, &image, row, len).unwrap();
            let (start, end) = place(&layout, 0, 2);
            let moved = relocated(&layout, 2, start, end - start, &[(0, 2)], 0);
            let bytes = &tiled[start as usize..end as usize];
            for (r, src, slice) in [(&layout, tiled.as_slice(), 2), (&moved, bytes, 0)] {
                for pitch in [row, row.next_multiple_of(256)] {
                    let span = pitch * (m.height as usize - 1) + row;
                    let mut upload = vec![MaybeUninit::new(0xcd); span + 1];
                    let p = part(slice, m.height, pitch as u32);
                    let cpu = cpu_mip0(r, src, &p, row as u64, &mut upload[..span]).unwrap();
                    assert_eq!(cpu, image);
                    for (i, byte) in upload.into_iter().enumerate() {
                        let expected = if i < span && i % pitch < row {
                            image[i / pitch * row + i % pitch]
                        } else {
                            0xcd
                        };
                        // SAFETY: every byte started initialized, including padding.
                        assert_eq!(unsafe { byte.assume_init() }, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn incompatible_or_incomplete_mip_zero_leaves_upload_for_fallback() {
        let r = layout(1, 4, Dimension::Tex2d);
        let volume = layout(1, 4, Dimension::Tex3d);
        let tiled = vec![0; r.size.max(volume.size) as usize];
        let mut upload = vec![MaybeUninit::new(0xcd); 512 * 19];
        let mut p = part(0, 19, 512);
        assert!(cpu_mip0(&r, &[], &p, 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &p, 267, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &p, 268, &mut upload[..512 * 18 + 267]).is_none());
        assert!(cpu_mip0(&volume, &tiled, &p, 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &part(0, 19, 267), 268, &mut upload).is_none());
        assert!(cpu_mip0(&r, &tiled, &part(0, 18, 512), 268, &mut upload).is_none());
        p.footprint.Footprint.Depth = 2;
        assert!(cpu_mip0(&r, &tiled, &p, 268, &mut upload).is_none());
        // SAFETY: the entire upload was initialized above.
        assert!(upload.iter().all(|b| unsafe { b.assume_init() } == 0xcd));
    }
}

#[cfg(test)]
mod row_tests {
    use super::*;

    #[test]
    fn retained_levels_preserve_the_first_copy_and_missing_source_diagnostic() {
        assert_eq!(retained_levels(2, 2, (2, 2)).peek(), None);
        assert_eq!(retained_levels(2, 7, (2, 7)).peek(), None);
        let mut partial = retained_levels(1, 7, (1, 3));
        assert_eq!(partial.peek(), Some(&3));
        assert!(partial.eq(3..7));
        let mut missing = retained_levels(2, 5, (2, 2));
        assert_eq!(missing.peek(), Some(&2));
        assert_eq!(missing.collect::<Vec<_>>(), [2, 3, 4]);
    }

    fn piece(sub: u32) -> (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT) {
        (sub, D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default())
    }

    #[test]
    fn a_short_placement_keeps_only_the_detiled_level_readable_after_submission_and_compaction() {
        use larp_formats::texture::{Desc, Dimension, Layout, Swizzle};
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: 64,
            height: 64,
            depth: 1,
            mips: 2,
            element_bytes: 4,
            block: 1,
            samples: 1,
            swizzle: Swizzle::LINEAR,
        }).unwrap();
        // Linear levels are placed smallest first. End exactly before mip 0.
        let placed = place(&layout, 0, 0).0;
        assert_eq!(place(&layout, 1, 0), (0, placed));
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            MipLevels: 2,
            DepthOrArraySize: 1,
            ..Default::default()
        };
        let mut readback = Readback::from_upload((), &[piece(1)], &desc);
        assert!(matches!(readback.for_parts(&[piece(0)]), Err(0)));
        assert!(matches!(readback.for_parts(&[piece(1)]), Ok(Readback::Upload(..))));
        for texture in [Arc::new(1), Arc::new(2)] {
            readback.submitted(&texture);
            assert!(matches!(readback.for_parts(&[piece(0)]), Err(0)));
            assert!(readback.for_parts(&[piece(1)]).unwrap().on_card(&texture));
        }
    }

    #[test]
    fn a_missing_array_slice_rejects_the_whole_level_but_volume_depth_is_one_piece() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            MipLevels: 2,
            DepthOrArraySize: 2,
            ..Default::default()
        };
        let texture = Arc::new(1);
        let mut readback = Readback::from_upload((), &[piece(0), piece(1), piece(2)], &desc);
        let check = |source: &Readback<i32, ()>| {
            assert!(source.for_parts(&[piece(0), piece(2)]).is_ok());
            assert!(matches!(source.for_parts(&[piece(1), piece(3)]), Err(3)));
        };
        check(&readback);
        readback.submitted(&texture);
        check(&readback);
        desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let mut volume = Readback::from_upload((), &[piece(0), piece(1)], &desc);
        assert!(matches!(volume, Readback::Upload(_, None)));
        volume.submitted(&texture);
        assert!(matches!(volume, Readback::Card(_, None)));
    }

    #[test]
    fn compaction_keeps_the_submitted_texture_readable_until_the_copy_is_sent() {
        let old = Arc::new(1);
        let replacement = Arc::new(2);
        let mut readback = Readback::from_upload((), &[piece(0)], &D3D12_RESOURCE_DESC::default());
        assert!(!readback.on_card(&old));
        readback.submitted(&old);
        // The handle now shows the replacement but the coalesced list is pending.
        assert!(!readback.on_card(&replacement));
        let Readback::Card(source, None) = &readback else { panic!("lost the original texture") };
        let reader = source.clone();
        assert!(Arc::ptr_eq(&reader, &old));
        readback.submitted(&replacement);
        assert!(readback.on_card(&replacement));
        assert!(!readback.on_card(&old));
        assert_eq!(Arc::strong_count(&old), 2, "only the in-flight reader retains the old texture");
    }

    #[test]
    fn an_exchange_without_an_upload_cannot_publish_uninitialized_bytes() {
        let mut readback = Readback::from_upload((), &[], &D3D12_RESOURCE_DESC::default());
        readback.submitted(&Arc::new(1));
        assert!(matches!(readback, Readback::Unavailable));
    }

    #[test]
    fn an_object_invalidates_saved_bytes_even_after_release() {
        let bytes = [42u8; 32];
        let handle = hand_out_loaded(&Loaded {
            texture: 0,
            desc: [0; 14],
            memory: bytes.as_ptr() as usize,
            size: bytes.len() as u64,
            row_prefix_len: bytes.len(),
        });
        field_names(handle, true);
        let held = memory_start(handle, bytes.len()).unwrap();
        // Simulate publication without requiring a D3D device.
        with_mips(|m| {
            let l = record(m, handle).unwrap().loaded.as_mut().unwrap();
            l.objects += 1;
            l.invalidate_rows();
        });
        let why = memory_start(handle, bytes.len()).unwrap_err();
        assert!(why.starts_with(PREMISE_NAMES[READ_OBJECT]), "{why}");
        object_gone(handle);
        let why = memory_start(handle, bytes.len()).unwrap_err();
        assert!(why.contains("no texture"), "{why}");
        field_names(handle, false);
        assert_eq!(&*held, &bytes);
    }

    #[test]
    fn an_unknown_handle_reports_its_address_and_reason() {
        let why = memory_start(0x1234, 64).expect_err("no handle");
        assert!(why.starts_with(PREMISE_NAMES[UNKNOWN]), "{why}");
        assert!(why.contains("0x1234"), "{why}");
        assert!(level_image(0x1234, 0).is_none());
    }
}

#[cfg(test)]
mod kept_limit_tests;

#[cfg(test)]
mod read_pool_tests {
    use super::{POOL_BYTES, POOL_CLASSES, Pool, class_of};

    #[test]
    fn a_read_takes_the_power_of_two_class_that_holds_it() {
        assert_eq!(class_of(1), Some((0, 4096)));
        assert_eq!(class_of(4096), Some((0, 4096)));
        assert_eq!(class_of(4097), Some((1, 8192)));
        assert_eq!(class_of(3 << 20), Some((10, 4 << 20)));
        assert_eq!(class_of(1 << (12 + POOL_CLASSES - 1)), Some((POOL_CLASSES - 1, 1 << (12 + POOL_CLASSES - 1))));
        assert_eq!(class_of((1 << (12 + POOL_CLASSES - 1)) + 1), None);
    }

    #[test]
    fn blocks_given_back_are_taken_again_by_their_class_up_to_the_cap() {
        let mut pool = Pool::new();
        assert_eq!(pool.take(3, 32 << 10), None);
        assert!(pool.give(3, 32 << 10, 0x1000));
        assert!(pool.give(3, 32 << 10, 0x2000));
        assert_eq!(pool.bytes, 64 << 10);
        // Another class has none.
        assert_eq!(pool.take(4, 64 << 10), None);
        assert_eq!(pool.take(3, 32 << 10), Some(0x2000));
        assert_eq!(pool.take(3, 32 << 10), Some(0x1000));
        assert_eq!(pool.take(3, 32 << 10), None);
        assert_eq!(pool.bytes, 0);
        // Past the cap, the caller frees the block.
        let big = POOL_BYTES / 2;
        assert!(pool.give(15, big, 0x10_0000));
        assert!(pool.give(15, big, 0x20_0000));
        assert!(!pool.give(0, 4096, 0x3000));
        assert_eq!(pool.bytes, POOL_BYTES);
    }

    #[test]
    fn emergency_reclaim_releases_only_returned_blocks_including_the_warm_reserve() {
        let mut pool = Pool::new();
        let (class, cap) = class_of(4096).unwrap();
        for at in 1..=super::TRIM_BLOCKS + 2 {
            assert!(pool.give(class, cap, at));
        }
        let held = pool.take(class, cap).unwrap();
        assert!(pool.trim_idle(u64::MAX).is_empty());
        let first = pool.detach_above(0);
        assert_eq!(first.len(), super::TRIM_BLOCKS);
        assert!(first.iter().all(|&(_, at)| at != held));
        assert_eq!(pool.bytes, cap);
        assert_eq!(pool.detach_above(0).as_slice(), [(cap, 1)]);
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn idle_sweep_chunks_small_blocks_and_stops_on_reuse() {
        let mut pool = Pool::new();
        let (class, cap) = class_of(4096).unwrap();
        let warm = super::POOL_WARM_BYTES / cap;
        let batch = super::TRIM_BLOCKS;
        for at in 1..=warm + batch + 1 {
            assert!(pool.give(class, cap, at));
        }
        assert!(pool.trim_idle(0).is_empty());
        assert_eq!(pool.trim_idle(super::POOL_IDLE_MS).len(), batch);
        assert_eq!(pool.bytes, (warm + 1) * cap);
        assert_eq!(pool.take(class, cap), Some(warm + 1));
        assert!(pool.give(class, cap, warm + 1));
        assert!(pool.trim_idle(super::POOL_IDLE_MS).is_empty());
        assert_eq!(pool.trim_idle(2 * super::POOL_IDLE_MS).as_slice(), [(cap, warm + 1)]);
        assert_eq!(pool.bytes, super::POOL_WARM_BYTES);
    }

    #[test]
    fn idle_sweep_releases_largest_classes_first_and_restarts_on_activity() {
        let mut pool = Pool::new();
        let (small, cap) = class_of(8 << 20).unwrap();
        for at in 1..=4 {
            assert!(pool.give(small, cap, at));
        }
        let (large, big) = class_of(64 << 20).unwrap();
        assert!(pool.give(large, big, 5));
        assert!(pool.trim_idle(100).is_empty());
        assert!(pool.trim_idle(10_099).is_empty());
        assert_eq!(pool.take(small, cap), Some(4));
        assert!(pool.trim_idle(10_100).is_empty());
        assert!(pool.give(small, cap, 4));
        assert!(pool.trim_idle(20_100).is_empty());
        assert!(pool.trim_idle(30_099).is_empty());
        assert_eq!(pool.trim_idle(30_100).as_slice(), [(big, 5)]);
        assert_eq!(pool.bytes, 32 << 20);
        assert!(pool.bytes <= crate::mips::POOL_WARM_BYTES);
        assert!(pool.trim_idle(u64::MAX).is_empty());
        assert_eq!(pool.take(large, big), None);
        for at in (1..=4).rev() {
            assert_eq!(pool.take(small, cap), Some(at));
        }
        assert_eq!(pool.bytes, 0);
        assert!(pool.give(large, big, 6));
        assert!(pool.trim_idle(40_000).is_empty());
        assert_eq!(pool.trim_idle(50_000).as_slice(), [(big, 6)]);
        assert_eq!(pool.bytes, 0);
    }

    /// A buffer's bytes outlive the map's reference while a request holds
    /// them, and go back to the pool only with the last.
    #[test]
    fn a_pooled_block_goes_back_with_its_last_reference() {
        let memory = super::Memory::for_read(10_000);
        assert_eq!(memory.len, 10_000);
        let held = memory.clone();
        drop(memory);
        // SAFETY: the held reference keeps the block; it is ours to write.
        unsafe { std::ptr::write_bytes(held.at, 0x5A, held.len) };
        drop(held);
        // A second buffer of the class works whether it reuses the block or not.
        let next = super::Memory::for_read(9_000);
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(next.at, 0, next.len) };
        assert!(next.cap >= next.len);
    }
}
