//! Five recording threads with active async compute. When it is off,
//! `LARP_SUBRENDER_WORKERS` can request up to eight. Also installs
//! a Dynamic LPT render-phase scheduler, 4-way Lighting phase split, phase 11
//! split, and critical-path thread priority boost (Lighting & RT phase 78) on
//! byte-verified retail `1.0.2.1`.
//!
//! Dynamic LPT scheduling, ready-aware worker pop, 4-way Lighting split,
//! phase 11 split, and RT phase 78 boost are adapted from `larp-more-better` /
//! `cuddlyblanket/larp-frontier` (GPL-3.0-or-later).
//!
//! The title records its parallel render phases on five threads, a count
//! compiled into it: its per-thread data are static arrays of five (by the
//! index byte in the thread's TLS block) or six (by index + flag, the
//! render thread first), addressed from some four thousand instructions,
//! and a setter called off those threads changes all six elements with
//! code written out six times. What is done about each, before the title
//! runs (the arrays first, the count last):
//!
//! 1. Every such array is moved to memory near the image with room behind
//!    it, and every instruction that addresses it is aimed there
//!    (`larp_loader::move_data`, which finds them itself and refuses on
//!    a count the build's table does not give). The first elements stay as
//!    they are laid out, so the title's code for its own five is unchanged.
//! 2. An added thread gets an index byte the build never used
//!    (`larp_game::subrender`, `added`), so its elements lie in that
//!    room, and the title's indexed code serves it as written.
//! 3. The setters that change "all six" are detoured to a thunk that runs
//!    each again for every added element (`larp_loader`, `replay`), from
//!    the first start of the recording threads on.
//! 4. What the title counts or encodes by thread: the count itself, the
//!    index byte a thread is given, the waiter's tag in a task's budget
//!    word (the thread's number, so it stays in four bits), the ranks that
//!    have a page reservation, and the mask of slots its contexts take in
//!    the textures' state records (a byte: eight threads at most). A record
//!    has two pointers for each of five such slots; an added thread's are
//!    kept here, by the record's address (`track_cell`).
//! 5. Arrays inside objects (the particle manager's, the async queue's
//!    events, the render-phase objects' viewports): the object is made
//!    longer and the added elements lie behind its end, or the array is
//!    used at its end. Where the title builds or rewrites an array element
//!    by element, with code written out for five, the added elements are
//!    done right after its last (`larp_loader::call_after`): the same
//!    call, or a copy of the last element where the title makes them alike.
//!
//! Async compute is turned off by the title's own switch: each recording
//! thread would have a second context for it, and the title has twelve
//! track slots for all its contexts (the render thread's and five threads'
//! two each are eleven).
//!
//! After the arrays are moved, a step that fails leaves the title's count
//! at five: the moved arrays alone change nothing it does.

use std::cell::{Cell, UnsafeCell};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};

use larp_game::subrender::{Act, By, Fill, Subrender, Table};

/// The build's recording threads, and the elements it has by slot.
const BUILT: usize = 5;

struct Live {
    table: &'static Subrender,
    base: usize,
    /// Where each of the table's arrays is now.
    homes: Vec<usize>,
    /// The index bytes of the threads added.
    added: &'static [u8],
}

static LIVE: OnceLock<Live> = OnceLock::new();

/// The element of an added thread (its number among the added ones, its
/// index byte) in an array addressed by `by`.
fn element(by: By, k: usize, index: u8) -> usize {
    match by {
        By::Slot => index as usize + 1,
        By::Worker => index as usize,
        By::Thread | By::Rank => BUILT + k,
    }
}

/// The elements the build has in an array, and the elements it gets.
fn elements(by: By, highest: u8) -> (usize, usize) {
    match by {
        By::Slot => (BUILT + 1, highest as usize + 2),
        By::Worker => (BUILT, highest as usize + 1),
        By::Thread | By::Rank => (BUILT, 16),
    }
}

/// The bytes a moved array gets: every row where it is, and the last one
/// as long as the highest element needs.
fn room(t: &Table, highest: u8) -> usize {
    let (built, all) = elements(t.by, highest);
    t.len - built * t.stride + all * t.stride
}

impl Live {
    /// Calls `each` with the address of every added thread's element in
    /// every row of array `i`, and of the build's last element in that row.
    fn added_elements(&self, i: usize, mut each: impl FnMut(usize, usize)) {
        let t = &self.table.tables[i];
        let (built, _) = elements(t.by, 0);
        for &row in t.rows {
            let first = self.homes[i] + row;
            for (k, &index) in self.added.iter().enumerate() {
                each(first + element(t.by, k, index) * t.stride, first + (built - 1) * t.stride);
            }
        }
    }
}

const SHARDS: usize = 64;
/// Total thread-local `track_cell` cache entries, arranged as
/// [`TRACK_CACHE_SETS`] sets of [`TRACK_CACHE_WAYS`] ways (same footprint as
/// the old 4096-entry direct-mapped cache: 64 KiB per thread).
const TRACK_CACHE_LEN: usize = 4096;
/// Ways per set. Two records whose addresses alias one set no longer evict
/// each other on every alternate lookup (open-world driving touches ~20k
/// records a frame), so a miss falls through to the shared `TRACK` shard lock
/// far less often.
const TRACK_CACHE_WAYS: usize = 2;
const TRACK_CACHE_SETS: usize = TRACK_CACHE_LEN / TRACK_CACHE_WAYS;
const VIEW_CACHE_LEN: usize = 64;

#[derive(Default)]
struct RecordHasher(u64);

impl Hasher for RecordHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_usize(byte as usize);
        }
    }

    fn write_usize(&mut self, word: usize) {
        self.0 = (self.0.rotate_left(5) ^ word as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type RecordMap<K, V> = HashMap<K, V, BuildHasherDefault<RecordHasher>>;

#[repr(align(64))]
struct Shard<K, V>(RwLock<Option<RecordMap<K, V>>>);

impl<K: Copy + Eq + Hash, V: Copy> Shard<K, V> {
    const EMPTY: Self = Self(RwLock::new(None));

    fn get(&self, key: K) -> Option<V> {
        self.0.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(&key).copied()
    }

    #[cold]
    fn get_or_make(&self, key: K, make: impl FnOnce() -> V) -> V {
        if let Some(value) = self.get(key) {
            return value;
        }
        let mut map = self.0.write().unwrap_or_else(|e| e.into_inner());
        *map.get_or_insert_with(Default::default).entry(key).or_insert_with(make)
    }
}

fn cache_slot(hash: u64, len: usize) -> usize {
    // Take high bits so regularly spaced records don't all hit one slot.
    (hash.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - len.ilog2())) as usize
}

type TrackCells = [AtomicU64; 6];
type ViewKey = (usize, usize, usize);

type TrackSlot = Cell<(usize, Option<&'static TrackCells>)>;
/// One 32-byte set: way 0 is the most recently used, way 1 the eviction victim.
type TrackSet = [TrackSlot; TRACK_CACHE_WAYS];

thread_local! {
    static TRACK_CACHE: [TrackSet; TRACK_CACHE_SETS] =
        const { [const { [const { Cell::new((0, None)) }; TRACK_CACHE_WAYS] }; TRACK_CACHE_SETS] };
    static VIEW_CACHE: [Cell<(ViewKey, usize)>; VIEW_CACHE_LEN] =
        const { [const { Cell::new(((0, 0, 0), 0)) }; VIEW_CACHE_LEN] };
}

/// The pointers a texture's state record would hold for the queue slots
/// behind the build's five (two for each: `first_use_rec`, `worker_xrec`),
/// by the record's address. A record's cells are never taken away: the
/// title clears a record it allocates, and so are they then.
static TRACK: [Shard<usize, &'static TrackCells>; SHARDS] = [const { Shard::EMPTY }; SHARDS];

/// Looks `entry` up in one 2-way LRU set, calling `miss` (and inserting its
/// result as most recently used, evicting the least recently used way) only
/// when neither way holds it. A hit in way 1 is promoted to way 0, so two
/// records alternating on one set both stay cached. A record's cells are
/// never freed or moved, so a cached pointer never needs invalidating.
#[inline]
fn track_cache_lookup(set: &TrackSet, entry: usize, miss: impl FnOnce() -> &'static TrackCells) -> &'static TrackCells {
    let mru = set[0].get();
    if mru.0 == entry && let Some(cells) = mru.1 {
        return cells;
    }
    let lru = set[1].get();
    if lru.0 == entry && let Some(cells) = lru.1 {
        set[1].set(mru);
        set[0].set(lru);
        return cells;
    }
    let cells = miss();
    set[1].set(mru);
    set[0].set((entry, Some(cells)));
    cells
}

/// Where record `entry` keeps pointer `kind` (0, 1) of queue slot `slot`
/// (5 to 7).
extern "C" fn track_cell(entry: usize, slot: usize, kind: usize) -> *const AtomicU64 {
    let at = ((slot - BUILT) * 2 + kind).min(5);
    let cells = TRACK_CACHE.with(|cache| {
        let set = &cache[cache_slot((entry >> 4) as u64, TRACK_CACHE_SETS)];
        track_cache_lookup(set, entry, || {
            TRACK[(entry >> 6) & (SHARDS - 1)].get_or_make(entry, || Box::leak(Box::new([const { AtomicU64::new(0) }; 6])))
        })
    });
    &cells[at]
}

/// After the title cleared a record it just allocated (`entry`).
fn track_made(entry: usize, _: usize) {
    // A positive TLS hit names permanent cells, even after record reuse.
    // On a miss another recorder may have made them: still check the
    // shared shard, without allocating a record or caching a negative.
    let cached = TRACK_CACHE.with(|cache| {
        let set = &cache[cache_slot((entry >> 4) as u64, TRACK_CACHE_SETS)];
        set.iter().find_map(|slot| {
            let (key, cells) = slot.get();
            if key == entry { cells } else { None }
        })
    });
    if let Some(cells) = cached.or_else(|| TRACK[(entry >> 6) & (SHARDS - 1)].get(entry)) {
        for cell in cells {
            cell.store(0, Ordering::Relaxed);
        }
    }
}

/// A view as the title keeps it (`rage_tex_view`): the texture at +8, the
/// range of its last transition at +0x12, its descriptor at +0x18.
#[repr(C, align(16))]
struct View([u8; 32]);

/// An added thread's views of the shadow maps' depth targets, by the row,
/// the thread and the target.
static SHADOW_VIEWS: [Shard<ViewKey, usize>; SHARDS] = [const { Shard::EMPTY }; SHARDS];

/// The view of target `index` of the row at `row` for the thread whose
/// index byte is `scaled / 16`. The title's five views of a target differ
/// in nothing but the range each thread writes before it uses its own
/// (they have one descriptor), and a use begins and ends within one call
/// on one thread: an added thread's is a copy of the first thread's, taken
/// again at every use so that it follows the title's making the views anew.
extern "C" fn shadow_view(row: usize, scaled: usize, index: usize) -> usize {
    let key = (row, scaled >> 4, index);
    let view = VIEW_CACHE.with(|cache| {
        let mut hash = RecordHasher::default();
        hash.write_usize(row >> 3);
        hash.write_usize(key.1);
        hash.write_usize(index);
        let cached = &cache[cache_slot(hash.finish(), VIEW_CACHE_LEN)];
        let (known, view) = cached.get();
        if known == key && view != 0 {
            return view;
        }
        let shard = (hash.finish() >> 48) as usize & (SHARDS - 1);
        let view = SHADOW_VIEWS[shard].get_or_make(key, || Box::into_raw(Box::new(View([0; 32]))) as usize);
        cached.set((key, view));
        view
    });
    unsafe {
        let first = *((*(row as *const usize) + index * 8) as *const usize);
        std::ptr::copy_nonoverlapping(first as *const u8, view as *mut u8, 32);
    }
    view
}

#[cfg(test)]
mod tests;

mod schedule;
mod lighting_split;
mod priority;
mod install;

pub(crate) use schedule::*;
pub(crate) use lighting_split::*;
use priority::*;
use install::*;

unsafe extern "C" {
    fn larp_shadow_view_r12();
    fn larp_shadow_view_r15();
    fn larp_track_load_first();
    fn larp_track_store_first();
    fn larp_track_clear_second();
    fn larp_track_load_second();
    fn larp_track_store_second();
    fn larp_track_clear_first();
}

// One routine for each of the six instructions (`track_slots`), called in
// its place: the instruction itself for a slot below five, else the same
// on the cell `track_cell` gives. `larp_track_cell` takes the record,
// the slot and the kind on the stack, returns the cell in rax and keeps
// every other register and the flags; the two that clear keep the flags
// themselves, the others stand before a `test` or a `cmp`.
std::arch::global_asm!(
    "
    .globl larp_track_cell
larp_track_cell:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {cell}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view
larp_shadow_view:
    pushfq
    push rbp
    mov rbp, rsp
    push rcx
    push rdx
    push r8
    push r9
    push r10
    push r11
    lea rsp, [rsp - 0x80]
    and rsp, -16
    movups [rsp + 0x20], xmm0
    movups [rsp + 0x30], xmm1
    movups [rsp + 0x40], xmm2
    movups [rsp + 0x50], xmm3
    movups [rsp + 0x60], xmm4
    movups [rsp + 0x70], xmm5
    mov rcx, [rbp + 40]
    mov rdx, [rbp + 32]
    mov r8, [rbp + 24]
    call {view}
    movups xmm0, [rsp + 0x20]
    movups xmm1, [rsp + 0x30]
    movups xmm2, [rsp + 0x40]
    movups xmm3, [rsp + 0x50]
    movups xmm4, [rsp + 0x60]
    movups xmm5, [rsp + 0x70]
    lea rsp, [rbp - 48]
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rcx
    pop rbp
    popfq
    ret

    .globl larp_shadow_view_r12
larp_shadow_view_r12:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r12, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r12, rax
    popfq
    ret

    .globl larp_shadow_view_r15
larp_shadow_view_r15:
    pushfq
    cmp eax, 80
    jae 1f
    mov rax, [rax + rdx]
    mov r15, [rax + rcx*8]
    popfq
    ret
1:  push rdx
    push rax
    push rcx
    call larp_shadow_view
    lea rsp, [rsp + 24]
    mov r15, rax
    popfq
    ret

    .globl larp_track_load_first
larp_track_load_first:
    cmp edi, 5
    jae 1f
    mov r12, [r13 + rdi*8]
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov r12, [rax]
    pop rax
    ret

    .globl larp_track_store_first
larp_track_store_first:
    cmp edi, 5
    jae 1f
    mov [r13 + rdi*8], r12
    ret
1:  push rax
    push r13
    push rdi
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], r12
    pop rax
    ret

    .globl larp_track_clear_second
larp_track_clear_second:
    pushfq
    cmp edi, 5
    jae 1f
    mov qword ptr [r13 + rdi*8 + 0x28], 0
    popfq
    ret
1:  push rax
    push r13
    push rdi
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret

    .globl larp_track_load_second
larp_track_load_second:
    cmp r12d, 5
    jae 1f
    mov rbx, [r14 + r12*8 + 0x28]
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov rbx, [rax]
    pop rax
    ret

    .globl larp_track_store_second
larp_track_store_second:
    cmp r12d, 5
    jae 1f
    mov [r14 + r12*8 + 0x28], rbx
    ret
1:  push rax
    push r14
    push r12
    push 1
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov [rax], rbx
    pop rax
    ret

    .globl larp_track_clear_first
larp_track_clear_first:
    pushfq
    cmp r12d, 5
    jae 1f
    mov qword ptr [r14 + r12*8], 0
    popfq
    ret
1:  push rax
    push r14
    push r12
    push 0
    call larp_track_cell
    lea rsp, [rsp + 24]
    mov qword ptr [rax], 0
    pop rax
    popfq
    ret
    ",
    cell = sym track_cell,
    view = sym shadow_view,
);

/// `frame_run_render_phases` as it was.
static RUN_PHASES: AtomicUsize = AtomicUsize::new(0);

/// In place of `frame_run_render_phases(list)`, whose first call makes the
/// recording threads: before that call, the added threads' elements of the
/// arrays marked so become copies of the build's last one (which no thread
/// has had for its own yet), their wait semaphores are made, and the
/// setters start to run for them too.
extern "system" fn run_phases(list: usize, b: usize, c: usize, d: usize) -> u64 {
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        let Some(live) = LIVE.get() else { return };
        let s = live.table;
        for (i, t) in s.tables.iter().enumerate() {
            if t.fill == Fill::Copy {
                // SAFETY: elements of an array of ours, `stride` long each;
                // no thread has an added element's index yet.
                live.added_elements(i, |element, last| unsafe {
                    std::ptr::copy_nonoverlapping(last as *const u8, element as *mut u8, t.stride);
                    for &at in t.fix {
                        let pointer = (element + at) as *mut usize;
                        if let Some(inside) = pointer.read().checked_sub(last).filter(|&inside| inside < t.stride) {
                            pointer.write(element + inside);
                        }
                    }
                });
            }
        }
        // SAFETY: the title's own maker of these semaphores, on its render
        // thread; the table of handles is ours, 16 long.
        let create: extern "system" fn(u32) -> usize = unsafe { std::mem::transmute(live.base + s.semaphore_create) };
        live.added_elements(s.wait_semaphores, |element, _| unsafe { (element as *mut usize).write(create(0)) });
        larp_loader::replay_for(live.added);
    });
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RUN_PHASES.load(Ordering::Acquire)) };
    let base = LPT_BASE.load(Ordering::Acquire);
    let (split, split_3way, split_4way) = if base != 0 && lighting_split_installed() {
        inject_lighting_split(list, base)
    } else {
        (false, false, false)
    };
    let p11_split = if base != 0 && p11_split_installed() {
        inject_p11_split(list, base, p11_split_enabled())
    } else {
        false
    };
    SPLIT_ACTIVE_THIS_FRAME.store(split, Ordering::Release);
    SPLIT_3WAY_ACTIVE_THIS_FRAME.store(split_3way, Ordering::Release);
    SPLIT_4WAY_ACTIVE_THIS_FRAME.store(split_4way, Ordering::Release);
    P11_SPLIT_ACTIVE_THIS_FRAME.store(p11_split, Ordering::Release);
    // The render half (`larp_core::phase::in_run_phases`): SysDependency
    // workers then sleep without spinning (`LARP_PHASE_AWARE_SPIN`).
    larp_core::phase::run_phases_enter();
    let result = original(list, b, c, d);
    // Wake any worker whose start was still deferred before the frame's
    // flags go. Split roles do not depend on these flags (a part is known by
    // its address or exact source instance, its tier fixed at injection),
    // and the next frame splits only once every part has finished
    // (`LIGHT_IN_FLIGHT` / `P11_IN_FLIGHT`); the flags only weigh the
    // scheduling of this frame's waves.
    lpt_flush_deferred_wakes();
    lpt_flush_pending_wakes();
    SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    SPLIT_3WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    SPLIT_4WAY_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    P11_SPLIT_ACTIVE_THIS_FRAME.store(false, Ordering::Release);
    larp_core::phase::run_phases_exit();
    result
}

// ============================================================================
// Dynamic LPT Scheduler, 4-Way Lighting Split, P11 Split & RT P78 Boost
// Adapted from `larp-more-better` / `cuddlyblanket/larp-frontier`
// (GPL-3.0-or-later), strictly gated and byte-verified against retail 1.0.2.1.
// ============================================================================

/// Retail `1.0.2.1` executable BLAKE3 digest (`larp_game::hooks`).
const RETAIL_1_0_2_1_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";
const RETAIL_RUN_PHASES_RVA: usize = 0x43C_38A0;

const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
const THREAD_PRIORITY_HIGHEST: i32 = 2;
const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
const THREAD_PRIORITY_ERROR_RETURN: i32 = i32::MAX;

#[repr(C)]
struct MemoryBasicInformation {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    kind: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> isize;
    fn GetThreadPriority(thread: isize) -> i32;
    fn SetThreadPriority(thread: isize, priority: i32) -> i32;
    fn VirtualQuery(
        address: *const core::ffi::c_void,
        buffer: *mut MemoryBasicInformation,
        length: usize,
    ) -> usize;
}

/// Returns true only for the exact byte-verified retail `1.0.2.1` executable.
fn is_retail_1_0_2_1(blake3_hex: &str, run_phases_rva: usize) -> bool {
    blake3_hex.eq_ignore_ascii_case(RETAIL_1_0_2_1_BLAKE3) && run_phases_rva == RETAIL_RUN_PHASES_RVA
}

#[derive(Clone, Copy)]
struct ByteCheck {
    name: &'static str,
    rva: usize,
    expected: &'static [u8],
}

#[derive(Clone, Copy)]
struct CallSitePatch {
    name: &'static str,
    rva: usize,
    expected: [u8; 5],
}

/// Formats bytes as lowercase hex for mismatch diagnostics.
fn hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Verifies every expected byte signature at `base + rva` before any patch is
/// written. Fails closed with a descriptive error on the first mismatch.
///
/// # Safety
/// Every `[base + check.rva .. base + check.rva + check.expected.len()]` range
/// must point to readable mapped memory.
unsafe fn verify_byte_checks(base: usize, checks: &[ByteCheck]) -> Result<(), String> {
    for check in checks {
        // SAFETY: caller guarantees readable mapped memory for this image.
        let actual = unsafe { std::slice::from_raw_parts((base + check.rva) as *const u8, check.expected.len()) };
        if actual != check.expected {
            return Err(format!(
                "{} at title+{:#x} byte mismatch (expected {}, got {})",
                check.name,
                check.rva,
                hex_bytes(check.expected),
                hex_bytes(actual),
            ));
        }
    }
    Ok(())
}

/// Verifies every 5-byte `E8 rel32` call site at `base + rva` before any hook
/// in the group is installed.
///
/// # Safety
/// Every `[base + site.rva .. base + site.rva + 5]` range must point to
/// readable mapped memory.
unsafe fn verify_call_sites(base: usize, sites: &[CallSitePatch]) -> Result<(), String> {
    for site in sites {
        if site.expected[0] != 0xE8 {
            return Err(format!("{} at title+{:#x} is not a direct call (E8)", site.name, site.rva));
        }
        // SAFETY: caller guarantees readable mapped memory for this image.
        let actual = unsafe { std::slice::from_raw_parts((base + site.rva) as *const u8, 5) };
        if actual != site.expected {
            return Err(format!(
                "{} at title+{:#x} byte mismatch (expected {}, got {})",
                site.name,
                site.rva,
                hex_bytes(&site.expected),
                hex_bytes(actual),
            ));
        }
    }
    Ok(())
}

// Retail 1.0.2.1 byte-verified call sites and target prologues.
const SITE_LOCK: CallSitePatch = CallSitePatch { name: "lpt_lock_and_wake", rva: 0x43C_3B41, expected: [0xE8, 0xFA, 0x7A, 0xAD, 0x00] };
const SITE_WAKE: CallSitePatch = CallSitePatch { name: "lpt_defer_wake", rva: 0x43C_407A, expected: [0xE8, 0xB1, 0x18, 0xC4, 0xFB] };
const SITE_POP_LOCK: CallSitePatch = CallSitePatch { name: "lpt_worker_lock_and_pick", rva: 0x43C_42AC, expected: [0xE8, 0x8F, 0x73, 0xAD, 0x00] };
const SITE_EXEC: CallSitePatch = CallSitePatch { name: "lpt_exec_task", rva: 0x43C_430F, expected: [0xE8, 0x5C, 0x00, 0x00, 0x00] };
/// The two `call 0x4e9b630` (`unlock(queue_mutex)`) that end the flush loop
/// begun at `SITE_LOCK` (larp-more-better v0.6.3, `LARP_SUBRENDER_UNLOCK_WAKE`).
const SITE_UNLOCK: CallSitePatch = CallSitePatch { name: "lpt_unlock_and_wake", rva: 0x43C_3B96, expected: [0xE8, 0x95, 0x7A, 0xAD, 0x00] };
const SITE_UNLOCK_FULL: CallSitePatch =
    CallSitePatch { name: "lpt_unlock_and_wake (full ring)", rva: 0x43C_3C08, expected: [0xE8, 0x23, 0x7A, 0xAD, 0x00] };
/// The title's `queue_mutex` lock and unlock functions.
const QUEUE_LOCK_RVA: usize = 0x4E9_B640;
const QUEUE_UNLOCK_RVA: usize = 0x4E9_B630;

// The end of a wave in `run_phases` (`LARP_SUBRENDER_DEFER_WAKE`). For each
// worker it woke, the render thread takes the queue mutex (`SITE_LOCK`),
// queues one NULL sentinel, leaves the mutex and releases the queue's
// semaphore (`0x43c3b3e..0x43c3bf1`); a full ring skips the sentinel. Then
// it waits for each task's done event (`0x43c3d48..`) and for each worker's.
const SITE_WAVE_WAIT: CallSitePatch = CallSitePatch { name: "lpt_wave_wait", rva: 0x43C_3D58, expected: [0xE8, 0x73, 0x47, 0xDB, 0xFB] };
/// `mov edx, INFINITE; jmp [WaitForSingleObject]`.
const WAVE_WAIT_RVA: usize = 0x0017_84D0;
/// The workers the title woke for the wave in flight: its sentinel loop's bound.
const WAVE_WORKERS_RVA: usize = 0x09C3_D7DC;
/// The entries of the workers' task ring.
const QUEUE_RING_LEN: usize = 128;
const DEFER_WAKE_CHECKS: [ByteCheck; 5] = [
    // cmp dword [workers], 0; movabs rdi, 1 << 32; je 0x43c3d3b;
    // xor r14d, r14d; mov rcx, rbx (then `SITE_LOCK`)
    ByteCheck {
        name: "sentinel loop entry",
        rva: 0x043C_3B24,
        expected: &[
            0x83, 0x3D, 0xB1, 0x9C, 0x87, 0x05, 0x00, 0x48, 0xBF, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
            0x0F, 0x84, 0x00, 0x02, 0x00, 0x00, 0x45, 0x31, 0xF6, 0x48, 0x89, 0xD9,
        ],
    },
    // mov eax, [count]; cmp eax, 0x80; je 0x43c3c05; mov eax, [write];
    // inc eax; mov [write], eax; cmp eax, 0x80; je 0x43c3bf6;
    // mov eax, [write]; lea rcx, [ring]; cdqe; mov qword [rcx + rax*8], 0;
    // mov rcx, rbx; mov eax, [write]; inc dword [count]; call 0x4e9b630
    ByteCheck {
        name: "sentinel push",
        rva: 0x043C_3B46,
        expected: &[
            0x8B, 0x05, 0x04, 0x83, 0x87, 0x05, 0x3D, 0x80, 0x00, 0x00, 0x00, 0x0F, 0x84, 0xAE, 0x00, 0x00, 0x00,
            0x8B, 0x05, 0xEB, 0x82, 0x87, 0x05, 0xFF, 0xC0, 0x89, 0x05, 0xE3, 0x82, 0x87, 0x05, 0x3D, 0x80, 0x00,
            0x00, 0x00, 0x0F, 0x84, 0x86, 0x00, 0x00, 0x00, 0x8B, 0x05, 0xD2, 0x82, 0x87, 0x05, 0x48, 0x8D, 0x0D,
            0xB3, 0x7E, 0x87, 0x05, 0x48, 0x98, 0x48, 0xC7, 0x04, 0xC1, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0xD9,
            0x8B, 0x05, 0xB8, 0x82, 0x87, 0x05, 0xFF, 0x05, 0xBA, 0x82, 0x87, 0x05, 0xE8, 0x95, 0x7A, 0xAD, 0x00,
        ],
    },
    // inc r14d; cmp r14d, [workers]; jb 0x43c3b3e; jmp 0x43c3d3b
    ByteCheck {
        name: "sentinel loop end",
        rva: 0x043C_3BE1,
        expected: &[
            0x41, 0xFF, 0xC6, 0x44, 0x3B, 0x35, 0xF1, 0x9B, 0x87, 0x05, 0x0F, 0x82, 0x4D, 0xFF, 0xFF, 0xFF, 0xE9,
            0x45, 0x01, 0x00, 0x00,
        ],
    },
    // mov rdi, rbp; mov r12d, r12d; lea r14, [tasks + 0x28]; mov rcx, r14;
    // lea rbp, [r14 - 0x28]; call 0x55acf10; mov rcx, [r14 - 0x10]
    // (then `SITE_WAVE_WAIT`)
    ByteCheck {
        name: "wave completion wait",
        rva: 0x043C_3D3B,
        expected: &[
            0x48, 0x89, 0xEF, 0x45, 0x89, 0xE4, 0x4C, 0x8D, 0x35, 0x40, 0x81, 0x87, 0x05, 0x4C, 0x89, 0xF1, 0x49,
            0x8D, 0x6E, 0xD8, 0xE8, 0xBC, 0x91, 0x1E, 0x01, 0x49, 0x8B, 0x4E, 0xF0,
        ],
    },
    ByteCheck {
        name: "wait wrapper",
        rva: WAVE_WAIT_RVA,
        expected: &[0xBA, 0xFF, 0xFF, 0xFF, 0xFF, 0x48, 0xFF, 0x25, 0x44, 0xB6, 0x61, 0x06],
    },
];

const FREE_PHASE_RVA: usize = 0x04EA_5B20;
const FREE_PHASE_ENTRY: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
const FREE_PHASE_CHECKS: [ByteCheck; 2] = [
    ByteCheck { name: "free_phase entry", rva: FREE_PHASE_RVA, expected: &FREE_PHASE_ENTRY },
    // `mov qword ptr [rax + 0x10e8], 0` replicated in `safe_free_phase`.
    ByteCheck {
        name: "free_phase tls clear",
        rva: 0x04EA_5B43,
        expected: &[0x48, 0xC7, 0x80, 0xE8, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
    },
];

// Adapted from VODKA v0.8.0, GPL-3.0-or-later (#3051 per-role lighting
// viewport, #3543 mirror filter weights).
const SITE_LIGHT_VP: CallSitePatch = CallSitePatch { name: "light_vp", rva: 0x015B_4B3A, expected: [0xE8, 0xA1, 0xF3, 0xA4, 0x03] };
const SITE_LIGHT_3F: CallSitePatch = CallSitePatch { name: "light_at_3f", rva: 0x015B_4B71, expected: [0xE8, 0xDA, 0x4E, 0xDB, 0xFE] };
const SITE_LIGHT_5120: CallSitePatch = CallSitePatch { name: "light_at_5120", rva: 0x015B_5120, expected: [0xE8, 0x4B, 0x7A, 0xB1, 0x03] };
const SITE_MIRROR_WEIGHTS: CallSitePatch =
    CallSitePatch { name: "mirror_weights", rva: 0x025E_852E, expected: [0xE8, 0x2D, 0x4F, 0x85, 0x02] };
const SITE_LIGHT_47: CallSitePatch = CallSitePatch { name: "light_at_47", rva: 0x015B_58AE, expected: [0xE8, 0x9D, 0x41, 0xDB, 0xFE] };
const SITE_LIGHT_48: CallSitePatch = CallSitePatch { name: "light_at_48", rva: 0x015B_5C14, expected: [0xE8, 0x37, 0x3E, 0xDB, 0xFE] };
const SITE_LIGHT_49: CallSitePatch = CallSitePatch { name: "light_at_49", rva: 0x015B_5C66, expected: [0xE8, 0xE5, 0x3D, 0xDB, 0xFE] };
const SITE_LIGHT_49B: CallSitePatch = CallSitePatch { name: "light_at_49b", rva: 0x015B_6207, expected: [0xE8, 0x04, 0x23, 0xCE, 0x01] };
// Adapted from VODKA v0.9.0 (7de8424a4), GPL-3.0-or-later (`light_at_62eb`).
const SITE_LIGHT_62EB: CallSitePatch = CallSitePatch { name: "light_at_62eb", rva: 0x015B_62EB, expected: [0xE8, 0x30, 0x40, 0xFE, 0x01] };
const SITE_LIGHT_63B4: CallSitePatch = CallSitePatch { name: "light_at_63b4", rva: 0x015B_63B4, expected: [0xE8, 0x27, 0xBF, 0xD1, 0x03] };
const SITE_LIGHT_4E: CallSitePatch = CallSitePatch { name: "light_at_4e", rva: 0x015B_644A, expected: [0xE8, 0x01, 0x36, 0xDB, 0xFE] };

// Both mirror helpers are short wrappers. Check each entire entry, including
// the final jump, before installing any part of the lighting split. They are
// also the upload/notify pair `rebind_deferred_mirror_cbvs` calls.
const MIRROR_UPLOAD: ByteCheck = ByteCheck {
    name: "mirror weights upload",
    rva: 0x04E3_D460,
    expected: &[0x48, 0x81, 0xC1, 0x80, 0x27, 0x01, 0x00, 0xE9, 0x54, 0xA4, 0x1F, 0xFB],
};
const MIRROR_NOTIFY: ByteCheck = ByteCheck {
    name: "mirror weights notify",
    rva: 0x04DA_8E20,
    expected: &[0x0F, 0xB7, 0xD2, 0x41, 0xB1, 0x01, 0xC1, 0xEA, 0x02, 0xE9, 0xE2, 0xDC, 0x25, 0xFB],
};
const LIGHT_2WAY_TARGET_CHECKS: [ByteCheck; 7] = [
    MIRROR_UPLOAD,
    MIRROR_NOTIFY,
    // The title uploads the 48-byte mirror constants from the stack, then
    // notifies the context with the returned pointer and clears its slot flag.
    ByteCheck {
        name: "mirror weights upload arguments",
        rva: 0x025E_851B,
        expected: &[
            0x4C, 0x8D, 0x44, 0x24, 0x20, 0x41, 0xB9, 0x30, 0x00, 0x00, 0x00,
            0x89, 0xF2, 0xC1, 0xEB, 0x02, 0x48, 0x89, 0xF9,
        ],
    },
    ByteCheck {
        name: "mirror weights notify and clear",
        rva: 0x025E_8533,
        expected: &[
            0x48, 0x89, 0xF9, 0x89, 0xF2, 0x49, 0x89, 0xC0, 0xE8, 0xE0, 0x08, 0x7C, 0x02,
            0x66, 0xC7, 0x84, 0x5F, 0xC0, 0x70, 0x00, 0x00, 0x00, 0x00,
        ],
    },
    // lea rcx, [rbx + 0x780] / mov [rsp + 0x98], rcx before SITE_LIGHT_VP.
    ByteCheck {
        name: "lighting viewport and saved slot",
        rva: 0x015B_4B2B,
        expected: &[0x48, 0x8D, 0x8B, 0x80, 0x07, 0x00, 0x00, 0x48, 0x89, 0x8C, 0x24, 0x98, 0x00, 0x00, 0x00],
    },
    ByteCheck { name: "lighting body", rva: 0x015B_4AB0, expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54] },
    ByteCheck { name: "lighting epilog", rva: 0x015B_6D84, expected: &[0xE8, 0xF7, 0x65, 0xA7, 0x00, 0xE8, 0xD2, 0xD3, 0xA4, 0x03] },
];
/// `0x15b5c3c`: `mov eax, [rip + 0x5852eea]` (strict), then the title's TLS
/// array load at `0x15b5c42`, which `larp_loader::tls` rewrites when the
/// image's TLS index is not 0.
const LIGHT_49_TARGET_CHECK: TlsLoadCheck =
    TlsLoadCheck { name: "lighting 0x49 target", rva: 0x015B_5C3C, prefix: &[0x8B, 0x05, 0xEA, 0x2E, 0x85, 0x05] };

/// A strict byte prefix followed by one 9-byte `mov r64, gs:[0x58]`.
#[derive(Clone, Copy)]
struct TlsLoadCheck {
    name: &'static str,
    rva: usize,
    prefix: &'static [u8],
}

/// Length of `mov rcx, gs:[0x58]` (`65 48 8B 0C 25 58 00 00 00`).
const TLS_LOAD_LEN: usize = 9;
/// Exact retail `mov rcx, gs:[0x58]` at `0x15b5c42`.
const TLS_RCX_LOAD: [u8; TLS_LOAD_LEN] = [0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0x00, 0x00, 0x00];
/// What `larp_loader::tls::patch` leaves after its `call thunks[1]` (`nop4`).
const TLS_LOAD_RELOCATED_TAIL: [u8; 4] = [0x0F, 0x1F, 0x40, 0x00];
/// `lea rcx, [rcx + disp32]` emitted by `larp_loader::tls::thunks` for `rcx` (`reg = 1`).
const TLS_RCX_THUNK_LEA: [u8; 3] = [0x48, 0x8D, 0x89];
/// Exact length of the `rcx` thunk: `mov rcx, gs:[0x58]` (9) + `lea rcx, [rcx + disp32]` (7) + `ret` (1).
const TLS_RCX_THUNK_LEN: usize = 17;

/// True when `[addr .. addr + len]` lies inside one committed, readable page range.
fn is_readable_range(addr: usize, len: usize) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const PAGE_READ_MASK: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut mbi = core::mem::MaybeUninit::<MemoryBasicInformation>::zeroed();
    // SAFETY: `VirtualQuery` probes process address-space metadata without dereferencing `addr`.
    let got = unsafe {
        VirtualQuery(
            addr as *const core::ffi::c_void,
            mbi.as_mut_ptr(),
            core::mem::size_of::<MemoryBasicInformation>(),
        )
    };
    if got < core::mem::size_of::<MemoryBasicInformation>() {
        return false;
    }
    // SAFETY: `VirtualQuery` initialized `mbi` when returning `>= size_of`.
    let mbi = unsafe { mbi.assume_init() };
    let Some(region_end) = mbi.base_address.checked_add(mbi.region_size) else {
        return false;
    };
    mbi.state == MEM_COMMIT
        && (mbi.protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0
        && (mbi.protect & PAGE_READ_MASK) != 0
        && addr >= mbi.base_address
        && end <= region_end
}

/// True when `bytes` is the exact `rcx` thunk generated by `larp_loader::tls::thunks`:
/// `mov rcx, gs:[0x58]; lea rcx, [rcx + index*8]; ret` (`index >= 1`).
fn is_tls_rcx_thunk(bytes: &[u8]) -> bool {
    let Ok(bytes) = <&[u8; TLS_RCX_THUNK_LEN]>::try_from(bytes) else {
        return false;
    };
    let disp = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    bytes[..TLS_LOAD_LEN] == TLS_RCX_LOAD
        && bytes[TLS_LOAD_LEN..TLS_LOAD_LEN + 3] == TLS_RCX_THUNK_LEA
        && disp != 0
        && disp % 8 == 0
        && bytes[16] == 0xC3
}

/// True for the exact retail `mov rcx, gs:[0x58]` or for `larp_loader::tls::patch`'s
/// `call thunks[rcx]; nop4` pointing to a validated `rcx` TLS thunk.
fn is_tls_rcx_load_at(load_addr: usize, bytes: &[u8]) -> bool {
    let Ok(bytes) = <&[u8; TLS_LOAD_LEN]>::try_from(bytes) else {
        return false;
    };
    if *bytes == TLS_RCX_LOAD {
        return true;
    }
    if bytes[0] != 0xE8 || bytes[5..] != TLS_LOAD_RELOCATED_TAIL {
        return false;
    }
    let rel = i32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
    if rel == 0 {
        return false;
    }
    let Some(next_ip) = load_addr.checked_add(5) else {
        return false;
    };
    let target = next_ip.wrapping_add(rel as isize as usize);
    if !is_readable_range(target, TLS_RCX_THUNK_LEN) {
        return false;
    }
    // SAFETY: `is_readable_range` confirmed `[target .. target + TLS_RCX_THUNK_LEN]` is committed and readable.
    let thunk = unsafe { std::slice::from_raw_parts(target as *const u8, TLS_RCX_THUNK_LEN) };
    is_tls_rcx_thunk(thunk)
}

/// Verifies `check.prefix` byte for byte and the `rcx` TLS array load after it in
/// either of its two forms (see [`is_tls_rcx_load_at`]).
///
/// # Safety
/// `[base + check.rva .. + prefix.len() + 9]` must be readable mapped memory.
unsafe fn verify_tls_load_check(base: usize, check: &TlsLoadCheck) -> Result<(), String> {
    let len = check.prefix.len() + TLS_LOAD_LEN;
    let site_addr = base + check.rva;
    // SAFETY: caller guarantees readable mapped memory for this image.
    let actual = unsafe { std::slice::from_raw_parts(site_addr as *const u8, len) };
    let (prefix, load) = actual.split_at(check.prefix.len());
    if prefix != check.prefix || !is_tls_rcx_load_at(site_addr + check.prefix.len(), load) {
        return Err(format!(
            "{} at title+{:#x} byte mismatch (expected {} + mov rcx, gs:[0x58] or validated TLS thunk call, got {})",
            check.name,
            check.rva,
            hex_bytes(check.prefix),
            hex_bytes(actual),
        ));
    }
    Ok(())
}
const LIGHT_3WAY_TARGET_CHECKS: [ByteCheck; 1] = [
    ByteCheck { name: "lighting 0x63ab target", rva: 0x015B_63AB, expected: &[0x49, 0x8B, 0x4D, 0x00, 0xBA, 0x01, 0x00, 0x00, 0x00] },
];
/// `0x15b4dd8`: `mov rax, [rip + 0x7a27791]` (`0x08fd_c570`), `cmp qword ptr [rax + 0x248], 0`,
/// `setne dil`, `cmp dword ptr [rax + 0x8], 0`, `setne sil`. Check the final AND
/// and all three uses of the predicate replicated for Part A2 in `on_light_at_3f`.
const LIGHT_4WAY_TARGET_CHECKS: [ByteCheck; 5] = [
    ByteCheck {
        name: "lighting dil load",
        rva: 0x015B_4DD8,
        expected: &[
            0x48, 0x8B, 0x05, 0x91, 0x77, 0xA2, 0x07,
            0x48, 0x83, 0xB8, 0x48, 0x02, 0x00, 0x00, 0x00,
            0x40, 0x0F, 0x95, 0xC7,
            0x83, 0x78, 0x08, 0x00,
            0x40, 0x0F, 0x95, 0xC6,
        ],
    },
    ByteCheck { name: "lighting and dil, sil", rva: 0x015B_4E09, expected: &[0x40, 0x20, 0xF7] },
    ByteCheck { name: "lighting test dil 1", rva: 0x015B_57E8, expected: &[0x40, 0x84, 0xFF] },
    ByteCheck { name: "lighting test dil 2", rva: 0x015B_5875, expected: &[0x40, 0x84, 0xFF] },
    ByteCheck { name: "lighting test dil 3", rva: 0x015B_59EA, expected: &[0x40, 0x84, 0xFF] },
];

const SITE_P11_58: CallSitePatch = CallSitePatch { name: "p11_at_58", rva: 0x0125_8B62, expected: [0xE8, 0xE9, 0x0E, 0x11, 0xFF] };
const SITE_P11_6D: CallSitePatch = CallSitePatch { name: "p11_at_6d", rva: 0x0125_90BA, expected: [0xE8, 0x91, 0x09, 0x11, 0xFF] };
/// `0x1259370: call 0x200f610`, right before the Phase 11 epilog: flushes the
/// worker batch and clears the viewport and TLS state (`0x12b8`, `0x972`).
/// Adapted from VODKA v0.8.0, GPL-3.0-or-later (Phase 11 Part A cleanup).
const P11_CLEANUP: usize = 0x0125_9370;
const P11_TARGET_CHECKS: [ByteCheck; 7] = [
    // Part B's scene colour UAV request (`p11_track_scene_uav`): the UAV
    // getter, the tracker, and the title's own request in B
    // (0x1259248..0x1259295) whose arguments it copies. Adapted from VODKA
    // v0.8.0, GPL-3.0-or-later.
    ByteCheck { name: "p11 scene UAV getter", rva: 0x0542_5710, expected: &[0x48, 0x8B, 0x05, 0x41, 0x04, 0x24, 0x02, 0xC3] },
    ByteCheck { name: "p11 track request", rva: 0x04DB_CE00, expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53] },
    ByteCheck {
        name: "p11 scene UAV request",
        rva: 0x0125_9248,
        expected: &[
            0x49, 0x8B, 0x3F, 0xE8, 0xC0, 0xC4, 0x1C, 0x04, 0x48, 0x85, 0xC0, 0x74, 0x40, 0x4C, 0x8B, 0x40, 0x08, 0x41, 0x0F, 0xB7, 0x48, 0x12, 0xFF,
            0xC9, 0x66, 0x3B, 0x0D, 0x51, 0xA8, 0x6E, 0x09, 0x73, 0x2C, 0x0F, 0xB7, 0x48, 0x16, 0x4C, 0x8D, 0x4C, 0x24, 0x48, 0xB2, 0x01, 0x66, 0x41,
            0x89, 0x49, 0x04, 0x48, 0x89, 0xF9, 0x8B, 0x40, 0x12, 0x41, 0x89, 0x01, 0xC6, 0x87, 0xA4, 0x21, 0x01, 0x00, 0x01, 0x66, 0xC7, 0x44, 0x24,
            0x20, 0x05, 0x01, 0xE8, 0x6B, 0x3B, 0xB6, 0x03,
        ],
    },
    ByteCheck { name: "p11 body", rva: 0x0125_8AE0, expected: &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57] },
    ByteCheck { name: "p11 0x6d target", rva: 0x0125_90B2, expected: &[0x49, 0x8B, 0x0F, 0xBA, 0x6D, 0x00, 0x00, 0x00] },
    ByteCheck {
        name: "p11 cleanup and epilog",
        rva: P11_CLEANUP,
        expected: &[0xE8, 0x9B, 0x62, 0xDB, 0x00, 0x48, 0x89, 0xF1, 0xBA, 0xCA, 0x33, 0x36, 0x2F],
    },
    // `EndRenderTargets` (`0x4addf0`): clears `byte [rcx + 0x1237c]` from 1 to 0, replicated in `on_p11_at_6d`.
    ByteCheck {
        name: "p11 end_rt",
        rva: 0x004A_DDF0,
        expected: &[0x80, 0xB9, 0x7C, 0x23, 0x01, 0x00, 0x01, 0x75, 0x07, 0xC6, 0x81, 0x7C, 0x23, 0x01, 0x00, 0x00, 0xC3],
    },
];

/// Subrender worker-queue scheduling mode (`LARP_SUBRENDER_LPT`):
/// - `Off`: passthrough FIFO (baseline).
/// - `TopN(n)`: hoist the `n` heaviest ready phases to the front of the
///   parallel batch while keeping remaining tasks in original FIFO order.
/// - `Dynamic`: hoist ready phases with live EMA >= 1.2 ms descending by EMA
///   duration (capped to keep >= 2 FIFO workers), keeping tiny tasks in FIFO
///   order so GPU submission stays fed.
/// - `All`: full dynamic LPT (same heavy-threshold hoist under the worker room
///   cap).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LptMode {
    Off,
    TopN(usize),
    Dynamic,
    All,
}

fn parse_lpt_mode(val: Option<&str>) -> LptMode {
    let Some(val) = val else {
        return LptMode::Dynamic;
    };
    let s = val.trim().to_ascii_lowercase();
    match s.as_str() {
        "0" | "off" | "false" | "no" => LptMode::Off,
        "all" | "full" => LptMode::All,
        "dyn" | "dynamic" | "auto" => LptMode::Dynamic,
        "top6" => LptMode::TopN(6),
        "1" | "on" | "true" | "top4" => LptMode::TopN(4),
        _ => match s.parse::<usize>() {
            Ok(0) => LptMode::Off,
            Ok(n) => LptMode::TopN(n.min(32)),
            Err(_) => LptMode::Dynamic,
        },
    }
}

fn lpt_mode() -> LptMode {
    static MODE: OnceLock<LptMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_lpt_mode(std::env::var("LARP_SUBRENDER_LPT").ok().as_deref()))
}

/// Parses `LARP_LPT_HOIST_DEP`:
/// - `"0"` / `"off"` -> never hoist `dep_sem != 0` phases
/// - `"cap5"` / `"cap6"` (default) / `"cap7"` -> hoist ready `dep_sem != 0`
///   phases up to the hoist cap (further bounded by `workers - 2` so at least
///   2 workers always drain strict FIFO)
/// - `"ready"` -> hoist all ready (`sem_val < 0`) `dep_sem != 0` phases up to
///   the worker room bound
fn parse_hoist_dep_mode(val: Option<&str>) -> (bool, usize, &'static str) {
    let s = val.unwrap_or("cap6").trim().to_ascii_lowercase();
    match s.as_str() {
        "0" | "off" | "false" | "no" => (false, 128, "off"),
        "cap5" => (true, 5, "cap5"),
        "cap7" => (true, 7, "cap7"),
        "ready" => (true, 128, "ready"),
        _ => (true, 6, "cap6"),
    }
}

/// The function of `reset` as it was.
static RESET: AtomicUsize = AtomicUsize::new(0);

/// In place of the function that sets every element of an array to -1: the
/// function, then the same for the added threads' elements.
extern "system" fn reset(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(RESET.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    if let Some(live) = LIVE.get() {
        let i = live.table.reset.1;
        let stride = live.table.tables[i].stride;
        // SAFETY: elements of an array of ours.
        live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, stride) });
    }
    result
}

/// After call `k` of `built`, whose rcx was `first`: the same for each
/// added thread's element, which lies as far behind the build's last as
/// its index says.
fn built(first: usize, k: usize) {
    let Some(live) = LIVE.get() else { return };
    let built = &live.table.built[k];
    let (count, _) = elements(built.by, 0);
    let rel = i32::from_le_bytes([built.call.bytes[1], built.call.bytes[2], built.call.bytes[3], built.call.bytes[4]]);
    let callee = (live.base + built.call.rva + 5).wrapping_add_signed(rel as isize);
    for &row in built.rows {
        let last = first.wrapping_add_signed(row);
        for (k, &index) in live.added.iter().enumerate() {
            let added = match built.into {
                Some(table) => live.homes[table] + element(built.by, k, index) * built.stride,
                None => last + (element(built.by, k, index) - (count - 1)) * built.stride,
            };
            // SAFETY: an element of an array of ours, or of an object the
            // title allocated as long as `grown` says; the function is the
            // one the title's call names, which takes the element only.
            unsafe {
                match built.act {
                    Act::Call => {
                        let call: extern "system" fn(usize) -> usize = std::mem::transmute(callee);
                        call(added);
                    }
                    Act::Copy => std::ptr::copy_nonoverlapping(last as *const u8, added as *mut u8, built.stride),
                }
            }
        }
    }
}

/// The functions that make and that refresh the slots' viewports, as they
/// were.
static VIEWPORTS_CREATE: AtomicUsize = AtomicUsize::new(0);
static VIEWPORTS_REFRESH: AtomicUsize = AtomicUsize::new(0);

/// The added threads' viewports of the table of seven: allocated if the
/// build's last is and they are not, and its bytes.
fn slot_viewports() {
    let Some(live) = LIVE.get() else { return };
    let v = &live.table.slot_viewports;
    let table = live.homes[v.table] as *mut usize;
    // SAFETY: the table of ours, as long as the highest index needs; the
    // title's allocator, on a thread of the title's.
    unsafe {
        let last = table.add(BUILT + 1).read();
        if last == 0 {
            return;
        }
        let allocate: extern "system" fn(usize) -> usize = std::mem::transmute(live.base + v.allocate);
        for &index in live.added {
            // A thread's slot, and the one after it.
            for entry in [index as usize + 1, index as usize + 2] {
                let mut viewport = table.add(entry).read();
                if viewport == 0 {
                    viewport = allocate(v.size);
                    if viewport == 0 {
                        continue;
                    }
                }
                std::ptr::copy_nonoverlapping(last as *const u8, viewport as *mut u8, v.size);
                table.add(entry).write(viewport);
            }
        }
    }
}

extern "system" fn viewports_create(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_CREATE.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

extern "system" fn viewports_refresh(a: usize, b: usize, c: usize, d: usize) -> u64 {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> u64 = unsafe { std::mem::transmute(VIEWPORTS_REFRESH.load(Ordering::Acquire)) };
    let result = original(a, b, c, d);
    slot_viewports();
    result
}

/// The particle manager's three arrays at its end: (offset, bytes, fill).
fn particle_arrays(s: &Subrender) -> ([(usize, usize, u8); 3], usize) {
    let all = *s.added.iter().max().unwrap_or(&0) as usize + 1;
    let mut at = s.particles.size;
    let arrays = s.particles.arrays.map(|(_, stride, fill)| {
        let array = (at, all * stride, fill);
        at += (all * stride).next_multiple_of(8);
        array
    });
    (arrays, at.next_multiple_of(16))
}

/// The particle manager's constructor as it was.
static PARTICLES: AtomicUsize = AtomicUsize::new(0);

/// In place of the particle manager's constructor: the constructor, then
/// the arrays at the object's end filled as it fills the build's.
extern "system" fn particles(this: usize, b: usize, c: usize, d: usize) -> usize {
    // SAFETY: the address the detour stored, of the function's moved start.
    let original: extern "system" fn(usize, usize, usize, usize) -> usize = unsafe { std::mem::transmute(PARTICLES.load(Ordering::Acquire)) };
    let result = original(this, b, c, d);
    if let Some(live) = LIVE.get() {
        for (at, bytes, fill) in particle_arrays(live.table).0 {
            // SAFETY: the object is allocated as long as these arrays need.
            unsafe { std::ptr::write_bytes((this + at) as *mut u8, fill, bytes) };
        }
    }
    result
}

/// The async queue's length with an event for every slot.
fn async_queue_size(s: &Subrender) -> usize {
    (s.async_queue.events_at + (*s.added.iter().max().unwrap_or(&0) as usize + 2) * 8).next_multiple_of(16)
}

/// In place of the call of the async queue's constructor: the call, then
/// an event for every slot behind the build's six.
extern "system" fn async_queue(this: usize, b: usize, c: usize, d: usize) -> usize {
    let Some(live) = LIVE.get() else { return 0 };
    let q = &live.table.async_queue;
    let rel = i32::from_le_bytes([q.construct.bytes[1], q.construct.bytes[2], q.construct.bytes[3], q.construct.bytes[4]]);
    let target = (live.base + q.construct.rva + 5).wrapping_add_signed(rel as isize);
    // SAFETY: the constructor the title's call names, and its own maker of
    // these events; the object is allocated as long as the events need.
    unsafe {
        let constructor: extern "system" fn(usize, usize, usize, usize) -> usize = std::mem::transmute(target);
        let result = constructor(this, b, c, d);
        let create: extern "system" fn() -> usize = std::mem::transmute(live.base + q.event_create);
        for slot in BUILT + 1..(async_queue_size(live.table) - q.events_at) / 8 {
            ((this + q.events_at + slot * 8) as *mut usize).write(create());
        }
        result
    }
}

/// `mov byte [rax + flag], 1` as the title has it, then the index byte:
/// the thread's number (sil) for the build's five, an added one's from
/// `added`, which are consecutive.
fn index_store_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.index_store.old.to_vec();
    stub.extend([0x40, 0x80, 0xFE, BUILT as u8, 0x72, 0x04]); // cmp sil, 5; jb +4
    stub.extend([0x40, 0x80, 0xC6, s.added[0] - BUILT as u8]); // add sil, first - 5
    stub.extend([0x40, 0x88, 0xB0]); // mov [rax + index], sil
    stub.extend((s.index_at as u32).to_le_bytes());
    stub.push(0xC3);
    stub
}

/// `movzx r10d, byte [rax + index]` as the title has it, then the
/// thread's number from an added thread's index byte.
fn tag_stub(s: &Subrender) -> Vec<u8> {
    let mut stub = s.tag_index.old.to_vec();
    stub.extend([0x41, 0x80, 0xFA, s.added[0], 0x72, 0x04]); // cmp r10b, first; jb +4
    stub.extend([0x41, 0x83, 0xEA, s.added[0] - BUILT as u8]); // sub r10d, first - 5
    stub.push(0xC3);
    stub
}

/// Default recording-thread cap when `LARP_SUBRENDER_WORKERS` is unset or
/// `auto` (adapted from larp-more-better v0.6.3's `recommended_subrender_workers`):
/// - `< 16` logical processors (4C/8T, 6C/12T): keep the title's built-in `5`
///   workers (`None`) to avoid oversubscribing 6-core CPUs and avoid the partial
///   6-worker RT BLAS drop quirk observed live.
/// - `>= 16` logical processors (8C/16T, 6P+8E 20T, 12C/16C+): use `most` (`8`)
///   workers with synchronized `async_compute_enabled = off`.
fn default_workers(most: usize, logical_processors: usize) -> Option<usize> {
    if most <= BUILT || logical_processors < 16 {
        return None;
    }
    Some(most)
}

/// Whether the user explicitly requested the title's async compute queue
/// (`async_compute_enabled = on` in `settings.ini`).
///
/// When `async_compute_enabled` is unset or `off`, we match VODKA v0.7.7 and
/// LMB v0.6.3 by expanding recording workers (6..=8 scaled by frame threads),
/// patching `g_rdev_async_compute_enabled_q = 0`, and synchronizing the
/// settings block field (`+0x4f0 = 0` via `settings::force_async_compute_off`)
/// so the title uses 1 context slot per worker (`1 + N <= 9 <= 12`, zero RT
/// BLAS drops). When the user explicitly sets `async_compute_enabled = on`,
/// we keep the built-in 5 workers (`1 + 5*2 = 11 <= 12`) regardless of
/// `LARP_ASYNC_COMPUTE` / `LARP_ONE_QUEUE`.
fn async_compute_active(title: Option<bool>) -> bool {
    title == Some(true)
}

/// Worker-count resolver (`None` keeps the title's built-in 5 workers and its async compute
/// contexts). Beyond 5 workers, `place` turns off the title's internal async-compute switch
/// and synchronizes `settings::force_async_compute_off` so the title uses 1 context slot per
/// worker (`1 + N <= 9 <= 12`, zero RT BLAS drops) even if an older `settings.ini` carried
/// `async_compute_enabled = on`. Explicit `LARP_SUBRENDER_WORKERS=5` (or `<16` logical CPUs,
/// which pass `most = 5`) keeps the built-in 5 workers and leaves title async compute untouched.
fn asked_with(
    most: usize,
    workers: Option<&str>,
    _async_compute_env: Option<&str>,
    _one_queue_env: Option<&str>,
    title_async: Option<bool>,
) -> Option<usize> {
    let chosen = match workers.map(str::trim).filter(|w| !w.eq_ignore_ascii_case("auto")) {
        None => (most > BUILT).then_some(most),
        Some(text) => match text.parse::<usize>() {
            Ok(n) if n <= BUILT => {
                if n < BUILT {
                    tracing::warn!("recording threads: LARP_SUBRENDER_WORKERS={text} is below {BUILT}; clamping to {BUILT}");
                }
                None
            }
            Ok(n) if n > most => {
                tracing::warn!("recording threads: LARP_SUBRENDER_WORKERS={text} exceeds max {most}; clamping to {most}");
                (most > BUILT).then_some(most)
            }
            Ok(n) => Some(n),
            Err(_) => {
                tracing::warn!("recording threads: LARP_SUBRENDER_WORKERS={text} is not a number ({BUILT} to {most}, or auto); using {most}");
                (most > BUILT).then_some(most)
            }
        },
    };
    if let Some(n) = chosen
        && async_compute_active(title_async)
    {
        tracing::info!(
            "recording threads: expanding to {n} workers and overriding settings.ini async_compute_enabled=on -> off (1 + {n} <= 12 context slots; set LARP_SUBRENDER_WORKERS=5 to keep 5 workers with title async compute)"
        );
    }
    chosen
}

/// The recording threads to run, if more than the build's: what
/// `LARP_SUBRENDER_WORKERS` asks for (`5..=8` or `auto`; unset is `auto`):
/// `5` unless the title's own `async_compute_enabled` reads off, else `most`.
fn asked(most: usize) -> Option<usize> {
    let workers = std::env::var("LARP_SUBRENDER_WORKERS").ok();
    let async_env = std::env::var("LARP_ASYNC_COMPUTE").ok();
    let one_q = std::env::var("LARP_ONE_QUEUE").ok();
    let title = larp_hle::settings::title_async_compute();
    let logical = std::thread::available_parallelism().map_or(8, |n| n.get());
    let explicit = workers.as_deref().is_some_and(|w| w.trim().parse::<usize>().is_ok());
    let cap = if explicit {
        most
    } else {
        default_workers(most, logical).unwrap_or(BUILT)
    };
    asked_with(cap, workers.as_deref(), async_env.as_deref(), one_q.as_deref(), title)
}

/// Gives the title in the image at `base` the recording threads
/// [`asked`] says, if it is a build we have the table
/// for. Call before any other hook is placed (a detour's moved
/// instructions would keep an address this aims elsewhere) and before the
/// title runs.
pub fn recording_threads(blake3_hex: &str, base: usize) {
    let Some(s) = larp_game::hooks::hooks(blake3_hex).and_then(|h| h.subrender) else {
        tracing::warn!("hook: none for this build (recording threads); the title keeps its {BUILT}. Tequila runtime workers={BUILT}");
        return;
    };
    // Eight at most: a recording thread's context takes a bit of a byte.
    let Some(threads) = asked((BUILT + s.added.len().min(larp_loader::MAX_ADDED)).min(8)) else {
        install_lpt_scheduler(blake3_hex, s, base, BUILT);
        tracing::info!("Tequila runtime workers={BUILT}");
        return;
    };
    let added = &s.added[..threads - BUILT];
    let Some(tls) = larp_loader::title_tls_index() else {
        tracing::warn!("recording threads: the title's TLS index is not known; the title keeps its {BUILT}. Tequila runtime workers={BUILT}");
        return;
    };
    let highest = *s.added.iter().max().unwrap_or(&0);

    // 1. The arrays.
    let moved: Vec<larp_loader::Moved> = s
        .tables
        .iter()
        .map(|t| larp_loader::Moved { rva: t.rva as u32, len: t.len as u32, room: room(t, highest) as u32, sites: t.sites, extra: t.extra, fields: t.fields })
        .collect();
    // SAFETY: the table is for this exact image (its hash), mapped at
    // `base`; no title code has run and no hook is placed.
    let homes = match unsafe { larp_loader::move_data(base, &moved) } {
        Ok(homes) => homes,
        Err(e) => {
            tracing::warn!("recording threads: the title's arrays not moved: {e}; the title keeps its {BUILT}. Tequila runtime workers={BUILT}");
            return;
        }
    };
    let sites: u32 = s.tables.iter().map(|t| t.sites).sum();
    tracing::debug!("hook: recording threads: {} arrays moved, {sites} instructions aimed at them", s.tables.len());
    let live = LIVE.get_or_init(|| Live { table: s, base, homes, added });
    for (i, t) in s.tables.iter().enumerate() {
        if t.fill == Fill::Ones {
            // SAFETY: elements of an array of ours.
            live.added_elements(i, |element, _| unsafe { std::ptr::write_bytes(element as *mut u8, 0xFF, t.stride) });
        }
    }

    match place(s, base, tls, threads) {
        Ok(replayed) => {
            larp_hle::settings::force_async_compute_off();
            install_lpt_scheduler(blake3_hex, s, base, threads);
            tracing::info!(
                "Tequila runtime workers={threads} recording threads: {threads} (index bytes {added:?} for the added ones), {replayed} setters reach each; async compute off (synced with settings)"
            );
        }
        Err(e) => tracing::warn!("recording threads: {e}; the title keeps its {BUILT}. Tequila runtime workers={BUILT}"),
    }
}

/// Steps 3 to 5, the count last: with any of them missing the title keeps
/// its five threads.
fn place(s: &'static Subrender, base: usize, tls: u32, threads: usize) -> Result<usize, String> {
    // SAFETY (every call below): the table is for this exact image (its
    // hash), mapped at `base`; each patch compares the bytes it replaces,
    // each detour decodes the function it is placed in, and no title code
    // runs yet.
    let patch = |what: &str, rva: usize, old: &[u8], new: &[u8]| unsafe {
        larp_loader::patch(base + rva, old, new).map_err(|e| format!("{what} at title+{rva:#x} not patched: {e}"))
    };
    let ends = |starts: &[usize]| -> Result<Vec<(usize, usize)>, String> {
        let rvas: Vec<u32> = starts.iter().map(|&f| f as u32).collect();
        unsafe { larp_loader::function_ends(base, &rvas) }
            .iter()
            .zip(starts)
            .map(|(end, &start)| end.map(|end| (base + start, base + end as usize)).ok_or(format!("title+{start:#x} is no function of the image")))
            .collect()
    };
    let detour = |what: &str, rva: usize, hook: usize, original: &AtomicUsize| -> Result<(), String> {
        let (start, end) = ends(&[rva])?[0];
        unsafe { larp_loader::detour_found(start, end, hook, original) }.map_err(|e| format!("{what} at title+{rva:#x} not placed: {e}"))
    };
    let with_last = |site: &larp_game::subrender::Site, last: &[u8]| -> Vec<u8> {
        let mut new = site.old.to_vec();
        let at = new.len() - last.len();
        new[at..].copy_from_slice(last);
        new
    };

    // 3. The setters.
    larp_loader::replay_bytes(tls, s.flag_at, s.index_at);
    let dirty = LIVE.get().map_or(0, |live| live.homes[s.dirty_words]);
    larp_loader::replay_dirty(std::array::from_fn(|row| dirty + s.tables[s.dirty_words].rows[row]));
    let starts: Vec<usize> = s.replay.iter().map(|&(start, _)| start).collect();
    let functions: Vec<(usize, usize, u32)> = ends(&starts)?.iter().zip(s.replay).map(|(&(start, end), &(_, dirty))| (start, end, dirty)).collect();
    let failed = unsafe { larp_loader::replay_install(&functions) };
    if let Some((at, e)) = failed.first() {
        return Err(format!("{} of {} setters not detoured, the first at {at:#x}: {e}", failed.len(), s.replay.len()));
    }

    // 5. Arrays inside objects, and elements the title constructs.
    let p = &s.particles;
    let (arrays, size) = particle_arrays(s);
    patch("the particle manager's size", p.alloc.rva, p.alloc.old, &with_last(&p.alloc, &(size as u32).to_le_bytes()))?;
    patch("the particle manager's size", p.free.rva, p.free.old, &with_last(&p.free, &(size as u32).to_le_bytes()))?;
    detour("the particle manager's constructor", p.constructor, particles as *const () as usize, &PARTICLES)?;
    for &(rva, array) in p.uses {
        patch("a particle array's offset", rva, &(p.arrays[array].0 as u32).to_le_bytes(), &(arrays[array].0 as u32).to_le_bytes())?;
    }
    let q = &s.async_queue;
    let size = (async_queue_size(s) as u32).to_le_bytes();
    patch("the async queue's size", q.alloc.rva, q.alloc.old, &with_last(&q.alloc, &size))?;
    patch("the async queue's size", q.free.rva, q.free.old, &with_last(&q.free, &size))?;
    unsafe { larp_loader::call_site(base + q.construct.rva, &q.construct.bytes, async_queue as *const () as usize) }
        .map_err(|e| format!("the async queue's constructor call not replaced: {e}"))?;
    for (k, b) in s.built.iter().enumerate() {
        unsafe { larp_loader::call_after(base + b.call.rva, &b.call.bytes, built, k) }
            .map_err(|e| format!("the call at title+{:#x} not replaced: {e}", b.call.rva))?;
    }
    for (site, size) in s.grown {
        patch("an object's size", site.rva, site.old, &with_last(site, &size.to_le_bytes()))?;
    }
    detour("the slot viewports' maker", s.slot_viewports.create, viewports_create as *const () as usize, &VIEWPORTS_CREATE)?;
    detour("the slot viewports' refresh", s.slot_viewports.refresh, viewports_refresh as *const () as usize, &VIEWPORTS_REFRESH)?;
    detour("the reset of an array", s.reset.0, reset as *const () as usize, &RESET)?;

    // 4. Counted or encoded by thread.
    unsafe { larp_loader::call_stub(base + s.tag_index.rva, s.tag_index.old, &tag_stub(s)) }
        .map_err(|e| format!("the waiter's tag at title+{:#x} not patched: {e}", s.tag_index.rva))?;
    unsafe { larp_loader::call_stub(base + s.index_store.rva, s.index_store.old, &index_store_stub(s)) }
        .map_err(|e| format!("the index byte's store at title+{:#x} not patched: {e}", s.index_store.rva))?;
    // Every rank the table of ours has an entry for; the title fills as
    // many as it has threads and the rest stay 0, which is what a rank
    // without an entry gets.
    for bound in &s.rank_bounds {
        patch("a rank bound", bound.rva, bound.old, &with_last(bound, &[(BUILT + s.added.len() - 1) as u8]))?;
    }
    let routines: [unsafe extern "C" fn(); 6] = [
        larp_track_load_first,
        larp_track_store_first,
        larp_track_clear_second,
        larp_track_load_second,
        larp_track_store_second,
        larp_track_clear_first,
    ];
    for (site, routine) in s.track_slots.iter().zip(routines) {
        // `jmp [rip]` and the routine's address: the title's call of the
        // stub goes on into the routine, which returns to the title.
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a state record's slot at title+{:#x} not patched: {e}", site.rva))?;
    }
    let views: [unsafe extern "C" fn(); 2] = [larp_shadow_view_r12, larp_shadow_view_r15];
    for (site, routine) in s.shadow_views.iter().zip(views) {
        let mut stub = vec![0xFF, 0x25, 0, 0, 0, 0];
        stub.extend((routine as usize as u64).to_le_bytes());
        unsafe { larp_loader::call_stub(base + site.rva, site.old, &stub) }
            .map_err(|e| format!("a shadow map's view at title+{:#x} not patched: {e}", site.rva))?;
    }
    unsafe { larp_loader::call_after(base + s.track_made.rva, &s.track_made.bytes, track_made, 0) }
        .map_err(|e| format!("the state record's clearing at title+{:#x} not replaced: {e}", s.track_made.rva))?;
    patch("the contexts' slot mask", s.context_slots.rva, s.context_slots.old, &with_last(&s.context_slots, &[((1u32 << threads) - 1) as u8]))?;
    detour("frame_run_render_phases", s.run_phases, run_phases as *const () as usize, &RUN_PHASES)?;
    patch("async compute's switch", s.async_compute.rva, s.async_compute.old, &with_last(&s.async_compute, &[0]))?;
    patch("the count", s.count.rva, s.count.old, &with_last(&s.count, &(threads as u32).to_le_bytes()))?;
    Ok(s.replay.len())
}

/// `LARP_SUBRENDER_UNLOCK_WAKE` placement, from larp-more-better v0.6.3: the
/// recording threads' queue lock under a producer that wakes them while it
/// still holds it (every wake a convoy) and after it lets go (none).
#[cfg(test)]
mod unlock_wake_tests;
