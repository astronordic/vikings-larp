//! Windows over title memory no object covers.

use super::*;

/// A mirrored copy of the title buffer `[start, start + len)`: a buffer in
/// the PC's memory of its size on 64 KiB (views ending in the buffer's last
/// 256 bytes fit; shaders write some buffers, so not upload memory), and,
/// for a big one with `cards`, a buffer in the card's memory that shaders
/// see, the one in the PC's memory then the CPU's side ([`card_for`]).
pub(super) fn mirrored(start: u64, len: u64, card_only: bool) -> Option<Shadow> {
    let size = len.next_multiple_of(1 << 16);
    let host = host()?;
    let mut spilled = false;
    let mut slab = None;
    let mut copy_slab = None;
    let make_host = || {
        if size < CARD_LEAST && let Some(piece) = crate::copyslab::take(size) {
            let result = (piece.resource().clone(), piece.data());
            copy_slab = Some(piece);
            return Some(result);
        }
        let placed = crate::ownedslab::shadow_buffer(size, true).and_then(|(buffer, place)| {
            let mut data = std::ptr::null_mut();
            // SAFETY: a fresh resource placed in the CPU-visible WRITE_BACK
            // pool. A failed mapping drops the resource and its slab charge.
            unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
            if data.is_null() {
                return None;
            }
            slab = Some(place);
            Some((buffer, data.cast::<u8>()))
        });
        placed.or_else(|| host.shared_buffer(crate::hostmem::Pool::Copies, size))
    };
    let ((buffer, data), on_card) = mirror_buffers(
        card_only,
        crate::host::shadow_ram_ok(),
        make_host,
        || card_for(size, &mut spilled),
        || {
            CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        },
    )?;
    crate::host::name(&buffer, || format!("title buffer {start:#x}+{len:#x}"));
    let (buffer, card) = match on_card {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title buffer {start:#x}+{len:#x} on the card"));
            tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a buffer's is in the card's memory");
            let card = Card {
                staging: buffer,
                before: Mutex::default(),
                dirty: Mutex::default(),
                has_dirty: AtomicBool::new(false),
                sent: Mutex::default(),
                has_sent: AtomicBool::new(false),
                size,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::debug!(start = format_args!("{start:#x}"), len, "host copy: a large buffer's made");
    } else {
        tracing::trace!(start = format_args!("{start:#x}"), len, "host copy: a buffer's made");
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    // A small one in the PC's memory alone: counted alive until its drop.
    if card.is_none() && size < CARD_LEAST {
        SMALL[0].fetch_add(1, Ordering::Relaxed);
    }
    shadow.slab = slab;
    shadow.copy_slab = copy_slab;
    shadow.card = card;
    if spilled {
        shadow.place.spilled();
    }
    Some(shadow)
}

#[track_caller]
pub(super) fn missed_after_radix(address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    #[cfg(feature = "diagnostics")]
    if address >= NULL_PAGE && crate::bufobj::counts_miss(address as usize) {
        let map = buffers();
        return missed(map, address, end, len);
    }
    missed_unlocked(address, end, len)
}

#[track_caller]
pub(super) fn missed_unlocked(address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    // An ask in the first 64 KiB, which nothing maps (one run: a window
    // at 0 refreshed 2.2 times a frame, 15 ms, reaching a thread's
    // stack at 0x10000; a refresh of 0x0+0x20).
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    loose(address, end, len <= 1)
}

/// An ask that no registered title buffer holds (`map`, the table as the
/// lookup read it, is let go first): no copy in the first 64 KiB, else the
/// window outside buffers ([`loose`]).
#[track_caller]
pub(super) fn missed<M: std::ops::Deref<Target = Buffers>>(map: M, address: u64, end: u64, len: u64) -> Option<Arc<Shadow>> {
    // The miss count (`crate::bufobj`): an ask in the two heaps that
    // finds no registered object, and whether it begins inside a
    // registered buffer and ends beyond it.
    #[cfg(feature = "diagnostics")]
    let crossing = crate::bufobj::counts_miss(address as usize).then(|| {
        map.range(..=(address, usize::MAX)).rev().take(64).any(|(k, e)| k.0 <= address && e.end > address)
    });
    drop(map);
    if address < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, len, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(crossing) = crossing {
        use crate::bufobj::Miss;
        let what = if crossing { Miss::Crossing } else { Miss::Unknown };
        crate::bufobj::missed(address as usize, (end - address) as usize, std::panic::Location::caller(), what);
    }
    loose(address, end, len <= 1)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied):
/// 803 windows held 3.3 GB in one run's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB; of one run's 3,236 MB of windows,
/// 1,988 MB were ever copied, and 513 of its 782 windows (2,052 MB) were
/// asked for without a length, a root view that reads from its address to
/// the window's end. Cut on a 256 KiB grid, windows of draws that
/// bound different ranges of the same memory each copied their range: 350
/// MB copied per frame against 120 MB, 7,087 write-watch askings against
/// 2,600, and 5,263 windows (4.5 GB) let go in two minutes against 393 in
/// a whole run.
pub(super) const WINDOW: u64 = 4 << 20;

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
pub(super) fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// The mirror window `[start, start + len)` clipped to the taken-free
/// `[gap_lo, gap_hi)` around an ask of `[address, ask_end)`: `None` when no
/// faithful window covers the ask (issue #266: the title no longer keeps
/// the GPU's bytes in taken buffers, so mirroring them shows stale bytes).
pub(super) fn clip_window_to_gap(
    start: u64,
    len: u64,
    address: u64,
    ask_end: u64,
    gap_lo: u64,
    gap_hi: u64,
) -> Option<(u64, u64)> {
    let clipped_start = start.max(gap_lo);
    let clipped_end = (start + len).min(gap_hi);
    (clipped_end > clipped_start && address >= clipped_start && ask_end <= clipped_end)
        .then(|| (clipped_start, clipped_end - clipped_start))
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Copies of title memory outside buffers, by (start, length).
pub(super) static LOOSE: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());
// WINDOW is a grid size, not a maximum. Publication raises this high-water
// mark under LOOSE.write before readers can observe the new window.
pub(super) static LONGEST_WINDOW: AtomicU64 = AtomicU64::new(WINDOW);

pub(super) fn overlapping_windows<'a, T>(
    windows: &'a BTreeMap<(u64, u64), T>,
    start: u64,
    end: u64,
    longest: &AtomicU64,
) -> impl Iterator<Item = (&'a (u64, u64), &'a T)> {
    let from = start.saturating_sub(longest.load(Ordering::Relaxed));
    windows.range((from, 0)..(end, 0)).filter(move |(k, _)| k.0 + k.1 > start)
}

/// Serialize misses on the same grid window without queueing every
/// recording thread behind an unrelated 4 MiB allocation. Clipping can
/// move the start only within its original grid cell (it must cover the
/// ask). Use that cell throughout retries, even when ownership changes.
/// Each maker takes one stripe, then LOOSE for revalidation only.
pub(super) fn window_maker(start: u64) -> &'static Mutex<()> {
    static MAKERS: [Mutex<()>; 16] = [const { Mutex::new(()) }; 16];
    &MAKERS[(start / WINDOW) as usize % MAKERS.len()]
}

/// Shared hits adapted from Jardiim's ka1qux/clancy-larp b51bd24.
/// Keep the usage update and the handout under the same guard as the lookup
/// for `let_go_idle`. Allocate outside `windows.write()`, then recheck `key()`
/// under `windows.write()` before publication so racing taken-buffer
/// registrations (#266) never publish an unclipped window. Return whether
/// this call made the copy.
pub(super) fn loose_window<T>(
    windows: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    making: &Mutex<()>,
    key: impl Fn() -> Option<(u64, u64)>,
    note: impl Fn(&T),
    mut make: impl FnMut(u64, u64) -> Option<Arc<T>>,
    valid: impl Fn(&T, u64, u64) -> bool,
    changed: impl FnOnce(u64, u64),
) -> Option<(Arc<T>, bool)> {
    {
        let map = windows.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&key()?) {
            note(shadow);
            return Some((shadow.clone(), false));
        }
    }
    // Serialize misses so racing threads on the same new 4 MiB window do not
    // duplicate D3D12 allocations, while keeping `windows` unlocked during
    // `make(...)`.
    let _making = making.lock().unwrap_or_else(|e| e.into_inner());
    let mut want = {
        let map = windows.read().unwrap_or_else(|e| e.into_inner());
        let k = key()?;
        if let Some(shadow) = map.get(&k) {
            note(shadow);
            return Some((shadow.clone(), false));
        }
        k
    };
    loop {
        let shadow = make(want.0, want.1)?;
        // A taken buffer may have clipped or invalidated the window while
        // `make` ran unlocked (#266). Recompute `key()` under the write guard
        // before publishing; drop any discarded copy outside the write guard.
        let mut map = windows.write().unwrap_or_else(|e| e.into_inner());
        let Some(now) = key() else {
            drop(map);
            drop(shadow);
            return None;
        };
        if let Some(existing) = map.get(&now) {
            note(existing);
            let hit = existing.clone();
            drop(map);
            drop(shadow);
            return Some((hit, false));
        }
        // A take can cover the whole window during make and disappear
        // before we reacquire the lock. The bounds alone cannot detect it.
        if now == want && valid(&shadow, now.0, now.1) {
            note(&shadow);
            map.insert(now, shadow.clone());
            changed(now.0, now.0 + now.1);
            drop(map);
            return Some((shadow, true));
        }
        drop(map);
        drop(shadow);
        want = now;
    }
}

thread_local! {
    /// The last taken-free gap this thread looked up ([`taken_gap_memo`]),
    /// with the ownership epoch sampled before that lookup.
    pub(super) static TAKEN_GAP: std::cell::Cell<Option<(u64, usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// `crate::regions::taken_gap`, remembered per thread under
/// `crate::regions::taken_epoch` (VODKA v0.7.7 75441f2, GPL-3.0-or-later):
/// a gap is bounded by the taken buffers around it alone, so while no
/// ownership changed every ask inside it has the same gap. The epoch is
/// sampled before the lookup, so a gap is never tagged with a newer one.
pub(crate) fn taken_gap_memo(address: usize, len: usize) -> Option<(usize, usize)> {
    taken_gap_memo_with(address, len, crate::regions::taken_epoch(), crate::regions::taken_gap)
}

pub(super) fn taken_gap_memo_with(
    address: usize,
    len: usize,
    epoch: u64,
    look: impl FnOnce(usize, usize) -> Option<(usize, usize)>,
) -> Option<(usize, usize)> {
    let end = address.saturating_add(len.max(1));
    if let Some((at, lo, hi)) = TAKEN_GAP.get()
        && at == epoch
        && lo <= address
        && end <= hi
    {
        return Some((lo, hi));
    }
    let gap = look(address, len);
    TAKEN_GAP.set(gap.map(|(lo, hi)| (epoch, lo, hi)));
    gap
}

#[cfg(test)]
#[test]
pub(super) fn taken_gap_memo_reuses_only_inside_the_gap_under_the_same_epoch() {
    TAKEN_GAP.set(None);
    let looks = std::cell::Cell::new(0);
    let look = |gap: Option<(usize, usize)>| {
        let looks = &looks;
        move |_, _| {
            looks.set(looks.get() + 1);
            gap
        }
    };
    assert_eq!(taken_gap_memo_with(0x1100, 0x10, 4, look(Some((0x1000, 0x2000)))), Some((0x1000, 0x2000)));
    // Inside the gap, same epoch: no lookup.
    assert_eq!(taken_gap_memo_with(0x1000, 0x1000, 4, look(None)), Some((0x1000, 0x2000)));
    assert_eq!(taken_gap_memo_with(0x1fff, 0, 4, look(None)), Some((0x1000, 0x2000)));
    assert_eq!(looks.get(), 1);
    // Past the gap's end, or another epoch: looked up again.
    assert_eq!(taken_gap_memo_with(0x1ff0, 0x20, 4, look(None)), None);
    assert_eq!(looks.get(), 2);
    // A miss is never remembered.
    assert_eq!(taken_gap_memo_with(0x1100, 0x10, 4, look(Some((0x1000, 0x3000)))), Some((0x1000, 0x3000)));
    assert_eq!(looks.get(), 3);
    assert_eq!(taken_gap_memo_with(0x1100, 0x10, 6, look(Some((0x1080, 0x1200)))), Some((0x1080, 0x1200)));
    assert_eq!(looks.get(), 4);
    assert_eq!(taken_gap_memo_with(0x1100, 0x10, 6, look(None)), Some((0x1080, 0x1200)));
    assert_eq!(looks.get(), 4);
    TAKEN_GAP.set(None);
}

#[track_caller]
pub(super) fn loose(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    let (start, len) = window_of(address, end, WINDOW);
    // A window that would begin in the first 64 KiB, for an ask above it
    // ([`NULL_PAGE`]): none either. One run refused every ask below
    // 0x10000 and still had the window at 0 (1.3 refreshes a frame, 5.6 MB,
    // 4.6 ms): an ask at 0x10000 or a little above, outside every buffer,
    // makes the 4 MiB window from 0 all the same. Such asks come from the
    // directory of title memory by address (`crate::memory`), which makes
    // a copy for a 64 KiB page a shader reached by a raw address (the
    // structure builder's stages reached page 0x10000) and asks for the page's start
    // without a length.
    if start < NULL_PAGE {
        #[cfg(feature = "diagnostics")]
        say_null_ask(address, end - address, std::panic::Location::caller());
        NULL_ASKS.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // Memory the GPU owns: never mirror its bytes (issue #266). Clip the
    // window to the taken-free gap around the ask; an ask touching a taken
    // buffer gets no copy (callers leave the view null or the range unbound).
    let key = || {
        if !crate::regions::touches_taken(start as usize, len as usize) {
            return Some((start, len));
        }
        let gap = taken_gap_memo(address as usize, (end - address) as usize);
        let gap = gap.and_then(|(lo, hi)| {
            clip_window_to_gap(start, len, address, end, lo as u64, hi as u64)
        });
        if gap.is_none() {
            crate::regions::refused(
                crate::regions::Refused::WindowPart,
                address as usize,
                (end - address) as usize,
            );
        }
        gap
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    let caller = std::panic::Location::caller();
    let (shadow, made) = loose_window(
        &LOOSE,
        window_maker(start),
        key,
        note,
        |start, len| make_window(start, len, address, end, caller),
        |shadow, start, len| shadow.owned == crate::regions::owned(start as usize, len as usize),
        |start, end| {
            if end - start > WINDOW {
                LONGEST_WINDOW.fetch_max(end - start, Ordering::Relaxed);
            }
            crate::descriptor::stage::changed(start, end);
        },
    )?;
    if made && !shadow.owned {
        crate::cardmem::placeline::note(&shadow);
    }
    Some(shadow)
}

pub(super) fn make_window(
    start: u64,
    len: u64,
    address: u64,
    end: u64,
    caller: &'static std::panic::Location<'static>,
) -> Option<Arc<Shadow>> {
    // Memory the GPU owns: a window of its own in the card's memory, kept
    // for the run. Outside buffers there it shows bytes no buffer's copy
    // shares (said once: no such ask is expected, the title's pool holds
    // buffer and texture objects only).
    if crate::regions::owned(start as usize, len as usize) {
        crate::regions::refused(crate::regions::Refused::Window, address as usize, (end - address) as usize);
        return Shadow::owned_copy(start, len, true).map(Arc::new);
    }
    // Partly over a taken buffer (`crate::wcheap`): mirrored as any window,
    // its bytes there title memory's (counted, and said).
    if crate::regions::touches_taken(start as usize, len as usize) {
        crate::regions::window_over_taken(
            address as usize,
            (end - address) as usize,
            start as usize,
            len as usize,
            caller,
        );
    }
    let shadow = Arc::new(window_mirror(start, len, false)?);
    #[cfg(feature = "diagnostics")]
    if crate::bufobj::counts_miss(address as usize) {
        padded::window_made();
    }
    Some(shadow)
}

/// `LARP_OFF_GRID_VIEWS` (on by default; `0` leaves these views null, as
/// before): a typed buffer view that begins off an element of its memory's
/// host copy is read from a window of its own ([`on_grid`]). Read once.
pub(super) fn off_grid_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool(
        &ON,
        "LARP_OFF_GRID_VIEWS",
        "typed buffer views off the element grid of their memory's host copy read from a window of their own",
    )
}

/// The cells the windows of [`on_grid`] are cut on: whole elements of 8 and
/// 16 bytes, and of 12. Smaller than [`WINDOW`], as such a window serves a
/// few views of a few KiB, and big enough that views of one page share one.
pub(super) const GRID_CELL: u64 = 1 << 20;
pub(super) const GRID_CELL_12: u64 = 3 << 19;

/// The longest view that gets a window of its own ([`on_grid`]).
pub(super) const GRID_MOST: u64 = 16 << 20;

/// The window (start, bytes) [`on_grid`] reads `[address, address + len)`
/// from: whole cells whose first byte lies a whole number of `element`s
/// before `address`; where these are not `free` (they meet memory the GPU
/// owns), the view's own bytes; `None` if not even those are.
pub(super) fn grid_window(address: u64, len: u64, element: u64, free: impl Fn(u64, u64) -> bool) -> Option<(u64, u64)> {
    let cell = if element == 12 { GRID_CELL_12 } else { GRID_CELL };
    let off = address % element;
    let start = (address - off) / cell * cell + off;
    let cells = (address.checked_add(len)? - start).checked_next_multiple_of(cell)?;
    [(start, cells), (address, len)].into_iter().find(|&(at, bytes)| free(at, bytes))
}

/// The window of title memory a typed shader view of `[address, address +
/// len)` with elements of `element` bytes is read from, where `main`, the
/// copy its memory is found by, has no buffer it lies on a whole element of
/// (no alias of [`Shadow::on_element`]); `None` where `main` serves it (every
/// view but a handful: one remainder is all it costs them), or none can.
///
/// The console's typed views begin at any address on 4 bytes; a host one
/// begins a whole number of elements into its buffer. An alias moves the
/// grid by 64 KiB, a multiple of 8 and of 16: it helps 12-byte elements
/// alone, and only copies with a heap of their own have any. A view of
/// 8-byte elements (R32G32, R16G16B16A16) at an address that is 4 modulo 8
/// read nothing for as long as the title kept its data there.
///
/// The window is one as [`loose`] makes them, only cut so that the view
/// lies on its grid: refreshed from title memory for the lists that read
/// it, told of shaders' writes when they are back there, let go when
/// nothing shows it. So title memory must hold the view's bytes: a copy
/// whose bytes the card alone has gets none.
#[inline]
pub(crate) fn on_grid(main: &Shadow, address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    if !matches!(element, 8 | 12 | 16) || main.offset(address).is_multiple_of(element) {
        return None;
    }
    grid_copy(main, address, len, element)
}

#[cold]
pub(super) fn grid_copy(main: &Shadow, address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    let aliased = || {
        main.lines
            .as_ref()
            .is_some_and(|l| element_grid_line(l.lead, l.bytes, address - main.start, element).is_some())
    };
    // The fed heap: the title's CPU writes it, but for the parts the card
    // alone does. Else a copy of the GPU's own memory, unless a buffer
    // object's, whose bytes come from title memory (`crate::bufobj`).
    let in_title_memory = if main.fed {
        !crate::heapfeed::touches_cards_own(address, len)
    } else {
        !main.owned || main.uploaded.is_some()
    };
    if !address.is_multiple_of(4)
        || len == 0
        || len > GRID_MOST
        || !in_title_memory
        || !off_grid_views()
        || aliased()
    {
        return None;
    }
    let free = |at: u64, bytes: u64| at >= NULL_PAGE && !crate::regions::touches_owned(at as usize, bytes as usize);
    let key = || grid_window(address, len, element, free);
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        crate::host::note_used(&shadow.used);
        shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        shadow.asked[1].fetch_max(address + len, Ordering::Relaxed);
    };
    let (window, made) = loose_window(
        &LOOSE,
        window_maker(key()?.0),
        key,
        note,
        |start, bytes| window_mirror(start, bytes, false).map(Arc::new),
        |_, start, bytes| free(start, bytes),
        // No lookup answers with it but this one: nothing to look up again.
        |start, end| {
            if end - start > WINDOW {
                LONGEST_WINDOW.fetch_max(end - start, Ordering::Relaxed);
            }
        },
    )?;
    if made {
        static MADE: AtomicU64 = AtomicU64::new(0);
        let n = MADE.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            let (start, bytes) = window.span();
            tracing::info!(
                n,
                address = format_args!("{address:#x}"),
                len,
                element,
                window = format_args!("{start:#x}+{bytes:#x}"),
                fed = main.fed,
                object = main.uploaded.is_some(),
                "host copy: a window made for a typed buffer view that begins off an element of its memory's copy \
                 (said at 1, 2, 4, 8 ...)"
            );
        }
    }
    Some(window)
}

#[cfg(test)]
pub(super) mod off_grid_tests {
    use super::*;

    #[test]
    fn a_window_begins_on_the_views_element_grid() {
        for element in [8u64, 12, 16] {
            let cell = if element == 12 { GRID_CELL_12 } else { GRID_CELL };
            assert_eq!((cell % element, cell % (1 << 16)), (0, 0));
            for base in [0x1_0000_0000u64, 0x7_1234_0000, 0x7_1234_0000 + cell - 48] {
                for address in (base..base + 96).step_by(4) {
                    let (start, bytes) = grid_window(address, 400, element, |_, _| true).unwrap();
                    assert!((address - start).is_multiple_of(element), "{address:#x} of {element} in {start:#x}");
                    assert!(start <= address && address + 400 <= start + bytes);
                    assert!(start.is_multiple_of(4) && bytes.is_multiple_of(cell) && address - start < cell);
                }
            }
        }
    }

    #[test]
    fn views_of_one_cell_and_grid_share_a_window() {
        let all = |_: u64, _: u64| true;
        let first = grid_window(0x5_0000_1104, 64, 8, all);
        assert_eq!(first, Some((0x5_0000_0004, GRID_CELL)));
        assert_eq!(grid_window(0x5_0008_0ffc, 4096, 8, all), first);
        // Across a cell's end: two cells.
        assert_eq!(grid_window(0x5_000f_fffc, 64, 8, all), Some((0x5_0000_0004, 2 * GRID_CELL)));
    }

    #[test]
    fn a_window_stays_out_of_the_gpus_memory() {
        // A buffer of the GPU's in the same cell: the view's own bytes, which
        // begin on its grid by themselves. Over them: no window.
        let taken = |from: u64, to: u64| move |at: u64, bytes: u64| at >= to || at + bytes <= from;
        let (address, len) = (0x5_0000_1104u64, 64u64);
        assert_eq!(grid_window(address, len, 8, taken(0x5_0002_0000, 0x5_0003_0000)), Some((address, len)));
        assert_eq!(grid_window(address, len, 8, taken(0x5_0000_1140, 0x5_0003_0000)), None);
        // At the address space's end: none.
        assert_eq!(grid_window(u64::MAX - 7, 64, 8, |_, _| true), None);
    }
}

/// Lead 64 KiB lines in a window heap, ahead of the window's buffer, for the
/// alias buffers [`Shadow::on_element`] places: 65,536 % 12 == 4, so the
/// buffer and the two lines before it put a stride-12 (`R32G32B32`) view on
/// an element whatever its residue and offset (issue #266, PR #302).
pub(super) const GRID12_SLACK: u64 = 2 * (1 << 16);

/// A window's buffer placed at the start of a host heap of its own, mapped
/// for the CPU: the window's bytes on 64 KiB plus [`GRID12_SLACK`] spare, so
/// that [`Shadow::on_element`] can place the 64 KiB-shifted alias buffers a
/// typed view off the copy's element grid needs (stride-12 `R32G32B32` views
/// read through them instead of going null). Shaped as
/// [`Host::shared_buffer`]'s (write-back, CPU-mapped, unordered access) but
/// placed; falls back to a committed buffer with no alias lines when the
/// heap, the buffer or its mapping cannot be made.
pub(super) fn heap_window_buffer(start: u64, len: u64) -> Option<(ID3D12Resource, *mut u8, Option<Lines>)> {
    let host = host()?;
    let size = len.next_multiple_of(1 << 16).max(1);
    // SAFETY: plain heap creation on a live device.
    let mut heap: Option<ID3D12Heap> = None;
    let made_heap = crate::heaps::timed("a window's copy", size + GRID12_SLACK, || unsafe {
        host.device.CreateHeap(
            &D3D12_HEAP_DESC {
                SizeInBytes: size + GRID12_SLACK,
                Properties: D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            },
            &mut heap,
        )
    });
    let Some(heap) = made_heap.ok().and(heap) else {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: no heap for a loose window, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    };
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut::<std::ffi::c_void>();
    // SAFETY: plain creation in a live heap (at `GRID12_SLACK`, the lead
    // lines below it for low stride-12 views, PR #302), then mapping of a
    // live buffer.
    let placed = unsafe {
        host.device
            .CreatePlacedResource(&heap, GRID12_SLACK, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
            .and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, None, Some(&mut data))
            })
    };
    let (Ok(()), Some(buffer)) = (placed, buffer) else {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: no placed buffer for a loose window, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    };
    if data.is_null() {
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "host copy: a loose window buffer that maps to nothing, a committed buffer as before"
        );
        let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Copies, len)?;
        return Some((buffer, data, None));
    }
    crate::made::at("shared buffer", size);
    crate::host::MADE[2].fetch_add(1, Ordering::Relaxed);
    crate::host::MADE[3].fetch_add(size, Ordering::Relaxed);
    let lines = Lines {
        heap,
        lead: GRID12_SLACK,
        // The lead lines and the copy's own bytes: no alias reaches past
        // the copy's end (as the fed heap's: no undefined bytes).
        bytes: GRID12_SLACK + size,
        made: Mutex::new(Vec::new()),
        // Not the fed heap: never written in place by `LARP_HEAP_DIRECT`.
        mapped: 0,
    };
    Some((buffer, data.cast::<u8>(), Some(lines)))
}

pub(super) fn window_mirror(start: u64, len: u64, card_only: bool) -> Option<Shadow> {
    let _zone = larp_tracy::zone!("window copy: made");
    // Mapped in the card's memory, with room (`WINDOW_MAPPED_MOST`).
    let mut spilled = false;
    let mapped = window_mapped_for(len, &mut spilled);
    let is_mapped = mapped.is_some();
    let (buffer, data, grid) = match mapped {
        Some((buffer, data)) => (buffer, data, None),
        None if card_only => return None,
        // A heap of its own for the 64 KiB-shifted alias buffers of
        // stride-12 views (or a committed buffer as before).
        None => {
            let (buffer, data, grid) = heap_window_buffer(start, len)?;
            (buffer, data, grid)
        }
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::trace!(
        start = format_args!("{start:#x}"),
        len,
        "host copy: of loose memory, made"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.mapped = is_mapped;
    shadow.lines = grid;
    if spilled {
        shadow.place.spilled();
    }
    Some(shadow)
}

/// Build the replacement before swapping the table entry. New bindings
/// refresh it normally; recorded lists retain the copy they bound.
pub(crate) fn place_move(copy: &Arc<Shadow>, bytes: u64, frame: u64) -> bool {
    let (start, len) = copy.span();
    let replacement = if copy.window {
        if MAPPED[0].load(Ordering::Relaxed) + bytes > WINDOW_MAPPED_MOST {
            return false;
        }
        window_mirror(start, len, true)
    } else {
        if CARD_BYTES[0].load(Ordering::Relaxed) + bytes > CARD_MOST {
            return false;
        }
        mirrored(start, len, true)
    };
    let Some(replacement) = replacement else { return false };
    let replacement = Arc::new(replacement);
    let old = if copy.window {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = map.get_mut(&(start, len)).filter(|s| Arc::ptr_eq(s, copy)) else {
            return false;
        };
        if !copy.place.recent(frame) {
            return false;
        }
        let old = std::mem::replace(entry, replacement);
        crate::descriptor::stage::changed(start, start + len);
        old
    } else {
        let mut map = buffers_mut();
        let Some((key, entry)) = map.range_mut((start, 0)..=(start, usize::MAX))
            .find(|(_, entry)| entry.shadow.as_ref().is_some_and(|shadow| Arc::ptr_eq(shadow, copy)))
        else {
            return false;
        };
        let key = *key;
        if !copy.place.recent(frame) {
            return false;
        }
        let old = entry.shadow.replace(replacement.clone()).expect("matched the old shadow");
        crate::descriptor::stage::changed(start, entry.end);
        map.radix_shadow(key);
        drop(map);
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&replacement));
        old
    };
    old.place.promoted();
    crate::host::retire(old);
    true
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}
