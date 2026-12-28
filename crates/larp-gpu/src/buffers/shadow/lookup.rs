//! Finding the copy of an address, and what stands in where there is none.

use super::*;

pub(super) fn unregister_from(
    lock: impl FnOnce() -> BuffersMut,
    resource: usize,
    start: u64,
    on_change: impl FnOnce(u64, u64),
    retire: impl FnOnce(Arc<Shadow>),
) {
    let gone = {
        let mut map = lock();
        // Another buffer or a window answers for its range from now on (told
        // under the lock).
        let gone = map.remove(&(start, resource));
        map.radix_reindex((start, resource));
        gone.and_then(|entry| {
            on_change(start, entry.end);
            entry.shadow
        })
    };
    if let Some(shadow) = gone {
        retire(shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive, and
/// any copy still stored in the table is retired outside `BUFFERS.write()` (larp #5470).
pub(crate) fn unregister(resource: usize, start: u64) {
    unregister_from(
        buffers_mut,
        resource,
        start,
        crate::descriptor::stage::changed,
        crate::host::retire,
    );
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// Read-only copy lookup for raw reflection taps on taken title memory
/// (`crate::rrraw`): like [`find`], never fails on an upload that is not ready.
/// Adapted from larp-more-better v0.8.1 (Beer, GPL-3.0-or-later).
#[track_caller]
pub(crate) fn find_ahead(address: u64, len: u64) -> Option<Arc<Shadow>> {
    try_find(address, len).ok().flatten()
}

/// Observe an existing bound copy without creating or promoting title memory
/// (`crate::rrraw`). Adapted from larp-more-better v0.8.1 (Beer, GPL-3.0-or-later).
pub(crate) fn peek_existing(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    if crate::pieces::holds(address, len) {
        return crate::pieces::answer(address);
    }
    if let Some(copy) = kept(address, end, |k| Arc::clone(&*k.copy)) {
        return Some(copy);
    }
    let map = buffers();
    let (_, entry, _) = holding_entry(&map, address, end)?;
    if entry.object.is_some() {
        return None;
    }
    entry.shadow.clone()
}

/// A registered buffer couldn't get its card allocation or initial upload.
/// A later lookup can retry. Callers that would cache a null
/// view or defer a read past the source's lifetime must distinguish this
/// from a range with no host copy.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UploadUnavailable;

#[track_caller]
pub(crate) fn try_find(address: u64, len: u64) -> Result<Option<Arc<Shadow>>, UploadUnavailable> {
    Ok(try_found(address, len)?.map(Found::shared))
}

/// Like [`try_found`], also returning the valid address span `(from, until, end)`
/// over which the same registered non-object buffer answers any query
/// `[a, a + l)` with `from <= a < until` and `a + l <= end` until `stage::seq()`
/// changes (`buffers_mut()`). Used by `draw::Memo`'s range-based MRU cache so
/// consecutive indirect draws / vertex / index / CBV reads at different offsets
/// inside the same buffer avoid repeating `BUFFERS.read()` + `BTreeMap` walks.
#[track_caller]
pub(crate) fn try_found_with_span(
    address: u64,
    len: u64,
) -> Result<Option<(Found, u64, u64, u64)>, UploadUnavailable> {
    let Some(end) = address.checked_add(len.max(1)) else { return Ok(None) };
    if crate::pieces::holds(address, len) {
        if let Some((copy, from, until)) = crate::pieces::staying(address) {
            // An ask past the slot's end is answered too, for itself alone.
            let (from, until, end) = if end <= until { (from, until, until) } else { (address, address + 1, end) };
            return Ok(Some((Found::Stays(copy), from, until, end)));
        }
        return Ok(crate::pieces::answer(address)
            .map(|s| (Found::Shared(s), address, address.saturating_add(1), end)));
    }
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    if let Some(hit) = kept(address, end, |k| (Found::Kept(std::rc::Rc::clone(&k.copy)), k.from, k.until, k.end)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Ok(Some(hit));
    }
    // Search only once, including materialization and loose-window misses.
    // Unless an established non-object holder proves a wider span, this
    // result is valid only for the exact ask.
    let mut span = (address, address.saturating_add(1), end);
    if shadow_radix_enabled() {
        match shadow_from_radix(address, end) {
            // Uploaded objects never grant a wider memo span. For plain
            // mirrors keep the table walk that proves nested-range bounds.
            RadixOutcome::Hit(copy) if copy.uploaded.is_some() => {
                finish_shared_hit(&copy);
                return Ok(Some((Found::Shared(copy), span.0, span.1, span.2)));
            }
            RadixOutcome::Miss => {
                return Ok(missed_after_radix(address, end, len).map(|s| (Found::Shared(s), span.0, span.1, span.2)));
            }
            _ => {}
        }
    }
    Ok(lookup(address, len, end, Some(&mut span))?.map(|s| (Found::Shared(s), span.0, span.1, span.2)))
}

// Avoid writing the cache line on every ordinary hit. Only the first
// consumer or the aging worker may refund a speculative allocation.
#[inline]
pub(super) fn claim_prefetch(pending: &AtomicBool) -> bool {
    pending.load(Ordering::Acquire) && pending.swap(false, Ordering::AcqRel)
}

#[cfg(test)]
#[test]
pub(super) fn six_readers_and_expiration_claim_one_prefetch_charge() {
    let pending = AtomicBool::new(false);
    assert!(!claim_prefetch(&pending));
    pending.store(true, Ordering::Release);
    let gate = std::sync::Barrier::new(7);
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..7).map(|_| scope.spawn(|| {
            gate.wait();
            usize::from(claim_prefetch(&pending))
        })).collect();
        assert_eq!(workers.into_iter().map(|w| w.join().unwrap()).sum::<usize>(), 1);
    });
    assert!(!claim_prefetch(&pending));
}

#[inline]
pub(super) fn finish_shared_hit(copy: &Arc<Shadow>) {
    copy.consume_prefetch();
    // As [`lookup`]: an in-class buffer object's uploaded copy is not
    // counted as a small copy.
    if copy.uploaded.is_none() {
        note_small(copy);
    }
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    try_found(address, len).ok().flatten()
}

/// Like [`found`], preserving a transient refusal of the first upload.
#[track_caller]
pub(crate) fn try_found(address: u64, len: u64) -> Result<Option<Found>, UploadUnavailable> {
    let Some(end) = address.checked_add(len.max(1)) else { return Ok(None) };
    // A piece's address (`crate::pieces`): its buffer's host copy object.
    if crate::pieces::holds(address, len) {
        if let Some((copy, ..)) = crate::pieces::staying(address) {
            return Ok(Some(Found::Stays(copy)));
        }
        return Ok(crate::pieces::answer(address).map(Found::Shared));
    }
    // An address of the streaming allocator's arena reaching the card with
    // no piece: answered as any title memory, and counted with its asker.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    // The fed heap, asked about by the thread before, the table as it was
    // then: the same copy, with no lock taken.
    if let Some(copy) = kept(address, end, |k| std::rc::Rc::clone(&k.copy)) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Ok(Some(Found::Kept(copy)));
    }
    // A materialized copy or guaranteed miss from the lock-free radix page
    // table (`LARP_SHADOW_RADIX`), else a plain mirrored copy from the snapshot
    // of the table as it is now (`LARP_SHADOW_RCU`): no lock shared with the
    // other recording threads either way.
    if shadow_radix_enabled() {
        match shadow_from_radix(address, end) {
            RadixOutcome::Hit(copy) => {
                finish_shared_hit(&copy);
                return Ok(Some(Found::Shared(copy)));
            }
            RadixOutcome::Miss => {
                return Ok(missed_after_radix(address, end, len).map(Found::Shared));
            }
            RadixOutcome::SlowPath => {}
        }
    }
    if let Some(copy) = shadow_rcu_enabled().then(|| shadow_from_index(address, end)).flatten() {
        finish_shared_hit(&copy);
        return Ok(Some(Found::Shared(copy)));
    }
    Ok(lookup(address, len, end, None)?.map(Found::Shared))
}

/// The first 64 KiB of the address space: never mapped on Windows, and no title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on.
///
/// One run: the window at 0 refreshed 0.4-3.1 times a frame, each time all
/// 4 MiB from 0 (1.6-13 MB a frame, 1-45 ms): only a root shader
/// resource view brings a copy up to date from its address to the copy's
/// end (`crate::draw`'s `root_view`), so that is a root view at address 0.
/// The asks the diagnostics named were at 0 (lengths 0, 1, 32, 80, 96 and
/// 480), at 2 (480) and at 7 (48).
pub(super) const NULL_PAGE: u64 = 0x1_0000;

/// Asks for a copy of memory in the first 64 KiB outside any buffer since
/// the start.
pub(crate) static NULL_ASKS: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
pub(crate) fn zeros() -> Option<u64> {
    static ZEROS: std::sync::OnceLock<Option<(ID3D12Resource, u64)>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            // A committed resource starts zeroed.
            let (buffer, _) = host()?.shared_buffer(crate::hostmem::Pool::Copies, NULL_PAGE)?;
            crate::host::name(&buffer, || "zeros for views at a null address".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, gpu))
        })
        .as_ref()
        .map(|z| z.1)
}

/// Diagnostics: asks in the first 64 KiB outside any buffer, by where in
/// our code they were made (`std::panic::Location` of the caller of
/// `find`; s1's backtraces had no symbols): the first of each
/// place said with its address and length, then every power of two.
#[cfg(feature = "diagnostics")]
pub(super) fn say_null_ask(address: u64, len: u64, at: &'static std::panic::Location<'static>) {
    static SAID: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        match said.iter_mut().find(|s| s.0 == at) {
            Some(s) => {
                s.1 += 1;
                s.1
            }
            None => {
                said.push((at, 1));
                1
            }
        }
    };
    if !times.is_power_of_two() {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        len,
        times,
        asked_at = %at,
        "host copy: of title memory asked for in the first 64 KiB, or outside buffers where its window would begin there, \
         none is made"
    );
}

/// The innermost title buffer holding `[address, end)`: as [`lookup`]
/// finds it, among the 64 that start at or below `address`.
pub(super) fn holding(map: &Buffers, address: u64, end: u64) -> Option<(u64, usize)> {
    map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).map(|(k, _)| *k)
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
pub(super) fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize))
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], returning the entry reference and the lower bound of addresses
/// whose asks find the same holder (`from.max(passed)`), in one `BTreeMap`
/// traversal. Call [`next_start_above`] only when the upper `until` bound is
/// needed (`Kept` caching or `find_with_span`).
pub(super) fn holding_entry<S>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    address: u64,
    end: u64,
) -> Option<((u64, usize), &Entry<S>, u64)> {
    let mut from = None;
    let mut passed = 0;
    for (k, e) in map.range(..=(address, usize::MAX)).rev().take(64) {
        let from = *from.get_or_insert(k.0);
        if e.end >= end {
            return Some((*k, e, from.max(passed)));
        }
        passed = passed.max(e.end);
    }
    None
}

/// Start address of the first registered buffer strictly above `address`, or
/// `u64::MAX` when none exists.
pub(super) fn next_start_above<S>(map: &BTreeMap<(u64, usize), Entry<S>>, address: u64) -> u64 {
    map.range((std::ops::Bound::Excluded((address, usize::MAX)), std::ops::Bound::Unbounded))
        .next()
        .map_or(u64::MAX, |(k, _)| k.0)
}

#[cfg(test)]
pub(super) fn holding_span<S>(
    map: &BTreeMap<(u64, usize), Entry<S>>,
    address: u64,
    end: u64,
) -> Option<((u64, usize), u64, u64)> {
    let (key, _, from) = holding_entry(map, address, end)?;
    Some((key, from, next_start_above(map, address)))
}

/// The bytes from `base` a buffer view described as `[base, base + width)`
/// is found by, the view's elements ending at `read_end`: `width`, or the
/// size of the buffer registered at `base` where the description pads it.
///
/// The title describes the placed views of its vertex and index buffers
/// with the buffer's count x stride rounded up to 16 B
/// (`desc_create_buffer_srv_r16_q` 0x1415E6C70, `desc_create_buffer_srv_raw_q`
/// 0x144EC5A70; `gbuf_create_resource` 0x14006DC20 sizes their API resource
/// so too), while their memory is count x stride, allocated on 16 B, and
/// such a buffer with no API resource is registered with count x stride
/// (`crate::bufobj`). The view's elements end inside count x stride; the 4
/// to 12 bytes past it are the allocation's alignment. Found by the padded
/// width, no registered buffer held the view and the lookup made a window
/// outside buffers over it. So when
/// no registered buffer holds `[base, base + width)`, `width` is the
/// longest buffer at `base` rounded up to 16 B and the view's elements end
/// inside that buffer, the view is that buffer's.
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    // (A kept answer: a registered buffer holds it.)
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    if shadow_radix_enabled() {
        let epoch = RADIX.epoch();
        match RADIX_TLS.with_borrow_mut(|tls| RADIX.check_held_with_tls(tls, epoch, base, end)) {
            radix::FastViewExtent::Held | radix::FastViewExtent::EmptyGranule => return width,
            radix::FastViewExtent::SlowPath => {}
        }
    }
    let map = buffers();
    if holding(&map, base, end).is_some() {
        return width;
    }
    let Some((_, entry)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|(_, e)| e.end) else {
        return width;
    };
    let len = entry.end - base;
    let padded = len.next_multiple_of(16) == width;
    let inside = read_end <= entry.end;
    #[cfg(feature = "diagnostics")]
    {
        // Another buffer registered in the bytes the cut leaves out: they
        // would not be the allocation's alignment (must be 0).
        let tail_held = map.range((entry.end, 0)..(end, 0)).next().is_some();
        let chain = entry.object.as_ref().map(|o| o.chain());
        drop(map);
        padded::seen(base, len, width, padded, inside, tail_held, chain);
    }
    if padded && inside { len } else { width }
}

/// Diagnostics of [`view_extent`] and of the windows outside buffers in the
/// two heaps.
#[cfg(feature = "diagnostics")]
pub(super) mod padded {
    use std::collections::{HashMap, HashSet};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::writers::DEPTH;

    /// Views found by their buffer cut to its size, by the bytes cut
    /// (1 to 15); left to the padded width: not the buffer rounded up to
    /// 16 B, the view's elements past the buffer's end; cut with another
    /// buffer registered in the bytes left out; windows outside buffers
    /// made for asks in the two heaps.
    const CUT: usize = 0;
    const NOT_PADDED: usize = 16;
    const READ_PAST: usize = 17;
    const TAIL_HELD: usize = 18;
    const WINDOWS: usize = 19;
    const N: usize = 20;
    static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
    /// The counts at the last report.
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);

    /// Per creation chain of the buffer cut to (none: a buffer of the
    /// API's): views cut, distinct buffers, the most bytes cut.
    #[derive(Default)]
    struct Site {
        views: u64,
        buffers: u64,
        most: u64,
    }
    type Sites = HashMap<[u64; DEPTH], Site>;
    static SITES: Mutex<Option<Sites>> = Mutex::new(None);
    /// The buffers (start, bytes) cut to so far, at most [`BUFFERS_MOST`].
    static CUT_TO: Mutex<Option<HashSet<(u64, u64)>>> = Mutex::new(None);
    const BUFFERS_MOST: usize = 1 << 16;

    pub(super) fn seen(
        base: u64,
        len: u64,
        width: u64,
        padded: bool,
        inside: bool,
        tail_held: bool,
        chain: Option<[u64; DEPTH]>,
    ) {
        let add = |i: usize| COUNTS[i].fetch_add(1, Relaxed);
        if !padded {
            add(NOT_PADDED);
            return;
        }
        if !inside {
            add(READ_PAST);
            return;
        }
        let cut = width - len;
        add(CUT + cut as usize);
        if tail_held {
            add(TAIL_HELD);
        }
        let new = {
            let mut set = CUT_TO.lock().unwrap_or_else(|e| e.into_inner());
            let set = set.get_or_insert_with(HashSet::new);
            set.len() < BUFFERS_MOST && set.insert((base, len))
        };
        let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        let site = sites.get_or_insert_with(HashMap::new).entry(chain.unwrap_or([0; DEPTH])).or_default();
        site.views += 1;
        site.buffers += u64::from(new);
        site.most = site.most.max(cut);
    }

    /// A window outside buffers was made for an ask in the two heaps.
    pub(in crate::buffers::shadow) fn window_made() {
        COUNTS[WINDOWS].fetch_add(1, Relaxed);
    }

    pub(super) fn report(frames: f64) {
        let now: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        let last = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
        let per = |i: usize| (now[i] - last[i]) as f64 / frames.max(1.0);
        let cut_now: u64 = now[CUT..CUT + 16].iter().sum();
        let cut_last: u64 = last[CUT..CUT + 16].iter().sum();
        let by_bytes: Vec<String> =
            (1..16).filter(|&b| now[CUT + b] > 0).map(|b| format!("{b} B {}", now[CUT + b])).collect();
        let sites: Vec<String> = {
            let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
            let mut rows: Vec<(&[u64; DEPTH], &Site)> = sites.iter().flatten().collect();
            rows.sort_by_key(|r| std::cmp::Reverse(r.1.views));
            rows.iter()
                .take(12)
                .map(|(chain, s)| {
                    let by = if chain.iter().all(|&f| f == 0) {
                        "a buffer of the API's".to_owned()
                    } else {
                        crate::writers::chain_text(chain)
                    };
                    format!("{} views, {} buffers, up to {} B cut: {by}", s.views, s.buffers, s.most)
                })
                .collect()
        };
        let (alive, alive_bytes) = super::windows_in_heaps();
        tracing::debug!(
            "  buffer views whose description pads their buffer (the width rounded up to 16 B past it), per frame: \
             found by the buffer cut to its size {:.1} ({cut_now} since the start; by the bytes cut: {}); left to the \
             padded width: not the buffer's size rounded up to 16 B {:.1} ({} since the start), elements past the \
             buffer's end {:.1} ({} since the start); cut with another buffer registered in the bytes left out (must \
             be 0) {} since the start; by the creation of the buffer cut to, since the start: {}. Windows outside \
             buffers for asks in the two heaps: made {:.2} a frame ({} since the start), alive {alive} ({:.1} MB)",
            (cut_now - cut_last) as f64 / frames.max(1.0),
            if by_bytes.is_empty() { "none".to_owned() } else { by_bytes.join(", ") },
            per(NOT_PADDED),
            now[NOT_PADDED],
            per(READ_PAST),
            now[READ_PAST],
            now[TAIL_HELD],
            if sites.is_empty() { "none".to_owned() } else { sites.join("; ") },
            per(WINDOWS),
            now[WINDOWS],
            alive_bytes as f64 / 1e6,
        );
    }
}

/// Diagnostics: the frame line of [`view_extent`] and of the windows
/// outside buffers in the two heaps.
#[cfg(feature = "diagnostics")]
pub(crate) fn padded_report(frames: f64) {
    padded::report(frames);
}

/// Diagnostics: the windows outside buffers alive whose lowest ask lies in
/// the two heaps, and their bytes.
#[cfg(feature = "diagnostics")]
pub(super) fn windows_in_heaps() -> (u64, u64) {
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    loose
        .values()
        .filter(|s| crate::bufobj::counts_miss(s.asked[0].load(Ordering::Relaxed) as usize))
        .fold((0, 0), |(n, bytes), s| (n + 1, bytes + s.len))
}

/// Updates `used` at most once per `frame`, skipping `moment()` and any atomic
/// write when `used`'s frame half already matches `frame`.
#[inline]
pub(super) fn touch_used_at(used: &AtomicU64, frame: u64, moment: impl FnOnce() -> u64) -> bool {
    if (used.load(Ordering::Relaxed) >> 32) == frame {
        return false;
    }
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
        return true;
    }
    false
}

/// Diagnostics (`LARP_PC_COPIES=1`): the copies of title memory that lie in
/// the PC's memory alone, which shaders read over the bus: how many, their
/// bytes, and the largest of those bound in the last frames.
pub(crate) fn pc_copies_report() {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("LARP_PC_COPIES").is_ok_and(|v| v == "1")) {
        return;
    }
    let frame = crate::frame::current();
    let in_pc = |s: &Shadow| s.card.is_none() && !s.mapped && !s.owned && !s.fed && s.uploaded.is_none();
    // The frame it was last bound in, of either note.
    let last = |s: &Shadow| {
        let seen = s.seen.load(Ordering::Relaxed);
        (if seen == u64::MAX { 0 } else { seen }).max(s.used.load(Ordering::Relaxed) >> 32)
    };
    let mut all: Vec<(u64, u64, bool, bool, u64)> = Vec::new();
    for (key, entry) in buffers().iter() {
        if let Some(s) = &entry.shadow
            && in_pc(s)
        {
            all.push((key.0, s.len, false, entry.object.is_some(), last(s)));
        }
    }
    for s in LOOSE.read().unwrap_or_else(|e| e.into_inner()).values() {
        if in_pc(s) {
            all.push((s.start, s.len, true, false, last(s)));
        }
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let mut hot: Vec<_> = all.iter().filter(|c| c.4 != 0 && frame.saturating_sub(c.4) <= 3).copied().collect();
    hot.sort_by_key(|c| std::cmp::Reverse(c.1));
    tracing::info!(
        copies = all.len(),
        mb = format_args!("{:.1}", mb(all.iter().map(|c| c.1).sum())),
        bound_lately = hot.len(),
        bound_lately_mb = format_args!("{:.1}", mb(hot.iter().map(|c| c.1).sum())),
        windows = all.iter().filter(|c| c.2).count(),
        windows_mb = format_args!("{:.1}", mb(all.iter().filter(|c| c.2).map(|c| c.1).sum())),
        windows_on_card_made = MAPPED[1].load(Ordering::Relaxed),
        windows_left_for_room = MAPPED[2].load(Ordering::Relaxed),
        placement_room_mb = format_args!("{:.1}", mb(crate::cardmem::placement_room())),
        largest = %hot.iter().take(24).map(|c| format!("{:#x}+{:#x}{}{}", c.0, c.1, if c.2 { " window" } else { "" }, if c.3 { " object" } else { "" })).collect::<Vec<_>>().join(", "),
        "copies in the PC's memory alone"
    );
}

/// Small copies asked for this frame, by placement ([`SMALL`]).
pub(super) fn note_small(shadow: &Shadow) {
    let check_small = !shadow.owned && !shadow.mapped && shadow.len.next_multiple_of(1 << 16) < CARD_LEAST;
    if shadow.card.is_none() && !check_small {
        return;
    }
    let frame = crate::frame::current();
    if shadow.card.is_some() {
        shadow.touch_used(frame);
    }
    if check_small {
        // Read first: most asks find it noted (a store each time made
        // every binding thread write the copy's line).
        if shadow.seen.load(Ordering::Relaxed) != frame && shadow.seen.swap(frame, Ordering::Relaxed) != frame {
            SMALL[if shadow.card.is_some() { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// How [`lookup`] makes a title buffer's copy: decided under the table's
/// read lock, made with no lock held.
pub(super) enum Plan {
    /// A buffer object in its class (`crate::bufobj`): its copy
    /// ([`Shadow::uploaded_copy`]), to which title memory's bytes go up
    /// ahead of the next submission.
    Uploaded(Arc<crate::bufobj::Object>),
    /// Memory the GPU owns (`crate::regions::owned`): a copy in the card's
    /// memory and nothing else ([`Shadow::owned_copy`]).
    Owned,
    /// The title's graphics heap while it is fed (`crate::heapfeed`): the
    /// fed heap's copy, which the heap's title buffer `[.0, .1)` is made
    /// and filled as if it is not yet ([`fed_for`]).
    Fed(u64, u64),
    /// Any other title memory: a copy of its own ([`mirrored`]).
    Mirrored,
}

/// What [`lookup`] read of a table entry when it decided its [`Plan`]:
/// the copy made is stored only in an entry that is still so.
pub(super) struct Seen {
    pub(super) end: u64,
    pub(super) taken: bool,
    pub(super) object: Option<Arc<crate::bufobj::Object>>,
    pub(super) in_class: bool,
}

impl Seen {
    pub(super) fn of(entry: &Entry) -> Seen {
        Seen {
            end: entry.end,
            taken: entry.taken,
            object: entry.object.clone(),
            in_class: entry.object.as_ref().is_some_and(|o| o.in_class()),
        }
    }

    pub(super) fn holds(&self, entry: &Entry) -> bool {
        entry.end == self.end
            && entry.taken == self.taken
            && match (&entry.object, &self.object) {
                (None, None) => true,
                (Some(now), Some(then)) => Arc::ptr_eq(now, then) && now.in_class() == self.in_class,
                _ => false,
            }
    }
}

/// Copies [`lookup`] made and let go because another thread stored one
/// first, or the entry changed meanwhile (diagnostics builds, for
/// [`kept_report`]).
#[cfg(feature = "diagnostics")]
pub(super) static LOST: AtomicU64 = AtomicU64::new(0);

/// [`found`] by the table of title buffers.
///
/// The table's lock protects the table; the host's calls that make a copy
/// are made with no lock of the table held, since every recording thread's
/// find waits for its write lock. So an ask that finds no copy decides what
/// to make under the read lock ([`Plan`], [`Seen`]), makes it with no lock
/// held, and stores it under the write lock with the entry looked up again:
/// if the buffer that holds the ask, its end or its class changed
/// meanwhile, it starts over; if another thread stored a usable copy
/// first, that one is the answer. A copy made and not stored is dropped
/// with the table let go; no submission named it, so it is not retired.
/// What its making counted (the host's account of its memory, the copies
/// alive, the bytes of copies in the card's memory, the small copies) its
/// drop takes back (`impl Drop for Shadow`).
#[track_caller]
pub(super) fn lookup(
    address: u64, len: u64, end: u64, span: Option<&mut (u64, u64, u64)>,
) -> Result<Option<Arc<Shadow>>, UploadUnavailable> {
    let copy = lookup_inner(address, len, end, None, span)?;
    if let Some(copy) = &copy {
        copy.consume_prefetch();
    }
    Ok(copy)
}

/// Speculative lookups may never open loose windows or initialize a fed heap.
/// Recheck the registration and its entire size under the normal lookup lock.
pub(crate) fn precreate(address: u64, len: u64, budget: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len)?;
    if len > 0 && shadow_radix_enabled() {
        match shadow_from_radix(address, end) {
            RadixOutcome::Hit(copy) => {
                if copy.len.next_multiple_of(1 << 16) > budget
                    || copy.uploaded.as_ref().is_some_and(|o| o.lock_open())
                {
                    return None;
                }
                return Some(copy);
            }
            RadixOutcome::Miss => return None,
            RadixOutcome::SlowPath => {}
        }
    }
    lookup_inner(address, len, end, Some(budget), None).ok().flatten()
}

/// Whether [`precreate`] would only find a copy again that is made already.
/// Answered by the lock-free table alone: false where [`lookup`] must decide.
pub(crate) fn has_copy(address: u64, end: u64) -> bool {
    address < end && shadow_radix_enabled() && matches!(shadow_from_radix(address, end), RadixOutcome::Hit(_))
}

#[track_caller]
pub(super) fn lookup_inner(
    address: u64, len: u64, end: u64, budget: Option<u64>, span: Option<&mut (u64, u64, u64)>,
) -> Result<Option<Arc<Shadow>>, UploadUnavailable> {
    // Upload memory made for a copy's first upload ([`first_sends`]),
    // carried to the next try. Declared before the table's guards: what is
    // left of it is dropped after they are let go.
    let mut upload: Option<crate::staging::Made> = None;
    'ask: loop {
        // Most asks find the buffer's copy made and its class as it was:
        // under the read lock, which all recording threads share. Else what
        // to make is decided there.
        let (key, seen, plan) = {
            let map = buffers();
            let Some((key, entry, from)) = holding_entry(&map, address, end) else {
                return Ok(if budget.is_some() { None } else { missed(map, address, end, len) });
            };
            if let Some(room) = budget
                && ((entry.end - key.0).next_multiple_of(1 << 16) > room
                    || entry.object.as_ref().is_some_and(|o| o.lock_open()))
            {
                return Ok(None);
            }
            if let Some(shadow) = &entry.shadow {
                if entry.object.is_none() {
                    let shadow = shadow.clone();
                    let holder_end = entry.end;
                    let until = if span.is_some() || shadow.fed { next_start_above(&map, address) } else { 0 };
                    // Sample the generation under the lock. Cache maintenance,
                    // allocation and eviction may release resources, so run them outside.
                    let opened = OPENED.load(Ordering::Acquire);
                    drop(map);
                    if let Some(span) = span {
                        *span = (from, until, holder_end);
                    }
                    if shadow.fed {
                        #[cfg(feature = "diagnostics")]
                        KEPT_ASKS[1].fetch_add(1, Ordering::Relaxed);
                        keep(Kept { opened, from, until, end: holder_end, copy: std::rc::Rc::new(shadow.clone()) });
                    }
                    note_small(&shadow);
                    return Ok(Some(shadow));
                }
                match &entry.object {
                    // A buffer object in its class: its copy as made.
                    Some(object) if object.in_class() => return Ok(Some(shadow.clone())),
                    // One that left its class: once its uploaded copy is
                    // replaced (below), the mirrored copy.
                    Some(_) if shadow.uploaded.is_some() => {}
                    _ => {
                        note_small(shadow);
                        return Ok(Some(shadow.clone()));
                    }
                }
            }
            let bytes = entry.end - key.0;
            let plan = match &entry.object {
                // A buffer object in its class: its copy is made at its first
                // use, and title memory's bytes go up to it ahead of the next
                // submission. Once it has left the class: its copy goes (the
                // lists and views holding it keep it) and another is made as
                // for any title buffer.
                Some(object) if object.in_class() => Plan::Uploaded(object.clone()),
                _ if crate::regions::owned(key.0 as usize, bytes as usize) => Plan::Owned,
                // The title's graphics heap, whatever the size: fed in the
                // card's memory, another title buffer inside it sharing its
                // copy. While the card buffer is not yet made, the heap's own
                // title buffer is what is fed, whichever buffer of the heap is
                // asked for first ([`heap_buffer`]).
                _ if crate::regions::in_graphics_heap(key.0 as usize, (key.0 + bytes) as usize)
                    && crate::heapfeed::feeding(key.0, bytes) =>
                {
                    let heap = if crate::heapfeed::on() && !crate::heapfeed::made() { heap_buffer(&map, key) } else { None };
                    let (from, to) = heap.unwrap_or((key.0, key.0 + bytes));
                    Plan::Fed(from, to)
                }
                _ => Plan::Mirrored,
            };
            (key, Seen::of(entry), plan)
        };
        if budget.is_some() && matches!(plan, Plan::Fed(..)) {
            return Ok(None);
        }
        let object = seen.object.as_ref().map_or(0, |o| Arc::as_ptr(o) as usize);
        let maker = match crate::copyslab::turn(key.0, seen.end, object, seen.in_class) {
            crate::copyslab::Turn::Make(guard) => guard,
            crate::copyslab::Turn::Waited => continue 'ask,
        };
        if maker.is_some() {
            // A maker can finish between releasing the planning lock and
            // joining its turn. Avoid even a transient duplicate allocation.
            let map = buffers();
            let Some(entry) = map.get(&key).filter(|entry| seen.holds(entry)) else { continue 'ask };
            if entry.shadow.as_ref().is_some_and(|s| seen.in_class || s.uploaded.is_none()) {
                continue 'ask;
            }
        }
        let bytes = seen.end - key.0;
        // Made with no lock held.
        let needs_card = matches!(plan, Plan::Uploaded(_) | Plan::Owned);
        let making = larp_tracy::zone!("buffer copy: made");
        let candidate = match plan {
            Plan::Uploaded(object) => Shadow::uploaded_copy(object).map(Arc::new),
            Plan::Owned => Shadow::owned_copy(key.0, bytes, false).map(Arc::new),
            Plan::Fed(from, to) => fed_for(key.0, bytes, from, to)
                .or_else(|| mirrored(key.0, bytes, false).map(Arc::new)),
            Plan::Mirrored => mirrored(key.0, bytes, false).map(Arc::new),
        };
        drop(making);
        if candidate.is_none() && !needs_card {
            return Ok(None);
        }
        // On allocation failure, recheck the entry once. Another thread
        // may have won, or a mapped write may now be possible.
        let mut no_memory = false;
        // A direct object always needs its first write. Enter the cut
        // epoch while the candidate is private, before taking BUFFERS.
        // A lost race drops the reservation without reading title bytes.
        loop {
            let direct = candidate.as_ref().and_then(objdirect::first);
            let mut map = buffers_mut();
            let entry = match holding(&map, address, end) {
                Some(k) if k == key => map.get_mut(&key).filter(|e| seen.holds(e)),
                _ => None,
            };
            let Some(entry) = entry else {
                drop(map);
                drop(direct);
                if let Some(copy) = candidate {
                    lost(copy);
                }
                continue 'ask;
            };
            // An uploaded copy of a buffer object that left its class is
            // replaced; any other copy another thread stored is the answer.
            let stale = !seen.in_class && entry.shadow.as_ref().is_some_and(|s| s.uploaded.is_some());
            if !stale && let Some(shadow) = &entry.shadow {
                let shadow = shadow.clone();
                drop(map);
                drop(direct);
                if let Some(copy) = candidate {
                    lost(copy);
                }
                note_small(&shadow);
                return Ok(Some(shadow));
            }
            let copy = candidate.as_ref().ok_or(UploadUnavailable)?;
            // A taken buffer whose title memory holds bytes the CPU wrote
            // (read here: a close may have said so since the plan) and a
            // buffer object: their bytes go up once, ahead of the next
            // submission, reserved before another thread can find the copy.
            let first = copy.uploaded.is_some() || (entry.taken && entry.upload && copy.taken);
            debug_assert!(direct.is_none() || first);
            let sends = if first && direct.is_none() {
                if no_memory {
                    // A published owned copy bypasses later refreshes. Keep
                    // the pending bytes and first-use state for the next ask.
                    drop(map);
                    no_upload(copy);
                    return Err(UploadUnavailable);
                }
                match first_sends(copy.len, &mut upload) {
                    Ok(sends) => Some(sends),
                    Err(FirstRetry::Busy) => {
                        drop(map);
                        let _zone = larp_tracy::zone!("buffer copy: wait for another's upload");
                        drop(OWNED_SENDS.lock().unwrap_or_else(|e| e.into_inner()));
                        continue;
                    }
                    Err(FirstRetry::Allocate(want)) => {
                        // Nothing stored: both locks let go while it is made.
                        drop(map);
                        drop(upload.take());
                        #[cfg(test)]
                        let made = first_upload_tests::make(want);
                        #[cfg(not(test))]
                        let made = want.make();
                        match made {
                            Some(made) => upload = Some(made),
                            None => no_memory = true,
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            if let Some(object) = &copy.uploaded {
                object.first_use();
            }
            if let Some(rb) = &copy.readback {
                rb.copy_made(copy);
            }
            if first && copy.uploaded.is_none() {
                entry.upload = false;
            }
            let old = if stale { entry.shadow.take() } else { None };
            if old.is_some() {
                crate::descriptor::stage::changed(key.0, entry.end);
            }
            // A reader can win as soon as the table opens. Publish the
            // charge here, before either the table or radix can answer.
            if budget.is_some() {
                crate::bufahead::creating(copy.len);
                copy.prefetched.store(true, Ordering::Release);
            }
            entry.shadow = Some(copy.clone());
            map.radix_shadow(key);
            drop(map);
            let _first = larp_tracy::zone!("buffer copy: first bytes up");
            match (direct, sends) {
                (Some(write), _) => write.finish(),
                (_, Some((sends, piece))) => owned_upload_held(sends, piece, copy, Upload::First),
                _ => {}
            }
            if let Some(old) = old {
                crate::host::retire(old);
            }
            if copy.card.is_some() {
                CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(copy));
            }
            crate::cardmem::placeline::note(copy);
            note_small(copy);
            return Ok(candidate);
        }
    }
}

/// A copy [`lookup`] made and did not store, let go with no lock of the
/// table held (counted, diagnostics builds). The fed heap's copy is not
/// lost: the feed holds it.
pub(super) fn lost(copy: Arc<Shadow>) {
    #[cfg(feature = "diagnostics")]
    if !copy.fed {
        LOST.fetch_add(1, Ordering::Relaxed);
    }
    drop(copy);
}

/// The fed heap's copy for the title buffer `[start, start + len)` of the
/// graphics heap, made and filled if it is not yet (`crate::heapfeed`
/// [`fill`](crate::heapfeed::fill)) as the copy of the heap's title buffer
/// `[from, to)`. `None` where the heap is not fed, or the card buffer is
/// made and does not hold the buffer: the buffer then has a copy of its own.
///
/// Made with no lock of the table held, under a lock of its own: it is made
/// once a run, and two threads would each make a card buffer of the heap's
/// size and the upload memory of its first fill.
pub(super) fn fed_for(start: u64, len: u64, from: u64, to: u64) -> Option<Arc<Shadow>> {
    static MAKING: Mutex<()> = Mutex::new(());
    let making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if !crate::heapfeed::feeding(start, len) {
        return None;
    }
    if let Some(fed) = crate::heapfeed::holding(start, len) {
        return Some(fed);
    }
    if crate::heapfeed::made() {
        crate::heapfeed::beside(start, len);
        return None;
    }
    let mut fed = Shadow::fed_copy(from, to - from).map(Arc::new);
    if let Some(fed) = &mut fed
        && crate::heapfeed::fill(fed)
    {
        return Some(fed.clone());
    }
    let filled = crate::heapfeed::holding(start, len);
    if filled.is_none() {
        crate::heapfeed::refused(start, len, "its card buffer, or upload memory for its first fill, could not be made");
    }
    // What was made and not filled goes with the lock let go.
    drop(making);
    drop(fed);
    filled
}

/// A new mirror always needs its CPU side. A promotion already has a
/// usable mirror, so reserve its card side first or keep the old copy.
/// A RAM refusal never enters `card_for`, charges VRAM or marks a spill
/// for the per-frame mover to retry.
pub(super) fn mirror_buffers<H, C>(
    card_only: bool,
    ram_ok: bool,
    make_host: impl FnOnce() -> Option<H>,
    make_card: impl FnOnce() -> Option<C>,
    undo_card_charge: impl FnOnce(),
) -> Option<(H, Option<C>)> {
    let try_card = || if ram_ok { make_card() } else { None };
    if !card_only {
        return Some((make_host()?, try_card()));
    }
    let card = try_card()?;
    let Some(host) = make_host() else {
        undo_card_charge();
        return None;
    };
    Some((host, Some(card)))
}

#[test]
pub(super) fn host_ram_floor_keeps_required_buffers_and_skips_promotion_work() {
    let no_card = || -> Option<()> { panic!("attempted card allocation") };
    let no_undo = || panic!("no charge to undo");
    let first = mirror_buffers(false, false, || Some(42), no_card, no_undo);
    assert_eq!(first, Some((42, None)));
    let no_host = || -> Option<u32> { panic!("reallocated an existing host mirror") };
    assert_eq!(mirror_buffers(true, false, no_host, no_card, no_undo), None);
    assert_eq!(mirror_buffers(false, true, || None::<u32>, no_card, no_undo), None);
    assert_eq!(mirror_buffers(false, true, || Some(42), || Some(7), no_undo), Some((42, Some(7))));
}

#[test]
pub(super) fn host_ram_floor_preserves_promotion_rollback_and_card_budget_fallback() {
    let mut rolled_back = false;
    let failed = mirror_buffers(true, true, || None::<u32>, || Some(7), || rolled_back = true);
    assert_eq!(failed, None);
    assert!(rolled_back);
    let spilled = mirror_buffers(false, true, || Some(42), || None::<u32>, || panic!("no charge"));
    assert_eq!(spilled, Some((42, None)));
}

/// A zeroed buffer of `size` bytes in card memory that the CPU maps, for the
/// copy of a buffer object too large for a slab. An object's first use makes
/// it, on the thread that records the list, and a buffer of its own is a call
/// into the graphics kernel that held one there for up to 43 ms: up to
/// `OBJECTS_CHUNK` it is a piece of a heap that stands already
/// (`crate::heaps`) where one has room.
pub(super) fn uploaded_buffer(host: &crate::host::Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    const POOL: crate::hostmem::Pool = crate::hostmem::Pool::Copies;
    if size <= crate::heaps::OBJECTS_CHUNK
        && let Some((buffer, map)) = host.card_mapped_piece(POOL, size, true)
    {
        // SAFETY: a buffer mapped for its `size` bytes, which nothing else
        // knows of yet. The submissions that ran when the piece's last buffer
        // went have finished.
        let _zone = larp_tracy::zone!("shadow: an object's copy zeroed");
        unsafe { crate::directslab::zero_slice(map, size as usize) };
        return Some((buffer, map));
    }
    host.card_mapped_buffer_as(POOL, size, true).filter(|(_, map)| !map.is_null())
}
