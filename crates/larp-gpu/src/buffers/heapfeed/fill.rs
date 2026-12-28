//! First fills, and writes routed to the heap.

use super::*;

/// Under FEED, just before publication. Only an unchanged private
/// snapshot can skip staging. A failed fallback must retry before the
/// heap or its stripe marks become visible.
pub(super) fn first_fill<E>(
    snapshot: Option<u64>,
    announcements: u64,
    post_cut: bool,
    queue: impl FnOnce() -> Result<(), E>,
) -> Result<bool, E> {
    if snapshot == Some(announcements) && !post_cut {
        return Ok(true);
    }
    queue()?;
    Ok(false)
}

/// Without a current mapped snapshot, queue the whole range under the
/// feed's lock. Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &mut Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let (version, mut known) = mapped_fill(shadow, start, end - start).unzip();
    let mut made: Option<Made> = None;
    loop {
        let mut feed = feed();
        if feed.heap.is_some() {
            drop(feed);
            drop(made);
            return false;
        }
        #[cfg(feature = "diagnostics")]
        if check_on() {
            feed.model = Some(vec![0; end - start]);
        }
        let filled = match first_fill(version, feed.before_fill, direct::post_cut(), || {
            feed.queue(start, start, end, &mut made, false)
        }) {
            Ok(filled) => filled,
            Err(want) => {
                #[cfg(feature = "diagnostics")]
                {
                    feed.model = None;
                }
                drop(feed);
                drop(made.take());
                let Some(m) = want.make() else {
                    no_upload_memory();
                    return false;
                };
                made = Some(m);
                continue;
            }
        };
        #[cfg(feature = "diagnostics")]
        if check_on() {
            tracing::debug!(
                "the fed graphics heap's check (LARP_HEAP_CHECK=1): title memory against what went up, at each flip and at \
                 each list's submission over the ranges its binds read"
            );
        }
        feed.heap = Some(Heap { start, end, shadow: shadow.clone() });
        // A staged fill starts with every stripe pending. A mapped fill
        // has no copy in flight (submission 0) and a real first-use mark.
        if let Some(mapped) = shadow.fed_mapping() {
            feed.direct = mapped as usize;
            if page_recovery() {
                feed.staged.resize((end - start).div_ceil(RECOVERY_PAGE), 0);
            }
            direct::start(end - start, feed.direct);
            if filled {
                feed.known = known.take().unwrap();
                feed.forget_card_pages();
                direct::sent(std::iter::once((0, len)), 0);
                direct::wrote(0, end - start);
            }
            tracing::info!(
                mapped_fill = filled,
                "the fed graphics heap in card memory the CPU maps (LARP_HEAP_DIRECT)"
            );
        }
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(feed);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements; nothing fetched back, no guards"
        );
        return true;
    }
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// Frame heaps 4 and 5 are GPU-written. Until the first flip publishes their
/// ranges, a nonempty read must use the card's copy of the fed heap.
pub(crate) fn touches_cards_own(at: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    if !CARDS_OWN_ANY.load(Ordering::Acquire) {
        return true;
    }
    cards_own_mine(|own| touches_card_ranges(at, len, own.unwrap_or_default()))
}

pub(super) fn touches_card_ranges(at: u64, len: u64, ranges: &[(usize, usize)]) -> bool {
    let (Ok(from), Ok(len)) = (usize::try_from(at), usize::try_from(len)) else {
        return true;
    };
    let Some(to) = from.checked_add(len) else {
        return true;
    };
    ranges.is_empty() || ranges.iter().any(|&(a, b)| a < to && b > from)
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
pub(super) static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

pub(super) const OUTSIDE_INLINE: usize = 4;

/// Stack-first storage for the disjoint pieces returned by [`outside`].
/// `cards_own` holds only frame heaps 4 and 5 (typically 2–4 ranges), so
/// announcements never heap-allocate under `FEED`.
pub(super) type OutsidePieces = smallvec::SmallVec<[(usize, usize); OUTSIDE_INLINE]>;

/// `[from, to)` without the ranges in `skip` (sorted and apart), in order.
pub(super) fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> OutsidePieces {
    let mut out = OutsidePieces::new();
    if from >= to {
        return out;
    }
    if skip.is_empty() || to <= skip[0].0 || from >= skip[skip.len() - 1].1 {
        out.push((from, to));
        return out;
    }
    let mut at = from;
    for &(a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
        if at >= to {
            break;
        }
    }
    if at < to {
        out.push((at, to));
    }
    out
}

// Same granularity as the mapping's DIRECT marks (its COPY marks are
// finer, 4 KiB pages). These locks order only overlapping CPU memcpys. The marks, epoch and cut continue
// to order all writes against GPU reads, independently of these locks.
pub(super) const DIRECT_STRIPE: usize = 64 << 10;
pub(super) type DirectGuards<'a> = smallvec::SmallVec<[std::sync::MutexGuard<'a, ()>; 4]>;

pub(super) fn lock_stripes(
    locks: &[Mutex<()>],
    ranges: impl Iterator<Item = (usize, usize)>,
) -> DirectGuards<'_> {
    // outside() emits ascending, disjoint pieces. Two pieces separated
    // by a card-owned hole may still share a stripe. Lock it only once.
    let mut guards = DirectGuards::new();
    let mut next = 0;
    for (offset, len) in ranges {
        let first = (offset / DIRECT_STRIPE).max(next);
        let end = (offset + len).div_ceil(DIRECT_STRIPE);
        for lock in &locks[first..end] {
            guards.push(lock.lock().unwrap_or_else(|e| e.into_inner()));
        }
        next = end;
    }
    guards
}

/// Acquire in announcement order under FEED. No writer reacquires FEED
/// before releasing its stripes, and direct::written drains WC stores first.
pub(super) fn direct_order(start: usize, end: usize, pieces: &InPlace) -> DirectGuards<'static> {
    if !parallel_direct() {
        return smallvec::smallvec![direct::write_order()];
    }
    static LOCKS: OnceLock<Box<[Mutex<()>]>> = OnceLock::new();
    let locks = LOCKS.get_or_init(|| {
        (0..(end - start).div_ceil(DIRECT_STRIPE)).map(|_| Mutex::new(())).collect()
    });
    lock_stripes(locks, pieces.iter().map(|&(from, _, len)| (from - start, len)))
}

/// The way of an announcement of `[address, end)`: `None` when it lies outside
/// the published range or `sharded` (given that range) took it, otherwise the
/// feed's lock from `lock`.
///
/// [`fill`] publishes the range under that lock, so one found unpublished is
/// looked at again once the lock is held. If the fill finished in between,
/// other threads announce through their shards already, and the feed's way
/// would number this one's bytes only when they are flushed: after newer bytes
/// a shard numbered meanwhile. It starts over instead, as if it came now.
#[inline]
pub(super) fn route<G>(
    range: &[AtomicU64; 2],
    address: usize,
    end: usize,
    mut sharded: impl FnMut(usize, usize) -> bool,
    mut lock: impl FnMut() -> G,
) -> Option<G> {
    loop {
        let (start, stop) = published_range(range);
        // Outside the heap, once its range is known: no lock.
        if stop != 0 && (address >= stop || end <= start || sharded(start, stop)) {
            return None;
        }
        let held = lock();
        if stop != 0 || published_range(range).1 == 0 {
            return Some(held);
        }
        drop(held);
    }
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
///
/// Where a range needs upload memory not yet made, the feed's lock is let
/// go while it is made ([`Feed`]) and the announcement goes on from that
/// range with the lock taken again, the ranges worked out again with the
/// card's own ranges as they are then. Each range's bytes are taken and
/// its copy queued in one section of the lock, so a later copy of the same
/// bytes holds later bytes.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    let sharded = |start, stop| written_sharded(address, end, start, stop, event);
    let Some(held) = route(&RANGE, address, end, sharded, feed) else { return };
    let mut first = Some(held);
    // Where the bytes not yet queued begin, and upload memory made for the
    // range there.
    let mut at = address;
    let mut made: Option<Made> = None;
    // Whether this announcement is counted among those refused in part.
    let mut refused = false;
    // `LARP_HEAP_DIRECT`: ranges taken for writing in place, written once the lock is let go.
    let mut in_place = InPlace::new();
    loop {
        let mut feed = first.take().unwrap_or_else(feed);
        let held = FeedTimer::start();
        let Some(heap) = &feed.heap else {
            feed.before_fill = feed.before_fill.wrapping_add(1);
            drop(feed);
            drop(made);
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        };
        let heap_end = heap.end;
        let (start, from, to) = (heap.start, at.max(heap.start), end.min(heap_end));
        // The range that wants upload memory, and where it begins.
        let mut wanted: Option<(Want, usize)> = None;
        if from < to {
            let pieces = outside(from, to, &feed.cards_own);
            let mut kept = 0;
            for (a, b) in pieces {
                // Execute may close the window without FEED. A cut
                // cannot open it while this lock is held.
                let open_cut = feed.direct != 0 && direct::post_cut();
                let direct = match feed.put_direct(start, a, b, &mut made, &mut in_place) {
                    Ok(direct) => direct,
                    Err(want) => {
                        wanted = Some((want, a));
                        break;
                    }
                };
                if !direct {
                    match feed.queue(start, a, b, &mut made, open_cut) {
                        Ok(()) => {}
                        Err(want) => {
                            wanted = Some((want, a));
                            break;
                        }
                    }
                }
                {
                    kept += b - a;
                    count(2 * event as usize, 1);
                    count(2 * event as usize + 1, (b - a) as u64);
                    // With the check: the differing runs this covers are stated.
                    #[cfg(feature = "diagnostics")]
                    if let Feed { follow, model: Some(model), .. } = &mut *feed {
                        follow.stated(a, b, event, model, start);
                    }
                }
            }
            // The card's own bytes passed over in this section.
            let passed = wanted.as_ref().map_or(to, |w| w.1) - from;
            if kept < passed {
                if !refused {
                    count(REFUSED, 1);
                    refused = true;
                }
                count(REFUSED + 1, (passed - kept) as u64);
            }
        }
        // `LARP_HEAP_DIRECT`: the memcpy order taken while the feed's lock
        // is still held (P1: concurrent announcements' bytes land in
        // decision order, never interleaved), the epoch entered under it
        // too so the cut waits for these bytes.
        // Keep an exact small snapshot while FEED still orders the
        // announcements. Stream it to WC memory after releasing the lock.
        // Other writes keep the original unlocked title -> WC path.
        let mut saved = [0u8; known::SMALL];
        let cached = if let &[(from, _, len)] = in_place.as_slice()
            && len <= saved.len() && feed.known.covers(from - start, from - start + len)
        {
            take(from, saved.as_mut_ptr(), len);
            feed.known.replace(from - start, &saved[..len]);
            true
        } else {
            for &(from, _, len) in &in_place {
                feed.known.invalidate(from - start, len);
            }
            false
        };
        let direct = if in_place.is_empty() {
            None
        } else {
            Some((direct_order(start, heap_end, &in_place), direct::writing(in_place.len())))
        };
        drop(feed);
        held.finish();
        // `LARP_HEAP_DIRECT`: the bytes taken in place, with no feed lock
        // held. Overlapping writes are serialized in announcement order.
        if let Some((order, direct_epoch)) = direct {
            for &(from, dst, len) in &in_place {
                if cached {
                    // SAFETY: only one disjoint, locked destination and
                    // exactly len initialized bytes of the stack snapshot.
                    unsafe { std::ptr::copy_nonoverlapping(saved.as_ptr(), dst, len) };
                } else {
                    take(from, dst, len);
                }
            }
            direct::written(direct_epoch, in_place.len());
            drop(order);
            in_place.clear();
        }
        // Made for a range that came out otherwise: dropped unlocked.
        drop(made.take());
        let Some((want, a)) = wanted else { return };
        match want.make() {
            Some(m) => made = Some(m),
            None => {
                missed(a, end.min(heap_end));
                return;
            }
        }
        at = a;
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = published_range(&RANGE);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    {
        // Told at every frame flip, mostly unchanged: avoid taking the write
        // lock and `FEED` mutex when the canonicalized ranges match.
        let shared = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
        if shared.as_deref() == Some(&joined) {
            return;
        }
    }
    {
        let mut shared = CARDS_OWN.write().unwrap_or_else(|e| e.into_inner());
        if shared.as_deref() == Some(&joined) {
            return;
        }
        *shared = Some(Arc::new(joined.clone()));
        CARDS_OWN_ANY.store(!joined.is_empty(), Ordering::Release);
        CARDS_OWN_GEN.fetch_add(1, Ordering::Release);
    }
    let mut guard = feed();
    guard.cards_own = joined;
    guard.forget_card_pages();
}

impl Feed {
    pub(super) fn forget_card_pages(&mut self) {
        let Some(heap) = &self.heap else { return };
        for &(a, b) in &self.cards_own {
            let (a, b) = (a.max(heap.start), b.min(heap.end));
            if a < b {
                self.known.invalidate(a - heap.start, b - a);
            }
        }
    }
}

/// The heap's named parts are now `named` (the title's frame heaps' buffers
/// and pools, as the hooks know them): the check reports the bytes that
/// differ by them. The hooks tell it at each frame flip.
pub fn regions(named: &[Region]) {
    #[cfg(feature = "diagnostics")]
    if check_on() {
        let mut feed = feed();
        if feed.regions.len() != named.len() || feed.regions.iter().zip(named).any(|(a, b)| (a.from, a.to) != (b.from, b.to)) {
            feed.regions = named.to_vec();
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = named;
}

/// The title's frame heaps flipped (after the flip's own [`written`]
/// calls): what did not go up is announced again ([`again`]). With the
/// check, title memory is compared with what went up, the
/// flip is counted ([`FLIPS`]), and the differing ranges of lists' reads
/// that are followed far enough are settled ([`Follow::flipped`]).
pub fn flipped() {
    again();
    #[cfg(feature = "diagnostics")]
    crate::passrec::flip();
    #[cfg(feature = "diagnostics")]
    if check_on() && on() {
        check();
        let flips = FLIPS.fetch_add(1, Ordering::Relaxed) + 1;
        let lines = feed().follow.flipped(flips);
        for line in lines {
            tracing::debug!("{line}");
        }
    }
}

/// The check's counts since the last report: flips checked, bytes that
/// differed, the 4 KiB pages they lay in, and of the bytes those in the
/// card's own ranges.
#[cfg(feature = "diagnostics")]
pub(super) static CHECKED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// At a flip, with the check: title memory over the heap's range but the
/// transient pool against the model, under the feed's lock (no announcement
/// changes either meanwhile). One line when something differs: the bytes,
/// the 4 KiB pages they lie in, those in the card's own ranges, and the
/// first sixteen differing bytes with what went up and what is there now.
#[cfg(feature = "diagnostics")]
pub(super) fn check() {
    const CHUNK: usize = 1 << 20;
    let feed = feed();
    let (Some(heap), Some(model)) = (&feed.heap, &feed.model) else { return };
    let transient = (TRANSIENT[0].load(Ordering::Relaxed) as usize, TRANSIENT[1].load(Ordering::Relaxed) as usize);
    // Not before the transient pool is known: its pages would be compared.
    if transient.0 >= transient.1 {
        return;
    }
    let skip = [transient];
    // The bytes that differ, by named part; the last count is of those in
    // none.
    let mut by_part = vec![0u64; feed.regions.len() + 1];
    let own = |at: usize| {
        let i = feed.cards_own.partition_point(|&(_, b)| b <= at);
        feed.cards_own.get(i).is_some_and(|&(a, _)| a <= at)
    };
    let mut now = vec![0u8; CHUNK];
    let (mut bytes, mut pages, mut in_own, mut unread) = (0u64, 0u64, 0u64, 0u64);
    let mut last_page = usize::MAX;
    // The first differing bytes: the address, what went up, what title
    // memory holds.
    let mut first: Vec<(usize, u8, u8)> = Vec::new();
    for (a, b) in outside(heap.start, heap.end, &skip) {
        let mut at = a;
        while at < b {
            let n = (b - at).min(CHUNK);
            let now = &mut now[..n];
            if !crate::safecopy::copy_known(at as *const u8, now.as_mut_ptr(), n) && !crate::host::read_title(at as *const u8, now) {
                unread += n as u64;
                at += n;
                continue;
            }
            let was = &model[at - heap.start..at - heap.start + n];
            if now != was {
                for (i, (&is, &went)) in now.iter().zip(was).enumerate().filter(|(_, (x, y))| x != y) {
                    let address = at + i;
                    bytes += 1;
                    if address >> 12 != last_page {
                        last_page = address >> 12;
                        pages += 1;
                    }
                    in_own += u64::from(own(address));
                    let part = feed.regions.iter().position(|r| (r.from..r.to).contains(&address));
                    by_part[part.unwrap_or(feed.regions.len())] += 1;
                    if first.len() < 16 {
                        first.push((address, went, is));
                    }
                }
            }
            at += n;
        }
    }
    let parts: Vec<String> = by_part
        .iter()
        .enumerate()
        .filter(|(_, n)| **n > 0)
        .map(|(i, n)| format!("{} {n}", feed.regions.get(i).map_or("elsewhere in the heap", |r| r.name)))
        .collect();
    drop(feed);
    for (c, v) in CHECKED.iter().zip([1, bytes, pages, in_own]) {
        c.fetch_add(v, Ordering::Relaxed);
    }
    if bytes > 0 || unread > 0 {
        let first: Vec<String> = first.iter().map(|(a, went, is)| format!("{a:#x} {went:02x}>{is:02x}")).collect();
        tracing::debug!(
            "the fed graphics heap at the flip: {bytes} bytes of title memory differ from what went up, in {pages} pages \
             of 4 KiB, {in_own} of them in the card's own ranges; by part: {}; the first (address, the byte that went \
             up > the byte there now) {}; {unread} bytes could not be read",
            parts.join(", "),
            first.join(", ")
        );
    }
}

/// The frame heaps' flips since the check began ([`flipped`]): the clock
/// the check measures lists and announcements by. The title records the
/// lists of frame k between the flip that begins k and the next one, and
/// states frame k's frame-heap bytes final at its write-back job (after
/// the first flip) and at the next flip's ranges.
#[cfg(feature = "diagnostics")]
pub(super) static FLIPS: AtomicU64 = AtomicU64::new(0);
