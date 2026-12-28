//! Submissions on their way to the card, and what they read and write.

use super::*;

/// Whether a queue's submissions go to the card without a wait for each:
/// always but in the timing run (`LARP_GPU_TIMING`, which waits for
/// every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in one run a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// So a queue's submission is sent and joins a line of "flights"
/// ([`Flight`]); the thread goes on to the next one while the card runs.
/// A thread of its own ([`relay_worker`]) lands flights as soon as the
/// card has run them, in the order they were sent and without the
/// submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. Where the title, or our own preparing, can observe what
/// the flights do, [`Host::settle`] waits until that thread has landed
/// what is in the air. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
///    map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]); a read that runs no code of ours waits only
///    until the flights that declared that memory have landed, not for
///    everything in the air (the walls of the first room were found drawn
///    in every run with this and in fewer than half without it);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, the title wrote a page of it since it was last
///    copied, and the bytes the title changed cannot be put in beside the
///    flights' writes ([`stale_under_flights`], below);
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
///    fewer, not until there are none.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind the fence signal right after the list that ends at the
/// write (the flight's own signal for a write no wait had named when it
/// was recorded), which is the order the wait asks for.
///
/// With every settle done on the thread that holds the submission lock
/// (wait for everything in the air, copy back with the card standing, only
/// then go on preparing) the frame stayed a relay: the card worked about
/// 242 ms of it and one thread prepared, waited and copied back for about
/// 220. What makes landing on another thread safe is in
/// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
/// stores into memory the card may be writing; sends to card copies
/// numbered) and here: flights land in the order of [`LINE`] by one
/// thread, so a later flight's results never reach title memory before an
/// earlier flight's; the compare on the card stores the hash it made, so
/// each flight's compare flags exactly what changed since the compare
/// before it, however late the pieces are fetched; the fetch goes to the
/// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
/// card had received when it ran.
///
/// Where the title wrote a page that lies in a range a flight's shaders
/// may write, the bytes the title changed are found (the page as it is now
/// against what the copy held when the flight was prepared) and put into
/// the copy, and only those: what the flight's shaders write beside them
/// stays (`Shadow::merge_under_writes`). The flights are settled for it
/// only where that cannot be done: memory that is not write-watched, or a
/// copy in the card's memory with more changed runs than a submission
/// should send up one by one. Settling there instead settled the flights
/// five times a frame of twelve in one run, each time with the card's work
/// still to wait for: 172 ms a frame of waiting were left of 200. What
/// differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
///
/// The present is no point where flights are settled either. The copy to
/// the back buffer is sent as a flight of its own (`Host::execute_own`, a
/// list of its own for each present in the air) and the swap chain is told
/// to present behind it; the queue's call returns, and the card finishes
/// the frame while the title records the next one. What is left out with
/// it: the look whether the presented frame is black (diagnostics; it
/// reads the frame back at once). A frame that is saved or listed is
/// presented the old way. Once every second and a half a submission
/// settles the flights all the same, for the sweep that lets idle host
/// objects go (it needs nothing in the air).
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARP_GPU_TIMING").is_none())
}

/// Wake the relay when a flight joins an idle line. A relay already
/// landing a batch or waiting on its head fence checks the line again
/// before it sleeps.
pub(super) static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
pub(super) static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
pub(super) static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
pub(super) struct FetchMark {
    pub(super) fence: ID3D12Fence,
    pub(super) value: u64,
    pub(super) told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
pub(super) static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`late`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
pub(super) static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, with [`inflight_fetch`]: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
pub(super) static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
pub(super) fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut guard = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = guard.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        let retired: Vec<_> = inflight.brought.extract_if(.., |b| b.3 <= last).map(|b| b.0).collect();
        drop(guard);
        drop(retired);
    }
}

/// For one plan of copies in the card's memory, with [`late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
pub(super) fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before. Frames of 241-267 lists now reach
/// this with about one frame in the air; `LARP_LATE_MOST` (64 to 1024)
/// moves it for an A/B, watching "lists in the air" settles and "tables
/// asked, N refused" ([`late_most`]).
pub(super) const LATE_MOST: usize = 256;

/// [`LATE_MOST`], or `LARP_LATE_MOST` when set to a number, read once.
pub(super) fn late_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = parse_late_most(std::env::var("LARP_LATE_MOST").ok().as_deref());
        if most != LATE_MOST {
            tracing::info!(most, "flights in the air (LARP_LATE_MOST): the submitting thread waits at {most} host lists");
        }
        most
    })
}

pub(super) fn parse_late_most(asked: Option<&str>) -> usize {
    asked.and_then(|v| v.trim().parse::<usize>().ok()).map_or(LATE_MOST, |v| v.clamp(64, 1024))
}

/// The line held [`LATE_MOST`] lists when a flight last joined it, and the
/// submitter that found it so waited without the submission lock
/// (`LARP_HOST_OFFLOCK_PREP`): the next submission waits for room before it
/// takes the lock ([`late_admission`]). Only a hint: a stale `true` costs a
/// look at the line, a stale `false` one flight past the limit, which its
/// own submitter then waits out.
pub(super) static LATE_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Before a submission sent ahead takes the submission lock
/// (`LARP_HOST_OFFLOCK_PREP`): if the line was full, waits until it holds
/// fewer than [`LATE_MOST`] lists, without the lock, so that the other
/// queue's submissions are not held behind this wait.
pub(super) fn late_admission() {
    if !LATE_FULL.load(Ordering::Relaxed) {
        return;
    }
    relay_wait(WHY_MOST, |line| line.lists < late_most());
    LATE_FULL.store(false, Ordering::Relaxed);
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
pub(super) type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
pub(super) type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// A submission's ranges closed to refreshes ([`Closed`]), by copy and
/// source in first-seen order, each range once. Hashed: refreshes behind
/// flights close a piece per range, and a linear search of the entries and
/// their ranges for each was quadratic on the submitting thread.
#[derive(Default)]
pub(super) struct ClosedJoin {
    pub(super) at: FastMap<(usize, usize), usize>,
    pub(super) seen: FastSet<(usize, usize, usize)>,
}

impl ClosedJoin {
    pub(super) fn add(
        &mut self,
        closed: &mut Vec<Closed>,
        copy: &std::sync::Arc<crate::shadow::Shadow>,
        range: (usize, usize),
        from: &std::sync::Arc<crate::shadow::Shadow>,
    ) {
        let key = (std::sync::Arc::as_ptr(copy) as usize, std::sync::Arc::as_ptr(from) as usize);
        if let Some(at) = self.place(key, range, || {
            closed.push((copy.clone(), Vec::new(), from.clone()));
            closed.len() - 1
        }) {
            closed[at].1.push(range);
        }
    }

    /// The entry of `key` (`make` pushes it and says where, if new), if
    /// `range` is not in it yet.
    pub(super) fn place(&mut self, key: (usize, usize), range: (usize, usize), make: impl FnOnce() -> usize) -> Option<usize> {
        let at = *self.at.entry(key).or_insert_with(make);
        self.seen.insert((at, range.0, range.1)).then_some(at)
    }
}

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
pub(super) fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
pub(super) fn release(flight: &Flight) {
    // The common case has only shader writes. Borrow their range sets
    // until a closed copy actually requires merging declarations.
    let mut all = std::borrow::Cow::Borrowed(flight.back.as_slice());
    for (shadow, ranges, _) in &flight.closed {
        let all = all.to_mut();
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                for range in ranges {
                    if list.contains(range) {
                        let number = flight.number;
                        crate::shadow::race(1, || format!("flight {number}: {range:x?} both written and closed, or closed twice"));
                    } else {
                        list.push(*range);
                    }
                }
            }
            None => all.push((shadow.clone(), ranges.clone())),
        }
    }
    for (shadow, ranges) in all.iter() {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

pub(super) type SubmitLists = Vec<Option<ID3D12CommandList>>;

thread_local! {
    pub(super) static SUBMIT_LISTS: std::cell::RefCell<SubmitLists> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Drop the temporary ExecuteCommandLists references after publication.
/// The flight or presenter retains the recordings and the helper pools
/// keep their leases until completion. Reuse only the empty allocation.
pub(super) fn recycle_submit_lists(mut lists: SubmitLists) {
    lists.clear();
    SUBMIT_LISTS.set(lists);
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
pub(super) struct Sent {
    /// Its number among the submissions started.
    pub(super) number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    pub(super) queue: usize,
    pub(super) fence: u64,
    /// The value of the copies' fence it has run at, where copies back go on
    /// from the card's memory behind its lists (`crate::copyback::staged`);
    /// 0: none do, and it has run at `fence`.
    pub(super) copied: u64,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    pub(super) closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    pub(super) backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    pub(super) writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    pub(super) touch: Option<FlightTouch>,
    /// The marks of its lists of the layer's own (`crate::cardzones`).
    pub(super) layers: Vec<crate::cardzones::Layer>,
    /// How its lists were sent (`crate::cardzones::sent_at`).
    pub(super) sent_at: crate::cardzones::Sending,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
pub(super) struct Flight {
    pub(super) number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    pub(super) queue: usize,
    pub(super) fence: u64,
    /// As [`Sent`]'s.
    pub(super) copied: u64,
    pub(super) lists: Vec<crate::list::Detached>,
    pub(super) order: Vec<usize>,
    pub(super) card: Option<CardPlan>,
    pub(super) back: Vec<Declared>,
    pub(super) closed: Vec<Closed>,
    pub(super) backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    pub(super) touch: Option<FlightTouch>,
    /// As [`Sent`]'s, landed with its lists.
    pub(super) layers: Vec<crate::cardzones::Layer>,
    /// As [`Sent`]'s.
    pub(super) sent_at: crate::cardzones::Sending,
    /// When it was sent, for the hold of the game's ticks
    /// ([`crate::tickhold`]).
    pub(super) at: std::time::Instant,
}

/// In place of a host queue in [`Flight::done_at`]: the copy queue of the
/// copies back that go by way of the card's memory.
pub(super) const STAGED: usize = 2;

impl Flight {
    /// Whose fence tells that all of it has run, and at which value. Its
    /// copies on from the card's memory run behind its lists: their fence
    /// alone tells both.
    pub(super) fn done_at(&self) -> (usize, u64) {
        if self.copied == 0 { (self.queue, self.fence) } else { (STAGED, self.copied) }
    }

    /// What this flight touches, materialized once on first cross-queue query.
    pub(super) fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_build(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}

/// What a flight's lists touch: materialized eagerly when the other queue has
/// flights in the air, or deferred until a cross-queue check actually inspects it.
pub(super) enum FlightTouch {
    Ready(Box<Touch>),
    Pending {
        noted: PreludeNotes,
        from: u64,
        built: std::sync::OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    pub(super) fn get_or_build(&self, build: impl FnOnce(&PreludeNotes, u64) -> Touch) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Pending { noted, from, built } => built.get_or_init(|| Box::new(build(noted, *from))),
        }
    }
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
pub(super) struct PreludeNotes {
    pub(super) moves: Vec<usize>,
    /// Of `moves`, those the other host queue cannot reach in the layouts
    /// they were moved from (`crate::barriers::copyback_scope`,
    /// `LARP_ASYNC_SCHED_OPT`): [`TexUse::unreached`].
    pub(super) unreached: Vec<usize>,
    pub(super) read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
pub(super) struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    pub(super) write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    pub(super) bracket: bool,
    /// Only suppress speculative heap readers. Named uses still meet.
    pub(super) unreached: bool,
}

/// Keep the first range for a host copy in the map itself. Only a gap
/// between ranges needs a separate allocation.
pub(super) enum TouchRanges {
    One((usize, usize)),
    Many(Vec<(usize, usize)>),
}

impl TouchRanges {
    pub(super) fn push(&mut self, (from, to): (usize, usize)) {
        match self {
            Self::One((a, b)) if from <= *b && *a <= to => {
                *a = (*a).min(from);
                *b = (*b).max(to);
            }
            Self::One(first) => {
                let mut ranges = Vec::with_capacity(4);
                ranges.extend([*first, (from, to)]);
                *self = Self::Many(ranges);
            }
            Self::Many(ranges) => ranges.push((from, to)),
        }
    }

    pub(super) fn join(&mut self) {
        if let Self::Many(ranges) = self {
            join_ranges(ranges, []);
            // A later range may have bridged the gaps. The flight keeps
            // these ranges until the card has finished the submission.
            if let [one] = ranges.as_slice() {
                *self = Self::One(*one);
            } else {
                ranges.shrink_to_fit();
            }
        }
    }
}

impl std::ops::Deref for TouchRanges {
    type Target = [(usize, usize)];

    fn deref(&self) -> &Self::Target {
        match self {
            Self::One(range) => std::slice::from_ref(range),
            Self::Many(ranges) => ranges,
        }
    }
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
pub(super) struct Touch {
    pub(super) textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    pub(super) reads: FastMap<usize, TouchRanges>,
    pub(super) writes: FastMap<usize, TouchRanges>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    pub(super) steps: FastMap<usize, TouchRanges>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    pub(super) held: FastSet<usize>,
    /// The host copies the compare in the card's memory reads.
    pub(super) card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    pub(super) fills: FastSet<usize>,
    /// Whether any list in this submission read or wrote host ray-tracing
    /// acceleration structures / positions pools (larp #5507).
    pub(super) rt_read: bool,
    pub(super) rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    pub(super) from: u64,
}

impl Touch {
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    pub(super) fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Touch {
        use std::sync::Arc;
        let mut t = Touch { from, ..Touch::default() };
        let add = |to: &mut FastMap<usize, TouchRanges>, shadow: usize, from: usize, end: usize| {
            use std::collections::hash_map::Entry;
            match to.entry(shadow) {
                Entry::Occupied(mut e) => e.get_mut().push((from, end)),
                Entry::Vacant(e) => {
                    e.insert(TouchRanges::One((from, end)));
                }
            }
        };
        for list in runs {
            t.rt_read |= list.rt_read.load(Ordering::Relaxed);
            t.rt_write |= list.rt_write.load(Ordering::Relaxed);
            if list.has_dirty(DIRTY_NAMED) {
                for (&key, n) in list.named.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    t.textures.entry(key).or_insert(TexUse { write: false, bracket: false, unreached: false }).write |= n.write;
                }
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len, _) | Step::Exact(shadow, address, len, _) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
            }
            if list.has_dirty(DIRTY_CARD_DECLARED) {
                for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                }
            }
            if list.has_dirty(DIRTY_CARD_CLOSED) {
                for (shadow, address, len, from) in list.card_closed.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                    add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
                }
            }
            if list.has_dirty(DIRTY_CARD_READS) {
                for &(shadow, from, end) in list.card_reads.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    add(&mut t.steps, shadow, from, end);
                }
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            let u = t.textures.entry(key).or_insert(TexUse { write: false, bracket: false, unreached: false });
            u.bracket = true;
            u.unreached = noted.unreached.contains(&key);
        }
        t.fills.extend(noted.read.iter().copied());
        t.add_card(card);
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            ranges.join();
        }
        t
    }

    pub(super) fn add_card(&mut self, card: Option<&CardPlan>) {
        if let Some(plan) = card {
            self.card.extend(plan.ranges.iter().map(|r| std::sync::Arc::as_ptr(&r.shadow) as usize));
        }
    }

    /// Whether the submission names host copy `shadow` at all.
    pub(super) fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }
}

/// What each host queue's work from here on is behind of the copy queue
/// ([`Host::behind_copies`]): `covered`, the copy fence value it waited for
/// (or found reached). With `LARP_FENCE_PATHS` a queue's signals keep what
/// was covered ahead of them (the newest few, where it grew), and a queue
/// told to wait for the other's signal is covered as far as that signal is
/// ([`Host::order`]): its next copy wait goes only for what is newer. A
/// signal let out of the few only loses a proof (a copy wait as before).
#[derive(Default)]
pub(super) struct CopyDependencies {
    pub(super) covered: [u64; 2],
    /// Per queue, newest first: (fence value signalled, copy fence value
    /// covered ahead of it).
    pub(super) signals: [[(u64, u64); 8]; 2],
}

/// `LARP_FENCE_PATHS` (off by default; `1` turns it on): [`CopyDependencies`].
/// Tequila keeps it opt-in: the Whiskey analysis ranks narrowed queue waits
/// among the small-gain, high-risk changes, and it was never measured here.
pub(super) fn fence_paths() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_FENCE_PATHS").is_ok_and(|v| v.trim() == "1"))
}

impl CopyDependencies {
    /// Queue `queue` signals `signal` behind everything it was sent.
    pub(super) fn publish(&mut self, queue: usize, signal: u64) {
        let history = &mut self.signals[queue];
        if self.covered[queue] > history[0].1 {
            history.rotate_right(1);
            history[0] = (signal, self.covered[queue]);
        }
    }

    /// Queue `queue` is told to wait for the other queue's signal `waited`.
    pub(super) fn inherit(&mut self, queue: usize, waited: u64) {
        let other = crate::queues::other(queue);
        if let Some(&(_, copy)) = self.signals[other].iter().find(|&&(signal, _)| signal != 0 && signal <= waited) {
            self.covered[queue] = self.covered[queue].max(copy);
        }
    }
}

/// What a submission and a flight of the other host queue the card may
/// still run share ([`meet`]).
#[derive(Default)]
pub(super) struct Shared {
    /// The submission's work goes behind the flight.
    pub(super) order: bool,
    /// Of that, a texture one of the two writes by a title command, and a
    /// range of a host copy one writes and the other touches: the pairs the
    /// title's own fences are to order between its queues.
    pub(super) textures: bool,
    pub(super) ranges: bool,
    /// Both name a copy of memory the GPU owns or a buffer object (reads
    /// and writes not told apart).
    pub(super) held: bool,
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console. They are counted.
pub(super) fn meet(a: &Touch, b: &Touch) -> Shared {
    let mut s = Shared::default();
    for (k, u) in &a.textures {
        let Some(v) = b.textures.get(k) else { continue };
        if u.write || v.write {
            s.order = true;
            s.textures = true;
        } else if u.bracket || v.bracket {
            s.order = true;
        }
    }
    'writes: for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                s.order = true;
                s.ranges = true;
                // The other writes and fills can only set these same two flags.
                break 'writes;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                s.order = true;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            s.order = true;
        }
    }
    if !a.card.is_empty() && !b.card.is_empty() {
        s.order = true;
    }
    // Order cross-queue ray-tracing structure/positions writes against any RT
    // read or write on the other queue (non-RT compute still overlaps freely;
    // larp #5507).
    if (a.rt_write && (b.rt_read || b.rt_write)) || (b.rt_write && a.rt_read) {
        s.order = true;
    }
    s.held = a.held.iter().any(|k| b.names(*k)) || b.held.iter().any(|k| a.names(*k));
    s
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
pub(super) fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures
        .iter()
        .filter(|(k, u)| u.bracket && !u.unreached && !u.write && !newest.textures.contains_key(*k))
        .count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
pub(super) fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures
        .iter()
        .filter(|(k, u)| u.bracket && !u.unreached && (into || !u.write) && !t.textures.contains_key(*k))
        .count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
/// The pairs the title's waits leave unordered are counted.
pub(super) fn across(
    queue: usize,
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    let mut shared = 0;
    let mut pairs = [0u64; 3];
    let (mut latest, mut found) = (0, [0u32; 2]);
    for &(fence, other) in flights {
        let Some(other) = other else {
            shared = fence;
            continue;
        };
        let s = meet(t, other);
        if s.order {
            shared = fence;
        }
        for (n, on) in pairs.iter_mut().zip([s.textures, s.ranges, s.held]) {
            *n += u64::from(on);
        }
        if fence > waited {
            let n = bracketed(t, other, floor);
            if n > 0 {
                latest = fence;
                found[1] += n;
            }
        }
    }
    crate::queues::unordered(queue, pairs);
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether two sorted, joined range lists of one host copy overlap.
pub(super) fn ranges_meet(mut a: &[(usize, usize)], mut b: &[(usize, usize)]) -> bool {
    // The first range ends at or before the other list's start. Advance
    // one range for interleaved lists, or skip a longer run in one search.
    fn advance(ranges: &[(usize, usize)], start: usize) -> &[(usize, usize)] {
        let rest = &ranges[1..];
        if rest.first().is_some_and(|r| r.1 <= start) {
            &rest[rest.partition_point(|r| r.1 <= start)..]
        } else {
            rest
        }
    }

    while let (Some(&(start, end)), Some(&(from, to))) = (a.first(), b.first()) {
        if from >= to {
            b = &b[1..];
        } else if end <= from {
            a = advance(a, from);
        } else if to <= start {
            b = advance(b, start);
        } else {
            return true;
        }
    }
    false
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
pub(super) enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence signalled behind the flights before it, with a reference of
    /// its own: the title may release its last one before they land (#3033).
    Signal(crate::fence::FenceRef, u64),
}

pub(super) struct Line {
    pub(super) line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    pub(super) written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    pub(super) by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    pub(super) lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    pub(super) settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    pub(super) poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    pub(super) landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    pub(super) in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

impl Line {
    pub(super) const fn new() -> Self {
        Self {
            line: Vec::new(),
            written: Vec::new(),
            by_copy: Vec::new(),
            lists: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
        }
    }

    pub(super) fn idle(&self) -> bool {
        self.line.is_empty() && !self.settling
    }

    /// Take everything before the first unfinished flight, including writes and
    /// signals behind completed flights. Neither queue can pass the other.
    /// If the front is blocked, return the fence to wait for without taking anything.
    pub(super) fn take_ready(&mut self, mut completed: impl FnMut(usize) -> u64, items: &mut Vec<Late>) -> Result<(), (usize, u64)> {
        debug_assert!(!self.line.is_empty() && items.is_empty() && self.in_hand.is_empty());
        let mut ready = self.line.len();
        // Query each queue at most once and only if the ordered prefix
        // reaches it. A signal-only landing needs no fence query at all.
        let mut seen = [None; 3];
        for (i, item) in self.line.iter().enumerate() {
            if let Late::Run(flight) = item
                && let (queue, value) = flight.done_at()
                && value > *seen[queue].get_or_insert_with(|| completed(queue))
            {
                if i == 0 {
                    return Err((queue, value));
                }
                ready = i;
                break;
            }
        }
        self.settling = true;
        if ready == self.line.len() {
            // Give the producers the relay's empty buffer instead of copying every flight.
            std::mem::swap(&mut self.line, items);
        } else {
            items.extend(self.line.drain(..ready));
        }
        self.in_hand.extend(items.iter().filter_map(|item| match item {
            Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
            _ => None,
        }));
        Ok(())
    }
}

pub(super) static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Only a landing sets `poke`, the helper's wake predicate.
pub(super) static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

pub(super) fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(super) const WHY_SYNC: usize = 2;
pub(super) const WHY_VALUE: usize = 4;
pub(super) const WHY_STALE: usize = 5;
pub(super) const WHY_READ: usize = 6;
pub(super) const WHY_RUN: usize = 7;
pub(super) const WHY_MOST: usize = 8;
pub(super) const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
pub(super) static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
pub(super) static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
pub(super) static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
pub(super) static READ_FIRST: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
pub(super) fn read_first(step: &Step, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (kind, from, len) = match step {
        &Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy.iter().filter(|&&(_, a, b)| a < src + len && src < b).all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        &Step::Copy(_, src, len, _) => (2, src, len),
        &Step::HostRead(src, len, _) => (3, src, len),
        &Step::Refresh(_, at, len, _) => (4, at, len),
        &Step::Exact(_, at, len, _) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written.iter().filter(|r| r.0 < from + len && from < r.1).map(|r| r.1 - r.0).sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
pub(super) struct ReadSettle {
    pub(super) started: std::time::Instant,
    pub(super) fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    pub(super) fn flying() -> u64 {
        line().line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64
    }

    pub(super) fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none()
                    && let Some(item) = CardStep::of(0, 0, step)
                    && blocked_by(&written, &by_copy, &[item], false).is_some()
                {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    pub(super) fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(RELAY_STATS[3].load(Ordering::Relaxed).saturating_sub(self.fetching), Ordering::Relaxed);
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead ([`late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
pub(super) const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
pub(super) static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));

/// Lock-free seqlock bounding box over `IN_AIR` (`[min, max)` covering every
/// range in `written` and `by_copy`; `min >= max` when empty). Recording
/// threads test disjointness with pure read-only loads instead of contending
/// on `IN_AIR`'s `RwLock` atomic counter across cores; concurrent updates fall
/// back cleanly to `IN_AIR.read()`.
pub(super) static IN_AIR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static IN_AIR_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
pub(super) static IN_AIR_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(super) fn in_air_disjoint(from: usize, to: usize) -> bool {
    let s1 = IN_AIR_SEQ.load(Ordering::Acquire);
    if s1 & 1 != 0 {
        return false;
    }
    let min = IN_AIR_MIN.load(Ordering::Acquire);
    let max = IN_AIR_MAX.load(Ordering::Acquire);
    // Pairs with `fence(Release)` after the writer's odd `IN_AIR_SEQ` store so
    // the bounds loads cannot sink past the sequence re-check on weak models.
    std::sync::atomic::fence(Ordering::Acquire);
    if IN_AIR_SEQ.load(Ordering::Acquire) != s1 {
        return false;
    }
    min >= max || to <= min || from >= max
}

/// The line's `written` and `by_copy` are these now.
pub(super) fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    let mut min = usize::MAX;
    let mut max = 0usize;
    for &(a, b) in written {
        if a < b {
            min = min.min(a);
            max = max.max(b);
        }
    }
    for &(_, a, b) in by_copy {
        if a < b {
            min = min.min(a);
            max = max.max(b);
        }
    }
    let seq = IN_AIR_SEQ.load(Ordering::Relaxed);
    IN_AIR_SEQ.store(seq.wrapping_add(1), Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::Release);
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
    IN_AIR_MIN.store(min, Ordering::Relaxed);
    IN_AIR_MAX.store(max, Ordering::Relaxed);
    IN_AIR_SEQ.store(seq.wrapping_add(2), Ordering::Release);
}

/// Whether lists sent to the card have yet to give back what they hold
/// (with [`late`]): they are on it, or landed and wait for the lander.
pub(crate) fn flights_left() -> bool {
    let line = line();
    !line.idle() || !line.landed.is_empty()
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with [`late`]).
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    if in_air_disjoint(from, to) {
        return false;
    }
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    if in_air_disjoint(from, to) {
        return true;
    }
    let owner = copy as *const crate::shadow::Shadow as usize;
    let now = IN_AIR.read().unwrap_or_else(|e| e.into_inner());
    now.1
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .all(|&(o, _, _)| o == owner)
}

/// Whether a fill of upload memory (`Step::Fill`: a table's or a root
/// constant buffer view in the list's scratch memory) that reads bytes a
/// flight's shaders write is done on the card instead of settling the
/// submission (with the relay's exact mode).
///
/// When the submission is planned ([`plan_card_order`]): if only one host
/// copy's shaders write those bytes, no bottom-of-pipe write lands in them,
/// the list's scratch is in a GPU upload heap, and no list of the
/// submission before this one declares a write of those bytes, then at its
/// turn the copy's range is refreshed (around what the shaders write) and
/// the card copies the bytes from the copy's buffer into the scratch in the
/// list's prelude, behind the flights (on the same host queue by its
/// order, on the other by a wait, [`meet`]), as
/// [`HostList::card_constants`] does for what it sees at recording. A fill where that cannot be done
/// (or whose copy the title wrote under the flights' writes, found after
/// the submission's write-watch asking: [`recheck_plan`]) is done on the
/// CPU at its turn as before, the flights it meets waited for just before
/// its list's steps: the lists before it are prepared meanwhile, and by
/// then those flights have often landed. (The first form of the switch
/// waited at the fill itself, with its list's steps held, which a landing
/// that needs the same list's steps could not get past.)
///
/// Two runs: 2.0 and 1.0 settles for title memory read a frame began at
/// such a fill. A third (with the first form of the switch, which waited at
/// the fill itself where it could not copy on the card): the fill settles
/// were gone, and the fills' line counted none met at their turn: the
/// only way that line counts nothing is that by then the flights they met
/// at the start of the submission had landed, so the fills were done on
/// the CPU, after the landing, with the right bytes.
/// The line now also counts the fills that met flights' writes when their
/// submission began.
pub(crate) fn fill_late() -> bool {
    late()
}

/// Since the last frame-rate line, with [`fill_late`]: fills done on the
/// card, waits before a list for its fills' flights and their time
/// (microseconds), fills that met a flight's writes when their submission
/// began; the bytes the card copied, and the preludes that did.
pub(super) static FILL_LATE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Since the last frame-rate line: tables' constant views in the fed
/// graphics heap read where they are, in the heap view
/// (`crate::draw`'s `table_constants`).
pub(crate) static CONSTANTS_IN_PLACE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Constant views whose bytes are in a buffer on the card
/// (`crate::draw` `table_constants`, `root_view`). Tables' views of what
/// flights write: bound where they are, copied for not lying on 256 bytes,
/// copied for the view's room; the same three of memory the GPU owns; root
/// views of memory the GPU owns not on 256 bytes, copied; of the tables'
/// views not on 256 bytes, those whose title address is on 256 bytes and
/// those inside a piece (`crate::pieces`); of the latter, those filled on
/// the CPU from the piece's system copy (`crate::draw` `piece_constants`;
/// not copied, so in neither count of copies), and those still copied on
/// the card: of a piece a program was declared to write, with no scratch
/// memory.
pub(crate) static CARD_CONSTANTS: [std::sync::atomic::AtomicU64; 12] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Whether a title buffer copy (`Step::Copy`) whose source bytes a
/// flight's shaders write is done on the card in queue order instead of
/// settling the submission (with the relay's exact mode).
///
/// At submission, if the flights' writes the copy's source meets are all
/// one host copy's (the source's own), the destination is a host copy too,
/// no flight writes the destination, and no other step of the submission
/// reads or writes the destination's bytes in title memory (or through
/// another copy): the source copy's range is brought up to date (around
/// what the flights' shaders write, as any refresh), the destination
/// copy's range too, and that range is declared written by this
/// submission, as a shader's write is. In the list's prelude the card then
/// copies the bytes from the source copy into the destination copy, behind
/// the flights (on the same host queue by its order, on the other by a
/// wait, [`meet`]). Title memory at the destination is not
/// written now: the flight's landing puts the bytes there, as for any
/// shader write, before anything that tells the title its work is done.
///
/// What could read the destination's stale title bytes meanwhile: our
/// refreshes of that copy (they leave declared ranges alone), of other
/// copies over those bytes and other steps reading them (they meet this
/// flight's declared write and wait for it, as for any shader write); the
/// title's CPU (the copy is GPU work: only after the fence, which waits for
/// the landing). Anything else keeps the old way: the submission settles
/// before its steps.
///
/// One run: 1.0 settle a frame began at such a copy (0.34 MB read on
/// average), each draining all flights in the air.
pub(crate) fn copy_late() -> bool {
    late()
}
