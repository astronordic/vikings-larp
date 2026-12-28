//! Waiting for flights, and the threads that land them.

use super::*;

/// Diagnostics: a title buffer copy whose bytes flights write, said for
/// the first 24 (destination, source, bytes): the copies on both sides,
/// whose writes it meets, the pipelines its list binds, and why it is not
/// done on the card if it is not.
#[cfg(feature = "diagnostics")]
pub(super) fn say_blocked_copy(list: &HostList, dst: usize, src: usize, len: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(dst, src, len)) {
            return;
        }
        said.push((dst, src, len));
    }
    let span = |at: usize| crate::shadow::find(at as u64, len as u64).map(|c| {
        let (a, n) = c.span();
        format!("{a:#x}+{n:#x}{}", if c.carded() { " on the card" } else { "" })
    });
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < src + len && src < b || a < dst + len && dst < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    let pipelines: Vec<String> = list
        .pipelines
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .take(4)
        .map(|s| s.to_string())
        .collect();
    tracing::debug!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        source = ?span(src),
        destination = ?span(dst),
        met = ?met,
        pipelines = ?pipelines,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a title buffer copy reads or writes bytes flights' shaders write (the first 24)"
    );
}

/// Diagnostics: as [`say_blocked_copy`], for a refresh over bytes another
/// copy's shaders write (the first 24 copies and ranges).
#[cfg(feature = "diagnostics")]
pub(super) fn say_blocked_refresh(copy: &crate::shadow::Shadow, from: usize, to: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let (start, n) = copy.span();
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(start, from, to)) {
            return;
        }
        said.push((start, from, to));
    }
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    tracing::debug!(
        copy = format_args!("{start:#x}+{n:#x}{}", if copy.carded() { " on the card" } else { "" }),
        id = format_args!("{:#x}", copy as *const _ as usize),
        range = format_args!("{from:#x}..{to:#x}"),
        met = ?met,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a refresh meets bytes another copy's shaders write (the first 24)"
    );
}

/// The single copy slot of [`Host::read_now`]. If signalling or waiting fails,
/// keep both resources with the list and allocator until its private fence
/// confirms completion. An unsignalled copy can block further reads, but
/// repeated requests cannot allocate more buffers behind it.
pub(super) struct ReadNow<T> {
    pub(super) sent: u64,
    pub(super) pending: Option<(T, T)>,
}

impl<T> ReadNow<T> {
    pub(super) fn take_completed(&mut self, done: u64) -> Option<T> {
        if done == u64::MAX || done < self.sent {
            return None;
        }
        self.pending.take().map(|(_, buffer)| buffer)
    }

    pub(super) fn run<C, E>(
        &mut self,
        completed: impl Fn() -> u64,
        record: impl FnOnce() -> Result<(C, T, T), E>,
        execute_and_wait: impl FnOnce(C, u64) -> Result<(), E>,
    ) -> Result<Option<T>, E> {
        if self.pending.is_some() && self.take_completed(completed()).is_none() {
            return Ok(None);
        }
        let (cmd, texture, buffer) = record()?;
        self.sent += 1;
        self.pending = Some((texture, buffer));
        execute_and_wait(cmd, self.sent)?;
        // A wake alone cannot prove that this copy completed.
        Ok(self.take_completed(completed()))
    }
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
pub(super) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
pub(super) fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
pub(super) fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    ranges.dedup_by(|next, prev| {
        if next.0 > prev.1 {
            return false;
        }
        prev.1 = prev.1.max(next.1);
        true
    });
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
pub(super) fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    ranges.sort_unstable();
    let mut kept = 0;
    for i in 0..ranges.len() {
        let (owner, from, to) = ranges[i];
        if kept != 0 && ranges[kept - 1].0 == owner && from <= ranges[kept - 1].2 {
            ranges[kept - 1].2 = ranges[kept - 1].2.max(to);
        } else {
            ranges[kept] = (owner, from, to);
            kept += 1;
        }
    }
    ranges.truncate(kept);
}

/// Whether anything is in the air.
pub(super) fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// A run may touch any title memory, so it outranks even an earlier
/// blocking read. Otherwise preserve the first read's diagnostic category.
pub(super) fn blocked_by_steps(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    items: &[CardStep],
    planned: &FastMap<usize, Planned>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let mut read = None;
    for t in items {
        if t.kind == CardKind::Run {
            return Some((WHY_RUN, None));
        }
        if read.is_some() {
            continue;
        }
        let on_card = || !planned.is_empty() && planned.contains_key(&t.at);
        let overlaps = || touches(written, t.from, t.to);
        read = match t.kind {
            CardKind::Copy if !on_card() && (touches(written, t.src, t.src + (t.to - t.from)) || overlaps()) => Some(15),
            CardKind::Fill if !on_card() && overlaps() => Some(16),
            CardKind::Read if t.shadow_ptr == 0 => overlaps().then_some(16),
            CardKind::Read | CardKind::Refresh if (t.kind == CardKind::Read || !on_card())
                && touches_other(written, by_copy, t.shadow_ptr, t.from, t.to) => Some(17),
            _ => None,
        };
    }
    read.map(|stat| (WHY_READ, Some(stat)))
}

pub(super) fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    items: &[CardStep],
    count: bool,
) -> Option<usize> {
    let (why, stat) = PLANNED.with(|p| blocked_by_steps(written, by_copy, items, &p.borrow()))?;
    if count && let Some(slot) = stat {
        LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
    }
    Some(why)
}

pub(super) fn late_blocked(copies: &SubmitCopies) -> Option<usize> {
    let _zone = larp_tracy::zone!("late_blocked");
    blocked_by(&copies.written, &copies.by_copy, &copies.items, true)
}

/// Pending writes can land between planning and the write-watch asking.
/// Check them here, after any wait, using the original merge budget.
pub(super) fn stale_under_flights(spans: &[RefreshSpan]) -> bool {
    let mut runs_left = 512;
    spans.iter().any(|span| {
        let (from, to) = span.stale;
        from <= to && span.shadow.writes_pending() && span.shadow.merge_under_writes(from, to - from, &mut runs_left)
    })
}

/// Publish the flight and all its writes together, still in submission
/// order. A flight with no copy-back ranges (including a normal present)
/// leaves both sorted range sets and their shared snapshot unchanged.
pub(super) fn publish_flight(sent: Sent, lists: Vec<crate::list::Detached>, order: Vec<usize>) -> bool {
    let (wake, most) = {
        let mut line = line();
        let wake = line.idle();
        let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
        if !(sent.back.is_empty() && sent.backs.is_empty() && sent.closed.is_empty()) {
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
        }
        // Present copies count as one list but have no detached recordings.
        *flying += order.len().max(1);
        items.push(Late::Run(Flight {
            number: sent.number,
            queue: sent.queue,
            fence: sent.fence,
            copied: sent.copied,
            lists,
            order,
            card: sent.card,
            back: sent.back,
            closed: sent.closed,
            backs: sent.backs,
            touch: sent.touch,
            layers: sent.layers,
            sent_at: sent.sent_at,
            at: std::time::Instant::now(),
        }));
        items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
        (wake, *flying >= late_most())
    };
    LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
    if wake {
        RELAY_MOVED.notify_one();
    }
    most
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled (the line holds
/// a reference to `fence` until then). Whether it did; if not the caller
/// sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.idle() {
        return false;
    }
    line.line.push(Late::Signal(
        crate::fence::FenceRef::retain(fence as crate::object::This),
        value,
    ));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    // Only queued on a busy line. The relay will see even a signal
    // appended during landing before it can go back to sleep.
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed, which
        // the card has run.)
        // A write of a flight in the air counts from its own mark: the value
        // of the flight's host queue fence signalled behind the list that
        // holds it, which is the flight's own fence unless that list ends
        // at the write.
        let mut flight = None;
        let writes = line.in_hand.iter().map(|(at, what, n)| (None, at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Run(f) => {
                flight = Some((f.queue, f.fence));
                None
            }
            Late::Write(at, what, n, mark) => Some((flight.map(|(q, f)| (q, f, *mark)), at, what, n)),
            Late::Signal(..) => None,
        }));
        for (by, at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        let mut after = [0; 2];
                        if let Some((queue, fence, mark)) = by {
                            after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                            crate::queues::met_at(mark != 0 && mark < fence);
                        }
                        return Some(after);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return None;
        }
    }
    settle_now(WHY_VALUE);
    wait.met().then_some([0; 2])
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    // Until the device is published no caller can have submitted flights.
    // A CPU fence wait must not start (or block on) device initialization.
    let Some(host) = HOST.get().and_then(|h| h.as_ref().ok()) else {
        return;
    };
    let locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    drop(locking);
    host.settle(&mut submitted, why);
}

/// A blocking title fence wait with no covering queue Signal. A flight
/// can write the value directly, without a condvar wake. Synchronize
/// with any submitter still publishing its flight, then wait without
/// excluding new submissions. Later submissions cannot extend this
/// prefix. The caller still validates the actual fence under its mutex.
pub(crate) fn settle_for_fence(reached: impl Fn() -> bool) {
    let Some(host) = HOST.get().and_then(|h| h.as_ref().ok()) else {
        return;
    };
    let through = {
        let _locking = crate::submitzones::within(crate::submitzones::Kind::Lock);
        let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        started()
    };
    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
    relay_wait(WHY_FENCE, |line| line.idle() || finished() >= through || reached());
}

/// Since the last frame-rate line, with [`late`]: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
pub(super) static LAND_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(super) type AvSetMmThreadCharacteristicsWFn =
    unsafe extern "system" fn(*const u16, *mut u32) -> *mut std::ffi::c_void;
pub(super) type AvRevertMmThreadCharacteristicsFn =
    unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;

pub(super) struct AvrtFns {
    pub(super) set: AvSetMmThreadCharacteristicsWFn,
    pub(super) revert: AvRevertMmThreadCharacteristicsFn,
}

/// Dynamically resolves `avrt.dll` MMCSS entry points (`LoadLibraryW` +
/// `GetProcAddress`) so `avrt.dll` never becomes a static PE import.
pub(super) fn avrt_fns() -> Option<&'static AvrtFns> {
    static FNS: OnceLock<Option<AvrtFns>> = OnceLock::new();
    FNS.get_or_init(|| {
        use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        use windows::core::s;
        // SAFETY: `avrt.dll` stays loaded for process lifetime; both symbol
        // signatures match Win32 MMCSS (`AvSetMmThreadCharacteristicsW` /
        // `AvRevertMmThreadCharacteristics`).
        unsafe {
            let module = LoadLibraryW(w!("avrt.dll")).ok()?;
            let set_sym = GetProcAddress(module, s!("AvSetMmThreadCharacteristicsW"))?;
            let revert_sym = GetProcAddress(module, s!("AvRevertMmThreadCharacteristics"))?;
            Some(AvrtFns {
                set: std::mem::transmute::<_, AvSetMmThreadCharacteristicsWFn>(set_sym),
                revert: std::mem::transmute::<_, AvRevertMmThreadCharacteristicsFn>(revert_sym),
            })
        }
    })
    .as_ref()
}

/// RAII guard reverting dynamic `"Games"` MMCSS thread registration on drop.
#[must_use]
pub(super) struct MmcssGuard {
    pub(super) task_handle: Option<*mut std::ffi::c_void>,
}

impl Drop for MmcssGuard {
    fn drop(&mut self) {
        if let (Some(handle), Some(fns)) = (self.task_handle.take(), avrt_fns()) {
            // SAFETY: `handle` came from `AvSetMmThreadCharacteristicsW` on this thread.
            unsafe {
                let _ = (fns.revert)(handle);
            }
        }
    }
}

/// Elevates the current worker thread (`larp-relay` / `larp-land`): defaults
/// to `THREAD_PRIORITY_ABOVE_NORMAL` on all CPUs to avoid Windows MMCSS
/// real-time priority inversions (especially on hybrid P+E CPUs; credit:
/// Xmarc / @recompdev). Set `LARP_MMCSS_RELAY=1` to opt into `avrt.dll`
/// MMCSS `"Games"` registration.
pub(super) fn boost_mmcss_games() -> MmcssGuard {
    static USE_MMCSS: OnceLock<bool> = OnceLock::new();
    let use_mmcss = *USE_MMCSS.get_or_init(|| match std::env::var("LARP_MMCSS_RELAY").ok().as_deref().map(str::trim) {
        Some("1" | "on" | "true" | "ON" | "TRUE") => true,
        _ => false,
    });
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    };
    if use_mmcss
        && let Some(fns) = avrt_fns()
    {
        let mut task_index = 0u32;
        // SAFETY: `w!("Games")` is null-terminated UTF-16 and `task_index` is valid.
        let handle = unsafe { (fns.set)(w!("Games").as_ptr(), &mut task_index) };
        if !handle.is_null() {
            return MmcssGuard {
                task_handle: Some(handle),
            };
        }
    }
    // SAFETY: valid pseudo-handle to the current thread.
    unsafe {
        let cur = GetCurrentThread();
        let cur_prio = GetThreadPriority(cur);
        // THREAD_PRIORITY_ERROR_RETURN is i32::MAX.
        if cur_prio != i32::MAX && cur_prio < THREAD_PRIORITY_ABOVE_NORMAL.0 {
            let _ = SetThreadPriority(cur, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }
    MmcssGuard { task_handle: None }
}

/// Whether a value of `LARP_RELAY_CORES` leaves the threads of
/// [`late_threads`] unbound: `all`. Unset or anything else binds them.
pub(super) fn relay_unbound(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim().eq_ignore_ascii_case("all"))
}

#[cfg(test)]
#[test]
pub(super) fn the_threads_that_land_flights_are_bound_unless_told_otherwise() {
    for bound in [None, Some(""), Some("fast"), Some("1"), Some("0")] {
        assert!(!relay_unbound(bound), "{bound:?}");
    }
    assert!(relay_unbound(Some("all")) && relay_unbound(Some(" ALL ")));
}

/// Called first by each of the [`late_threads`]. Bound to the fast cores as
/// the other frame threads are ([`frame_thread`]; `LARP_RELAY_CORES=fast`,
/// the default), they can stand there behind the title's threads for a
/// processor while other cores idle, and the title hears that much later
/// that the card is done. `LARP_RELAY_CORES=all` lets them run on any core.
pub(super) fn late_thread() {
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| {
        let all = relay_unbound(std::env::var("LARP_RELAY_CORES").ok().as_deref());
        if all {
            tracing::info!("submissions: the threads that land flights run on any core (LARP_RELAY_CORES=all)");
        }
        all
    });
    if all {
        disable_thread_power_throttling();
    } else {
        frame_thread();
    }
}

/// The lander ([`late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
pub(super) fn lander() {
    late_thread();
    crate::allocators::on_a_reaper();
    let _mmcss = boost_mmcss_games();
    let mut landed = Vec::new();
    loop {
        {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::swap(&mut landed, &mut line.landed);
        }
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Land);
        for (at, lists, order) in landed.drain(..) {
            crate::list::recycle(lists, &order);
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
pub(super) fn late_helper() {
    late_thread();
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _zone = larp_tracy::zone!("queues looked at after a landing");
        crate::queue::release_held(false, crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
pub(super) fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
    });
}

/// With [`late`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
pub(super) fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    if line.line.iter().any(|item| matches!(item, Late::Run(f) if f.queue == crate::queues::COMPUTE)) {
        crate::queues::settled();
    }
    let was_working = working(false);
    let zone = crate::submitzones::within(crate::submitzones::Kind::Landings);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(noted);
    drop(line);
    drop(zone);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    note_hitch_us(HITCH_GPU_WAIT, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`late`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
pub(super) struct RelayFetch {
    pub(super) list: Prelude,
    pub(super) fence: ID3D12Fence,
    pub(super) event: HANDLE,
    /// The last value signalled on `fence`.
    pub(super) sent: u64,
    /// Buffer, mapping, bytes.
    pub(super) buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`late`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
pub(super) fn relay_worker() {
    late_thread();
    let _mmcss = boost_mmcss_games();
    let Some(host) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::own_thread();
    // Its merges spread over threads are counted apart from the submitting
    // thread's refreshes and snapshots.
    crate::shadow::wide_behind();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    let mut items = Vec::new();
    loop {
        let next = {
            let mut line = line();
            while line.line.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.take_ready(
                |q| match q {
                    // SAFETY: a plain query.
                    STAGED => unsafe { crate::copyback::staged::fence().GetCompletedValue() },
                    q => host.completed_through(q, host.signalled[q].load(Ordering::Acquire)),
                },
                &mut items,
            )
        };
        match next {
            Ok(()) => host.relay_land(&mut items, &mut fetch),
            Err((queue, target)) => {
                let waiting = std::time::Instant::now();
                let fence = if queue == STAGED { crate::copyback::staged::fence() } else { &host.fences[queue] };
                // SAFETY: the fence the flight is done at and this thread's event.
                let waited = unsafe {
                    fence.SetEventOnCompletion(target, event).map(|()| {
                        wait_card(event, "the relay");
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`late`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
pub(super) fn relay_hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("relay: hand back what shaders wrote");
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
pub(super) fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles, {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         another copy {:.1}), a step of ours {:.1}, lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let most = LAND_STATS[0].swap(0, Ordering::Relaxed);
        let longest = LAND_STATS[1].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let r = crate::queue::release_waited().map(|us| us as f64 / 1000.0 / frames);
        tracing::debug!(
            "landed lists: at most {most} waiting at once for their reset, {longest:.2} ms the longest from a landing to its reset; \
             waiting to look at what queues hold, per frame: the title's queue calls {:.2} ms, its presents {:.2}, \
             fence signals {:.2}, the thread that looks after a landing {:.2}, the memory value watcher {:.2}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
        );
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::debug!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_FENCE],
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<u64> = READ_SETTLES.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        let n = r[0].max(1) as f64;
        tracing::debug!(
            "settles for title memory read per frame (with the relay): {:.1}, each {:.1} ms; flights in the air when \
             one began {:.1}, still in the air when it ended {:.1} (the card kept busy behind it), {:.1} of them \
             left nothing in the air (the card idle until the next submission is prepared); {:.1} ms of the \
             relay's waits for fetches of card copies' pieces ended inside them (a fetch runs behind every flight \
             sent before it, so pieces come down inside their own flight where they can); \
             of the settling submissions' steps, {:.0} of {:.0} came before the first one the flights block (those \
             could be done while waiting); settles for the sweep (at least {} ms apart): {:.2} a frame, {:.1} \
             ms a frame",
            r[0] as f64 / frames,
            r[3] as f64 / 1e3 / n,
            r[1] as f64 / n,
            r[2] as f64 / n,
            r[5] as f64 / frames,
            r[4] as f64 / 1e3 / frames,
            r[8] as f64 / n,
            r[9] as f64 / n,
            SWEEP_SETTLE_MS,
            r[6] as f64 / frames,
            r[7] as f64 / 1e3 / frames,
        );
        let l: Vec<u64> = FILL_LATE.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  fills of upload memory that met flights' writes when their submission began, per frame \
             (on: {}): {:.1}; done on the card in their list's prelude {:.1} ({:.3} MB, in {:.1} \
             lists' preludes, each a barrier that waits for the work before it, the copies and a barrier for the \
             scratch); the others on the CPU after the flights they meet: before their list's steps {:.1} waits \
             ({:.1} ms), the rest found those flights landed by then",
            u8::from(fill_late()),
            l[3] as f64 / frames,
            l[0] as f64 / frames,
            l[4] as f64 / 1e6 / frames,
            l[5] as f64 / frames,
            l[1] as f64 / frames,
            l[2] as f64 / 1e3 / frames,
        );
        tracing::debug!(
            "  tables' constant views in the fed graphics heap, read in the heap view with no copy: {:.1} a frame",
            CONSTANTS_IN_PLACE.swap(0, Ordering::Relaxed) as f64 / frames,
        );
        let c: Vec<f64> = CARD_CONSTANTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  constant views of bytes in a buffer on the card, a frame: tables' views of what flights write {:.1} \
             bound where they are, {:.1} copied on the card for not lying on 256 bytes, {:.1} for the view's room; \
             of memory the GPU owns {:.1} bound where they are, {:.1} copied for not lying on 256 bytes, {:.1} for \
             the view's room; root views of memory the GPU owns not on 256 bytes, copied {:.1}; of the tables' \
             views not on 256 bytes of their host buffer, {:.1} at a title address on 256 bytes, {:.1} inside a \
             piece: {:.1} filled on the CPU from its system copy (no copy), and copied on the card {:.1} of a \
             piece a program was declared to write, {:.1} with no scratch memory (a copy on the card is three \
             legacy barrier calls and ends an open render pass)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
        );
        let w: Vec<f64> = WIDE_REFRESH.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        let lw: Vec<f64> = crate::watch::LOCK_WAITS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        tracing::debug!(
            "the refreshes spread over threads per frame: {:.1} flushes, {:.1} ms of wall time, \
             {:.0} jobs (a copy each) of {:.1} ms in all (so {:.1} threads at once on average), the longest job of each \
             flush {:.1} ms summed, the submitting thread in jobs itself {:.1} ms (it stood {:.1} ms waiting for the \
             others); waits for the guards' lock {:.1} ms ({:.0} of 0.1 ms or more), for the write-watch journal's {:.1} \
             ms ({:.0}), all threads",
            w[0] / frames,
            w[1] / 1e3 / frames,
            w[2] / frames,
            w[3] / 1e3 / frames,
            w[3] / w[1].max(1.0),
            w[4] / 1e3 / frames,
            w[5] / 1e3 / frames,
            (w[1] - w[5]).max(0.0) / 1e3 / frames,
            lw[0] / 1e3 / frames,
            lw[2] / frames,
            lw[1] / 1e3 / frames,
            lw[3] / frames,
        );
        let p = crate::shadow::wide_stats().map(|v| v as f64);
        let notes = crate::stall::notes();
        tracing::debug!(
            "  the threads kept for work spread over threads, per frame: calls from the submitting side {:.1}, {:.1} ms \
             of wall time, {:.1} ms of it waiting for the kept threads after its own jobs; calls from the thread that \
             lands flights {:.1}, {:.1} ms, {:.1} ms waiting; jobs of another call run by a caller {:.1}; the stall \
             diagnostic's notes {:.0} and lock takers noted {:.0}",
            p[0] / frames,
            p[1] / 1e3 / frames,
            p[2] / 1e3 / frames,
            p[3] / frames,
            p[4] / 1e3 / frames,
            p[5] / 1e3 / frames,
            p[6] / frames,
            notes[0] as f64 / frames,
            notes[1] as f64 / frames,
        );
        let g = crate::shadow::gaps_stats().map(|v| v as f64);
        tracing::debug!(
            "  refreshes around ranges shaders of flights in the air may be writing, per frame: {:.0}, in {:.0} gaps",
            g[0] / frames,
            g[1] / frames,
        );
        let d = crate::shadow::snap_stats().map(|v| v as f64);
        tracing::debug!(
            "  shader-written ranges declared per frame: {:.0} declarations (their time: the phase \
             \"submission: shader-written ranges declared\"; {:.1} ms waiting for the copy's declared ranges' lock, {:.1} for the flights' counts', {:.1} for the snapshot's), each finding {:.1} \
             declared ranges and {:.1} flights' counted ranges in its copy on average; {:.0} found the snapshot's memory \
             without its lock, {:.1} snapshot buffers made ({:.1} ms); {:.1} MB noted for snapshots, taken in {:.1} \
             takings of {:.1} ms",
            d[0] / frames,
            d[2] / 1e3 / frames,
            d[3] / 1e3 / frames,
            d[4] / 1e3 / frames,
            d[1] / d[0].max(1.0),
            d[11] / d[0].max(1.0),
            d[12] / frames,
            d[6] / frames,
            d[7] / 1e3 / frames,
            d[10] / 1e6 / frames,
            d[8] / frames,
            d[9] / 1e3 / frames,
        );
        let k: Vec<[f64; 2]> = crate::safecopy::NOT_IN_PLACE
            .iter()
            .map(|r| [r[0].swap(0, Ordering::Relaxed) as f64 / frames, r[1].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames])
            .collect();
        tracing::debug!(
            "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0} \
             ({:.1} MB), the runtime changing the mapping {:.0} ({:.1} MB), the guards' lock held {:.0} ({:.1} MB), view \
             memory not read-only by us now (open for writing, absent, an alias) {:.0} ({:.1} MB), memory the guards \
             do not keep (write-watched heaps, windows) {:.0} ({:.1} MB)",
            k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1],
        );
        let c: Vec<u64> = CARD_ORDER.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  done on the card in queue order instead of settling, per frame: title buffer copies whose bytes \
             flights write (on: {}) {:.1} ({:.3} MB; with {:.1} card copies of their bytes into other \
             copies over the destination that the submission refreshes after the copy), {:.1} left to the settle; \
             refreshes over bytes another copy's shaders write (on: {}) {:.1} followed by card \
             copies ({:.3} MB; {:.1} of them of copies not in the card's memory: windows), {:.1} left to the settle \
             (the first ones of each kind are said once, with why); {:.1} steps taken off the plan after the asking \
             (the title wrote their source under the flights' writes: copies, refreshes and fills), \
             and the waits that made {:.1} ms",
            u8::from(copy_late()),
            c[0] as f64 / frames,
            c[1] as f64 / 1e6 / frames,
            c[8] as f64 / frames,
            c[2] as f64 / frames,
            u8::from(refresh_late()),
            c[3] as f64 / frames,
            c[4] as f64 / 1e6 / frames,
            c[9] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / 1e3 / frames,
        );
        let r: Vec<f64> = RECHECK.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  steps taken off the plan after the asking, per frame, by why their source counted as written under \
             the flights' writes (not write-watched / the asking did not cover it / a 64 KiB page of it written \
             since the copy took it): title buffer copies {:.1} / {:.1} / {:.1}, refreshes (by piece) {:.1} / {:.1} / \
             {:.1}, fills {:.1} / {:.1} / {:.1}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
        );
        let f: Vec<u64> = READ_FIRST.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  the first blocked step of those settles, per frame: a fill of upload memory only one host copy's \
             shaders may write {:.1} (a copy on the card behind the flights could take it without the settle), \
             another fill {:.1}, a title buffer copy {:.1}, a read of ours {:.1}, a refresh of a copy over bytes \
             another copy's shaders write {:.1}, a step that may write title memory {:.1}; it read {:.3} MB on \
             average, and met {:.1} MB of declared shader writes",
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames,
            f[3] as f64 / frames,
            f[4] as f64 / frames,
            f[5] as f64 / frames,
            f[6] as f64 / 1e6 / n,
            f[7] as f64 / 1e6 / n,
        );
    }
    {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "the relay per frame: {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if inflight_fetch() {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::debug!(
                "card copies' pieces fetched inside their flights per frame: {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched after their flight (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::debug!(
            "title bytes put in under flights' shader writes per frame: {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}
