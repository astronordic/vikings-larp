//! The order of a submission's copies, worked out before the lock.

use super::*;

/// Whether a refresh of a host copy over bytes another copy's shaders
/// write in a flight (`Step::Refresh`, the settle "a refresh of a copy over
/// bytes another copy's shaders write") is done without settling
/// (with the relay's exact mode).
///
/// The bytes the other copy's shaders write are closed to this copy's
/// refreshes ([`Closed`]: declared as this submission's, with nothing put
/// back from them when it lands), the refresh is done around them, and
/// ahead of the submission's lists the card copies them from that copy into
/// this one, behind the flights (on the same host queue by its order, on
/// the other by a wait, [`meet`]): on the card this copy
/// holds what the flight wrote, as it would after a settle. Where each such
/// byte is written by one other copy's flights and by none of this copy's
/// (in the air or in this submission), in any host copy but one in title
/// memory itself: one in the card's memory (its CPU side keeps what it had
/// there) or a window the card reads where the CPU writes it (in the PC's
/// memory, or mapped from the card's: in one run every such refresh was of a
/// 4 MiB window over 8-64-byte writes of other copies).
///
/// Exact: the copy's bytes there are the writing flight's, as after the
/// settle. Until this submission lands they stay closed, so no refresh puts
/// title memory's older bytes over them while its lists may read them, and
/// later submissions find them as the other copy's writes in the air (a
/// refresh of this copy over them is planned the same way again, or
/// settles; title memory read there waits for this flight). Nothing is put
/// back into title memory from them: the other copy's own flight landed
/// first and put the same bytes there, and a write of the title's CPU
/// there after that flight's fence is not overwritten. When this flight
/// lands the bytes open, title memory having changed there since the copy
/// took it, and the next refresh takes them.
///
/// Not chosen: refreshing around those bytes with no card copy, letting the
/// landing bring them. This submission's lists would read the copy's old
/// bytes there, not the flight's: inexact wherever they read them.
///
/// One run: 0.8 settle a frame began at such a refresh; another: 1.2, none taken
/// to the card while only copies in the card's memory were.
pub(crate) fn refresh_late() -> bool {
    late()
}

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
pub(super) struct CardCopy {
    pub(super) src: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) from: u64,
    pub(super) dst: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) to: u64,
    pub(super) len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
pub(super) enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The submitting thread's plan for the submission it prepares.
    pub(super) static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> = std::cell::RefCell::new(FastMap::default());
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
pub(super) static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
pub(super) static RECHECK: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Clones the host copy named by step `step_idx` of `runs[list]`, only when
/// [`plan_card_order`] actually adds a card-planned copy or refresh for it.
pub(super) fn clone_step_shadow(runs: &[&HostList], list: usize, step_idx: usize) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let deferred = runs.get(list)?.deferred();
    match deferred.copies.get(step_idx)? {
        Step::Refresh(shadow, ..) | Step::Exact(shadow, ..) | Step::GpuWrite(shadow, ..) => Some(shadow.clone()),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CardKind {
    Copy,
    Fill,
    Refresh,
    Read, // HostRead or Exact, neither of which can be planned.
    GpuWrite,
    Run,
}

/// Compact view of a recorded step, shared by the card planner and every
/// flight check. The address identifies a plan entry, never a borrowed Step.
#[derive(Clone, Copy, Debug)]
pub(super) struct CardStep {
    pub(super) list: usize,
    pub(super) step_idx: usize,
    pub(super) at: usize,
    pub(super) kind: CardKind,
    pub(super) from: usize,
    pub(super) to: usize,
    pub(super) src: usize,
    pub(super) shadow_ptr: usize,
}

impl CardStep {
    pub(super) fn of(list: usize, step_idx: usize, step: &Step) -> Option<Self> {
        use std::sync::Arc;
        let item = |kind, from, len, src, shadow_ptr| Self {
            list, step_idx, at: step as *const Step as usize, kind, from, to: from + len, src, shadow_ptr,
        };
        Some(match step {
            &Step::Copy(dst, src, len, _) => item(CardKind::Copy, dst, len, src, 0),
            &Step::Fill(dst, src, len, _) => item(CardKind::Fill, src, len, dst, 0),
            Step::Refresh(shadow, address, len, _) => item(CardKind::Refresh, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            Step::Exact(shadow, address, len, _) => item(CardKind::Read, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            &Step::HostRead(src, len, _) => item(CardKind::Read, src, len, 0, 0),
            Step::GpuWrite(shadow, address, len) => item(CardKind::GpuWrite, *address, *len, 0, Arc::as_ptr(shadow) as usize),
            Step::Run(_) => item(CardKind::Run, 0, 0, 0, 0),
            Step::Host(_) => return None,
        })
    }
}

/// The write-watch asking covers plain refreshes and planned sources.
/// The stale check covers plain and exact refreshes only, in first-seen
/// order because all copies share a finite merge budget.
pub(super) struct RefreshSpan {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) ask: (usize, usize),
    pub(super) stale: (usize, usize),
}

#[derive(Default)]
pub(super) struct SubmitCopies {
    pub(super) items: Vec<CardStep>,
    pub(super) has_run: bool,
    // (list, from, to) for each shadow. Keep disjoint shader writes separate.
    pub(super) gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>>,
    pub(super) written: Vec<(usize, usize)>,
    pub(super) by_copy: Vec<(usize, usize, usize)>,
    pub(super) spans: Vec<RefreshSpan>,
    pub(super) by_shadow: FastMap<usize, usize>,
    // (list occurrence, step index), retaining repeated lists and the
    // insertion point of each list's dynamically generated card writes.
    pub(super) writes: Vec<(usize, usize)>,
}

impl SubmitCopies {
    /// The live flight snapshot comes later. Index every potentially
    /// blocking step even when the previous submission has not landed yet.
    pub(super) fn gather_ahead(&mut self, list: usize, steps: &[Step]) {
        self.gather_items(list, steps);
        self.gather_spans(list, steps);
    }

    pub(super) fn span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut RefreshSpan {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let index = self.by_shadow.entry(key).or_insert_with(|| {
            self.spans.push(RefreshSpan {
                shadow: shadow.clone(),
                ask: (usize::MAX, 0),
                stale: (usize::MAX, 0),
            });
            self.spans.len() - 1
        });
        &mut self.spans[*index]
    }

    /// A list's steps: what the line's snapshot makes worth checking
    /// ([`SubmitCopies::gather_items`]), and its refresh spans and shader
    /// writes ([`SubmitCopies::gather_spans`]).
    pub(super) fn gather(&mut self, list: usize, steps: &[Step]) {
        if !self.written.is_empty() {
            self.gather_items(list, steps);
        }
        self.gather_spans(list, steps);
    }

    /// The steps checked against the flights' writes. Needs the line's
    /// snapshot ([`SubmitCopies::snapshot`]): under the submission lock.
    pub(super) fn gather_items(&mut self, list: usize, steps: &[Step]) {
        for (i, step) in steps.iter().enumerate() {
            if let Some(item) = CardStep::of(list, i, step) {
                match item.kind {
                    CardKind::Run => self.has_run = true,
                    CardKind::GpuWrite => {
                        self.gpu_writes.entry(item.shadow_ptr).or_default().push((list, item.from, item.to));
                    }
                    _ => {}
                }
                self.items.push(item);
            }
        }
    }

    /// The refresh spans per host copy, in first-seen order, and the
    /// shader writes, of a list's steps: nothing but the closed recording
    /// is read, so this needs no lock of the host's
    /// (`LARP_HOST_OFFLOCK_PREP`).
    pub(super) fn gather_spans(&mut self, list: usize, steps: &[Step]) {
        self.gather_spans_from(list, steps, 0);
    }

    pub(super) fn gather_spans_from(&mut self, list: usize, steps: &[Step], from: usize) {
        for (i, step) in steps.iter().enumerate().skip(from) {
            match step {
                Step::Refresh(shadow, a, len, _) | Step::Exact(shadow, a, len, _) => {
                    let span = self.span(shadow);
                    let b = *a + *len;
                    span.stale = (span.stale.0.min(*a), span.stale.1.max(b));
                    if matches!(step, Step::Refresh(..)) {
                        span.ask = (span.ask.0.min(*a), span.ask.1.max(b));
                    }
                }
                Step::GpuWrite(..) => self.writes.push((list, i)),
                _ => {}
            }
        }
    }

    /// [`SubmitCopies::gather_spans`] from the summary the list's close made
    /// ([`SpanPrep`]) and the steps appended since. False, with nothing
    /// gathered, if the summary is not of these steps (the caller scans
    /// them all).
    pub(super) fn gather_spans_prepped(&mut self, list: usize, steps: &[Step], prep: &SpanPrep) -> bool {
        let Some(closed) = prep.closed_len.filter(|&n| n <= steps.len()) else {
            return false;
        };
        let named = |index: usize| match steps.get(index) {
            Some(Step::Refresh(shadow, ..) | Step::Exact(shadow, ..)) => Some(shadow),
            _ => None,
        };
        if prep.spans.iter().any(|&(index, ..)| named(index).is_none())
            || prep.writes.iter().any(|&i| !matches!(steps.get(i), Some(Step::GpuWrite(..))))
        {
            debug_assert!(false, "a closed list's span summary names steps it does not have");
            return false;
        }
        for &(index, ask, stale) in &prep.spans {
            let Some(shadow) = named(index) else { continue };
            let span = self.span(shadow);
            span.stale = (span.stale.0.min(stale.0), span.stale.1.max(stale.1));
            span.ask = (span.ask.0.min(ask.0), span.ask.1.max(ask.1));
        }
        self.writes.extend(prep.writes.iter().map(|&i| (list, i)));
        self.gather_spans_from(list, steps, closed);
        true
    }

    pub(super) fn reset(&mut self) {
        self.items.clear();
        self.has_run = false;
        self.gpu_writes.reuse();
        self.written.clear();
        self.by_copy.clear();
        self.spans.clear();
        self.by_shadow.reuse();
        self.writes.clear();
    }

    pub(super) fn snapshot(&mut self, line: &Line) {
        self.written.clone_from(&line.written);
        self.by_copy.clone_from(&line.by_copy);
    }
}

/// Immutable part of a detached submission, in execution order. The
/// translator owns the detached recordings while building this. Step
/// addresses stay valid until those recordings are recycled. No flight
/// snapshot, title memory read, or card planning is done on that thread.
pub(crate) struct Prepared(pub(super) SubmitCopies, pub(super) Box<PreparedSteps>);

#[derive(Default)]
pub(super) struct PreparedSteps {
    pub(super) refreshes: RefreshPlan<Gathered>,
    pub(super) declared: Vec<Declared>,
    pub(super) compares: Vec<Declared>,
    pub(super) weight: u64,
    pub(super) runs: Vec<PreparedRun>,
}

pub(super) struct PreparedRun {
    // No recording can be newly parked after detach. Repeated lists
    // still consult live state at every occurrence.
    pub(super) parked: bool,
    // A detached recording cannot acquire new fills or buffer uses.
    // Keep the actual fills and open-object uploads on the submitter.
    pub(super) refresh_only_end: Option<bool>,
    pub(super) open_uses: bool,
    pub(super) released: bool,
}

/// Replay the same Batch removals at the original step boundaries. Index
/// writes by occurrence, not Step address (a recording may run twice).
/// A Copy or Run flushes all remaining copies, including an empty batch.
pub(super) struct RefreshPlan<T> {
    pub(super) writes: std::collections::VecDeque<(usize, T)>,
    pub(super) flushes: std::collections::VecDeque<Vec<T>>,
    pub(super) next_write: usize,
}

impl<T> Default for RefreshPlan<T> {
    fn default() -> Self {
        Self { writes: Default::default(), flushes: Default::default(), next_write: 0 }
    }
}

impl<T> RefreshPlan<T> {
    pub(super) fn record_write(&mut self, pending: Option<T>) {
        if let Some(value) = pending {
            self.writes.push_back((self.next_write, value));
        }
        self.next_write += 1;
    }

    pub(super) fn finish(&mut self, remaining: Vec<T>) {
        self.next_write = 0;
        self.flushes.push_back(remaining);
    }

    pub(super) fn before_write(&mut self) -> Option<T> {
        let i = self.next_write;
        self.next_write += 1;
        self.writes.pop_front_if(|(index, _)| *index == i).map(|(_, value)| value)
    }

    pub(super) fn next_flush(&mut self) -> Vec<T> {
        self.flushes.pop_front().expect("one refresh batch per title write and a final flush")
    }
}

impl PreparedSteps {
    pub(super) fn record(&mut self, deferred: &Deferred, parked: bool, released: bool, batch: &mut Batch, by_shadow: &mut FastMap<usize, usize>) {
        let steps = &deferred.copies;
        self.weight += 1 + steps.len() as u64;
        let mut only_refreshes = true;
        for step in steps {
            match step {
                Step::Refresh(shadow, a, len, ask) => {
                    batch.add(shadow, *a, *len, *ask);
                    continue;
                }
                Step::Exact(shadow, a, len, ask) => {
                    batch.add_exact(shadow, *a, *len, *ask);
                    continue;
                }
                Step::GpuWrite(shadow, a, len) => {
                    self.refreshes.record_write(batch.remove(shadow));
                    push_declared_range(
                        &mut self.declared, by_shadow, std::sync::Arc::as_ptr(shadow) as usize,
                        || shadow.clone(), (*a, *a + *len),
                    );
                }
                Step::Copy(..) | Step::Run(_) => {
                    self.refreshes.flushes.push_back(std::mem::take(&mut batch.refreshes));
                    batch.index.reuse();
                }
                _ => {}
            }
            if let Step::Copy(_, _, len, _) | Step::Fill(_, _, len, _) = step {
                self.weight += (len >> 16) as u64;
            }
            only_refreshes = false;
        }
        self.runs.push(PreparedRun {
            parked,
            refresh_only_end: (only_refreshes && deferred.at_close.is_empty()).then_some(deferred.ends_at_write),
            open_uses: !deferred.open_uses.is_empty(),
            released,
        });
    }
}

// Reuse the large step and span arrays across the producer/consumer handoff.
// Keep enough for one split call even after a burst fills the submission line.
pub(super) static PREP_SPARES: Mutex<Vec<SubmitCopies>> = Mutex::new(Vec::new());

impl Prepared {
    pub(crate) fn detached(lists: &[crate::list::Detached], order: &[usize]) -> Self {
        let spare = PREP_SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut copies = spare.unwrap_or_default();
        let mut steps = Box::<PreparedSteps>::default();
        let mut batch = Batch::default();
        let mut by_shadow = FastMap::default();
        steps.runs.reserve(order.len());
        let check_parked = lists.len() == order.len() && PENDING_CLOSES.load(Ordering::Relaxed) != 0;
        for (i, &index) in order.iter().enumerate() {
            let host = lists[index].host();
            let parked = check_parked && host.pending_close();
            let released = host.released();
            let deferred = host.deferred();
            copies.gather_ahead(i, &deferred.copies);
            steps.record(&deferred, parked, released, &mut batch, &mut by_shadow);
        }
        steps.compares = compare_ranges(&steps.declared);
        steps.refreshes.finish(batch.refreshes);
        Self(copies, steps)
    }
}

impl Drop for Prepared {
    fn drop(&mut self) {
        self.0.reset();
        let mut spares = PREP_SPARES.lock().unwrap_or_else(|e| e.into_inner());
        if spares.len() < sendprep::MAX_PARTS {
            spares.push(std::mem::take(&mut self.0));
        }
    }
}

/// Snapshot the flights once for planning and the initial block check.
/// Only the relay can change the line under the submission lock, by
/// landing writes. Wait predicates and post-watch checks use the live line.
pub(super) fn prepare_copies(runs: &[&HostList], late: bool, copies: &mut SubmitCopies, spans_gathered: bool, prepared: bool) {
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().reuse());
    let planning = late && (copy_late() || refresh_late() || fill_late());
    let mut owners = FastMap::default();
    if late {
        let line = line();
        copies.snapshot(&line);
        if planning && !copies.written.is_empty() {
            for item in &line.line {
                if let Late::Run(flight) = item {
                    // Closed ranges count as the copy's they came from.
                    for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                        owners.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| shadow.clone());
                    }
                }
            }
        }
    }
    if !prepared {
        for (i, list) in runs.iter().enumerate() {
            if spans_gathered {
                if copies.written.is_empty() {
                    break;
                }
                copies.gather_items(i, &list.deferred().copies);
            } else {
                copies.gather(i, &list.deferred().copies);
            }
        }
    }
    if planning && !copies.written.is_empty() && !copies.has_run && !copies.items.is_empty() {
        plan_card_order(runs, copies, &owners);
    }
}

/// `LARP_HOST_OFFLOCK_PREP` (default on): the refresh spans and shader
/// writes of a submission's lists, gathered before the submission lock is
/// taken, from each list's close-time summary ([`SpanPrep`]) where it has
/// one. Their steps are the closed recordings' alone: no flight, line or
/// host queue state is read, so nothing the lock guards is planned here.
/// Ported in spirit from larp-more-better v0.6.3 `RefreshPrep` /
/// `collect_watch_ranges` (GPL-3.0-or-later).
pub(super) fn gather_spans_offlock(runs: &[&HostList], copies: &mut SubmitCopies) {
    let _zone = larp_tracy::zone!("submit: spans before the lock");
    for (i, list) in runs.iter().enumerate() {
        let deferred = list.deferred();
        if !deferred.span_prep.as_deref().is_some_and(|prep| copies.gather_spans_prepped(i, &deferred.copies, prep)) {
            copies.gather_spans(i, &deferred.copies);
        }
    }
}

/// Lists with fewer steps than this are scanned at submission: cheaper than
/// a summary at their close.
pub(super) const CLOSE_PREP_MIN_STEPS: usize = 16;

/// What a list's close found of its steps' refreshes and shader writes, for
/// its submission's spans ([`SubmitCopies::gather_spans_prepped`];
/// `LARP_HOST_OFFLOCK_PREP`). Steps are only appended until the list is
/// reset (which clears this), so steps appended after the close are
/// scanned at submission on their own.
#[derive(Default)]
pub(super) struct SpanPrep {
    /// The steps the summary is of; `None`: none made.
    pub(super) closed_len: Option<usize>,
    /// Per host copy, in first-seen order: its first refresh's step index,
    /// its asked span (plain refreshes) and its stale span (plain and exact
    /// refreshes), (address, end).
    pub(super) spans: Vec<(usize, (usize, usize), (usize, usize))>,
    /// `spans`' entries by host copy, while the summary is made.
    pub(super) by_copy: FastMap<usize, usize>,
    /// The step indices of shader writes.
    pub(super) writes: Vec<usize>,
}

impl SpanPrep {
    pub(super) fn close(&mut self, steps: &[Step]) {
        if steps.len() < CLOSE_PREP_MIN_STEPS {
            self.clear();
            return;
        }
        if self.closed_len == Some(steps.len()) {
            return;
        }
        self.clear();
        for (i, step) in steps.iter().enumerate() {
            match step {
                Step::Refresh(shadow, a, len, _) | Step::Exact(shadow, a, len, _) => {
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let at = match self.by_copy.get(&key) {
                        Some(&at) => at,
                        None => {
                            self.spans.push((i, (usize::MAX, 0), (usize::MAX, 0)));
                            self.by_copy.insert(key, self.spans.len() - 1);
                            self.spans.len() - 1
                        }
                    };
                    let (_, ask, stale) = &mut self.spans[at];
                    let b = *a + *len;
                    *stale = (stale.0.min(*a), stale.1.max(b));
                    if matches!(step, Step::Refresh(..)) {
                        *ask = (ask.0.min(*a), ask.1.max(b));
                    }
                }
                Step::GpuWrite(..) => self.writes.push(i),
                _ => {}
            }
        }
        self.by_copy.reuse();
        self.closed_len = Some(steps.len());
    }

    pub(super) fn clear(&mut self) {
        self.closed_len = None;
        self.spans.clear();
        self.by_copy.reuse();
        self.writes.clear();
    }
}

/// Repeated lists share one step address and one upload destination. If
/// any occurrence needs the CPU, wait before the first one. Under the
/// submission lock the relay can only remove outstanding writes.
pub(super) fn plan_cpu_fill(plan: &mut FastMap<usize, Planned>, step: &CardStep) {
    let entry = plan.entry(step.at).or_insert(Planned::Wait(step.list, step.from, step.to));
    if let Planned::Fill(.., first, from, to) = *entry {
        *entry = Planned::Wait(first, from, to);
    }
}

/// Which steps the card can do in queue order instead of settling the flights.
pub(super) fn plan_card_order(
    runs: &[&HostList],
    copies: &SubmitCopies,
    owners: &FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
) {
    let _zone = larp_tracy::zone!("plan_card_order");
    use std::sync::Arc;
    let SubmitCopies { items, written, by_copy, gpu_writes, .. } = copies;
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    if fill_late() {
        let met = items.iter().filter(|t| t.kind == CardKind::Fill && any_written(t.from, t.to)).count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    let mut plan = PLANNED.take();
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            CardKind::Fill if fill_late() => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    // Preserve an earlier CPU wait or the first list index
                    // in case recheck_plan moves this fill back to the CPU.
                    plan.entry(t.at).or_insert(Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan_cpu_fill(&mut plan, t);
                }
            }
            CardKind::Copy if copy_late() && card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == CardKind::Copy && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, u.shadow_ptr) {
                            (CardKind::Refresh | CardKind::GpuWrite, c_ptr) if c_ptr != 0 && c_ptr == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (CardKind::Fill, _) if m < n && !(fill_late() && any_written(u.from, u.to)) => {}
                            (CardKind::Refresh | CardKind::Read, _) if m < n => {}
                            (CardKind::Refresh, c_ptr) if c_ptr != 0 => {
                                if c_ptr == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == c_ptr) {
                                    continue;
                                }
                                let Some(c) = clone_step_shadow(runs, u.list, u.step_idx) else {
                                    return Err("another step of the submission touches its destination");
                                };
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(&c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c, a, b));
                            }
                            (CardKind::GpuWrite, _) => return Err("another copy's shaders write its destination in this submission"),
                            (CardKind::Copy, _) => return Err("another title buffer copy writes its destination"),
                            (CardKind::Fill, _) => return Err("a fill after it reads its destination"),
                            (CardKind::Read, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0))).collect();
                    if tos.iter().any(|&to| to == key(&source) || reads.contains(&to)) || writes.contains(&key(&source)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(runs[t.list], dst, src, len, by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            CardKind::Refresh if refresh_late() && card => {
                if t.shadow_ptr == 0 {
                    continue;
                }
                let (from, to) = (t.from, t.to);
                let mine = t.shadow_ptr;
                if !touches_other(written, by_copy, mine, from, to) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, t.list, t.step_idx) else {
                    continue;
                };
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.get(&o).cloned().ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(&copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(&copy, from, to, by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.set(plan);
}

pub(super) type FillWaits = FastMap<usize, smallvec::SmallVec<[(usize, usize); 2]>>;

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
pub(super) fn recheck_plan(waits: &mut FillWaits) -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them (`kind`: 0 a copy, 1 a
    // refresh, 2 a fill; counted in `RECHECK`).
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize, kind: usize| -> bool {
        let Some(why) = w.stale_why(a, n) else {
            return false;
        };
        RECHECK[kind * 3 + why].fetch_add(1, Ordering::Relaxed);
        true
    };
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut converted = 0;
        // Collect per-list waits in the same pass. A stale fill keeps
        // its step key, so it does not require a new blocking snapshot.
        p.retain(|_, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len, 0),
            Planned::Fill(shadow, _, _, _, list, from, to) => {
                if stale(shadow, *from, *to - *from, 2) {
                    waits.entry(*list).or_default().push((*from, *to));
                    *planned = Planned::Wait(*list, *from, *to);
                    converted += 1;
                }
                true
            }
            // Count every stale piece, even after the first.
            Planned::Refresh(pieces) => !pieces.iter().fold(false, |any, (w, a, b)| stale(w, *a, b - a, 1) || any),
            Planned::Wait(list, from, to) => {
                waits.entry(*list).or_default().push((*from, *to));
                true
            }
        });
        let dropped = before - p.len() + converted;
        CARD_ORDER[6].fetch_add(dropped as u64, Ordering::Relaxed);
        before > p.len()
    })
}
