//! Split a large immediate title submission at dependency-closed list
//! boundaries so the GPU can run one group while the CPU prepares the next.
//! Each group uses the normal late flight path. The title queue and host
//! submission locks keep the groups ordered across concurrent calls.
//!
//! A cut must keep unknown title writes and setup syncs in the first group.
//! Later preparations must neither change what an earlier preparation
//! reads nor consume writes produced by an earlier group's flight. Duplicate
//! title lists use the original batch so they share their detached recording.
//!
//! `LARP_SEND_AS_PREPARED` defaults to live. Set it to `0` or `off` to disable
//! splitting, or `report` to time proposed cuts in a single submission.
//! `LARP_SEND_AS_PREPARED_PARTS` allows two to four groups. The default three
//! target a quarter, a quarter and a half of the batch's preparation weight;
//! four send an eighth first so the queue starts on a call sooner.
//! `LARP_SEND_AS_PREPARED_MAX_INFLIGHT` keeps batches whole at the given number
//! of outstanding queue signals. Defaults to `1` so busy GPU queues stay whole
//! instead of fragmenting into tiny submissions; set `0` to opt into
//! depth-independent splitting on busy queues.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed}};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::object::This;

const OFF: u8 = 0;
const REPORT: u8 = 1;
const LIVE: u8 = 2;

/// A call below this weight (steps and 64 KiB units of bytes) is not split
/// (`LARP_SEND_AS_PREPARED_MIN_WEIGHT`). Defaults to [`DEFAULT_MIN_WEIGHT`]
/// on every CPU (before, 512 on <=16T and 256 above). [`cut_bounds_with`]
/// keeps the lower threshold from sending slivers on their own.
fn min_weight() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_min_weight(std::env::var("LARP_SEND_AS_PREPARED_MIN_WEIGHT").ok().as_deref()))
}

/// Open-world Series X 4K A/B: 128 cut `prep_other` hitches by 87-89%
/// against 256/512, with no extra `thin_wait`.
const DEFAULT_MIN_WEIGHT: u64 = 128;

fn parse_min_weight(asked: Option<&str>) -> u64 {
    asked.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_MIN_WEIGHT)
}

/// Avoid a submission for a handful of steps while allowing early cuts
/// even when the rest of the call is much heavier.
const MIN_SLIVER_WEIGHT: u64 = 8;

const DEFAULT_MAX_INFLIGHT: u64 = 1;

fn split_max_inflight() -> u64 {
    static MAX: OnceLock<u64> = OnceLock::new();
    *MAX.get_or_init(|| {
        parse_max_inflight(std::env::var("LARP_SEND_AS_PREPARED_MAX_INFLIGHT").ok().as_deref())
    })
}

fn parse_max_inflight(asked: Option<&str>) -> u64 {
    asked.and_then(|v| v.trim().parse().ok()).unwrap_or(DEFAULT_MAX_INFLIGHT)
}

// Queue depth is a scheduling hint only. Completion can overtake our
// snapshot of the last signal. Avoid a fence query when the gate is off
// or even an entirely outstanding queue would be shallow.
fn should_split(sent: u64, max_inflight: u64, completed: impl FnOnce() -> u64) -> bool {
    max_inflight == 0 || sent < max_inflight || sent.saturating_sub(completed()) < max_inflight
}

/// Submit-ahead already limits splitting under CPU backlog. Prelude and
/// value-write marks can put one short flight several signals ahead of
/// completion. That distance says nothing about how much prep it can hide.
fn queue_ready(host: &super::Host, queue: usize) -> bool {
    let limit = split_max_inflight();
    if limit == 0 {
        return true;
    }
    let sent = host.signalled[queue].load(Acquire);
    let ready = should_split(sent, limit, || host.completed_through(queue, sent));
    if !ready {
        add(BUSY, 1);
    }
    ready
}

/// Boundaries looked at and found not closed, at most, in one call.
const MAX_TRIES: usize = 4;

/// The switch's value, read once.
fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = match std::env::var("LARP_SEND_AS_PREPARED").unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "0" | "off" => OFF,
            "report" => REPORT,
            _ => LIVE,
        };
        if m != OFF {
            FIRST_FRAME.store(crate::frame::current(), Relaxed);
            tracing::info!(
                mode = name(m),
                parts = parts(),
                min_weight = min_weight(),
                max_inflight = split_max_inflight(),
                "send as prepared: {}",
                if m == REPORT {
                    "groups planned and timed, behaviour unchanged"
                } else {
                    "each group of a submission goes to the queue once prepared"
                }
            );
        }
        m
    })
}

fn name(m: u8) -> &'static str {
    match m {
        REPORT => "report",
        LIVE => "1",
        _ => "off",
    }
}

/// `LARP_SEND_AS_PREPARED_PARTS`: the most groups a call is split into,
/// 2 to [`MAX_PARTS`]. Defaults to 2 on <=12T CPUs (cuts extra
/// ExecuteCommandLists overhead while still overlapping GPU work) and 3 on
/// >12T CPUs. Each further part halves the first group's target weight.
fn parts() -> usize {
    static PARTS: OnceLock<usize> = OnceLock::new();
    *PARTS.get_or_init(|| {
        let default = if crate::host::effective_frame_threads() <= 12 {
            2usize
        } else {
            3usize
        };
        std::env::var("LARP_SEND_AS_PREPARED_PARTS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
            .clamp(2, MAX_PARTS)
    })
}

/// The cut targets are halvings of the call's weight from the end, so a
/// fourth group already starts after an eighth of it.
pub(super) const MAX_PARTS: usize = 4;

// The counters, since the start.
const CALLS: usize = 0;
const SMALL: usize = 1;
const SPLIT: usize = 2;
const GROUPS: usize = 3;
const EARLY: usize = 4;
const ADVANCE_US: usize = 5;
const SUBMITS: usize = 6;
const OUTSIDE_US: usize = 7;
const PLAN_US: usize = 8;
// Cut-offs: a boundary where a cut was due and could not be made, by the
// first reason found (in this order).
const CUT_TWICE: usize = 9;
const CUT_RUN: usize = 10;
const CUT_TITLE_WRITE: usize = 11;
const CUT_READ_REFRESH: usize = 12;
const CUT_READ_FILL: usize = 13;
const CUT_READ_HOST: usize = 14;
const CUT_READ_COPY: usize = 15;
const MISSED: usize = 16;
const LATER_BLOCKED: usize = 17;
const UNMATCHED: usize = 18;
const ORDER_BAD: usize = 19;
const DEP_UNSENT: usize = 20;
/// Otherwise splittable calls kept whole for a texture readback.
const CUT_READBACK: usize = 21;
const BUSY: usize = 22;
const PREPARED_SPLITS: usize = 23;
const N: usize = 24;

static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static FIRST_FRAME: AtomicU64 = AtomicU64::new(0);

fn add(i: usize, n: u64) {
    TOTAL[i].fetch_add(n, Relaxed);
}

/// Says a must-be-zero event, the first few times.
fn said(counter: &str, what: std::fmt::Arguments) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 40 {
        tracing::warn!("send as prepared (LARP_SEND_AS_PREPARED={}): {counter}: {what}", name(mode()));
    }
}

#[cfg(feature = "diagnostics")]
fn reason_name(r: usize) -> &'static str {
    match r {
        CUT_TWICE => "a list named twice",
        CUT_RUN => "a later list may write unknown title memory or order the submission across queues",
        CUT_TITLE_WRITE => "a later preparation writes what an earlier list reads",
        CUT_READ_REFRESH => "a later refresh of another copy over what an earlier list's shaders write",
        CUT_READ_FILL => "a later fill reads what an earlier list writes",
        CUT_READ_HOST => "a later read on the CPU of what an earlier list writes",
        CUT_READ_COPY => "a later title buffer copy touches what an earlier list writes",
        _ => "?",
    }
}

// Read kinds of a list's steps.
const K_REFRESH: u8 = 0;
const K_FILL: u8 = 1;
const K_HOST: u8 = 2;
const K_COPY: u8 = 3;

/// What a title list's host lists do at submission, as the checks need it.
#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere.
    run: bool,
    /// What its steps read: (copy for a refresh, else 0; from; to; kind).
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: shaders' declared
    /// writes, read-backs, card copies (owner, from, to; owner 0 matches
    /// every copy).
    writes: Vec<(usize, usize, usize)>,
    /// Title memory its buffer copies write (from, to).
    title_writes: Vec<(usize, usize)>,
}

/// Resource keys only, collected across all title lists in the call.
type TextureWrites = smallvec::SmallVec<[usize; 32]>;

/// The summary of `hosts` (one title list's host lists). With `line` (the
/// flights' writes in the air, joined, and by copy), what planning may take
/// to the card is counted among the writes: copies that meet the flights'
/// writes, and the bytes other copies' flights write under a refresh (a
/// refresh followed by card copies closes them as that copy's writes).
fn summary<'a>(
    s: &mut Summary,
    hosts: impl IntoIterator<Item = &'a super::HostList>,
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
    textures: &mut TextureWrites,
) {
    use super::Step;
    for h in hosts {
        let d = h.deferred();
        // HostList::wrote would lock again and clone every host texture.
        textures.extend(d.wrote.keys().copied());
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_COPY));
                    s.reads.push((0, dst, dst + len, K_COPY));
                    s.title_writes.push((dst, dst + len));
                    // A copy may move to the card when it meets a flight.
                    s.writes.push((0, dst, dst + len));
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_FILL));
                }
                &Step::HostRead(src, len, _) => s.reads.push((0, src, src + len, K_HOST)),
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, *address + *len);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, from, to, K_REFRESH));
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        // This may update a GPU-visible copy during
                        // preparation, ahead of every list in the group.
                        s.title_writes.push((from, to));
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            s.writes.push((o, a.max(from), b.min(to)));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, *address, *address + *len));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        s.writes.extend(d.writes.iter().map(|&(at, _, len)| (0, at, at.saturating_add(len))));
        for &(_, at, rows) in d.backs.iter() {
            s.writes.push((0, at, at.saturating_add(rows.span())));
        }
    }
}

/// The prefix's writes and reads, joined, for the checks of what follows.
#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
}

impl Prefix {
    fn take(&mut self, summaries: &[Summary], need_reads: bool) {
        let writes = || summaries.iter().flat_map(|s| s.writes.iter().copied());
        super::join_ranges(&mut self.written, writes().map(|(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, writes());
        if need_reads {
            super::join_ranges(
                &mut self.read,
                summaries.iter().flat_map(|s| s.reads.iter().map(|&(_, a, b, _)| (a, b))),
            );
        }
    }
}

/// Whether `copy`'s refresh of `[from, to)` meets a write of another copy
/// (owner 0, a read-back or a card copy of unknown copy, is another to every
/// copy: a copy is never at address 0).
fn meets_other(p: &Prefix, copy: usize, from: usize, to: usize) -> bool {
    super::touches_other(&p.written, &p.by_copy, copy, from, to)
}

/// Why `rest` is not closed against the prefix `p`, if it is not.
fn rest_reason(p: &Prefix, rest: &[Summary]) -> Option<usize> {
    if rest.iter().any(|s| s.run) {
        return Some(CUT_RUN);
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return Some(CUT_TITLE_WRITE);
    }
    if p.written.is_empty() {
        return None;
    }
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            let hit = match kind {
                K_REFRESH => meets_other(p, copy, a, b),
                _ => super::touches(&p.written, a, b),
            };
            if hit {
                return Some(match kind {
                    K_REFRESH => CUT_READ_REFRESH,
                    K_FILL => CUT_READ_FILL,
                    K_HOST => CUT_READ_HOST,
                    _ => CUT_READ_COPY,
                });
            }
        }
    }
    None
}

#[derive(Debug, PartialEq, Eq)]
enum Cuts {
    /// No usable cut. Leave the original submission path alone.
    Fallback,
    /// A readback vetoed a usable cut. Submit once under the planning lock.
    Whole,
    /// Title-list boundaries [0, .., n].
    Split(Vec<usize>),
}

struct Plan {
    cuts: Cuts,
    hosts: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    summaries: Vec<Summary>,
}

#[derive(Default)]
struct PlanScratch {
    seen: super::FastSet<This>,
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    prefix: Prefix,
    sums: Vec<Summary>,
}

impl PlanScratch {
    fn clear(&mut self) {
        use super::Reuse;
        self.seen.reuse();
        self.written.reuse();
        self.by_copy.reuse();
        self.prefix.written.reuse();
        self.prefix.by_copy.reuse();
        self.prefix.read.reuse();
        // Keep per-list buffers warm, bounded in aggregate per planning thread.
        let mut budget = super::KEEP_BYTES;
        self.sums.retain_mut(|s| {
            let bytes = s.reads.capacity() * std::mem::size_of::<(usize, usize, usize, u8)>()
                + s.writes.capacity() * std::mem::size_of::<(usize, usize, usize)>()
                + s.title_writes.capacity() * std::mem::size_of::<(usize, usize)>();
            if bytes > budget {
                return false;
            }
            budget -= bytes;
            s.weight = 0;
            s.run = false;
            s.reads.clear();
            s.writes.clear();
            s.title_writes.clear();
            true
        });
        if self.sums.capacity() * std::mem::size_of::<Summary>() > super::KEEP_BYTES {
            self.sums = Vec::new();
        }
    }
}

/// Stop inspecting deferred steps as soon as a split could pay off.
fn quick_weight<'a>(hosts: impl Iterator<Item = &'a super::HostList>, threshold: u64) -> u64 {
    use super::Step;
    let mut total = 0u64;
    for h in hosts {
        let d = h.deferred();
        total += 1 + d.copies.len() as u64;
        if total >= threshold {
            return total;
        }
        for step in &d.copies {
            match step {
                &Step::Copy(_, _, len, _) | &Step::Fill(_, _, len, _) => {
                    total += (len >> 16) as u64;
                    if total >= threshold {
                        return total;
                    }
                }
                _ => {}
            }
        }
    }
    total
}

/// Plans the cuts of `lists` (the call's lists that run at once).
#[cfg(test)]
fn plan(lists: &[This]) -> Plan {
    plan_with(lists, min_weight())
}

fn plan_with(lists: &[This], threshold: u64) -> Plan {
    with_scratch(|scratch| plan_in(lists, threshold, scratch))
}

fn with_scratch(make: impl FnOnce(&mut PlanScratch) -> Plan) -> Plan {
    thread_local! {
        static SCRATCH: RefCell<PlanScratch> = RefCell::new(PlanScratch::default());
    }
    let mut scratch = SCRATCH.take();
    let plan = make(&mut scratch);
    scratch.clear();
    SCRATCH.set(scratch);
    plan
}

fn plan_in(lists: &[This], threshold: u64, scratch: &mut PlanScratch) -> Plan {
    let seen = &mut scratch.seen;
    if lists.iter().copied().filter(|list| !list.is_null()).any(|list| !seen.insert(list)) {
        add(CUT_TWICE, 1);
        return Plan {
            cuts: Cuts::Fallback,
            hosts: Vec::new(),
            #[cfg(feature = "diagnostics")]
            summaries: Vec::new(),
        };
    }
    let hosts: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    let counts = hosts.iter().map(Vec::len).collect();
    plan_hosts(counts, threshold, scratch, |i, _| {
        (hosts[i].iter().copied(), crate::list::has_setup_sync(lists[i]))
    })
}

/// Both submission paths use the same flight snapshot, dependency checks
/// and readback veto. The caller holds Host::submitted throughout.
fn plan_hosts<'a, I: Iterator<Item = &'a super::HostList>>(
    counts: Vec<usize>,
    threshold: u64,
    scratch: &mut PlanScratch,
    mut group: impl FnMut(usize, usize) -> (I, bool),
) -> Plan {
    let PlanScratch { written, by_copy, prefix, sums, .. } = scratch;
    {
        let line = super::line();
        written.extend_from_slice(&line.written);
        by_copy.extend_from_slice(&line.by_copy);
    }
    let mut textures = TextureWrites::new();
    if sums.len() < counts.len() {
        sums.resize_with(counts.len(), Summary::default);
    }
    for (i, &count) in counts.iter().enumerate() {
        let (hosts, syncs) = group(i, count);
        summary(&mut sums[i], hosts, Some((written, by_copy)), &mut textures);
        // Keep setup syncs in the first group because they order the whole
        // submission behind earlier work on the other queue.
        sums[i].run |= syncs;
    }
    // Check at the last planning step under host.submitted, after releasing
    // line and every deferred lock. Never hold the registry across submit.
    let cuts = cut_bounds_in(&sums[..counts.len()], parts(), threshold, prefix, || {
        crate::copyback::buffers::will_copy(&textures)
    });
    Plan {
        cuts,
        hosts: counts,
        #[cfg(feature = "diagnostics")]
        summaries: std::mem::take(sums),
    }
}

#[cfg(test)]
fn cut_bounds(sums: &[Summary], groups: usize) -> Vec<usize> {
    match cut_bounds_with(sums, groups, 256, || false) {
        Cuts::Split(bounds) => bounds,
        Cuts::Fallback => vec![0, sums.len()],
        Cuts::Whole => unreachable!(),
    }
}

#[cfg(test)]
fn cut_bounds_with(sums: &[Summary], groups: usize, threshold: u64, will_copy: impl FnOnce() -> bool) -> Cuts {
    cut_bounds_in(sums, groups, threshold, &mut Prefix::default(), will_copy)
}

fn cut_bounds_in(
    sums: &[Summary],
    groups: usize,
    threshold: u64,
    prefix: &mut Prefix,
    will_copy: impl FnOnce() -> bool,
) -> Cuts {
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < threshold {
        add(SMALL, 1);
        return Cuts::Fallback;
    }
    // Only a later title write can conflict with a prefix read. Once the
    // last such writer enters the prefix, no later cut needs this index.
    let last_writer = sums.iter().rposition(|s| !s.title_writes.is_empty()).unwrap_or(0);
    let mut covered = 0;
    let (bounds, missed) = group_bounds(sums.iter().map(|s| s.weight), total, groups, |j| {
        prefix.take(&sums[covered..j], j <= last_writer);
        covered = j;
        if let Some(why) = rest_reason(prefix, &sums[j..]) {
            add(why, 1);
            return false;
        }
        true
    });
    add(MISSED, missed as u64);
    // CUWF #1048: the title reads exposure targets without waiting. Keep
    // their copies behind the whole call, as with send-as-prepared off.
    if bounds.len() == 2 {
        return Cuts::Fallback;
    }
    if will_copy() {
        add(CUT_READBACK, 1);
        return Cuts::Whole;
    }
    Cuts::Split(bounds)
}

/// The translator can predict the weight targets. Only the submitter can
/// accept them, after checking both sides against the current flights.
fn group_bounds(
    weights: impl ExactSizeIterator<Item = u64>,
    total: u64,
    groups: usize,
    mut closed: impl FnMut(usize) -> bool,
) -> (Vec<usize>, usize) {
    let n = weights.len();
    // The remaining cut count is also the shift for the next target: an
    // eighth, a quarter then a half for four groups, a quarter then a half
    // for three, just half for two.
    let mut remaining = groups - 1;
    let mut bounds = Vec::with_capacity(groups + 1);
    bounds.push(0);
    let mut weight = 0u64;
    let mut tries = 0;
    let mut cut_at = 0u64;
    for (j, next) in (1..n).zip(weights) {
        weight += next;
        if remaining == 0 {
            break;
        }
        if weight < total >> remaining {
            continue;
        }
        // A later cut would leave an even smaller tail.
        if total - weight < MIN_SLIVER_WEIGHT {
            break;
        }
        // The group since the last cut is a sliver: grow it first.
        if weight - cut_at < MIN_SLIVER_WEIGHT {
            continue;
        }
        if closed(j) {
            bounds.push(j);
            cut_at = weight;
            while remaining != 0 && weight >= total >> remaining {
                remaining -= 1;
            }
        } else {
            // Each look scans what follows: a few, then the rest goes
            // as one group.
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    (bounds, remaining)
}

/// The call this thread is sending, for the hooks in `Host::submit`.
struct Call {
    mode: u8,
    #[cfg(feature = "diagnostics")]
    bounds: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    summaries: Vec<Summary>,
    /// Report: where each group's runs end in the one submission.
    run_ends: Vec<usize>,
    /// Live: the group being submitted.
    group: usize,
    /// The last group sent, and the fence value behind it.
    last_sent: Option<(usize, u64)>,
    /// Live: when each group was sent.
    sends: smallvec::SmallVec<[Instant; MAX_PARTS]>,
    /// The submission under way: its start, and each run's preparation's end.
    begun: Option<Instant>,
    /// Live groups submit one run per order entry. Only time the endpoints.
    runs_left: usize,
    prepared: smallvec::SmallVec<[Instant; 2]>,
}

impl Call {
    #[inline]
    fn record_prepared(&mut self, now: impl FnOnce() -> Instant) {
        if self.mode == LIVE {
            self.runs_left -= 1;
            if self.runs_left != 0 && !self.prepared.is_empty() {
                return;
            }
        }
        self.prepared.push(now());
    }
}

thread_local! {
    static CALL: RefCell<Option<Call>> = const { RefCell::new(None) };
}

/// Clears this thread's call when the send is over, however it ends.
struct Clear;
impl Drop for Clear {
    fn drop(&mut self) {
        CALL.with(|c| *c.borrow_mut() = None);
    }
}

/// From `crate::queue`'s `submit_cut`, for the lists of a call that run at
/// once, sent ahead ([`super::late`]): `false` with the switch off (the
/// caller sends them as before), else they are sent here.
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize) -> bool {
    let m = mode();
    if m == OFF {
        return false;
    }
    line_due();
    add(CALLS, 1);
    if lists.len() < 2 {
        add(SMALL, 1);
        return false;
    }
    let threshold = min_weight();
    if quick_weight(lists.iter().flat_map(|&l| crate::list::host_lists_of(l)), threshold) < threshold {
        add(SMALL, 1);
        return false;
    }
    if !queue_ready(host, queue) {
        return false;
    }
    let planning = Instant::now();
    let submitted = Some(super::SubmissionGuard::lock(&host.submitted));
    let plan = plan_with(lists, threshold);
    add(PLAN_US, planning.elapsed().as_micros() as u64);
    let bounds = match plan.cuts {
        Cuts::Fallback => return false,
        Cuts::Whole => {
            // Returning false here would release both ordering locks. A
            // signal could pass us or another call could take the owed copy.
            let (taken, order) = crate::list::detach(lists);
            drop(host.execute_late_group(taken, order, queue, [0; 2], submitted, None));
            return true;
        }
        Cuts::Split(bounds) => bounds,
    };
    send(
        m, bounds, &plan.hosts,
        #[cfg(feature = "diagnostics")]
        plan.summaries,
        |range| crate::list::detach(&lists[range]),
        submitted,
        |taken, order, lock| host.execute_late_group(taken, order, queue, [0; 2], lock, None),
    );
    true
}

/// Capture only title boundaries before detach. Never send title pointers
/// to the worker, which can run after a reset. The worker validates cuts.
pub(crate) fn ahead_counts(lists: &[This]) -> Vec<usize> {
    if lists.len() < 2 || !crate::submitahead::send_as_prepared() || mode() == OFF {
        return Vec::new();
    }
    lists.iter().map(|&l| crate::list::host_lists_of(l).len()).collect()
}

fn matches_detached(counts: &[usize], taken: usize, order: &[usize]) -> bool {
    counts.len() >= 2 && !counts.contains(&0)
        && counts.iter().sum::<usize>() == taken
        && order.iter().copied().eq(0..taken)
}

/// A refresh batch, its write indices and its compares belong to exactly
/// one submission. Never slice a whole-call batch after making a cut.
pub(crate) enum AheadPreparation {
    Whole(super::Prepared),
    Groups { bounds: Vec<usize>, groups: Vec<super::Prepared>, weight: u64 },
}

impl AheadPreparation {
    fn weight(&self) -> u64 {
        match self {
            Self::Whole(prep) => prep.1.weight,
            Self::Groups { weight, .. } => *weight,
        }
    }

    fn whole(self) -> Option<super::Prepared> {
        let Self::Whole(prep) = self else { return None };
        crate::submitahead::used_preparation();
        Some(prep)
    }

    fn groups(self, live: &[usize]) -> Option<Vec<super::Prepared>> {
        let Self::Groups { bounds, groups, .. } = self else { return None };
        if bounds != live {
            return None;
        }
        // Count the offer once, however many flights consume it.
        crate::submitahead::used_preparation();
        add(PREPARED_SPLITS, 1);
        Some(groups)
    }
}

/// On the translator, index the likely groups independently. No flight
/// state, title bytes or readback registry may be sampled here. A shifted
/// cut or veto at submit time discards the prediction in its entirety.
pub(crate) fn prepare_ahead(
    taken: &[crate::list::Detached],
    order: &[usize],
    counts: &[usize],
) -> AheadPreparation {
    let whole = || AheadPreparation::Whole(super::Prepared::detached(taken, order));
    if !matches_detached(counts, taken.len(), order) || mode() != LIVE || split_max_inflight() != 0 {
        return whole();
    }
    let mut rest = taken;
    let weights: smallvec::SmallVec<[u64; 64]> = counts.iter().map(|&count| {
        let (group, tail) = rest.split_at(count);
        rest = tail;
        quick_weight(group.iter().map(crate::list::Detached::host), u64::MAX)
    }).collect();
    let weight = weights.iter().sum();
    if weight < min_weight() {
        return whole();
    }
    let (bounds, _) = group_bounds(weights.iter().copied(), weight, parts(), |_| true);
    if bounds.len() == 2 {
        return whole();
    }
    let groups = predicted_groups(taken, order, counts, &bounds)
        .map(|(group, local)| super::Prepared::detached(group, local))
        .collect();
    AheadPreparation::Groups { bounds, groups, weight }
}

/// `matches_detached` proved that order starts with 0..count for any
/// group size. Each prediction indexes its own slice from zero.
fn predicted_groups<'a, T>(
    mut rest: &'a [T],
    order: &'a [usize],
    counts: &'a [usize],
    bounds: &'a [usize],
) -> impl Iterator<Item = (&'a [T], &'a [usize])> {
    bounds.windows(2).map(move |pair| {
        let count = counts[pair[0]..pair[1]].iter().sum();
        let (group, tail) = rest.split_at(count);
        rest = tail;
        (group, &order[..count])
    })
}

fn take_group<T>(remaining: &mut std::vec::IntoIter<T>, counts: &[usize]) -> (Vec<T>, Vec<usize>) {
    let count = counts.iter().sum();
    // Allow Vec's IntoIter specialization to reuse the detached backing
    // allocation for the final group (or the entire batch in report mode).
    let group = if count == remaining.len() {
        std::mem::take(remaining).collect()
    } else {
        remaining.by_ref().take(count).collect()
    };
    (group, (0..count).collect())
}

pub(crate) fn execute_ahead(
    host: &super::Host,
    taken: Vec<crate::list::Detached>,
    order: Vec<usize>,
    counts: Vec<usize>,
    queue: usize,
    prepared: Option<AheadPreparation>,
) {
    use crate::list::Detached;
    if !matches_detached(&counts, taken.len(), &order) {
        drop(host.execute_late_group(taken, order, queue, [0; 2], None, prepared.and_then(AheadPreparation::whole)));
        return;
    }
    line_due();
    add(CALLS, 1);
    let threshold = min_weight();
    // The translator counted the full weight while indexing the steps.
    // The fallback needs only enough work to reach the normal split gate.
    let weight = prepared.as_ref().map_or_else(
        || if taken.len() as u64 >= threshold { threshold } else { quick_weight(taken.iter().map(Detached::host), threshold) },
        AheadPreparation::weight,
    );
    if weight < threshold {
        add(SMALL, 1);
    }
    if weight < threshold || !queue_ready(host, queue) {
        drop(host.execute_late_group(taken, order, queue, [0; 2], None, prepared.and_then(AheadPreparation::whole)));
        return;
    }
    let planning = Instant::now();
    let submitted = Some(super::SubmissionGuard::lock(&host.submitted));
    let mut rest = taken.as_slice();
    let plan = with_scratch(|scratch| plan_hosts(counts, threshold, scratch, |_, count| {
        let (group, tail) = rest.split_at(count);
        rest = tail;
        // take_recording marks the first host part with the setup sync.
        (group.iter().map(Detached::host), group[0].host().repeat().syncs)
    }));
    add(PLAN_US, planning.elapsed().as_micros() as u64);
    let Cuts::Split(bounds) = plan.cuts else {
        // Including readbacks: never release the lock between planning and sending.
        drop(host.execute_late_group(taken, order, queue, [0; 2], submitted, prepared.and_then(AheadPreparation::whole)));
        return;
    };
    // A real split needs group-local step indices and refresh spans.
    // Report mode still submits the original recording in one piece.
    let mut prepared = if mode() == REPORT {
        prepared.and_then(AheadPreparation::whole).into_iter().collect::<Vec<_>>()
    } else {
        prepared.and_then(|p| p.groups(&bounds)).unwrap_or_default()
    }.into_iter();
    let mut remaining = taken.into_iter();
    send(
        mode(), bounds, &plan.hosts,
        #[cfg(feature = "diagnostics")]
        plan.summaries,
        |range| take_group(&mut remaining, &plan.hosts[range]),
        submitted,
        |taken, order, lock| host.execute_late_group(taken, order, queue, [0; 2], lock, prepared.next()),
    );
}

/// Pass the same submission guard through every group, including report mode.
fn send<T, G>(
    m: u8,
    bounds: Vec<usize>,
    hosts: &[usize],
    #[cfg(feature = "diagnostics")] summaries: Vec<Summary>,
    mut detach: impl FnMut(std::ops::Range<usize>) -> (Vec<T>, Vec<usize>),
    mut submitted: G,
    mut submit: impl FnMut(Vec<T>, Vec<usize>, G) -> G,
) {
    let groups = bounds.len() - 1;
    let _clear = Clear;
    if m == REPORT {
        let (taken, order) = detach(0..hosts.len());
        let mut run_ends = Vec::with_capacity(groups);
        let mut at = 0;
        for g in 0..groups {
            at += hosts[bounds[g]..bounds[g + 1]].iter().sum::<usize>();
            run_ends.push(at);
        }
        if at == order.len() && order.iter().enumerate().all(|(i, &o)| i == o) {
            CALL.with(|c| {
                *c.borrow_mut() = Some(Call {
                    mode: m,
                    #[cfg(feature = "diagnostics")]
                    bounds,
                    #[cfg(feature = "diagnostics")]
                    summaries: Vec::new(),
                    run_ends,
                    group: 0,
                    last_sent: None,
                    sends: Default::default(),
                    begun: None,
                    runs_left: 0,
                    prepared: Default::default(),
                })
            });
        } else {
            add(UNMATCHED, 1);
        }
        drop(submit(taken, order, submitted));
        return;
    }
    CALL.with(|c| {
        *c.borrow_mut() = Some(Call {
            mode: m,
            #[cfg(feature = "diagnostics")]
            bounds: bounds.clone(),
            #[cfg(feature = "diagnostics")]
            summaries,
            run_ends: Vec::new(),
            group: 0,
            last_sent: None,
            sends: Default::default(),
            begun: None,
            runs_left: 0,
            prepared: Default::default(),
        })
    });
    for g in 0..groups {
        let (taken, order) = detach(bounds[g]..bounds[g + 1]);
        CALL.with(|c| {
            if let Some(call) = c.borrow_mut().as_mut() {
                call.group = g;
                call.runs_left = order.len();
            }
        });
        submitted = submit(taken, order, submitted);
    }
    drop(submitted);
    let sends = CALL.with(|c| c.borrow_mut().as_mut().map(|call| std::mem::take(&mut call.sends))).unwrap_or_default();
    add(GROUPS, sends.len() as u64);
    if sends.len() > 1 {
        add(SPLIT, 1);
        add(EARLY, (sends.len() - 1) as u64);
        let last = sends[sends.len() - 1];
        let advance: u64 = sends[..sends.len() - 1].iter().map(|&t| last.duration_since(t).as_micros() as u64).sum();
        add(ADVANCE_US, advance);
    }
}

/// `Host::submit`, on entry.
pub(super) fn begin() {
    if mode() == OFF {
        return;
    }
    CALL.with(|c| {
        if let Some(call) = c.borrow_mut().as_mut() {
            call.begun = Some(Instant::now());
            call.prepared.clear();
        }
    });
}

/// `Host::submit`: a run's steps have run.
pub(super) fn prepared() {
    CALL.with(|c| {
        if let Some(call) = c.borrow_mut().as_mut() {
            call.record_prepared(Instant::now);
        }
    });
}

/// `Host::submit`: the submission's preparing waits for flights or settles
/// them (a read of what they write, a step that may write title memory, a
/// stale refresh under their writes, a fill's wait, the card's compare
/// results low). Counted for the later groups of a split call: the cost the
/// checks did not foresee.
pub(super) fn blocked() {
    if mode() != LIVE {
        return;
    }
    CALL.with(|c| {
        if let Some(call) = c.borrow().as_ref()
            && call.group > 0
        {
            add(LATER_BLOCKED, 1);
        }
    });
}

/// `Host::submit`: the group was sent with its fence signalled behind it.
pub(super) fn sent(sent: &super::Sent, runs: usize) {
    if mode() == OFF {
        return;
    }
    sent_in_call(sent, runs);
}

fn sent_in_call(sent: &super::Sent, runs: usize) {
    let super::Sent { queue, fence, .. } = sent;
    CALL.with(|c| {
        let mut c = c.borrow_mut();
        let Some(call) = c.as_mut() else { return };
        let now = Instant::now();
        if let Some(begun) = call.begun.take() {
            let outside = match (call.prepared.first(), call.prepared.last()) {
                (Some(&first), Some(&last)) => first.duration_since(begun) + now.duration_since(last),
                _ => now.duration_since(begun),
            };
            add(SUBMITS, 1);
            add(OUTSIDE_US, outside.as_micros() as u64);
        }
        if call.mode == REPORT {
            let groups = call.run_ends.len();
            add(GROUPS, groups as u64);
            if groups > 1 {
                add(SPLIT, 1);
                add(EARLY, (groups - 1) as u64);
            }
            if call.prepared.len() != runs || call.run_ends.last() != Some(&runs) {
                add(UNMATCHED, 1);
                return;
            }
            let advance: u64 = call.run_ends[..groups - 1]
                .iter()
                .filter(|&&end| end > 0)
                .map(|&end| now.duration_since(call.prepared[end - 1]).as_micros() as u64)
                .sum();
            add(ADVANCE_US, advance);
            return;
        }
        // Live: in order, above the group before.
        let g = call.group;
        if let Some((before, value)) = call.last_sent
            && (g <= before || *fence <= value)
        {
            add(ORDER_BAD, 1);
            said(
                "order_violations",
                format_args!("group {g} sent after group {before} (fence {fence} after {value}) on host queue {queue}"),
            );
        }
        call.last_sent = Some((g, *fence));
        call.sends.push(now);
        #[cfg(feature = "diagnostics")]
        check_sent(call, sent, now);
    });
}

/// Check the cut against actual writes, including card copies added during preparation.
#[cfg(feature = "diagnostics")]
fn check_sent(call: &Call, sent: &super::Sent, now: Instant) {
    let g = call.group;
    let end = call.bounds[g + 1];
    let rest = &call.summaries[end..];
    if rest.is_empty() {
        return;
    }
    let mut p = Prefix::default();
    p.take(&call.summaries[call.bounds[g]..end], rest.iter().any(|s| !s.title_writes.is_empty()));
    let more: Vec<(usize, usize, usize)> = sent.back
        .iter()
        .flat_map(|(s, r)| {
            let o = std::sync::Arc::as_ptr(s) as usize;
            r.iter().map(move |&(a, b)| (o, a, b))
        })
        .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
        .chain(super::closed_in_line(&sent.closed))
        .collect();
    super::join_ranges(&mut p.written, more.iter().map(|&(_, a, b)| (a, b)));
    super::join_copy_ranges(&mut p.by_copy, more);
    if let Some(why) = rest_reason(&p, rest) {
        add(DEP_UNSENT, 1);
        said("sent_with_unsent_dependency", format_args!("group {g} of {}: {}", call.bounds.len() - 1, reason_name(why)));
    }
    add(PLAN_US, now.elapsed().as_micros() as u64);
}

/// The interval's line every 5 s; called at each call with the switch on.
fn line_due() {
    static LINE_MS: AtomicU64 = AtomicU64::new(0);
    static SHOWN: Mutex<([u64; N], u64, u64)> = Mutex::new(([0; N], 0, 0));
    let now = super::now_ms();
    let last = LINE_MS.load(Relaxed);
    if now < last + 5_000 || LINE_MS.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let total: [u64; N] = std::array::from_fn(|i| TOTAL[i].load(Relaxed));
    let frame = crate::frame::current();
    let (d, frames, secs) = {
        let mut shown = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        let d: [u64; N] = std::array::from_fn(|i| total[i].saturating_sub(shown.0[i]));
        let since = if shown.2 == 0 { FIRST_FRAME.load(Relaxed) } else { shown.1 };
        let secs = (if shown.2 == 0 { 0 } else { now.saturating_sub(shown.2) }) as f64 / 1e3;
        *shown = (total, frame, now.max(1));
        (d, frame.saturating_sub(since).max(1) as f64, secs)
    };
    say(&d, frames, &format!("last {secs:.0} s"));
}

fn say(d: &[u64; N], frames: f64, when: &str) {
    let per = |n: u64| n as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let outside = if d[SUBMITS] == 0 { 0.0 } else { d[OUTSIDE_US] as f64 / 1e3 / d[SUBMITS] as f64 };
    tracing::info!(
        "send as prepared (LARP_SEND_AS_PREPARED={}) {when}: frames={frames:.0} calls={} split_calls={} small_calls={} \
         busy_calls={} groups_per_frame={:.2} sent_early_per_frame={:.2} ms_gained_per_frame={:.2} ({}) \
         outside_steps_ms_per_submission={outside:.3} submissions={} plan_check_ms_per_frame={:.3} prepared_splits={} \
         later_groups_waited_for_flights={} unmatched={}; cut-offs: named_twice={} run={} title_write={} read_refresh={} \
         read_fill={} read_host={} read_copy={} targets_missed={} readback={}; must be zero: order_violations={} \
         sent_with_unsent_dependency={}",
        name(mode()),
        d[CALLS],
        d[SPLIT],
        d[SMALL],
        d[BUSY],
        per(d[GROUPS]),
        per(d[EARLY]),
        ms(d[ADVANCE_US]),
        if mode() == REPORT {
            "upper bound: planned groups' last list prepared to the send"
        } else {
            "early groups on the queue ahead of their call's last"
        },
        d[SUBMITS],
        ms(d[PLAN_US]),
        d[PREPARED_SPLITS],
        d[LATER_BLOCKED],
        d[UNMATCHED],
        d[CUT_TWICE],
        d[CUT_RUN],
        d[CUT_TITLE_WRITE],
        d[CUT_READ_REFRESH],
        d[CUT_READ_FILL],
        d[CUT_READ_HOST],
        d[CUT_READ_COPY],
        d[MISSED],
        d[CUT_READBACK],
        d[ORDER_BAD],
        d[DEP_UNSENT],
    );
}

#[cfg(test)]
mod tests;

