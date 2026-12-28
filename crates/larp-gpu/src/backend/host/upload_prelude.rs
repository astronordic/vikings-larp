//! Uploads ahead of a submission's lists in its own `ExecuteCommandLists`
//! call, on the graphics queue, in place of lists on the copy queue
//! (`LARP_PRELUDE_UPLOADS`).
//!
//! On NVIDIA the copy queue and the graphics queue share one hardware queue.
//! A copy list then runs behind the graphics work already queued, not beside
//! it, and the submission behind the copies stands at its wait for them: in
//! the city on an RTX 4080 SUPER, a submission put behind the copy queue
//! began 0.25 ms after the list ahead of it had ended, one with no wait
//! 0.09 ms, 8 or 9 times a frame, though most had been sent 10 ms before.
//! Recorded here, the same copies run first in the call the submission makes
//! anyway, and nothing waits.
//!
//! What holds as on the copy queue:
//! - A drain's copies write disjoint bytes ([`copy_stream::prepare`]).
//! - A drain that writes bytes an earlier one wrote starts the next list, so
//!   the two are never copies of one list with no order between them.
//! - The lists go ahead of every other list of the call
//!   ([`PreludeSends::seal`]): a helper list that reads one of these buffers
//!   sees every upload of the submission, whichever was taken first.
//!
//! What is new: a destination's first copy promotes it from the common state
//! to the copy state, where it would stay to the end of the call. So each
//! drain ends by moving its destinations back, as the readback objects' list
//! does, and the lists behind promote them again for what they read. The
//! sources are upload memory, which has one state for good, and never a
//! destination.
//!
//! And a buffer written here may be written next by the copy queue (a drain
//! too large for this, a submission with no lists on the graphics queue).
//! The copy queue goes behind what was sent here first ([`UploadMark`]). The
//! other way nothing is needed: every graphics call goes behind the copy
//! queue's work ([`Host::behind_copies`]).
//!
//! Adapted from VODKA v0.9.0 (`8dfa9ed2`, `640814a3`, `6b7af0d6`,
//! GPL-3.0-or-later).

use super::*;

/// A drain of this much or more keeps the copy queue: a loading screen's or
/// a teleport's, not a frame of play's, and too long a stretch of copies for
/// the front of a submission's own call.
const BULK_BYTES: u64 = 32 << 20;

/// Whether uploads go ahead of the lists: `setting`
/// (`LARP_PRELUDE_UPLOADS`), else no.
fn asked(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| ["1", "on", "true", "yes", "all"].iter().any(|w| v.trim().eq_ignore_ascii_case(w)))
}

/// Whether a drain of `bytes` goes ahead of the lists. A bulk one keeps the
/// copy queue, but not once uploads that have not been sent are recorded
/// (`holds`): it may write bytes one of them wrote, and the copy queue would
/// run it first.
fn leads(holds: bool, bytes: u64) -> bool {
    holds || bytes < BULK_BYTES
}

/// Whether a graphics list can write a buffer in a heap of type `heap`
/// (`None`: a reserved buffer) and hand it on in the common state. Upload
/// and readback memory keep one state for good. A reserved buffer's
/// mappings go to the graphics queue when they are made and the list runs
/// there later, so the queue itself orders the two; not where the mappings
/// have to follow the copies (`tiles_after_copies`).
fn takes(heap: Option<D3D12_HEAP_TYPE>, tiles_after_copies: bool) -> bool {
    match heap {
        Some(D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK) => false,
        Some(_) => true,
        None => !tiles_after_copies,
    }
}

/// The type of the heap `buffer` lies in; `None` for a reserved buffer, for
/// which the query fails.
fn heap_type(buffer: &ID3D12Resource) -> Option<D3D12_HEAP_TYPE> {
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a plain query of a live resource.
    unsafe { buffer.GetHeapProperties(Some(&mut heap), None) }.ok().map(|()| heap.Type)
}

/// What one list of an [`UploadPrelude`] holds, for the card's time by what
/// ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum PreludeList {
    /// The fed heap's, buffer objects' and taken buffers' bytes.
    #[default]
    Uploads,
    /// Pieces' bytes ([`Host::pieces_send`]).
    Pieces,
}

/// The uploads recorded for one call (module comment).
pub(super) struct UploadPrelude<L = Small> {
    open: Option<L>,
    /// What the open list holds.
    kind: PreludeList,
    /// Lists ended at a drain that met their bytes, oldest first.
    ended: Vec<L>,
    /// Where the open list's copies write.
    written: copy_stream::Written,
    /// Per [`CopyClass`]: copies, bytes.
    counts: [u64; 2 * COPY_CLASSES],
}

impl<L> Default for UploadPrelude<L> {
    fn default() -> Self {
        Self {
            open: None,
            kind: PreludeList::default(),
            ended: Vec::new(),
            written: copy_stream::Written::default(),
            counts: [0; 2 * COPY_CLASSES],
        }
    }
}

impl<L> UploadPrelude<L> {
    /// Whether it holds a list not taken yet.
    pub(super) fn holds(&self) -> bool {
        self.open.is_some() || !self.ended.is_empty()
    }

    /// Records one drain of `n` uploads into a list of `kind`. `emit`
    /// records a copy (upload, destination offset, source offset, length)
    /// and says its class. `finish` ends the drain: it gets one upload per
    /// destination that was written.
    fn record_with(
        &mut self,
        kind: PreludeList,
        n: usize,
        upload: impl Fn(usize) -> copy_stream::Upload,
        open: impl FnOnce() -> L,
        mut emit: impl FnMut(&mut L, usize, u64, u64, u64) -> CopyClass,
        finish: impl FnOnce(&mut L, &[usize]),
    ) {
        let plan = copy_stream::prepare(n, &upload);
        if plan.is_empty() {
            return;
        }
        if self.open.is_some() && (self.kind != kind || self.written.meets(n, &upload)) {
            self.end_list();
        }
        self.kind = kind;
        let list = self.open.get_or_insert_with(open);
        // (destination, upload): a drain names few destinations, in runs.
        let mut written: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
        crate::submitzones::host(|| {
            plan.emit(&upload, |index, at, offset, len| {
                let class = emit(list, index, at, offset, len);
                self.counts[2 * class as usize] += 1;
                self.counts[2 * class as usize + 1] += len;
                let to = upload(index).to;
                if written.last().is_none_or(|&(last, _)| last != to) {
                    written.push((to, index));
                }
            });
            written.sort_unstable();
            written.dedup_by_key(|w| w.0);
            let uploads: smallvec::SmallVec<[usize; 8]> = written.iter().map(|w| w.1).collect();
            finish(list, &uploads);
        });
        self.written.add(n, upload);
    }

    fn end_list(&mut self) {
        self.ended.extend(self.open.take());
        self.written.clear();
    }

    /// The lists in the order they run, and what they hold. Holds nothing
    /// afterwards.
    fn take(&mut self) -> (Vec<L>, [u64; 2 * COPY_CLASSES]) {
        self.end_list();
        (std::mem::take(&mut self.ended), std::mem::take(&mut self.counts))
    }
}

impl UploadPrelude {
    /// The lists recorded, closed, in the order they run; kept until
    /// submission `number` has finished.
    pub(super) fn close(&mut self, number: u64) -> Vec<Option<ID3D12CommandList>> {
        let (lists, counts) = self.take();
        if lists.is_empty() {
            return Vec::new();
        }
        COUNTS[LISTS].fetch_add(lists.len() as u64, Ordering::Relaxed);
        for (counter, count) in COUNTS.iter().zip(counts) {
            if count != 0 {
                counter.fetch_add(count, Ordering::Relaxed);
            }
        }
        lists
            .into_iter()
            .map(|small| {
                let list = &small.1;
                crate::cardzones::layer_close(list);
                crate::cardzones::layer_prepend(list, crate::queues::GRAPHICS);
                // SAFETY: the submitter owns the only open recording on this lease.
                if let Err(e) = unsafe { crate::submitzones::host(|| list.Close()) } {
                    fail(format_args!("the uploads ahead of a submission's lists did not close ({e})"));
                }
                let closed = (**list).clone();
                keep_small(number, small, Vec::new());
                Some(closed)
            })
            .collect()
    }
}

/// The graphics fence value behind the uploads sent last, and the value the
/// copy queue was told to wait for (module comment).
struct UploadMark {
    sent: AtomicU64,
    waited: AtomicU64,
}

impl UploadMark {
    const fn new() -> Self {
        Self { sent: AtomicU64::new(0), waited: AtomicU64::new(0) }
    }

    fn sent(&self, graphics_mark: u64) {
        self.sent.fetch_max(graphics_mark, Ordering::Release);
    }

    /// Under the submission lock: `wait` for the mark sent last, unless the
    /// copy queue waits for it already or `completed` has reached it.
    fn wait(&self, completed: impl FnOnce() -> u64, wait: impl FnOnce(u64)) {
        wait_for_scatter(&self.waited, self.sent.load(Ordering::Acquire), completed, wait);
    }
}

static MARK: UploadMark = UploadMark::new();

/// A call holding uploads went to the graphics queue, `graphics_mark`
/// signalled behind it.
pub(super) fn sent(graphics_mark: u64) {
    MARK.sent(graphics_mark);
}

/// Since the last frame line: per [`CopyClass`], the copies recorded and
/// their bytes; then the lists that held them.
static COUNTS: [AtomicU64; 2 * COPY_CLASSES + 1] = [const { AtomicU64::new(0) }; 2 * COPY_CLASSES + 1];
const LISTS: usize = 2 * COPY_CLASSES;

/// The report's part of [`copy_line`]: `None` with nothing to say.
pub(super) fn line(frames: f64) -> Option<String> {
    let c: [u64; 2 * COPY_CLASSES + 1] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) {
        return None;
    }
    let n = |v: u64| v as f64 / frames;
    let class = |k: CopyClass| format!("{:.1} ({:.2})", n(c[2 * k as usize]), n(c[2 * k as usize + 1]) / 1e6);
    Some(format!(
        "uploads in the submissions' own calls per frame (LARP_PRELUDE_UPLOADS): copies (MB) of the fed graphics heap {}, \
         of buffer objects {}, of taken buffers {}, of pieces {}; {:.1} lists",
        class(CopyClass::Heap),
        class(CopyClass::Object),
        class(CopyClass::Taken),
        class(CopyClass::Pieces),
        n(c[LISTS]),
    ))
}

impl Host {
    /// Whether the uploads of a submission to the graphics queue go ahead of
    /// its lists (`LARP_PRELUDE_UPLOADS=1`). Off unless asked for, until
    /// measured. Asked once per submission, so that `LARP_AB` can turn it
    /// between two.
    pub(super) fn uploads_lead(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::abtest::pick(
            "LARP_PRELUDE_UPLOADS",
            *ON.get_or_init(|| {
                let on = asked(std::env::var("LARP_PRELUDE_UPLOADS").ok().as_deref());
                tracing::info!(on, "host: uploads ahead of the lists in the submissions' own calls (LARP_PRELUDE_UPLOADS)");
                on
            }),
        )
    }

    /// Whether a list ahead of the lists can write `buffer` ([`takes`]). The
    /// answer is a buffer's for good, so its uploads keep their order
    /// whichever way others go.
    pub(super) fn upload_list_takes(&self, buffer: &ID3D12Resource) -> bool {
        takes(heap_type(buffer), self.tiles_after_copies())
    }

    /// Records `copies`, to buffers [`Host::upload_list_takes`], for the
    /// front of the call `prelude` belongs to, each destination moved back
    /// to the common state behind its copies. False, and nothing recorded,
    /// where they keep the copy queue. The caller keeps the buffers until
    /// the submission has finished, as for the copy queue. Every compute
    /// queue submission from here on goes behind them
    /// ([`Host::sends_signal`]).
    ///
    /// The fed heap's: the lists behind may read them through a buffer
    /// placed over the heap at another alignment ([`scatter_alias_barrier`]).
    pub(super) fn uploads_ahead<R: std::borrow::Borrow<ID3D12Resource>>(
        &self,
        kind: PreludeList,
        copies: &[CopyUp<R>],
        prelude: Option<&mut PreludeSends>,
    ) -> bool {
        let Some(prelude) = prelude.filter(|p| p.leads) else { return false };
        if !leads(prelude.holds_uploads(), copies.iter().map(|copy| copy.len).sum()) {
            return false;
        }
        let _zone = larp_tracy::zone!("uploads ahead of the lists");
        self.sends_made.store(true, Ordering::Relaxed);
        prelude.uploads.record_with(
            kind,
            copies.len(),
            |i| copies[i].upload(),
            || {
                let Some(small) = self.small_list() else {
                    fail(format_args!("no host list for the uploads ahead of a submission's lists"));
                };
                let name = match kind {
                    PreludeList::Uploads => "layer: uploads ahead of the lists",
                    PreludeList::Pieces => "layer: pieces up",
                };
                crate::cardzones::layer(&small.1, false, name);
                small
            },
            |(_, list), i, at, offset, len| {
                let copy = &copies[i];
                // SAFETY: the caller keeps both buffers until this submission
                // has finished; the list stays open until it is closed whole.
                unsafe { list.CopyBufferRegion(copy.to.borrow(), at, copy.from.borrow(), offset, len) };
                copy.class
            },
            |(_, list), written| {
                let mut barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 8]> = written
                    .iter()
                    .map(|&i| transition(copies[i].to.borrow(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON))
                    .collect();
                barriers.extend(
                    written.iter().filter(|&&i| copies[i].class == CopyClass::Heap).map(|&i| scatter_alias_barrier(copies[i].to.borrow())),
                );
                // SAFETY: live buffers, each promoted to the copy state by
                // the copies above and no further.
                unsafe { list.ResourceBarrier(&barriers) };
            },
        );
        true
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has run the uploads sent so far ([`UploadMark`]).
    /// Under the submission lock.
    pub(super) fn copies_behind_uploads(&self) {
        let fence = &self.fences[crate::queues::GRAPHICS];
        MARK.wait(
            // SAFETY: a plain query of a live host fence.
            || unsafe { fence.GetCompletedValue() },
            |value| {
                // SAFETY: the mark's signal is on the graphics queue already.
                if let Err(e) = unsafe { self.copy_queue.Wait(fence, value) } {
                    fail(format_args!("the copy queue could not wait for a submission's uploads ({e})"));
                }
            },
        );
    }
}

#[cfg(test)]
mod tests;
